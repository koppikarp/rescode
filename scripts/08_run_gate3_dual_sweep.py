#!/usr/bin/env python3
"""
Gate 3 (Phase 3.1) Full 20,919-Transcript Human 32-Vertebrate + 1,000 Real-Data Decoy
+ Prokaryotic/INPHARED Gamma_dual Discovery Sweep.

Features:
  1. Streams all 20,919 transcripts from knownCanonical.exonNuc.fa.gz, scanning all
     5 alternative frames via ProcessPoolExecutor(max_workers=6).
  2. Constructs and scans 1,000 real-data exon-codon-reversed decoys with the exact
     same pipeline to establish Target-Decoy Empirical FDR(tau) at tau in {10..30} bits.
  3. Runs automated batched DIAMOND blastp of all >= 12-bit human alternative-frame
     peptides against Swiss-Prot to flag readthrough / mis-framed canonical isoforms,
     extracts start-codon / Kozak / Exon-1 / CpG-island metadata and genomic hg38 exon
     coordinates, and outputs the full transparent triage funnel.
  4. Scans prokaryotic family MSAs, exact-sseqid INPHARED phage MSAs, and the Arch-1
     vs 26-control C5-MTase cohort.

Writes results/gate3_dual_sweep.json.
"""

from __future__ import annotations

import concurrent.futures
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rescode.alignments import (
    iter_ucsc_exon_nuc_transcripts,
    load_kgxref,
    project_diamond_hits_to_family_msas,
)
from rescode.genetics import CODON_TO_IDX, CODONS, FRAME_TO_ID, STD_CODE, kozak_class, revcomp
from rescode.mdl_code import parse_diamond_hits_grouped
from rescode.mdl_dual import (
    make_exon_codon_reversed_decoy,
    scan_alignment_all_frames,
    scan_prok_family_with_subarch,
)

RESULTS_DIR = ROOT / "results"
CACHE_DIR = RESULTS_DIR / "cache"
SHARED = Path("/Users/pratik/Development/Sequencing/shared_data")
C5_DATA = Path("/Users/pratik/Development/Sequencing/c5mtase-plus1-overprint/data")
KGXREF_PATH = Path("/Users/pratik/Development/Sequencing/human_relevance_screen/data/kgXref.txt.gz")
EXONNUC_PATH = Path("/Users/pratik/Development/Sequencing/human_relevance_screen/data/knownCanonical.exonNuc.fa.gz")


def _extract_alt_orf_features(hg_cds: str, c_start: int, c_end: int, frame_label: str, exon_bounds: List[Tuple[int, int, str]]) -> Dict[str, object]:
    """Translate alt-frame peptide over [c_start, c_end), inspect starts/Kozak, GC3, and exon overlap."""
    n_cod = len(hg_cds) // 3
    dna = hg_cds[: 3 * n_cod]
    lo_nt = 3 * c_start
    hi_nt = 3 * c_end

    if frame_label in ("+1", "+2"):
        off = 1 if frame_label == "+1" else 2
        sub_dna = dna[lo_nt + off : min(len(dna), hi_nt + off)]
        pep = STD_CODE.translate(sub_dna, 0)
        # Scan for canonical/near-cognate starts near N-terminus (first 25 codons or 20 codons upstream)
        scan_lo = max(off, lo_nt + off - 60)
        scan_hi = min(len(dna) - 3, lo_nt + off + 75)
        best_start = None
        for nt_p in range(scan_lo, scan_hi, 3):
            if (nt_p - off) % 3 != 0:
                continue
            tri = dna[nt_p : nt_p + 3]
            if tri in ("ATG", "CTG", "GTG"):
                ctx = dna[max(0, nt_p - 3) : nt_p + 4] if nt_p >= 3 and nt_p + 4 <= len(dna) else ""
                kz = kozak_class(ctx) if len(ctx) == 7 else "unknown"
                rel_cod = (nt_p - (lo_nt + off)) // 3
                cand = (0 if tri == "ATG" else 1, 0 if kz == "strong" else (1 if kz == "adequate" else 2), abs(rel_cod), tri, kz, rel_cod)
                if best_start is None or cand < best_start:
                    best_start = cand
    else:
        rc = revcomp(dna)
        rc_len = len(rc)
        # In revcomp coords, forward [lo_nt, hi_nt) maps to [rc_len - hi_nt, rc_len - lo_nt)
        off = 0 if frame_label == "-0" else (1 if frame_label == "-1" else 2)
        rc_lo = max(0, rc_len - hi_nt)
        rc_hi = min(rc_len, rc_len - lo_nt)
        # Align rc_lo to frame off
        rem = (rc_lo - off) % 3
        if rem != 0:
            rc_lo += (3 - rem)
        sub_dna = rc[rc_lo:rc_hi]
        pep = STD_CODE.translate(sub_dna, 0)
        best_start = None
        for nt_p in range(max(off, rc_lo - 60), min(rc_len - 3, rc_lo + 75), 3):
            tri = rc[nt_p : nt_p + 3]
            if tri in ("ATG", "CTG", "GTG"):
                ctx = rc[max(0, nt_p - 3) : nt_p + 4] if nt_p >= 3 and nt_p + 4 <= rc_len else ""
                kz = kozak_class(ctx) if len(ctx) == 7 else "unknown"
                rel_cod = (nt_p - rc_lo) // 3
                cand = (0 if tri == "ATG" else 1, 0 if kz == "strong" else (1 if kz == "adequate" else 2), abs(rel_cod), tri, kz, rel_cod)
                if best_start is None or cand < best_start:
                    best_start = cand

    # GC3 inside interval in Frame 0
    sub_f0 = dna[lo_nt:hi_nt]
    gc3_cnt = sum(1 for i in range(2, len(sub_f0), 3) if sub_f0[i] in ("G", "C"))
    gc3_in = gc3_cnt / max(1, len(sub_f0) // 3)

    # Overlapping exons (exon_bounds tuples are nucleotide offsets [es_nt, ee_nt))
    ov_exons = []
    is_exon1 = False
    for ei, (es_nt, ee_nt, crd) in enumerate(exon_bounds):
        es_cod = es_nt // 3
        ee_cod = (ee_nt + 2) // 3
        if es_cod < c_end and ee_cod > c_start:
            ov_exons.append(crd)
            if ei == 0:
                is_exon1 = True

    return {
        "alt_pep": pep.replace("*", ""),
        "raw_pep_len": len(pep),
        "start_codon": best_start[3] if best_start else "none",
        "kozak": best_start[4] if best_start else "none",
        "start_rel_cod": int(best_start[5]) if best_start else None,
        "gc3_in": round(gc3_in, 4),
        "is_exon1": is_exon1,
        "n_exons_spanned": len(ov_exons),
        "exon_coords": ov_exons,
    }


def _scan_one_human_task(item: Tuple[str, str, List[str], np.ndarray, List[Tuple[int, int, str]], str, bool]) -> Tuple[Optional[dict], Optional[float]]:
    """Worker: scan one real transcript and (optionally) its matched exon-codon-reversed decoy."""
    tx_id, gene, species, seq_codons, exon_bounds, hg_cds, run_decoy = item
    hits = scan_alignment_all_frames(
        seq_codons,
        min_len=35,
        min_lambda_star=10.0,
        allow_sparse_stops=True,
        species_names=species,
        exon_bounds=exon_bounds,
    )
    hit_out = None
    if hits:
        b = hits[0]
        feats = _extract_alt_orf_features(hg_cds, int(b["c_start"]), int(b["c_end"]), b["frame"], exon_bounds)
        hit_out = {
            "gene": gene,
            "tx_id": tx_id,
            "n_sp": len(species),
            "len_cod_total": int(seq_codons.shape[1]),
            "n_exons_total": len(exon_bounds),
            "frame": b["frame"],
            "clade": b.get("clade", "full"),
            "c_start": int(b["c_start"]),
            "c_end": int(b["c_end"]),
            "len_aa": int(b["len_aa"]),
            "lambda_star": round(float(b["lambda_star"]), 3),
            "ell_mrf_bits": round(float(b["ell_mrf_bits"]), 3),
            "ctmc_raw_llr_bits": round(float(b["ctmc_raw_llr_bits"]), 3),
            "ctmc_eff_llr_bits": round(float(b["ctmc_eff_llr_bits"]), 3),
            "godambe_scale": round(float(b["godambe_scale"]), 3),
            "z_block": round(float(b["z_block"]), 3),
            "delta_4d": round(float(b["delta_4d"]), 4),
            "ref_obs_stops": int(b["ref_obs_stops"]),
            "mean_obs_stops": round(float(b["mean_obs_stops"]), 3),
            "stop_free_frac": round(float(b["stop_free_frac"]), 3),
            **feats,
        }

    decoy_info = None
    if run_decoy:
        rev = make_exon_codon_reversed_decoy(seq_codons, exon_bounds=exon_bounds)
        dhits = scan_alignment_all_frames(
            rev,
            min_len=35,
            min_lambda_star=10.0,
            allow_sparse_stops=True,
            species_names=species,
            exon_bounds=exon_bounds,
        )
        if dhits:
            db = dhits[0]
            decoy_info = {
                "score": round(float(db["lambda_star"]), 3),
                "gene": gene,
                "tx_id": tx_id,
                "frame": db["frame"],
                "len_aa": int(db["len_aa"]),
                "ell_mrf_bits": round(float(db["ell_mrf_bits"]), 3),
                "z_block": round(float(db["z_block"]), 3),
                "delta_4d": round(float(db["delta_4d"]), 4),
            }
        else:
            decoy_info = {"score": 0.0}

    return hit_out, decoy_info


def _run_human_sweep(workers: int = 8) -> Dict[str, object]:
    print("\n" + "=" * 72)
    print("GATE 3B.1: Full 20,919-Transcript Human + 1,000 Real-Data Decoy Scan")
    print("=" * 72)
    t0 = time.time()
    xref = load_kgxref(KGXREF_PATH)
    special_map = {"ENST00000357304": "PRRC2B"}

    batch: List[Tuple[str, str, List[str], np.ndarray, List[Tuple[int, int, str]], str, bool]] = []
    n_scanned = 0
    n_decoys = 0
    human_hits: List[dict] = []
    decoy_scores: List[float] = []
    decoy_sense_scores: List[float] = []
    decoy_hits_ge10b: List[dict] = []

    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        for rec in iter_ucsc_exon_nuc_transcripts(EXONNUC_PATH, min_species=8, min_codons=80):
            n_scanned += 1
            tid = rec["tx_id"]
            base = tid.split(".")[0]
            gene = special_map.get(base) or xref.get(tid, xref.get(base, {})).get("gene", "") or tid
            eb = [(int(x[0]), int(x[1]), str(x[2]) if len(x) > 2 else "") for x in rec["exon_bounds"]]
            want_decoy = (n_decoys < 1000) and (len(rec["species"]) >= 12) and (rec["seq_codons"].shape[1] >= 100) and (n_scanned % 18 == 0)
            if want_decoy:
                n_decoys += 1
            batch.append((tid, gene, rec["species"], rec["seq_codons"], eb, rec["hg_cds"], want_decoy))

            if len(batch) >= 300:
                for h_out, d_info in ex.map(_scan_one_human_task, batch, chunksize=20):
                    if h_out is not None:
                        human_hits.append(h_out)
                    if d_info is not None:
                        sc_d = float(d_info["score"])
                        decoy_scores.append(sc_d)
                        if sc_d >= 10.0:
                            decoy_hits_ge10b.append(d_info)
                            decoy_sense_scores.append(sc_d if d_info.get("frame") in ("+1", "+2") else 0.0)
                        else:
                            decoy_sense_scores.append(0.0)
                batch.clear()
                if n_scanned % 3000 < 300:
                    print(f"  Progress: {n_scanned} tx, {len(human_hits)} hits >=10b, {len(decoy_scores)} decoys ({time.time() - t0:.1f}s)")

        if batch:
            for h_out, d_info in ex.map(_scan_one_human_task, batch, chunksize=20):
                if h_out is not None:
                    human_hits.append(h_out)
                if d_info is not None:
                    sc_d = float(d_info["score"])
                    decoy_scores.append(sc_d)
                    if sc_d >= 10.0:
                        decoy_hits_ge10b.append(d_info)
                        decoy_sense_scores.append(sc_d if d_info.get("frame") in ("+1", "+2") else 0.0)
                    else:
                        decoy_sense_scores.append(0.0)

    human_hits.sort(key=lambda h: h["lambda_star"], reverse=True)
    decoy_hits_ge10b.sort(key=lambda d: d["score"], reverse=True)
    dec_arr = np.asarray(decoy_scores, dtype=np.float64)
    dec_sense_arr = np.asarray(decoy_sense_scores, dtype=np.float64)

    # Target-decoy Empirical FDR across thresholds (overall, sense-only, z_block>=1.75)
    thresholds = [10.0, 12.0, 15.0, 18.0, 20.0, 25.0, 30.0]
    fdr_table = []
    fdr_table_sense = []
    fdr_table_z175 = []
    fdr_table_sense_z175 = []
    sense_human_hits = [h for h in human_hits if h["frame"] in ("+1", "+2")]
    z_human_hits = [h for h in human_hits if h.get("z_block", 0.0) >= 1.75]
    sz_human_hits = [h for h in sense_human_hits if h.get("z_block", 0.0) >= 1.75]
    z_dec_scores = np.asarray(
        [float(d["score"]) for d in decoy_hits_ge10b if d.get("z_block", 0.0) >= 1.75],
        dtype=np.float64,
    )
    sz_dec_scores = np.asarray(
        [float(d["score"]) for d in decoy_hits_ge10b if d.get("frame") in ("+1", "+2") and d.get("z_block", 0.0) >= 1.75],
        dtype=np.float64,
    )
    for thr in thresholds:
        n_hit_thr = sum(1 for h in human_hits if h["lambda_star"] >= thr)
        n_dec_thr = int(np.sum(dec_arr >= thr)) if len(dec_arr) else 0
        p_dec = n_dec_thr / max(1, len(dec_arr))
        fdr_est = min(1.0, (n_scanned * p_dec) / max(1, n_hit_thr))
        fdr_table.append({
            "threshold_bits": thr,
            "n_human_hits": n_hit_thr,
            "n_decoy_hits": n_dec_thr,
            "n_decoys": len(dec_arr),
            "p_decoy": round(p_dec, 5),
            "empirical_fdr": round(fdr_est, 4),
        })
        n_shit_thr = sum(1 for h in sense_human_hits if h["lambda_star"] >= thr)
        n_sdec_thr = int(np.sum(dec_sense_arr >= thr)) if len(dec_sense_arr) else 0
        ps_dec = n_sdec_thr / max(1, len(dec_sense_arr))
        fdrs_est = min(1.0, (n_scanned * ps_dec) / max(1, n_shit_thr))
        fdr_table_sense.append({
            "threshold_bits": thr,
            "n_human_hits": n_shit_thr,
            "n_decoy_hits": n_sdec_thr,
            "n_decoys": len(dec_sense_arr),
            "p_decoy": round(ps_dec, 5),
            "empirical_fdr": round(fdrs_est, 4),
        })
        n_zhit_thr = sum(1 for h in z_human_hits if h["lambda_star"] >= thr)
        n_zdec_thr = int(np.sum(z_dec_scores >= thr)) if len(z_dec_scores) else 0
        pz_dec = n_zdec_thr / max(1, len(dec_arr))
        fdrz_est = min(1.0, (n_scanned * pz_dec) / max(1, n_zhit_thr))
        fdr_table_z175.append({
            "threshold_bits": thr,
            "n_human_hits": n_zhit_thr,
            "n_decoy_hits": n_zdec_thr,
            "n_decoys": len(dec_arr),
            "p_decoy": round(pz_dec, 5),
            "empirical_fdr": round(fdrz_est, 4),
        })
        n_szhit_thr = sum(1 for h in sz_human_hits if h["lambda_star"] >= thr)
        n_szdec_thr = int(np.sum(sz_dec_scores >= thr)) if len(sz_dec_scores) else 0
        psz_dec = n_szdec_thr / max(1, len(dec_arr))
        fdrsz_est = min(1.0, (n_scanned * psz_dec) / max(1, n_szhit_thr))
        fdr_table_sense_z175.append({
            "threshold_bits": thr,
            "n_human_hits": n_szhit_thr,
            "n_decoy_hits": n_szdec_thr,
            "n_decoys": len(dec_arr),
            "p_decoy": round(psz_dec, 5),
            "empirical_fdr": round(fdrsz_est, 4),
        })

    # Batched DIAMOND blastp on all >= 12-bit human alt-frame peptides vs Swiss-Prot
    ge12_hits = [h for h in human_hits if h["lambda_star"] >= 12.0]
    if ge12_hits:
        with tempfile.TemporaryDirectory() as td:
            faa = Path(td) / "alt_peps.faa"
            tsv = Path(td) / "alt_vs_sprot.tsv"
            with open(faa, "w") as f:
                for idx, h in enumerate(ge12_hits):
                    if len(h["alt_pep"]) >= 15:
                        f.write(f">H{idx}|{h['tx_id']}\n{h['alt_pep']}\n")
            subprocess.run([
                "diamond", "blastp",
                "-q", str(faa),
                "-d", str(SHARED / "uniprot" / "sprot.dmnd"),
                "-o", str(tsv),
                "--outfmt", "6", "qseqid", "sseqid", "pident", "length", "qlen", "slen", "evalue", "bitscore", "stitle",
                "--evalue", "1e-4", "--max-target-seqs", "2", "--threads", "8", "--quiet",
            ], check=True)
            best_sp: Dict[int, dict] = {}
            if tsv.exists():
                for line in open(tsv):
                    p = line.rstrip("\n").split("\t")
                    if len(p) < 9:
                        continue
                    hidx = int(p[0].split("|", 1)[0][1:])
                    bs = float(p[7])
                    if hidx not in best_sp or bs > best_sp[hidx]["bitscore"]:
                        best_sp[hidx] = {
                            "sseqid": p[1],
                            "pident": float(p[2]),
                            "align_len": int(p[3]),
                            "qcov": round(int(p[3]) / max(1, int(p[4])), 3),
                            "evalue": float(p[6]),
                            "bitscore": bs,
                            "stitle": p[8][:100],
                        }
        for idx, h in enumerate(ge12_hits):
            sp = best_sp.get(idx)
            h["sprot_hit"] = sp
            h["is_sprot_isoform_match"] = bool(sp is not None and sp["pident"] >= 50.0 and sp["align_len"] >= 20)

    # Dedup by gene symbol for unique gene funnel
    seen_genes = set()
    unique_hits = []
    for h in human_hits:
        g = h["gene"]
        if g not in seen_genes:
            seen_genes.add(g)
            unique_hits.append(h)

    unique_ge12 = [h for h in unique_hits if h["lambda_star"] >= 12.0]
    unique_ge15 = [h for h in unique_hits if h["lambda_star"] >= 15.0]
    unique_ge20 = [h for h in unique_hits if h["lambda_star"] >= 20.0]
    after_sprot = [h for h in unique_ge15 if not h.get("is_sprot_isoform_match", False)]
    clean_normal_gc = [h for h in after_sprot if h["gc3_in"] < 0.80 and not (h["is_exon1"] and h["gc3_in"] >= 0.72)]

    funnel = {
        "n_transcripts_scanned": n_scanned,
        "n_unique_genes_ge10b": len(unique_hits),
        "n_unique_genes_ge12b": len(unique_ge12),
        "n_unique_genes_ge15b": len(unique_ge15),
        "n_unique_genes_ge20b": len(unique_ge20),
        "n_ge15b_after_sprot_isoform_filter": len(after_sprot),
        "n_ge15b_clean_normal_gc": len(clean_normal_gc),
        "n_decoys_scanned": len(dec_arr),
        "decoy_max": round(float(np.max(dec_arr)), 3) if len(dec_arr) else 0.0,
        "decoy_p95": round(float(np.percentile(dec_arr, 95)), 3) if len(dec_arr) else 0.0,
        "decoy_p99": round(float(np.percentile(dec_arr, 99)), 3) if len(dec_arr) else 0.0,
    }

    print("\n--- Human Gate 3 Funnel & Target-Decoy Empirical FDR ---")
    print(json.dumps(funnel, indent=2))
    print("FDR table:", json.dumps(fdr_table, indent=2))
    print("\n--- Top 35 Unique Human Leads (>=15b, non-SwissProt-isoform) ---")
    for h in after_sprot[:35]:
        print(
            f"  {h['gene']:14s} ({h['tx_id']:18s}) {h['frame']:2s}[{h['c_start']:4d}:{h['c_end']:4d}] "
            f"{h['len_aa']:3d}aa [{h['clade']:8s}] L*={h['lambda_star']:6.2f}b (mrf={h['ell_mrf_bits']:4.1f}, eff={h['ctmc_eff_llr_bits']:5.1f}) "
            f"GC3={h['gc3_in']:.2f} ex1={str(h['is_exon1']):5s} nex={h['n_exons_spanned']} st={h['start_codon']}({h['kozak']})"
        )

    return {
        "elapsed_s": round(time.time() - t0, 2),
        "funnel": funnel,
        "fdr_table": fdr_table,
        "fdr_table_sense_only": fdr_table_sense,
        "fdr_table_z175": fdr_table_z175,
        "fdr_table_sense_z175": fdr_table_sense_z175,
        "decoy_hits_ge10b": decoy_hits_ge10b,
        "hits_ge12b": ge12_hits,
        "clean_leads_ge15b": clean_normal_gc,
    }


def _mafft_msa_codons(recs: List[dict]) -> np.ndarray:
    seen = set()
    uniq = [r for r in recs if not (r["acc"] in seen or seen.add(r["acc"])) and len(r.get("hnt", "")) >= 600]
    with tempfile.TemporaryDirectory() as td:
        faa = Path(td) / "in.faa"
        faa.write_text("".join(f">{r['acc']}\n{r['hprot']}\n" for r in uniq))
        res = subprocess.run(["mafft", "--quiet", "--auto", str(faa)], capture_output=True, text=True, check=True)
        seqs = {}
        cur = None
        buf: List[str] = []
        for l in res.stdout.splitlines():
            if l.startswith(">"):
                if cur:
                    seqs[cur] = "".join(buf)
                cur = l[1:].split()[0]
                buf = []
            else:
                buf.append(l.strip())
        if cur:
            seqs[cur] = "".join(buf)
    L = len(next(iter(seqs.values())))
    mat = np.full((len(uniq), L), -1, dtype=np.int32)
    for ri, r in enumerate(uniq):
        hnt = r["hnt"].upper()
        ci = 0
        for col, ch in enumerate(seqs[r["acc"]]):
            if ch != "-":
                if 3 * ci + 3 <= len(hnt):
                    mat[ri, col] = CODON_TO_IDX.get(hnt[3 * ci : 3 * ci + 3], -1)
                ci += 1
    keep = np.where((mat[0] >= 0) & (np.mean(mat >= 0, axis=0) >= 0.70))[0]
    return mat[:, keep]


def _run_prok_phage_dual_scan() -> Dict[str, object]:
    print("\n" + "=" * 72)
    print("GATE 3B.2: Prokaryote + INPHARED Phage + C5-MTase Gamma_dual Sweep")
    print("=" * 72)
    t0 = time.time()

    prok_hits = parse_diamond_hits_grouped(CACHE_DIR / "prok_panel_sprot.tsv", split_prefix=True)
    prok_msas = project_diamond_hits_to_family_msas(prok_hits, min_genomes=8)
    prok_rows = []
    for fam, obj in sorted(prok_msas.items()):
        mat = obj["seq_codons"]
        hs = scan_prok_family_with_subarch(mat, min_len=35, min_lambda_star=10.0)
        if hs:
            b = hs[0]
            prok_rows.append({
                "family": fam,
                "rep_sseqid": obj["rep_sseqid"],
                "n_genomes": int(mat.shape[0]),
                "len_cod": int(mat.shape[1]),
                "frame": b["frame"],
                "c_start": int(b["c_start"]),
                "c_end": int(b["c_end"]),
                "len_aa": int(b["len_aa"]),
                "lambda_star": round(float(b["lambda_star"]), 3),
                "ell_mrf_bits": round(float(b["ell_mrf_bits"]), 3),
                "ctmc_eff_llr_bits": round(float(b["ctmc_eff_llr_bits"]), 3),
                "delta_4d": round(float(b["delta_4d"]), 4),
            })
    prok_rows.sort(key=lambda r: r["lambda_star"], reverse=True)

    phage_hits = parse_diamond_hits_grouped(CACHE_DIR / "inphared_5063_sprot.tsv", split_prefix=False)
    phage_msas = project_diamond_hits_to_family_msas(
        phage_hits, min_genomes=8, min_pident=25.0, min_cov_frac=0.35, min_len_aa=80, group_by_gene_prefix=False
    )
    phage_rows = []
    for sseq, obj in sorted(phage_msas.items()):
        mat = obj["seq_codons"]
        hs = scan_prok_family_with_subarch(mat, min_len=35, min_lambda_star=10.0)
        if hs:
            b = hs[0]
            phage_rows.append({
                "sseqid": sseq,
                "n_genomes": int(mat.shape[0]),
                "len_cod": int(mat.shape[1]),
                "frame": b["frame"],
                "c_start": int(b["c_start"]),
                "c_end": int(b["c_end"]),
                "len_aa": int(b["len_aa"]),
                "lambda_star": round(float(b["lambda_star"]), 3),
                "ell_mrf_bits": round(float(b["ell_mrf_bits"]), 3),
                "ctmc_eff_llr_bits": round(float(b["ctmc_eff_llr_bits"]), 3),
                "delta_4d": round(float(b["delta_4d"]), 4),
            })
    phage_rows.sort(key=lambda r: r["lambda_star"], reverse=True)

    # C5-MTase Arch-1 vs 26 controls
    arch_data = json.load(open(C5_DATA / "gtdb2339_c5mtase_plus1_census.json"))
    ctrl_data = json.load(open(C5_DATA / "gtdb2339_ctrl_c5mtases.json"))
    c5_arch = scan_alignment_all_frames(_mafft_msa_codons(arch_data["overprinted"][:30]), min_len=35, min_lambda_star=-10.0)
    c5_ctrl = scan_alignment_all_frames(_mafft_msa_codons(ctrl_data["controls"]), min_len=35, min_lambda_star=-10.0)

    print(f"Prok families tested={len(prok_msas)}, hits>=10b={len(prok_rows)}: {prok_rows[:12]}")
    print(f"Phage sseqid MSAs tested={len(phage_msas)}, hits>=10b={len(phage_rows)}: {phage_rows[:15]}")
    print("C5-MTase Arch1:", c5_arch[0]["lambda_star"] if c5_arch else 0.0, "Controls:", c5_ctrl[0]["lambda_star"] if c5_ctrl else 0.0)

    return {
        "elapsed_s": round(time.time() - t0, 2),
        "n_prok_families_tested": len(prok_msas),
        "prok_hits_ge10b": prok_rows,
        "n_phage_sseqids_tested": len(phage_msas),
        "phage_hits_ge10b": phage_rows,
        "c5mt_arch1_best": {k: c5_arch[0][k] for k in ("frame", "c_start", "c_end", "len_aa", "lambda_star", "ell_mrf_bits", "ctmc_eff_llr_bits")} if c5_arch else None,
        "c5mt_ctrl_best": {k: c5_ctrl[0][k] for k in ("frame", "c_start", "c_end", "len_aa", "lambda_star", "ell_mrf_bits", "ctmc_eff_llr_bits")} if c5_ctrl else None,
    }


def main():
    t0 = time.time()
    hum = _run_human_sweep(workers=8)
    pp = _run_prok_phage_dual_scan()
    out = {
        "elapsed_s": round(time.time() - t0, 2),
        "human": hum,
        "prok_phage": pp,
    }
    out_path = RESULTS_DIR / "gate3_dual_sweep.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved complete Gate 3 Gamma_dual sweep ({out['elapsed_s']}s) -> {out_path}")


if __name__ == "__main__":
    main()
