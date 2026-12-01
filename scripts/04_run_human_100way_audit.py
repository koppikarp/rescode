#!/usr/bin/env python3
"""
Step 6: Full Genome-Wide Human 100-Vertebrate Dual-Coding Audit,
Population-Genetic Verification, Pass-2 Translational-Access & Switch Design.

Streams ALL ~23,183 canonical human transcripts in knownCanonical.exonNuc.fa.gz
in parallel batches across 8 CPU workers through C++17-accelerated RESCODE.

Saves results to rescode/results/human_100way_audit.json.
"""
from __future__ import annotations

import collections
import concurrent.futures
import gzip
import json
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from rescode.alignments import iter_ucsc_exon_nuc_transcripts, load_kgxref
from rescode.genetics import BASES, STANDARD_TABLE_STR, STD_CODE
from rescode.mdl_dual import evaluate_dual_interval, scan_alignment_all_frames
from rescode.pass2 import (
    audit_post_dual_translational_access,
    design_bystander_free_switches,
)
from rescode.pop_genetics import audit_cds_population_selection, exact_cmh_3stratum

SEQ_ROOT = Path("/Users/pratik/Development/Sequencing")
HUMAN_DATA = SEQ_ROOT / "human_relevance_screen" / "data"
EXON_NUC = HUMAN_DATA / "knownCanonical.exonNuc.fa.gz"
KGXREF = HUMAN_DATA / "kgXref.txt.gz"
HUMAN_SPROT_DMND = HUMAN_DATA / "human_sprot.dmnd"
RIBOSEQ_BED = HUMAN_DATA / "GENCODE_Riboseq_ORFs.bed"

PRRC2_DATA = SEQ_ROOT / "prrc2-plus2-dualcoding" / "data"
GNOMAD_PRRC2 = PRRC2_DATA / "gnomad_v4_prrc2_variants.json.gz"
GTEX_JSON = PRRC2_DATA / "gtex_v2_snaptron_junctions.json"

RES_DIR = Path(__file__).resolve().parents[1] / "results"
OUT_PATH = RES_DIR / "human_100way_audit.json"

NAMED_CONTROLS = {
    "PRRC2B", "PRRC2A", "PRRC2C",
    "GNAS", "XBP1", "POLG", "ATXN1", "FUS", "CDKN2A", "MIEF1",
    "LRP8", "ZNF326", "ATXN2", "CCSER2", "DMPK", "FNBP1",
    "GRIA2", "SRSF3", "TRA2B", "NOVA1",
    "HECTD1", "TAOK3", "WAC", "BPTF",
}


def load_riboseq_by_gene(bed_path: Path) -> dict[str, list[dict]]:
    by_gene: dict[str, list[dict]] = collections.defaultdict(list)
    if not bed_path.exists():
        return by_gene
    with open(bed_path, "rt", errors="ignore") as f:
        for line in f:
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 25:
                continue
            gene = cols[18]
            by_gene[gene].append({
                "orf_id": cols[3],
                "chrom": cols[0],
                "start": int(cols[1]),
                "end": int(cols[2]),
                "strand": cols[5],
                "orf_type": cols[16],
                "replicated": cols[24],
            })
    return by_gene


def extract_alt_protein(hg_cds: str, c_s: int, c_e: int, frame_label: str) -> str:
    sub = hg_cds[3 * c_s : 3 * c_e]
    prot = STD_CODE.translate_alt_frame(sub, frame_label)
    if "*" in prot:
        parts = prot.split("*")
        prot = max(parts, key=len)
    return prot


def _process_batch(batch: list[tuple[str, str, str, np.ndarray]]) -> list[dict]:
    out_hits = []
    for tx, gene, desc, hg_cds, seq_codons in batch:
        is_ctrl = gene in NAMED_CONTROLS
        min_bits = -20.0 if is_ctrl else 10.0
        res = scan_alignment_all_frames(
            seq_codons, min_len=35, min_lambda_star=min_bits, allow_sparse_stops=True
        )
        if gene == "PRRC2C":
            ev_c = evaluate_dual_interval(seq_codons, 82, 212, "+2")
            ev_c["tx_id"] = tx
            ev_c["gene"] = "PRRC2C_paralog_span"
            ev_c["desc"] = desc
            ev_c["alt_protein"] = ""
            out_hits.append(ev_c)

        for r in res:
            r["tx_id"] = tx
            r["gene"] = gene
            r["desc"] = desc
            r["alt_protein"] = extract_alt_protein(hg_cds, r["c_start"], r["c_end"], r["frame"])
            out_hits.append(r)
    return out_hits


def annotate_novelty_vs_sprot(hits: list[dict]) -> None:
    if not hits or not HUMAN_SPROT_DMND.exists():
        return
    with tempfile.NamedTemporaryFile(mode="w", suffix=".faa", delete=False) as tf:
        fa_path = tf.name
        for idx, h in enumerate(hits):
            prot = h.get("alt_protein", "")
            if len(prot) >= 15:
                tf.write(f">{idx}\n{prot}\n")
    out_tsv = fa_path + ".tsv"
    try:
        subprocess.run(
            [
                "diamond", "blastp",
                "-d", str(HUMAN_SPROT_DMND),
                "-q", fa_path,
                "--evalue", "1e-4",
                "--threads", "4",
                "--quiet",
                "-k", "1",
                "--outfmt", "6", "qseqid", "sseqid", "pident", "length", "evalue",
                "-o", out_tsv,
            ],
            check=True,
        )
        matched = {}
        with open(out_tsv) as f:
            for line in f:
                p = line.rstrip("\n").split("\t")
                if len(p) >= 5:
                    matched[int(p[0])] = {
                        "sseqid": p[1],
                        "pident": float(p[2]),
                        "aln_len": int(p[3]),
                    }
        for idx, h in enumerate(hits):
            m = matched.get(idx)
            h["known_human_sprot"] = m is not None and m["pident"] >= 75.0
            if m:
                h["sprot_match"] = m
    finally:
        Path(fa_path).unlink(missing_ok=True)
        Path(out_tsv).unlink(missing_ok=True)


def run_prrc2_popgen_and_pass2(prrc2_cds: dict[str, dict]) -> dict:
    gn_bundle = json.loads(gzip.open(GNOMAD_PRRC2, "rt").read())
    gtex = json.loads(GTEX_JSON.read_text())

    targets = {
        "PRRC2A": (254, 644),
        "PRRC2B": (257, 683),
        "PRRC2C": (248, 638),
    }

    pop_res = {}
    strata_ab = {s: [0, 0, 0, 0] for s in ("cpg_ti", "noncpg_ti", "tv")}

    for gene, (a_s, a_e) in targets.items():
        rec = prrc2_cds[gene]
        cds = rec["hg_cds"]
        pos_to_gp = []
        for _, _, coord_str in rec["exon_bounds"]:
            span = coord_str.split(":")[1]
            strand = span[-1]
            g_s, g_e = map(int, span[:-1].split("-"))
            if strand == "+":
                pos_to_gp.extend(range(g_s, g_e + 1))
            else:
                pos_to_gp.extend(range(g_e, g_s - 1, -1))
        gmap = {gp: i for i, gp in enumerate(pos_to_gp)}
        obs_snvs = set()
        for v in gn_bundle["regions"][gene]:
            parts = v["variant_id"].split("-")
            if len(parts) == 4 and len(parts[2]) == 1 and len(parts[3]) == 1:
                ex_ac = v["exome_ac"] if not (v.get("exome_filters") or []) else 0
                ge_ac = v["genome_ac"] if not (v.get("genome_filters") or []) else 0
                if ex_ac + ge_ac > 0:
                    gp = int(parts[1])
                    if gp in gmap and cds[gmap[gp]] == parts[2]:
                        obs_snvs.add((gmap[gp], parts[3]))

        start_idx = a_s + 3 if gene != "PRRC2C" else a_s
        pop_res[gene] = audit_cds_population_selection(cds, start_idx, a_e, "+2", obs_snvs)

        if gene in ("PRRC2A", "PRRC2B"):
            from rescode.pop_genetics import _mut_stratum
            for i in range(a_s + 3, a_e):
                ref_b = cds[i]
                c0_s = (i // 3) * 3
                cf_s = 2 + ((i - 2) // 3) * 3
                ref_c0, ref_cf = cds[c0_s : c0_s + 3], cds[cf_s : cf_s + 3]
                a0_r, af_r = STANDARD_TABLE_STR[ref_c0], STANDARD_TABLE_STR[ref_cf]
                if af_r == "*":
                    continue
                for alt_b in BASES:
                    if alt_b == ref_b:
                        continue
                    ac0 = list(ref_c0); ac0[i - c0_s] = alt_b
                    if STANDARD_TABLE_STR["".join(ac0)] != a0_r:
                        continue
                    acf = list(ref_cf); acf[i - cf_s] = alt_b
                    is_st = STANDARD_TABLE_STR["".join(acf)] == "*"
                    st_name = _mut_stratum(cds, i, alt_b)
                    is_obs = (i, alt_b) in obs_snvs
                    if is_st:
                        strata_ab[st_name][0 if is_obs else 1] += 1
                    else:
                        strata_ab[st_name][2 if is_obs else 3] += 1

    pooled_cmh = exact_cmh_3stratum([tuple(strata_ab[s]) for s in ("cpg_ti", "noncpg_ti", "tv")])

    pass2_res = {}
    for gene, (a_s, a_e) in (("PRRC2A", (254, 644)), ("PRRC2B", (257, 683))):
        rec = prrc2_cds[gene]
        canon_ints = {(j["start"], j["end"]) for j in gtex[gene]["coding_exons_1_to_6_canonical_introns"]}
        min_int_s = min(s for s, _ in canon_ints)
        max_int_e = max(e for _, e in canon_ints)
        top_j = gtex[gene]["top20_junctions"]
        canon_cov = [j["coverage_sum"] for j in top_j if (j["start"], j["end"]) in canon_ints]
        alt_cov = [
            j["coverage_sum"] for j in top_j
            if (j["start"], j["end"]) not in canon_ints
            and j["start"] >= min_int_s and j["end"] <= max_int_e
        ]
        mean_canon = float(np.mean(canon_cov)) if canon_cov else 1.0
        max_alt = max(alt_cov, default=0)
        canon_frac = mean_canon / (mean_canon + max_alt)

        uoorf_stop_nt = a_s - 183
        p2 = audit_post_dual_translational_access(
            [rec["hg_cds"]], alt_start_nt=a_s, frame_label="+2",
            uoorf_intervals_nt=[(-16, uoorf_stop_nt)], canon_splice_frac=canon_frac,
        )
        sw = design_bystander_free_switches(rec["hg_cds"], a_s, a_e, "+2")
        pass2_res[gene] = {
            "translational_access": p2,
            "top_10_switches": sw[:10],
        }

    return {
        "gnomad_by_gene": pop_res,
        "gnomad_pooled_prrc2a_b_f0_syn": pooled_cmh,
        "pooled_strata": strata_ab,
        "pass2_and_switches": pass2_res,
    }


def main():
    t0 = time.time()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    xref = load_kgxref(KGXREF)
    riboseq = load_riboseq_by_gene(RIBOSEQ_BED)

    prrc2_cds_cache = {}
    batches = []
    cur_batch = []
    n_scanned = 0

    print("Streaming & batching canonical human transcripts across 8 workers...", flush=True)
    all_raw_hits = []

    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        futures = []
        for rec in iter_ucsc_exon_nuc_transcripts(EXON_NUC, min_species=8, min_codons=80):
            n_scanned += 1
            tx = rec["tx_id"]
            info = xref.get(tx) or xref.get(tx.split(".")[0]) or {"gene": tx, "uniprot": "", "desc": ""}
            gene = info.get("gene") or tx
            if tx.startswith("ENST00000357304"):
                gene = "PRRC2B"
            elif tx.startswith("ENST00000454306"):
                gene = "PRRC2A"
            elif tx.startswith("ENST00000367712"):
                gene = "PRRC2C"

            if gene in ("PRRC2A", "PRRC2B", "PRRC2C") and gene not in prrc2_cds_cache:
                prrc2_cds_cache[gene] = rec

            cur_batch.append((tx, gene, info.get("desc", ""), rec["hg_cds"], rec["seq_codons"]))
            if len(cur_batch) >= 250:
                futures.append(ex.submit(_process_batch, cur_batch))
                cur_batch = []

        if cur_batch:
            futures.append(ex.submit(_process_batch, cur_batch))

        for idx_f, fut in enumerate(concurrent.futures.as_completed(futures), start=1):
            all_raw_hits.extend(fut.result())
            if idx_f % 20 == 0 or idx_f == len(futures):
                print(f"  Completed {idx_f}/{len(futures)} batches ({time.time()-t0:.1f}s)...", flush=True)

    # Separate named controls vs genome-wide hits >= 10b
    controls_best = {}
    all_hits = []
    for r in all_raw_hits:
        g = r["gene"]
        r["riboseq_entries"] = len(riboseq.get(g.replace("_paralog_span", ""), []))
        if g == "PRRC2C_paralog_span":
            controls_best["PRRC2C_paralog_span"] = r
            continue
        if g in NAMED_CONTROLS:
            if g not in controls_best or r["lambda_star"] > controls_best[g]["lambda_star"]:
                controls_best[g] = r
        if r["lambda_star"] >= 10.0:
            all_hits.append(r)

    all_hits.sort(key=lambda x: x["lambda_star"], reverse=True)
    dedup_hits = []
    seen_genes = set()
    for rank_raw, h in enumerate(all_hits, start=1):
        h["raw_rank"] = rank_raw
        g = h["gene"]
        if g not in seen_genes:
            seen_genes.add(g)
            h["gene_rank"] = len(dedup_hits) + 1
            dedup_hits.append(h)

    strict_15 = [h for h in dedup_hits if h["lambda_star"] >= 15.0]
    strict_20 = [h for h in dedup_hits if h["lambda_star"] >= 20.0]

    print(f"Finished {n_scanned} transcripts in {time.time()-t0:.1f}s.", flush=True)
    print(f"Unique genes >=10b: {len(dedup_hits)}, >=15b: {len(strict_15)}, >=20b: {len(strict_20)}", flush=True)

    annotate_novelty_vs_sprot(strict_15)
    novel_15 = [h for h in strict_15 if not h.get("known_human_sprot", False)]
    micro_novel = [h for h in novel_15 if h["len_aa"] < 50]

    for h in dedup_hits[:15]:
        tag = "KNOWN" if h.get("known_human_sprot") else "NOVEL"
        print(
            f"  #{h['gene_rank']:2d} {h['gene']:12s} {h['frame']:3s} {h['len_aa']:3d}aa "
            f"L*={h['lambda_star']:6.1f}b (L0={h['lambda_vs_gamma0']:6.1f}b) "
            f"d4d={h['delta_4d']:+.3f} stops={h['mean_obs_stops']:.2f}/{h['mean_exp_stops']:.2f} "
            f"z_ph={h['z_phase']:+.1f} [{tag}]",
            flush=True,
        )

    # Also design switches for top 5 novel forward-frame leads (+1/+2)
    novel_switches = {}
    top_novel_fwd_tx = {
        h["tx_id"]: (h["gene"], h["c_start"] * 3, h["c_end"] * 3, h["frame"])
        for h in novel_15 if h["frame"] in ("+1", "+2")
    }
    if top_novel_fwd_tx:
        top_keys = set(list(top_novel_fwd_tx.keys())[:5])
        for rec in iter_ucsc_exon_nuc_transcripts(EXON_NUC, min_species=8, min_codons=80):
            if rec["tx_id"] in top_keys:
                g, ns, ne, fr = top_novel_fwd_tx[rec["tx_id"]]
                novel_switches[g] = design_bystander_free_switches(rec["hg_cds"], ns, ne, fr)[:5]
                if len(novel_switches) >= len(top_keys):
                    break

    pop_and_pass2 = {}
    if len(prrc2_cds_cache) == 3:
        pop_and_pass2 = run_prrc2_popgen_and_pass2(prrc2_cds_cache)
        print("gnomAD pooled PRRC2A+B CMH:", pop_and_pass2["gnomad_pooled_prrc2a_b_f0_syn"], flush=True)

    payload = {
        "elapsed_s": round(time.time() - t0, 2),
        "n_transcripts_scanned": n_scanned,
        "n_unique_genes_ge10bits": len(dedup_hits),
        "n_unique_genes_ge15bits": len(strict_15),
        "n_unique_genes_ge20bits": len(strict_20),
        "n_novel_ge15bits": len(novel_15),
        "n_novel_microproteins_35_49aa": len(micro_novel),
        "named_controls": controls_best,
        "top_60_unique_genes": dedup_hits[:60],
        "top_25_novel_leads": novel_15[:25],
        "novel_microproteins_35_49aa": micro_novel[:20],
        "top_novel_switches": novel_switches,
        "prrc2_popgen_and_pass2": pop_and_pass2,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(f"Saved -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
