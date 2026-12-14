#!/usr/bin/env python3
"""
Gate 3C Step 1: Deep Biological Audit of Prokaryotic Gamma_code Leads
& Prokaryotic/Phage Gamma_dual Candidates.

Inspects:
  1. Exact Swiss-Prot gene names, flanking codons, slip motifs, CheckM completeness/
     contamination (GTDB ar53/bac120 metadata), and sister-taxon support for all
     Gate 3A Gamma_code hits >= 12 bits (especially +1:TGA, TGA->C, TAG->E, TGA->W,
     AGG:R->K, and CGA-stop Archaea).
  2. Translated alt-frame peptides of all Gate 3B prokaryotic (sense +1/+2 & top -0/-1)
     and INPHARED phage Gamma_dual hits >= 10 bits, BLASTed against Swiss-Prot to
     distinguish annotated known overprints (e.g., Rz/Rz1, gp58/gp59) from
     unannotated dual-coding candidates.

Writes results/gate3c_prok_phage_audit.json.
"""

from __future__ import annotations

import gzip
import json
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rescode.alignments import project_diamond_hits_to_family_msas
from rescode.genetics import CODONS, CODON_TO_IDX, STANDARD_TABLE_STR, STD_CODE, revcomp
from rescode.mdl_code import BTOP_RE, _max_homopolymer_around, parse_diamond_hits_grouped, read_fasta_any

RESULTS_DIR = ROOT / "results"
CACHE_DIR = RESULTS_DIR / "cache"
SHARED = Path("/Users/pratik/Development/Sequencing/shared_data")


def _load_gtdb_meta(target_accs: set) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    for fn in ("ar53_metadata.tsv.gz", "bac120_metadata.tsv.gz"):
        p = SHARED / "gtdb" / fn
        if not p.exists():
            continue
        with gzip.open(p, "rt", errors="ignore") as f:
            hdr = f.readline().rstrip("\n").split("\t")
            col_i = {c: i for i, c in enumerate(hdr)}
            acc_idx = col_i.get("accession", 0)
            for line in f:
                toks = line.rstrip("\n").split("\t")
                if len(toks) <= acc_idx:
                    continue
                raw_acc = toks[acc_idx]
                acc = raw_acc[3:] if raw_acc.startswith(("GB_", "RS_")) else raw_acc
                if acc in target_accs:
                    def _get(col: str, default: str = "") -> str:
                        i = col_i.get(col)
                        return toks[i] if i is not None and i < len(toks) else default
                    out[acc] = {
                        "gtdb_taxonomy": _get("gtdb_taxonomy"),
                        "checkm_completeness": _get("checkm_completeness"),
                        "checkm_contamination": _get("checkm_contamination"),
                        "checkm2_completeness": _get("checkm2_completeness"),
                        "checkm2_contamination": _get("checkm2_contamination"),
                        "ncbi_genbank_assembly_accession": _get("ncbi_genbank_assembly_accession"),
                        "ncbi_organism_name": _get("ncbi_organism_name"),
                        "ncbi_translation_table": _get("ncbi_translation_table"),
                        "trna_aa_count": _get("trna_aa_count"),
                        "coding_density": _get("coding_density"),
                        "gc_percentage": _get("gc_percentage"),
                        "contig_count": _get("contig_count"),
                        "n50_contigs": _get("n50_contigs"),
                        "gtdb_representative": _get("gtdb_representative"),
                    }
    return out


def _extract_code_events(hits: List[dict], contigs: Optional[Dict[str, str]], target_class: str, detail: dict) -> dict:
    """Re-walk kept non-overlapping DIAMOND hits and log every event matching target_class."""
    hits_sorted = sorted(hits, key=lambda h: h["bitscore"], reverse=True)
    kept_hits = []
    intervals_by_cs = defaultdict(list)
    for h in hits_sorted:
        if h["pident"] < 32.0 or h["aln_len"] < 55:
            continue
        c = h["contig"]
        strand = "+" if h["qframe"] > 0 else "-"
        s, e = min(h["qstart"], h["qend"]), max(h["qstart"], h["qend"])
        ov = any(
            min(e, oe_) - max(s, os_) + 1 > 0.30 * min(e - s + 1, oe_ - os_ + 1)
            for os_, oe_ in intervals_by_cs[(c, strand)]
        )
        if ov:
            continue
        intervals_by_cs[(c, strand)].append((s, e))
        kept_hits.append(h)

    events = []
    target_codon = detail.get("codon") or detail.get("stop") or ""
    gene_counts: Counter = Counter()
    aa_counts: Counter = Counter()
    sprot_names: Dict[str, str] = {}

    BS = "\\"
    for h in kept_hits:
        qframe = h["qframe"]
        dna = (revcomp(h["qseq"]) if qframe < 0 else h["qseq"]).upper()
        dna_len = len(dna)
        btop = h["btop"]
        pident = float(h["pident"])
        aln_aa_est = h["aln_len"]
        margin = 10
        sseqid = h["sseqid"]
        gene_short = sseqid.split("|")[-1] if "|" in sseqid else sseqid
        sprot_names[sseqid] = h.get("stitle", "")

        nt = 0
        aa_idx = 0
        tokens = BTOP_RE.findall(btop)
        for ti, t in enumerate(tokens):
            if t[0].isdigit():
                k = int(t)
                if target_class == "sense_to_sense" and pident >= 40.0 and target_codon:
                    j_lo = max(0, margin - aa_idx)
                    j_hi = min(k, (aln_aa_est - margin) - aa_idx)
                    for j in range(j_lo, j_hi):
                        cod = dna[nt + 3 * j : nt + 3 * j + 3]
                        if cod == target_codon:
                            aa_std = STANDARD_TABLE_STR.get(cod, "?")
                            gene_counts[gene_short] += 1
                            aa_counts[aa_std] += 1
                            if len(events) < 25:
                                ctx = dna[max(0, nt + 3 * j - 9) : min(dna_len, nt + 3 * j + 12)]
                                events.append({"gene": gene_short, "pident": pident, "codon": cod, "obs_aa": aa_std, "ctx": ctx})
                nt += 3 * k
                aa_idx += k
            elif t == BS + "-":
                if margin <= aa_idx < aln_aa_est - margin and 6 <= nt <= dna_len - 7:
                    _, hl = _max_homopolymer_around(dna, nt)
                    cod = dna[nt : nt + 3]
                    if target_class == "frameshift" and hl < 4 and cod == target_codon:
                        gene_counts[gene_short] += 1
                        ctx = dna[max(0, nt - 12) : min(dna_len, nt + 15)]
                        post_c = dna[nt + 1 : nt + 4] if nt + 4 <= dna_len else ""
                        events.append({
                            "gene": gene_short,
                            "contig": h["contig"],
                            "qframe": qframe,
                            "qstart": h["qstart"],
                            "qend": h["qend"],
                            "pident": pident,
                            "codon": cod,
                            "homopolymer_len": hl,
                            "ctx_12_slip_12": f"{dna[max(0, nt - 12) : nt]}|{cod}|{dna[nt + 3 : min(dna_len, nt + 15)]}",
                            "post_aa": STANDARD_TABLE_STR.get(post_c, "?"),
                            "stitle": h.get("stitle", "")[:80],
                        })
                nt += 1
            elif t == "/-":
                if margin <= aa_idx < aln_aa_est - margin and 6 <= nt <= dna_len - 7:
                    _, hl = _max_homopolymer_around(dna, nt - 1)
                    cod = dna[nt - 3 : nt]
                    if target_class == "frameshift" and hl < 4 and cod == target_codon:
                        gene_counts[gene_short] += 1
                        events.append({
                            "gene": gene_short,
                            "contig": h["contig"],
                            "pident": pident,
                            "codon": cod,
                            "homopolymer_len": hl,
                            "ctx": dna[max(0, nt - 15) : min(dna_len, nt + 12)],
                        })
                nt -= 1
            else:
                q_ch, s_ch = t[0], t[1]
                if q_ch != "-" and s_ch != "-":
                    if margin <= aa_idx < aln_aa_est - margin and nt + 3 <= dna_len:
                        cod = dna[nt : nt + 3]
                        if target_class == "stop_to_sense" and pident >= 38.0 and cod == target_codon:
                            gene_counts[gene_short] += 1
                            aa_counts[s_ch] += 1
                            if len(events) < 40:
                                ctx = f"{dna[max(0, nt - 9) : nt]}|{cod}|{dna[nt + 3 : min(dna_len, nt + 12)]}"
                                events.append({"gene": gene_short, "pident": pident, "codon": cod, "sprot_aa": s_ch, "ctx": ctx})
                        elif target_class == "sense_to_sense" and pident >= 40.0 and cod == target_codon:
                            gene_counts[gene_short] += 1
                            aa_counts[s_ch] += 1
                            if len(events) < 40:
                                ctx = f"{dna[max(0, nt - 9) : nt]}|{cod}|{dna[nt + 3 : min(dna_len, nt + 12)]}"
                                events.append({"gene": gene_short, "pident": pident, "codon": cod, "sprot_aa": s_ch, "ctx": ctx})
                    nt += 3
                    aa_idx += 1
                elif q_ch != "-":
                    nt += 3
                elif s_ch != "-":
                    aa_idx += 1

    return {
        "n_events": sum(gene_counts.values()),
        "n_distinct_genes": len(gene_counts),
        "top_genes": gene_counts.most_common(25),
        "aa_distribution": aa_counts.most_common(10),
        "sample_events": events[:30],
    }


def _extract_msa_alt_pep(seq_codons, c_start: int, c_end: int, frame_label: str) -> str:
    ref = seq_codons[0]
    dna = "".join(CODONS[int(c)] if 0 <= int(c) < 64 else "NNN" for c in ref)
    lo = 3 * c_start
    hi = 3 * c_end
    if frame_label in ("+1", "+2"):
        off = 1 if frame_label == "+1" else 2
        sub = dna[lo + off : min(len(dna), hi + off)]
    else:
        rc = revcomp(dna)
        rc_len = len(rc)
        off = 0 if frame_label == "-0" else (1 if frame_label == "-1" else 2)
        rlo = max(0, rc_len - hi)
        rem = (rlo - off) % 3
        if rem != 0:
            rlo += 3 - rem
        sub = rc[rlo : min(rc_len, rc_len - lo)]
    return STD_CODE.translate(sub, 0).replace("*", "")


def main():
    t0 = time.time()
    code_sweep = json.loads((RESULTS_DIR / "gate3_code_sweep.json").read_text())
    dual_sweep = json.loads((RESULTS_DIR / "gate3_dual_sweep.json").read_text())

    # 1. Load GTDB metadata for all prok_hits_ge12b
    prok_hits_list = code_sweep["prok_hits_ge12b"]
    target_accs = {r["id"] for r in prok_hits_list}
    gtdb_meta = _load_gtdb_meta(target_accs)

    # Parse DIAMOND hits ONLY for these 32 genomes from cached TSVs
    tsv_paths = [
        CACHE_DIR / "prok_panel_sprot.tsv",
        CACHE_DIR / "gate2_anomalous_sprot.tsv",
        CACHE_DIR / "gate3_expanded_prok_sprot.tsv",
    ]
    hits_by_acc: Dict[str, List[dict]] = {}
    for p in tsv_paths:
        if not p.exists():
            continue
        # Quick selective parse via parse_diamond_hits_grouped would load all 800MB; stream-filter lines!
        with open(p) as f:
            for line in f:
                qseqid = line.split("\t", 1)[0]
                acc = qseqid.split("__", 1)[0]
                if acc not in target_accs:
                    continue
                toks = line.rstrip("\n").split("\t")
                if len(toks) < 14:
                    continue
                contig = toks[0].split("__", 1)[1] if "__" in toks[0] else toks[0]
                hits_by_acc.setdefault(acc, []).append({
                    "contig": contig,
                    "sseqid": toks[1],
                    "pident": float(toks[2]),
                    "aln_len": int(toks[3]),
                    "qstart": int(toks[4]),
                    "qend": int(toks[5]),
                    "sstart": int(toks[6]),
                    "send": int(toks[7]),
                    "slen": int(toks[8]),
                    "evalue": float(toks[9]),
                    "bitscore": float(toks[10]),
                    "qframe": int(toks[11]),
                    "qseq": toks[12],
                    "btop": toks[13],
                })

    prok_code_audits = []
    print("=== PART 1: PROKARYOTIC GAMMA_CODE DEEP BIOLOGICAL AUDIT (n=%d) ===" % len(prok_hits_list))
    for r in prok_hits_list:
        acc = r["id"]
        cls = r["v2_class"]
        detail = r.get("detail") or {}
        if cls == "sense_to_sense" and not detail:
            # Parse codon from label like "AGG: R->K (42g)" or "AGG->K(...)"
            lbl = r["v2_label"]
            detail = {"codon": lbl[:3]}
        fna = SHARED / "genomes" / f"{acc}.fna.gz"
        contigs = read_fasta_any(fna) if fna.exists() else None
        ev = _extract_code_events(hits_by_acc.get(acc, []), contigs, cls, detail) if cls != "sense_to_stop" else {}
        gm = gtdb_meta.get(acc, {})
        row = {
            "id": acc,
            "tier": r["tier"],
            "taxonomy": r["taxonomy"],
            "ncbi_table": r["ncbi_table"],
            "gc3": r["gc3"],
            "v2_bits": r["v2_bits"],
            "v2_class": cls,
            "v2_label": r["v2_label"],
            "codetta_bits": r["codetta_bits"],
            "gtdb_meta": gm,
            "events": ev,
        }
        prok_code_audits.append(row)
        print(f"\n[{acc}] {cls} | v2={r['v2_bits']:.2f}b ({r['v2_label']}) | Codetta={r['codetta_bits']:.2f}b | tbl={r['ncbi_table']} | GC3={r['gc3']:.2f}")
        print(f"  Tax: {gm.get('gtdb_taxonomy') or r['taxonomy']}")
        if gm:
            print(f"  CheckM: comp={gm.get('checkm_completeness')} contam={gm.get('checkm_contamination')} | CheckM2: comp={gm.get('checkm2_completeness')} contam={gm.get('checkm2_contamination')} | org={gm.get('ncbi_organism_name')}")
        if ev:
            print(f"  Distinct genes={ev['n_distinct_genes']}, events={ev['n_events']} | Top genes: {ev['top_genes'][:8]}")
            if ev["aa_distribution"]:
                print(f"  AA dist: {ev['aa_distribution']}")
            for se in ev["sample_events"][:4]:
                print(f"    sample: {se}")

    # 2. Audit Gate 3B Prokaryotic & Phage Gamma_dual hits >= 10b via Swiss-Prot blastp of alt-frame ORFs
    print("\n=== PART 2: PROK & PHAGE GAMMA_DUAL ALT-ORF SWISS-PROT CHECK ===")
    prok_panel_hits = parse_diamond_hits_grouped(CACHE_DIR / "prok_panel_sprot.tsv", split_prefix=True)
    prok_msas = project_diamond_hits_to_family_msas(prok_panel_hits, min_genomes=8)

    # Reconstruct phage MSAs with exact 08_run_gate3_dual_sweep projection
    inph_hits = parse_diamond_hits_grouped(CACHE_DIR / "inphared_5063_sprot.tsv", split_prefix=False)
    phage_msas = project_diamond_hits_to_family_msas(
        inph_hits, min_genomes=8, min_pident=25.0, min_cov_frac=0.35, min_len_aa=80, group_by_gene_prefix=False
    )
    phage_dual_hits = dual_sweep["prok_phage"]["phage_hits_ge10b"]
    prok_dual_hits = dual_sweep["prok_phage"]["prok_hits_ge10b"]

    queries: List[Tuple[str, str, dict]] = []
    for p in prok_dual_hits:
        fam = p["family"]
        obj = prok_msas.get(fam)
        if obj is not None:
            pep = _extract_msa_alt_pep(obj["seq_codons"], p["c_start"], p["c_end"], p["frame"])
            if len(pep) >= 15:
                queries.append((f"PROK|{fam}|{p['frame']}", pep, p))

    for ph in phage_dual_hits:
        sseq = ph["sseqid"]
        obj = phage_msas.get(sseq)
        if obj is not None:
            pep = _extract_msa_alt_pep(obj["seq_codons"], ph["c_start"], ph["c_end"], ph["frame"])
            if len(pep) >= 15:
                queries.append((f"PHAGE|{sseq}|{ph['frame']}", pep, ph))

    sprot_matches: Dict[str, dict] = {}
    if queries:
        with tempfile.TemporaryDirectory() as td:
            faa = Path(td) / "pp_alt.faa"
            tsv = Path(td) / "pp_alt.tsv"
            faa.write_text("".join(f">{qid}\n{pep}\n" for qid, pep, _ in queries))
            subprocess.run([
                "diamond", "blastp", "-q", str(faa), "-d", str(SHARED / "uniprot" / "sprot.dmnd"),
                "-o", str(tsv), "--outfmt", "6", "qseqid", "sseqid", "pident", "length", "qlen", "slen", "evalue", "bitscore", "stitle",
                "--evalue", "1e-3", "--max-target-seqs", "2", "--threads", "8", "--quiet",
            ], check=True)
            if tsv.exists():
                for line in open(tsv):
                    toks = line.rstrip("\n").split("\t")
                    if len(toks) < 9:
                        continue
                    qid = toks[0]
                    bs = float(toks[7])
                    if qid not in sprot_matches or bs > sprot_matches[qid]["bitscore"]:
                        sprot_matches[qid] = {
                            "sseqid": toks[1],
                            "pident": float(toks[2]),
                            "align_len": int(toks[3]),
                            "evalue": float(toks[6]),
                            "bitscore": bs,
                            "stitle": toks[8][:100],
                        }

    prok_dual_out = []
    phage_dual_out = []
    for qid, pep, rec in queries:
        sp = sprot_matches.get(qid)
        item = {**rec, "alt_pep": pep, "sprot_alt_match": sp}
        if qid.startswith("PROK|"):
            prok_dual_out.append(item)
        else:
            phage_dual_out.append(item)

    print("\nTop Phage Gamma_dual hits & Swiss-Prot alt-ORF matches:")
    for item in phage_dual_out:
        print(f"  {item['sseqid']:22s} {item['frame']} {item['len_aa']:3d}aa L*={item['lambda_star']:6.2f}b mrf={item['ell_mrf_bits']:4.1f} | sp_match={item['sprot_alt_match']}")
    print("\nTop Sense (+1/+2) Prok Gamma_dual hits & Swiss-Prot alt-ORF matches:")
    for item in [x for x in prok_dual_out if x["frame"] in ("+1", "+2")][:18]:
        print(f"  {item['family']:8s} ({item['rep_sseqid']:20s}) {item['frame']} {item['len_aa']:3d}aa L*={item['lambda_star']:6.2f}b mrf={item['ell_mrf_bits']:4.1f} | sp_match={item['sprot_alt_match']}")

    out = {
        "elapsed_s": round(time.time() - t0, 2),
        "prok_code_audits": prok_code_audits,
        "prok_dual_audits": prok_dual_out,
        "phage_dual_audits": phage_dual_out,
    }
    out_path = RESULTS_DIR / "gate3c_prok_phage_audit.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {out_path} ({out['elapsed_s']}s)")


if __name__ == "__main__":
    main()
