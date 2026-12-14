#!/usr/bin/env python3
"""
Gate 3 (Phase 3.1) Expanded Prokaryotic & Full 5,063-Phage Gamma_code Discovery Sweep.

Combines:
  - Cached DIAMOND hits from prok_panel_sprot.tsv (291) and gate2_anomalous_sprot.tsv (17)
  - Newly batched DIAMOND blastx hits across up to 400 additional anomalous/diverse GTDB
    genomes from shared_data/panels/full_panel.tsv (plus any extra genomes on disk)
  - Full 5,063-phage INPHARED DIAMOND corpus (inphared_5063_sprot.tsv)

Evaluates EVERY genome with RESCODE v2 (score_genome_code_residuals, passing genomic
contigs for >= 4 nt homopolymer masking) and Codetta-exact (score_genome_codetta_exact).
Writes results/gate3_code_sweep.json.
"""

from __future__ import annotations

import csv
import gzip
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rescode.mdl_code import (
    parse_diamond_hits_grouped,
    read_fasta_any,
    run_batched_diamond_blastx,
    score_genome_code_residuals,
    score_genome_codetta_exact,
)

RESULTS_DIR = ROOT / "results"
CACHE_DIR = RESULTS_DIR / "cache"
SHARED = Path("/Users/pratik/Development/Sequencing/shared_data")


def select_and_cache_expanded_prok(max_new: int = 400) -> Path:
    out_tsv = CACHE_DIR / "gate3_expanded_prok_sprot.tsv"
    if out_tsv.exists() and out_tsv.stat().st_size > 0:
        print(f"Using cached expanded prokaryotic DIAMOND hits: {out_tsv} ({out_tsv.stat().st_size / 1e6:.1f} MB)")
        return out_tsv

    panel_rows = list(csv.DictReader(open(SHARED / "panels" / "full_panel.tsv"), delimiter="\t"))
    already_cached = set()
    for fn in ("prok_panel_sprot.tsv", "gate2_anomalous_sprot.tsv"):
        p = CACHE_DIR / fn
        if p.exists():
            with open(p) as f:
                for line in f:
                    already_cached.add(line.split("\t", 1)[0].split("__", 1)[0])

    cands = []
    for r in panel_rows:
        acc = r["ncbi_acc"]
        if acc in already_cached:
            continue
        fna = SHARED / "genomes" / f"{acc}.fna.gz"
        if not fna.exists():
            continue
        maa = float(r["mean_aa"])
        cd = float(r["coding_density"])
        trna = int(r["trna_aa"])
        tbl = r["ncbi_table"]
        gc = float(r["gc"])
        if maa < 270.0 or cd < 82.0 or trna < 19 or tbl not in ("11", "none") or gc < 30.0:
            prio = (0 if tbl not in ("11", "none") else 1, 0 if trna < 19 else 1, maa)
            cands.append((prio, acc, fna))

    # Also check any extra genomes on disk not in full_panel.tsv or already_cached
    panel_accs = {r["ncbi_acc"] for r in panel_rows}
    for fna in sorted((SHARED / "genomes").glob("*.fna.gz")):
        acc = fna.name[:-len(".fna.gz")]
        if acc not in panel_accs and acc not in already_cached:
            cands.append(((0, 0, 0.0), acc, fna))

    cands.sort(key=lambda x: x[0])
    chosen = [(acc, fna) for _, acc, fna in cands[:max_new]]
    tot_mb = sum(fna.stat().st_size for _, fna in chosen) / 1e6
    print(f"Running batched DIAMOND blastx on {len(chosen)} uncached anomalous/diverse genomes ({tot_mb:.1f} MB .fna.gz)...")
    t0 = time.time()
    run_batched_diamond_blastx(
        chosen,
        SHARED / "uniprot" / "sprot.dmnd",
        out_tsv,
        threads=8,
        fast_mode=True,
    )
    print(f"Finished expanded DIAMOND in {time.time() - t0:.1f}s -> {out_tsv} ({out_tsv.stat().st_size / 1e6:.1f} MB)")
    return out_tsv


def main():
    t0 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    panel_rows = list(csv.DictReader(open(SHARED / "panels" / "full_panel.tsv"), delimiter="\t"))
    panel_meta = {r["ncbi_acc"]: r for r in panel_rows}

    exp_tsv = select_and_cache_expanded_prok(max_new=400)

    print("Loading prokaryotic DIAMOND caches...")
    prok_hits: Dict[str, List[dict]] = {}
    for p in (
        CACHE_DIR / "prok_panel_sprot.tsv",
        CACHE_DIR / "gate2_anomalous_sprot.tsv",
        exp_tsv,
    ):
        if p.exists():
            d = parse_diamond_hits_grouped(p, split_prefix=True)
            prok_hits.update(d)
    print(f"Total unique prokaryotic genomes with DIAMOND hits: {len(prok_hits)}")

    # Score EVERY prokaryotic genome with genomic contigs (required for sense_to_stop and >=4 nt homopolymer masking)
    print(f"Scoring all {len(prok_hits)} prokaryotic genomes with genomic contigs...")
    prok_all_rows = []
    for acc, hits in sorted(prok_hits.items()):
        meta = panel_meta.get(acc, {})
        fna = SHARED / "genomes" / f"{acc}.fna.gz"
        contigs = read_fasta_any(fna) if fna.exists() else None
        r_v2 = score_genome_code_residuals(acc, hits, contigs=contigs)
        r_cod = score_genome_codetta_exact(acc, hits)
        prok_all_rows.append({
            "id": acc,
            "tier": meta.get("tier", "extra_disk"),
            "domain": meta.get("domain", ""),
            "taxonomy": meta.get("taxonomy", ""),
            "ncbi_table": meta.get("ncbi_table", ""),
            "gc_genome": float(meta["gc"]) if meta.get("gc") else None,
            "gc3": r_v2["gc3"],
            "tot_codons": r_v2["tot_aligned_codons"],
            "kept_hits": r_v2["kept_hits"],
            "v2_bits": r_v2["top_mdl_bits"],
            "v2_class": r_v2["top_class"],
            "v2_label": r_v2["top_label"],
            "v2_s2stop_bits": r_v2["s2stop_mdl_bits"],
            "v2_stop2s_bits": r_v2["stop2s_mdl_bits"],
            "v2_s2s_bits": r_v2["s2s_mdl_bits"],
            "v2_fs_bits": r_v2["fs_mdl_bits"],
            "codetta_bits": r_cod["top_bits"],
            "codetta_class": r_cod["top_class"],
            "codetta_label": r_cod["top_label"],
            "detail": (
                r_v2["s2stop_detail"] if r_v2["top_class"] == "sense_to_stop" else
                r_v2["stop2s_detail"] if r_v2["top_class"] == "stop_to_sense" else
                r_v2["fs_detail"] if r_v2["top_class"] == "frameshift" else {}
            ),
        })

    prok_all_rows.sort(key=lambda r: (r["v2_bits"], r["codetta_bits"]), reverse=True)
    prok_ge12 = [r for r in prok_all_rows if r["v2_bits"] >= 12.0 or r["codetta_bits"] >= 12.0]

    print("\n--- Prokaryotic Hits >= 15 bits (Gamma_code v2) ---")
    for r in prok_ge12:
        if r["v2_bits"] >= 15.0:
            tag = " [NOVEL vs Codetta!]" if r["codetta_bits"] < 1.0 else ""
            tax_short = ";".join(r["taxonomy"].split(";")[1:5]) if r["taxonomy"] else r["tier"]
            print(f"  {r['id']:16s} | {r['v2_class']:14s} v2={r['v2_bits']:7.2f}b ({r['v2_label']:24s}) | Codetta={r['codetta_bits']:7.2f}b | tbl={r['ncbi_table']:4s} | {tax_short}{tag}")

    # Now score ALL 5,063 INPHARED phages streaming contigs inline (required for sense_to_stop + homopolymer masking)
    print("\nScoring all INPHARED phages in inphared_5063_sprot.tsv with genomic contigs...")
    phage_hits = parse_diamond_hits_grouped(CACHE_DIR / "inphared_5063_sprot.tsv", split_prefix=False)
    phage_all_rows = []
    seen_phage = set()
    inph_fna = SHARED / "phages" / "inphared_genomes.fasta.gz"
    if inph_fna.exists():
        cur_id = None
        buf: List[str] = []
        with gzip.open(inph_fna, "rt", errors="ignore") as f:
            for line in f:
                if line.startswith(">"):
                    if cur_id is not None and cur_id in phage_hits:
                        seen_phage.add(cur_id)
                        seq = "".join(buf)
                        hits = phage_hits[cur_id]
                        r_v2 = score_genome_code_residuals(cur_id, hits, contigs={cur_id: seq})
                        r_cod = score_genome_codetta_exact(cur_id, hits)
                        phage_all_rows.append({
                            "id": cur_id,
                            "desc": cur_hdr,
                            "gc3": r_v2["gc3"],
                            "tot_codons": r_v2["tot_aligned_codons"],
                            "kept_hits": r_v2["kept_hits"],
                            "v2_bits": r_v2["top_mdl_bits"],
                            "v2_class": r_v2["top_class"],
                            "v2_label": r_v2["top_label"],
                            "v2_s2stop_bits": r_v2["s2stop_mdl_bits"],
                            "v2_stop2s_bits": r_v2["stop2s_mdl_bits"],
                            "v2_s2s_bits": r_v2["s2s_mdl_bits"],
                            "v2_fs_bits": r_v2["fs_mdl_bits"],
                            "codetta_bits": r_cod["top_bits"],
                            "codetta_label": r_cod["top_label"],
                        })
                    hdr = line[1:].strip()
                    pid = hdr.split()[0]
                    if pid in phage_hits:
                        cur_id = pid
                        cur_hdr = hdr
                        buf = []
                    else:
                        cur_id = None
                elif cur_id is not None:
                    buf.append(line.strip())
            if cur_id is not None and cur_id in phage_hits:
                seen_phage.add(cur_id)
                seq = "".join(buf)
                hits = phage_hits[cur_id]
                r_v2 = score_genome_code_residuals(cur_id, hits, contigs={cur_id: seq})
                r_cod = score_genome_codetta_exact(cur_id, hits)
                phage_all_rows.append({
                    "id": cur_id,
                    "desc": cur_hdr,
                    "gc3": r_v2["gc3"],
                    "tot_codons": r_v2["tot_aligned_codons"],
                    "kept_hits": r_v2["kept_hits"],
                    "v2_bits": r_v2["top_mdl_bits"],
                    "v2_class": r_v2["top_class"],
                    "v2_label": r_v2["top_label"],
                    "v2_s2stop_bits": r_v2["s2stop_mdl_bits"],
                    "v2_stop2s_bits": r_v2["stop2s_mdl_bits"],
                    "v2_s2s_bits": r_v2["s2s_mdl_bits"],
                    "v2_fs_bits": r_v2["fs_mdl_bits"],
                    "codetta_bits": r_cod["top_bits"],
                    "codetta_label": r_cod["top_label"],
                })

    for gid, hits in sorted(phage_hits.items()):
        if gid not in seen_phage:
            r_v2 = score_genome_code_residuals(gid, hits, contigs=None)
            r_cod = score_genome_codetta_exact(gid, hits)
            phage_all_rows.append({
                "id": gid,
                "desc": "",
                "gc3": r_v2["gc3"],
                "tot_codons": r_v2["tot_aligned_codons"],
                "kept_hits": r_v2["kept_hits"],
                "v2_bits": r_v2["top_mdl_bits"],
                "v2_class": r_v2["top_class"],
                "v2_label": r_v2["top_label"],
                "v2_s2stop_bits": r_v2["s2stop_mdl_bits"],
                "v2_stop2s_bits": r_v2["stop2s_mdl_bits"],
                "v2_s2s_bits": r_v2["s2s_mdl_bits"],
                "v2_fs_bits": r_v2["fs_mdl_bits"],
                "codetta_bits": r_cod["top_bits"],
                "codetta_label": r_cod["top_label"],
            })

    phage_all_rows.sort(key=lambda r: (r["v2_bits"], r["codetta_bits"]), reverse=True)
    phage_ge12 = [r for r in phage_all_rows if r["v2_bits"] >= 12.0 or r["codetta_bits"] >= 12.0]

    print("\n--- INPHARED Phage Hits >= 15 bits (Gamma_code v2) ---")
    for r in phage_ge12:
        if r["v2_bits"] >= 15.0:
            tag = " [NOVEL vs Codetta!]" if r["codetta_bits"] < 1.0 else ""
            print(f"  {r['id']:12s} | {r['v2_class']:14s} v2={r['v2_bits']:6.2f}b ({r['v2_label']:22s}) | Codetta={r['codetta_bits']:6.2f}b | {r['desc'][:70]}{tag}")

    prok_class_cnt = Counter(r["v2_class"] for r in prok_all_rows if r["v2_bits"] >= 15.0)
    phage_class_cnt = Counter(r["v2_class"] for r in phage_all_rows if r["v2_bits"] >= 15.0)

    out = {
        "elapsed_s": round(time.time() - t0, 2),
        "n_prok_genomes_scanned": len(prok_all_rows),
        "n_prok_ge12b": sum(1 for r in prok_all_rows if r["v2_bits"] >= 12.0),
        "n_prok_ge15b": sum(1 for r in prok_all_rows if r["v2_bits"] >= 15.0),
        "prok_class_counts_ge15b": dict(prok_class_cnt),
        "n_phages_with_hits": len(phage_all_rows),
        "n_phages_ge12b": sum(1 for r in phage_all_rows if r["v2_bits"] >= 12.0),
        "n_phages_ge15b": sum(1 for r in phage_all_rows if r["v2_bits"] >= 15.0),
        "phage_class_counts_ge15b": dict(phage_class_cnt),
        "prok_hits_ge12b": prok_ge12,
        "phage_hits_ge12b": phage_ge12,
    }
    out_path = RESULTS_DIR / "gate3_code_sweep.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Gate 3 Gamma_code sweep ({out['elapsed_s']}s) -> {out_path}")
    print(f"Prok summary: {out['n_prok_genomes_scanned']} scanned, >=15b={out['n_prok_ge15b']} {dict(prok_class_cnt)}")
    print(f"Phage summary: {out['n_phages_with_hits']} scanned, >=15b={out['n_phages_ge15b']} {dict(phage_class_cnt)}")


if __name__ == "__main__":
    main()
