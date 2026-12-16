#!/usr/bin/env python3
"""
Step 4: Unbiased Cross-Domain Genetic Code & Pass-2 Recoding Audit.

Runs:
  1. Stratified ~240-genome GTDB R232 prokaryotic panel (positive controls, Tardisphaera,
     top background C-term outliers, and 200 cross-phylum GC-stratified genomes)
     aligned in one batched DIAMOND blastx --fast -F 15 call (cached for Step 5).
  2. Closed-loop Pass-2 audit under the accepted Tardisphaera 4-stop decoding
     (aRF1 R123 locked CGA across saturated d_4D) + genome reannotation + LC-MS targets.
  3. Full 5,063 INPHARED bacteriophage corpus aligned in one batched DIAMOND blastx
     call (cached for Step 5) to blindly surface recoded phages.

Saves results to rescode/results/prok_phage_code_audit.json.
"""
from __future__ import annotations

import csv
import gzip
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from rescode.genetics import GeneticCode, STANDARD_TABLE_STR, revcomp
from rescode.mdl_code import (
    compute_orf_restoration_stats,
    parse_diamond_hits_grouped,
    read_fasta_any,
    run_batched_diamond_blastx,
    score_genome_code_residuals,
)
from rescode.pass2 import audit_post_code_recoding_locus, reannotate_genome_with_code

SEQ_ROOT = Path("/Users/pratik/Development/Sequencing")
SHARED_DATA = SEQ_ROOT / "shared_data"
GENOME_DIR = SHARED_DATA / "genomes"
SPROT_DMND = SHARED_DATA / "uniprot" / "sprot.dmnd"
FULL_PANEL = SHARED_DATA / "panels" / "full_panel.tsv"
ALL_2339_S2STOP = SEQ_ROOT / "tardisphaera/tardisphaera-cga-stop/preprint/data/all_2339_s2stop.tsv"
MARS32_TSV = SEQ_ROOT / "tardisphaera/tardisphaera-cga-stop/preprint/data/marsarchaeales_32.tsv"
INPHARED_FA = SHARED_DATA / "phages" / "inphared_genomes.fasta.gz"

RES_DIR = Path(__file__).resolve().parents[1] / "results"
CACHE_DIR = RES_DIR / "cache"
OUT_PATH = RES_DIR / "prok_phage_code_audit.json"


def select_stratified_prok_panel(n_random: int = 200) -> list[dict]:
    with open(FULL_PANEL) as f:
        panel_rows = list(csv.DictReader(f, delimiter="\t"))

    by_acc = {r["ncbi_acc"]: r for r in panel_rows}
    selected: dict[str, dict] = {}

    def add_acc(acc: str, role: str):
        fpath = GENOME_DIR / f"{acc}.fna.gz"
        if not fpath.exists():
            return
        if acc in selected:
            return
        meta = dict(by_acc.get(acc, {"ncbi_acc": acc, "domain": "Unknown", "gc": "50", "taxonomy": ""}))
        meta["audit_role"] = role
        meta["fna_path"] = str(fpath)
        selected[acc] = meta

    # 1. All positive/negative GTDB controls
    for r in panel_rows:
        if r["tier"].startswith("control_"):
            add_acc(r["ncbi_acc"], r["tier"])

    # 2. Tardisphaera & Marsarchaeales genomes present in shared_data/genomes
    if MARS32_TSV.exists():
        with open(MARS32_TSV) as f:
            for r in csv.DictReader(f, delimiter="\t"):
                role = "tardisphaera_uba168" if r["family"] == "f__UBA168" else "marsarchaeaceae_sister"
                add_acc(r["ncbi_acc"], role)
    add_acc("GCA_050886295.1", "tardisphaera_mp3918")
    add_acc("GCA_046635845.1", "tardisphaera_ak3817")

    # 3. Top background s2stop outliers from all_2339_s2stop.tsv (adversarial FPs)
    if ALL_2339_S2STOP.exists():
        with open(ALL_2339_S2STOP) as f:
            s2_rows = list(csv.DictReader(f, delimiter="\t"))
        s2_rows.sort(key=lambda r: float(r["s2stop_score"] or 0.0), reverse=True)
        added_bg = 0
        for r in s2_rows:
            if "f__UBA168" in r.get("taxonomy", ""):
                continue
            acc = r["ncbi_acc"]
            if (GENOME_DIR / f"{acc}.fna.gz").exists() and acc not in selected:
                add_acc(acc, "bg_s2stop_outlier")
                added_bg += 1
                if added_bg >= 20:
                    break

    # 4. Also include any C5-MTase-bearing genomes present in shared_data/genomes for Step 5
    c5_census = SEQ_ROOT / "c5mtase-plus1-overprint/data/gtdb2339_c5mtase_plus1_census.json"
    if c5_census.exists():
        c5_data = json.loads(c5_census.read_text())
        for rec in c5_data.get("overprinted", []):
            add_acc(rec["acc"], "c5mtase_carrier")

    # 5. Stratified random cross-phylum prokaryotic sample
    rng = np.random.default_rng(2026)
    avail = [
        r for r in panel_rows
        if r["ncbi_acc"] not in selected and (GENOME_DIR / f"{r['ncbi_acc']}.fna.gz").exists()
    ]
    # Stratify by Archaea vs Bacteria & GC quartiles
    arch = [r for r in avail if r["domain"] == "Archaea"]
    bact = [r for r in avail if r["domain"] == "Bacteria"]
    rng.shuffle(arch)
    rng.shuffle(bact)
    for r in arch[:50] + bact[: max(0, n_random - min(50, len(arch)))]:
        add_acc(r["ncbi_acc"], "stratified_panel")

    return list(selected.values())


def run_prok_code_audit() -> dict:
    t0 = time.time()
    panel = select_stratified_prok_panel(n_random=200)
    print(f"Selected {len(panel)} prokaryotic genomes for batched DIAMOND blastx...")

    fasta_items = [(r["ncbi_acc"], r["fna_path"]) for r in panel]
    tsv_path = CACHE_DIR / "prok_panel_sprot.tsv"
    run_batched_diamond_blastx(
        fasta_items, SPROT_DMND, tsv_path, threads=8, fast_mode=True
    )
    hits_by_acc = parse_diamond_hits_grouped(tsv_path, split_prefix=True)

    results = []
    for r in panel:
        acc = r["ncbi_acc"]
        ctgs = read_fasta_any(r["fna_path"])
        res = score_genome_code_residuals(acc, hits_by_acc.get(acc, []), contigs=ctgs)
        res["role"] = r["audit_role"]
        res["domain"] = r.get("domain", "")
        res["gc"] = round(float(r.get("gc") or 50.0), 2)
        res["taxonomy"] = r.get("taxonomy", "")
        results.append(res)

    results.sort(key=lambda x: x["top_mdl_bits"], reverse=True)
    return {
        "n_genomes": len(results),
        "elapsed_s": round(time.time() - t0, 2),
        "diamond_tsv": str(tsv_path),
        "top_30": results[:30],
        "all_results": results,
    }


def run_tardisphaera_pass2_and_reannotation() -> dict:
    """
    Validate Pass-2 closed-loop recoding discovery (aRF1 R123 locked CGA) and
    deterministic 4-stop reannotation on Tardisphaera miroshnichenkoae MP-3918T.
    """
    tard_dir = SEQ_ROOT / "tardisphaera/tardisphaera-cga-stop/data/genomes"
    code4 = GeneticCode("tard_4stop", {"CGA": "*"})

    # Find all available Tardisphaera f__UBA168 genomes across shared_data & tardisphaera repo
    uba_accs = []
    if MARS32_TSV.exists():
        with open(MARS32_TSV) as f:
            for r in csv.DictReader(f, delimiter="\t"):
                if r["family"] == "f__UBA168":
                    uba_accs.append(r["ncbi_acc"])

    def tr_std(s: str) -> str:
        return "".join(STANDARD_TABLE_STR.get(s[i : i + 3], "X") for i in range(0, len(s) - 2, 3))

    arf1_cds_list = []
    arf1_accs = []
    for acc in uba_accs:
        p = GENOME_DIR / f"{acc}.fna.gz"
        if not p.exists():
            p = tard_dir / f"{acc}.fna.gz"
        if not p.exists():
            continue
        ctgs = read_fasta_any(p)
        found = False
        for _, seq in ctgs.items():
            for sseq in (seq, revcomp(seq)):
                for fr in range(3):
                    aa = tr_std(sseq[fr:])
                    m = re.search(r"GRGTEFVS", aa)
                    if m and re.search(r"GGQ", aa[m.start() : m.start() + 200]):
                        s_nt = fr + m.start() * 3
                        core = sseq[s_nt : s_nt + 240 * 3]
                        if len(core) == 240 * 3:
                            arf1_cds_list.append(core)
                            arf1_accs.append(acc)
                            found = True
                            break
                if found:
                    break
            if found:
                break

    pass2_arf1 = audit_post_code_recoding_locus(
        arf1_cds_list, reassigned_stop="CGA", ancestral_aa="R", code_new=code4
    )

    # Also check reannotation on CP117708.1 (GCA_050886295.1)
    mp3918_ctgs = read_fasta_any(GENOME_DIR / "GCA_050886295.1.fna.gz")
    orf_base = compute_orf_restoration_stats(mp3918_ctgs, extra_stop=None, min_aa=80)
    orf_4stop = compute_orf_restoration_stats(mp3918_ctgs, extra_stop="CGA", min_aa=80)
    reann = reannotate_genome_with_code(mp3918_ctgs, extra_stop="CGA", min_orf_aa=80)

    return {
        "n_uba168_arf1_clade": len(arf1_cds_list),
        "arf1_accs": arf1_accs,
        "pass2_locked_cga_hits": pass2_arf1,
        "mp3918_orf_base": orf_base,
        "mp3918_orf_4stop": orf_4stop,
        "mp3918_reannotation": reann,
    }


def run_inphared_phage_code_audit() -> dict:
    t0 = time.time()
    tsv_path = CACHE_DIR / "inphared_5063_sprot.tsv"
    print("Running batched DIAMOND blastx on 5,063 INPHARED bacteriophages...")
    run_batched_diamond_blastx(
        None,
        SPROT_DMND,
        tsv_path,
        threads=8,
        fast_mode=True,
        multi_fasta_gz=INPHARED_FA,
    )
    hits_by_phage = parse_diamond_hits_grouped(tsv_path, split_prefix=False)
    phage_seqs = read_fasta_any(INPHARED_FA)

    recoded_hits = []
    n_scored = 0
    for pid, seq in phage_seqs.items():
        phits = hits_by_phage.get(pid, [])
        if not phits:
            continue
        res = score_genome_code_residuals(
            pid, phits, contigs={pid: seq}, min_aligned_codons=800
        )
        if res["tot_aligned_codons"] >= 800:
            n_scored += 1
        if res["top_mdl_bits"] >= 12.0:
            res["genome_len_bp"] = len(seq)
            recoded_hits.append(res)

    recoded_hits.sort(key=lambda x: x["top_mdl_bits"], reverse=True)
    class_counts = Counter(r["top_class"] for r in recoded_hits)
    return {
        "n_total_phages": len(phage_seqs),
        "n_phages_with_ge800_codons": n_scored,
        "n_recoded_ge12bits": len(recoded_hits),
        "class_counts": dict(class_counts),
        "elapsed_s": round(time.time() - t0, 2),
        "diamond_tsv": str(tsv_path),
        "top_40_recoded_phages": recoded_hits[:40],
    }


def main():
    t_all = time.time()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    prok = run_prok_code_audit()
    print(f"Prok audit done in {prok['elapsed_s']}s. Top 8:")
    for r in prok["top_30"][:8]:
        print(f"  {r['id']:16s} {r['role']:28s} {r['top_class']:14s} {r['top_mdl_bits']:7.1f}b {r['top_label']}")

    tard_p2 = run_tardisphaera_pass2_and_reannotation()
    print("Tardisphaera Pass-2:", tard_p2["pass2_locked_cga_hits"])

    phages = run_inphared_phage_code_audit()
    print(f"Phage audit done in {phages['elapsed_s']}s. Recoded >=12 bits: {phages['n_recoded_ge12bits']}")
    for r in phages["top_40_recoded_phages"][:10]:
        print(f"  {r['id']:20s} {r['top_class']:14s} {r['top_mdl_bits']:7.1f}b {r['top_label']}")

    # Store compact summary (keep top_50 + all controls/outliers for prokaryotes, not giant dump)
    prok_compact = {
        "n_genomes": prok["n_genomes"],
        "elapsed_s": prok["elapsed_s"],
        "diamond_tsv": prok["diamond_tsv"],
        "top_50": prok["all_results"][:50],
        "controls_and_outliers": [
            r for r in prok["all_results"] if r["role"] != "stratified_panel"
        ],
        "stratified_panel_summary": {
            "n": sum(1 for r in prok["all_results"] if r["role"] == "stratified_panel"),
            "max_bits": max((r["top_mdl_bits"] for r in prok["all_results"] if r["role"] == "stratified_panel"), default=0.0),
            "n_ge_15_bits": sum(1 for r in prok["all_results"] if r["role"] == "stratified_panel" and r["top_mdl_bits"] >= 15.0),
            "n_ge_20_bits": sum(1 for r in prok["all_results"] if r["role"] == "stratified_panel" and r["top_mdl_bits"] >= 20.0),
        },
    }
    payload = {
        "total_elapsed_s": round(time.time() - t_all, 2),
        "prokaryotes": prok_compact,
        "tardisphaera_pass2": tard_p2,
        "inphared_phages": phages,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(f"Saved -> {OUT_PATH}")


if __name__ == "__main__":
    main()
