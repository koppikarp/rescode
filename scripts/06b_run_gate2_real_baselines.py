#!/usr/bin/env python3
"""
Gate 2 Real-Baseline & Frame-Aware Benchmark Suite (RESCODE v2.1).

Evaluates:
  - Gate 2A (Layer 1): RESCODE v2.1 vs. unmodified published Codetta (Shulgina & Eddy
    2021; Pfam-A_enone.hmm + HMMER 3.4) and the internal DIAMOND Triplet-LG ablation
    (`score_genome_triplet_ablation`) across a non-pseudoreplicated balanced panel of
    8 independent recoded clades (Stop->Sense, Sense->Sense, Sense->Stop) vs. 35
    negatives (5 hard negatives + 20 canonical GTDB bacteria/archaea + 10 canonical
    INPHARED phages), plus separate consistency/frameshift/Mollicute audit tables.
  - Gate 2B (Layer 2): RESCODE v2.1 (MAR flank masking, ddof=1 Godambe, composite MRF)
    vs. unmodified published OLGenie.pl + codon bootstrap (Nelson et al. 2020) and
    explicit 4D synonymous-rate conservation Z_4D across strictly frame-aware
    peer-reviewed conserved overlaps, separate prior-preprint overlaps, lineage-young
    boundary cases, 34 hard negatives, 3 negative-delta4D diagnostic loci (ZRAR, HYFB,
    SCPB), and 100 real-data exon-codon-reversed human decoys.

Writes results/gate2_v21_benchmarks.json.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import gzip
import json
import math
import os
import pickle
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rescode.alignments import project_diamond_hits_to_family_msas
from rescode.genetics import ALT_FRAMES, CODON_TO_IDX, CODONS, FRAME_TO_ID, STD_CODE
from rescode.mdl_code import (
    parse_diamond_hits_grouped,
    read_fasta_any,
    score_genome_code_residuals,
    score_genome_triplet_ablation,
)
from rescode.mdl_dual import (
    make_exon_codon_reversed_decoy,
    scan_alignment_all_frames,
    scan_prok_family_with_subarch,
)

RESULTS_DIR = ROOT / "results"
CACHE_DIR = RESULTS_DIR / "cache"
CODETTA_DIR = ROOT / "third_party" / "codetta"
CODETTA_PY = CODETTA_DIR / "codetta.py"
CODETTA_RUNS = CACHE_DIR / "codetta_runs"
CODETTA_FASTAS = CODETTA_RUNS / "fastas"
OLGENIE_PL = ROOT / "third_party" / "OLGenie" / "OLGenie.pl"
SHARED = Path("/Users/pratik/Development/Sequencing/shared_data")
C5_DATA = Path("/Users/pratik/Development/Sequencing/c5mtase-plus1-overprint/data")
UV_BIN = "/opt/homebrew/bin/uv"

# Exact verified mapping from RESCODE frame labels to unmodified OLGenie.pl --frame flags:
# +1 (b1_t, b2_t, b0_{t+1}) = ss13; +2 (b2_t, b0_{t+1}, b1_{t+1}) = ss12;
# -0 revcomp(c_t) = sas13; -1 revcomp(+2) = sas12; -2 revcomp(+1) = sas11.
RESCODE_TO_OLGENIE = {
    "+1": "ss13",
    "+2": "ss12",
    "-0": "sas13",
    "-1": "sas12",
    "-2": "sas11",
}


# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------

def compute_roc_pr_auc(y_true: Sequence[int], y_score: Sequence[float]) -> Dict[str, float]:
    """Compute exact ROC-AUC (average rank ties) and step-interpolated PR-AUC."""
    yt = np.asarray(y_true, dtype=np.int32)
    ys = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))
    if n_pos == 0 or n_neg == 0:
        return {"roc_auc": float("nan"), "pr_auc": float("nan"), "n_pos": n_pos, "n_neg": n_neg}

    ranks = stats.rankdata(ys, method="average")
    roc_auc = float((np.sum(ranks[yt == 1]) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))

    order = np.argsort(-ys, kind="mergesort")
    ys_sorted = ys[order]
    yt_sorted = yt[order]
    distinct_idx = np.where(np.diff(ys_sorted) != 0)[0]
    thresh_idx = np.r_[distinct_idx, ys_sorted.size - 1]
    tp = np.cumsum(yt_sorted == 1)[thresh_idx]
    fp = np.cumsum(yt_sorted == 0)[thresh_idx]
    prec = tp / np.maximum(1, tp + fp)
    rec = tp / n_pos
    rec_prev = np.concatenate([[0.0], rec[:-1]])
    pr_auc = float(np.sum((rec - rec_prev) * prec))
    return {"roc_auc": round(roc_auc, 4), "pr_auc": round(pr_auc, 4), "n_pos": n_pos, "n_neg": n_neg}


def _git_commit(repo_dir: Path) -> str:
    try:
        r = subprocess.run(["git", "-C", str(repo_dir), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5)
        return r.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# Gate 2A: Real Codetta runner & parser
# ---------------------------------------------------------------------------

def parse_codetta_out(out_path: Path) -> Dict[str, object]:
    """Parse Codetta .out file for discrete reassignments and continuous log-odds (bits)."""
    lines = out_path.read_text(errors="ignore").splitlines()
    shifted: List[str] = []
    codon_calls: Dict[str, Tuple[str, str, int, int]] = {}
    in_calls = False
    in_logp = False
    aa_headers: List[str] = []
    std_map: Dict[str, str] = {}

    for l in lines:
        if l.startswith("# codon   inference"):
            in_calls = True
            continue
        if in_calls:
            if l.startswith("#"):
                in_calls = False
            else:
                parts = l.split()
                if len(parts) >= 6:
                    cod, inf, std, diff, na, nu = parts[0], parts[1], parts[2], parts[3], int(parts[4]), int(parts[5])
                    codon_calls[cod] = (inf, std, na, nu)
                    std_map[cod] = "*" if std == "*" else std
                    if diff == "Y":
                        shifted.append(f"{cod}:{std}->{inf}")
        if l.startswith("# codon      logP("):
            aa_headers = re.findall(r"logP\(([^)]+)\)", l)
            in_logp = True
            continue
        if in_logp and l.startswith("#"):
            in_logp = False

    max_stop2s_bits = 0.0
    max_s2s_bits = 0.0
    top_stop2s_label = ""
    top_s2s_label = ""

    in_logp = False
    for l in lines:
        if l.startswith("# codon      logP("):
            in_logp = True
            continue
        if in_logp:
            if l.startswith("#"):
                break
            parts = l.split()
            if len(parts) < 22:
                continue
            cod = parts[0].upper()
            vals = [float(x) for x in parts[1:22]]
            lp_by_aa = dict(zip(aa_headers, vals))
            std_aa = std_map.get(cod, STD_CODE.table.get(cod, "?"))
            if std_aa == "*":
                lp_null = lp_by_aa.get("?", -3.0445)
                for aa in aa_headers:
                    if aa == "?":
                        continue
                    b = (lp_by_aa[aa] - lp_null) / math.log(2.0)
                    if b > max_stop2s_bits:
                        max_stop2s_bits = b
                        top_stop2s_label = f"{cod}:*->{aa}"
            elif std_aa in lp_by_aa:
                lp_std = lp_by_aa[std_aa]
                for aa in aa_headers:
                    if aa in ("?", std_aa):
                        continue
                    b = (lp_by_aa[aa] - lp_std) / math.log(2.0)
                    if b > max_s2s_bits:
                        max_s2s_bits = b
                        top_s2s_label = f"{cod}:{std_aa}->{aa}"

    max_bits = max(0.0, max_stop2s_bits, max_s2s_bits)
    top_cand = top_stop2s_label if max_stop2s_bits >= max_s2s_bits else top_s2s_label
    return {
        "codetta_shifted": shifted,
        "codetta_binary": len(shifted) > 0,
        "codetta_max_bits": round(float(max_bits), 3),
        "codetta_stop2s_bits": round(float(max(0.0, max_stop2s_bits)), 3),
        "codetta_s2s_bits": round(float(max(0.0, max_s2s_bits)), 3),
        "codetta_top_label": ",".join(shifted) if shifted else (top_cand or "none"),
    }


def _run_codetta_task(task: Tuple[str, str, str, int]) -> Tuple[str, Dict[str, object], float]:
    """Run unmodified codetta.py on one prepared FASTA file and parse outputs."""
    gid, fasta_path, mode_flag, local_jobs = task
    CODETTA_RUNS.mkdir(parents=True, exist_ok=True)
    suffix = mode_flag.replace("-", "") if mode_flag else "std"
    aln_pref = CODETTA_RUNS / f"{gid}_{suffix}.aln"
    out_file = CODETTA_RUNS / f"{gid}_{suffix}.out"
    t0 = time.perf_counter()
    if not out_file.exists() or out_file.stat().st_size == 0:
        cmd = [
            UV_BIN, "run", "--offline", "--with", "numpy", "--with", "scipy",
            "python3", str(CODETTA_PY), str(fasta_path),
        ]
        if mode_flag:
            cmd.append(mode_flag)
        cmd.extend(["--align_output", str(aln_pref), "--inference_output", str(out_file)])
        env = dict(os.environ)
        env["PYTHONPATH"] = str(CODETTA_DIR)
        env["CODETTA_LOCAL_JOBS"] = str(local_jobs)
        res = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"codetta.py failed on {gid}: {res.stderr[-800:]}")
    dt = time.perf_counter() - t0
    parsed = parse_codetta_out(out_file)
    return gid, parsed, round(dt, 2)


def run_gate2a(codetta_workers: int = 8) -> Dict[str, object]:
    print("\n" + "=" * 72)
    print("GATE 2A: RESCODE v2.1 vs. Real Codetta (HMMER 3.4 + Pfam-A_enone) & Triplet Ablation")
    print("=" * 72)

    CODETTA_FASTAS.mkdir(parents=True, exist_ok=True)
    panel_rows = list(csv.DictReader(open(SHARED / "panels" / "full_panel.tsv"), delimiter="\t"))
    panel_by_acc = {r["ncbi_acc"]: r for r in panel_rows}
    v1_code = json.load(open(RESULTS_DIR / "prok_phage_code_audit.json"))
    arf1_accs = v1_code["tardisphaera_pass2"]["arf1_accs"]

    print("Loading DIAMOND caches (prok + anomalous + published controls + INPHARED)...")
    prok_hits = parse_diamond_hits_grouped(CACHE_DIR / "prok_panel_sprot.tsv", split_prefix=True)
    prok_hits.update(parse_diamond_hits_grouped(CACHE_DIR / "gate2_anomalous_sprot.tsv", split_prefix=True))
    exp_tsv = CACHE_DIR / "gate3_expanded_prok_sprot.tsv"
    need_exp = {"GCA_965214965.1", "GCA_024275075.1", "GCA_040754215.1", "GCA_026989495.1"}
    if exp_tsv.exists() and any(g not in prok_hits for g in need_exp):
        exp_hits = parse_diamond_hits_grouped(exp_tsv, split_prefix=True)
        for gid_e in need_exp:
            if gid_e in exp_hits and gid_e not in prok_hits:
                prok_hits[gid_e] = exp_hits[gid_e]
    pub_hits = parse_diamond_hits_grouped(CACHE_DIR / "gate2_published_controls_sprot.tsv", split_prefix=True)
    phage_hits = parse_diamond_hits_grouped(CACHE_DIR / "inphared_5063_sprot.tsv", split_prefix=False)

    pub_dir = CACHE_DIR / "published_controls"

    # Non-pseudoreplicated balanced positives (1 representative per independent clade)
    pos_specs = [
        # (id, source_type, expected_class, mode_flag, gtdb_tax)
        ("GCA_000011445.1", "prok", "stop_to_sense (Mycoplasma TGA->W)", "", ""),
        ("GCA_000503875.1", "prok", "stop_to_sense (Absconditabacteria TGA->G)", "", ""),
        ("SVU28974", "phage", "stop_to_sense (Spiroplasma phage TGA->W)", "-v", ""),
        ("MG676224", "phage", "stop_to_sense (Aeromonas phage TAG->A/Q)", "-v", ""),
        ("GCA_002431755.1", "pub", "sense_to_sense (Enterosoma AGG->M)", "", ""),
        ("GCA_000182965.3", "pub", "sense_to_sense (Candida albicans CTG->S)", "", ""),
        ("NC_002254.1", "pub", "sense_to_sense/stop (Scenedesmus mtDNA AGG->A, TAG->L, TCA->*)", "-m", ""),
        (arf1_accs[0], "prok", "sense_to_stop (Tardisphaeraceae CGA->*)", "", ""),
    ]

    # Separate special-mechanism / taxonomy / sparse / confounder checks (not mixed into balanced AUC)
    special_specs = [
        ("GCA_965214965.1", "prok", "Mollicute MAG unannotated (o__CBDATW01)", "", panel_by_acc.get("GCA_965214965.1", {}).get("gtdb_taxonomy", "")),
        ("GCA_963931445.1", "prok", "frameshift (TANB77 CGG +1, Xu et al.)", "", ""),
        ("GCA_963931085.1", "prok", "frameshift (TANB77_UMGS1994 CGG +1, Xu et al.)", "", ""),
        ("GCA_024275075.1", "prok", "candidate TAG->E (c__JAJRXV01)", "", panel_by_acc.get("GCA_024275075.1", {}).get("gtdb_taxonomy", "")),
        ("GCA_040754215.1", "prok", "candidate TGA->C Sec cluster (g__JACPPY01)", "", panel_by_acc.get("GCA_040754215.1", {}).get("gtdb_taxonomy", "")),
        ("GCA_026989495.1", "prok", "high-GC AGG:R->K confounder (GC3=0.900)", "", panel_by_acc.get("GCA_026989495.1", {}).get("gtdb_taxonomy", "")),
        ("GCA_005237295.1", "prok", "slippage_neg (Buchnera polyA)", "", ""),
        ("GCA_001304615.2", "prok", "pyl_sparse (Methanosarcina Pyl)", "", ""),
        ("GCA_963663305.1", "prok", "gracilibacteria_check", "", ""),
    ]

    # 35 negatives: 5 hard negatives + 20 canonical GTDB bacteria/archaea + 10 canonical phages
    exclude_prok = {x[0] for x in pos_specs + special_specs} | set(arf1_accs) | {"GCA_029210625.1", "GCA_964031115.1"}
    canon_prok = sorted([
        a for a in prok_hits
        if a in panel_by_acc
        and panel_by_acc[a]["tier"] in ("bacteria_order_rep", "archaea_family_rep")
        and a not in exclude_prok
        and (SHARED / "genomes" / f"{a}.fna.gz").exists()
    ])[:20]

    hard_neg_phages = ["CP000031.2", "CP015418.1", "CP001312.1", "MH745368"]
    exclude_phages = set(hard_neg_phages) | {"SVU28974", "MG676224"} | set(x["id"] for x in v1_code["inphared_phages"]["top_40_recoded_phages"][:25])
    canon_phages = [gid for gid, h in sorted(phage_hits.items()) if gid not in exclude_phages and len(h) >= 5][:10]

    neg_specs = (
        [("GCA_029210625.1", "prok", "hard_neg_GC3_0.90", "", "")]
        + [(p, "phage", "hard_neg_phage_or_draft", "-v", "") for p in hard_neg_phages]
        + [(a, "prok", "canonical_gtdb", "", "") for a in canon_prok]
        + [(p, "phage", "canonical_inphared", "-v", "") for p in canon_phages]
    )

    all_specs = pos_specs + special_specs + neg_specs + [(a, "prok", "tardisphaera_arf1_rep", "", "") for a in arf1_accs[1:]]

    # Prepare decompressed FASTAs cleanly for Codetta and RESCODE contig ORF stats
    need_phages = {x[0] for x in all_specs if x[1] == "phage"}
    phage_contigs: Dict[str, Dict[str, str]] = {}
    inph_fna = SHARED / "phages" / "inphared_genomes.fasta.gz"
    cur_id = None
    buf: List[str] = []
    with gzip.open(inph_fna, "rt", errors="ignore") as f:
        for line in f:
            if line.startswith(">"):
                if cur_id is not None:
                    phage_contigs[cur_id] = {cur_id: "".join(buf)}
                pid = line[1:].strip().split()[0]
                if pid in need_phages:
                    cur_id = pid
                    buf = []
                else:
                    cur_id = None
            elif cur_id is not None:
                buf.append(line.strip())
        if cur_id is not None:
            phage_contigs[cur_id] = {cur_id: "".join(buf)}

    codetta_tasks: List[Tuple[str, str, str]] = []
    fasta_path_map: Dict[str, Path] = {}
    contigs_map: Dict[str, Dict[str, str]] = {}

    for gid, src, _, mflag, _ in all_specs:
        if src == "pub":
            fp = pub_dir / f"{gid}.fna"
            fasta_path_map[gid] = fp
            contigs_map[gid] = read_fasta_any(fp)
        elif src == "prok":
            gz = SHARED / "genomes" / f"{gid}.fna.gz"
            contigs_map[gid] = read_fasta_any(gz)
            out_fa = CODETTA_FASTAS / f"{gid}.fna"
            if not out_fa.exists() or out_fa.stat().st_size == 0:
                with gzip.open(gz, "rt", errors="ignore") as fi, open(out_fa, "w") as fo:
                    for line in fi:
                        fo.write(line)
            fasta_path_map[gid] = out_fa
        else:
            out_fa = CODETTA_FASTAS / f"{gid}.fna"
            contigs_map[gid] = phage_contigs[gid]
            if not out_fa.exists() or out_fa.stat().st_size == 0:
                with open(out_fa, "w") as fo:
                    for cid, seq in phage_contigs[gid].items():
                        fo.write(f">{cid}\n{seq}\n")
            fasta_path_map[gid] = out_fa
        # Run Codetta on all balanced positives, 35 negatives, special controls, plus arf1_accs[0]
        if gid not in arf1_accs[1:]:
            codetta_tasks.append((gid, str(fasta_path_map[gid]), mflag))

    large_tasks: List[Tuple[str, str, str, int]] = []
    small_tasks: List[Tuple[int, Tuple[str, str, str, int]]] = []
    for gid, fp, mflag in codetta_tasks:
        sz = Path(fp).stat().st_size
        if sz > 5_000_000:
            large_tasks.append((gid, fp, mflag, codetta_workers))
        else:
            small_tasks.append((sz, (gid, fp, mflag, 1)))
    large_tasks.sort(key=lambda t: Path(t[1]).stat().st_size, reverse=True)
    small_tasks_sorted = [t for _, t in sorted(small_tasks, key=lambda x: -x[0])]

    print(
        f"Running codetta.py on {len(codetta_tasks)} genomes "
        f"({len(large_tasks)} large >5MB sequential w/ {codetta_workers} piece workers, "
        f"{len(small_tasks_sorted)} <=5MB parallel w/ {codetta_workers} workers)..."
    )
    t_cod_start = time.time()
    codetta_res: Dict[str, Dict[str, object]] = {}
    codetta_times: Dict[str, float] = {}

    for t in large_tasks:
        gid, parsed, dt = _run_codetta_task(t)
        codetta_res[gid] = parsed
        codetta_times[gid] = dt
        print(f"  Codetta [large] done {gid:18s} ({dt:6.1f}s): bin={parsed['codetta_binary']} max={parsed['codetta_max_bits']:6.2f}b {parsed['codetta_top_label']}", flush=True)

    with concurrent.futures.ProcessPoolExecutor(max_workers=codetta_workers) as ex:
        futs = [ex.submit(_run_codetta_task, t) for t in small_tasks_sorted]
        for fut in concurrent.futures.as_completed(futs):
            gid, parsed, dt = fut.result()
            codetta_res[gid] = parsed
            codetta_times[gid] = dt
            print(f"  Codetta done {gid:18s} ({dt:6.1f}s): bin={parsed['codetta_binary']} max={parsed['codetta_max_bits']:6.2f}b {parsed['codetta_top_label']}", flush=True)
    print(f"Codetta total wall clock: {time.time() - t_cod_start:.1f}s")

    def _eval_one(gid: str, src: str, role: str, gtdb_tax: str = "") -> dict:
        if src == "pub":
            hits = pub_hits.get(gid, [])
            min_cod = 200 if gid == "NC_002254.1" else 1000
        elif src == "prok":
            hits = prok_hits.get(gid, [])
            min_cod = 1000
        else:
            hits = phage_hits.get(gid, [])
            min_cod = 200

        ctgs = contigs_map.get(gid)
        r_v2 = score_genome_code_residuals(gid, hits, contigs=ctgs, min_aligned_codons=min_cod)
        r_abl = score_genome_triplet_ablation(gid, hits, min_aligned_codons=min_cod)
        c_res = codetta_res.get(gid, {})
        row = {
            "id": gid,
            "source": src,
            "role": role,
            "gc3": r_v2["gc3"],
            "tot_aligned_codons": r_v2["tot_aligned_codons"],
            "v2_bits": r_v2["top_mdl_bits"],
            "v2_class": r_v2["top_class"],
            "v2_label": r_v2["top_label"],
            "v2_s2stop_bits": r_v2["s2stop_mdl_bits"],
            "v2_stop2s_bits": r_v2["stop2s_mdl_bits"],
            "v2_s2s_bits": r_v2["s2s_mdl_bits"],
            "v2_fs_bits": r_v2["fs_mdl_bits"],
            "ablation_triplet_lg_bits": r_abl["top_bits"],
            "ablation_triplet_lg_label": r_abl["top_label"],
            "codetta_runtime_s": codetta_times.get(gid),
            **c_res,
        }
        if gtdb_tax:
            row["gtdb_taxonomy"] = gtdb_tax
        return row

    balanced_pos = [_eval_one(g, s, r, t) for g, s, r, _, t in pos_specs]
    special_rows = [_eval_one(g, s, r, t) for g, s, r, _, t in special_specs]
    neg_rows = [_eval_one(g, s, r, t) for g, s, r, _, t in neg_specs]
    tardi_13 = [_eval_one(a, "prok", "tardisphaeraceae_arf1") for a in arf1_accs]

    pos_no_s2stop = [x for x in balanced_pos if x["id"] != arf1_accs[0]]
    auc_8 = {
        "rescode_v21": compute_roc_pr_auc([1] * len(balanced_pos) + [0] * len(neg_rows), [x["v2_bits"] for x in balanced_pos + neg_rows]),
        "codetta_real_max_bits": compute_roc_pr_auc([1] * len(balanced_pos) + [0] * len(neg_rows), [x["codetta_max_bits"] for x in balanced_pos + neg_rows]),
        "diamond_triplet_lg_ablation": compute_roc_pr_auc([1] * len(balanced_pos) + [0] * len(neg_rows), [x["ablation_triplet_lg_bits"] for x in balanced_pos + neg_rows]),
    }
    auc_7_codetta_domain = {
        "rescode_v21": compute_roc_pr_auc([1] * len(pos_no_s2stop) + [0] * len(neg_rows), [x["v2_bits"] for x in pos_no_s2stop + neg_rows]),
        "codetta_real_max_bits": compute_roc_pr_auc([1] * len(pos_no_s2stop) + [0] * len(neg_rows), [x["codetta_max_bits"] for x in pos_no_s2stop + neg_rows]),
        "diamond_triplet_lg_ablation": compute_roc_pr_auc([1] * len(pos_no_s2stop) + [0] * len(neg_rows), [x["ablation_triplet_lg_bits"] for x in pos_no_s2stop + neg_rows]),
    }
    highgc_conf_rows = [x for x in special_rows if x["id"] == "GCA_026989495.1"]
    neg_plus_highgc = neg_rows + highgc_conf_rows
    auc_8_with_highgc_confounder = {
        "rescode_v21": compute_roc_pr_auc([1] * len(balanced_pos) + [0] * len(neg_plus_highgc), [x["v2_bits"] for x in balanced_pos + neg_plus_highgc]),
        "codetta_real_max_bits": compute_roc_pr_auc([1] * len(balanced_pos) + [0] * len(neg_plus_highgc), [x["codetta_max_bits"] for x in balanced_pos + neg_plus_highgc]),
        "diamond_triplet_lg_ablation": compute_roc_pr_auc([1] * len(balanced_pos) + [0] * len(neg_plus_highgc), [x["ablation_triplet_lg_bits"] for x in balanced_pos + neg_plus_highgc]),
    }

    binary_metrics = {
        "rescode_ge12b_sens_8": round(float(np.mean([x["v2_bits"] >= 12.0 for x in balanced_pos])), 4),
        "rescode_ge12b_spec_35": round(float(np.mean([x["v2_bits"] < 12.0 for x in neg_rows])), 4),
        "codetta_prob0.9999_sens_8": round(float(np.mean([x["codetta_binary"] for x in balanced_pos])), 4),
        "codetta_prob0.9999_sens_7_codetta_domain": round(float(np.mean([x["codetta_binary"] for x in pos_no_s2stop])), 4),
        "codetta_prob0.9999_spec_35": round(float(np.mean([not x["codetta_binary"] for x in neg_rows])), 4),
        "hard_neg_max_v2_bits": max(x["v2_bits"] for x in neg_rows[:5]),
        "hard_neg_max_codetta_bits": max(x["codetta_max_bits"] for x in neg_rows[:5]),
        "tardisphaeraceae_13_rescode_recall_12b": round(float(np.mean([x["v2_bits"] >= 12.0 for x in tardi_13])), 4),
    }

    print("\n--- Gate 2A Non-Pseudoreplicated Balanced Positives (8 Clades) ---")
    for x in balanced_pos:
        print(f"  {x['id']:16s} v2={x['v2_bits']:8.2f}b ({x['v2_label']}) | Codetta={x['codetta_max_bits']:7.2f}b bin={x['codetta_binary']} ({x['codetta_top_label']}) | Abl={x['ablation_triplet_lg_bits']:8.2f}b")
    print("\n--- Gate 2A Hard Negatives (n=5) ---")
    for x in neg_rows[:5]:
        print(f"  {x['id']:16s} v2={x['v2_bits']:6.2f}b ({x['v2_label']}) | Codetta={x['codetta_max_bits']:6.2f}b bin={x['codetta_binary']}")
    print("\n--- Gate 2A Special / Mollicute / Frameshift Controls ---")
    for x in special_rows:
        print(f"  {x['id']:16s} ({x['role']}) v2={x['v2_bits']:7.2f}b ({x['v2_label']}) | Codetta={x['codetta_max_bits']:7.2f}b bin={x['codetta_binary']}")
    print("\n--- Gate 2A AUCs & Binary Summary ---")
    print(json.dumps({"auc_8_clades": auc_8, "auc_7_codetta_domain": auc_7_codetta_domain, "binary": binary_metrics}, indent=2))

    return {
        "balanced_positives_8": balanced_pos,
        "negatives_35": neg_rows,
        "special_and_taxonomic_audits": special_rows,
        "tardisphaeraceae_13_consistency": tardi_13,
        "auc_8_clades": auc_8,
        "auc_7_codetta_domain": auc_7_codetta_domain,
        "auc_8_with_highgc_confounder": auc_8_with_highgc_confounder,
        "binary_metrics": binary_metrics,
    }


# ---------------------------------------------------------------------------
# Gate 2B: Real OLGenie.pl + Z_4D + RESCODE v2.1 (frame-aware)
# ---------------------------------------------------------------------------

def _run_real_olgenie_interval(
    seq_codons: np.ndarray,
    c_s: int,
    c_e: int,
    frame_label: str,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """Run unmodified third_party/OLGenie/OLGenie.pl and exact OLGenie_bootstrap.R statistic."""
    n_sp, n_cod = seq_codons.shape
    c_s = max(0, int(c_s))
    c_e = min(n_cod, int(c_e))
    if c_e - c_s < 10 or n_sp < 3:
        return {"olgenie_z": 0.0, "dn_ds_ratio": 1.0, "olgenie_p": 1.0, "n_cod_used": 0}

    olg_frame = RESCODE_TO_OLGENIE[frame_label]
    mat = seq_codons[:, c_s:c_e]

    with tempfile.TemporaryDirectory() as td:
        fa = Path(td) / "in.fa"
        out = Path(td) / "out.tsv"
        with open(fa, "w") as f:
            for s in range(n_sp):
                seq = "".join(CODONS[int(c)] if 0 <= int(c) < 64 else "---" for c in mat[s])
                f.write(f">sp{s}\n{seq}\n")
        res = subprocess.run(
            ["/usr/bin/perl", str(OLGENIE_PL), f"--fasta_file={fa}", f"--frame={olg_frame}", f"--output_file={out}"],
            capture_output=True, text=True,
        )
        if res.returncode != 0 or not out.exists():
            return {"olgenie_z": 0.0, "dn_ds_ratio": 1.0, "olgenie_p": 1.0, "n_cod_used": 0}
        rows = out.read_text().splitlines()

    if len(rows) < 2:
        return {"olgenie_z": 0.0, "dn_ds_ratio": 1.0, "olgenie_p": 1.0, "n_cod_used": 0}

    hdr = rows[0].split("\t")
    col_i = {h: i for i, h in enumerate(hdr)}
    min_def = 6 if n_sp >= 6 else max(2, n_sp)

    nn_s, sn_s, ns_s, ss_s = [], [], [], []
    nn_d, sn_d, ns_d, ss_d = [], [], [], []
    for line in rows[1:]:
        p = line.split("\t")
        if len(p) < len(hdr):
            continue
        ndef = int(float(p[col_i["num_defined_seqs"]]))
        if ndef < min_def:
            continue
        nn_s.append(float(p[col_i["NN_sites"]]))
        sn_s.append(float(p[col_i["SN_sites"]]))
        ns_s.append(float(p[col_i["NS_sites"]]))
        ss_s.append(float(p[col_i["SS_sites"]]))
        nn_d.append(float(p[col_i["NN_diffs"]]))
        sn_d.append(float(p[col_i["SN_diffs"]]))
        ns_d.append(float(p[col_i["NS_diffs"]]))
        ss_d.append(float(p[col_i["SS_diffs"]]))

    m = len(nn_s)
    if m < 5:
        return {"olgenie_z": 0.0, "dn_ds_ratio": 1.0, "olgenie_p": 1.0, "n_cod_used": m}

    nn_s_a, ns_s_a = np.asarray(nn_s), np.asarray(ns_s)
    sn_s_a, ss_s_a = np.asarray(sn_s), np.asarray(ss_s)
    nn_d_a, ns_d_a = np.asarray(nn_d), np.asarray(ns_d)
    sn_d_a, ss_d_a = np.asarray(sn_d), np.asarray(ss_d)

    # Exact OLGenie_bootstrap.R ORF2 selection rule (line 295)
    use_nn_ns = min(np.sum(nn_s_a), np.sum(ns_s_a)) > min(np.sum(sn_s_a), np.sum(ss_s_a))
    n_sites = nn_s_a if use_nn_ns else sn_s_a
    s_sites = ns_s_a if use_nn_ns else ss_s_a
    n_diffs = nn_d_a if use_nn_ns else sn_d_a
    s_diffs = ns_d_a if use_nn_ns else ss_d_a

    tot_ns = float(np.sum(n_sites))
    tot_ss = float(np.sum(s_sites))
    if tot_ns < 5.0 or tot_ss < 5.0:
        return {"olgenie_z": 0.0, "dn_ds_ratio": 1.0, "olgenie_p": 1.0, "n_cod_used": m}

    dn_obs = float(np.sum(n_diffs)) / tot_ns
    ds_obs = float(np.sum(s_diffs)) / tot_ss
    diff_obs = dn_obs - ds_obs

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, m, size=(n_boot, m))
    dn_b = np.sum(n_diffs[idx], axis=1) / np.maximum(1e-12, np.sum(n_sites[idx], axis=1))
    ds_b = np.sum(s_diffs[idx], axis=1) / np.maximum(1e-12, np.sum(s_sites[idx], axis=1))
    diff_b = dn_b - ds_b
    se = float(np.std(diff_b, ddof=1))
    if se <= 1e-12:
        return {"olgenie_z": 0.0, "dn_ds_ratio": 1.0, "olgenie_p": 1.0, "n_cod_used": m}

    # Positive Z corresponds to dN < dS (purifying selection in ORF2)
    z = -diff_obs / se
    p_two = float(2.0 * stats.norm.sf(abs(z)))
    ratio = dn_obs / max(1e-6, ds_obs)
    return {
        "olgenie_z": round(float(z), 3),
        "dn_ds_ratio": round(float(ratio), 4),
        "olgenie_p": float(f"{p_two:.3e}"),
        "n_cod_used": m,
    }


def score_z4d(seq_codons: np.ndarray, c_s: int, c_e: int) -> Dict[str, float]:
    """Explicit 4D synonymous-rate conservation Z-score (internal Z_4D comparator)."""
    n_sp, n_cod = seq_codons.shape
    ref = seq_codons[0]
    in_n = in_c = out_n = out_c = 0.0
    for t in range(n_cod):
        cr = int(ref[t])
        if cr < 0 or cr >= 64 or not STD_CODE.is_4d[cr]:
            continue
        aa0 = int(STD_CODE.aa_int_by_idx[cr])
        col = seq_codons[1:, t]
        valid = col >= 0
        if int(np.sum(valid)) < 4:
            continue
        syn_mask = valid & (STD_CODE.aa_int_by_idx[np.maximum(0, col)] == aa0)
        if int(np.sum(syn_mask)) < 4:
            continue
        frac_cons = float(np.mean(col[syn_mask] == cr))
        if c_s <= t < c_e:
            in_n += 1.0
            in_c += frac_cons
        else:
            out_n += 1.0
            out_c += frac_cons
    if in_n < 5.0 or out_n < 10.0:
        return {"z_4d": 0.0, "d4d_in_ratio": 1.0}
    p_in = in_c / in_n
    p_out = out_c / out_n
    var_pool = max(1e-9, p_out * (1.0 - p_out) / in_n + p_out * (1.0 - p_out) / out_n)
    z = (p_in - p_out) / math.sqrt(var_pool)
    return {"z_4d": round(float(z), 3), "d4d_in_ratio": round(float((1.0 - p_in) / max(1e-4, 1.0 - p_out)), 4)}


def _is_alt_stop(c: int, c_next: int, frame_label: str) -> bool:
    if frame_label == "-0":
        return bool(STD_CODE.single_stop_m0[c])
    return bool(STD_CODE.pair_stop[FRAME_TO_ID[frame_label], c, c_next])


def _longest_stop_free(seq_codons: np.ndarray, fr: str, min_len: int = 35) -> Optional[Tuple[int, int]]:
    ref = seq_codons[0]
    n_cod = seq_codons.shape[1]
    lim = n_cod - (1 if fr != "-0" else 0)
    best_s = best_e = cur_s = 0
    for t in range(lim):
        c = int(ref[t])
        cn = int(ref[t + 1]) if fr != "-0" else 0
        if c < 0 or c >= 64 or (fr != "-0" and (cn < 0 or cn >= 64)) or _is_alt_stop(c, cn, fr):
            if t - cur_s > best_e - best_s:
                best_s, best_e = cur_s, t
            cur_s = t + 1
    if lim - cur_s > best_e - best_s:
        best_s, best_e = cur_s, lim
    return (best_s, best_e) if (best_e - best_s >= min_len) else None


def _eval_dual_entry(item: Tuple[str, str, Optional[str], np.ndarray, Optional[List[str]], Optional[list], bool]) -> dict:
    grp, name, truth_frame, mat, species, exon_bounds, is_prok = item
    t0 = time.perf_counter()
    if is_prok:
        hits = scan_prok_family_with_subarch(mat, min_len=35, min_lambda_star=-10.0)
        if not hits:
            hits = scan_alignment_all_frames(mat, min_len=35, min_lambda_star=-10.0, allow_sparse_stops=True)
    else:
        hits = scan_alignment_all_frames(
            mat, min_len=35, min_lambda_star=-10.0, allow_sparse_stops=True,
            species_names=species, exon_bounds=exon_bounds,
        )
    dt_v2 = (time.perf_counter() - t0) * 1000.0

    best_any = hits[0] if hits else None
    best_by_fr: Dict[str, dict] = {}
    for h in hits:
        fr = h["frame"]
        if fr not in best_by_fr or h["lambda_star"] > best_by_fr[fr]["lambda_star"]:
            best_by_fr[fr] = h

    # For ground-truth positives, evaluate frame-aware score in truth_frame; also track blind max
    best_truth = best_by_fr.get(truth_frame) if truth_frame else best_any

    # Candidate intervals for external OLGenie.pl & Z_4D (timed separately)
    eval_cands_any: List[Tuple[str, int, int]] = []
    for fr in ALT_FRAMES:
        if fr in best_by_fr:
            eval_cands_any.append((fr, int(best_by_fr[fr]["c_start"]), int(best_by_fr[fr]["c_end"])))
        lsf = _longest_stop_free(mat, fr, min_len=35)
        if lsf is not None:
            eval_cands_any.append((fr, lsf[0], lsf[1]))
    eval_cands_any = list(dict.fromkeys(eval_cands_any))

    olg_by_fr: Dict[str, dict] = {}
    t1 = time.perf_counter()
    for fr, cs, ce in eval_cands_any:
        o = _run_real_olgenie_interval(mat, cs, ce, fr)
        if fr not in olg_by_fr or o["olgenie_z"] > olg_by_fr[fr]["olgenie_z"]:
            olg_by_fr[fr] = {"frame": fr, "c_s": cs, "c_e": ce, **o}
    dt_base = (time.perf_counter() - t1) * 1000.0

    z4d_by_fr: Dict[str, dict] = {}
    t2 = time.perf_counter()
    for fr, cs, ce in eval_cands_any:
        z = score_z4d(mat, cs, ce)
        if fr not in z4d_by_fr or z["z_4d"] > z4d_by_fr[fr]["z_4d"]:
            z4d_by_fr[fr] = {"frame": fr, "c_s": cs, "c_e": ce, **z}
    dt_z4d = (time.perf_counter() - t2) * 1000.0

    olg_any = max(olg_by_fr.values(), key=lambda d: d["olgenie_z"], default={"olgenie_z": 0.0})
    z4d_any = max(z4d_by_fr.values(), key=lambda d: d["z_4d"], default={"z_4d": 0.0})

    if truth_frame:
        olg_eval = olg_by_fr.get(truth_frame, {"olgenie_z": 0.0, "dn_ds_ratio": 1.0, "olgenie_p": 1.0})
        z4d_eval = z4d_by_fr.get(truth_frame, {"z_4d": 0.0, "d4d_in_ratio": 1.0})
    else:
        olg_eval = olg_any
        z4d_eval = z4d_any

    return {
        "group": grp,
        "name": name,
        "truth_frame": truth_frame,
        "n_sp": int(mat.shape[0]),
        "len_cod": int(mat.shape[1]),
        # Primary evaluation score (frame-aware for truth-known positives, max-across-5-frames for negatives/decoys)
        "v21_lambda_star": round(float(best_truth["lambda_star"]), 3) if best_truth else 0.0,
        "v21_frame": best_truth["frame"] if best_truth else None,
        "v21_interval": [int(best_truth["c_start"]), int(best_truth["c_end"])] if best_truth else None,
        "v21_mrf_bits": round(float(best_truth["ell_mrf_bits"]), 3) if best_truth else 0.0,
        "v21_ctmc_eff_bits": round(float(best_truth["ctmc_eff_llr_bits"]), 3) if best_truth else 0.0,
        "v21_godambe": round(float(best_truth.get("godambe_scale", 1.0)), 3) if best_truth else 1.0,
        "v21_z_block": round(float(best_truth.get("z_block", 0.0)), 3) if best_truth else 0.0,
        "v21_delta_4d": round(float(best_truth.get("delta_4d", 0.0)), 4) if best_truth else 0.0,
        # Blind max across all 5 frames (respecting Theorem 2 shadow de-prioritization)
        "v21_blind_max_lambda_star": round(float(best_any["lambda_star"]), 3) if best_any else 0.0,
        "v21_blind_frame": best_any["frame"] if best_any else None,
        "v21_blind_is_shadow": bool(best_any.get("is_shadow", False)) if best_any else False,
        # Real OLGenie.pl & explicit Z_4D
        "olgenie_z": float(olg_eval.get("olgenie_z", 0.0)),
        "olgenie_blind_max_z": float(olg_any.get("olgenie_z", 0.0)),
        "olgenie_blind_frame": olg_any.get("frame"),
        "olgenie_detail": olg_eval,
        "z_4d": float(z4d_eval.get("z_4d", 0.0)),
        "z_4d_blind_max": float(z4d_any.get("z_4d", 0.0)),
        "runtime_v21_ms": round(dt_v2, 2),
        "runtime_base_ms": round(dt_base, 2),
        "runtime_z4d_ms": round(dt_z4d, 2),
    }


def _mafft_msa_codons(recs: List[dict]) -> np.ndarray:
    seen = set()
    uniq = []
    for r in recs:
        if r["acc"] not in seen and len(r.get("hnt", "")) >= 600:
            seen.add(r["acc"])
            uniq.append(r)
    with tempfile.TemporaryDirectory() as td:
        faa = Path(td) / "in.faa"
        with open(faa, "w") as f:
            for r in uniq:
                f.write(f">{r['acc']}\n{r['hprot']}\n")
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
        aseq = seqs[r["acc"]]
        hnt = r["hnt"].upper()
        ci = 0
        for col, ch in enumerate(aseq):
            if ch != "-":
                if 3 * ci + 3 <= len(hnt):
                    mat[ri, col] = CODON_TO_IDX.get(hnt[3 * ci : 3 * ci + 3], -1)
                ci += 1
    keep = np.where((mat[0] >= 0) & (np.mean(mat >= 0, axis=0) >= 0.70))[0]
    return mat[:, keep]


def _norm_eb(eb):
    if not eb:
        return None
    # gate2_human_panel.pkl stores codon 2-tuples (cs_cod, ce_cod); convert to nt 3-tuples
    return [
        (int(x[0]), int(x[1]), str(x[2])) if len(x) >= 3 else (3 * int(x[0]), 3 * int(x[1]), "")
        for x in eb
    ]


def run_gate2b(workers: int = 6) -> Dict[str, object]:
    print("\n" + "=" * 72)
    print("GATE 2B: Frame-Aware Layer 2 vs. Real OLGenie.pl + Explicit Z_4D")
    print("=" * 72)

    h_cache = pickle.load(open(CACHE_DIR / "gate2_human_panel.pkl", "rb"))
    targets = h_cache["targets"]
    xbp1_rec = pickle.load(open(CACHE_DIR / "xbp1_rec.pkl", "rb"))
    targets["XBP1"] = [xbp1_rec]
    decoys_raw = h_cache["decoys"][:100]

    # Exact target truth frames: FUS altFUS is +1 relative to canonical FUS CDS
    human_truth = {
        "POLG": "+2",
        "HEXD": "+2",
        "XBP1": "+1",
        "PRRC2A": "+2",
        "PRRC2B": "+2",
        "FUS": "+1",
        "CDKN2A": "+1",
        "ATXN1": "+1",
        "PRNP": "+1",
        "GNAS": "+1",
    }

    items: List[Tuple[str, str, Optional[str], np.ndarray, Optional[List[str]], Optional[list], bool]] = []

    human_groups = [
        ("pub_conserved_human", ["POLG", "HEXD", "XBP1"]),
        ("preprint_conserved_human", ["PRRC2A", "PRRC2B"]),
        ("pub_boundary_human", ["FUS", "CDKN2A", "ATXN1", "PRNP", "GNAS"]),
        ("hard_neg_cis_rna", ["SRSF3", "TRA2B", "NOVA1", "PTBP2", "RBM39", "CLK1", "GRIA2", "NEIL1", "AZIN1"]),
        ("hard_neg_exon1_cpg", ["FAM174B", "FLVCR1", "TMTC1", "ADAMTS1", "KLHL11", "LRCH2", "SVEP1"]),
        ("hard_neg_anti_readthrough", ["ABI2", "AMBN", "PRRC2C", "ZNF781", "ENSG00000255835", "LEFTY1"]),
    ]

    for grp, genes in human_groups:
        for g in genes:
            if g not in targets:
                continue
            recs_sorted = sorted(targets[g], key=lambda r: (len(r["species"]) >= 16, r["seq_codons"].shape[1], len(r["species"])), reverse=True)
            rec = recs_sorted[0]
            if g == "PRRC2A":
                for c in targets[g]:
                    if c["tx_id"].startswith("ENST00000454306") or c["tx_id"].startswith("ENST00000376033"):
                        rec = c
                        break
            items.append((grp, g, human_truth.get(g), rec["seq_codons"], rec["species"], _norm_eb(rec.get("exon_bounds")), False))

    print("Projecting phage & prokaryotic family MSAs...")
    phage_hits = parse_diamond_hits_grouped(CACHE_DIR / "inphared_5063_sprot.tsv", split_prefix=False)
    phage_msas = project_diamond_hits_to_family_msas(phage_hits, min_genomes=5, min_pident=25.0, min_cov_frac=0.35, min_len_aa=80)
    phage_sseq = project_diamond_hits_to_family_msas(phage_hits, min_genomes=5, min_pident=25.0, min_cov_frac=0.35, min_len_aa=80, group_by_gene_prefix=False)

    prok_hits = parse_diamond_hits_grouped(CACHE_DIR / "prok_panel_sprot.tsv", split_prefix=True)
    prok_msas = project_diamond_hits_to_family_msas(prok_hits, min_genomes=8)
    prok_msas_l = project_diamond_hits_to_family_msas(prok_hits, min_genomes=5, min_pident=25.0, min_cov_frac=0.35, min_len_aa=80)
    for k, v in prok_msas_l.items():
        prok_msas.setdefault(k, v)

    for grp, fam, truth_fr, md, key in [
        ("pub_conserved_phage", "SPAN1_BPT7", "+1", phage_sseq, "sp|P03803|SPAN1_BPT7"),
        ("pub_conserved_phage", "SPAN1_BPT3", "+1", phage_sseq, "sp|P10305|SPAN1_BPT3"),
        ("pub_conserved_phage", "SPAN1_BPP22", "+1", phage_sseq, "sp|P13583|SPAN1_BPP22"),
        ("hard_neg_phage", "VG28", None, phage_msas, "VG28"),
        ("hard_neg_phage", "VG20", None, phage_msas, "VG20"),
        ("hard_neg_phage", "VG26", None, phage_msas, "VG26"),
        ("hard_neg_phage", "VG06", None, phage_msas, "VG06"),
        ("hard_neg_phage", "CAPSD", None, phage_msas, "CAPSD"),
        ("hard_neg_prok", "COBT", None, prok_msas, "COBT"),
        ("hard_neg_prok", "ARGJ", None, prok_msas, "ARGJ"),
        ("hard_neg_prok", "ATPG", None, prok_msas, "ATPG"),
        ("hard_neg_prok", "BFR", None, prok_msas, "BFR"),
        ("hard_neg_prok", "NIFK", None, prok_msas, "NIFK"),
        ("hard_neg_prok", "REX", None, prok_msas, "REX"),
        ("diag_neg_delta4d_prok", "ZRAR", None, prok_msas, "ZRAR"),
        ("diag_neg_delta4d_prok", "HYFB", None, prok_msas, "HYFB"),
        ("diag_neg_delta4d_prok", "SCPB", None, prok_msas, "SCPB"),
    ]:
        if key in md:
            items.append((grp, fam, truth_fr, md[key]["seq_codons"], None, None, True))

    arch_data = json.load(open(C5_DATA / "gtdb2339_c5mtase_plus1_census.json"))
    ctrl_data = json.load(open(C5_DATA / "gtdb2339_ctrl_c5mtases.json"))
    items.append(("preprint_conserved_prok", "C5MT_Arch1", "+1", _mafft_msa_codons(arch_data["overprinted"][:30]), None, None, False))
    items.append(("hard_neg_prok", "C5MT_Controls", None, _mafft_msa_codons(ctrl_data["controls"]), None, None, False))

    print(f"Evaluating {len(items)} Gate 2B targets & diagnostics across {workers} workers...")
    target_rows: List[dict] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(_eval_dual_entry, items):
            target_rows.append(r)
            print(
                f"  [{r['group']:24s}] {r['name']:15s} (truth={str(r['truth_frame']):4s} hit={str(r['v21_frame']):4s}) "
                f"v2.1={r['v21_lambda_star']:6.2f}b (blind={r['v21_blind_max_lambda_star']:6.2f}b in {str(r['v21_blind_frame']):3s}) "
                f"| OLG_z={r['olgenie_z']:6.2f} Z_4D={r['z_4d']:6.2f}"
            )

    print(f"\nEvaluating 100 real-data exon-codon-reversed human decoys across {workers} workers...")
    decoy_items = [
        ("decoy", f"decoy_{i}", None, make_exon_codon_reversed_decoy(rec["seq_codons"], exon_bounds=_norm_eb(rec.get("exon_bounds"))), rec["species"], _norm_eb(rec.get("exon_bounds")), False)
        for i, rec in enumerate(decoys_raw)
    ]
    decoy_rows: List[dict] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(_eval_dual_entry, decoy_items):
            decoy_rows.append(r)

    dec_v21 = np.array([r["v21_lambda_star"] for r in decoy_rows], dtype=np.float64)
    dec_olg = np.array([r["olgenie_z"] for r in decoy_rows], dtype=np.float64)
    dec_z4d = np.array([r["z_4d"] for r in decoy_rows], dtype=np.float64)
    decoy_stats = {
        "n_decoys": len(decoy_rows),
        "v21_max": round(float(np.max(dec_v21)), 3),
        "v21_p95": round(float(np.percentile(dec_v21, 95)), 3),
        "v21_p99": round(float(np.percentile(dec_v21, 99)), 3),
        "v21_fpr_10b": round(float(np.mean(dec_v21 >= 10.0)), 4),
        "v21_fpr_12b": round(float(np.mean(dec_v21 >= 12.0)), 4),
        "v21_fpr_15b": round(float(np.mean(dec_v21 >= 15.0)), 4),
        "olgenie_max_z": round(float(np.max(dec_olg)), 3),
        "olgenie_fpr_z2_33": round(float(np.mean(dec_olg >= 2.326)), 4),
        "z_4d_max": round(float(np.max(dec_z4d)), 3),
        "z_4d_fpr_z2_33": round(float(np.mean(dec_z4d >= 2.326)), 4),
    }
    print("Decoy stats (100 real exon-reversed):", json.dumps(decoy_stats, indent=2))

    pub_cons = [r for r in target_rows if r["group"] in ("pub_conserved_human", "pub_conserved_phage")]
    preprint_cons = [r for r in target_rows if r["group"] in ("preprint_conserved_human", "preprint_conserved_prok")]
    all_cons = pub_cons + preprint_cons
    all_pos = all_cons + [r for r in target_rows if r["group"] == "pub_boundary_human"]
    hard_negs = [r for r in target_rows if r["group"].startswith("hard_neg_")]

    def _auc_pack(pos_list: List[dict], neg_list: List[dict]) -> dict:
        return {
            "rescode_v21": compute_roc_pr_auc([1] * len(pos_list) + [0] * len(neg_list), [r["v21_lambda_star"] for r in pos_list + neg_list]),
            "olgenie_real": compute_roc_pr_auc([1] * len(pos_list) + [0] * len(neg_list), [r["olgenie_z"] for r in pos_list + neg_list]),
            "z_4d": compute_roc_pr_auc([1] * len(pos_list) + [0] * len(neg_list), [r["z_4d"] for r in pos_list + neg_list]),
        }

    def _fpr(rows: List[dict], key: str, thr: float) -> float:
        return round(float(np.mean([r[key] >= thr for r in rows])), 4) if rows else 0.0

    aucs = {
        "published_conserved_vs_34_hard_neg": _auc_pack(pub_cons, hard_negs),
        "all_conserved_vs_34_hard_neg": _auc_pack(all_cons, hard_negs),
        "all_positives_vs_34_hard_neg": _auc_pack(all_pos, hard_negs),
    }
    fpr_by_class = {}
    for cls in ("hard_neg_cis_rna", "hard_neg_exon1_cpg", "hard_neg_anti_readthrough", "hard_neg_phage", "hard_neg_prok"):
        sub = [r for r in target_rows if r["group"] == cls]
        fpr_by_class[cls] = {
            "n": len(sub),
            "v21_ge12b": _fpr(sub, "v21_lambda_star", 12.0),
            "v21_ge15b": _fpr(sub, "v21_lambda_star", 15.0),
            "olgenie_z2_33": _fpr(sub, "olgenie_z", 2.326),
            "z4d_z2_33": _fpr(sub, "z_4d", 2.326),
        }

    summary = {
        "aucs": aucs,
        "fpr_by_hard_negative_class": fpr_by_class,
        "decoy_stats": decoy_stats,
        "mean_runtime_v21_ms": round(float(np.mean([r["runtime_v21_ms"] for r in target_rows])), 2),
        "mean_runtime_base_ms": round(float(np.mean([r["runtime_base_ms"] for r in target_rows])), 2),
        "mean_runtime_z4d_ms": round(float(np.mean([r["runtime_z4d_ms"] for r in target_rows])), 2),
    }
    print("\n--- Gate 2B Summary ---")
    print(json.dumps(summary, indent=2))

    return {
        "summary": summary,
        "targets": target_rows,
        "decoy_stats": decoy_stats,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate2a-only", action="store_true")
    ap.add_argument("--gate2b-only", action="store_true")
    ap.add_argument("--codetta-workers", type=int, default=8)
    ap.add_argument("--dual-workers", type=int, default=6)
    args = ap.parse_args()

    out_path = RESULTS_DIR / "gate2_v21_benchmarks.json"
    existing = json.load(open(out_path)) if out_path.exists() else {}

    t0 = time.time()
    meta = {
        "tools": {
            "rescode_version": "2.1",
            "codetta_commit": _git_commit(CODETTA_DIR),
            "codetta_flags": "Pfam-A_enone.hmm, evalue=1e-10, prob_threshold=0.9999, max_fraction=0.01 (-v phages, -m mito)",
            "hmmer_version": "HMMER 3.4 (Aug 2023)",
            "olgenie_commit": _git_commit(ROOT / "third_party" / "OLGenie"),
            "olgenie_flags": "unmodified OLGenie.pl + 2000-rep codon bootstrap matching OLGenie_bootstrap.R (min_defined_seqs=6)",
            "olgenie_frame_map": RESCODE_TO_OLGENIE,
        }
    }

    if not args.gate2b_only:
        existing["gate2a"] = run_gate2a(codetta_workers=args.codetta_workers)
    if not args.gate2a_only:
        existing["gate2b"] = run_gate2b(workers=args.dual_workers)

    existing["metadata"] = meta
    existing["elapsed_s"] = round(time.time() - t0, 2)
    out_path.write_text(json.dumps(existing, indent=2))
    print(f"\nSaved Gate 2 v2.1 benchmarks ({existing['elapsed_s']}s) -> {out_path}")


if __name__ == "__main__":
    main()
