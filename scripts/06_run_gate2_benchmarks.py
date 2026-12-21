#!/usr/bin/env python3
"""
Gate 2 Head-to-Head Benchmark & Hard-Negative Audit Suite for RESCODE v2.

Evaluates:
  - Gate 2A: Gamma_code vs. Codetta-exact & RESCODE v1 on hard negatives
    (GCA_029210625.1, CP000031.2, CP015418.1, CP001312.1, MH745368, 100 canonical
    GTDB genomes) and published weird genomes (Mycoplasma, Gracilibacteria,
    Absconditabacteria, Nriv7, Buchnera, Methanosarcina, TANB77, 13 Tardisphaeraceae
    arf1 genomes, 18 bacteria_anomalous_fam genomes, and top INPHARED phages).
  - Gate 2B: Gamma_dual vs. OLGenie-exact, FRESCO/Synplot2, PhyloCSF-style CTMC,
    and RESCODE v1 across curated human dual-coding positives, cis-RNA / Exon-1 CpG /
    antisense / readthrough hard negatives, 100 real-data exon-codon-reversed human
    decoys, the 6 v1 microprotein leads, and phage/prokaryotic positives & hard
    negatives (including Arch-1 vs 26 control C5-MTases).

Writes results/gate2_benchmarks.json.
"""

from __future__ import annotations

import csv
import gzip
import json
import math
import pickle
import statistics
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rescode.alignments import (
    load_kgxref,
    project_diamond_hits_to_family_msas,
)
from rescode.ctmc_dual import (
    build_nj_tree_edges,
    eval_ctmc_conditional_cols,
    induce_subtree_for_species,
    reroot_tree_at_leaf,
    _estimate_local_codon_pi,
    _extract_interval_flanks_and_leaves,
)
from rescode.genetics import CODON_TO_IDX, CODONS, FRAME_TO_ID, STD_CODE
from rescode.mdl_code import (
    BTOP_RE,
    parse_diamond_hits_grouped,
    read_fasta_any,
    score_genome_code_residuals,
    score_genome_codetta_exact,
)
from rescode.mdl_dual import (
    evaluate_dual_interval,
    make_exon_codon_reversed_decoy,
    scan_alignment_all_frames,
    scan_prok_family_with_subarch,
)

RESULTS_DIR = ROOT / "results"
CACHE_DIR = RESULTS_DIR / "cache"
SHARED = Path("/Users/pratik/Development/Sequencing/shared_data")
C5_DATA = Path("/Users/pratik/Development/Sequencing/c5mtase-plus1-overprint/data")


# ---------------------------------------------------------------------------
# Metrics helpers (ROC-AUC & PR-AUC without external sklearn dependency)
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
    # Average precision (step-wise, tie-invariant across equal scores)
    rec_prev = np.concatenate([[0.0], rec[:-1]])
    pr_auc = float(np.sum((rec - rec_prev) * prec))
    return {"roc_auc": round(roc_auc, 4), "pr_auc": round(pr_auc, 4), "n_pos": n_pos, "n_neg": n_neg}


# ---------------------------------------------------------------------------
# Head-to-Head Dual-Coding Baselines (OLGenie-exact, FRESCO/Synplot2, PhyloCSF-style)
# ---------------------------------------------------------------------------

def _is_alt_stop(c: int, c_next: int, frame_label: str) -> bool:
    """True if codon boundary (c, c_next) encodes a stop in frame_label."""
    if frame_label == "-0":
        return bool(STD_CODE.single_stop_m0[c])
    fr_id = FRAME_TO_ID[frame_label]
    return bool(STD_CODE.pair_stop[fr_id, c, c_next])


def score_olgenie_exact(seq_codons: np.ndarray, c_s: int, c_e: int, frame_label: str) -> Dict[str, float]:
    """
    OLGenie-exact (Nelson, Ardern & Wei, MBE 2020) pairwise Nei-Gojobori classification:
    Across all species pairs (ref vs leaf), classifies single-nt differences in [c_s, c_e) into
    (NN, NS, SN, SS) counts & potential sites, computing Z-scores for alt-frame purifying
    selection conditional on Frame-0 status (d_NN < d_NS and d_SN < d_SS).
    Returns max(Z_NN_NS, Z_SN_SS) and d_NN/d_NS, d_SN/d_SS ratios.
    """
    n_sp, n_cod = seq_codons.shape
    c_s = max(0, c_s)
    c_e = min(n_cod - (1 if frame_label != "-0" else 0), c_e)
    if c_e - c_s < 10 or n_sp < 2:
        return {"olgenie_z": 0.0, "d_nn_ns_ratio": 1.0, "d_sn_ss_ratio": 1.0}

    ref = seq_codons[0]
    # Count potential sites & observed differences across all single-nt neighbors of ref codons
    pot_nn = pot_ns = pot_sn = pot_ss = 0.0
    obs_nn = obs_ns = obs_sn = obs_ss = 0.0

    for t in range(c_s, c_e):
        cr = int(ref[t])
        if cr < 0 or cr >= 64 or STD_CODE.stop_mask[cr]:
            continue
        cn = int(ref[t + 1]) if frame_label != "-0" else 0
        if frame_label != "-0" and (cn < 0 or cn >= 64 or STD_CODE.stop_mask[cn]):
            continue
        aa0_r = int(STD_CODE.aa_int_by_idx[cr])

        # Exact potential sites at codon t by enumerating 9 single-nt mutations of cr
        fr_id = FRAME_TO_ID[frame_label]
        if frame_label in ("+1", "-2"):
            cp = int(ref[t - 1]) if t > 0 else 0
            if frame_label != "-0" and t <= 0:
                continue
            h = (((cp >> 2) & 3) << 4) | ((cp & 3) << 2) | ((cn >> 4) & 3)
        elif frame_label in ("+2", "-1"):
            if t <= 0:
                continue
            cp = int(ref[t - 1])
            h = ((cp & 3) << 4) | (((cn >> 4) & 3) << 2) | ((cn >> 2) & 3)
        else:
            h = 0

        aa_l_r = int(STD_CODE.alt_left_aa[fr_id, h, cr])
        aa_r_r = int(STD_CODE.alt_right_aa[fr_id, h, cr]) if frame_label != "-0" else -1

        w_nn = w_ns = w_sn = w_ss = 0.0
        for pos in range(3):
            orig_b = (cr >> (4 - 2 * pos)) & 3
            for nb in range(4):
                if nb == orig_b:
                    continue
                shift = 4 - 2 * pos
                mut_c = (cr & ~(3 << shift)) | (nb << shift)
                if STD_CODE.stop_mask[mut_c]:
                    continue
                s0_syn = int(STD_CODE.aa_int_by_idx[mut_c]) == aa0_r
                aa_l_m = int(STD_CODE.alt_left_aa[fr_id, h, mut_c])
                aa_r_m = int(STD_CODE.alt_right_aa[fr_id, h, mut_c]) if frame_label != "-0" else -1
                if aa_l_m == 20 or aa_r_m == 20:
                    alt_syn = False
                else:
                    alt_syn = (aa_l_m == aa_l_r) and (frame_label == "-0" or aa_r_m == aa_r_r)
                if s0_syn:
                    if alt_syn:
                        w_ss += 1.0 / 3.0
                    else:
                        w_sn += 1.0 / 3.0
                else:
                    if alt_syn:
                        w_ns += 1.0 / 3.0
                    else:
                        w_nn += 1.0 / 3.0

        # Sum pairwise leaf single-nt diffs vs ref at codon t
        for sp in range(1, n_sp):
            cs = int(seq_codons[sp, t])
            if cs < 0 or cs >= 64 or STD_CODE.stop_mask[cs]:
                continue
            pot_nn += w_nn
            pot_ns += w_ns
            pot_sn += w_sn
            pot_ss += w_ss
            if cs == cr:
                continue
            nd = int(STD_CODE.mut_n_diff[cr, cs])
            if nd == 1:
                s0_syn = int(STD_CODE.aa_int_by_idx[cs]) == aa0_r
                aa_l_s = int(STD_CODE.alt_left_aa[fr_id, h, cs])
                aa_r_s = int(STD_CODE.alt_right_aa[fr_id, h, cs]) if frame_label != "-0" else -1
                if aa_l_s == 20 or aa_r_s == 20:
                    alt_syn = False
                else:
                    alt_syn = (aa_l_s == aa_l_r) and (frame_label == "-0" or aa_r_s == aa_r_r)
                if s0_syn:
                    if alt_syn:
                        obs_ss += 1.0
                    else:
                        obs_sn += 1.0
                else:
                    if alt_syn:
                        obs_ns += 1.0
                    else:
                        obs_nn += 1.0

    def _two_prop_z(k_n: float, n_n: float, k_s: float, n_s: float) -> Tuple[float, float]:
        if n_n < 10.0 or n_s < 10.0:
            return 0.0, 1.0
        p_n = min(0.74, max(1e-6, k_n / n_n))
        p_s = min(0.74, max(1e-6, k_s / n_s))
        p_pool = (k_n + k_s) / (n_n + n_s)
        se = math.sqrt(max(1e-12, p_pool * (1.0 - p_pool) * (1.0 / n_n + 1.0 / n_s)))
        z = (p_s - p_n) / se  # positive when dN < dS in alt frame
        ratio = (k_n / n_n) / max(1e-6, k_s / n_s)
        return z, ratio

    z_nn_ns, r_nn_ns = _two_prop_z(obs_nn, pot_nn, obs_ns, pot_ns)
    z_sn_ss, r_sn_ss = _two_prop_z(obs_sn, pot_sn, obs_ss, pot_ss)
    # Combined weighted Z (or max of the two orthogonal tests, with stop-free requirement check)
    return {
        "olgenie_z": round(float(max(z_nn_ns, z_sn_ss)), 3),
        "z_nn_ns": round(float(z_nn_ns), 3),
        "z_sn_ss": round(float(z_sn_ss), 3),
        "d_nn_ns_ratio": round(float(r_nn_ns), 4),
        "d_sn_ss_ratio": round(float(r_sn_ss), 4),
    }


def score_fresco_synplot2(seq_codons: np.ndarray, c_s: int, c_e: int) -> Dict[str, float]:
    """
    FRESCO / Synplot2 (Firth 2014; Sealfon et al. 2015) frame-independent 4-fold
    degenerate synonymous conservation Z-score: compares exact 4D conservation rate
    in [c_s, c_e) against whole-gene flanking 4D background.
    """
    n_sp, n_cod = seq_codons.shape
    ref = seq_codons[0]
    in_n = in_c = 0.0
    out_n = out_c = 0.0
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
        n_syn = int(np.sum(syn_mask))
        if n_syn < 4:
            continue
        frac_cons = float(np.mean(col[syn_mask] == cr))
        if c_s <= t < c_e:
            in_n += 1.0
            in_c += frac_cons
        else:
            out_n += 1.0
            out_c += frac_cons
    if in_n < 5.0 or out_n < 10.0:
        return {"fresco_z": 0.0, "d4d_in_ratio": 1.0}
    p_in = in_c / in_n
    p_out = out_c / out_n
    # Positive Z when 4D conservation in interval exceeds background conservation
    var_pool = max(1e-9, p_out * (1.0 - p_out) / in_n + p_out * (1.0 - p_out) / out_n)
    z = (p_in - p_out) / math.sqrt(var_pool)
    div_in = 1.0 - p_in
    div_out = max(1e-4, 1.0 - p_out)
    return {"fresco_z": round(float(z), 3), "d4d_in_ratio": round(float(div_in / div_out), 4)}


def score_phylocsf_style(
    seq_codons: np.ndarray,
    c_s: int,
    c_e: int,
    frame_label: str,
    tree_rerooted: Optional[Dict[str, np.ndarray]] = None,
) -> float:
    """
    PhyloCSF-style alternative-frame phylogenetic CTMC LLR (bits) ignoring Frame-0
    physicochemical constraint (eta_0=0) and without cis-RNA stem rate mixture.
    """
    if c_e - c_s < 10:
        return 0.0
    if tree_rerooted is None:
        edges = build_nj_tree_edges(seq_codons)
        tree_rerooted = reroot_tree_at_leaf(seq_codons.shape[0], edges, ref_leaf=0)
    pi_loc = _estimate_local_codon_pi(seq_codons, c_s, c_e)
    leaf_states, unique_h, col_h_idx, _ = _extract_interval_flanks_and_leaves(seq_codons, c_s, c_e, frame_label)
    if int(np.sum(leaf_states[0] >= 0)) < 10:
        return 0.0
    h0 = np.array([0], dtype=np.int32)
    z_idx = np.zeros_like(col_h_idx)
    best_null = -1e18
    for r in (0.3, 0.8, 2.0):
        ll0, _ = eval_ctmc_conditional_cols(
            tree_rerooted, leaf_states, h0, z_idx, pi_loc, frame_label,
            kappa=2.5, gamma_cpg=2.0, eta_0=0.0, eta_f=0.0, beta_f=0.0,
            rate_scales=(r,), rate_weights=(1.0,),
        )
        s0 = float(np.sum(ll0))
        if s0 > best_null:
            best_null = s0
    best_cod = -1e18
    for r in (0.3, 0.8, 2.0):
        llc, _ = eval_ctmc_conditional_cols(
            tree_rerooted, leaf_states, unique_h, col_h_idx, pi_loc, frame_label,
            kappa=2.5, gamma_cpg=2.0, eta_0=0.0, eta_f=1.0, beta_f=2.5,
            rate_scales=(r,), rate_weights=(1.0,),
        )
        sc = float(np.sum(llc))
        if sc > best_cod:
            best_cod = sc
    return round(float(best_cod - best_null), 3)


def scan_baselines_on_alignment(
    seq_codons: np.ndarray,
    species_names: Optional[Sequence[str]] = None,
    min_len: int = 35,
    rescode_best_hit: Optional[dict] = None,
) -> Dict[str, object]:
    """
    Evaluate OLGenie-exact, FRESCO/Synplot2, and PhyloCSF-style blindly across all 5 alt frames
    over longest stop-free regions (plus RESCODE v2's candidate interval if provided).
    """
    n_sp, n_cod = seq_codons.shape
    ref = seq_codons[0]
    edges = None
    if species_names is not None:
        edges = induce_subtree_for_species(species_names)
    if edges is None:
        edges = build_nj_tree_edges(seq_codons)
    rt = reroot_tree_at_leaf(n_sp, edges, ref_leaf=0)

    cand_intervals: List[Tuple[str, int, int]] = []
    if rescode_best_hit is not None:
        cand_intervals.append((rescode_best_hit["frame"], int(rescode_best_hit["c_start"]), int(rescode_best_hit["c_end"])))

    # Also find longest stop-free stretch in each of the 5 frames so baselines aren't tied only to v2 intervals!
    for fr in ("+1", "+2", "-0", "-1", "-2"):
        lim = n_cod - (1 if fr != "-0" else 0)
        best_s = best_e = 0
        cur_s = 0
        for t in range(lim):
            c = int(ref[t])
            cn = int(ref[t + 1]) if fr != "-0" else 0
            if c < 0 or c >= 64 or (fr != "-0" and (cn < 0 or cn >= 64)):
                if t - cur_s > best_e - best_s:
                    best_s, best_e = cur_s, t
                cur_s = t + 1
                continue
            if _is_alt_stop(c, cn, fr):
                if t - cur_s > best_e - best_s:
                    best_s, best_e = cur_s, t
                cur_s = t + 1
        if lim - cur_s > best_e - best_s:
            best_s, best_e = cur_s, lim
        if best_e - best_s >= min_len:
            cand_intervals.append((fr, best_s, best_e))

    best_olg = -1e9
    best_fresco = -1e9
    best_pcsf = -1e9
    olg_detail = {}
    fresco_detail = {}

    for fr, cs, ce in cand_intervals:
        o = score_olgenie_exact(seq_codons, cs, ce, fr)
        if o["olgenie_z"] > best_olg:
            best_olg = o["olgenie_z"]
            olg_detail = {"frame": fr, "c_s": cs, "c_e": ce, **o}
        f = score_fresco_synplot2(seq_codons, cs, ce)
        if f["fresco_z"] > best_fresco:
            best_fresco = f["fresco_z"]
            fresco_detail = {"frame": fr, "c_s": cs, "c_e": ce, **f}
        p = score_phylocsf_style(seq_codons, cs, ce, fr, tree_rerooted=rt)
        if p > best_pcsf:
            best_pcsf = p

    return {
        "olgenie_z": 0.0 if best_olg < -1e8 else round(float(best_olg), 3),
        "olgenie_detail": olg_detail,
        "fresco_z": 0.0 if best_fresco < -1e8 else round(float(best_fresco), 3),
        "fresco_detail": fresco_detail,
        "phylocsf_bits": 0.0 if best_pcsf < -1e8 else round(float(best_pcsf), 3),
    }


# ---------------------------------------------------------------------------
# Gate 2A: Gamma_code vs Codetta-exact & v1
# ---------------------------------------------------------------------------

def run_gate2a() -> Dict[str, object]:
    print("\n" + "=" * 72)
    print("GATE 2A: Gamma_code vs. Codetta-exact & RESCODE v1")
    print("=" * 72)

    panel_rows = list(csv.DictReader(open(SHARED / "panels" / "full_panel.tsv"), delimiter="\t"))
    panel_by_acc = {r["ncbi_acc"]: r for r in panel_rows}

    v1_code = json.load(open(RESULTS_DIR / "prok_phage_code_audit.json"))
    arf1_accs = v1_code["tardisphaera_pass2"]["arf1_accs"]
    v1_prok_map = {x["id"]: x["top_mdl_bits"] for x in v1_code["prokaryotes"].get("top_50", [])}
    v1_prok_map.update({x["id"]: x["top_mdl_bits"] for x in v1_code["prokaryotes"].get("controls_and_outliers", [])})
    v1_phage_map = {x["id"]: x["top_mdl_bits"] for x in v1_code["inphared_phages"].get("top_40_recoded_phages", [])}

    print("Loading prokaryotic + anomalous DIAMOND caches...")
    prok_hits = parse_diamond_hits_grouped(CACHE_DIR / "prok_panel_sprot.tsv", split_prefix=True)
    anom_hits = parse_diamond_hits_grouped(CACHE_DIR / "gate2_anomalous_sprot.tsv", split_prefix=True)
    prok_hits.update(anom_hits)

    # Cohort sets
    hard_neg_prok = ["GCA_029210625.1"]
    ctrl_prok = [
        ("GCA_000011445.1", "control_Mycoplasma_UGA_Trp", "stop_to_sense"),
        ("GCA_963663305.1", "control_Gracilibacteria_UGA_Gly", "stop_to_sense"),
        ("GCA_000503875.1", "control_Absconditabacteria_UGA_Gly", "stop_to_sense"),
        ("GCA_964031115.1", "control_Nriv7_weird_Myco", "stop_to_sense"),
        ("GCA_005237295.1", "control_Buchnera_polyA_slip", "frameshift"),
        ("GCA_001304615.2", "control_Methanosarcina_Pyl", "stop_to_sense"),
        ("GCA_963931445.1", "control_TANB77_CGG_frameshift", "frameshift"),
        ("GCA_963931085.1", "TANB77_UMGS1994", "frameshift"),
    ]
    anom_fams = [r["ncbi_acc"] for r in panel_rows if r["tier"] == "bacteria_anomalous_fam"]
    canon_pool = sorted([
        acc for acc in prok_hits.keys()
        if acc in panel_by_acc
        and panel_by_acc[acc]["tier"] in ("bacteria_order_rep", "archaea_family_rep")
        and acc not in hard_neg_prok
        and acc not in {c[0] for c in ctrl_prok}
        and acc not in set(arf1_accs)
    ])[:100]

    def _eval_prok_acc(acc: str, role: str) -> Optional[dict]:
        hits = prok_hits.get(acc, [])
        fna = SHARED / "genomes" / f"{acc}.fna.gz"
        contigs = read_fasta_any(fna) if fna.exists() else None
        r_v2 = score_genome_code_residuals(acc, hits, contigs=contigs)
        r_cod = score_genome_codetta_exact(acc, hits)
        return {
            "id": acc,
            "role": role,
            "gc3": r_v2["gc3"],
            "tot_codons": r_v2["tot_aligned_codons"],
            "v2_bits": r_v2["top_mdl_bits"],
            "v2_class": r_v2["top_class"],
            "v2_label": r_v2["top_label"],
            "v2_s2stop_bits": r_v2["s2stop_mdl_bits"],
            "v2_stop2s_bits": r_v2["stop2s_mdl_bits"],
            "v2_fs_bits": r_v2["fs_mdl_bits"],
            "codetta_bits": r_cod["top_bits"],
            "codetta_class": r_cod["top_class"],
            "codetta_label": r_cod["top_label"],
            "v1_bits": v1_prok_map.get(acc),
        }

    prok_results = {"hard_neg": [], "controls": [], "tardisphaeraceae": [], "anomalous_fam": [], "canonical_100": []}
    for acc in hard_neg_prok:
        prok_results["hard_neg"].append(_eval_prok_acc(acc, "hard_neg_GC3_0.90_CCT"))
    for acc, role, _ in ctrl_prok:
        prok_results["controls"].append(_eval_prok_acc(acc, role))
    for acc in arf1_accs:
        prok_results["tardisphaeraceae"].append(_eval_prok_acc(acc, "tardisphaera_CGA_stop"))
    for acc in anom_fams:
        prok_results["anomalous_fam"].append(_eval_prok_acc(acc, "bacteria_anomalous_fam"))
    for acc in canon_pool:
        prok_results["canonical_100"].append(_eval_prok_acc(acc, "canonical_gtdb"))

    # Inspect GCA_963663305.1 (Gracilibacteria control) internal aligned stops directly via BTOP
    grac_stops = {"TAA": 0, "TAG": 0, "TGA": 0}
    for h in prok_hits.get("GCA_963663305.1", []):
        dna = h["qseq"].upper()
        nt = 0
        s_pos = int(h["sstart"]) - 1
        slen = int(h["slen"])
        for tok in BTOP_RE.findall(h["btop"]):
            if tok[0].isdigit():
                for _ in range(int(tok)):
                    if nt + 3 <= len(dna) and 5 < s_pos < slen - 5:
                        cod = dna[nt : nt + 3]
                        if cod in grac_stops:
                            grac_stops[cod] += 1
                    nt += 3
                    s_pos += 1
            elif tok == r"\-":
                nt += 1
            elif tok == "/-":
                nt -= 1
            else:
                q_ch, s_ch = tok[0], tok[1]
                if q_ch != "-" and s_ch != "-":
                    if nt + 3 <= len(dna) and 5 < s_pos < slen - 5:
                        cod = dna[nt : nt + 3]
                        if cod in grac_stops:
                            grac_stops[cod] += 1
                    nt += 3
                    s_pos += 1
                elif q_ch != "-":
                    nt += 3
                elif s_ch != "-":
                    s_pos += 1
    print(f"GCA_963663305.1 internal aligned stops check: {grac_stops}")

    # Phages
    print("Loading INPHARED phage DIAMOND cache & target phage FASTAs...")
    phage_hits = parse_diamond_hits_grouped(CACHE_DIR / "inphared_5063_sprot.tsv", split_prefix=False)
    hard_neg_phages = ["CP000031.2", "CP015418.1", "CP001312.1", "MH745368"]
    top_phage_ids = [x["id"] for x in v1_code["inphared_phages"]["top_40_recoded_phages"][:25] if x["id"] not in hard_neg_phages]
    canon_phages = [
        gid for gid, h in sorted(phage_hits.items())
        if gid not in set(hard_neg_phages) and gid not in set(top_phage_ids) and len(h) >= 5
    ][:50]

    need_phage_contigs = set(hard_neg_phages) | set(top_phage_ids) | set(canon_phages)
    phage_contigs: Dict[str, Dict[str, str]] = {}
    phage_descs: Dict[str, str] = {}
    inph_fna = SHARED / "phages" / "inphared_genomes.fasta.gz"
    if inph_fna.exists():
        cur_id = None
        buf: List[str] = []
        with gzip.open(inph_fna, "rt", errors="ignore") as f:
            for line in f:
                if line.startswith(">"):
                    if cur_id is not None:
                        phage_contigs[cur_id] = {cur_id: "".join(buf)}
                    hdr = line[1:].strip()
                    pid = hdr.split()[0]
                    if pid in need_phage_contigs:
                        cur_id = pid
                        phage_descs[pid] = hdr
                        buf = []
                    else:
                        cur_id = None
                elif cur_id is not None:
                    buf.append(line.strip())
            if cur_id is not None:
                phage_contigs[cur_id] = {cur_id: "".join(buf)}

    phage_results = {"hard_neg": [], "top_recoded": [], "canonical_50": []}
    for lst_key, ids in (("hard_neg", hard_neg_phages), ("top_recoded", top_phage_ids), ("canonical_50", canon_phages)):
        for gid in ids:
            hits = phage_hits.get(gid, [])
            cdict = phage_contigs.get(gid)
            r_v2 = score_genome_code_residuals(gid, hits, contigs=cdict)
            r_cod = score_genome_codetta_exact(gid, hits)
            phage_results[lst_key].append({
                "id": gid,
                "desc": phage_descs.get(gid, "")[:80],
                "gc3": r_v2["gc3"],
                "tot_codons": r_v2["tot_aligned_codons"],
                "v2_bits": r_v2["top_mdl_bits"],
                "v2_class": r_v2["top_class"],
                "v2_label": r_v2["top_label"],
                "codetta_bits": r_cod["top_bits"],
                "codetta_label": r_cod["top_label"],
                "v1_bits": v1_phage_map.get(gid),
            })

    # Summary statistics & ROC/PR AUC
    neg_items = prok_results["hard_neg"] + prok_results["canonical_100"] + phage_results["hard_neg"] + phage_results["canonical_50"]
    # Known true recodings (excluding frameshift controls from Codetta codon-reassignment AUC vs overall AUC)
    pos_code_items = [r for r in prok_results["controls"] if r["id"] not in ("GCA_005237295.1", "GCA_963931445.1", "GCA_963931085.1")] + prok_results["tardisphaeraceae"]
    pos_all_items = prok_results["controls"] + prok_results["tardisphaeraceae"]

    auc_codon_v2 = compute_roc_pr_auc([1] * len(pos_code_items) + [0] * len(neg_items), [x["v2_bits"] for x in pos_code_items + neg_items])
    auc_codon_cod = compute_roc_pr_auc([1] * len(pos_code_items) + [0] * len(neg_items), [x["codetta_bits"] for x in pos_code_items + neg_items])
    auc_all_v2 = compute_roc_pr_auc([1] * len(pos_all_items) + [0] * len(neg_items), [x["v2_bits"] for x in pos_all_items + neg_items])
    auc_all_cod = compute_roc_pr_auc([1] * len(pos_all_items) + [0] * len(neg_items), [x["codetta_bits"] for x in pos_all_items + neg_items])

    hard_all = prok_results["hard_neg"] + phage_results["hard_neg"]
    canon_all = prok_results["canonical_100"] + phage_results["canonical_50"]

    summary = {
        "hard_neg_v2_max_bits": max(x["v2_bits"] for x in hard_all),
        "hard_neg_v2_fpr_10b": round(float(np.mean([x["v2_bits"] >= 10.0 for x in hard_all])), 4),
        "hard_neg_v2_fpr_15b": round(float(np.mean([x["v2_bits"] >= 15.0 for x in hard_all])), 4),
        "hard_neg_codetta_max_bits": max(x["codetta_bits"] for x in hard_all),
        "canon_150_v2_max_bits": max(x["v2_bits"] for x in canon_all),
        "canon_150_v2_fpr_10b": round(float(np.mean([x["v2_bits"] >= 10.0 for x in canon_all])), 4),
        "canon_150_v2_fpr_15b": round(float(np.mean([x["v2_bits"] >= 15.0 for x in canon_all])), 4),
        "canon_150_codetta_fpr_15b": round(float(np.mean([x["codetta_bits"] >= 15.0 for x in canon_all])), 4),
        "auc_codon_reassignment_v2": auc_codon_v2,
        "auc_codon_reassignment_codetta": auc_codon_cod,
        "auc_all_weird_v2": auc_all_v2,
        "auc_all_weird_codetta": auc_all_cod,
        "tardisphaeraceae_recall_10b": round(float(np.mean([x["v2_bits"] >= 10.0 for x in prok_results["tardisphaeraceae"]])), 4),
        "tardisphaeraceae_codetta_recall_10b": round(float(np.mean([x["codetta_bits"] >= 10.0 for x in prok_results["tardisphaeraceae"]])), 4),
    }

    print("\n--- Gate 2A Hard Negatives ---")
    for x in hard_all:
        print(f"  {x['id']:16s} GC3={x['gc3']:.3f} v2={x['v2_bits']:6.2f}b ({x['v2_label']}) | Codetta={x['codetta_bits']:6.2f}b | v1={x['v1_bits']}")
    print("\n--- Gate 2A Controls ---")
    for x in prok_results["controls"]:
        print(f"  {x['id']:16s} ({x['role']:32s}) v2={x['v2_bits']:7.2f}b ({x['v2_label']}) | Codetta={x['codetta_bits']:7.2f}b")
    print("\n--- Gate 2A Tardisphaeraceae (n=13) ---")
    for x in prok_results["tardisphaeraceae"][:5]:
        print(f"  {x['id']:16s} v2={x['v2_bits']:7.2f}b ({x['v2_label']}) | Codetta={x['codetta_bits']:7.2f}b")
    print(f"  Tardisphaeraceae v2 recall (>=10b): {summary['tardisphaeraceae_recall_10b']} vs Codetta: {summary['tardisphaeraceae_codetta_recall_10b']}")
    print("\n--- Gate 2A Anomalous Families >= 10b ---")
    for x in sorted(prok_results["anomalous_fam"], key=lambda r: -r["v2_bits"]):
        if x["v2_bits"] >= 10.0 or x["codetta_bits"] >= 10.0:
            print(f"  {x['id']:16s} v2={x['v2_bits']:7.2f}b ({x['v2_label']}) | Codetta={x['codetta_bits']:7.2f}b ({x['codetta_label']})")
    print("\n--- Gate 2A Summary ---")
    print(json.dumps(summary, indent=2))

    return {"summary": summary, "prok": prok_results, "phages": phage_results}


# ---------------------------------------------------------------------------
# Gate 2B: Gamma_dual vs OLGenie-exact, FRESCO/Synplot2, PhyloCSF-style & v1
# ---------------------------------------------------------------------------

def _pick_representative_tx(recs: List[dict]) -> dict:
    # Prefer longest transcript with >= 16 species
    recs_sorted = sorted(recs, key=lambda r: (len(r["species"]) >= 16, r["seq_codons"].shape[1], len(r["species"])), reverse=True)
    return recs_sorted[0]


def _norm_exon_bounds(eb: Optional[Sequence[tuple]]) -> Optional[List[Tuple[int, int, str]]]:
    if not eb:
        return None
    out = []
    for item in eb:
        if len(item) >= 3:
            out.append((int(item[0]), int(item[1]), str(item[2])))
        else:
            out.append((int(item[0]), int(item[1]), ""))
    return out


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


def run_gate2b() -> Dict[str, object]:
    print("\n" + "=" * 72)
    print("GATE 2B: Gamma_dual vs. OLGenie-exact, FRESCO/Synplot2, PhyloCSF-style, v1")
    print("=" * 72)

    h_cache = pickle.load(open(CACHE_DIR / "gate2_human_panel.pkl", "rb"))
    targets = h_cache["targets"]
    decoys_raw = h_cache["decoys"][:100]

    v1_human = json.load(open(RESULTS_DIR / "human_100way_audit.json"))
    v1_h_scores: Dict[str, float] = {}
    for k, v in v1_human.get("named_controls", {}).items():
        v1_h_scores[k] = float(v.get("lambda_star", 0.0))
    for r in v1_human.get("top_60_unique_genes", []):
        v1_h_scores.setdefault(r.get("gene", ""), float(r.get("lambda_star", 0.0)))
    for r in v1_human.get("novel_microproteins_35_49aa", []):
        v1_h_scores.setdefault(r.get("gene", ""), float(r.get("lambda_star", 0.0)))

    human_groups = [
        ("human_positive", ["CDKN2A", "POLG", "FUS", "ATXN1", "PRNP", "HEXD", "PRRC2A", "PRRC2B", "GNAS"]),
        ("human_cis_rna", ["SRSF3", "TRA2B", "NOVA1", "PTBP2", "RBM39", "CLK1", "GRIA2", "NEIL1", "AZIN1", "SVEP1"]),
        ("human_exon1_cpg", ["FAM174B", "FLVCR1", "TMTC1", "ADAMTS1", "KLHL11", "LRCH2"]),
        ("human_antisense_readthrough", ["ABI2", "AMBN", "PRRC2C", "ZNF781", "ENSG00000255835", "LEFTY1"]),
        ("human_v1_microproteins", ["CCNI", "CKAP2", "CAMK4", "KATNAL1", "S100PBP", "PLEKHA1"]),
    ]

    human_rows = []
    runtimes_v2_ms = []
    runtimes_base_ms = []

    for grp, genes in human_groups:
        for g in genes:
            if g not in targets:
                continue
            # Prefer specific transcript for PRRC2A if present
            rec = _pick_representative_tx(targets[g])
            if g == "PRRC2A":
                for cand in targets[g]:
                    if cand["tx_id"].startswith("ENST00000454306"):
                        rec = cand
                        break
            eb = _norm_exon_bounds(rec.get("exon_bounds"))
            t0 = time.perf_counter()
            hits = scan_alignment_all_frames(
                rec["seq_codons"],
                min_len=35,
                min_lambda_star=-10.0,  # record sub-threshold candidates down to 4 bits cleanly
                allow_sparse_stops=True,
                species_names=rec["species"],
                exon_bounds=eb,
            )
            runtimes_v2_ms.append(1000.0 * (time.perf_counter() - t0))
            best = hits[0] if hits else None

            t1 = time.perf_counter()
            base = scan_baselines_on_alignment(
                rec["seq_codons"],
                species_names=rec["species"],
                min_len=35,
                rescode_best_hit=best,
            )
            runtimes_base_ms.append(1000.0 * (time.perf_counter() - t1))

            human_rows.append({
                "group": grp,
                "gene": g,
                "tx_id": rec["tx_id"],
                "n_sp": len(rec["species"]),
                "len_cod": int(rec["seq_codons"].shape[1]),
                "v2_lambda_star": round(float(best["lambda_star"]), 3) if best else 0.0,
                "v2_frame": best["frame"] if best else None,
                "v2_interval": [int(best["c_start"]), int(best["c_end"])] if best else None,
                "v2_mrf_bits": round(float(best["ell_mrf_bits"]), 3) if best else 0.0,
                "v2_ctmc_eff_bits": round(float(best["ctmc_eff_llr_bits"]), 3) if best else 0.0,
                "v2_godambe": round(float(best.get("godambe_scale", 1.0)), 3) if best else 1.0,
                "v2_z_block": round(float(best.get("z_block", 0.0)), 3) if best else 0.0,
                "v1_lambda_star": v1_h_scores.get(g),
                **base,
            })

    print("\n--- Gate 2B Human Targets ---")
    for r in human_rows:
        print(
            f"  [{r['group']:26s}] {r['gene']:15s} ({r['tx_id']:18s}) "
            f"v2={r['v2_lambda_star']:6.2f}b ({str(r['v2_frame']):3s} mrf={r['v2_mrf_bits']:5.1f} ctmc={r['v2_ctmc_eff_bits']:5.1f}) "
            f"| OLG_z={r['olgenie_z']:5.2f} FRESCO_z={r['fresco_z']:5.2f} PCSF={r['phylocsf_bits']:6.1f}b v1={r['v1_lambda_star']}"
        )

    # 100 Real-data exon-codon-reversed decoys
    print("\nRunning 100 real-data exon-codon-reversed human decoys...")
    decoy_v2_scores = []
    decoy_olg = []
    decoy_fresco = []
    decoy_pcsf = []
    for rec in decoys_raw:
        eb = _norm_exon_bounds(rec.get("exon_bounds"))
        rev = make_exon_codon_reversed_decoy(rec["seq_codons"], exon_bounds=eb)
        dhits = scan_alignment_all_frames(
            rev, min_len=35, min_lambda_star=4.0, allow_sparse_stops=True,
            species_names=rec["species"], exon_bounds=eb,
        )
        best_d = dhits[0] if dhits else None
        decoy_v2_scores.append(float(best_d["lambda_star"]) if best_d else 0.0)
        b_d = scan_baselines_on_alignment(rev, species_names=rec["species"], min_len=35, rescode_best_hit=best_d)
        decoy_olg.append(b_d["olgenie_z"])
        decoy_fresco.append(b_d["fresco_z"])
        decoy_pcsf.append(b_d["phylocsf_bits"])

    dec_arr = np.array(decoy_v2_scores, dtype=np.float64)
    decoy_stats = {
        "n_decoys": len(decoy_v2_scores),
        "v2_max": round(float(np.max(dec_arr)), 3),
        "v2_p95": round(float(np.percentile(dec_arr, 95)), 3),
        "v2_p99": round(float(np.percentile(dec_arr, 99)), 3),
        "v2_fpr_8b": round(float(np.mean(dec_arr >= 8.0)), 4),
        "v2_fpr_10b": round(float(np.mean(dec_arr >= 10.0)), 4),
        "v2_fpr_12b": round(float(np.mean(dec_arr >= 12.0)), 4),
        "v2_fpr_15b": round(float(np.mean(dec_arr >= 15.0)), 4),
        "olgenie_fpr_z2_33": round(float(np.mean(np.array(decoy_olg) >= 2.326)), 4),
        "fresco_fpr_z2_33": round(float(np.mean(np.array(decoy_fresco) >= 2.326)), 4),
        "pcsf_fpr_15b": round(float(np.mean(np.array(decoy_pcsf) >= 15.0)), 4),
    }
    print("Real-data decoy stats:", json.dumps(decoy_stats, indent=2))

    # Phage & Prokaryote MSAs
    print("\nProjecting prokaryotic & phage MSAs for Gate 2B controls/hard negatives...")
    prok_hits = parse_diamond_hits_grouped(CACHE_DIR / "prok_panel_sprot.tsv", split_prefix=True)
    prok_msas = project_diamond_hits_to_family_msas(prok_hits, min_genomes=8)
    prok_msas_loose = project_diamond_hits_to_family_msas(prok_hits, min_genomes=5, min_pident=25.0, min_cov_frac=0.35, min_len_aa=80)
    for k, v in prok_msas_loose.items():
        prok_msas.setdefault(k, v)
    phage_hits = parse_diamond_hits_grouped(CACHE_DIR / "inphared_5063_sprot.tsv", split_prefix=False)
    phage_msas = project_diamond_hits_to_family_msas(phage_hits, min_genomes=5, min_pident=25.0, min_cov_frac=0.35, min_len_aa=80)
    phage_sseq_msas = project_diamond_hits_to_family_msas(
        phage_hits, min_genomes=8, min_pident=25.0, min_cov_frac=0.35, min_len_aa=80, group_by_gene_prefix=False
    )

    v1_dual = json.load(open(RESULTS_DIR / "prok_phage_dual_audit.json"))
    v1_p_map = {x["family"]: x["lambda_star"] for x in v1_dual["prokaryote_blind_scan"].get("top_40", [])}
    v1_ph_map = {x["family"]: x["lambda_star"] for x in v1_dual["phage_blind_scan"].get("top_40", [])}
    v1_ph_map["SPAN1_BPT7"] = v1_ph_map.get("SPAN1_348")
    v1_ph_map["SPAN1_BPP22"] = v1_ph_map.get("SPAN1_460")

    prok_phage_targets = [
        ("phage_pos", "SPAN1_BPT7", {"SPAN1_BPT7": phage_sseq_msas["sp|P03803|SPAN1_BPT7"]} if "sp|P03803|SPAN1_BPT7" in phage_sseq_msas else {}),
        ("phage_pos", "SPAN1_BPP22", {"SPAN1_BPP22": phage_sseq_msas["sp|P13583|SPAN1_BPP22"]} if "sp|P13583|SPAN1_BPP22" in phage_sseq_msas else {}),
        ("phage_hard_neg", "VG28", phage_msas),
        ("phage_hard_neg", "VG20", phage_msas),
        ("phage_hard_neg", "VG26", phage_msas),
        ("phage_hard_neg", "VG06", phage_msas),
        ("phage_hard_neg", "CAPSD", phage_msas),
        ("prok_hard_neg", "COBT", prok_msas),
        ("prok_hard_neg", "ARGJ", prok_msas),
        ("prok_hard_neg", "ATPG", prok_msas),
        ("prok_hard_neg", "BFR", prok_msas),
        ("prok_hard_neg", "NIFK", prok_msas),
        ("prok_hard_neg", "REX", prok_msas),
    ]

    pp_rows = []
    for grp, fam, md in prok_phage_targets:
        if fam not in md:
            print(f"  WARNING: {fam} not in projected MSAs")
            continue
        mat = md[fam]["seq_codons"]
        hits = scan_prok_family_with_subarch(mat, min_len=35, min_lambda_star=-10.0)
        if not hits:
            hits = scan_alignment_all_frames(mat, min_len=35, min_lambda_star=-10.0, allow_sparse_stops=True)
        best = hits[0] if hits else None
        base = scan_baselines_on_alignment(mat, min_len=35, rescode_best_hit=best)
        pp_rows.append({
            "group": grp,
            "family": fam,
            "n_sp": int(mat.shape[0]),
            "len_cod": int(mat.shape[1]),
            "v2_lambda_star": round(float(best["lambda_star"]), 3) if best else 0.0,
            "v2_frame": best["frame"] if best else None,
            "v2_mrf_bits": round(float(best["ell_mrf_bits"]), 3) if best else 0.0,
            "v2_ctmc_eff_bits": round(float(best["ctmc_eff_llr_bits"]), 3) if best else 0.0,
            "v1_lambda_star": v1_ph_map.get(fam, v1_p_map.get(fam)),
            **base,
        })

    # C5-MTase Arch-1 vs 26 controls
    arch_data = json.load(open(C5_DATA / "gtdb2339_c5mtase_plus1_census.json"))
    ctrl_data = json.load(open(C5_DATA / "gtdb2339_ctrl_c5mtases.json"))
    arch1_recs = arch_data["overprinted"][:30]
    for grp, fam, recs in (("prok_pos", "C5MT_Arch1", arch1_recs), ("prok_hard_neg", "C5MT_Controls", ctrl_data["controls"])):
        mat = _mafft_msa_codons(recs)
        hits = scan_alignment_all_frames(mat, min_len=35, min_lambda_star=-10.0, allow_sparse_stops=True)
        best = hits[0] if hits else None
        base = scan_baselines_on_alignment(mat, min_len=35, rescode_best_hit=best)
        v1_list = v1_dual["c5mtase_cohort_audit"].get("arch1_msa_rescode_hits" if grp == "prok_pos" else "ctrl_msa_rescode_hits", [])
        pp_rows.append({
            "group": grp,
            "family": fam,
            "n_sp": int(mat.shape[0]),
            "len_cod": int(mat.shape[1]),
            "v2_lambda_star": round(float(best["lambda_star"]), 3) if best else 0.0,
            "v2_frame": best["frame"] if best else None,
            "v2_mrf_bits": round(float(best["ell_mrf_bits"]), 3) if best else 0.0,
            "v2_ctmc_eff_bits": round(float(best["ctmc_eff_llr_bits"]), 3) if best else 0.0,
            "v1_lambda_star": round(float(v1_list[0]["lambda_star"]), 2) if v1_list else 0.0,
            **base,
        })

    print("\n--- Gate 2B Phage & Prokaryotic Targets ---")
    for r in pp_rows:
        print(
            f"  [{r['group']:14s}] {r['family']:14s} (N={r['n_sp']:3d}, L={r['len_cod']:3d}) "
            f"v2={r['v2_lambda_star']:6.2f}b ({str(r['v2_frame']):3s} mrf={r['v2_mrf_bits']:5.1f} ctmc={r['v2_ctmc_eff_bits']:5.1f}) "
            f"| OLG_z={r['olgenie_z']:5.2f} FRESCO_z={r['fresco_z']:5.2f} PCSF={r['phylocsf_bits']:6.1f}b v1={r['v1_lambda_star']}"
        )

    # Aggregate ROC-AUC / PR-AUC / Hard-Negative FPRs across:
    #   (a) Conserved purifying-selection positives (POLG, HEXD, PRRC2A, PRRC2B, VGA, SPAN1, C5MT_Arch1)
    #   (b) All positives including relaxed-AA / lineage-young limits (CDKN2A, ATXN1, FUS, PRNP, GNAS)
    conserved_set = {"POLG", "HEXD", "PRRC2A", "PRRC2B", "SPAN1_BPT7", "SPAN1_BPP22", "C5MT_Arch1"}
    all_pos = [r for r in human_rows if r["group"] == "human_positive"] + [r for r in pp_rows if r["group"] in ("phage_pos", "prok_pos")]
    conserved_pos = [r for r in all_pos if r.get("gene", r.get("family")) in conserved_set]
    all_neg = [r for r in human_rows if r["group"] in ("human_cis_rna", "human_exon1_cpg", "human_antisense_readthrough")] + [r for r in pp_rows if r["group"] in ("phage_hard_neg", "prok_hard_neg")]

    def _auc_subset(pos_rows: List[dict], neg_rows: List[dict], key: str) -> Dict[str, float]:
        return compute_roc_pr_auc(
            [1] * len(pos_rows) + [0] * len(neg_rows),
            [float(r[key]) for r in pos_rows] + [float(r[key]) for r in neg_rows],
        )

    def _fpr_group(rows: List[dict], key: str, thr: float) -> float:
        if not rows:
            return 0.0
        return round(float(np.mean([float(r[key]) >= thr for r in rows])), 4)

    cis_rows = [r for r in human_rows if r["group"] == "human_cis_rna"]
    cpg_rows = [r for r in human_rows if r["group"] == "human_exon1_cpg"]
    anti_rows = [r for r in human_rows if r["group"] == "human_antisense_readthrough"]
    pphn_rows = [r for r in pp_rows if r["group"] in ("phage_hard_neg", "prok_hard_neg")]

    summary_2b = {
        "conserved_pos_vs_hard_neg": {
            "v2_lambda_star": _auc_subset(conserved_pos, all_neg, "v2_lambda_star"),
            "olgenie_z": _auc_subset(conserved_pos, all_neg, "olgenie_z"),
            "fresco_z": _auc_subset(conserved_pos, all_neg, "fresco_z"),
            "phylocsf_bits": _auc_subset(conserved_pos, all_neg, "phylocsf_bits"),
        },
        "all_pos_vs_hard_neg": {
            "v2_lambda_star": _auc_subset(all_pos, all_neg, "v2_lambda_star"),
            "olgenie_z": _auc_subset(all_pos, all_neg, "olgenie_z"),
            "fresco_z": _auc_subset(all_pos, all_neg, "fresco_z"),
            "phylocsf_bits": _auc_subset(all_pos, all_neg, "phylocsf_bits"),
        },
        "fpr_by_hard_negative": {
            "v2_ge8b": {
                "cis_rna": _fpr_group(cis_rows, "v2_lambda_star", 8.0),
                "exon1_cpg": _fpr_group(cpg_rows, "v2_lambda_star", 8.0),
                "antisense_readthrough": _fpr_group(anti_rows, "v2_lambda_star", 8.0),
                "phage_prok_highgc": _fpr_group(pphn_rows, "v2_lambda_star", 8.0),
                "real_decoys_100": decoy_stats["v2_fpr_8b"],
            },
            "v2_ge10b": {
                "cis_rna": _fpr_group(cis_rows, "v2_lambda_star", 10.0),
                "exon1_cpg": _fpr_group(cpg_rows, "v2_lambda_star", 10.0),
                "antisense_readthrough": _fpr_group(anti_rows, "v2_lambda_star", 10.0),
                "phage_prok_highgc": _fpr_group(pphn_rows, "v2_lambda_star", 10.0),
                "real_decoys_100": decoy_stats["v2_fpr_10b"],
            },
            "olgenie_z_ge2_33": {
                "cis_rna": _fpr_group(cis_rows, "olgenie_z", 2.326),
                "exon1_cpg": _fpr_group(cpg_rows, "olgenie_z", 2.326),
                "antisense_readthrough": _fpr_group(anti_rows, "olgenie_z", 2.326),
                "phage_prok_highgc": _fpr_group(pphn_rows, "olgenie_z", 2.326),
                "real_decoys_100": decoy_stats["olgenie_fpr_z2_33"],
            },
            "fresco_z_ge2_33": {
                "cis_rna": _fpr_group(cis_rows, "fresco_z", 2.326),
                "exon1_cpg": _fpr_group(cpg_rows, "fresco_z", 2.326),
                "antisense_readthrough": _fpr_group(anti_rows, "fresco_z", 2.326),
                "phage_prok_highgc": _fpr_group(pphn_rows, "fresco_z", 2.326),
                "real_decoys_100": decoy_stats["fresco_fpr_z2_33"],
            },
            "phylocsf_ge15b": {
                "cis_rna": _fpr_group(cis_rows, "phylocsf_bits", 15.0),
                "exon1_cpg": _fpr_group(cpg_rows, "phylocsf_bits", 15.0),
                "antisense_readthrough": _fpr_group(anti_rows, "phylocsf_bits", 15.0),
                "phage_prok_highgc": _fpr_group(pphn_rows, "phylocsf_bits", 15.0),
                "real_decoys_100": decoy_stats["pcsf_fpr_15b"],
            },
        },
        "mean_runtime_ms_v2": round(float(np.mean(runtimes_v2_ms)), 2) if runtimes_v2_ms else 0.0,
        "mean_runtime_ms_baselines": round(float(np.mean(runtimes_base_ms)), 2) if runtimes_base_ms else 0.0,
    }
    print("\n--- Gate 2B Summary ---")
    print(json.dumps(summary_2b, indent=2))

    return {
        "summary": summary_2b,
        "human_targets": human_rows,
        "phage_prok_targets": pp_rows,
        "decoy_stats": decoy_stats,
        "decoy_scores_v2": decoy_v2_scores,
    }


def main():
    t0 = time.time()
    g2a = run_gate2a()
    g2b = run_gate2b()
    out = {
        "elapsed_s": round(time.time() - t0, 2),
        "gate2a": g2a,
        "gate2b": g2b,
    }
    out_path = RESULTS_DIR / "gate2_benchmarks.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved complete Gate 2 benchmarks ({out['elapsed_s']} s) -> {out_path}")


if __name__ == "__main__":
    main()
