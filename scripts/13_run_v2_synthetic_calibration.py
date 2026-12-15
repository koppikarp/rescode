#!/usr/bin/env python3
"""
Gate 4 Step 1: v2 Synthetic Calibration, Power Horizon, and Corrected Conditioned Shadowing.

Generates results/v2_synthetic_calibration.json using strictly the RESCODE v2 engine:
  1. tm_vs_mc: Exact O(L) dinucleotide-coupled Transfer-Matrix (C++17) vs Monte Carlo
     synonymous permutation (R = 1e3, 1e4, 1e5) across L in {40, 60, 80, 100, 120}.
  2. cis_vs_dual_sim: 40 (+1) + 40 (+2) LG+WC-stem gamma_cis vs 40 (+1) + 40 (+2) gamma_dual,
     reporting separate +1 and +2 cis FPRs (confirming zero +1 physico-chemical leak).
  3. power_horizon: Detection power across L in {35, 50, 75, 100, 150} x d4d in {0.30, 0.60, 0.90, 1.50}.
  4. shadowing_v2: Real 26 Arch-1 C5-MTases vs Controls PLUS 80 CTMC-simulated +1 overprints,
     explicitly asserting that Theorem 2 conditioned expectation moves strictly toward observed stops.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from rescode.genetics import CODONS, STD_CODE, encode_codons
from rescode.mdl_dual import evaluate_dual_interval
from rescode.simulator import simulate_alignment
from rescode.transfer_matrix import (
    _dinuc_mat_from_vec,
    build_synonymous_chain,
    compute_dinuc_potentials,
    compute_flanking_codon_probs,
    exact_conditioned_shadow,
    exact_stop_null,
)

SEQ_ROOT = Path("/Users/pratik/Development/Sequencing")
OUT_PATH = Path(__file__).resolve().parents[1] / "results" / "v2_synthetic_calibration.json"


def _roc_auc(pos_scores: list[float], neg_scores: list[float]) -> float:
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    wins = sum(float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg)) for p in pos)
    return float(wins / max(1, len(pos) * len(neg)))


def bench_tm_vs_mc(rng: np.random.Generator) -> dict:
    sense = [c for c in CODONS if STD_CODE.table[c] != "*"]
    flank = encode_codons("".join(sense[int(rng.integers(len(sense)))] for _ in range(500)))
    probs = compute_flanking_codon_probs(flank, pseudocount=0.25)
    dinuc_w = compute_dinuc_potentials(flank)
    rows = []

    for L in (40, 60, 80, 100, 120):
        cods = encode_codons("".join(sense[int(rng.integers(len(sense)))] for _ in range(L)))
        n_states, syn_codons, syn_probs = build_synonymous_chain(cods, probs)

        t0 = time.perf_counter()
        n_tm_reps = 200
        tm_res = {}
        for _ in range(n_tm_reps):
            tm_res = exact_stop_null(cods, probs, "+2", obs_stops=0, dinuc_w=dinuc_w, use_cpp=True)
        tm_ms = 1000.0 * (time.perf_counter() - t0) / n_tm_reps

        # Exact backward pass for sampling the same dinucleotide-coupled Boltzmann chain
        d_mat = _dinuc_mat_from_vec(dinuc_w)
        b_vec = np.zeros((L, 6), dtype=np.float64)
        b_vec[L - 1, : int(n_states[L - 1])] = 1.0
        for t in range(L - 2, -1, -1):
            nst = int(n_states[t])
            nsn = int(n_states[t + 1])
            c1 = syn_codons[t, :nst]
            c2 = syn_codons[t + 1, :nsn]
            w = d_mat[np.ix_(c1, c2)] * syn_probs[t + 1, :nsn][None, :] * b_vec[t + 1, :nsn][None, :]
            b_vec[t, :nst] = w.sum(axis=1)
            mx = float(b_vec[t, :nst].max())
            if mx > 0.0:
                b_vec[t, :nst] /= mx
        ns0 = int(n_states[0])
        p0_marg = syn_probs[0, :ns0] * b_vec[0, :ns0]
        p0_marg /= p0_marg.sum()
        p0_cdf = np.cumsum(p0_marg)
        p0_cdf[-1] = 1.0
        trans_cdf = np.ones((L - 1, 6, 6), dtype=np.float64)
        for t in range(L - 1):
            nst = int(n_states[t])
            nsn = int(n_states[t + 1])
            c1 = syn_codons[t, :nst]
            c2 = syn_codons[t + 1, :nsn]
            tw = d_mat[np.ix_(c1, c2)] * syn_probs[t + 1, :nsn][None, :] * b_vec[t + 1, :nsn][None, :]
            tw /= tw.sum(axis=1, keepdims=True)
            cdf = np.cumsum(tw, axis=1)
            cdf[:, -1] = 1.0
            trans_cdf[t, :nst, :nsn] = cdf

        mc_timings = {}
        ps = STD_CODE.pair_stop[1]  # +2
        for R in (1000, 10000, 100000):
            t1 = time.perf_counter()
            u = rng.random((R, L))
            idx_state = np.empty((R, L), dtype=np.int32)
            idx_state[:, 0] = np.argmax(u[:, 0:1] <= p0_cdf[None, :ns0], axis=1)
            drawn = np.empty((R, L), dtype=np.int32)
            drawn[:, 0] = syn_codons[0, idx_state[:, 0]]
            for t in range(1, L):
                nsn = int(n_states[t])
                row_cdfs = trans_cdf[t - 1, idx_state[:, t - 1], :nsn]
                idx_state[:, t] = np.argmax(u[:, t : t + 1] <= row_cdfs, axis=1)
                drawn[:, t] = syn_codons[t, idx_state[:, t]]
            stops = np.zeros(R, dtype=np.int32)
            for t in range(L - 1):
                stops += ps[drawn[:, t], drawn[:, t + 1]]
            p0_mc = float(np.mean(stops == 0))
            mc_ms = 1000.0 * (time.perf_counter() - t1)
            mc_timings[str(R)] = {
                "mc_ms": round(mc_ms, 3),
                "speedup_vs_tm": round(mc_ms / max(tm_ms, 1e-6), 1),
                "mc_p0": p0_mc,
            }

        rows.append({
            "len_aa": L,
            "tm_ms": round(tm_ms, 4),
            "tm_p0": float(tm_res["p_tail"]),
            "tm_log10_p0": round(float(tm_res["log10_p_tail"]), 3),
            "mc": mc_timings,
        })
    return {"speed_and_precision": rows}


def bench_cis_vs_dual_sim(rng: np.random.Generator) -> dict:
    gc3_grid = [0.25, 0.35, 0.50, 0.65, 0.75]
    cis_p1, cis_p2, dual_p1, dual_p2 = [], [], [], []
    cis_all, dual_all = [], []
    d4d_cis, d4d_dual = [], []

    for i in range(40):
        gc3 = gc3_grid[i % len(gc3_grid)]
        mat_p1 = simulate_alignment(
            "gamma_cis", n_species=16, n_cod_total=180, ov_start=40, ov_end=115,
            frame_label="+1", gc3=gc3, d_4d=0.90, cis_conserve_prob=0.85, rng=rng,
        )
        ev1 = evaluate_dual_interval(mat_p1, 40, 115, "+1")
        cis_p1.append(ev1["lambda_star"])
        cis_all.append(ev1["lambda_star"])
        d4d_cis.append(ev1["delta_4d"])

        mat_p2 = simulate_alignment(
            "gamma_cis", n_species=16, n_cod_total=180, ov_start=40, ov_end=115,
            frame_label="+2", gc3=gc3, d_4d=0.90, cis_conserve_prob=0.85, rng=rng,
        )
        ev2 = evaluate_dual_interval(mat_p2, 40, 115, "+2")
        cis_p2.append(ev2["lambda_star"])
        cis_all.append(ev2["lambda_star"])
        d4d_cis.append(ev2["delta_4d"])

    for i in range(40):
        gc3 = gc3_grid[i % len(gc3_grid)]
        mat_d1 = simulate_alignment(
            "gamma_dual", n_species=16, n_cod_total=180, ov_start=40, ov_end=115,
            frame_label="+1", gc3=gc3, d_4d=0.90, rng=rng,
        )
        ev1 = evaluate_dual_interval(mat_d1, 40, 115, "+1")
        dual_p1.append(ev1["lambda_star"])
        dual_all.append(ev1["lambda_star"])
        d4d_dual.append(ev1["delta_4d"])

        mat_d2 = simulate_alignment(
            "gamma_dual", n_species=16, n_cod_total=180, ov_start=40, ov_end=115,
            frame_label="+2", gc3=gc3, d_4d=0.90, rng=rng,
        )
        ev2 = evaluate_dual_interval(mat_d2, 40, 115, "+2")
        dual_p2.append(ev2["lambda_star"])
        dual_all.append(ev2["lambda_star"])
        d4d_dual.append(ev2["delta_4d"])

    def _stats(vals, thr):
        arr = np.asarray(vals, dtype=np.float64)
        return round(float(np.mean(arr >= thr)), 4)

    return {
        "n_cis_per_frame": 40,
        "n_dual_per_frame": 40,
        "roc_auc_lambda_star_all": round(_roc_auc(dual_all, cis_all), 5),
        "roc_auc_lambda_star_p1": round(_roc_auc(dual_p1, cis_p1), 5),
        "roc_auc_lambda_star_p2": round(_roc_auc(dual_p2, cis_p2), 5),
        "roc_auc_delta_4d_all": round(_roc_auc(d4d_dual, d4d_cis), 5),
        "fpr_cis_p1": {"8": _stats(cis_p1, 8.0), "10": _stats(cis_p1, 10.0), "15": _stats(cis_p1, 15.0)},
        "fpr_cis_p2": {"8": _stats(cis_p2, 8.0), "10": _stats(cis_p2, 10.0), "15": _stats(cis_p2, 15.0)},
        "fpr_cis_all": {"8": _stats(cis_all, 8.0), "10": _stats(cis_all, 10.0), "15": _stats(cis_all, 15.0)},
        "tpr_dual_p1": {"8": _stats(dual_p1, 8.0), "10": _stats(dual_p1, 10.0), "15": _stats(dual_p1, 15.0)},
        "tpr_dual_p2": {"8": _stats(dual_p2, 8.0), "10": _stats(dual_p2, 10.0), "15": _stats(dual_p2, 15.0)},
        "tpr_dual_all": {"8": _stats(dual_all, 8.0), "10": _stats(dual_all, 10.0), "15": _stats(dual_all, 15.0)},
    }


def bench_power_horizon(rng: np.random.Generator) -> dict:
    lengths = [35, 50, 75, 100, 150]
    divs = [0.30, 0.60, 0.90, 1.50]
    n_reps = 20
    cells = []
    for L in lengths:
        for d4 in divs:
            scores = []
            for r in range(n_reps):
                fr = "+1" if (r % 2 == 0) else "+2"
                ov_s = 35
                ov_e = ov_s + L
                mat = simulate_alignment(
                    "gamma_dual", n_species=16, n_cod_total=ov_e + 45, ov_start=ov_s, ov_end=ov_e,
                    frame_label=fr, gc3=0.50, d_4d=d4, rng=rng,
                )
                ev = evaluate_dual_interval(mat, ov_s, ov_e, fr)
                scores.append(ev["lambda_star"])
            arr = np.asarray(scores, dtype=np.float64)
            cells.append({
                "len_aa": L,
                "d_4d": d4,
                "n_reps": n_reps,
                "power_10b": round(float(np.mean(arr >= 10.0)), 4),
                "power_15b": round(float(np.mean(arr >= 15.0)), 4),
                "median_lambda_star": round(float(np.median(arr)), 2),
            })
    return {"lengths": lengths, "d4d_grid": divs, "cells": cells}


def bench_shadowing_v2(rng: np.random.Generator) -> dict:
    # 1. Real 26 Arch-1 C5-MTases & homology-negative controls using dinucleotide-coupled MRF
    c5_path = SEQ_ROOT / "c5mtase-plus1-overprint/data/gtdb2339_c5mtase_plus1_census.json"
    ctrl_path = SEQ_ROOT / "c5mtase-plus1-overprint/data/gtdb2339_ctrl_c5mtases.json"
    c5_data = json.loads(c5_path.read_text())
    ctrl_data = json.loads(ctrl_path.read_text())

    arch1_recs = []
    seen = set()
    for r in c5_data["overprinted"]:
        if r.get("arch") == "ARCH1_OVERPRINTED_FULL_IX" and r["motif4"] in ("FPCQ", "TPCQ", "SPCQ"):
            if r["acc"] not in seen:
                seen.add(r["acc"])
                arch1_recs.append(r)

    def _eval_mt(rec: dict) -> dict | None:
        hnt = rec["hnt"].upper()
        n_cod = len(hnt) // 3
        if n_cod < 200:
            return None
        cods = encode_codons(hnt[: 3 * n_cod])
        pcq = rec.get("pcq")
        if pcq is None:
            pcq = rec["hprot"].find("PCQ") - 1
        if pcq < 35 or pcq + 120 > n_cod:
            return None
        c_s, c_e = max(0, pcq - 30), min(n_cod, pcq + 120)
        flank = np.concatenate([cods[: max(0, c_s - 5)], cods[min(n_cod, c_e + 5) :]])
        sub = cods[c_s:c_e]
        if np.any(sub < 0) or len(flank) < 30:
            return None
        probs = compute_flanking_codon_probs(flank, pseudocount=0.25)
        dinuc_w = compute_dinuc_potentials(flank)
        obs = STD_CODE.count_stops_all_frames(hnt[3 * c_s : 3 * c_e])
        tm_p1 = exact_stop_null(sub, probs, "+1", obs_stops=obs["+1"], dinuc_w=dinuc_w)
        tm_m0 = exact_stop_null(sub, probs, "-0", obs_stops=obs["-0"], dinuc_w=dinuc_w)
        cond_m0 = exact_conditioned_shadow(
            sub, probs, "+1", "-0", target_k=obs["+1"], dinuc_w=dinuc_w
        ) if obs["+1"] <= 5 else tm_m0["expected_stops"]
        return {
            "obs_p1": obs["+1"],
            "exp_p1": tm_p1["expected_stops"],
            "obs_m0": obs["-0"],
            "uncond_m0": tm_m0["expected_stops"],
            "cond_m0": cond_m0,
        }

    ov_rows = [x for r in arch1_recs if (x := _eval_mt(r)) is not None]
    ctrl_rows = [x for r in ctrl_data["controls"] if (x := _eval_mt(r)) is not None]

    # 2. 80 CTMC-simulated +1 overprints (independent deterministic seed=101, matching test_06)
    sim_rng = np.random.default_rng(101)
    sim_obs, sim_uncond, sim_cond = [], [], []
    for _ in range(80):
        mat = simulate_alignment(
            "gamma_dual", n_species=12, n_cod_total=240, ov_start=65, ov_end=175,
            frame_label="+1", gc3=0.35, d_4d=0.90, rng=sim_rng,
        )
        flank = np.concatenate([mat[0, :60], mat[0, 180:]])
        probs = compute_flanking_codon_probs(flank, pseudocount=0.25)
        dinuc_w = compute_dinuc_potentials(flank)
        cod_in = mat[0, 65:175]
        cnts = STD_CODE.count_stops_all_frames("".join(CODONS[int(c)] for c in cod_in))
        obs_s = cnts["-0"]
        e_un = exact_stop_null(cod_in, probs, "-0", obs_stops=obs_s, dinuc_w=dinuc_w)["expected_stops"]
        e_co = exact_conditioned_shadow(cod_in, probs, "+1", "-0", target_k=cnts["+1"], dinuc_w=dinuc_w)
        if e_co >= 0.0:
            sim_obs.append(obs_s)
            sim_uncond.append(e_un)
            sim_cond.append(e_co)

    arch1_med_obs = float(np.median([r["obs_m0"] for r in ov_rows]))
    arch1_med_uncond = float(np.median([r["uncond_m0"] for r in ov_rows]))
    arch1_med_cond = float(np.median([r["cond_m0"] for r in ov_rows]))

    sim_med_obs = float(np.median(sim_obs))
    sim_med_uncond = float(np.median(sim_uncond))
    sim_med_cond = float(np.median(sim_cond))
    sim_mean_obs = float(np.mean(sim_obs))
    sim_mean_uncond = float(np.mean(sim_uncond))
    sim_mean_cond = float(np.mean(sim_cond))

    # Hard assertions preventing v1 Figure 3B contradiction
    assert arch1_med_cond < arch1_med_uncond, f"Arch1 cond {arch1_med_cond} >= uncond {arch1_med_uncond}"
    assert abs(arch1_med_cond - arch1_med_obs) < abs(arch1_med_uncond - arch1_med_obs), (
        f"Arch1 cond {arch1_med_cond} not closer to obs {arch1_med_obs} than uncond {arch1_med_uncond}"
    )
    assert sim_med_cond < sim_med_uncond, f"Sim cond med {sim_med_cond} >= uncond med {sim_med_uncond}"
    assert abs(sim_med_cond - sim_med_obs) < abs(sim_med_uncond - sim_med_obs), (
        f"Sim cond med {sim_med_cond} not closer to obs {sim_med_obs} than uncond {sim_med_uncond}"
    )
    assert sim_mean_cond < sim_mean_uncond, f"Sim cond mean {sim_mean_cond} >= uncond mean {sim_mean_uncond}"
    assert abs(sim_mean_cond - sim_mean_obs) < abs(sim_mean_uncond - sim_mean_obs), (
        f"Sim cond mean {sim_mean_cond} not closer to obs {sim_mean_obs} than uncond {sim_mean_uncond}"
    )

    return {
        "c5mtase_v2": {
            "n_arch1": len(ov_rows),
            "n_ctrl": len(ctrl_rows),
            "arch1_median_obs_p1": round(float(np.median([r["obs_p1"] for r in ov_rows])), 2),
            "arch1_median_exp_p1": round(float(np.median([r["exp_p1"] for r in ov_rows])), 2),
            "arch1_median_obs_m0": round(arch1_med_obs, 2),
            "arch1_median_uncond_exp_m0": round(arch1_med_uncond, 2),
            "arch1_median_cond_exp_m0": round(arch1_med_cond, 2),
            "ctrl_median_obs_p1": round(float(np.median([r["obs_p1"] for r in ctrl_rows])), 2),
            "ctrl_median_exp_p1": round(float(np.median([r["exp_p1"] for r in ctrl_rows])), 2),
            "ctrl_median_obs_m0": round(float(np.median([r["obs_m0"] for r in ctrl_rows])), 2),
            "ctrl_median_uncond_exp_m0": round(float(np.median([r["uncond_m0"] for r in ctrl_rows])), 2),
        },
        "sim_80_p1_m0": {
            "n_replicates": len(sim_obs),
            "median_obs_m0_stops": round(sim_med_obs, 2),
            "median_uncond_exp_m0_stops": round(sim_med_uncond, 2),
            "median_cond_exp_m0_stops": round(sim_med_cond, 2),
            "mean_obs_m0_stops": round(sim_mean_obs, 2),
            "mean_uncond_exp_m0_stops": round(sim_mean_uncond, 2),
            "mean_cond_exp_m0_stops": round(sim_mean_cond, 2),
        },
    }


def main():
    t0 = time.perf_counter()
    rng = np.random.default_rng(20261214)

    print("1/4 Benchmarking Exact O(L) Dinucleotide TM vs Monte Carlo...", flush=True)
    tm_mc = bench_tm_vs_mc(rng)

    print("2/4 Benchmarking LG+WC-stem Gamma_cis vs Gamma_dual (+1 and +2 separately)...", flush=True)
    cis_dual = bench_cis_vs_dual_sim(rng)
    print(f"    cis FPR @ 8b: +1={cis_dual['fpr_cis_p1']['8']}, +2={cis_dual['fpr_cis_p2']['8']} | ROC-AUC={cis_dual['roc_auc_lambda_star_all']}", flush=True)

    print("3/4 Mapping v2 Detection Power Horizon (length x d_4D)...", flush=True)
    power = bench_power_horizon(rng)

    print("4/4 Auditing Theorem 2 Conditioned Shadowing (Arch-1 C5-MTases & 80 sim)...", flush=True)
    shad = bench_shadowing_v2(rng)
    print(f"    Arch1 (-0): obs={shad['c5mtase_v2']['arch1_median_obs_m0']}, uncond={shad['c5mtase_v2']['arch1_median_uncond_exp_m0']}, cond={shad['c5mtase_v2']['arch1_median_cond_exp_m0']}", flush=True)
    print(f"    Sim80 (-0): med obs={shad['sim_80_p1_m0']['median_obs_m0_stops']}, uncond={shad['sim_80_p1_m0']['median_uncond_exp_m0_stops']}, cond={shad['sim_80_p1_m0']['median_cond_exp_m0_stops']} | mean obs={shad['sim_80_p1_m0']['mean_obs_m0_stops']}, uncond={shad['sim_80_p1_m0']['mean_uncond_exp_m0_stops']}, cond={shad['sim_80_p1_m0']['mean_cond_exp_m0_stops']}", flush=True)

    out = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "tm_vs_mc": tm_mc,
        "cis_vs_dual_sim": cis_dual,
        "power_horizon": power,
        "shadowing_v2": shad,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nDone in {out['elapsed_s']}s -> {OUT_PATH}")


if __name__ == "__main__":
    main()
