#!/usr/bin/env python3
"""
Step 3: Adversarial Synthetic Calibration Benchmark for RESCODE.

Quantifies:
  1. Exact Transfer-Matrix vs Monte Carlo (R = 1e3, 1e4, 1e5) runtime speedup & precision.
  2. ROC/AUC and False-Positive Rate against strong Gamma_cis RNA/DNA hairpins
     comparing naive delta_4D, Lambda vs Gamma_0, and RESCODE adversarial Lambda*.
  3. Detection power horizon across length (25..150 aa) x divergence (d_4D 0.15..3.0).
  4. Cross-frame Conditioned Shadowing subtraction on pure +1 overprints (Frame -0).
  5. Gamma_code symbol-table perturbation calibration across GC3 extremes.

Saves results to rescode/results/synthetic_calibration.json.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from rescode.genetics import ALT_FRAMES, CODONS, STD_CODE, encode_codons
from rescode.mdl_code import score_genome_code_residuals
from rescode.mdl_dual import evaluate_dual_interval
from rescode.simulator import simulate_alignment, simulate_code_perturbation_hits
from rescode.transfer_matrix import (
    build_synonymous_chain,
    compute_flanking_codon_probs,
    exact_conditioned_shadow,
    exact_stop_null,
)

OUT_PATH = Path(__file__).resolve().parents[1] / "results" / "synthetic_calibration.json"


def _roc_auc(pos_scores: list[float], neg_scores: list[float]) -> float:
    pos = np.array(pos_scores, dtype=np.float64)
    neg = np.array(neg_scores, dtype=np.float64)
    # Exact Mann-Whitney U AUC
    wins = 0.0
    for p in pos:
        wins += float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg))
    return wins / max(1, len(pos) * len(neg))


def bench_tm_vs_mc(rng: np.random.Generator) -> dict:
    sense = [c for c in CODONS if STD_CODE.table[c] != "*"]
    flank = encode_codons("".join(sense[int(rng.integers(len(sense)))] for _ in range(500)))
    probs = compute_flanking_codon_probs(flank, pseudocount=0.25)
    rows = []

    for L in (40, 80, 120):
        # Construct stop-free test sequence of length L
        cods = encode_codons("".join(sense[int(rng.integers(len(sense)))] for _ in range(L)))
        n_states, syn_codons, syn_probs = build_synonymous_chain(cods, probs)

        t0 = time.perf_counter()
        n_tm_reps = 200
        for _ in range(n_tm_reps):
            tm_res = exact_stop_null(cods, probs, "+2", obs_stops=0, use_cpp=True)
        tm_ms = 1000.0 * (time.perf_counter() - t0) / n_tm_reps

        mc_timings = {}
        ps = STD_CODE.pair_stop[1]  # +2
        for R in (1000, 10000, 100000):
            t1 = time.perf_counter()
            drawn = np.empty((R, L), dtype=np.int32)
            for t in range(L):
                ns = int(n_states[t])
                drawn[:, t] = rng.choice(syn_codons[t, :ns], size=R, p=syn_probs[t, :ns])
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

        rows.append(
            {
                "len_aa": L,
                "tm_ms": round(tm_ms, 4),
                "tm_p0": tm_res["p_tail"],
                "tm_log10_p0": round(tm_res["log10_p_tail"], 3),
                "mc": mc_timings,
            }
        )
    return {"speed_and_precision": rows}


def bench_adversarial_cis(rng: np.random.Generator) -> dict:
    gc3_grid = [0.20, 0.35, 0.50, 0.65, 0.80]
    cis_probs = [0.75, 0.85, 0.92]
    records = {"gamma0": [], "gamma_cis": [], "gamma_dual": []}

    # 300 neutral Gamma_0 (60 per GC3), 300 adversarial Gamma_cis, 300 Gamma_dual (+1 & +2)
    n_per = 300
    for i in range(n_per):
        gc3 = gc3_grid[i % len(gc3_grid)]
        fr = "+1" if (i % 2 == 0) else "+2"
        mat = simulate_alignment(
            "gamma0", n_species=16, n_cod_total=220, ov_start=40, ov_end=115,
            frame_label=fr, gc3=gc3, d_4d=0.90, f0_aa_div=0.14, rng=rng,
        )
        ev = evaluate_dual_interval(mat, 40, 115, fr)
        records["gamma0"].append({
            "gc3": gc3, "frame": fr, "delta_4d": ev["delta_4d"],
            "lambda_vs_gamma0": ev["lambda_vs_gamma0"], "lambda_star": ev["lambda_star"],
            "delta_L_stop": ev["delta_L_stop_bits"], "delta_L_phase": ev["delta_L_phase_bits"],
        })

    for i in range(n_per):
        gc3 = gc3_grid[i % len(gc3_grid)]
        cp = cis_probs[i % len(cis_probs)]
        fr = "+1" if (i % 2 == 0) else "+2"
        mat = simulate_alignment(
            "gamma_cis", n_species=16, n_cod_total=220, ov_start=40, ov_end=115,
            frame_label=fr, gc3=gc3, d_4d=0.90, f0_aa_div=0.14, cis_conserve_prob=cp, rng=rng,
        )
        ev = evaluate_dual_interval(mat, 40, 115, fr)
        records["gamma_cis"].append({
            "gc3": gc3, "cis_prob": cp, "frame": fr, "delta_4d": ev["delta_4d"],
            "lambda_vs_gamma0": ev["lambda_vs_gamma0"], "lambda_star": ev["lambda_star"],
            "delta_L_stop": ev["delta_L_stop_bits"], "delta_L_phase": ev["delta_L_phase_bits"],
        })

    for i in range(n_per):
        gc3 = gc3_grid[i % len(gc3_grid)]
        fr = "+1" if (i % 2 == 0) else "+2"
        mat = simulate_alignment(
            "gamma_dual", n_species=16, n_cod_total=220, ov_start=40, ov_end=115,
            frame_label=fr, gc3=gc3, d_4d=0.90, f0_aa_div=0.14, rng=rng,
        )
        ev = evaluate_dual_interval(mat, 40, 115, fr)
        records["gamma_dual"].append({
            "gc3": gc3, "frame": fr, "delta_4d": ev["delta_4d"],
            "lambda_vs_gamma0": ev["lambda_vs_gamma0"], "lambda_star": ev["lambda_star"],
            "delta_L_stop": ev["delta_L_stop_bits"], "delta_L_phase": ev["delta_L_phase_bits"],
        })

    def summarize_metric(key: str, thr_list: list[float]):
        pos = [r[key] for r in records["gamma_dual"]]
        n0 = [r[key] for r in records["gamma0"]]
        ncis = [r[key] for r in records["gamma_cis"]]
        out = {
            "auc_vs_gamma0": round(_roc_auc(pos, n0), 5),
            "auc_vs_gamma_cis": round(_roc_auc(pos, ncis), 5),
            "median_dual": round(float(np.median(pos)), 3),
            "median_gamma0": round(float(np.median(n0)), 3),
            "median_gamma_cis": round(float(np.median(ncis)), 3),
            "thresholds": {},
        }
        for thr in thr_list:
            out["thresholds"][str(thr)] = {
                "tpr_dual": round(float(np.mean(np.array(pos) >= thr)), 4),
                "fpr_gamma0": round(float(np.mean(np.array(n0) >= thr)), 4),
                "fpr_gamma_cis": round(float(np.mean(np.array(ncis) >= thr)), 4),
            }
        return out

    return {
        "n_per_class": n_per,
        "naive_delta_4d": summarize_metric("delta_4d", [0.10, 0.15, 0.20]),
        "lambda_vs_gamma0": summarize_metric("lambda_vs_gamma0", [15.0, 20.0, 25.0]),
        "rescode_lambda_star": summarize_metric("lambda_star", [12.0, 15.0, 20.0, 25.0]),
        "sample_distributions": {
            k: {
                "delta_4d": [round(r["delta_4d"], 4) for r in v],
                "lambda_vs_gamma0": [round(r["lambda_vs_gamma0"], 2) for r in v],
                "lambda_star": [round(r["lambda_star"], 2) for r in v],
            }
            for k, v in records.items()
        },
    }


def bench_power_horizon(rng: np.random.Generator) -> list[dict]:
    lengths = [25, 35, 50, 75, 100, 150]
    divs = [0.15, 0.25, 0.50, 1.00, 2.00, 3.00]
    grid = []
    for L in lengths:
        for d in divs:
            hits = []
            for rep in range(25):
                fr = "+2" if (rep % 2 == 0) else "+1"
                mat = simulate_alignment(
                    "gamma_dual", n_species=16, n_cod_total=max(160, L + 100),
                    ov_start=30, ov_end=30 + L, frame_label=fr, gc3=0.50,
                    d_4d=d, f0_aa_div=min(0.22, 0.15 * d + 0.04), rng=rng,
                )
                ev = evaluate_dual_interval(mat, 30, 30 + L, fr)
                hits.append(ev["lambda_star"])
            grid.append({
                "len_aa": L,
                "d_4d": d,
                "median_lambda_star": round(float(np.median(hits)), 2),
                "power_15bits": round(float(np.mean(np.array(hits) >= 15.0)), 3),
                "power_20bits": round(float(np.mean(np.array(hits) >= 20.0)), 3),
            })
    return grid


def bench_shadowing_stress(rng: np.random.Generator) -> dict:
    """Test Frame -0 false residual before vs after Conditioned Shadowing on 80 pure +1 overprints."""
    raw_m0_bits = []
    unshadowed_m0_bits = []
    p1_bits = []
    obs_m0_list = []
    uncond_m0_list = []
    cond_m0_list = []

    for _ in range(80):
        mat = simulate_alignment(
            "gamma_dual", n_species=16, n_cod_total=220, ov_start=40, ov_end=150,
            frame_label="+1", gc3=0.35, d_4d=1.20, f0_aa_div=0.14, rng=rng,
        )
        ev_p1 = evaluate_dual_interval(mat, 40, 150, "+1")
        ev_m0 = evaluate_dual_interval(mat, 40, 150, "-0")
        p1_bits.append(ev_p1["delta_L_stop_bits"])
        raw_m0_bits.append(ev_m0["delta_L_stop_bits"])
        # Evaluate conditioned shadowing residual on ref
        flank = np.concatenate([mat[0, :35], mat[0, 155:]])
        probs = compute_flanking_codon_probs(flank, pseudocount=0.25)
        cod_in = mat[0, 40:150]
        uncond_e = exact_stop_null(cod_in, probs, "-0", obs_stops=0)["expected_stops"]
        cond_e = exact_conditioned_shadow(cod_in, probs, "+1", "-0", target_k=0)
        uncond_m0_list.append(uncond_e)
        cond_m0_list.append(cond_e)
        obs_m0_list.append(ev_p1["mean_obs_stops_by_frame"]["-0"])
        unshadowed_m0_bits.append(ev_p1["max_opp_stop_bits"])

    return {
        "n_replicates": 80,
        "median_p1_stop_bits": round(float(np.median(p1_bits)), 2),
        "median_raw_m0_stop_bits": round(float(np.median(raw_m0_bits)), 2),
        "median_uncond_exp_m0_stops": round(float(np.median(uncond_m0_list)), 2),
        "median_cond_exp_m0_stops": round(float(np.median(cond_m0_list)), 2),
        "median_obs_m0_stops": round(float(np.median(obs_m0_list)), 2),
    }


def bench_gamma_code(rng: np.random.Generator) -> list[dict]:
    cases = [
        ("canonical", "CGA", "R"),
        ("sense_to_stop", "CGA", "*"),
        ("stop_to_sense", "TGA", "W"),
        ("sense_to_sense", "ATA", "M"),
        ("frameshift_plus1", "CGG", "R"),
    ]
    out = []
    for mode, cod, alt in cases:
        for gc3 in (0.25, 0.50, 0.75):
            hits, ctgs = simulate_code_perturbation_hits(
                mode=mode, target_codon=cod, alt_aa=alt, n_genes=220, gc3=gc3, rng=rng
            )
            res = score_genome_code_residuals(f"sim_{mode}_{gc3}", hits, contigs=ctgs)
            out.append({
                "true_mode": mode,
                "target_codon": cod,
                "gc3": gc3,
                "detected_class": res["top_class"],
                "detected_label": res["top_label"],
                "top_mdl_bits": res["top_mdl_bits"],
                "s2stop_bits": res["s2stop_mdl_bits"],
                "stop2s_bits": res["stop2s_mdl_bits"],
                "s2s_bits": res["s2s_mdl_bits"],
                "fs_bits": res["fs_mdl_bits"],
            })
    return out


def main():
    t0 = time.time()
    rng = np.random.default_rng(202612)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    print("1. Benchmarking Transfer-Matrix vs Monte Carlo...")
    tm_mc = bench_tm_vs_mc(rng)
    print("2. Running 900-locus adversarial Gamma_cis vs Gamma_dual calibration...")
    adv = bench_adversarial_cis(rng)
    print("3. Running 36-cell power horizon grid (L x d_4D)...")
    pwr = bench_power_horizon(rng)
    print("4. Running cross-frame shadowing stress test...")
    shad = bench_shadowing_stress(rng)
    print("5. Running synthetic Gamma_code calibration...")
    gcode = bench_gamma_code(rng)

    payload = {
        "elapsed_s": round(time.time() - t0, 2),
        "tm_vs_mc": tm_mc,
        "adversarial_cis": adv,
        "power_horizon": pwr,
        "shadowing_stress": shad,
        "gamma_code_calibration": gcode,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(f"Done in {payload['elapsed_s']}s -> {OUT_PATH}")
    print("AUC vs Gamma_cis | naive d4D:", adv["naive_delta_4d"]["auc_vs_gamma_cis"],
          "| Lambda0:", adv["lambda_vs_gamma0"]["auc_vs_gamma_cis"],
          "| RESCODE Lambda*:", adv["rescode_lambda_star"]["auc_vs_gamma_cis"])
    print("FPR_cis @ 15 bits | Lambda0:", adv["lambda_vs_gamma0"]["thresholds"]["15.0"]["fpr_gamma_cis"],
          "| RESCODE Lambda*:", adv["rescode_lambda_star"]["thresholds"]["15.0"]["fpr_gamma_cis"],
          "TPR:", adv["rescode_lambda_star"]["thresholds"]["15.0"]["tpr_dual"])


if __name__ == "__main__":
    main()
