#!/usr/bin/env python3
"""
Step 7A: Consolidate all verified RESCODE outputs into master_rescode_results.json
and verify cross-dataset numerical consistency.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

RES_DIR = Path(__file__).resolve().parents[1] / "results"


def shannon_entropy(seq: str) -> float:
    if not seq:
        return 0.0
    c = Counter(seq)
    n = len(seq)
    return -sum((v / n) * math.log2(v / n) for v in c.values())


def main() -> None:
    syn = json.loads((RES_DIR / "synthetic_calibration.json").read_text())
    code_aud = json.loads((RES_DIR / "prok_phage_code_audit.json").read_text())
    dual_aud = json.loads((RES_DIR / "prok_phage_dual_audit.json").read_text())
    hum_aud = json.loads((RES_DIR / "human_100way_audit.json").read_text())

    # Sensitive & strict operating points from synthetic sample distributions
    dists = syn["adversarial_cis"]["sample_distributions"]
    op_points = {}
    for thr in (6.0, 8.0, 10.0, 12.0, 15.0, 20.0):
        op_points[str(thr)] = {
            "lambda_star_tpr": round(float(np.mean(np.array(dists["gamma_dual"]["lambda_star"]) >= thr)), 4),
            "lambda_star_fpr_gamma0": round(float(np.mean(np.array(dists["gamma0"]["lambda_star"]) >= thr)), 4),
            "lambda_star_fpr_cis": round(float(np.mean(np.array(dists["gamma_cis"]["lambda_star"]) >= thr)), 4),
            "lambda0_tpr": round(float(np.mean(np.array(dists["gamma_dual"]["lambda_vs_gamma0"]) >= thr)), 4),
            "lambda0_fpr_cis": round(float(np.mean(np.array(dists["gamma_cis"]["lambda_vs_gamma0"]) >= thr)), 4),
        }

    # High-complexity human dual-coding leads (entropy >= 3.25 bits, delta_4d >= 0.08)
    hc_human = []
    for h in hum_aud["top_60_unique_genes"]:
        ent = shannon_entropy(h.get("alt_protein", ""))
        if ent >= 3.25 and h["delta_4d"] >= 0.08:
            rec = dict(h)
            rec["shannon_entropy"] = round(ent, 3)
            hc_human.append(rec)

    # Assertions verifying all three historical discoveries + controls
    tard_hits = [
        r for r in code_aud["prokaryotes"]["controls_and_outliers"]
        if r["role"] == "tardisphaera_uba168" and r["top_class"] == "sense_to_stop" and r["top_label"] == "CGA"
    ]
    assert len(tard_hits) == 13, f"Expected 13 Tardisphaera CGA->* hits, got {len(tard_hits)}"
    assert code_aud["tardisphaera_pass2"]["pass2_locked_cga_hits"][0]["n_locked"] == 13

    c5_hits = dual_aud["c5mtase_cohort_audit"]["arch1_msa_rescode_hits"]
    assert c5_hits[0]["frame"] == "+1" and c5_hits[0]["lambda_star"] > 100.0
    assert len(dual_aud["c5mtase_cohort_audit"]["ctrl_msa_rescode_hits"]) == 0

    nc = hum_aud["named_controls"]
    assert nc["PRRC2B"]["lambda_star"] > 50.0 and nc["PRRC2A"]["lambda_star"] > 45.0
    assert nc["PRRC2C_paralog_span"]["lambda_star"] < 0.0
    assert nc["SRSF3"]["lambda_star"] < 0.0 and nc["TRA2B"]["lambda_star"] < 0.0
    assert hum_aud["prrc2_popgen_and_pass2"]["gnomad_pooled_prrc2a_b_f0_syn"]["p_exact_one_sided_less"] < 1e-4

    master = {
        "synthetic_calibration": {
            "tm_vs_mc": syn["tm_vs_mc"],
            "adversarial_cis_summary": {
                k: {kk: vv for kk, vv in syn["adversarial_cis"][k].items() if kk != "thresholds"}
                for k in ("naive_delta_4d", "lambda_vs_gamma0", "rescode_lambda_star")
            },
            "operating_points": op_points,
            "sample_distributions": dists,
            "power_horizon": syn["power_horizon"],
            "shadowing_stress": syn["shadowing_stress"],
            "gamma_code_calibration": syn["gamma_code_calibration"],
        },
        "prok_phage_code_audit": code_aud,
        "prok_phage_dual_audit": dual_aud,
        "human_100way_audit": {
            **hum_aud,
            "high_complexity_d4d_leads": hc_human,
        },
    }
    out_p = RES_DIR / "master_rescode_results.json"
    out_p.write_text(json.dumps(master, indent=2))
    print(f"Compiled master results -> {out_p}")
    print(f"  Tardisphaera CGA->* clade: {len(tard_hits)}/13; Pass-2 aRF1 R123: {code_aud['tardisphaera_pass2']['pass2_locked_cga_hits'][0]['lambda_rec2_bits']} bits")
    print(f"  C5-MTase Arch1 +1: {c5_hits[0]['lambda_star']:.2f} bits (ctrl hits: 0); Phage spanin +1: {dual_aud['phage_blind_scan']['top_40'][2]['lambda_star']:.1f} bits")
    print(f"  Human PRRC2B: {nc['PRRC2B']['lambda_star']:.2f}b, PRRC2A: {nc['PRRC2A']['lambda_star']:.2f}b, PRRC2C: {nc['PRRC2C_paralog_span']['lambda_star']:.2f}b, high-complexity leads: {len(hc_human)}")


if __name__ == "__main__":
    main()
