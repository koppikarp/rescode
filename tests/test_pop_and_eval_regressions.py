"""
Regression tests for PR 1:
  1. N-terminal start-codon scan stride & Kozak 'adequate' ranking in scripts/08_run_gate3_dual_sweep.py.
  2. Tie-invariant PR-AUC (average precision) in scripts/06b_run_gate2_real_baselines.py and
     scripts/06_run_gate2_benchmarks.py.
  3. exact_cmh_3stratum dynamic root bracketing, relative two-sided tie tolerance,
     log-space mdl_pop_bits without underflow, and infinite common_or handling in rescode/pop_genetics.py.
"""
from __future__ import annotations

import importlib.util
import math
import unittest
from pathlib import Path

from rescode.pop_genetics import exact_cmh_3stratum

ROOT = Path(__file__).resolve().parents[1]


def _load_script_module(rel_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestPopAndEvalRegressions(unittest.TestCase):
    def test_01_nterminal_start_codon_scan_stride_and_adequate_kozak(self):
        mod08 = _load_script_module("scripts/08_run_gate3_dual_sweep.py", "script08_mod")

        # +1 frame: strong Kozak ATG at nt_p = 10 (10 % 3 == 1), c_start = 3 (< 20)
        # Context around nt 10: [7..14) = "ACCATGG" (A at -3, G at +4 -> strong)
        cds_p1 = "GCTGCTG" + "ACCATGG" + "GCT" * 60
        feats_p1 = mod08._extract_alt_orf_features(cds_p1, 3, 50, "+1", [(0, len(cds_p1), "chr1:1-200")])
        self.assertEqual(feats_p1["start_codon"], "ATG")
        self.assertEqual(feats_p1["kozak"], "strong")

        # +2 frame: strong Kozak ATG at nt_p = 8 (8 % 3 == 2), c_start = 0 (< 20)
        # Context around nt 8: [5..12) = "GCCATGG" (G at -3, G at +4 -> strong)
        cds_p2 = "GCTGC" + "GCCATGG" + "GCT" * 60
        feats_p2 = mod08._extract_alt_orf_features(cds_p2, 0, 50, "+2", [(0, len(cds_p2), "chr1:1-200")])
        self.assertEqual(feats_p2["start_codon"], "ATG")
        self.assertEqual(feats_p2["kozak"], "strong")

        # Kozak ranking: 'adequate' ATG (same tier vs 'weak' ATG) must beat 'weak' ATG
        # nt 91 (+1): ctx [88:95] = "CCCATGA" (weak); nt 100 (+1): ctx [97:104] = "ACCATGA" (adequate)
        buf = list("GCT" * 80)
        buf[88:95] = list("CCCATGA")   # nt_p = 91 (+1), rel_cod = 0, weak
        buf[97:104] = list("ACCATGA")  # nt_p = 100 (+1), rel_cod = 3, adequate
        cds_kz = "".join(buf)
        feats_kz = mod08._extract_alt_orf_features(cds_kz, 30, 70, "+1", [(0, len(cds_kz), "chr1:1-240")])
        self.assertEqual(feats_kz["start_codon"], "ATG")
        self.assertEqual(feats_kz["kozak"], "adequate")

    def test_02_pr_auc_tie_invariance(self):
        for rel_path, mod_name in (
            ("scripts/06b_run_gate2_real_baselines.py", "script06b_mod"),
            ("scripts/06_run_gate2_benchmarks.py", "script06_mod"),
        ):
            mod = _load_script_module(rel_path, mod_name)

            # All-zero useless classifier: true PR-AUC = n_pos / (n_pos + n_neg) = 8/43 = 0.1860
            y_true = [1] * 8 + [0] * 35
            y_zero = [0.0] * 43
            res_fwd = mod.compute_roc_pr_auc(y_true, y_zero)
            res_rev = mod.compute_roc_pr_auc(list(reversed(y_true)), y_zero)
            self.assertAlmostEqual(res_fwd["pr_auc"], round(8.0 / 43.0, 4), places=4)
            self.assertEqual(res_fwd["pr_auc"], res_rev["pr_auc"])
            self.assertAlmostEqual(res_fwd["roc_auc"], 0.5, places=4)

            # Tied positives/negatives mixed with higher-scoring positives
            y_mix = [1, 1, 0, 0, 0]
            s_mix = [10.0, 0.0, 0.0, 0.0, 0.0]
            # Threshold 10: TP=1, FP=0 -> rec=0.5, prec=1.0 -> +0.5
            # Threshold 0:  TP=2, FP=3 -> rec=1.0, prec=0.4 -> +0.2  => AP = 0.70
            r_mix_fwd = mod.compute_roc_pr_auc(y_mix, s_mix)
            r_mix_rev = mod.compute_roc_pr_auc([1, 0, 0, 0, 1], [10.0, 0.0, 0.0, 0.0, 0.0])
            self.assertAlmostEqual(r_mix_fwd["pr_auc"], 0.7, places=4)
            self.assertEqual(r_mix_fwd["pr_auc"], r_mix_rev["pr_auc"])

    def test_03_exact_cmh_3stratum_brackets_ties_underflow_and_common_or(self):
        # 1. Dynamic bracketing: extreme tables outside exp(±12) must not crash
        for tab in ([(1, 99, 99, 1)], [(99, 1, 1, 99)], [(0, 2000, 2000, 0)]):
            res = exact_cmh_3stratum(tab)
            self.assertTrue(math.isfinite(res["z"]))
            self.assertLessEqual(res["exact_ci_lo"], res["exact_ci_hi"])

        # 2. Relative two-sided tie tolerance: no 40M x inflation when p_obs << 1e-12
        r_ext = exact_cmh_3stratum([(0, 40, 80, 20)])
        self.assertLess(r_ext["p_exact_one_sided_less"], 1e-19)
        self.assertAlmostEqual(r_ext["p_exact_two_sided"], r_ext["p_exact_one_sided_less"], places=25)

        # 3. Log-space mdl_pop_bits must not underflow to 0.0 on extreme purifying tables
        r_uf = exact_cmh_3stratum([(0, 1000, 1000, 10)])
        # Exact: -log2(C(1010,1000)/C(2010,1000)) - 0.5*log2(1000) ≈ 1921.22 bits
        self.assertGreater(r_uf["mdl_pop_bits"], 1900.0)
        self.assertLess(r_uf["mdl_pop_bits"], 1950.0)

        # 4. Exact p_h1 = 1.0 limit when obs_sum == lo_sum (exact_mle == 0.0)
        r_zero = exact_cmh_3stratum([(0, 300, 300, 1)])
        expected_llr = (
            -math.lgamma(302) + math.lgamma(301) + math.lgamma(2)
            + math.lgamma(602) - math.lgamma(302) - math.lgamma(301)
        ) / math.log(2.0) - 0.5 * math.log2(300)
        self.assertAlmostEqual(r_zero["mdl_pop_bits"], expected_llr, places=8)

        # 5. Infinite common_or when or_den == 0 and or_num > 0
        r_inf = exact_cmh_3stratum([(5, 0, 0, 5)])
        self.assertTrue(math.isinf(r_inf["common_or"]) and r_inf["common_or"] > 0)
        self.assertTrue(math.isinf(r_inf["exact_mle_or"]) and r_inf["exact_mle_or"] > 0)

        # 6. Multi-stratum interior MLE parity against exact reference
        r_multi = exact_cmh_3stratum([(2, 5, 25, 3), (0, 29, 83, 267), (0, 6, 11, 172)])
        self.assertLess(r_multi["exact_mle_or"], 0.15)
        self.assertLess(r_multi["p_exact_one_sided_less"], 1e-4)
        self.assertGreater(r_multi["mdl_pop_bits"], 10.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
