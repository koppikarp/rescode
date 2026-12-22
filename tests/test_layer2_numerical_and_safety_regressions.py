"""Regression tests for Layer 2 numerical stability, CTMC nestedness/Godambe/flank masking,
C++ safety (>6-codon genetic codes, bounds, ctypes dtypes, reroot ref_leaf), and gap-sentinel preservation."""
from __future__ import annotations

import ctypes
import math
import unittest

import numpy as np
from scipy import linalg

from rescode.alignments import _trim_with_gap_sentinels
from rescode.ctmc_dual import (
    _collapse_cis_flanks,
    _compute_godambe_block_stats,
    _extract_interval_flanks_and_leaves,
    build_reversible_frame_matrices,
    eval_ctmc_conditional_cols,
    reroot_tree_at_leaf,
)
from rescode.genetics import GeneticCode, STANDARD_TABLE_STR, STD_CODE, encode_codons
from rescode.mdl_dual import compute_phylo_weights, evaluate_dual_interval
from rescode.transfer_matrix import (
    _load_cpp_lib,
    build_synonymous_chain,
    compute_flanking_codon_probs,
    exact_conditioned_shadow,
    exact_static_stop_llr,
    exact_stop_null,
)


class TestLayer2Regressions(unittest.TestCase):
    def test_b5_short_branch_uniformization_matches_expm(self):
        rng = np.random.default_rng(7)
        pi_loc = rng.uniform(0.005, 0.03, size=STD_CODE.n_sense)
        pi_loc /= pi_loc.sum()
        unique_h = np.array([5], dtype=np.int32)
        col_h = np.zeros(1, dtype=np.int32)

        # Two-leaf tree with very short branch t = 1e-4 where raw eigendecomp cancels
        edges = [(0, 2, 5e-5), (1, 2, 5e-5)]
        tree = reroot_tree_at_leaf(2, edges, ref_leaf=0)
        # Choose a 3-nucleotide codon transition (AAA=0 -> TTT=63 sense index)
        s0 = int(STD_CODE.idx64_to_sense[0])
        s1 = int(STD_CODE.idx64_to_sense[63])
        leaf_states = np.array([[s0], [s1]], dtype=np.int32)

        for eta_f, beta_f in ((0.0, 0.0), (0.65, 2.5)):
            sym_mats, pis = build_reversible_frame_matrices(
                pi_loc, unique_h, "+2", kappa=2.5, gamma_cpg=2.0, eta_0=0.35,
                eta_f=eta_f, beta_f=beta_f, normalize_rate=True, omega_0=0.25,
            )
            psq = np.sqrt(pis[0])
            ipsq = 1.0 / psq
            Q = (ipsq[:, None] * sym_mats[0]) * psq[None, :]
            P_expm = linalg.expm(1e-4 * Q)
            exact_ll = math.log2(max(1e-300, float(P_expm[s0, s1])))

            ll_cpp, _ = eval_ctmc_conditional_cols(
                tree, leaf_states, unique_h, col_h, pi_loc, "+2",
                kappa=2.5, gamma_cpg=2.0, eta_0=0.35, eta_f=eta_f, beta_f=beta_f,
                rate_scales=(1.0,), rate_weights=(1.0,), use_cpp=True, omega_0=0.25,
            )
            ll_py, _ = eval_ctmc_conditional_cols(
                tree, leaf_states, unique_h, col_h, pi_loc, "+2",
                kappa=2.5, gamma_cpg=2.0, eta_0=0.35, eta_f=eta_f, beta_f=beta_f,
                rate_scales=(1.0,), rate_weights=(1.0,), use_cpp=False, omega_0=0.25,
            )
            self.assertAlmostEqual(float(ll_cpp[0]), exact_ll, places=6)
            self.assertAlmostEqual(float(ll_py[0]), exact_ll, places=6)
            self.assertAlmostEqual(float(ll_cpp[0]), float(ll_py[0]), places=9)

    def test_b6_tilted_tm_monotonicity_and_no_underflow(self):
        # Long stop-rich repeat where old 2D PMF underflowed and gave obs=1 > obs=0 by +786 bits
        cods = encode_codons("TTCAAT" * 500)
        probs = compute_flanking_codon_probs([], pseudocount=1.0)
        r0 = exact_static_stop_llr(cods, probs, "+2", obs_stops=0, use_cpp=True)
        r1_cpp = exact_static_stop_llr(cods, probs, "+2", obs_stops=1, use_cpp=True)
        r1_py = exact_static_stop_llr(cods, probs, "+2", obs_stops=1, use_cpp=False)
        r2 = exact_static_stop_llr(cods, probs, "+2", obs_stops=2, use_cpp=True)

        self.assertGreater(r0["llr_mrf_bits"], r1_cpp["llr_mrf_bits"])
        self.assertGreater(r1_cpp["llr_mrf_bits"], r2["llr_mrf_bits"])
        self.assertAlmostEqual(r1_cpp["llr_mrf_bits"], r1_py["llr_mrf_bits"], places=7)
        self.assertGreater(r1_cpp["llr_mrf_bits"], 400.0)
        self.assertLess(r1_cpp["llr_mrf_bits"], r0["llr_mrf_bits"])

    def test_b7_seven_codon_genetic_codes_no_crash(self):
        # Candida CTG -> S (7 Ser codons) and Scenedesmus TAG -> L (7 Leu codons)
        candida_table = dict(STANDARD_TABLE_STR)
        candida_table["CTG"] = "S"
        candida = GeneticCode("Candida_CTG_S", candida_table)

        cods = encode_codons("TCTTCCTCCTCGAGTAGCCTG" * 10)
        probs = compute_flanking_codon_probs(cods, code=candida, pseudocount=0.25)
        n_states, syn_codons, syn_probs = build_synonymous_chain(cods, probs, code=candida)
        self.assertEqual(syn_codons.shape[1], 7)
        self.assertEqual(int(n_states.max()), 7)

        c_res = exact_stop_null(cods, probs, "+1", obs_stops=1, code=candida, use_cpp=True)
        p_res = exact_stop_null(cods, probs, "+1", obs_stops=1, code=candida, use_cpp=False)
        self.assertAlmostEqual(c_res["log2_p_zero"], p_res["log2_p_zero"], places=9)
        self.assertAlmostEqual(c_res["log2_p_tail"], p_res["log2_p_tail"], places=9)
        self.assertAlmostEqual(c_res["expected_stops"], p_res["expected_stops"], places=9)

        llr_c = exact_static_stop_llr(cods, probs, "+1", obs_stops=1, code=candida, use_cpp=True)
        llr_p = exact_static_stop_llr(cods, probs, "+1", obs_stops=1, code=candida, use_cpp=False)
        self.assertAlmostEqual(llr_c["llr_mrf_bits"], llr_p["llr_mrf_bits"], places=7)

        sh_c = exact_conditioned_shadow(cods, probs, "+1", "-0", target_k=0, code=candida, use_cpp=True)
        sh_p = exact_conditioned_shadow(cods, probs, "+1", "-0", target_k=0, code=candida, use_cpp=False)
        self.assertAlmostEqual(sh_c, sh_p, places=9)

    def test_b8_cpp_guards_int64_tree_and_nonzero_ref_leaf(self):
        lib = _load_cpp_lib()
        if lib is not None:
            # N=0 guard must not segfault
            dummy = np.zeros(1, dtype=np.float64)
            lib.ctmc_sym_eigh(
                ctypes.c_int32(0),
                dummy.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                dummy.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                dummy.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )

        rng = np.random.default_rng(23)
        edges = [(0, 4, 0.2), (1, 4, 0.2), (2, 5, 0.2), (3, 5, 0.2), (4, 5, 0.25)]
        # Reroot at ref_leaf=2 (non-zero!) AND cast tree integer arrays to int64
        tree_i32 = reroot_tree_at_leaf(4, edges, ref_leaf=2)
        tree_i64 = {
            **tree_i32,
            "parent": tree_i32["parent"].astype(np.int64),
            "post_order": tree_i32["post_order"].astype(np.int64),
            "node_to_leaf": tree_i32["node_to_leaf"].astype(np.int64),
        }
        pi_loc = np.full(STD_CODE.n_sense, 1.0 / STD_CODE.n_sense, dtype=np.float64)
        leaf_states = rng.integers(0, STD_CODE.n_sense, size=(4, 8), dtype=np.int64)
        unique_h = np.array([5, 19], dtype=np.int32)
        col_h = np.array([i % 2 for i in range(8)], dtype=np.int64)

        ll_32_cpp, _ = eval_ctmc_conditional_cols(
            tree_i32, leaf_states.astype(np.int32), unique_h, col_h.astype(np.int32),
            pi_loc, "+1", rate_scales=(0.5, 1.5), rate_weights=(1.0, 0.0), use_cpp=True,
        )
        ll_64_cpp, _ = eval_ctmc_conditional_cols(
            tree_i64, leaf_states, unique_h, col_h,
            pi_loc, "+1", rate_scales=(0.5, 1.5), rate_weights=(1.0, 0.0), use_cpp=True,
        )
        ll_64_py, _ = eval_ctmc_conditional_cols(
            tree_i64, leaf_states, unique_h, col_h,
            pi_loc, "+1", rate_scales=(0.5, 1.5), rate_weights=(1.0, 0.0), use_cpp=False,
        )
        np.testing.assert_allclose(ll_32_cpp, ll_64_cpp, atol=1e-10)
        np.testing.assert_allclose(ll_64_cpp, ll_64_py, atol=1e-10)

    def test_b9_nestedness_and_no_phantom_h0(self):
        rng = np.random.default_rng(31)
        n_sp, L = 6, 40
        seq_codons = np.full((n_sp, L), -1, dtype=np.int32)
        sense = STD_CODE.sense_codons
        seq_codons[:, 1 : L - 1] = rng.choice(sense, size=(n_sp, L - 2))
        # Ensure column 0 and column L-1 are gaps (-1) to test phantom h=0 exclusion
        leaf_states, unique_h, col_h_idx, valid_col = _extract_interval_flanks_and_leaves(
            seq_codons, 0, L, "+2", code=STD_CODE
        )
        self.assertFalse(bool(valid_col[0]))
        self.assertFalse(bool(valid_col[-1]))
        cis_h, cis_col_idx = _collapse_cis_flanks(unique_h, col_h_idx, "+2")

        edges = [(i, n_sp, 0.15) for i in range(n_sp)]
        tree = reroot_tree_at_leaf(n_sp, edges, ref_leaf=0)
        pi_loc = np.full(STD_CODE.n_sense, 1.0 / STD_CODE.n_sense, dtype=np.float64)

        ll_cis, _ = eval_ctmc_conditional_cols(
            tree, leaf_states, cis_h, cis_col_idx, pi_loc, "+2",
            kappa=2.5, gamma_cpg=2.0, eta_0=0.35, eta_f=0.0, beta_f=0.0,
            rate_scales=(0.8,), rate_weights=(1.0,), normalize_rate=True, omega_0=0.25,
        )
        ll_dual0, _ = eval_ctmc_conditional_cols(
            tree, leaf_states, unique_h, col_h_idx, pi_loc, "+2",
            kappa=2.5, gamma_cpg=2.0, eta_0=0.35, eta_f=0.0, beta_f=0.0,
            rate_scales=(0.8,), rate_weights=(1.0,), normalize_rate=True, omega_0=0.25,
        )
        np.testing.assert_allclose(ll_cis, ll_dual0, atol=1e-12)

    def test_b10_godambe_unbiased_for_non_multiple_of_3(self):
        rng = np.random.default_rng(42)
        # Constant positive mean with tiny variance: old array_split crushed n_c=38 by 95%
        diffs_39 = 1.0 + rng.normal(0.0, 0.05, size=39)
        diffs_38 = diffs_39[:38]
        g39 = _compute_godambe_block_stats(diffs_39, np.ones(39, dtype=bool), block_size=3)
        g38 = _compute_godambe_block_stats(diffs_38, np.ones(38, dtype=bool), block_size=3)
        self.assertGreater(g38["godambe_scale"], 0.6)
        self.assertGreater(g38["eff_llr_bits"], 25.0)
        self.assertAlmostEqual(g38["godambe_scale"], g39["godambe_scale"], delta=0.35)

    def test_b12_flank_masking_covers_zero_stop_ref_flanks(self):
        # Reference column 1 has +2 flank with 0 stop-inducing codons (next codon starts with CC -> no +2 stop)
        # Non-reference species 1 has next codon starting with AA (so +2 T-ending codons induce TAA stop!)
        c_aaa = encode_codons("AAA")[0]
        c_ccc = encode_codons("CCC")[0]
        c_gcc = encode_codons("GCC")[0]
        seq = np.array(
            [
                [c_ccc, c_gcc, c_ccc],  # ref: next starts CC -> 0 stops in +2
                [c_ccc, c_gcc, c_aaa],  # sp1: next starts AA -> stop profile differs!
                [c_ccc, c_gcc, c_ccc],  # sp2: matches ref flank -> kept
            ],
            dtype=np.int32,
        )
        leaf_states, _, _, _ = _extract_interval_flanks_and_leaves(seq, 0, 3, "+2", code=STD_CODE)
        self.assertGreaterEqual(int(leaf_states[0, 1]), 0)
        self.assertEqual(int(leaf_states[1, 1]), -1)  # MUST be masked under Theorem 3!
        self.assertGreaterEqual(int(leaf_states[2, 1]), 0)

    def test_b3_gap_sentinel_prevents_phantom_stops(self):
        # GTA (col 0) followed by dropped gap col 1, then AAT (col 2):
        # stitching GTA+AAT creates +1 TAA stop, while sentinel -1 prevents it!
        c_gta, c_aat, c_gcc = encode_codons("GTAAATGCC")
        raw = np.array(
            [
                [c_gta, -1, c_aat, c_gcc],
                [c_gta, -1, c_aat, c_gcc],
            ],
            dtype=np.int32,
        )
        keep = np.array([0, 2, 3], dtype=np.int64)
        trimmed, ref_pos = _trim_with_gap_sentinels(raw, keep)
        self.assertEqual(ref_pos, [0, -1, 2, 3])
        self.assertEqual(int(trimmed[0, 1]), -1)

        # Transfer matrix must NOT fabricate a stop at the -1 sentinel
        probs = compute_flanking_codon_probs(trimmed[0], pseudocount=0.25)
        res_cpp = exact_stop_null(trimmed[0], probs, "+1", obs_stops=0, use_cpp=True)
        res_py = exact_stop_null(trimmed[0], probs, "+1", obs_stops=0, use_cpp=False)
        self.assertAlmostEqual(res_cpp["log2_p_zero"], res_py["log2_p_zero"], places=10)
        self.assertGreater(res_cpp["log2_p_zero"], -1e5)

    def test_compute_phylo_weights_ignores_double_gaps(self):
        # Two species sharing 50% double gaps and 100% mismatch on non-gap sites must NOT get p_diff < 0
        c_gcc, c_aaa = encode_codons("GCCAAA")
        seq = np.array(
            [
                [c_gcc] * 20 + [-1] * 20,
                [c_aaa] * 20 + [-1] * 20,
            ],
            dtype=np.int32,
        )
        w, n_eff = compute_phylo_weights(seq)
        self.assertGreater(float(w[1]), 0.5)
        self.assertGreater(float(n_eff), 0.5)

    def test_b11_shorter_m0_hit_not_unconditionally_shadowed(self):
        # Verify the Theorem 2 shadow post-filter in scan_alignment_all_frames no longer forces
        # is_shadow=True solely because len_aa < sense_hit.len_aa when obs_m0 < 0.70 * sh_exp.
        import inspect
        from rescode.mdl_dual import scan_alignment_all_frames

        src = inspect.getsource(scan_alignment_all_frames)
        self.assertNotIn('int(r["len_aa"]) < int(sr["len_aa"])', src)


if __name__ == "__main__":
    unittest.main()
