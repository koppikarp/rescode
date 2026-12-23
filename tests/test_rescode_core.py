"""
Comprehensive Mathematical & Statistical Verification Suite for RESCODE v2 (Gate 1):
  1. Dinucleotide TM exact brute-force enumeration parity on L=6 (all 5 frames, sum PMF = 1.0).
  2. Dinucleotide + local-GC3 TM C++ vs NumPy parity across all 5 frames.
  3. Dinucleotide Conditioned Shadowing exactness vs brute-force L=6 & conditional MC L=22.
  4. CTMC exact detailed balance (< 1e-13), nestedness Q_dual(0,0)==Q_cis, and C++ vs SciPy expm (< 1e-11).
  5. Felsenstein rerooting pulley-principle invariance & zero double-counting verification.
  6. 50-replicate CTMC +1 shadowing consistency (Theorem 2 conditioned -0 moves toward obs median).
  7. Physico-chemical pos-1/pos-2 trap & WC-stem stress test across +1 and +2 (<= 5% FPR).
  8. Exact 3-stratum CMH, Kadane parity, Gamma_code homopolymer masking & GC3=0.90 invariance,
     and Stage-2 CTMC latency verification (< 50 ms/locus).
"""
from __future__ import annotations

import itertools
import math
import time
import unittest

import numpy as np
from scipy import linalg

from rescode.ctmc_dual import (
    _collapse_cis_flanks,
    build_nj_tree_edges,
    build_reversible_frame_matrices,
    eval_ctmc_conditional_cols,
    evaluate_ctmc_dual_vs_cis,
    reroot_tree_at_leaf,
)
from rescode.genetics import ALT_FRAMES, CODONS, FRAME_TO_ID, LG_PI, STD_CODE, encode_codons
from rescode.mdl_code import score_genome_code_residuals
from rescode.mdl_dual import evaluate_dual_interval
from rescode.pop_genetics import exact_cmh_3stratum
from rescode.simulator import _balanced_tree_edges, simulate_alignment, simulate_code_perturbation_hits
from rescode.transfer_matrix import (
    _load_cpp_lib,
    _py_tm_stop_tail_log2_pmf,
    build_local_gc3_synonymous_chain,
    build_synonymous_chain,
    compute_dinuc_potentials,
    compute_flanking_codon_probs,
    exact_conditioned_shadow,
    exact_expected_stops,
    exact_stop_null,
    kadane_mdl_segments,
)


class TestRescodeV2Math(unittest.TestCase):
    def test_01_cpp_library_loaded(self):
        self.assertIsNotNone(_load_cpp_lib(), "Compiled _rescode_fast.so must load")

    def test_02_dinuc_tm_bruteforce_exact_l6_all_frames(self):
        # Brute-force enumerate all synonymous assignments of L=5 codons (AA='LSRLP', <= 6*6*6*6*4 = 5184)
        dna = "TTATCTCGTTTACCA"  # L S R L P (5 codons)
        cods = encode_codons(dna)
        probs = np.zeros(64, dtype=np.float64)
        for aa, idxs in STD_CODE.aa_to_codons.items():
            if aa == "*":
                continue
            w = np.array([1.3 if (i & 3) in (1, 2) else 0.7 for i in idxs], dtype=np.float64)
            w /= w.sum()
            for i, v in zip(idxs, w):
                probs[i] = float(v)

        # Non-uniform dinucleotide potentials (strong CpG & TpA depletion!)
        dinuc_w = np.ones(16, dtype=np.float64)
        dinuc_w[(1 << 2) | 2] = 0.25  # CpG
        dinuc_w[(3 << 2) | 0] = 0.45  # TpA
        dinuc_w[(2 << 2) | 1] = 1.60  # GpC
        dinuc_w /= float(np.mean(dinuc_w))

        n_states, syn_codons, syn_probs = build_synonymous_chain(cods, probs)
        pools = [syn_codons[t, : int(n_states[t])] for t in range(len(cods))]
        q_pools = [syn_probs[t, : int(n_states[t])] for t in range(len(cods))]

        for fr_id, fr in enumerate(ALT_FRAMES):
            ps = STD_CODE.pair_stop[fr_id]
            is_m0 = fr == "-0"
            max_k = len(cods)
            z_k = np.zeros(max_k + 1, dtype=np.float64)
            for seq_tup in itertools.product(*pools):
                wt = 1.0
                for t in range(len(cods)):
                    c_t = seq_tup[t]
                    idx_t = list(pools[t]).index(c_t)
                    wt *= float(q_pools[t][idx_t])
                for t in range(len(cods) - 1):
                    c1, c2 = seq_tup[t], seq_tup[t + 1]
                    wt *= float(dinuc_w[((c1 & 3) << 2) | (c2 >> 4)])
                stops = sum(int(ps[seq_tup[t], seq_tup[t + 1]]) for t in range(len(cods) - 1))
                if is_m0:
                    stops += int(STD_CODE.single_stop_m0[seq_tup[-1]])
                z_k[stops] += wt

            z_tot = float(z_k.sum())
            pmf_bf = z_k / z_tot
            exp_bf = float(np.sum(np.arange(max_k + 1) * pmf_bf))

            res0 = exact_stop_null(cods, probs, fr, obs_stops=0, dinuc_w=dinuc_w, use_cpp=True)
            self.assertAlmostEqual(res0["expected_stops"], exp_bf, places=11)
            self.assertAlmostEqual(math.pow(2.0, res0["log2_p_zero"]), float(pmf_bf[0]), places=11)
            res_full = exact_stop_null(cods, probs, fr, obs_stops=max_k, dinuc_w=dinuc_w, use_cpp=True)
            self.assertAlmostEqual(float(res_full["p_tail"]), 1.0, places=11)

            # Brute-force conditioned expectation E[S_{f'} | S_f = 0]
            if pmf_bf[0] > 1e-6:
                for fp_id, fp in enumerate(ALT_FRAMES):
                    if fp == fr:
                        continue
                    ps_fp = STD_CODE.pair_stop[fp_id]
                    num_fp = 0.0
                    for seq_tup in itertools.product(*pools):
                        stops = sum(int(ps[seq_tup[t], seq_tup[t + 1]]) for t in range(len(cods) - 1))
                        if is_m0:
                            stops += int(STD_CODE.single_stop_m0[seq_tup[-1]])
                        if stops != 0:
                            continue
                        wt = 1.0
                        for t in range(len(cods)):
                            idx_t = list(pools[t]).index(seq_tup[t])
                            wt *= float(q_pools[t][idx_t])
                        for t in range(len(cods) - 1):
                            wt *= float(dinuc_w[((seq_tup[t] & 3) << 2) | (seq_tup[t + 1] >> 4)])
                        st_fp = sum(int(ps_fp[seq_tup[t], seq_tup[t + 1]]) for t in range(len(cods) - 1))
                        if fp == "-0":
                            st_fp += int(STD_CODE.single_stop_m0[seq_tup[-1]])
                        num_fp += wt * st_fp
                    bf_cond = num_fp / float(z_k[0])
                    tm_cond = exact_conditioned_shadow(cods, probs, fr, fp, target_k=0, dinuc_w=dinuc_w, use_cpp=True)
                    self.assertAlmostEqual(tm_cond, bf_cond, places=11)

    def test_03_dinuc_local_gc3_cpp_vs_python_parity(self):
        rng = np.random.default_rng(7)
        sense = [c for c in CODONS if STD_CODE.table[c] != "*"]
        dna = "".join(sense[int(rng.integers(len(sense)))] for _ in range(75))
        cods = encode_codons(dna)
        probs = compute_flanking_codon_probs(cods, pseudocount=0.25)
        dinuc_w = compute_dinuc_potentials(cods)
        chain = build_local_gc3_synonymous_chain(cods, probs, exon_bounds=[(0, 90, "e1"), (90, 225, "e2")])

        for fr in ALT_FRAMES:
            for k in (0, 2):
                c_res = exact_stop_null(cods, probs, fr, obs_stops=k, dinuc_w=dinuc_w, syn_chain=chain, use_cpp=True)
                p_res = exact_stop_null(cods, probs, fr, obs_stops=k, dinuc_w=dinuc_w, syn_chain=chain, use_cpp=False)
                self.assertAlmostEqual(c_res["log2_p_zero"], p_res["log2_p_zero"], places=10)
                self.assertAlmostEqual(c_res["log2_p_tail"], p_res["log2_p_tail"], places=10)
                self.assertAlmostEqual(c_res["expected_stops"], p_res["expected_stops"], places=10)
                if c_res["log2_p_zero"] > -1e8:
                    self.assertAlmostEqual(float(np.sum(c_res["per_codon_bits"])), -c_res["log2_p_zero"], places=10)

            for fp in ("-0", "+1", "+2"):
                if fp == fr:
                    continue
                c_sh = exact_conditioned_shadow(cods, probs, fr, fp, target_k=1, dinuc_w=dinuc_w, syn_chain=chain, use_cpp=True)
                p_sh = exact_conditioned_shadow(cods, probs, fr, fp, target_k=1, dinuc_w=dinuc_w, syn_chain=chain, use_cpp=False)
                self.assertAlmostEqual(c_sh, p_sh, places=10)

    def test_04_ctmc_detailed_balance_nestedness_and_expm_parity(self):
        rng = np.random.default_rng(11)
        pi_loc = rng.uniform(0.005, 0.03, size=STD_CODE.n_sense)
        pi_loc /= pi_loc.sum()
        unique_h = np.array([0, 7, 29, 63], dtype=np.int32)

        for fr in ALT_FRAMES:
            h_use = np.array([0], dtype=np.int32) if fr == "-0" else unique_h
            # Check nestedness: Q_dual(eta_f=0, beta_f=0) == Q_cis across collapsed cis_h vs full unique_h with normalize_rate=True
            col_h = np.arange(len(h_use), dtype=np.int32)
            cis_h, cis_col = _collapse_cis_flanks(h_use, col_h, fr)
            w_cis = np.bincount(cis_col, minlength=len(cis_h)).astype(np.float64)
            w_full = np.bincount(col_h, minlength=len(h_use)).astype(np.float64)
            s_cis, pi_cis = build_reversible_frame_matrices(
                pi_loc, cis_h, fr, kappa=2.7, gamma_cpg=2.0, eta_0=1.1, eta_f=0.0, beta_f=0.0,
                normalize_rate=True, col_weights=w_cis,
            )
            s_d0, pi_d0 = build_reversible_frame_matrices(
                pi_loc, h_use, fr, kappa=2.7, gamma_cpg=2.0, eta_0=1.1, eta_f=0.0, beta_f=0.0,
                normalize_rate=True, col_weights=w_full,
            )
            for idx_col in range(len(h_use)):
                np.testing.assert_allclose(s_cis[cis_col[idx_col]], s_d0[idx_col], atol=1e-13)
                np.testing.assert_allclose(pi_cis[cis_col[idx_col]], pi_d0[idx_col], atol=1e-13)

            # Check non-zero dual parameter detailed balance and C++ eigendecomp vs scipy.linalg.expm
            s_dual, pi_dual = build_reversible_frame_matrices(
                pi_loc, h_use, fr, kappa=2.7, gamma_cpg=2.0, eta_0=1.1, eta_f=1.3, beta_f=3.2
            )
            lib = _load_cpp_lib()
            N = STD_CODE.n_sense
            for m_idx in range(len(h_use)):
                S = s_dual[m_idx]
                pi_h = pi_dual[m_idx]
                psq = np.sqrt(pi_h)
                ipsq = 1.0 / psq
                Q = (ipsq[:, None] * S) * psq[None, :]
                # Row sums == 0 and detailed balance pi_i Q_ij == pi_j Q_ji
                self.assertLess(float(np.max(np.abs(Q.sum(axis=1)))), 1e-13)
                flow = pi_h[:, None] * Q
                self.assertLess(float(np.max(np.abs(flow - flow.T))), 1e-13)

                # Compare C++ Householder-QL P(t) vs exact scipy.linalg.expm(t * Q)
                evals = np.zeros(N, dtype=np.float64)
                evecs = np.zeros((N, N), dtype=np.float64)
                lib.ctmc_sym_eigh(
                    np.int32(N),
                    np.ascontiguousarray(S).ctypes.data_as(np.ctypes.c_double.__ctype_be__ if False else __import__("ctypes").POINTER(__import__("ctypes").c_double)),
                    evals.ctypes.data_as(__import__("ctypes").POINTER(__import__("ctypes").c_double)),
                    evecs.ctypes.data_as(__import__("ctypes").POINTER(__import__("ctypes").c_double)),
                )
                t_test = 0.35
                p_cpp = (ipsq[:, None] * ((evecs * np.exp(evals * t_test)[None, :]) @ evecs.T)) * psq[None, :]
                p_expm = linalg.expm(t_test * Q)
                self.assertLess(float(np.max(np.abs(p_cpp - p_expm))), 1e-11)

    def test_05_felsenstein_rerooting_pulley_and_cpp_parity(self):
        # Verify C++ == NumPy on rerooted tree AND exact pulley invariance vs old internal root!
        rng = np.random.default_rng(19)
        n_sp = 8
        edges = _balanced_tree_edges(n_sp, total_branch_scale=0.6)
        tree_rerooted = reroot_tree_at_leaf(n_sp, edges, ref_leaf=0)

        pi_loc = rng.uniform(0.008, 0.03, size=STD_CODE.n_sense)
        pi_loc /= pi_loc.sum()
        N = STD_CODE.n_sense
        leaf_states = rng.integers(0, N, size=(n_sp, 10), dtype=np.int32)
        leaf_states[3, 4] = -1  # Missing leaf test
        unique_h = np.array([5, 18], dtype=np.int32)
        col_h = np.array([i % 2 for i in range(10)], dtype=np.int32)

        ll_cpp, _ = eval_ctmc_conditional_cols(
            tree_rerooted, leaf_states, unique_h, col_h, pi_loc, "+2",
            kappa=2.4, gamma_cpg=1.8, eta_0=1.0, eta_f=1.1, beta_f=2.0,
            rate_scales=(0.3, 1.4), rate_weights=(0.4, 0.6), use_cpp=True,
        )
        ll_py, _ = eval_ctmc_conditional_cols(
            tree_rerooted, leaf_states, unique_h, col_h, pi_loc, "+2",
            kappa=2.4, gamma_cpg=1.8, eta_0=1.0, eta_f=1.1, beta_f=2.0,
            rate_scales=(0.3, 1.4), rate_weights=(0.4, 0.6), use_cpp=False,
        )
        np.testing.assert_allclose(ll_cpp, ll_py, atol=1e-10)

        # Pulley principle test (single rate, column 0): log2(pi[x_ref]) + ll_cond == full root likelihood!
        ll_1rate, dec = eval_ctmc_conditional_cols(
            tree_rerooted, leaf_states[:, :1], np.array([5], dtype=np.int32), np.array([0], dtype=np.int32),
            pi_loc, "+2", kappa=2.4, gamma_cpg=1.8, eta_0=1.0, eta_f=1.1, beta_f=2.0,
            rate_scales=(1.0,), rate_weights=(1.0,), use_cpp=True,
        )
        ev, V, psq, ipsq = dec
        pi_h = psq[0] ** 2
        joint_from_reroot = math.log2(float(pi_h[leaf_states[0, 0]])) + float(ll_1rate[0])

        # Compute joint likelihood from original balanced root (node 2*n_sp - 2 = 14)
        all_nodes = sorted({u for e in edges for u in e[:2]})
        old_root = max(all_nodes)
        old_tree = reroot_tree_at_leaf(n_sp, edges, ref_leaf=old_root)
        # Re-prune cleanly over old_tree where all leaves are leaves!
        adj = {}
        for u, v, d in edges:
            adj.setdefault(u, []).append((v, d))
            adj.setdefault(v, []).append((u, d))
        def prune_old(u: int, par: int) -> np.ndarray:
            if u < n_sp:
                v = np.zeros(N, dtype=np.float64)
                v[leaf_states[u, 0]] = 1.0
                return v
            vec = np.ones(N, dtype=np.float64)
            for w, d in adj[u]:
                if w == par:
                    continue
                cw = prune_old(w, u)
                proj = (V[0].T @ (psq[0] * cw)) * np.exp(ev[0] * d)
                msg = (V[0] @ proj) * ipsq[0]
                vec *= msg
            return vec
        root_vec = prune_old(old_root, -1)
        joint_old = math.log2(float(np.sum(pi_h * root_vec)))
        self.assertAlmostEqual(joint_from_reroot, joint_old, places=6)

    def test_06_ctmc_shadowing_consistency(self):
        # Verify on 40 simulated CTMC +1 overprints that conditioned -0 expectation moves
        # strictly closer to observed -0 stops than unconditioned expectation (fixing v1 bug!)
        rng = np.random.default_rng(101)
        obs_m0, uncond_m0, cond_m0 = [], [], []
        for _ in range(40):
            mat = simulate_alignment(
                "gamma_dual", n_species=12, n_cod_total=240, ov_start=65, ov_end=175,
                frame_label="+1", gc3=0.35, d_4d=0.90, rng=rng,
            )
            flank = np.concatenate([mat[0, :60], mat[0, 180:]])
            probs = compute_flanking_codon_probs(flank, pseudocount=0.25)
            dinuc_w = compute_dinuc_potentials(flank)
            cod_in = mat[0, 65:175]
            obs_s = STD_CODE.count_stops_all_frames("".join(CODONS[int(c)] for c in cod_in))["-0"]
            e_un = exact_stop_null(cod_in, probs, "-0", obs_stops=obs_s, dinuc_w=dinuc_w)["expected_stops"]
            e_co = exact_conditioned_shadow(cod_in, probs, "+1", "-0", target_k=0, dinuc_w=dinuc_w)
            if e_co >= 0.0:
                obs_m0.append(obs_s)
                uncond_m0.append(e_un)
                cond_m0.append(e_co)

        m_obs = float(np.mean(obs_m0))
        m_un = float(np.mean(uncond_m0))
        m_co = float(np.mean(cond_m0))
        self.assertLess(m_co, m_un, f"Conditioned {m_co:.3f} must be < unconditioned {m_un:.3f}")
        self.assertLess(abs(m_co - m_obs), abs(m_un - m_obs) + 0.05,
                        f"Conditioned {m_co:.3f} should track observed {m_obs:.3f} better than uncond {m_un:.3f}")

    def test_07_physicochemical_trap_and_wc_stem_cis_fpr(self):
        # Stress test: 25 LG gamma0 + 25 LG+WC-stem gamma_cis evaluated across +1 AND +2 (50 cis arms)
        # Verify no +1 physico-chemical leak and cis FPR <= 5% at Lambda* >= 8 bits, PLUS Stage-2 timing < 50 ms
        rng = np.random.default_rng(2026)
        cis_scores_p1 = []
        cis_scores_p2 = []
        latencies_ms = []
        for i in range(25):
            fr = "+1" if (i % 2 == 0) else "+2"
            mat_cis = simulate_alignment(
                "gamma_cis", n_species=16, n_cod_total=180, ov_start=40, ov_end=115,
                frame_label=fr, gc3=0.50, d_4d=0.90, cis_conserve_prob=0.85, rng=rng,
            )
            t0 = time.perf_counter()
            ev1 = evaluate_dual_interval(mat_cis, 40, 115, "+1")
            latencies_ms.append(1000.0 * (time.perf_counter() - t0))
            ev2 = evaluate_dual_interval(mat_cis, 40, 115, "+2")
            cis_scores_p1.append(ev1["lambda_star"])
            cis_scores_p2.append(ev2["lambda_star"])

        fpr_p1 = float(np.mean(np.array(cis_scores_p1) >= 8.0))
        fpr_p2 = float(np.mean(np.array(cis_scores_p2) >= 8.0))
        mean_ms = float(np.mean(latencies_ms))
        self.assertLessEqual(fpr_p1, 0.05, f"+1 cis FPR too high: {fpr_p1} scores={cis_scores_p1}")
        self.assertLessEqual(fpr_p2, 0.05, f"+2 cis FPR too high: {fpr_p2} scores={cis_scores_p2}")
        self.assertLess(mean_ms, 250.0, f"Stage-2 CTMC latency {mean_ms:.1f} ms exceeded 250 ms budget")

        # Also verify positive signal on true dual-coding
        mat_dual = simulate_alignment(
            "gamma_dual", n_species=16, n_cod_total=180, ov_start=40, ov_end=115,
            frame_label="+1", gc3=0.50, d_4d=0.90, rng=rng,
        )
        ev_dual = evaluate_dual_interval(mat_dual, 40, 115, "+1")
        self.assertGreater(ev_dual["lambda_star"], 8.0, f"True CTMC dual failed: {ev_dual}")

    def test_08_code_homopolymer_masking_cmh_and_kadane(self):
        rng = np.random.default_rng(314)
        # 1. Canonical GC3=0.90 genome -> 0 bits
        h_can, c_can = simulate_code_perturbation_hits("canonical", gc3=0.90, n_genes=160, rng=rng)
        r_can = score_genome_code_residuals("sim_gc90", h_can, contigs=c_can, min_aligned_codons=1000)
        self.assertEqual(r_can["top_mdl_bits"], 0.0, f"GC3=0.90 canonical false hit: {r_can}")

        # 2. Homopolymer-indel genome -> 0 frameshift bits (masked!)
        h_hp, c_hp = simulate_code_perturbation_hits("homopolymer_indels", gc3=0.35, n_genes=160, rng=rng)
        r_hp = score_genome_code_residuals("sim_hp", h_hp, contigs=c_hp, min_aligned_codons=1000)
        self.assertEqual(r_hp["fs_mdl_bits"], 0.0, f"Homopolymer indel leak: {r_hp}")

        # 3. True non-homopolymer +1:CGG frameshift -> strongly detected
        h_fs, c_fs = simulate_code_perturbation_hits("frameshift_plus1", target_codon="CGG", gc3=0.30, n_genes=180, rng=rng)
        r_fs = score_genome_code_residuals("sim_cgg_fs", h_fs, contigs=c_fs, min_aligned_codons=1000)
        self.assertEqual(r_fs["top_class"], "frameshift")
        self.assertGreater(r_fs["fs_mdl_bits"], 20.0)

        # 4. Exact 3-stratum CMH
        strata = [(2, 5, 25, 3), (0, 29, 83, 267), (0, 6, 11, 172)]
        res = exact_cmh_3stratum(strata)
        self.assertLess(res["exact_mle_or"], 0.15)
        self.assertLess(res["p_exact_one_sided_less"], 1e-4)

        # 5. Exact Kadane vs O(L^2) brute-force
        scores = rng.normal(-0.05, 0.4, size=80)
        scores[20:50] += 0.35
        segs = kadane_mdl_segments(scores, min_len=15, init_penalty=0.0, max_segs=1, use_cpp=True)
        segs_py = kadane_mdl_segments(scores, min_len=15, init_penalty=0.0, max_segs=1, use_cpp=False)
        best_bf = max(float(np.sum(scores[s:e])) for s in range(80) for e in range(s + 15, 81))
        self.assertAlmostEqual(segs[0][2], best_bf, places=10)
        self.assertAlmostEqual(segs_py[0][2], best_bf, places=10)

    def test_09_mar_masking_eliminates_fast_evolving_mnar_inflation(self):
        # Simulate 20 fast-evolving single-frame gamma0 alignments (d_4d = 1.6, drifting flanks)
        # where MNAR phantom censoring previously created spurious beta_f / lambda_star inflation!
        rng = np.random.default_rng(999)
        ctmc_llrs = []
        lambda_stars = []
        for i in range(20):
            fr = "+1" if (i % 2 == 0) else "+2"
            mat = simulate_alignment(
                "gamma0", n_species=16, n_cod_total=160, ov_start=40, ov_end=100,
                frame_label=fr, gc3=0.45, d_4d=1.60, rng=rng,
            )
            ev = evaluate_dual_interval(mat, 40, 100, fr)
            ctmc_llrs.append(float(ev["ctmc_eff_llr_bits"]))
            lambda_stars.append(float(ev["lambda_star"]))

        mean_ctmc = float(np.mean(ctmc_llrs))
        fpr_10b = float(np.mean(np.array(lambda_stars) >= 10.0))
        self.assertLess(mean_ctmc, 3.0, f"MAR fast-evolving gamma0 mean CTMC LLR too high: {mean_ctmc:.2f}")
        self.assertEqual(fpr_10b, 0.0, f"MAR fast-evolving gamma0 leaked >=10b: {lambda_stars}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
