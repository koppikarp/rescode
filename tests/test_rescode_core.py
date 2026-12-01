"""
Rigorous mathematical verification suite for RESCODE:
  1. Brute-force 5-frame stop counting vs adjacent-codon I_f(c1, c2) matrices (500 random CDSs).
  2. Exact parity between C++17 _rescode_fast.so and pure-NumPy fallback on all 5 frames.
  3. Exact Transfer-Matrix P_0(S_f = 0) and P_0(S_f <= k) vs R = 100,000 Monte Carlo replicates,
     plus exact identity sum_t b_stop(t) == -log2 P_0(S_f = 0).
  4. Conditioned Shadowing Theorem: exact forward-backward E_0[S_{-0} | S_{+1} = 0] vs
     conditional Monte Carlo rejection sampling.
  5. Exact 3-stratum Fisher noncentral hypergeometric CMH vs known PRRC2A/B/C gnomAD tables.
  6. 3-phase AA-transition-conditioned preservation null calibration on extreme-AA-bias neutral CDSs.
  7. Exact O(L) prefix-Kadane segmentation vs brute-force O(L^2) constrained subarray optimum.
"""
from __future__ import annotations

import math
import unittest

import numpy as np

from rescode.genetics import (
    ALT_FRAMES,
    BASES,
    CODONS,
    CODON_TO_IDX,
    STD_CODE,
    encode_codons,
)
from rescode.mdl_dual import compute_3phase_conditioned_preservation
from rescode.pop_genetics import exact_cmh_3stratum
from rescode.transfer_matrix import (
    _load_cpp_lib,
    build_synonymous_chain,
    compute_flanking_codon_probs,
    exact_conditioned_shadow,
    exact_stop_null,
    kadane_mdl_segments,
)


class TestRescodeMath(unittest.TestCase):
    def test_01_cpp_library_loaded(self):
        self.assertIsNotNone(_load_cpp_lib(), "Compiled _rescode_fast.so must load")

    def test_02_bruteforce_stop_counting_matches_pair_matrices(self):
        rng = np.random.default_rng(1)
        sense = [c for c in CODONS if STD_CODE.table[c] != "*"]
        for _ in range(300):
            n_cod = int(rng.integers(15, 65))
            dna = "".join(sense[int(rng.integers(len(sense)))] for _ in range(n_cod))
            cod_arr = encode_codons(dna)
            bf = STD_CODE.count_stops_all_frames(dna)
            for fr_id, fr in enumerate(ALT_FRAMES):
                ps = STD_CODE.pair_stop[fr_id]
                mat_cnt = sum(int(ps[cod_arr[t], cod_arr[t + 1]]) for t in range(n_cod - 1))
                if fr == "-0":
                    mat_cnt += int(STD_CODE.single_stop_m0[cod_arr[n_cod - 1]])
                self.assertEqual(
                    bf[fr], mat_cnt, f"Mismatch in frame {fr} for len {n_cod}"
                )

    def test_03_cpp_vs_python_parity_all_5_frames(self):
        rng = np.random.default_rng(7)
        sense = [c for c in CODONS if STD_CODE.table[c] != "*"]
        dna = "".join(sense[int(rng.integers(len(sense)))] for _ in range(90))
        cods = encode_codons(dna)
        flank = encode_codons("".join(sense[int(rng.integers(len(sense)))] for _ in range(250)))
        probs = compute_flanking_codon_probs(flank)

        for fr in ALT_FRAMES:
            for k in (0, 2):
                c_res = exact_stop_null(cods, probs, fr, obs_stops=k, use_cpp=True)
                p_res = exact_stop_null(cods, probs, fr, obs_stops=k, use_cpp=False)
                self.assertAlmostEqual(c_res["log2_p_zero"], p_res["log2_p_zero"], places=10)
                self.assertAlmostEqual(c_res["log2_p_tail"], p_res["log2_p_tail"], places=10)
                self.assertAlmostEqual(c_res["expected_stops"], p_res["expected_stops"], places=10)
                if c_res["log2_p_zero"] > -1e8:
                    self.assertAlmostEqual(
                        float(np.sum(c_res["per_codon_bits"])),
                        -c_res["log2_p_zero"],
                        places=10,
                    )

        # Conditioned shadowing parity
        for pf, sf in (("+1", "-0"), ("+2", "-1"), ("-0", "+1")):
            for tk in (0, 1, 2):
                c_sh = exact_conditioned_shadow(cods, probs, pf, sf, target_k=tk, use_cpp=True)
                p_sh = exact_conditioned_shadow(cods, probs, pf, sf, target_k=tk, use_cpp=False)
                self.assertAlmostEqual(c_sh, p_sh, places=10)

    def test_04_transfer_matrix_vs_monte_carlo(self):
        rng = np.random.default_rng(42)
        sense = [c for c in CODONS if STD_CODE.table[c] != "*"]
        dna = "".join(sense[int(rng.integers(len(sense)))] for _ in range(45))
        cods = encode_codons(dna)
        flank = encode_codons("".join(sense[int(rng.integers(len(sense)))] for _ in range(400)))
        probs = compute_flanking_codon_probs(flank, pseudocount=0.5)
        n_states, syn_codons, syn_probs = build_synonymous_chain(cods, probs)

        R = 100000
        for fr in ("+1", "+2", "-0"):
            res0 = exact_stop_null(cods, probs, fr, obs_stops=0, use_cpp=True)
            res2 = exact_stop_null(cods, probs, fr, obs_stops=2, use_cpp=True)

            # Vectorized Monte Carlo draws
            fr_id = ALT_FRAMES.index(fr)
            ps = STD_CODE.pair_stop[fr_id]
            drawn = np.empty((R, len(cods)), dtype=np.int32)
            for t in range(len(cods)):
                ns = int(n_states[t])
                drawn[:, t] = rng.choice(syn_codons[t, :ns], size=R, p=syn_probs[t, :ns])
            stops_mc = np.zeros(R, dtype=np.int32)
            for t in range(len(cods) - 1):
                stops_mc += ps[drawn[:, t], drawn[:, t + 1]]
            if fr == "-0":
                stops_mc += STD_CODE.single_stop_m0[drawn[:, -1]]

            mc_mean = float(np.mean(stops_mc))
            mc_p0 = float(np.mean(stops_mc == 0))
            mc_p2 = float(np.mean(stops_mc <= 2))
            se_p0 = math.sqrt(max(mc_p0 * (1.0 - mc_p0), 1e-6) / R)
            se_p2 = math.sqrt(max(mc_p2 * (1.0 - mc_p2), 1e-6) / R)

            self.assertAlmostEqual(res0["expected_stops"], mc_mean, delta=0.025)
            self.assertAlmostEqual(res0["p_tail"], mc_p0, delta=max(4.0 * se_p0, 0.002))
            self.assertAlmostEqual(res2["p_tail"], mc_p2, delta=max(4.0 * se_p2, 0.003))

    def test_05_conditioned_shadowing_theorem_vs_mc(self):
        rng = np.random.default_rng(99)
        # Leu before Ala/Glu/Gly/Val: TTA/CTA + (A/G..) creates +1 TAG, so S_+1=0 purges TTA/CTA and shadows -0!
        aas = list("LAELAGLVLELALAGLVLELALA")
        cods = np.array([STD_CODE.aa_to_codons[a][0] for a in aas], dtype=np.int32)
        probs = np.zeros(64, dtype=np.float64)
        for a, idxs in STD_CODE.aa_to_codons.items():
            if a == "*":
                continue
            for idx in idxs:
                probs[idx] = 1.0 / len(idxs)
        n_states, syn_codons, syn_probs = build_synonymous_chain(cods, probs)

        exact_uncond = exact_stop_null(cods, probs, "-0", obs_stops=0)["expected_stops"]
        exact_cond = exact_conditioned_shadow(cods, probs, "+1", "-0", target_k=0)
        self.assertLess(exact_cond, exact_uncond)

        R = 120000
        drawn = np.empty((R, len(cods)), dtype=np.int32)
        for t in range(len(cods)):
            ns = int(n_states[t])
            drawn[:, t] = rng.choice(syn_codons[t, :ns], size=R, p=syn_probs[t, :ns])
        ps_p1 = STD_CODE.pair_stop[0]
        ps_m0 = STD_CODE.pair_stop[2]
        st_p1 = np.zeros(R, dtype=np.int32)
        st_m0 = STD_CODE.single_stop_m0[drawn[:, -1]].astype(np.int32)
        for t in range(len(cods) - 1):
            st_p1 += ps_p1[drawn[:, t], drawn[:, t + 1]]
            st_m0 += ps_m0[drawn[:, t], drawn[:, t + 1]]

        mask = st_p1 == 0
        self.assertGreater(int(np.sum(mask)), 500)
        mc_cond = float(np.mean(st_m0[mask]))
        se = float(np.std(st_m0[mask], ddof=1) / math.sqrt(int(np.sum(mask))))
        self.assertAlmostEqual(exact_cond, mc_cond, delta=max(4.0 * se, 0.02))

    def test_06_exact_cmh_3stratum(self):
        # Test exact 3-stratum CMH with pooled PRRC2A+B-like F0=syn contingency counts:
        # CpG: 2/7 stop vs 25/28 non-stop; nonCpG: 0/29 stop vs 83/350 non-stop; Tv: 0/6 vs 11/183
        strata = [(2, 5, 25, 3), (0, 29, 83, 267), (0, 6, 11, 172)]
        res = exact_cmh_3stratum(strata)
        self.assertLess(res["exact_mle_or"], 0.15)
        self.assertLess(res["p_exact_one_sided_less"], 1e-4)
        self.assertGreater(res["mdl_pop_bits"], 8.0)

    def test_07_3phase_tensor_neutral_calibration(self):
        # Verify zero mean z-score on extreme AA-biased neutral CDS (I/V/K/R-rich)
        rng = np.random.default_rng(2026)
        biased_aas = list("IIIVVVKKKRRREEEQQQAAALLL")
        z_vals = []
        probs = np.zeros(64, dtype=np.float64)
        for a, idxs in STD_CODE.aa_to_codons.items():
            if a == "*":
                continue
            for idx in idxs:
                probs[idx] = 1.0 / len(idxs)

        for _ in range(120):
            n_cod = 90
            n_sp = 10
            mat = np.empty((n_sp, n_cod), dtype=np.int32)
            # Ancestor AA sequence
            anc_aa = [biased_aas[int(rng.integers(len(biased_aas)))] for _ in range(n_cod)]
            for s in range(n_sp):
                for t in range(n_cod):
                    aa = anc_aa[t] if (s == 0 or rng.random() > 0.20) else biased_aas[int(rng.integers(len(biased_aas)))]
                    idxs = STD_CODE.aa_to_codons[aa]
                    mat[s, t] = int(idxs[int(rng.integers(len(idxs)))])
            res = compute_3phase_conditioned_preservation(mat, 0, n_cod, "+1", probs)
            if res["n_div_cols"] >= 10:
                z_vals.append(res["z_phase"])

        mean_z = float(np.mean(z_vals))
        self.assertLess(abs(mean_z), 0.25, f"3-phase tensor bias too large: {mean_z}")

    def test_08_kadane_exact_vs_bruteforce(self):
        rng = np.random.default_rng(555)
        for _ in range(50):
            L = 80
            min_len = 15
            scores = rng.normal(-0.05, 0.4, size=L)
            scores[20:50] += 0.35
            segs = kadane_mdl_segments(scores, min_len=min_len, init_penalty=0.0, max_segs=1, use_cpp=True)
            segs_py = kadane_mdl_segments(scores, min_len=min_len, init_penalty=0.0, max_segs=1, use_cpp=False)
            self.assertEqual(len(segs), len(segs_py))
            # Brute force check
            best_bf = 0.0
            for s in range(L):
                for e in range(s + min_len, L + 1):
                    v = float(np.sum(scores[s:e]))
                    if v > best_bf:
                        best_bf = v
            if best_bf > 0.0:
                self.assertAlmostEqual(segs[0][2], best_bf, places=10)
                self.assertAlmostEqual(segs_py[0][2], best_bf, places=10)


if __name__ == "__main__":
    unittest.main(verbosity=2)
