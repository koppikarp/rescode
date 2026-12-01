"""
Dual-Frame Overprinting MDL Engine (Gamma_dual vs Gamma_0 and adversarial Gamma_cis).

Combines:
  1. GSC / divergence-weighted phylogenetic effective sample size (N_eff).
  2. Exact non-stop-risk 4D synonymous conservation channel (Delta L_4D).
  3. Exact O(L) Transfer-Matrix stop-purging with phylogenetic turnover deflation
     and Satterthwaite chi-squared bit calibration (Delta L_stop).
  4. Forward-Backward Conditioned Shadowing Theorem subtracting deterministic
     cross-frame stop shadows (E_0[S_{f'} | S_f = k]).
  5. Exact 3-phase AA-transition-conditioned preservation tensor eliminating
     biophysical Frame-0 AA-transition bias (Delta L_phase).
  6. Adversarial arbitration Lambda*(I, f) = min(Lambda vs Gamma_0, Lambda vs Gamma_cis).
  7. Exact O(L) MDL-Kadane optimal-interval boundary discovery.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

from rescode.genetics import (
    ALT_FRAMES,
    CODONS,
    FRAME_TO_ID,
    GeneticCode,
    STD_CODE,
    revcomp_codon_idx,
)
from rescode.transfer_matrix import (
    compute_flanking_codon_probs,
    exact_conditioned_shadow,
    exact_stop_null,
    kadane_mdl_segments,
    profile_alignment_5frame,
)


def compute_phylo_weights(
    seq_codons: np.ndarray,
    code: GeneticCode = STD_CODE,
    tau: float = 0.25,
    min_ref_div: float = 0.03,
) -> Tuple[np.ndarray, float]:
    """
    Compute GSC-style redundancy-corrected phylogenetic weights across species rows
    (row 0 is reference and receives weight 0 in pairwise-to-ref arrays; species
    extremely close to reference (< min_ref_div on 4D sites) are downweighted).
    Returns (weights[n_sp], n_eff).
    """
    n_sp, n_cod = seq_codons.shape
    weights = np.zeros(n_sp, dtype=np.float64)
    if n_sp <= 1:
        return weights, 0.0

    ref = seq_codons[0]
    is_4d_ref = np.array([bool(c >= 0 and code.is_4d[c]) for c in ref], dtype=bool)
    idx_4d = np.where(is_4d_ref)[0]

    # Collect species with decent coverage
    valid_sp = []
    ref_divs = {}
    for s in range(1, n_sp):
        row = seq_codons[s]
        cov = int(np.sum(row >= 0))
        if cov < max(20, int(0.35 * n_cod)):
            continue
        if len(idx_4d) >= 15:
            r_sub = ref[idx_4d]
            s_sub = row[idx_4d]
            ok = (s_sub >= 0) & ((r_sub >> 2) == (s_sub >> 2))
            n_ok = int(np.sum(ok))
            if n_ok >= 10:
                p_diff = 1.0 - float(np.sum((r_sub[ok] & 3) == (s_sub[ok] & 3))) / n_ok
            else:
                p_diff = 1.0 - float(np.sum(row == ref)) / max(1, cov)
        else:
            ok = row >= 0
            p_diff = 1.0 - float(np.sum(row[ok] == ref[ok])) / max(1, int(np.sum(ok)))
        ref_divs[s] = p_diff
        valid_sp.append(s)

    if not valid_sp:
        return weights, 0.0

    k = len(valid_sp)
    sim_sums = np.ones(k, dtype=np.float64)
    if k > 1:
        if len(idx_4d) >= 15:
            mat_4d = seq_codons[np.array(valid_sp)[:, None], idx_4d[None, :]]
            pref_4d = mat_4d >> 2
            b3_4d = mat_4d & 3
            valid_m = mat_4d >= 0
            # Broadcast (k, 1, M) & (1, k, M)
            ok = valid_m[:, None, :] & valid_m[None, :, :] & (pref_4d[:, None, :] == pref_4d[None, :, :])
            eq = ok & (b3_4d[:, None, :] == b3_4d[None, :, :])
        else:
            mat_all = seq_codons[np.array(valid_sp)[:, None], np.arange(n_cod)[None, :]]
            valid_m = mat_all >= 0
            ok = valid_m[:, None, :] & valid_m[None, :, :]
            eq = ok & (mat_all[:, None, :] == mat_all[None, :, :])

        n_ok = np.sum(ok, axis=2)
        n_eq = np.sum(eq, axis=2)
        # If pair shares <10 4D prefixes (inter-phylum/genus divergence), treat as maximally diverged (d=1.0)
        d_mat = np.where(n_ok >= 10, 1.0 - n_eq / np.maximum(n_ok, 1), 1.0)
        np.fill_diagonal(d_mat, 0.0)
        sim_mat = np.exp(-d_mat / tau)
        np.fill_diagonal(sim_mat, 0.0)
        sim_sums += np.sum(sim_mat, axis=1)

    for idx_v, s in enumerate(valid_sp):
        d_ref = ref_divs[s]
        if d_ref < min_ref_div:
            info = 0.0
        else:
            info = 1.0 - math.exp(-d_ref / 0.12)
        weights[s] = info / sim_sums[idx_v]

    n_eff = float(weights.sum())
    return weights, n_eff


def _alt_aa_touching(
    c_t: int,
    b_adj: int,
    frame_label: str,
    code: GeneticCode,
) -> int:
    """
    Return amino acid int of the primary Frame-f codon touching 2 or 3 bases of c_t
    given the shared adjacent nucleotide b_adj in [0..3]:
      +1: (b1_t, b2_t, b0_{t+1}) -> b_adj is b0_{t+1}
      +2: (b2_{t-1}, b0_t, b1_t) -> b_adj is b2_{t-1}
      -0: revcomp(c_t)
      -1: revcomp(b2_{t-1}, b0_t, b1_t) -> b_adj is b2_{t-1}
      -2: revcomp(b1_t, b2_t, b0_{t+1}) -> b_adj is b0_{t+1}
    """
    if frame_label == "-0":
        return int(code.aa_int_by_idx[revcomp_codon_idx(c_t)])
    if frame_label == "+1":
        cod = ((c_t & 15) << 2) | b_adj
        return int(code.aa_int_by_idx[cod])
    if frame_label == "-2":
        cod = ((c_t & 15) << 2) | b_adj
        return int(code.aa_int_by_idx[revcomp_codon_idx(cod)])
    if frame_label == "+2":
        cod = (b_adj << 4) | (c_t >> 2)
        return int(code.aa_int_by_idx[cod])
    if frame_label == "-1":
        cod = (b_adj << 4) | (c_t >> 2)
        return int(code.aa_int_by_idx[revcomp_codon_idx(cod)])
    raise ValueError(frame_label)


def compute_3phase_conditioned_preservation(
    seq_codons: np.ndarray,
    c_s: int,
    c_e: int,
    frame_label: str,
    codon_probs_ref: np.ndarray,
    sp_weights: Optional[np.ndarray] = None,
    code: GeneticCode = STD_CODE,
) -> Dict[str, float]:
    """
    3-Phase Substitution Tensor for Frame-0-divergent columns in [c_s, c_e).
    At each column t where reference AA != species AA (with shared adjacent base),
    computes exact neutral preservation probability p_{0,f}(a_r, a_s, b_adj; q_hat).
    Aggregates per-column to avoid multi-species pseudoreplication at conserved branches.
    """
    n_sp, n_cod = seq_codons.shape
    ref = seq_codons[0]
    cache: Dict[Tuple[int, int, int], float] = {}

    def neutral_p(aa1: str, aa2: str, b_adj: int) -> float:
        key = (ord(aa1), ord(aa2), b_adj)
        if key in cache:
            return cache[key]
        c_list1 = code.aa_to_codons[aa1]
        c_list2 = code.aa_to_codons[aa2]
        p = 0.0
        for c1 in c_list1:
            q1 = float(codon_probs_ref[c1])
            if q1 <= 0.0:
                continue
            a1 = _alt_aa_touching(c1, b_adj, frame_label, code)
            for c2 in c_list2:
                q2 = float(codon_probs_ref[c2])
                if q2 <= 0.0:
                    continue
                if a1 == _alt_aa_touching(c2, b_adj, frame_label, code):
                    p += q1 * q2
        cache[key] = p
        return p

    obs_sum = 0.0
    exp_sum = 0.0
    var_sum = 0.0
    n_cols = 0
    raw_pairs_obs = 0
    raw_pairs_tot = 0
    raw_exp_sum = 0.0

    need_prev = frame_label in ("+2", "-1")
    need_next = frame_label in ("+1", "-2")

    for t in range(max(0, c_s), min(n_cod, c_e)):
        cr = int(ref[t])
        if cr < 0 or code.stop_mask[cr]:
            continue
        aa_r = code.aa_by_idx[cr]
        if need_prev:
            if t == 0 or ref[t - 1] < 0:
                continue
            b_adj_r = int(ref[t - 1]) & 3
        elif need_next:
            if t + 1 >= n_cod or ref[t + 1] < 0:
                continue
            b_adj_r = int(ref[t + 1]) >> 4
        else:
            b_adj_r = 0

        col_obs_w = 0.0
        col_exp_w = 0.0
        col_var_w = 0.0
        col_wt = 0.0
        seen_aas = set()

        for s in range(1, n_sp):
            w = 1.0 if sp_weights is None else float(sp_weights[s])
            if w <= 0.0:
                continue
            cs = int(seq_codons[s, t])
            if cs < 0 or code.stop_mask[cs]:
                continue
            aa_s = code.aa_by_idx[cs]
            if aa_s == aa_r:
                continue
            if need_prev:
                c_adj_s = int(seq_codons[s, t - 1])
                if c_adj_s < 0 or (c_adj_s & 3) != b_adj_r:
                    continue
            elif need_next:
                c_adj_s = int(seq_codons[s, t + 1])
                if c_adj_s < 0 or (c_adj_s >> 4) != b_adj_r:
                    continue

            p0 = neutral_p(aa_r, aa_s, b_adj_r)
            if p0 <= 1e-6 or p0 >= 1.0 - 1e-6:
                continue
            pres = (
                1.0
                if _alt_aa_touching(cr, b_adj_r, frame_label, code)
                == _alt_aa_touching(cs, b_adj_r, frame_label, code)
                else 0.0
            )
            raw_pairs_tot += 1
            raw_pairs_obs += int(pres)
            raw_exp_sum += p0

            # Weight each distinct divergent AA state at column t at most once per clade-unit
            # to avoid inflating a single ancestral substitution across 20 species
            pair_w = w if aa_s not in seen_aas else 0.15 * w
            seen_aas.add(aa_s)
            col_obs_w += pair_w * pres
            col_exp_w += pair_w * p0
            col_var_w += pair_w * p0 * (1.0 - p0)
            col_wt += pair_w

        if col_wt > 0.0:
            y_bar = col_obs_w / col_wt
            p_bar = col_exp_w / col_wt
            obs_sum += y_bar
            exp_sum += p_bar
            var_sum += p_bar * (1.0 - p_bar)
            n_cols += 1

    if n_cols == 0 or var_sum <= 1e-9:
        return {
            "n_div_cols": 0,
            "n_div_pairs": raw_pairs_tot,
            "obs_pres": 0.0,
            "exp_pres_neutral": 0.0,
            "excess_pres": 0.0,
            "z_phase": 0.0,
            "delta_L_phase_bits": 0.0,
        }

    obs_rate = obs_sum / n_cols
    exp_rate = exp_sum / n_cols
    z = (obs_sum - exp_sum) / math.sqrt(var_sum)
    # Exact Binomial log2-likelihood ratio vs smoothed neutral expectation (prevents 1/p0 blowups)
    p0_bar = min(max(exp_rate, 0.05), 0.95)
    if obs_rate > p0_bar and n_cols >= 4:
        p_obs_c = min(obs_rate, 1.0 - 1e-6)
        llr_nat = n_cols * (
            p_obs_c * math.log(p_obs_c / p0_bar)
            + (1.0 - p_obs_c) * math.log((1.0 - p_obs_c) / (1.0 - p0_bar))
        )
        bits = max(0.0, llr_nat / math.log(2.0))
    else:
        bits = 0.0
    return {
        "n_div_cols": int(n_cols),
        "n_div_pairs": int(raw_pairs_tot),
        "obs_pres": float(obs_rate),
        "exp_pres_neutral": float(exp_rate),
        "excess_pres": float(obs_rate - exp_rate),
        "z_phase": float(z),
        "delta_L_phase_bits": float(bits),
    }


def _satterthwaite_chi2_bits(p_values: Sequence[float], weights: Sequence[float]) -> Tuple[float, float]:
    """
    Combine possibly-correlated weighted p-values into a calibrated Fisher/Satterthwaite
    chi-squared tail p-value and MDL bit score (-log2 P).
    Under H_0 with uniform p-values, -ln(p) ~ Exp(1), so null score is ~0.5-1 bits.
    """
    valid = [(float(p), float(w)) for p, w in zip(p_values, weights) if w > 1e-6]
    if not valid:
        return 1.0, 0.0
    sum_w = sum(w for _, w in valid)
    sum_w2 = sum(w * w for _, w in valid)
    if sum_w <= 0.0 or sum_w2 <= 0.0:
        return 1.0, 0.0
    stat = 2.0 * sum(w * (-math.log(max(p, 1e-300))) for p, w in valid)
    c = sum_w2 / sum_w
    df = 2.0 * (sum_w * sum_w) / sum_w2
    log_p = float(stats.chi2.logsf(stat / c, df))
    p_comb = math.exp(log_p) if log_p > -700.0 else 0.0
    bits = max(0.0, -log_p / math.log(2.0))
    return p_comb, bits


def _interval_turnover_weights(
    seq_codons: np.ndarray,
    c_s: int,
    c_e: int,
    base_weights: Optional[np.ndarray] = None,
) -> Tuple[List[int], List[float]]:
    """
    Compute per-species evolutionary turnover weights inside [c_s, c_e) to eliminate
    frozen-DNA (cis-RNA) pseudoreplication in multi-species stop-purging.
    Species 0 (reference) always enters with weight 1.0.
    """
    n_sp, _ = seq_codons.shape
    sub = seq_codons[:, c_s:c_e]
    L = sub.shape[1]
    if L == 0:
        return [], []

    # Candidate species sorted by base distance from reference
    cands = []
    ref = sub[0]
    for s in range(n_sp):
        row = sub[s]
        cov = int(np.sum(row >= 0))
        if cov < max(15, int(0.65 * L)):
            continue
        if s == 0:
            cands.append((0.0, 0))
        else:
            if base_weights is not None and base_weights[s] <= 0.0:
                continue
            ok = (row >= 0) & (ref >= 0)
            d = 1.0 - float(np.sum(row[ok] == ref[ok])) / max(1, int(np.sum(ok)))
            cands.append((d, s))

    if not cands:
        return [], []
    cands.sort()

    kept_idx: List[int] = []
    kept_w: List[float] = []
    seen_codons_per_pos = [set() for _ in range(L)]

    for _, s in cands:
        row = sub[s]
        if s == 0:
            w = 1.0
        else:
            # Novel codon diversity fraction relative to already-added species
            novel = 0
            tot = 0
            for t in range(L):
                c = int(row[t])
                if c >= 0:
                    tot += 1
                    if c not in seen_codons_per_pos[t]:
                        novel += 1
            nov_frac = novel / max(1, tot)
            # Saturates at 0.30 codon turnover (30% novel codons => 1.0 independent replicate)
            turn = min(1.0, nov_frac / 0.30)
            bw = 1.0 if base_weights is None else min(1.0, float(base_weights[s]))
            w = turn * (0.5 + 0.5 * bw)
        if w > 0.02:
            kept_idx.append(s)
            kept_w.append(w)
            for t in range(L):
                c = int(row[t])
                if c >= 0:
                    seen_codons_per_pos[t].add(c)
    return kept_idx, kept_w


def _count_stops_in_codons(codons: np.ndarray, frame_label: str, code: GeneticCode) -> int:
    fr_id = FRAME_TO_ID[frame_label]
    ps = code.pair_stop[fr_id]
    n = len(codons)
    cnt = 0
    for t in range(n - 1):
        c1, c2 = int(codons[t]), int(codons[t + 1])
        if c1 >= 0 and c2 >= 0 and ps[c1, c2]:
            cnt += 1
    if frame_label == "-0" and n > 0 and codons[n - 1] >= 0:
        cnt += int(code.single_stop_m0[int(codons[n - 1])])
    return cnt


def evaluate_dual_interval(
    seq_codons: np.ndarray,
    c_s: int,
    c_e: int,
    frame_label: str,
    sp_weights: Optional[np.ndarray] = None,
    code: GeneticCode = STD_CODE,
    profile: Optional[Dict[str, np.ndarray]] = None,
    complexity_penalty_bits: Optional[float] = None,
    use_cpp: bool = True,
) -> Dict[str, object]:
    """
    Full MDL evaluation of candidate interval [c_s, c_e) in frame_label against
    both Gamma_0 (single-frame) and adversarial Gamma_cis (frame-symmetric RNA/DNA).
    """
    n_sp, n_cod = seq_codons.shape
    if sp_weights is None:
        sp_weights, n_eff = compute_phylo_weights(seq_codons, code=code)
    else:
        n_eff = float(sp_weights.sum())

    if profile is None:
        profile = profile_alignment_5frame(seq_codons, sp_weights, code=code, use_cpp=use_cpp)

    fr_id = FRAME_TO_ID[frame_label]
    w_obs = profile["w_obs_4d"][fr_id]
    w_tot = profile["w_tot_4d"][fr_id]
    in_m = float(w_obs[c_s:c_e].sum())
    in_n = float(w_tot[c_s:c_e].sum())
    out_m = float(w_obs[:c_s].sum() + w_obs[c_e:].sum())
    out_n = float(w_tot[:c_s].sum() + w_tot[c_e:].sum())

    # Use all-4D flanking baseline if NSR-4D outside is sparse
    if out_n < 15.0:
        all_obs = profile["w_obs_all4d"]
        all_tot = profile["w_tot_all4d"]
        out_m = float(all_obs[:c_s].sum() + all_obs[c_e:].sum())
        out_n = float(all_tot[:c_s].sum() + all_tot[c_e:].sum())

    # Collapse per-site correlation: average effective independent species transitions per 4D column
    p_in = in_m / in_n if in_n > 0 else 0.0
    p_out = (out_m + 0.5) / (out_n + 1.0) if out_n > 0 else 0.5
    delta_4d = p_in - p_out

    # Effective independent 4D columns inside [c_s, c_e) (bounded by actual number of 4D columns * branch turnover)
    n_4d_cols_in = float(np.sum(w_tot[c_s:c_e] > 0.0))
    # Cap n_in_indep by ~2.5 independent turnovers per conserved 4D column to match tree info
    n_in_indep = min(in_n, 2.5 * n_4d_cols_in) if n_4d_cols_in > 0 else 0.0
    if p_in > p_out and n_in_indep > 0.0 and 0.0 < p_out < 1.0:
        p_in_c = min(p_in, 1.0 - 1e-6)
        llr_nat = n_in_indep * (
            p_in_c * math.log(p_in_c / p_out)
            + (1.0 - p_in_c) * math.log((1.0 - p_in_c) / (1.0 - p_out))
        )
        delta_L_4d = max(0.0, llr_nat / math.log(2.0))
    else:
        delta_L_4d = 0.0

    # Channel B: Exact transfer-matrix stop-purging across turnover-weighted species
    kept_sp, turn_w = _interval_turnover_weights(seq_codons, c_s, c_e, sp_weights)
    flank_mask = np.ones(n_cod, dtype=bool)
    flank_mask[max(0, c_s - 5) : min(n_cod, c_e + 5)] = False

    # If gene has very short flanking CDS, use entire gene except interval
    if int(flank_mask.sum()) < 30:
        flank_mask = np.ones(n_cod, dtype=bool)
        flank_mask[c_s:c_e] = False
        if int(flank_mask.sum()) < 15:
            flank_mask[:] = True

    ref_probs = compute_flanking_codon_probs(seq_codons[0, flank_mask], code=code, pseudocount=0.25)

    pvals_by_fr = {fr: [] for fr in ALT_FRAMES}
    obs_stops_by_fr = {fr: [] for fr in ALT_FRAMES}
    exp_stops_by_fr = {fr: [] for fr in ALT_FRAMES}
    shadow_exp_by_fr = {fr: [] for fr in ALT_FRAMES}
    pvals_ref = {}

    for s, w in zip(kept_sp, turn_w):
        sub_row = seq_codons[s, c_s:c_e]
        valid_mask = sub_row >= 0
        clean_codons = sub_row[valid_mask]
        if len(clean_codons) < 15:
            continue
        sp_probs = compute_flanking_codon_probs(seq_codons[s, flank_mask], code=code, pseudocount=0.25)

        # Primary frame stop null
        obs_prim = _count_stops_in_codons(clean_codons, frame_label, code)
        res_prim = exact_stop_null(
            clean_codons, sp_probs, frame_label, obs_stops=obs_prim, code=code, use_cpp=use_cpp
        )
        pvals_by_fr[frame_label].append(res_prim["p_tail"])
        obs_stops_by_fr[frame_label].append(obs_prim)
        exp_stops_by_fr[frame_label].append(res_prim["expected_stops"])
        if s == 0:
            pvals_ref[frame_label] = res_prim

        # Other 4 frames + Conditioned Shadowing expectation given S_{frame_label} = obs_prim
        for fr in ALT_FRAMES:
            if fr == frame_label:
                continue
            obs_o = _count_stops_in_codons(clean_codons, fr, code)
            res_o = exact_stop_null(
                clean_codons, sp_probs, fr, obs_stops=obs_o, code=code, use_cpp=use_cpp
            )
            pvals_by_fr[fr].append(res_o["p_tail"])
            obs_stops_by_fr[fr].append(obs_o)
            exp_stops_by_fr[fr].append(res_o["expected_stops"])
            if obs_prim <= 5:
                shad_e = exact_conditioned_shadow(
                    clean_codons,
                    sp_probs,
                    primary_frame=frame_label,
                    secondary_frame=fr,
                    target_k=obs_prim,
                    code=code,
                    use_cpp=use_cpp,
                )
                shadow_exp_by_fr[fr].append(shad_e if shad_e >= 0.0 else res_o["expected_stops"])
            else:
                shadow_exp_by_fr[fr].append(res_o["expected_stops"])
            if s == 0:
                pvals_ref[fr] = res_o

    # Combine stop-purging p-values with Satterthwaite chi-square
    used_w = turn_w[: len(pvals_by_fr[frame_label])]
    p_stop_prim, delta_L_stop = _satterthwaite_chi2_bits(pvals_by_fr[frame_label], used_w)
    opp_bits = {}
    for fr in ALT_FRAMES:
        if fr == frame_label:
            continue
        _, b_o = _satterthwaite_chi2_bits(pvals_by_fr[fr], used_w)
        # Approximate unshadowed residual for secondary frame using Poisson/normal ratio relative to shadow expectation
        mean_obs_o = float(np.mean(obs_stops_by_fr[fr])) if obs_stops_by_fr[fr] else 0.0
        mean_shad_o = float(np.mean(shadow_exp_by_fr[fr])) if shadow_exp_by_fr[fr] else 0.0
        mean_uncond_o = float(np.mean(exp_stops_by_fr[fr])) if exp_stops_by_fr[fr] else 0.0
        # If secondary frame's depletion is largely explained by shadow expectation (mean_shad_o <= mean_obs_o + 0.5),
        # discount its effective bits!
        if mean_uncond_o > 0.5 and mean_shad_o < mean_uncond_o:
            ratio = max(0.0, (mean_shad_o - mean_obs_o) / max(0.5, mean_shad_o))
            b_eff = b_o * min(1.0, ratio)
        else:
            b_eff = b_o
        opp_bits[fr] = float(b_eff)

    max_opp_stop_bits = max(opp_bits.values()) if opp_bits else 0.0
    # Frame-exclusive stop-purging advantage against Gamma_cis:
    # Under Gamma_cis, all 5 frames are symmetric, so subtract max unshadowed competitor bits
    # plus log2(5) multiplicity penalty.
    stop_excl_bits = max(0.0, delta_L_stop - max_opp_stop_bits - math.log2(5.0))

    # Channel C: 3-phase AA-transition-conditioned preservation
    phase_res = compute_3phase_conditioned_preservation(
        seq_codons, c_s, c_e, frame_label, ref_probs, sp_weights=sp_weights, code=code
    )
    delta_L_phase = phase_res["delta_L_phase_bits"]

    # Check opposite frames' phase bits too (adversarial symmetry guard)
    opp_phase_bits = 0.0
    if delta_L_phase > 2.0:
        for fr in ALT_FRAMES:
            if fr == frame_label:
                continue
            pr_o = compute_3phase_conditioned_preservation(
                seq_codons, c_s, c_e, fr, ref_probs, sp_weights=sp_weights, code=code
            )
            opp_phase_bits = max(opp_phase_bits, pr_o["delta_L_phase_bits"])

    phase_excl_bits = max(0.0, delta_L_phase - 0.5 * opp_phase_bits)

    # Stop-consistency summary
    mean_obs_prim = float(np.mean(obs_stops_by_fr[frame_label])) if obs_stops_by_fr[frame_label] else 99.0
    mean_exp_prim = float(np.mean(exp_stops_by_fr[frame_label])) if exp_stops_by_fr[frame_label] else 0.0
    stop_free_frac = (
        float(np.mean([1.0 if s == 0 else 0.0 for s in obs_stops_by_fr[frame_label]]))
        if obs_stops_by_fr[frame_label]
        else 0.0
    )

    # Biological ORF stop-consistency gate: require genuine stop-purging support
    # before awarding phase preservation bits against Gamma_cis
    has_stop_support = (delta_L_stop >= 4.0) and (mean_obs_prim <= 0.45 * max(mean_exp_prim, 0.1))
    gated_phase_excl = phase_excl_bits if has_stop_support else 0.0

    # Principled MDL parameter penalty: (Delta d / 2) * log2(N_eff) with Delta d = 2
    if complexity_penalty_bits is None:
        mdl_pen = math.log2(max(n_eff, 2.0)) + 2.0
    else:
        mdl_pen = float(complexity_penalty_bits)

    # Total MDL margins
    lambda_vs_gamma0 = delta_L_4d + delta_L_stop + (delta_L_phase if has_stop_support else 0.0) - mdl_pen - math.log2(5.0)
    lambda_vs_cis = stop_excl_bits + gated_phase_excl - mdl_pen
    lambda_star = min(lambda_vs_gamma0, lambda_vs_cis)

    ref_tm = pvals_ref.get(frame_label, {})
    return {
        "frame": frame_label,
        "c_start": int(c_s),
        "c_end": int(c_e),
        "len_aa": int(c_e - c_s),
        "n_eff_phylo": float(n_eff),
        "n_turn_species": float(sum(used_w)),
        "id4d_in": float(p_in),
        "id4d_out": float(p_out),
        "delta_4d": float(delta_4d),
        "in_4d_weight": float(in_n),
        "mean_obs_stops": float(mean_obs_prim),
        "mean_exp_stops": float(mean_exp_prim),
        "stop_free_frac": float(stop_free_frac),
        "p_stop_comb": float(p_stop_prim),
        "ref_obs_stops": int(ref_tm.get("obs_stops", -1)),
        "ref_exp_stops": float(ref_tm.get("expected_stops", 0.0)),
        "ref_p_tail": float(ref_tm.get("p_tail", 1.0)),
        "ref_log10_p": float(ref_tm.get("log10_p_tail", 0.0)),
        "mean_obs_stops_by_frame": {
            fr: float(np.mean(obs_stops_by_fr[fr])) if obs_stops_by_fr[fr] else 0.0
            for fr in ALT_FRAMES
        },
        "mean_exp_stops_by_frame": {
            fr: float(np.mean(exp_stops_by_fr[fr])) if exp_stops_by_fr[fr] else 0.0
            for fr in ALT_FRAMES
        },
        "shadow_exp_by_frame": {
            fr: float(np.mean(shadow_exp_by_fr[fr])) if shadow_exp_by_fr[fr] else 0.0
            for fr in ALT_FRAMES if fr != frame_label
        },
        "delta_L_4d_bits": float(delta_L_4d),
        "delta_L_stop_bits": float(delta_L_stop),
        "stop_excl_bits": float(stop_excl_bits),
        "max_opp_stop_bits": float(max_opp_stop_bits),
        "delta_L_phase_bits": float(delta_L_phase),
        "phase_excl_bits": float(phase_excl_bits),
        "n_div_cols": int(phase_res["n_div_cols"]),
        "obs_pres": float(phase_res["obs_pres"]),
        "exp_pres_neutral": float(phase_res["exp_pres_neutral"]),
        "z_phase": float(phase_res["z_phase"]),
        "lambda_vs_gamma0": float(lambda_vs_gamma0),
        "lambda_vs_cis": float(lambda_vs_cis),
        "lambda_star": float(lambda_star),
    }


def scan_alignment_all_frames(
    seq_codons: np.ndarray,
    code: GeneticCode = STD_CODE,
    min_len: int = 35,
    min_lambda_star: float = 15.0,
    allow_sparse_stops: bool = True,
    use_cpp: bool = True,
) -> List[Dict[str, object]]:
    """
    Scan an alignment matrix across ALL 5 alternative frames using fast 5-frame
    profiling + O(L) MDL-Kadane segmentation, then perform full exact MDL &
    adversarial Gamma_cis arbitration on candidate segments.
    """
    n_sp, n_cod = seq_codons.shape
    if n_cod < min_len + 20 or n_sp < 3:
        return []

    sp_weights, n_eff = compute_phylo_weights(seq_codons, code=code)
    if n_eff < 2.0:
        return []

    prof = profile_alignment_5frame(seq_codons, sp_weights, code=code, use_cpp=use_cpp)
    # Whole-gene all-4D baseline rate
    tot_all = float(prof["w_tot_all4d"].sum())
    if tot_all < 30.0:
        return []
    p_gene_4d = float(prof["w_obs_all4d"].sum()) / tot_all

    # Build per-codon emission profile for Kadane segmentation across each of the 5 frames:
    # Emission combines localized 4D excess + stop absence - weighted stop penalty
    results: List[Dict[str, object]] = []
    ref = seq_codons[0]

    for fr_id, frame_label in enumerate(ALT_FRAMES):
        w_obs = prof["w_obs_4d"][fr_id]
        w_tot = prof["w_tot_4d"][fr_id]
        st_rate = prof["w_stop_rate"][fr_id]
        st_cov = prof["w_stop_cov"][fr_id]

        # Vectorized per-codon local score for O(L) Kadane boundary detection
        scores = np.full(n_cod, -0.08, dtype=np.float64)
        valid_cov = st_cov > 0.0
        stop_frac = np.zeros(n_cod, dtype=np.float64)
        stop_frac[valid_cov] = st_rate[valid_cov] / st_cov[valid_cov]

        if frame_label == "-0":
            ref_stop = np.array(
                [bool(ref[t] >= 0 and code.single_stop_m0[int(ref[t])]) for t in range(n_cod)],
                dtype=bool,
            )
        else:
            ref_stop = np.zeros(n_cod, dtype=bool)
            ok_pair = (ref[:-1] >= 0) & (ref[1:] >= 0)
            idx_ok = np.where(ok_pair)[0]
            if len(idx_ok):
                ref_stop[idx_ok] = code.pair_stop[fr_id, ref[idx_ok], ref[idx_ok + 1]] > 0

        loc_4d_bonus = np.zeros(n_cod, dtype=np.float64)
        has_4d = w_tot > 0.0
        loc_4d_bonus[has_4d] = 0.9 * ((w_obs[has_4d] / w_tot[has_4d]) - p_gene_4d)

        s_open = 0.08 + loc_4d_bonus
        hard_stop = valid_cov & ((stop_frac > 0.35) | (ref_stop & (not allow_sparse_stops)))
        soft_stop = valid_cov & (~hard_stop) & ((stop_frac > 0.10) | ref_stop)
        open_mask = valid_cov & (~hard_stop) & (~soft_stop)

        scores[open_mask] = s_open[open_mask]
        scores[soft_stop] = -3.5
        scores[hard_stop] = -12.0

        segs = kadane_mdl_segments(
            scores, min_len=min_len, init_penalty=4.0, max_segs=3, use_cpp=use_cpp
        )
        for c_s, c_e, _ in segs:
            # Trim any flanking stop codons in reference at boundaries
            while c_s < c_e - min_len and ref_stop[c_s]:
                c_s += 1
            if c_e - c_s < min_len:
                continue

            # Fast <0.05ms prefilter before expensive full Conditioned Shadowing DP
            if min_lambda_star > 0.0:
                mean_cov_seg = float(np.mean(st_cov[c_s:c_e]))
                if mean_cov_seg <= 0.0:
                    continue
                seg_mean_stops = float(np.sum(st_rate[c_s:c_e])) / mean_cov_seg
                if seg_mean_stops > 2.5 or (seg_mean_stops / (c_e - c_s)) > 0.020:
                    continue

            ev = evaluate_dual_interval(
                seq_codons,
                c_s,
                c_e,
                frame_label,
                sp_weights=sp_weights,
                code=code,
                profile=prof,
                use_cpp=use_cpp,
            )
            if ev["lambda_star"] >= min_lambda_star:
                results.append(ev)

    results.sort(key=lambda d: d["lambda_star"], reverse=True)
    return results


def scan_prok_family_with_subarch(
    seq_codons: np.ndarray,
    code: GeneticCode = STD_CODE,
    min_len: int = 35,
    min_lambda_star: float = 12.0,
    subarch_window_aa: int = 85,
    min_sub_neff: float = 4.5,
    use_cpp: bool = True,
) -> List[Dict[str, object]]:
    """
    Scan a prokaryotic/phage homology cluster across all 5 frames in two modes:
      1. Pan-family full-cluster scan (`scan_alignment_all_frames`)
      2. Selection-Orthogonal Sub-Architecture scan: tests whether a phylogenetically
         diverse subset of genomes shares a co-localized stop-free ORF (>= subarch_window_aa)
         whose family occupancy LLR + selection-orthogonal NSR-4D & 3-phase preservation
         defeat both Gamma_0 and adversarial Gamma_cis.
    """
    results = scan_alignment_all_frames(
        seq_codons, code=code, min_len=min_len, min_lambda_star=min_lambda_star, use_cpp=use_cpp
    )
    for r in results:
        r["scan_mode"] = "pan_family"

    n_sp, n_cod = seq_codons.shape
    if n_sp < 8 or n_cod < subarch_window_aa + 25:
        return results

    # Compute family-wide phylogenetic weights (using row 0 as anchor)
    fam_w, fam_neff = compute_phylo_weights(seq_codons, code=code)
    fam_w_all = fam_w.copy()
    fam_w_all[0] = 1.0  # include row 0
    fam_neff_all = float(fam_w_all.sum())
    if fam_neff_all < 7.0:
        return results

    # Precompute stop matrix per genome across all 5 frames: stops_g[fr_id, g, t]
    W = subarch_window_aa
    best_sub_hits: List[Dict[str, object]] = []

    for fr_id, frame_label in enumerate(ALT_FRAMES):
        ps = code.pair_stop[fr_id]
        stop_mat = np.zeros((n_sp, n_cod), dtype=np.int32)
        cov_mat = np.zeros((n_sp, n_cod), dtype=np.int32)
        for g in range(n_sp):
            row = seq_codons[g]
            cov_mat[g] = (row >= 0).astype(np.int32)
            if frame_label == "-0":
                ok = row >= 0
                stop_mat[g, ok] = code.single_stop_m0[row[ok]]
            else:
                ok = (row[:-1] >= 0) & (row[1:] >= 0)
                idx_ok = np.where(ok)[0]
                if len(idx_ok):
                    stop_mat[g, idx_ok] = ps[row[idx_ok], row[idx_ok + 1]]

        # Slide window of size W with stride 5 to find peak weighted stop-free occupancy
        best_occ_w = 0.0
        best_win = None
        for ws in range(0, n_cod - W + 1, 5):
            we = ws + W
            cov_w = np.sum(cov_mat[:, ws:we], axis=1)
            st_w = np.sum(stop_mat[:, ws:we], axis=1)
            sf_mask = (cov_w >= int(0.75 * W)) & (st_w == 0)
            occ_w = float(np.sum(fam_w_all[sf_mask]))
            if occ_w > best_occ_w:
                best_occ_w = occ_w
                best_win = (ws, we, sf_mask)

        if best_win is None or best_occ_w < min_sub_neff:
            continue
        ws, we, sf_mask = best_win
        # Require it to actually be a *sub-architecture* (or if pan-family didn't catch it)
        sub_indices = np.where(sf_mask)[0]
        if len(sub_indices) < 6:
            continue

        # Expand boundaries slightly while maintaining >=80% stop-free among sub_indices
        c_s, c_e = ws, we
        while c_s >= 5:
            st_ext = np.sum(stop_mat[sub_indices, c_s - 5 : c_s], axis=1)
            cov_ext = np.sum(cov_mat[sub_indices, c_s - 5 : c_s], axis=1)
            if np.mean((st_ext == 0) & (cov_ext >= 4)) >= 0.80:
                c_s -= 5
            else:
                break
        while c_e + 5 <= n_cod:
            st_ext = np.sum(stop_mat[sub_indices, c_e : c_e + 5], axis=1)
            cov_ext = np.sum(cov_mat[sub_indices, c_e : c_e + 5], axis=1)
            if np.mean((st_ext == 0) & (cov_ext >= 4)) >= 0.80:
                c_e += 5
            else:
                break

        # Build sub-alignment (re-order with best-covered sub-genome as row 0)
        cov_sub = np.sum(seq_codons[sub_indices, c_s:c_e] >= 0, axis=1)
        sub_indices = sub_indices[np.argsort(-cov_sub)]
        sub_mat = seq_codons[sub_indices]
        sub_weights, sub_neff = compute_phylo_weights(sub_mat, code=code)
        if sub_neff < min_sub_neff - 1.0:
            continue

        flank_mask = np.ones(n_cod, dtype=bool)
        flank_mask[max(0, c_s - 5) : min(n_cod, c_e + 5)] = False
        if int(flank_mask.sum()) < 25:
            flank_mask = np.ones(n_cod, dtype=bool)
            flank_mask[c_s:c_e] = False

        # Compute Selection-Orthogonal NSR-4D & 3-Phase Preservation FIRST (fast prefilter)
        prof_sub = profile_alignment_5frame(sub_mat, sub_weights, code=code, use_cpp=use_cpp)
        w_obs = prof_sub["w_obs_4d"][fr_id]
        w_tot = prof_sub["w_tot_4d"][fr_id]
        in_m = float(w_obs[c_s:c_e].sum())
        in_n = float(w_tot[c_s:c_e].sum())
        out_m = float(w_obs[:c_s].sum() + w_obs[c_e:].sum())
        out_n = float(w_tot[:c_s].sum() + w_tot[c_e:].sum())
        if out_n < 15.0:
            out_m = float(prof_sub["w_obs_all4d"][:c_s].sum() + prof_sub["w_obs_all4d"][c_e:].sum())
            out_n = float(prof_sub["w_tot_all4d"][:c_s].sum() + prof_sub["w_tot_all4d"][c_e:].sum())

        p_in = in_m / in_n if in_n > 0 else 0.0
        p_out = (out_m + 0.5) / (out_n + 1.0) if out_n > 0 else 0.5
        delta_4d = p_in - p_out
        n_4d_cols = float(np.sum(w_tot[c_s:c_e] > 0.0))
        n_in_indep = min(in_n, 2.5 * n_4d_cols) if n_4d_cols > 0 else 0.0

        # For deeply divergent multi-phylum/multi-genus sub-cohorts where single-reference 4D
        # is saturated (delta_4d < 0.08), evaluate informative 35-85% AA-identity pairs within sub_mat
        if delta_4d < 0.08 and len(sub_mat) >= 6:
            pair_deltas = []
            pair_in_ns = []
            pair_in_ms = []
            n_sub_r = min(len(sub_mat), 24)
            for ia in range(n_sub_r):
                ra = sub_mat[ia]
                for ib in range(ia + 1, n_sub_r):
                    rb = sub_mat[ib]
                    both_v = (ra >= 0) & (rb >= 0)
                    nv = int(np.sum(both_v))
                    if nv < 60:
                        continue
                    aa_id = float(np.sum(code.aa_int_by_idx[ra[both_v]] == code.aa_int_by_idx[rb[both_v]])) / nv
                    if not (0.35 <= aa_id <= 0.85):
                        continue
                    # Compute NSR-4D in vs out for this informative pair
                    in_ok = both_v[c_s:c_e]
                    ra_in, rb_in = ra[c_s:c_e], rb[c_s:c_e]
                    m_i = n_i = m_o = n_o = 0
                    for t in range(c_s, c_e - 1):
                        ca, cb = int(ra[t]), int(rb[t])
                        can, cbn = int(ra[t + 1]), int(rb[t + 1])
                        if ca >= 0 and cb >= 0 and can >= 0 and cbn >= 0:
                            if code.is_4d[ca] and (ca >> 2) == (cb >> 2):
                                if code.nsr_4d[fr_id, ca, can] and code.nsr_4d[fr_id, cb, cbn]:
                                    n_i += 1
                                    if (ca & 3) == (cb & 3):
                                        m_i += 1
                    for t in list(range(0, max(0, c_s - 1))) + list(range(min(n_cod, c_e), n_cod - 1)):
                        ca, cb = int(ra[t]), int(rb[t])
                        if ca >= 0 and cb >= 0 and code.is_4d[ca] and (ca >> 2) == (cb >> 2):
                            n_o += 1
                            if (ca & 3) == (cb & 3):
                                m_o += 1
                    if n_i >= 10 and n_o >= 15:
                        pi_v = m_i / n_i
                        po_v = m_o / n_o
                        pair_deltas.append(pi_v - po_v)
                        pair_in_ns.append(n_i)
                        pair_in_ms.append(m_i)
            if len(pair_deltas) >= 3:
                med_d = float(np.median(pair_deltas))
                if med_d > delta_4d:
                    delta_4d = med_d
                    p_in = min(0.99, p_out + delta_4d)
                    n_in_indep = float(np.median(pair_in_ns))
                    in_m = p_in * n_in_indep
                    in_n = n_in_indep

        if p_in > p_out and n_in_indep > 0 and 0 < p_out < 1:
            p_in_c = min(p_in, 1.0 - 1e-6)
            delta_L_4d = max(
                0.0,
                n_in_indep
                * (p_in_c * math.log(p_in_c / p_out) + (1 - p_in_c) * math.log((1 - p_in_c) / (1 - p_out)))
                / math.log(2.0),
            )
        else:
            delta_L_4d = 0.0

        ref_probs = compute_flanking_codon_probs(sub_mat[0, flank_mask], code=code, pseudocount=0.25)
        phase_res = compute_3phase_conditioned_preservation(
            sub_mat, c_s, c_e, frame_label, ref_probs, sp_weights=sub_weights, code=code
        )
        delta_L_phase = phase_res["delta_L_phase_bits"]

        if delta_4d < 0.08:
            continue

        # 1. Exact occupancy LLR across family vs mean neutral P_0(S_f = 0)
        # Crucially, evaluate p0_sub_bar under the stop-free subset's OWN codon usage
        # (prevents high-GC -0 subsets from borrowing low-GC AT-rich null rates!)
        opp_sf_w = {fr: 0.0 for fr in ALT_FRAMES if fr != frame_label}
        sample_g = np.linspace(0, n_sp - 1, min(n_sp, 36), dtype=int)
        p0_list = []
        p0_sub_list = []
        p0_opp = {fr: [] for fr in opp_sf_w}
        sample_set = set(sample_g.tolist())
        sub_set = set(sub_indices[:36].tolist())

        for g in range(n_sp):
            cov_g = seq_codons[g, c_s:c_e]
            clean_g = cov_g[cov_g >= 0]
            if len(clean_g) < int(0.75 * (c_e - c_s)):
                continue
            for fr_o in opp_sf_w:
                fr_oid = FRAME_TO_ID[fr_o]
                if fr_o == "-0":
                    st_o = int(np.sum(code.single_stop_m0[clean_g]))
                else:
                    st_o = int(np.sum(code.pair_stop[fr_oid, clean_g[:-1], clean_g[1:]]))
                if st_o == 0:
                    opp_sf_w[fr_o] += float(fam_w_all[g])
            if (g in sample_set) or (g in sub_set):
                q_g = compute_flanking_codon_probs(seq_codons[g, flank_mask], code=code, pseudocount=0.25)
                tm_f = exact_stop_null(clean_g, q_g, frame_label, obs_stops=0, code=code, use_cpp=use_cpp)
                p_val_f = max(tm_f["p_tail"], 1e-6)
                if g in sample_set:
                    p0_list.append(p_val_f)
                if g in sub_set:
                    p0_sub_list.append(p_val_f)
                if g in sample_set:
                    for fr_o in opp_sf_w:
                        tm_o = exact_stop_null(clean_g, q_g, fr_o, obs_stops=0, code=code, use_cpp=use_cpp)
                        p0_opp[fr_o].append(max(tm_o["p_tail"], 1e-6))

        if not p0_list or not p0_sub_list:
            continue
        p0_bar = max(float(np.mean(p0_list)), float(np.mean(p0_sub_list)))
        p0_bar = min(max(p0_bar, 1e-5), 0.90)
        k_eff = float(np.sum(fam_w_all[sub_indices]))
        n_eff_tot = float(fam_w_all.sum())
        p_occ = min(k_eff / max(n_eff_tot, 1.0), 1.0 - 1e-6)
        if p_occ <= p0_bar:
            continue
        delta_L_occ = (
            k_eff * math.log(p_occ / p0_bar)
            + max(0.0, n_eff_tot - k_eff) * math.log((1.0 - p_occ) / (1.0 - p0_bar))
        ) / math.log(2.0)

        max_opp_occ = 0.0
        for fr_o, k_o in opp_sf_w.items():
            p0_o = min(max(float(np.mean(p0_opp[fr_o])), 1e-5), 0.90)
            po_hat = min(k_o / max(n_eff_tot, 1.0), 1.0 - 1e-6)
            if po_hat > p0_o and k_o > 0:
                b_o = (
                    k_o * math.log(po_hat / p0_o)
                    + max(0.0, n_eff_tot - k_o) * math.log((1.0 - po_hat) / (1.0 - p0_o))
                ) / math.log(2.0)
                max_opp_occ = max(max_opp_occ, b_o)

        occ_excl_bits = max(0.0, delta_L_occ - max_opp_occ - math.log2(5.0))

        # Adversarial guard against Gamma_cis
        mdl_pen = math.log2(max(n_eff_tot, 2.0)) + math.log2(max(n_cod, 10))
        lambda_vs_gamma0 = delta_L_occ + delta_L_4d + delta_L_phase - mdl_pen - math.log2(5.0)
        lambda_vs_cis = occ_excl_bits + delta_L_phase - mdl_pen
        lambda_star = min(lambda_vs_gamma0, lambda_vs_cis)

        if lambda_star >= min_lambda_star:
            best_sub_hits.append(
                {
                    "scan_mode": "sub_architecture",
                    "frame": frame_label,
                    "c_start": int(c_s),
                    "c_end": int(c_e),
                    "len_aa": int(c_e - c_s),
                    "n_sub_genomes": int(len(sub_indices)),
                    "n_tot_genomes": int(n_sp),
                    "k_eff_sub": round(k_eff, 2),
                    "n_eff_phylo": round(n_eff_tot, 2),
                    "p0_null_mean": round(p0_bar, 5),
                    "id4d_in": round(p_in, 4),
                    "id4d_out": round(p_out, 4),
                    "delta_4d": round(delta_4d, 4),
                    "delta_L_4d_bits": round(delta_L_4d, 2),
                    "delta_L_stop_bits": round(delta_L_occ, 2),
                    "stop_excl_bits": round(occ_excl_bits, 2),
                    "max_opp_stop_bits": round(max_opp_occ, 2),
                    "delta_L_phase_bits": round(delta_L_phase, 2),
                    "obs_pres": float(phase_res["obs_pres"]),
                    "exp_pres_neutral": float(phase_res["exp_pres_neutral"]),
                    "z_phase": float(phase_res["z_phase"]),
                    "lambda_vs_gamma0": round(lambda_vs_gamma0, 2),
                    "lambda_vs_cis": round(lambda_vs_cis, 2),
                    "lambda_star": round(lambda_star, 2),
                    "sub_indices": sub_indices.tolist(),
                }
            )

    # Combine pan-family and sub-architecture hits (prefer highest Lambda* per frame)
    by_frame: Dict[str, Dict[str, object]] = {}
    for h in results + best_sub_hits:
        fr = str(h["frame"])
        if fr not in by_frame or h["lambda_star"] > by_frame[fr]["lambda_star"]:
            by_frame[fr] = h
    merged = sorted(by_frame.values(), key=lambda x: x["lambda_star"], reverse=True)
    return merged
