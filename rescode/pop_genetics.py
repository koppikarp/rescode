"""
Population-Genetic Purification Channel (L_pop) via Exact 3-Stratum
Convolved Fisher Noncentral Hypergeometric Likelihood & CMH Test.

Stratifies all theoretically possible single-nucleotide variants inside an interval
into 3 exact mutational rate strata: CpG transitions, non-CpG transitions, and
transversions, holding Frame-0 amino-acid consequence strictly constant (F0 = syn)
and testing F0 = mis monotonic severity gradients.
"""
from __future__ import annotations

import collections
import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy import optimize, stats

from rescode.genetics import BASES, STANDARD_TABLE_STR, revcomp

STOPS = {"TAA", "TAG", "TGA"}


def _expand_and_brentq(fn, lo: float = -12.0, hi: float = 12.0, max_abs: float = 700.0) -> float:
    """Expand symmetric search bracket until sign change, then solve via Brent's method."""
    f_lo = fn(lo)
    f_hi = fn(hi)
    if f_lo == 0.0:
        return lo
    if f_hi == 0.0:
        return hi
    while f_lo * f_hi > 0.0 and (abs(lo) < max_abs or abs(hi) < max_abs):
        lo = max(-max_abs, lo * 2.0)
        hi = min(max_abs, hi * 2.0)
        f_lo = fn(lo)
        f_hi = fn(hi)
        if f_lo == 0.0:
            return lo
        if f_hi == 0.0:
            return hi
    if f_lo * f_hi > 0.0:
        return lo if abs(f_lo) < abs(f_hi) else hi
    return float(optimize.brentq(fn, lo, hi))


def exact_cmh_3stratum(strata: Sequence[Tuple[int, int, int, int]]) -> Dict[str, float]:
    """
    Exact convolved Fisher noncentral hypergeometric Cochran-Mantel-Haenszel test
    across 2x2 strata [(a, b, c, d), ...], where:
      a = observed polymorphic stop sites
      b = unpolymorphic stop sites (n_stop - a)
      c = observed polymorphic non-stop sites
      d = unpolymorphic non-stop sites (n_nonstop - c)
    """
    num = 0.0
    var = 0.0
    or_num = 0.0
    or_den = 0.0
    obs_sum = 0
    lo_sum = 0
    hi_sum = 0
    stratum_data: List[Tuple[np.ndarray, np.ndarray, int]] = []

    for a, b, c, d in strata:
        n = a + b + c + d
        r1 = a + b
        r2 = c + d
        c1 = a + c
        c2 = b + d
        if r1 == 0 or r2 == 0 or c1 == 0 or c2 == 0:
            continue
        exp_a = r1 * c1 / n
        num += a - exp_a
        var += (r1 * r2 * c1 * c2) / (n * n * (n - 1))
        or_num += a * d / n
        or_den += b * c / n

        obs_sum += a
        lo = max(0, r1 + c1 - n)
        hi = min(r1, c1)
        lo_sum += lo
        hi_sum += hi
        xs = np.arange(lo, hi + 1, dtype=np.int64)
        logpmf0 = stats.hypergeom.logpmf(xs, n, c1, r1)
        stratum_data.append((xs, logpmf0, r1))

    if var <= 0.0 or not stratum_data:
        return {
            "z": 0.0,
            "common_or": float("nan"),
            "exact_mle_or": float("nan"),
            "exact_ci_lo": float("nan"),
            "exact_ci_hi": float("nan"),
            "p_exact_one_sided_less": 1.0,
            "p_exact_two_sided": 1.0,
            "mdl_pop_bits": 0.0,
        }

    pmf_arr = np.array([1.0], dtype=np.float64)
    for _xs, logpmf0, _r1 in stratum_data:
        pmf_arr = np.convolve(pmf_arr, np.exp(logpmf0))

    obs_idx = obs_sum - lo_sum

    def convolve_noncentral_log(log_odds: float) -> np.ndarray:
        cur = np.array([1.0], dtype=np.float64)
        for xs, logpmf0, _r1 in stratum_data:
            log_w = logpmf0 + xs * log_odds
            log_w = log_w - float(np.max(log_w))
            w = np.exp(log_w)
            w /= float(np.sum(w))
            cur = np.convolve(cur, w)
        return cur

    def mean_nc(log_odds: float) -> float:
        tot = 0.0
        for xs, logpmf0, _r1 in stratum_data:
            log_w = logpmf0 + xs * log_odds
            log_w = log_w - float(np.max(log_w))
            w = np.exp(log_w)
            w /= float(np.sum(w))
            tot += float(np.dot(xs, w))
        return tot

    def tail_le(log_odds: float) -> float:
        return float(np.sum(convolve_noncentral_log(log_odds)[: obs_idx + 1]))

    def tail_ge(log_odds: float) -> float:
        return float(np.sum(convolve_noncentral_log(log_odds)[obs_idx:]))

    def _safe_exp(val: float) -> float:
        if val >= 709.0:
            return float("inf")
        if val <= -745.0:
            return 0.0
        return math.exp(val)

    log_mle: Optional[float] = None
    if obs_sum == lo_sum:
        exact_mle = 0.0
    elif obs_sum == hi_sum:
        exact_mle = float("inf")
    else:
        log_mle = _expand_and_brentq(lambda l: mean_nc(l) - obs_sum)
        exact_mle = _safe_exp(log_mle)

    exact_ci_hi = (
        _safe_exp(_expand_and_brentq(lambda l: tail_le(l) - 0.025))
        if obs_sum < hi_sum
        else float("inf")
    )
    exact_ci_lo = (
        _safe_exp(_expand_and_brentq(lambda l: tail_ge(l) - 0.025))
        if obs_sum > lo_sum
        else 0.0
    )

    z_raw = num / math.sqrt(var)
    p_exact_less = float(np.sum(pmf_arr[: obs_idx + 1]))
    p_obs = float(pmf_arr[obs_idx])
    p_exact_two = float(min(1.0, float(np.sum(pmf_arr[pmf_arr <= p_obs * (1.0 + 1e-12)]))))

    if or_den > 0.0:
        cor = or_num / or_den
    elif or_num > 0.0:
        cor = float("inf")
    else:
        cor = float("nan")

    # Conditional MDL bit savings of H1: omega_f < 1 vs H0: omega_f = 1 in exact log-space:
    # log(P_theta(S=obs) / P_0(S=obs)) = theta * obs - sum_m log(Z_m(theta)),
    # with exact limit -sum_m logpmf0_m(lo_m) as theta -> -inf when obs_sum == lo_sum.
    r1_tot = sum(r1 for _xs, _lp, r1 in stratum_data)
    if obs_sum == lo_sum:
        llr_nat = -sum(float(logpmf0[0]) for _xs, logpmf0, _r1 in stratum_data)
        mdl_bits = max(0.0, llr_nat / math.log(2.0) - 0.5 * math.log2(max(r1_tot, 2)))
    elif log_mle is not None and log_mle < 0.0:
        log_z = 0.0
        for xs, logpmf0, _r1 in stratum_data:
            lw = logpmf0 + xs * log_mle
            mx = float(np.max(lw))
            log_z += mx + math.log(float(np.sum(np.exp(lw - mx))))
        llr_nat = log_mle * obs_sum - log_z
        mdl_bits = max(0.0, llr_nat / math.log(2.0) - 0.5 * math.log2(max(r1_tot, 2)))
    else:
        mdl_bits = 0.0

    return {
        "z": float(z_raw),
        "common_or": float(cor),
        "exact_mle_or": float(exact_mle),
        "exact_ci_lo": float(exact_ci_lo),
        "exact_ci_hi": float(exact_ci_hi),
        "p_exact_one_sided_less": p_exact_less,
        "p_exact_two_sided": p_exact_two,
        "mdl_pop_bits": float(mdl_bits),
    }


def _mut_stratum(cds: str, nt_idx: int, alt_base: str) -> str:
    ref_base = cds[nt_idx]
    is_ti = {ref_base, alt_base} in ({"A", "G"}, {"C", "T"})
    if not is_ti:
        return "tv"
    nxt = cds[nt_idx + 1] if nt_idx + 1 < len(cds) else "N"
    prv = cds[nt_idx - 1] if nt_idx > 0 else "N"
    if (ref_base == "C" and nxt == "G") or (ref_base == "G" and prv == "C"):
        return "cpg_ti"
    return "noncpg_ti"


def audit_cds_population_selection(
    cds_seq: str,
    nt_start: int,
    nt_end: int,
    frame_label: str,
    observed_snvs: set[Tuple[int, str]],
) -> Dict[str, object]:
    """
    Enumerate every theoretically possible SNV in [nt_start, nt_end) of a Frame-0 CDS
    and compute exact 3-stratum CMH purifying selection tests for:
      - F0 = syn: Frame-f STOP vs non-STOP
      - F0 = mis: Frame-f STOP vs non-STOP, and Frame-f MIS vs SYN
    observed_snvs contains 0-based (nt_pos, alt_base) pairs within `cds_seq`.
    """
    cds = cds_seq.upper()
    if frame_label not in ("+1", "+2"):
        raise ValueError("Population CDS audit supports +1 and +2 forward frames directly")
    off = 1 if frame_label == "+1" else 2

    # Build tables per (f0_conseq, mut_stratum, ff_conseq) -> [obs_count, poss_count]
    counts: Dict[Tuple[str, str, str], List[int]] = collections.defaultdict(lambda: [0, 0])

    for i in range(max(0, nt_start), min(len(cds), nt_end)):
        ref_b = cds[i]
        if ref_b not in BASES:
            continue
        c0_idx = i // 3
        c0_s = c0_idx * 3
        if c0_s + 3 > len(cds):
            continue
        ref_c0 = cds[c0_s : c0_s + 3]
        ref_a0 = STANDARD_TABLE_STR.get(ref_c0, "X")
        if ref_a0 in ("*", "X"):
            continue

        # Overlapping Frame-f codon containing position i
        if i < off:
            continue
        cf_s = off + ((i - off) // 3) * 3
        if cf_s + 3 > len(cds):
            continue
        ref_cf = cds[cf_s : cf_s + 3]
        ref_af = STANDARD_TABLE_STR.get(ref_cf, "X")
        if ref_af in ("*", "X"):
            continue

        for alt_b in BASES:
            if alt_b == ref_b:
                continue
            alt_c0_l = list(ref_c0)
            alt_c0_l[i - c0_s] = alt_b
            alt_a0 = STANDARD_TABLE_STR.get("".join(alt_c0_l), "X")
            if alt_a0 == "*":
                f0_cat = "stop"
            elif alt_a0 == ref_a0:
                f0_cat = "syn"
            else:
                f0_cat = "mis"

            alt_cf_l = list(ref_cf)
            alt_cf_l[i - cf_s] = alt_b
            alt_af = STANDARD_TABLE_STR.get("".join(alt_cf_l), "X")
            if alt_af == "*":
                ff_cat = "stop"
            elif alt_af == ref_af:
                ff_cat = "syn"
            else:
                ff_cat = "mis"

            strat = _mut_stratum(cds, i, alt_b)
            is_obs = 1 if (i, alt_b) in observed_snvs else 0
            counts[(f0_cat, strat, ff_cat)][1] += 1
            counts[(f0_cat, strat, ff_cat)][0] += is_obs

    def build_strata(f0_cat: str, test_cats: Tuple[str, ...], ctrl_cats: Tuple[str, ...]):
        st = []
        tot_a = tot_r1 = tot_c = tot_r2 = 0
        for s_name in ("cpg_ti", "noncpg_ti", "tv"):
            a = sum(counts[(f0_cat, s_name, k)][0] for k in test_cats)
            r1 = sum(counts[(f0_cat, s_name, k)][1] for k in test_cats)
            c = sum(counts[(f0_cat, s_name, k)][0] for k in ctrl_cats)
            r2 = sum(counts[(f0_cat, s_name, k)][1] for k in ctrl_cats)
            b = r1 - a
            d = r2 - c
            st.append((a, b, c, d))
            tot_a += a
            tot_r1 += r1
            tot_c += c
            tot_r2 += r2
        return st, {"obs_test": tot_a, "poss_test": tot_r1, "obs_ctrl": tot_c, "poss_ctrl": tot_r2}

    syn_strata, syn_sum = build_strata("syn", ("stop",), ("syn", "mis"))
    syn_cmh = exact_cmh_3stratum(syn_strata)

    mis_stop_strata, mis_stop_sum = build_strata("mis", ("stop",), ("syn", "mis"))
    mis_stop_cmh = exact_cmh_3stratum(mis_stop_strata)

    mis_mis_strata, mis_mis_sum = build_strata("mis", ("mis",), ("syn",))
    mis_mis_cmh = exact_cmh_3stratum(mis_mis_strata)

    return {
        "f0_syn_stop_vs_nonstop": {**syn_sum, **syn_cmh},
        "f0_mis_stop_vs_nonstop": {**mis_stop_sum, **mis_stop_cmh},
        "f0_mis_mis_vs_syn": {**mis_mis_sum, **mis_mis_cmh},
    }
