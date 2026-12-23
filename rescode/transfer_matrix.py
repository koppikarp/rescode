"""
Exact O(L) Transfer-Matrix Synonymous Stop-Null, Forward-Backward Conditioned
Shadowing Theorem, O(L) MDL-Kadane Segmentation, and 5-Frame Alignment Profiler.

Uses the compiled C++17 shared library (`_fast/_rescode_fast.so`) via ctypes
when available, with an exact pure-NumPy fallback.
"""
from __future__ import annotations

import ctypes
import math
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from rescode.genetics import (
    ALT_FRAMES,
    CODONS,
    FRAME_TO_ID,
    GeneticCode,
    STD_CODE,
    encode_codons,
)

_LIB_PATH = Path(__file__).resolve().parent / "_fast" / "_rescode_fast.so"
_LIB = None


def _load_cpp_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    if not _LIB_PATH.exists():
        return None
    lib = ctypes.CDLL(str(_LIB_PATH))
    if not hasattr(lib, "ctmc_rerooted_cond_loglik_unif") or not hasattr(lib, "tm_tilted_log2_z_di_ms"):
        warnings.warn(
            "Compiled rescode/_fast/_rescode_fast.so is out of date and lacks current symbols; "
            "recompile with `clang++ -O3 -std=c++17 -shared -fPIC rescode/_fast/rescode_fast.cpp "
            "-o rescode/_fast/_rescode_fast.so`. Falling back to pure-Python kernels.",
            RuntimeWarning,
            stacklevel=2,
        )
        return None

    lib.tm_zero_stop_log2p.argtypes = [
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.tm_zero_stop_log2p.restype = ctypes.c_double

    lib.tm_stop_tail_log2_pmf.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.tm_stop_tail_log2_pmf.restype = None

    lib.tm_conditioned_shadow_expectation.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int32,
    ]
    lib.tm_conditioned_shadow_expectation.restype = ctypes.c_double

    lib.profile_alignment_5frame.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.profile_alignment_5frame.restype = None

    lib.kadane_mdl_segments.argtypes = [
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.kadane_mdl_segments.restype = ctypes.c_int32

    lib.tm_zero_stop_log2p_di.argtypes = [
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.tm_zero_stop_log2p_di.restype = ctypes.c_double

    lib.tm_stop_tail_log2_pmf_di.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.tm_stop_tail_log2_pmf_di.restype = None

    lib.tm_expected_stops_di.argtypes = [
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int32,
    ]
    lib.tm_expected_stops_di.restype = ctypes.c_double

    lib.tm_conditioned_shadow_expectation_di.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int32,
    ]
    lib.tm_conditioned_shadow_expectation_di.restype = ctypes.c_double

    lib.ctmc_sym_eigh.argtypes = [
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.ctmc_sym_eigh.restype = None

    lib.ctmc_batch_eigh.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.ctmc_batch_eigh.restype = None

    lib.tm_zero_stop_log2p_di_ms.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.tm_zero_stop_log2p_di_ms.restype = ctypes.c_double

    lib.tm_stop_tail_log2_pmf_di_ms.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.tm_stop_tail_log2_pmf_di_ms.restype = None

    lib.tm_expected_stops_di_ms.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int32,
    ]
    lib.tm_expected_stops_di_ms.restype = ctypes.c_double

    lib.tm_tilted_log2_z_di_ms.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int32,
        ctypes.c_double,
    ]
    lib.tm_tilted_log2_z_di_ms.restype = ctypes.c_double

    lib.tm_conditioned_shadow_expectation_di_ms.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int32,
    ]
    lib.tm_conditioned_shadow_expectation_di_ms.restype = ctypes.c_double

    lib.ctmc_rerooted_cond_loglik.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.ctmc_rerooted_cond_loglik.restype = None

    lib.ctmc_rerooted_cond_loglik_unif.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.ctmc_rerooted_cond_loglik_unif.restype = None

    _LIB = lib
    return _LIB


def compute_flanking_codon_probs(
    flanking_codons: Sequence[int] | np.ndarray,
    code: GeneticCode = STD_CODE,
    pseudocount: float = 0.0,
) -> np.ndarray:
    """
    Estimate synonymous codon probabilities q_hat(c | AA(c)) from flanking codons.
    Returns float64 array of length 64 normalized within each amino acid family.
    If an amino acid is unseen in flanking_codons, falls back to uniform synonymous usage.
    """
    counts = np.full(64, float(pseudocount), dtype=np.float64)
    for c in flanking_codons:
        ci = int(c)
        if 0 <= ci < 64 and not code.stop_mask[ci]:
            counts[ci] += 1.0

    probs = np.zeros(64, dtype=np.float64)
    for aa, idxs in code.aa_to_codons.items():
        if aa == "*":
            continue
        sub = np.array([counts[i] for i in idxs], dtype=np.float64)
        tot = float(sub.sum())
        if tot <= 0.0:
            val = 1.0 / len(idxs)
            for i in idxs:
                probs[i] = val
        else:
            for i, v in zip(idxs, sub / tot):
                probs[i] = float(v)
    return probs


def build_synonymous_chain(
    codons: np.ndarray,
    codon_probs: np.ndarray,
    code: GeneticCode = STD_CODE,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Construct the variable-state Markov chain arrays for exact transfer-matrix DP:
      n_states[N], syn_codons[N, 6], syn_probs[N, 6].
    Non-standard / ambiguous (-1) or internal stop codons keep a single fixed state
    with probability 1.0 (or their actual codon if stop).
    """
    n_cod = len(codons)
    max_states = max(
        6,
        max((len(idxs) for aa, idxs in code.aa_to_codons.items() if aa != "*"), default=6),
    )
    n_states = np.ones(n_cod, dtype=np.int32)
    syn_codons = np.full((n_cod, max_states), -1, dtype=np.int32)
    syn_probs = np.zeros((n_cod, max_states), dtype=np.float64)

    # Precompute lookup per AA int
    aa_table = {}
    for aa, idxs in code.aa_to_codons.items():
        arr_i = np.array(idxs, dtype=np.int32)
        arr_p = np.array([codon_probs[i] for i in idxs], dtype=np.float64)
        s = float(arr_p.sum())
        if s <= 0.0:
            arr_p[:] = 1.0 / len(idxs)
        else:
            arr_p /= s
        aa_table[aa] = (len(idxs), arr_i, arr_p)

    for t in range(n_cod):
        c = int(codons[t])
        if c < 0 or c >= 64 or code.stop_mask[c]:
            # Preserve -1 gap/ambiguous sentinel so gaps break adjacent-codon pairing cleanly
            n_states[t] = 1
            syn_codons[t, 0] = c if 0 <= c < 64 else -1
            syn_probs[t, 0] = 1.0
        else:
            aa = code.aa_by_idx[c]
            ns, arr_i, arr_p = aa_table[aa]
            n_states[t] = ns
            syn_codons[t, :ns] = arr_i
            syn_probs[t, :ns] = arr_p

    return n_states, syn_codons, syn_probs


def compute_dinuc_potentials(
    codons: np.ndarray,
    mask: Optional[np.ndarray] = None,
    bg_dinuc: Optional[np.ndarray] = None,
    shrink_n: float = 60.0,
) -> np.ndarray:
    """
    Compute empirical cross-codon boundary dinucleotide odds ratios
      omega(b3, b1) = f(b3, b1) / (f(b3) * f(b1))
    from valid coding codon boundaries (b3 of c_t, b1 of c_{t+1}).
    Returns length-16 float64 array normalized to mean 1.0 (bounds [0.15, 4.0]).
    """
    n_cod = len(codons)
    if bg_dinuc is None:
        bg = np.ones(16, dtype=np.float64)
    else:
        bg = np.asarray(bg_dinuc, dtype=np.float64).reshape(16).copy()

    pair_cnt = np.zeros((4, 4), dtype=np.float64)
    b3_cnt = np.zeros(4, dtype=np.float64)
    b1_cnt = np.zeros(4, dtype=np.float64)
    tot = 0.0

    for t in range(n_cod - 1):
        if mask is not None and not (mask[t] and mask[t + 1]):
            continue
        c1 = int(codons[t])
        c2 = int(codons[t + 1])
        if 0 <= c1 < 64 and 0 <= c2 < 64:
            u = c1 & 3
            v = c2 >> 4
            pair_cnt[u, v] += 1.0
            b3_cnt[u] += 1.0
            b1_cnt[v] += 1.0
            tot += 1.0

    if tot < 8.0:
        out = np.clip(bg, 0.15, 4.0)
        return out / float(np.mean(out))

    p_b3 = (b3_cnt + 0.5) / (tot + 2.0)
    p_b1 = (b1_cnt + 0.5) / (tot + 2.0)
    p_pair = (pair_cnt + 0.25) / (tot + 4.0)
    raw_odds = p_pair / (p_b3[:, None] * p_b1[None, :])
    raw_flat = raw_odds.reshape(16)

    w_emp = tot / (tot + float(shrink_n))
    out = w_emp * raw_flat + (1.0 - w_emp) * bg
    out = np.clip(out, 0.15, 4.0)
    out /= float(np.mean(out))
    return out


def build_local_gc3_synonymous_chain(
    codons: np.ndarray,
    flanking_probs: np.ndarray,
    exon_bounds: Optional[Sequence[Tuple[int, int, str]]] = None,
    window: int = 45,
    shrink_n: float = 25.0,
    code: GeneticCode = STD_CODE,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Construct a position-specific synonymous chain tilting flanking_probs toward
    local exon/window GC3 composition:
      g_hat(t) = (n_gc3_loc + shrink_n * g_flank) / (n_tot_loc + shrink_n)
    eliminating Exon-1 CpG-island and clade-local GC3 inflation inside the null.
    """
    n_cod = len(codons)
    n_states, syn_codons, syn_probs = build_synonymous_chain(codons, flanking_probs, code)
    if n_cod == 0:
        return n_states, syn_codons, syn_probs

    # Baseline expected GC3 from flanking_probs weighted over observed sense codons
    gc_num = 0.0
    gc_den = 0.0
    for c in codons:
        ci = int(c)
        if 0 <= ci < 64 and not code.stop_mask[ci]:
            aa = code.aa_by_idx[ci]
            idxs = code.aa_to_codons[aa]
            if len(idxs) > 1:
                p_gc = sum(float(flanking_probs[i]) for i in idxs if (i & 3) in (1, 2))
                gc_num += p_gc
                gc_den += 1.0
    g_flank = min(max(gc_num / max(gc_den, 1.0), 0.06), 0.94)
    flank_odds = g_flank / (1.0 - g_flank)

    # Determine exon codon ranges if provided (exon_bounds: [(nt_s, nt_e, coord), ...])
    exon_ranges: List[Tuple[int, int]] = []
    if exon_bounds:
        for bs_nt, be_nt, _ in exon_bounds:
            cs_e = max(0, bs_nt // 3)
            ce_e = min(n_cod, (be_nt + 2) // 3)
            if ce_e > cs_e:
                exon_ranges.append((cs_e, ce_e))

    is_deg = np.zeros(n_cod, dtype=bool)
    is_gc3 = np.zeros(n_cod, dtype=np.float64)
    for t in range(n_cod):
        ci = int(codons[t])
        if 0 <= ci < 64 and not code.stop_mask[ci] and int(n_states[t]) > 1:
            is_deg[t] = True
            if (ci & 3) in (1, 2):
                is_gc3[t] = 1.0

    # Prefix sums for O(L) local GC3 windows bounded within exon if present
    pref_deg = np.zeros(n_cod + 1, dtype=np.float64)
    pref_gc = np.zeros(n_cod + 1, dtype=np.float64)
    pref_deg[1:] = np.cumsum(is_deg.astype(np.float64))
    pref_gc[1:] = np.cumsum(is_gc3)

    ex_lo = np.zeros(n_cod, dtype=np.int32)
    ex_hi = np.full(n_cod, n_cod, dtype=np.int32)
    if exon_ranges:
        for cs_e, ce_e in exon_ranges:
            ex_lo[cs_e:ce_e] = cs_e
            ex_hi[cs_e:ce_e] = ce_e

    is_gc3_cod = np.array([(i & 3) in (1, 2) for i in range(64)], dtype=bool)
    for t in range(n_cod):
        ns = int(n_states[t])
        if ns <= 1:
            continue
        lo = max(int(ex_lo[t]), t - window)
        hi = min(int(ex_hi[t]), t + window + 1)
        n_loc = float(pref_deg[hi] - pref_deg[lo])
        if n_loc <= 0.0:
            continue
        k_loc = float(pref_gc[hi] - pref_gc[lo])
        g_hat = (k_loc + shrink_n * g_flank) / (n_loc + shrink_n)
        g_hat = min(max(g_hat, 0.06), 0.94)
        tilt = (g_hat / (1.0 - g_hat)) / flank_odds
        if abs(tilt - 1.0) < 1e-4:
            continue
        for j in range(ns):
            if is_gc3_cod[int(syn_codons[t, j])]:
                syn_probs[t, j] *= tilt
        s = float(syn_probs[t, :ns].sum())
        if s > 0.0:
            syn_probs[t, :ns] /= s

    return n_states, syn_codons, syn_probs


def _logsumexp_log2(log2_vals: np.ndarray) -> float:
    valid = log2_vals[log2_vals > -5e8]
    if len(valid) == 0:
        return -1e9
    m = float(np.max(valid))
    s = float(np.sum(np.exp2(valid - m)))
    return m + math.log2(s)


def _dinuc_mat_from_vec(dinuc_w: Optional[np.ndarray]) -> np.ndarray:
    """Return 64x64 cross-codon dinucleotide coupling matrix M[c1, c2] = omega(b3(c1), b1(c2))."""
    if dinuc_w is None:
        return np.ones((64, 64), dtype=np.float64)
    dw = np.asarray(dinuc_w, dtype=np.float64).reshape(4, 4)
    c_idx = np.arange(64, dtype=np.int32)
    b3 = c_idx & 3
    b1 = c_idx >> 4
    return dw[np.ix_(b3, b1)]


def _safe_dinuc_submat(d_mat: np.ndarray, c1: np.ndarray, c2: np.ndarray) -> np.ndarray:
    """Safely look up d_mat[c1, c2], returning 1.0 wherever c1 < 0 or c2 < 0 (gap sentinel)."""
    v1 = (c1 >= 0) & (c1 < 64)
    v2 = (c2 >= 0) & (c2 < 64)
    if np.all(v1) and np.all(v2):
        return d_mat[np.ix_(c1, c2)]
    out = np.ones((len(c1), len(c2)), dtype=np.float64)
    if np.any(v1) and np.any(v2):
        out[np.ix_(v1, v2)] = d_mat[np.ix_(c1[v1], c2[v2])]
    return out


def _safe_pair_stop_submat(pair_stop: np.ndarray, c1: np.ndarray, c2: np.ndarray) -> np.ndarray:
    """Safely look up pair_stop[c1, c2], returning 0 wherever c1 < 0 or c2 < 0 (gap sentinel)."""
    v1 = (c1 >= 0) & (c1 < 64)
    v2 = (c2 >= 0) & (c2 < 64)
    if np.all(v1) and np.all(v2):
        return pair_stop[np.ix_(c1, c2)]
    out = np.zeros((len(c1), len(c2)), dtype=pair_stop.dtype)
    if np.any(v1) and np.any(v2):
        out[np.ix_(v1, v2)] = pair_stop[np.ix_(c1[v1], c2[v2])]
    return out


def _safe_single_stop_vec(single_m0: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Safely look up single_m0[c], returning 0 wherever c < 0 (gap sentinel)."""
    v = (c >= 0) & (c < 64)
    if np.all(v):
        return single_m0[c]
    out = np.zeros(len(c), dtype=single_m0.dtype)
    if np.any(v):
        out[v] = single_m0[c[v]]
    return out


def _validate_syn_chain(
    n_cod: int,
    n_states: np.ndarray,
    syn_codons: np.ndarray,
    syn_probs: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    n_states_c = np.ascontiguousarray(n_states, dtype=np.int32)
    syn_codons_c = np.ascontiguousarray(syn_codons, dtype=np.int32)
    syn_probs_c = np.ascontiguousarray(syn_probs, dtype=np.float64)
    if syn_codons_c.ndim != 2 or syn_probs_c.ndim != 2:
        raise ValueError("syn_codons and syn_probs must be 2D arrays of shape (n_cod, max_states)")
    if len(n_states_c) < n_cod or syn_codons_c.shape[0] < n_cod or syn_probs_c.shape[0] < n_cod:
        raise ValueError(
            f"syn_chain length mismatch: n_cod={n_cod}, len(n_states)={len(n_states_c)}, "
            f"syn_codons.shape={syn_codons_c.shape}"
        )
    if syn_codons_c.shape[1] != syn_probs_c.shape[1] or syn_codons_c.shape[1] <= 0:
        raise ValueError(f"Incompatible syn_chain widths: {syn_codons_c.shape} vs {syn_probs_c.shape}")
    max_states = int(syn_codons_c.shape[1])
    if n_cod > 0 and int(np.max(n_states_c[:n_cod])) > max_states:
        raise ValueError(f"n_states exceeds syn_codons width ({max_states})")
    return n_states_c, syn_codons_c, syn_probs_c, max_states


def exact_expected_stops(
    n_states: np.ndarray,
    syn_codons: np.ndarray,
    syn_probs: np.ndarray,
    frame_label: str,
    code: GeneticCode = STD_CODE,
    dinuc_w: Optional[np.ndarray] = None,
    use_cpp: bool = True,
) -> float:
    """Exact O(L) E_{Gamma_0^di}[S_f | a_0, q_hat, dinuc_w]."""
    fr_id = FRAME_TO_ID[frame_label]
    ps = np.ascontiguousarray(code.pair_stop[fr_id], dtype=np.uint8)
    sm0 = np.ascontiguousarray(code.single_stop_m0, dtype=np.uint8)
    is_m0 = frame_label == "-0"
    n_cod = len(n_states)
    if n_cod == 0:
        return 0.0
    n_states_c, syn_codons_c, syn_probs_c, max_states = _validate_syn_chain(
        n_cod, n_states, syn_codons, syn_probs
    )

    if dinuc_w is None:
        exp_s = 0.0
        for t in range(n_cod - 1):
            nst = int(n_states_c[t])
            nsn = int(n_states_c[t + 1])
            c1 = syn_codons_c[t, :nst]
            p1 = syn_probs_c[t, :nst]
            c2 = syn_codons_c[t + 1, :nsn]
            p2 = syn_probs_c[t + 1, :nsn]
            mat = _safe_pair_stop_submat(ps, c1, c2)
            exp_s += float((p1[:, None] * p2[None, :] * mat).sum())
        if is_m0:
            nsl = int(n_states_c[n_cod - 1])
            cl = syn_codons_c[n_cod - 1, :nsl]
            pl = syn_probs_c[n_cod - 1, :nsl]
            exp_s += float((pl * _safe_single_stop_vec(sm0, cl)).sum())
        return exp_s

    lib = _load_cpp_lib() if use_cpp else None
    dw_c = np.ascontiguousarray(dinuc_w, dtype=np.float64).reshape(16)
    if lib is not None:
        return float(
            lib.tm_expected_stops_di_ms(
                ctypes.c_int32(n_cod),
                ctypes.c_int32(max_states),
                n_states_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                syn_codons_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                syn_probs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                dw_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ps.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                sm0.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.c_int32(1 if is_m0 else 0),
            )
        )
    return _py_tm_expected_stops_di(n_states_c, syn_codons_c, syn_probs_c, ps, sm0, is_m0, dw_c)


def _py_tm_expected_stops_di(
    n_states: np.ndarray,
    syn_codons: np.ndarray,
    syn_probs: np.ndarray,
    pair_stop: np.ndarray,
    single_m0: np.ndarray,
    is_m0: bool,
    dinuc_w: Optional[np.ndarray],
) -> float:
    n_cod = len(n_states)
    if n_cod == 0:
        return 0.0
    max_states = int(syn_codons.shape[1])
    d_mat = _dinuc_mat_from_vec(dinuc_w)
    alpha = np.zeros((n_cod, max_states), dtype=np.float64)
    beta = np.zeros((n_cod, max_states), dtype=np.float64)
    ns0 = int(n_states[0])
    alpha[0, :ns0] = syn_probs[0, :ns0]
    s0 = float(alpha[0, :ns0].sum())
    if s0 <= 0.0:
        return 0.0
    alpha[0, :ns0] /= s0
    for t in range(n_cod - 1):
        nst, nsn = int(n_states[t]), int(n_states[t + 1])
        c1, c2 = syn_codons[t, :nst], syn_codons[t + 1, :nsn]
        p2 = syn_probs[t + 1, :nsn]
        nxt = (alpha[t, :nst] @ _safe_dinuc_submat(d_mat, c1, c2)) * p2
        sv = float(nxt.sum())
        if sv <= 0.0:
            return 0.0
        alpha[t + 1, :nsn] = nxt / sv
    nsl = int(n_states[n_cod - 1])
    beta[n_cod - 1, :nsl] = 1.0
    for t in range(n_cod - 2, -1, -1):
        nst, nsn = int(n_states[t]), int(n_states[t + 1])
        c1, c2 = syn_codons[t, :nst], syn_codons[t + 1, :nsn]
        p2 = syn_probs[t + 1, :nsn]
        cur = _safe_dinuc_submat(d_mat, c1, c2) @ (p2 * beta[t + 1, :nsn])
        sv = float(cur.sum())
        if sv <= 0.0:
            return 0.0
        beta[t, :nst] = cur / sv
    exp_s = 0.0
    for t in range(n_cod - 1):
        nst, nsn = int(n_states[t]), int(n_states[t + 1])
        c1, c2 = syn_codons[t, :nst], syn_codons[t + 1, :nsn]
        p2 = syn_probs[t + 1, :nsn]
        edge = np.outer(alpha[t, :nst], p2 * beta[t + 1, :nsn]) * _safe_dinuc_submat(d_mat, c1, c2)
        norm = float(edge.sum())
        if norm > 0.0:
            exp_s += float((edge * _safe_pair_stop_submat(pair_stop, c1, c2)).sum()) / norm
    if is_m0:
        cl = syn_codons[n_cod - 1, :nsl]
        exp_s += float((alpha[n_cod - 1, :nsl] * _safe_single_stop_vec(single_m0, cl)).sum())
    return exp_s


def _py_tm_tilted_log2_z_di(
    n_states: np.ndarray,
    syn_codons: np.ndarray,
    syn_probs: np.ndarray,
    pair_stop: np.ndarray,
    single_m0: np.ndarray,
    is_m0: bool,
    beta: float,
    dinuc_w: Optional[np.ndarray] = None,
) -> float:
    """Exact O(L) Python fallback for log2(Z_f(beta) / Z_0) matching tm_tilted_log2_z_di_ms."""
    n_cod = len(n_states)
    if n_cod == 0:
        return 0.0
    d_mat = _dinuc_mat_from_vec(dinuc_w)
    w_stop = math.exp(-beta)

    def _eval_z(stop_fac: float) -> float:
        ns0 = int(n_states[0])
        a = syn_probs[0, :ns0].copy()
        if n_cod == 1 and is_m0:
            st0 = _safe_single_stop_vec(single_m0, syn_codons[0, :ns0])
            a *= np.where(st0 > 0, stop_fac, 1.0)
        mx = float(a.max()) if ns0 > 0 else 0.0
        if mx <= 0.0:
            return -1e9
        a /= mx
        log2_scale = math.log2(mx)
        for t in range(n_cod - 1):
            nst, nsn = int(n_states[t]), int(n_states[t + 1])
            c1, c2 = syn_codons[t, :nst], syn_codons[t + 1, :nsn]
            p2 = syn_probs[t + 1, :nsn]
            dm = _safe_dinuc_submat(d_mat, c1, c2)
            st = _safe_pair_stop_submat(pair_stop, c1, c2)
            sf = np.where(st > 0, stop_fac, 1.0)
            nxt = (a @ (dm * sf)) * p2
            if is_m0 and (t + 1 == n_cod - 1):
                st_l = _safe_single_stop_vec(single_m0, c2)
                nxt *= np.where(st_l > 0, stop_fac, 1.0)
            mx = float(nxt.max()) if nsn > 0 else 0.0
            if mx <= 0.0:
                return -1e9
            a = nxt / mx
            log2_scale += math.log2(mx)
        tot = float(a.sum())
        if tot <= 0.0:
            return -1e9
        return log2_scale + math.log2(tot)

    lz_b = _eval_z(w_stop)
    lz_0 = _eval_z(1.0)
    if lz_b <= -5e8 or lz_0 <= -5e8:
        return -1e9
    return lz_b - lz_0


def _py_tm_zero_stop_log2p(
    n_states: np.ndarray,
    syn_codons: np.ndarray,
    syn_probs: np.ndarray,
    pair_stop: np.ndarray,
    single_m0: np.ndarray,
    is_m0: bool,
    dinuc_w: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray]:
    n_cod = len(n_states)
    step_bits = np.zeros(n_cod, dtype=np.float64)
    if n_cod == 0:
        return 0.0, step_bits
    d_mat = _dinuc_mat_from_vec(dinuc_w)
    ns0 = int(n_states[0])
    a_u = syn_probs[0, :ns0].copy()
    a_z = a_u.copy()
    if n_cod == 1 and is_m0:
        a_z *= (1.0 - _safe_single_stop_vec(single_m0, syn_codons[0, :ns0]))
    zu0 = float(a_u.sum())
    zz0 = float(a_z.sum())
    if zu0 <= 0.0 or zz0 <= 0.0:
        step_bits[:] = 1e6
        return -1e9, step_bits
    b0 = math.log2(zu0) - math.log2(zz0)
    step_bits[0] = b0
    a_u /= zu0
    a_z /= zz0
    log2p = -b0

    for t in range(n_cod - 1):
        nst = int(n_states[t])
        nsn = int(n_states[t + 1])
        c1 = syn_codons[t, :nst]
        c2 = syn_codons[t + 1, :nsn]
        p2 = syn_probs[t + 1, :nsn]
        dm = _safe_dinuc_submat(d_mat, c1, c2)
        nxt_u = (a_u @ dm) * p2
        allowed = (1.0 - _safe_pair_stop_submat(pair_stop, c1, c2)) * dm
        nxt_z = (a_z @ allowed) * p2
        if is_m0 and (t + 1 == n_cod - 1):
            nxt_z *= (1.0 - _safe_single_stop_vec(single_m0, c2))
        zu = float(nxt_u.sum())
        zz = float(nxt_z.sum())
        if zu <= 0.0 or zz <= 0.0:
            step_bits[t + 1] = 1e6
            return -1e9, step_bits
        bits = math.log2(zu) - math.log2(zz)
        step_bits[t + 1] = bits
        log2p -= bits
        a_u = nxt_u / zu
        a_z = nxt_z / zz
    return log2p, step_bits


def _py_tm_stop_tail_log2_pmf(
    n_states: np.ndarray,
    max_k: int,
    syn_codons: np.ndarray,
    syn_probs: np.ndarray,
    pair_stop: np.ndarray,
    single_m0: np.ndarray,
    is_m0: bool,
    dinuc_w: Optional[np.ndarray] = None,
) -> np.ndarray:
    n_cod = len(n_states)
    K = max_k + 1
    if n_cod == 0:
        out = np.full(K, -1e9, dtype=np.float64)
        out[0] = 0.0
        return out
    max_states = int(syn_codons.shape[1])
    d_mat = _dinuc_mat_from_vec(dinuc_w)
    cur = np.zeros((K, max_states), dtype=np.float64)
    ns0 = int(n_states[0])
    cur[0, :ns0] = syn_probs[0, :ns0]
    u_cur = syn_probs[0, :ns0].copy()
    acc_scale = 0.0
    acc_u = 0.0

    for t in range(n_cod - 1):
        nxt = np.zeros((K, max_states), dtype=np.float64)
        nst = int(n_states[t])
        nsn = int(n_states[t + 1])
        c1 = syn_codons[t, :nst]
        c2 = syn_codons[t + 1, :nsn]
        p2 = syn_probs[t + 1, :nsn]
        dm = _safe_dinuc_submat(d_mat, c1, c2) * p2[None, :]
        st = _safe_pair_stop_submat(pair_stop, c1, c2)
        no_st = (1.0 - st) * dm
        has_st = st * dm
        nxt[:, :nsn] += cur[:, :nst] @ no_st
        if K > 1:
            nxt[1:, :nsn] += cur[:-1, :nst] @ has_st
        maxv = float(nxt.max())
        if maxv > 0.0 and (maxv < 1e-100 or maxv > 1e100):
            nxt /= maxv
            acc_scale += math.log2(maxv)
        cur = nxt

        u_nxt = u_cur @ dm
        su = float(u_nxt.sum())
        if su > 0.0:
            acc_u += math.log2(su)
            u_cur = u_nxt / su
        else:
            u_cur = np.zeros(nsn, dtype=np.float64)

    if is_m0:
        nxt = np.zeros((K, max_states), dtype=np.float64)
        nsl = int(n_states[n_cod - 1])
        cl = syn_codons[n_cod - 1, :nsl]
        st_l = _safe_single_stop_vec(single_m0, cl)
        for jl in range(nsl):
            if st_l[jl] == 0:
                nxt[:, jl] = cur[:, jl]
            elif K > 1:
                nxt[1:, jl] = cur[:-1, jl]
        cur = nxt

    sum_u_end = float(u_cur.sum())
    log2_z0 = (math.log2(sum_u_end) + acc_u) if sum_u_end > 0.0 else 0.0

    out = np.full(K, -1e9, dtype=np.float64)
    nsl = int(n_states[n_cod - 1])
    for k in range(K):
        s = float(cur[k, :nsl].sum())
        if s > 0.0:
            out[k] = math.log2(s) + acc_scale - log2_z0
    return out


def _py_tm_conditioned_shadow(
    n_states: np.ndarray,
    target_k: int,
    syn_codons: np.ndarray,
    syn_probs: np.ndarray,
    pair_stop_f: np.ndarray,
    single_m0_f: np.ndarray,
    is_m0_f: bool,
    pair_stop_fp: np.ndarray,
    single_m0_fp: np.ndarray,
    is_m0_fp: bool,
    dinuc_w: Optional[np.ndarray] = None,
) -> float:
    n_cod = len(n_states)
    if n_cod == 0 or target_k < 0:
        return -1.0
    K = target_k + 1
    max_states = int(syn_codons.shape[1])
    d_mat = _dinuc_mat_from_vec(dinuc_w)
    alpha = np.zeros((n_cod, K, max_states), dtype=np.float64)
    beta = np.zeros((n_cod, K, max_states), dtype=np.float64)

    ns0 = int(n_states[0])
    alpha[0, 0, :ns0] = syn_probs[0, :ns0]
    for t in range(n_cod - 1):
        nst = int(n_states[t])
        nsn = int(n_states[t + 1])
        c1 = syn_codons[t, :nst]
        c2 = syn_codons[t + 1, :nsn]
        p2 = syn_probs[t + 1, :nsn]
        dm = _safe_dinuc_submat(d_mat, c1, c2) * p2[None, :]
        st = _safe_pair_stop_submat(pair_stop_f, c1, c2)
        alpha[t + 1, :, :nsn] += alpha[t, :, :nst] @ ((1.0 - st) * dm)
        if K > 1:
            alpha[t + 1, 1:, :nsn] += alpha[t, :-1, :nst] @ (st * dm)
        s = float(alpha[t + 1].sum())
        if s <= 0.0:
            return -1.0
        alpha[t + 1] /= s

    nsl = int(n_states[n_cod - 1])
    cl = syn_codons[n_cod - 1, :nsl]
    st_l_vec = _safe_single_stop_vec(single_m0_f, cl) if is_m0_f else np.zeros(nsl, dtype=np.uint8)
    for jl in range(nsl):
        k_req = target_k - int(st_l_vec[jl])
        if 0 <= k_req < K:
            beta[n_cod - 1, k_req, jl] = 1.0

    for t in range(n_cod - 2, -1, -1):
        nst = int(n_states[t])
        nsn = int(n_states[t + 1])
        c1 = syn_codons[t, :nst]
        c2 = syn_codons[t + 1, :nsn]
        p2 = syn_probs[t + 1, :nsn]
        dm = _safe_dinuc_submat(d_mat, c1, c2) * p2[None, :]
        st = _safe_pair_stop_submat(pair_stop_f, c1, c2)
        no_st = (1.0 - st) * dm
        has_st = st * dm
        beta[t, :, :nst] += beta[t + 1, :, :nsn] @ no_st.T
        if K > 1:
            beta[t, :-1, :nst] += beta[t + 1, 1:, :nsn] @ has_st.T
        s = float(beta[t].sum())
        if s <= 0.0:
            return -1.0
        beta[t] /= s

    expected_fp = 0.0
    for t in range(n_cod - 1):
        nst = int(n_states[t])
        nsn = int(n_states[t + 1])
        c1 = syn_codons[t, :nst]
        c2 = syn_codons[t + 1, :nsn]
        p2 = syn_probs[t + 1, :nsn]
        dm = _safe_dinuc_submat(d_mat, c1, c2) * p2[None, :]
        st_f = _safe_pair_stop_submat(pair_stop_f, c1, c2)
        st_fp = _safe_pair_stop_submat(pair_stop_fp, c1, c2)
        edge_mass = np.zeros((nst, nsn), dtype=np.float64)
        for k in range(K):
            a_k = alpha[t, k, :nst]
            b_same = beta[t + 1, k, :nsn]
            edge_mass += np.outer(a_k, b_same) * ((1 - st_f) * dm)
            if k + 1 < K:
                b_nxt = beta[t + 1, k + 1, :nsn]
                edge_mass += np.outer(a_k, b_nxt) * (st_f * dm)
        norm = float(edge_mass.sum())
        if norm <= 0.0:
            return -1.0
        expected_fp += float((edge_mass * st_fp).sum()) / norm

    if is_m0_fp:
        marg = (alpha[n_cod - 1, :, :nsl] * beta[n_cod - 1, :, :nsl]).sum(axis=0)
        norm = float(marg.sum())
        if norm <= 0.0:
            return -1.0
        expected_fp += float((marg * _safe_single_stop_vec(single_m0_fp, cl)).sum()) / norm

    return expected_fp


def exact_stop_null(
    codons: np.ndarray,
    codon_probs: np.ndarray,
    frame_label: str,
    obs_stops: int = 0,
    code: GeneticCode = STD_CODE,
    use_cpp: bool = True,
    dinuc_w: Optional[np.ndarray] = None,
    syn_chain: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
) -> Dict[str, object]:
    """
    Compute exact O(L) transfer-matrix synonymous stop-null statistics for frame_label
    under local synonymous probabilities and optional cross-boundary dinucleotide coupling:
      - expected_stops: E[S_f]
      - log2_p_zero: log2 P(S_f = 0)
      - log2_p_tail: log2 P(S_f <= obs_stops)
      - p_tail: P(S_f <= obs_stops) (clipped to [0, 1])
      - surprise_bits: -log2 P(S_f <= obs_stops)
      - per_codon_bits: exact per-codon zero-stop surprise summing to -log2_p_zero
    """
    if syn_chain is None:
        n_states, syn_codons, syn_probs = build_synonymous_chain(codons, codon_probs, code)
    else:
        n_states, syn_codons, syn_probs = syn_chain
    fr_id = FRAME_TO_ID[frame_label]
    pair_stop = np.ascontiguousarray(code.pair_stop[fr_id], dtype=np.uint8)
    single_m0 = np.ascontiguousarray(code.single_stop_m0, dtype=np.uint8)
    is_m0 = frame_label == "-0"

    n_cod = len(codons)
    n_states_c, syn_codons_c, syn_probs_c, max_states = _validate_syn_chain(
        n_cod, n_states, syn_codons, syn_probs
    )
    dw_c = None if dinuc_w is None else np.ascontiguousarray(dinuc_w, dtype=np.float64).reshape(16)
    exp_s = exact_expected_stops(
        n_states_c, syn_codons_c, syn_probs_c, frame_label, code=code, dinuc_w=dw_c, use_cpp=use_cpp
    )

    lib = _load_cpp_lib() if use_cpp else None
    step_bits = np.zeros(n_cod, dtype=np.float64)

    if lib is not None:
        dw_ptr = (
            dw_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            if dw_c is not None
            else ctypes.POINTER(ctypes.c_double)()
        )
        log2_p_zero = float(
            lib.tm_zero_stop_log2p_di_ms(
                ctypes.c_int32(n_cod),
                ctypes.c_int32(max_states),
                n_states_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                syn_codons_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                syn_probs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                dw_ptr,
                pair_stop.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                single_m0.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.c_int32(1 if is_m0 else 0),
                step_bits.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
        )
        if obs_stops <= 0:
            log2_p_tail = log2_p_zero
        else:
            pmf_log2 = np.zeros(obs_stops + 1, dtype=np.float64)
            lib.tm_stop_tail_log2_pmf_di_ms(
                ctypes.c_int32(n_cod),
                ctypes.c_int32(obs_stops),
                ctypes.c_int32(max_states),
                n_states_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                syn_codons_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                syn_probs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                dw_ptr,
                pair_stop.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                single_m0.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.c_int32(1 if is_m0 else 0),
                pmf_log2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            log2_p_tail = _logsumexp_log2(pmf_log2)
    else:
        log2_p_zero, step_bits = _py_tm_zero_stop_log2p(
            n_states_c, syn_codons_c, syn_probs_c, pair_stop, single_m0, is_m0, dinuc_w=dw_c
        )
        if obs_stops <= 0:
            log2_p_tail = log2_p_zero
        else:
            pmf_log2 = _py_tm_stop_tail_log2_pmf(
                n_states_c, obs_stops, syn_codons_c, syn_probs_c, pair_stop, single_m0, is_m0, dinuc_w=dw_c
            )
            log2_p_tail = _logsumexp_log2(pmf_log2)

    log2_p_tail = min(0.0, log2_p_tail)
    p_tail = min(1.0, math.exp(log2_p_tail * math.log(2.0))) if log2_p_tail > -1020.0 else 0.0
    surprise_bits = max(0.0, -log2_p_tail) if log2_p_tail > -5e8 else 1e9

    return {
        "frame": frame_label,
        "obs_stops": int(obs_stops),
        "expected_stops": float(exp_s),
        "log2_p_zero": float(log2_p_zero),
        "log2_p_tail": float(log2_p_tail),
        "log10_p_tail": float(log2_p_tail * math.log10(2.0)),
        "p_tail": float(p_tail),
        "surprise_bits": float(surprise_bits),
        "per_codon_bits": step_bits,
    }


def exact_static_stop_llr(
    codons: np.ndarray,
    codon_probs: np.ndarray,
    frame_label: str,
    obs_stops: int = 0,
    code: GeneticCode = STD_CODE,
    use_cpp: bool = True,
    dinuc_w: Optional[np.ndarray] = None,
    syn_chain: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
) -> Dict[str, float]:
    """
    Exact static Boltzmann MRF stop-suppression log2-likelihood ratio on reference sequence x_ref:
      ell_MRF(x_ref; f) = max_{beta >= 0} [ -beta * s_obs / ln(2) - log2(Z_f(beta) / Z_0) ],
    where Z_f(beta)/Z_0 = sum_k P(S_f = k) * exp(-beta * k).
    Zero double-counting when combined with rerooted conditional CTMC P(X_{-ref} | x_ref).
    """
    from scipy import optimize

    if syn_chain is None:
        n_states, syn_codons, syn_probs = build_synonymous_chain(codons, codon_probs, code)
    else:
        n_states, syn_codons, syn_probs = syn_chain
    fr_id = FRAME_TO_ID[frame_label]
    pair_stop = np.ascontiguousarray(code.pair_stop[fr_id], dtype=np.uint8)
    single_m0 = np.ascontiguousarray(code.single_stop_m0, dtype=np.uint8)
    is_m0 = frame_label == "-0"
    dw_c = None if dinuc_w is None else np.ascontiguousarray(dinuc_w, dtype=np.float64).reshape(16)
    n_cod = len(codons)
    n_states_c, syn_codons_c, syn_probs_c, max_states = _validate_syn_chain(
        n_cod, n_states, syn_codons, syn_probs
    )
    exp_s = exact_expected_stops(
        n_states_c, syn_codons_c, syn_probs_c, frame_label, code=code, dinuc_w=dw_c, use_cpp=use_cpp
    )

    if obs_stops >= exp_s:
        return {"llr_mrf_bits": 0.0, "beta_hat": 0.0, "expected_stops": float(exp_s)}

    if obs_stops <= 0:
        res0 = exact_stop_null(
            codons, codon_probs, frame_label, obs_stops=0, code=code, use_cpp=use_cpp,
            dinuc_w=dw_c, syn_chain=(n_states_c, syn_codons_c, syn_probs_c),
        )
        llr = max(0.0, -float(res0["log2_p_zero"])) if res0["log2_p_zero"] > -5e8 else 0.0
        return {"llr_mrf_bits": llr, "beta_hat": 20.0, "expected_stops": float(exp_s)}

    # Exact O(L) tilted transfer-matrix solver: never underflows for any L or beta >= 0
    lib = _load_cpp_lib() if use_cpp else None
    dw_ptr = (
        dw_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        if dw_c is not None
        else ctypes.POINTER(ctypes.c_double)()
    )
    ln2 = math.log(2.0)

    def neg_llr_bits(beta: float) -> float:
        if lib is not None:
            log2_z_ratio = float(
                lib.tm_tilted_log2_z_di_ms(
                    ctypes.c_int32(n_cod),
                    ctypes.c_int32(max_states),
                    n_states_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    syn_codons_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    syn_probs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    dw_ptr,
                    pair_stop.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    single_m0.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    ctypes.c_int32(1 if is_m0 else 0),
                    ctypes.c_double(float(beta)),
                )
            )
        else:
            log2_z_ratio = _py_tm_tilted_log2_z_di(
                n_states_c, syn_codons_c, syn_probs_c, pair_stop, single_m0, is_m0, float(beta), dinuc_w=dw_c
            )
        if log2_z_ratio <= -5e8:
            return 1e9
        return (float(beta) * float(obs_stops)) / ln2 + log2_z_ratio

    # Expand bracket dynamically for strictly convex g(beta) with no artificial beta <= 12 cap
    lo, hi = 0.0, 2.0
    v_prev = neg_llr_bits(0.0)
    v_hi = neg_llr_bits(hi)
    while v_hi < v_prev and hi < 256.0:
        lo = hi * 0.25 if hi > 2.0 else 0.0
        v_prev = v_hi
        hi *= 2.0
        v_hi = neg_llr_bits(hi)

    opt = optimize.minimize_scalar(
        neg_llr_bits, bounds=(lo, hi), method="bounded", options={"xatol": 1e-9}
    )
    llr = max(0.0, -float(opt.fun))
    return {"llr_mrf_bits": llr, "beta_hat": float(opt.x), "expected_stops": float(exp_s)}


def exact_conditioned_shadow(
    codons: np.ndarray,
    codon_probs: np.ndarray,
    primary_frame: str,
    secondary_frame: str,
    target_k: int = 0,
    code: GeneticCode = STD_CODE,
    use_cpp: bool = True,
    dinuc_w: Optional[np.ndarray] = None,
    syn_chain: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
) -> float:
    """
    Exact Conditioned Shadowing Theorem:
    Compute E_{Gamma_0^di}[S_{secondary_frame} | S_{primary_frame} = target_k, a_0, q_hat, dinuc_w].
    """
    if syn_chain is None:
        n_states, syn_codons, syn_probs = build_synonymous_chain(codons, codon_probs, code)
    else:
        n_states, syn_codons, syn_probs = syn_chain
    f1 = FRAME_TO_ID[primary_frame]
    f2 = FRAME_TO_ID[secondary_frame]
    ps1 = np.ascontiguousarray(code.pair_stop[f1], dtype=np.uint8)
    ps2 = np.ascontiguousarray(code.pair_stop[f2], dtype=np.uint8)
    sm0 = np.ascontiguousarray(code.single_stop_m0, dtype=np.uint8)
    is_m0_1 = primary_frame == "-0"
    is_m0_2 = secondary_frame == "-0"
    dw_c = None if dinuc_w is None else np.ascontiguousarray(dinuc_w, dtype=np.float64).reshape(16)

    n_cod = len(codons)
    n_states_c, syn_codons_c, syn_probs_c, max_states = _validate_syn_chain(
        n_cod, n_states, syn_codons, syn_probs
    )
    lib = _load_cpp_lib() if use_cpp else None
    if lib is not None:
        dw_ptr = (
            dw_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            if dw_c is not None
            else ctypes.POINTER(ctypes.c_double)()
        )
        return float(
            lib.tm_conditioned_shadow_expectation_di_ms(
                ctypes.c_int32(n_cod),
                ctypes.c_int32(target_k),
                ctypes.c_int32(max_states),
                n_states_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                syn_codons_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                syn_probs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                dw_ptr,
                ps1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                sm0.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.c_int32(1 if is_m0_1 else 0),
                ps2.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                sm0.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.c_int32(1 if is_m0_2 else 0),
            )
        )
    return _py_tm_conditioned_shadow(
        n_states_c, target_k, syn_codons_c, syn_probs_c, ps1, sm0, is_m0_1, ps2, sm0, is_m0_2, dinuc_w=dw_c
    )


def kadane_mdl_segments(
    scores: np.ndarray,
    min_len: int = 35,
    init_penalty: float = 8.0,
    max_segs: int = 4,
    use_cpp: bool = True,
) -> List[Tuple[int, int, float]]:
    """Exact O(L) constrained-length MDL-Kadane optimal segment extraction."""
    n_cod = len(scores)
    if n_cod <= 0 or min_len <= 0 or max_segs <= 0 or n_cod < min_len:
        return []
    scores_c = np.ascontiguousarray(scores, dtype=np.float64)
    lib = _load_cpp_lib() if use_cpp else None
    if lib is not None:
        starts = np.zeros(max_segs, dtype=np.int32)
        ends = np.zeros(max_segs, dtype=np.int32)
        gains = np.zeros(max_segs, dtype=np.float64)
        cnt = int(
            lib.kadane_mdl_segments(
                ctypes.c_int32(n_cod),
                scores_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.c_int32(min_len),
                ctypes.c_double(init_penalty),
                ctypes.c_int32(max_segs),
                starts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ends.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                gains.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
        )
        return [(int(starts[i]), int(ends[i]), float(gains[i])) for i in range(cnt)]

    # Pure Python fallback (identical prefix-sum Kadane)
    masked = np.zeros(n_cod, dtype=bool)
    out = []
    for _ in range(max_segs):
        best_sum = 0.0
        best_s = -1
        best_e = -1
        t = 0
        while t < n_cod:
            if masked[t]:
                t += 1
                continue
            r0 = t
            while t < n_cod and not masked[t]:
                t += 1
            rlen = t - r0
            if rlen < min_len:
                continue
            pref = np.zeros(rlen + 1, dtype=np.float64)
            pref[1:] = np.cumsum(scores_c[r0:t])
            min_p = 0.0
            min_i = 0
            for e in range(min_len, rlen + 1):
                sc = e - min_len
                if pref[sc] < min_p:
                    min_p = float(pref[sc])
                    min_i = sc
                val = float(pref[e]) - min_p
                if val > best_sum:
                    best_sum = val
                    best_s = r0 + min_i
                    best_e = r0 + e
        if best_s < 0 or best_sum <= init_penalty:
            break
        out.append((best_s, best_e, best_sum - init_penalty))
        masked[best_s:best_e] = True
    return out


def profile_alignment_5frame(
    seq_codons: np.ndarray,
    sp_weights: np.ndarray,
    code: GeneticCode = STD_CODE,
    use_cpp: bool = True,
) -> Dict[str, np.ndarray]:
    """
    Fast 5-frame codon profiler over a species x codons int32 alignment matrix (row 0 = ref).
    Returns weighted NSR-4D matches/totals, all-4D matches/totals, and weighted stop rates/covs.
    """
    n_sp, n_cod = seq_codons.shape
    w_obs_4d = np.zeros((5, n_cod), dtype=np.float64)
    w_tot_4d = np.zeros((5, n_cod), dtype=np.float64)
    w_obs_all = np.zeros(n_cod, dtype=np.float64)
    w_tot_all = np.zeros(n_cod, dtype=np.float64)
    w_stop_rate = np.zeros((5, n_cod), dtype=np.float64)
    w_stop_cov = np.zeros((5, n_cod), dtype=np.float64)

    lib = _load_cpp_lib() if use_cpp else None
    if lib is not None:
        seq_c = np.ascontiguousarray(seq_codons, dtype=np.int32)
        w_c = np.ascontiguousarray(sp_weights, dtype=np.float64)
        ps_c = np.ascontiguousarray(code.pair_stop, dtype=np.uint8)
        sm0_c = np.ascontiguousarray(code.single_stop_m0, dtype=np.uint8)
        i4_c = np.ascontiguousarray(code.is_4d, dtype=np.uint8)
        n4_c = np.ascontiguousarray(code.nsr_4d, dtype=np.uint8)
        lib.profile_alignment_5frame(
            ctypes.c_int32(n_sp),
            ctypes.c_int32(n_cod),
            seq_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            w_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ps_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            sm0_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            i4_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            n4_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            w_obs_4d.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            w_tot_4d.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            w_obs_all.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            w_tot_all.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            w_stop_rate.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            w_stop_cov.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
    else:
        ref = seq_codons[0]
        for s in range(1, n_sp):
            w = float(sp_weights[s])
            if w <= 0.0:
                continue
            row = seq_codons[s]
            for t in range(n_cod):
                cr = int(ref[t])
                cs = int(row[t])
                if cr >= 0 and cs >= 0 and code.is_4d[cr] and (cr >> 2) == (cs >> 2):
                    m = (cr & 3) == (cs & 3)
                    w_tot_all[t] += w
                    if m:
                        w_obs_all[t] += w
                    if t + 1 < n_cod and ref[t + 1] >= 0 and row[t + 1] >= 0:
                        crn = int(ref[t + 1])
                        csn = int(row[t + 1])
                        for f in range(5):
                            if code.nsr_4d[f, cr, crn] and code.nsr_4d[f, cs, csn]:
                                w_tot_4d[f, t] += w
                                if m:
                                    w_obs_4d[f, t] += w
                if cs >= 0:
                    if t + 1 < n_cod and row[t + 1] >= 0:
                        csn = int(row[t + 1])
                        for f in range(5):
                            w_stop_cov[f, t] += w
                            if code.pair_stop[f, cs, csn]:
                                w_stop_rate[f, t] += w
                    else:
                        w_stop_cov[2, t] += w
                        if code.single_stop_m0[cs]:
                            w_stop_rate[2, t] += w

    return {
        "w_obs_4d": w_obs_4d,
        "w_tot_4d": w_tot_4d,
        "w_obs_all4d": w_obs_all,
        "w_tot_all4d": w_tot_all,
        "w_stop_rate": w_stop_rate,
        "w_stop_cov": w_stop_cov,
    }
