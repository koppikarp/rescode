"""
Exact O(L) Transfer-Matrix Synonymous Stop-Null, Forward-Backward Conditioned
Shadowing Theorem, O(L) MDL-Kadane Segmentation, and 5-Frame Alignment Profiler.

Uses the compiled C++17 shared library (`_fast/_rescode_fast.so`) via ctypes
when available, with an exact pure-NumPy fallback.
"""
from __future__ import annotations

import ctypes
import math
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
    n_states = np.ones(n_cod, dtype=np.int32)
    syn_codons = np.zeros((n_cod, 6), dtype=np.int32)
    syn_probs = np.zeros((n_cod, 6), dtype=np.float64)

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
            # Fixed state (fallback to AAA with dummy 0-stop risk if -1, though callers should pass clean codons)
            n_states[t] = 1
            syn_codons[t, 0] = c if 0 <= c < 64 else 0
            syn_probs[t, 0] = 1.0
        else:
            aa = code.aa_by_idx[c]
            ns, arr_i, arr_p = aa_table[aa]
            n_states[t] = ns
            syn_codons[t, :ns] = arr_i
            syn_probs[t, :ns] = arr_p

    return n_states, syn_codons, syn_probs


def _logsumexp_log2(log2_vals: np.ndarray) -> float:
    valid = log2_vals[log2_vals > -5e8]
    if len(valid) == 0:
        return -1e9
    m = float(np.max(valid))
    s = float(np.sum(np.exp2(valid - m)))
    return m + math.log2(s)


def exact_expected_stops(
    n_states: np.ndarray,
    syn_codons: np.ndarray,
    syn_probs: np.ndarray,
    frame_label: str,
    code: GeneticCode = STD_CODE,
) -> float:
    """Exact closed-form O(L) E_0[S_f | a_0, q_hat]."""
    fr_id = FRAME_TO_ID[frame_label]
    ps = code.pair_stop[fr_id]
    n_cod = len(n_states)
    if n_cod == 0:
        return 0.0
    exp_s = 0.0
    for t in range(n_cod - 1):
        nst = int(n_states[t])
        nsn = int(n_states[t + 1])
        c1 = syn_codons[t, :nst]
        p1 = syn_probs[t, :nst]
        c2 = syn_codons[t + 1, :nsn]
        p2 = syn_probs[t + 1, :nsn]
        mat = ps[np.ix_(c1, c2)]
        exp_s += float((p1[:, None] * p2[None, :] * mat).sum())
    if frame_label == "-0":
        nsl = int(n_states[n_cod - 1])
        cl = syn_codons[n_cod - 1, :nsl]
        pl = syn_probs[n_cod - 1, :nsl]
        exp_s += float((pl * code.single_stop_m0[cl]).sum())
    return exp_s


def _py_tm_zero_stop_log2p(
    n_states: np.ndarray,
    syn_codons: np.ndarray,
    syn_probs: np.ndarray,
    pair_stop: np.ndarray,
    single_m0: np.ndarray,
    is_m0: bool,
) -> Tuple[float, np.ndarray]:
    n_cod = len(n_states)
    step_bits = np.zeros(n_cod, dtype=np.float64)
    if n_cod == 0:
        return 0.0, step_bits
    ns0 = int(n_states[0])
    alpha = syn_probs[0, :ns0].copy()
    if n_cod == 1 and is_m0:
        alpha *= (1.0 - single_m0[syn_codons[0, :ns0]])
    z0 = float(alpha.sum())
    if z0 <= 0.0:
        step_bits[:] = 1e6
        return -1e9, step_bits
    step_bits[0] = -math.log2(z0)
    alpha /= z0
    log2p = math.log2(z0)

    for t in range(n_cod - 1):
        nst = int(n_states[t])
        nsn = int(n_states[t + 1])
        c1 = syn_codons[t, :nst]
        c2 = syn_codons[t + 1, :nsn]
        p2 = syn_probs[t + 1, :nsn]
        allowed = 1.0 - pair_stop[np.ix_(c1, c2)]
        nxt = (alpha @ allowed) * p2
        if is_m0 and (t + 1 == n_cod - 1):
            nxt *= (1.0 - single_m0[c2])
        z = float(nxt.sum())
        if z <= 0.0:
            step_bits[t + 1] = 1e6
            return -1e9, step_bits
        bits = -math.log2(z)
        step_bits[t + 1] = bits
        log2p -= bits
        alpha = nxt / z
    return log2p, step_bits


def _py_tm_stop_tail_log2_pmf(
    n_states: np.ndarray,
    max_k: int,
    syn_codons: np.ndarray,
    syn_probs: np.ndarray,
    pair_stop: np.ndarray,
    single_m0: np.ndarray,
    is_m0: bool,
) -> np.ndarray:
    n_cod = len(n_states)
    K = max_k + 1
    cur = np.zeros((K, 6), dtype=np.float64)
    ns0 = int(n_states[0])
    cur[0, :ns0] = syn_probs[0, :ns0]
    acc_scale = 0.0

    for t in range(n_cod - 1):
        nxt = np.zeros((K, 6), dtype=np.float64)
        nst = int(n_states[t])
        nsn = int(n_states[t + 1])
        c1 = syn_codons[t, :nst]
        c2 = syn_codons[t + 1, :nsn]
        p2 = syn_probs[t + 1, :nsn]
        st = pair_stop[np.ix_(c1, c2)]
        no_st = (1.0 - st) * p2[None, :]
        has_st = st * p2[None, :]
        nxt[:, :nsn] += cur[:, :nst] @ no_st
        if K > 1:
            nxt[1:, :nsn] += cur[:-1, :nst] @ has_st
        maxv = float(nxt.max())
        if maxv > 0.0 and (maxv < 1e-100 or maxv > 1e100):
            nxt /= maxv
            acc_scale += math.log2(maxv)
        cur = nxt

    if is_m0:
        nxt = np.zeros((K, 6), dtype=np.float64)
        nsl = int(n_states[n_cod - 1])
        cl = syn_codons[n_cod - 1, :nsl]
        st_l = single_m0[cl]
        for jl in range(nsl):
            if st_l[jl] == 0:
                nxt[:, jl] = cur[:, jl]
            elif K > 1:
                nxt[1:, jl] = cur[:-1, jl]
        cur = nxt

    out = np.full(K, -1e9, dtype=np.float64)
    nsl = int(n_states[n_cod - 1])
    for k in range(K):
        s = float(cur[k, :nsl].sum())
        if s > 0.0:
            out[k] = math.log2(s) + acc_scale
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
) -> float:
    n_cod = len(n_states)
    K = target_k + 1
    alpha = np.zeros((n_cod, K, 6), dtype=np.float64)
    beta = np.zeros((n_cod, K, 6), dtype=np.float64)

    ns0 = int(n_states[0])
    alpha[0, 0, :ns0] = syn_probs[0, :ns0]
    for t in range(n_cod - 1):
        nst = int(n_states[t])
        nsn = int(n_states[t + 1])
        c1 = syn_codons[t, :nst]
        c2 = syn_codons[t + 1, :nsn]
        p2 = syn_probs[t + 1, :nsn]
        st = pair_stop_f[np.ix_(c1, c2)]
        alpha[t + 1, :, :nsn] += alpha[t, :, :nst] @ ((1.0 - st) * p2[None, :])
        if K > 1:
            alpha[t + 1, 1:, :nsn] += alpha[t, :-1, :nst] @ (st * p2[None, :])
        s = float(alpha[t + 1].sum())
        if s <= 0.0:
            return -1.0
        alpha[t + 1] /= s

    nsl = int(n_states[n_cod - 1])
    cl = syn_codons[n_cod - 1, :nsl]
    for jl in range(nsl):
        st_l = int(single_m0_f[cl[jl]]) if is_m0_f else 0
        k_req = target_k - st_l
        if 0 <= k_req < K:
            beta[n_cod - 1, k_req, jl] = 1.0

    for t in range(n_cod - 2, -1, -1):
        nst = int(n_states[t])
        nsn = int(n_states[t + 1])
        c1 = syn_codons[t, :nst]
        c2 = syn_codons[t + 1, :nsn]
        p2 = syn_probs[t + 1, :nsn]
        st = pair_stop_f[np.ix_(c1, c2)]
        no_st = (1.0 - st) * p2[None, :]
        has_st = st * p2[None, :]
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
        st_f = pair_stop_f[np.ix_(c1, c2)]
        st_fp = pair_stop_fp[np.ix_(c1, c2)]
        edge_mass = np.zeros((nst, nsn), dtype=np.float64)
        for k in range(K):
            a_k = alpha[t, k, :nst]
            b_same = beta[t + 1, k, :nsn]
            edge_mass += np.outer(a_k, b_same) * ((1 - st_f) * p2[None, :])
            if k + 1 < K:
                b_nxt = beta[t + 1, k + 1, :nsn]
                edge_mass += np.outer(a_k, b_nxt) * (st_f * p2[None, :])
        norm = float(edge_mass.sum())
        if norm <= 0.0:
            return -1.0
        expected_fp += float((edge_mass * st_fp).sum()) / norm

    if is_m0_fp:
        marg = (alpha[n_cod - 1, :, :nsl] * beta[n_cod - 1, :, :nsl]).sum(axis=0)
        norm = float(marg.sum())
        if norm <= 0.0:
            return -1.0
        expected_fp += float((marg * single_m0_fp[cl]).sum()) / norm

    return expected_fp


def exact_stop_null(
    codons: np.ndarray,
    codon_probs: np.ndarray,
    frame_label: str,
    obs_stops: int = 0,
    code: GeneticCode = STD_CODE,
    use_cpp: bool = True,
) -> Dict[str, object]:
    """
    Compute exact O(L) transfer-matrix synonymous stop-null statistics for frame_label:
      - expected_stops: E_0[S_f]
      - log2_p_zero: log2 P_0(S_f = 0)
      - log2_p_tail: log2 P_0(S_f <= obs_stops)
      - p_tail: P_0(S_f <= obs_stops) (clipped to [0, 1])
      - surprise_bits: -log2 P_0(S_f <= obs_stops)
      - per_codon_bits: exact per-codon zero-stop surprise b_stop(t) summing to -log2_p_zero
    """
    n_states, syn_codons, syn_probs = build_synonymous_chain(codons, codon_probs, code)
    fr_id = FRAME_TO_ID[frame_label]
    pair_stop = np.ascontiguousarray(code.pair_stop[fr_id], dtype=np.uint8)
    single_m0 = np.ascontiguousarray(code.single_stop_m0, dtype=np.uint8)
    is_m0 = frame_label == "-0"

    n_cod = len(codons)
    exp_s = exact_expected_stops(n_states, syn_codons, syn_probs, frame_label, code)

    lib = _load_cpp_lib() if use_cpp else None
    step_bits = np.zeros(n_cod, dtype=np.float64)

    if lib is not None:
        n_states_c = np.ascontiguousarray(n_states, dtype=np.int32)
        syn_codons_c = np.ascontiguousarray(syn_codons, dtype=np.int32)
        syn_probs_c = np.ascontiguousarray(syn_probs, dtype=np.float64)
        log2_p_zero = float(
            lib.tm_zero_stop_log2p(
                ctypes.c_int32(n_cod),
                n_states_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                syn_codons_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                syn_probs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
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
            lib.tm_stop_tail_log2_pmf(
                ctypes.c_int32(n_cod),
                ctypes.c_int32(obs_stops),
                n_states_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                syn_codons_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                syn_probs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                pair_stop.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                single_m0.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.c_int32(1 if is_m0 else 0),
                pmf_log2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            log2_p_tail = _logsumexp_log2(pmf_log2)
    else:
        log2_p_zero, step_bits = _py_tm_zero_stop_log2p(
            n_states, syn_codons, syn_probs, pair_stop, single_m0, is_m0
        )
        if obs_stops <= 0:
            log2_p_tail = log2_p_zero
        else:
            pmf_log2 = _py_tm_stop_tail_log2_pmf(
                n_states, obs_stops, syn_codons, syn_probs, pair_stop, single_m0, is_m0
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


def exact_conditioned_shadow(
    codons: np.ndarray,
    codon_probs: np.ndarray,
    primary_frame: str,
    secondary_frame: str,
    target_k: int = 0,
    code: GeneticCode = STD_CODE,
    use_cpp: bool = True,
) -> float:
    """
    Exact Conditioned Shadowing Theorem:
    Compute E_0[S_{secondary_frame} | S_{primary_frame} = target_k, a_0, q_hat].
    """
    n_states, syn_codons, syn_probs = build_synonymous_chain(codons, codon_probs, code)
    f1 = FRAME_TO_ID[primary_frame]
    f2 = FRAME_TO_ID[secondary_frame]
    ps1 = np.ascontiguousarray(code.pair_stop[f1], dtype=np.uint8)
    ps2 = np.ascontiguousarray(code.pair_stop[f2], dtype=np.uint8)
    sm0 = np.ascontiguousarray(code.single_stop_m0, dtype=np.uint8)
    is_m0_1 = primary_frame == "-0"
    is_m0_2 = secondary_frame == "-0"

    lib = _load_cpp_lib() if use_cpp else None
    if lib is not None:
        n_states_c = np.ascontiguousarray(n_states, dtype=np.int32)
        syn_codons_c = np.ascontiguousarray(syn_codons, dtype=np.int32)
        syn_probs_c = np.ascontiguousarray(syn_probs, dtype=np.float64)
        return float(
            lib.tm_conditioned_shadow_expectation(
                ctypes.c_int32(len(codons)),
                ctypes.c_int32(target_k),
                n_states_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                syn_codons_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                syn_probs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ps1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                sm0.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.c_int32(1 if is_m0_1 else 0),
                ps2.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                sm0.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.c_int32(1 if is_m0_2 else 0),
            )
        )
    return _py_tm_conditioned_shadow(
        n_states, target_k, syn_codons, syn_probs, ps1, sm0, is_m0_1, ps2, sm0, is_m0_2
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
    if n_cod < min_len:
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
