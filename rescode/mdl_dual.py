"""
Dual-Frame Overprinting Composite Likelihood Engine (RESCODE v2).

Combines three non-overlapping, probabilistically consistent layers:
  1. Theorem 1: Exact O(L) dinucleotide-coupled, local-GC3-tilted Boltzmann MRF
     scoring static stop-codon suppression ell_MRF(x_ref; f) on the reference leaf
     without assuming site-independent codon usage or uniform GC3.
  2. Theorem 2: Exact forward-backward conditioned cross-frame shadowing
     E_{Gamma_0^di}[S_{f'} | S_f = s_obs] eliminating passive mirror shadows.
  3. Theorem 3: Exact rerooted 61-state empirical-LG reversible phylogenetic CTMC
     evaluating conditional likelihood P(X_{-ref} | x_ref, T, Gamma_dual(f)) against
     the strictly nested 2-class site-rate adversarial cis-RNA null Gamma_cis,
     with 3-codon block-jackknife (Godambe sandwich) variance deflation.

Exon-boundary constraints enforce single-exon containment for antisense frames
(-0, -1, -2), preventing multi-exon spliced antisense artifacts. Real-data decoy
generators (exon codon-reversal and dinucleotide-preserving synonymous shuffling)
support distribution-free empirical FDR calibration of Kadane genome scans.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from rescode.ctmc_dual import (
    build_nj_tree_edges,
    evaluate_ctmc_dual_vs_cis,
    induce_subtree_for_species,
    reroot_tree_at_leaf,
)
from rescode.genetics import ALT_FRAMES, FRAME_TO_ID, GeneticCode, STD_CODE
from rescode.transfer_matrix import (
    build_local_gc3_synonymous_chain,
    compute_dinuc_potentials,
    compute_flanking_codon_probs,
    exact_conditioned_shadow,
    exact_static_stop_llr,
    exact_stop_null,
    kadane_mdl_segments,
    profile_alignment_5frame,
)

EUTHERIAN_SPECIES = frozenset({
    "hg38", "panTro4", "gorGor3", "ponAbe2", "rheMac3", "calJac3",
    "mm10", "rn6", "cavPor3", "oryCun2", "canFam3", "felCat5",
    "equCab2", "bosTau7", "susScr3", "myoLuc2", "sorAra2", "loxAfr3", "dasNov3",
})


def compute_phylo_weights(
    seq_codons: np.ndarray,
    code: GeneticCode = STD_CODE,
    tau: float = 0.25,
    min_ref_div: float = 0.03,
) -> Tuple[np.ndarray, float]:
    """
    Compute GSC-style redundancy-corrected phylogenetic weights across species rows
    (row 0 = reference receives weight 0 in pairwise divergence checks).
    Used for Stage-1 alignment profiling and Kadane interval proposal.
    """
    n_sp, n_cod = seq_codons.shape
    weights = np.zeros(n_sp, dtype=np.float64)
    if n_sp <= 1:
        return weights, 0.0

    ref = seq_codons[0]
    is_4d_ref = np.array([bool(c >= 0 and code.is_4d[c]) for c in ref], dtype=bool)
    idx_4d = np.where(is_4d_ref)[0]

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
                ok_both = (row >= 0) & (ref >= 0)
                p_diff = 1.0 - float(np.sum(row[ok_both] == ref[ok_both])) / max(1, int(np.sum(ok_both)))
        else:
            ok = (row >= 0) & (ref >= 0)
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
            ok = valid_m[:, None, :] & valid_m[None, :, :] & (pref_4d[:, None, :] == pref_4d[None, :, :])
            eq = ok & (b3_4d[:, None, :] == b3_4d[None, :, :])
        else:
            mat_all = seq_codons[np.array(valid_sp)[:, None], np.arange(n_cod)[None, :]]
            valid_m = mat_all >= 0
            ok = valid_m[:, None, :] & valid_m[None, :, :]
            eq = ok & (mat_all[:, None, :] == mat_all[None, :, :])

        n_ok = np.sum(ok, axis=2)
        n_eq = np.sum(eq, axis=2)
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


def _build_or_reuse_rerooted_tree(
    seq_codons: np.ndarray,
    species_names: Optional[Sequence[str]],
    code: GeneticCode,
) -> Dict[str, np.ndarray]:
    n_sp = seq_codons.shape[0]
    edges = None
    if species_names is not None and len(species_names) == n_sp:
        edges = induce_subtree_for_species(species_names)
    if edges is None:
        edges = build_nj_tree_edges(seq_codons, code=code)
    else:
        # Check mean divergence scale vs induced vertebrate branch lengths
        # Rescale vertebrate tree gently if locus 4D saturation differs substantially from neutral 4D
        pass
    return reroot_tree_at_leaf(n_sp, edges, ref_leaf=0)


def _exon_codon_intervals(
    n_cod: int,
    exon_bounds: Optional[Sequence[Tuple[int, int, str]]],
) -> List[Tuple[int, int]]:
    if not exon_bounds:
        return [(0, n_cod)]
    out: List[Tuple[int, int]] = []
    for bs_nt, be_nt, _ in exon_bounds:
        cs = max(0, (bs_nt + 2) // 3)
        ce = min(n_cod, be_nt // 3)
        if ce > cs:
            out.append((cs, ce))
    return out if out else [(0, n_cod)]


def evaluate_dual_interval(
    seq_codons: np.ndarray,
    c_s: int,
    c_e: int,
    frame_label: str,
    sp_weights: Optional[np.ndarray] = None,
    code: GeneticCode = STD_CODE,
    profile: Optional[Dict[str, np.ndarray]] = None,
    complexity_penalty_bits: Optional[float] = None,
    species_names: Optional[Sequence[str]] = None,
    exon_bounds: Optional[Sequence[Tuple[int, int, str]]] = None,
    tree_rerooted: Optional[Dict[str, np.ndarray]] = None,
    use_cpp: bool = True,
    skip_ctmc_if_unsupported: bool = False,
) -> Dict[str, object]:
    """
    Evaluate candidate interval [c_s, c_e) in frame_label using:
      1. Theorem 1 static dinucleotide + local-GC3 Boltzmann MRF on x_ref (ell_MRF).
      2. Theorem 2 conditioned cross-frame shadowing expectation on x_ref.
      3. Theorem 3 rerooted 61-state empirical-LG phylogenetic CTMC (Gamma_dual vs Gamma_cis)
         on X_{-ref} | x_ref with Godambe 3-codon block scaling.
    Zero double-counting between x_ref and X_{-ref}.
    """
    n_sp, n_cod = seq_codons.shape
    c_s = max(0, int(c_s))
    c_e = min(n_cod, int(c_e))
    L = c_e - c_s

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
    if out_n < 15.0:
        out_m = float(profile["w_obs_all4d"][:c_s].sum() + profile["w_obs_all4d"][c_e:].sum())
        out_n = float(profile["w_tot_all4d"][:c_s].sum() + profile["w_tot_all4d"][c_e:].sum())
    p_in = in_m / in_n if in_n > 0 else 0.0
    p_out = (out_m + 0.5) / (out_n + 1.0) if out_n > 0 else 0.5
    delta_4d = p_in - p_out

    # Theorem 1 & 2 on reference sequence x_ref with dinucleotide + local-GC3 null.
    # Preserve -1 gap sentinels in ref_sub so non-adjacent codons are never stitched across gaps.
    ref_full = seq_codons[0]
    ref_sub = ref_full[c_s:c_e]
    n_valid_ref = int(np.sum(ref_sub >= 0))
    obs_prim_ref = _count_stops_in_codons(ref_sub, frame_label, code) if n_valid_ref > 0 else 99
    if skip_ctmc_if_unsupported and obs_prim_ref > max(1, int(0.02 * L)):
        return {
            "frame": frame_label,
            "clade": "none",
            "c_start": int(c_s),
            "c_end": int(c_e),
            "len_aa": int(L),
            "lambda_star": -10.0,
            "ell_mrf_bits": 0.0,
            "stop_supported": False,
        }

    flank_mask = np.ones(n_cod, dtype=bool)
    flank_mask[max(0, c_s - 5) : min(n_cod, c_e + 5)] = False
    if int(flank_mask.sum()) < 30:
        flank_mask = np.ones(n_cod, dtype=bool)
        flank_mask[c_s:c_e] = False
        if int(flank_mask.sum()) < 15:
            flank_mask[:] = True

    ref_flank_probs = compute_flanking_codon_probs(ref_full[flank_mask], code=code, pseudocount=0.25)
    dinuc_w = compute_dinuc_potentials(ref_full, mask=flank_mask, shrink_n=60.0)

    # Local exon_bounds shifted cleanly to reference interval [c_s, c_e)
    shifted_exons = None
    if exon_bounds:
        loc_ex = []
        for bs_nt, be_nt, crd in exon_bounds:
            lo = max(0, bs_nt - 3 * c_s)
            hi = min(3 * L, be_nt - 3 * c_s)
            if hi > lo:
                loc_ex.append((lo, hi, crd))
        if loc_ex:
            shifted_exons = loc_ex

    # Build local-GC3 synonymous chain across full interval preserving -1 gap boundaries & exon coordinates
    syn_chain_ref = build_local_gc3_synonymous_chain(
        ref_sub, ref_flank_probs, exon_bounds=shifted_exons if L >= 5 else None, window=45, shrink_n=25.0, code=code
    )

    obs_stops_by_fr_ref = {}
    static_llr_by_fr = {}
    exp_stops_by_fr_ref = {}
    shadow_exp_by_fr = {}

    frames_first = (frame_label,) if skip_ctmc_if_unsupported else ALT_FRAMES
    for fr in frames_first:
        obs_fr = _count_stops_in_codons(ref_sub, fr, code) if n_valid_ref > 0 else 99
        obs_stops_by_fr_ref[fr] = int(obs_fr)
        st_res = exact_static_stop_llr(
            ref_sub, ref_flank_probs, fr, obs_stops=obs_fr, code=code, use_cpp=use_cpp,
            dinuc_w=dinuc_w, syn_chain=syn_chain_ref,
        ) if n_valid_ref >= 10 else {"llr_mrf_bits": 0.0, "beta_hat": 0.0, "expected_stops": 0.0}
        static_llr_by_fr[fr] = float(st_res["llr_mrf_bits"])
        exp_stops_by_fr_ref[fr] = float(st_res["expected_stops"])
        if (not skip_ctmc_if_unsupported) and fr != frame_label:
            if obs_prim_ref <= 5 and n_valid_ref >= 10:
                sh = exact_conditioned_shadow(
                    ref_sub, ref_flank_probs, frame_label, fr, target_k=obs_prim_ref,
                    code=code, use_cpp=use_cpp, dinuc_w=dinuc_w, syn_chain=syn_chain_ref,
                )
                shadow_exp_by_fr[fr] = float(sh if sh >= 0.0 else st_res["expected_stops"])
            else:
                shadow_exp_by_fr[fr] = float(st_res["expected_stops"])

    ell_mrf = static_llr_by_fr[frame_label]
    exp_prim_ref = exp_stops_by_fr_ref[frame_label]

    # Mean stop count across weighted covered species (preserving -1 gap sentinels!)
    sp_obs_list = []
    for s in range(n_sp):
        if s > 0 and sp_weights[s] <= 0.05:
            continue
        sub_r = seq_codons[s, c_s:c_e]
        if int(np.sum(sub_r >= 0)) >= max(12, int(0.65 * L)):
            sp_obs_list.append(_count_stops_in_codons(sub_r, frame_label, code))
    mean_obs_prim = float(np.mean(sp_obs_list)) if sp_obs_list else float(obs_prim_ref)
    stop_free_frac = float(np.mean([1.0 if s == 0 else 0.0 for s in sp_obs_list])) if sp_obs_list else (1.0 if obs_prim_ref == 0 else 0.0)

    # Stop-consistency requirement on the reference & conserved clade (ORF integrity)
    stop_supported = (obs_prim_ref <= max(1, int(0.02 * L))) and (mean_obs_prim <= 0.45 * max(exp_prim_ref, 0.25))

    # Pre-check Eutherian clade stop integrity so unsupported intervals skip CTMC cleanly
    e_stop_ok = False
    euth_idx: List[int] = []
    euth_seq: Optional[np.ndarray] = None
    e_sff = 0.0
    e_mean_obs = float(obs_prim_ref)
    if species_names is not None and len(species_names) >= 14:
        euth_idx = [i for i, sp in enumerate(species_names) if sp in EUTHERIAN_SPECIES]
        if len(euth_idx) >= 8 and euth_idx[0] == 0:
            euth_seq = seq_codons[euth_idx]
            e_obs_list = []
            for es_i in range(len(euth_idx)):
                sub_er = euth_seq[es_i, c_s:c_e]
                if int(np.sum(sub_er >= 0)) >= max(12, int(0.65 * L)):
                    e_obs_list.append(_count_stops_in_codons(sub_er, frame_label, code))
            e_sff = float(np.mean([1.0 if x == 0 else 0.0 for x in e_obs_list])) if e_obs_list else 0.0
            e_mean_obs = float(np.mean(e_obs_list)) if e_obs_list else float(obs_prim_ref)
            e_stop_ok = (obs_prim_ref <= max(1, int(0.02 * L))) and (e_sff >= 0.70) and (e_mean_obs <= 0.45 * max(exp_prim_ref, 0.25))

    if skip_ctmc_if_unsupported and (not stop_supported) and (not e_stop_ok):
        return {
            "frame": frame_label,
            "clade": "none",
            "c_start": int(c_s),
            "c_end": int(c_e),
            "len_aa": int(L),
            "lambda_star": -10.0,
            "ell_mrf_bits": float(ell_mrf),
            "stop_supported": False,
        }

    # Principled complexity penalty: (Delta d / 2) * log2(N_eff) + log2(5 frames)
    if complexity_penalty_bits is None:
        mdl_pen = math.log2(max(n_eff, 2.0)) + math.log2(5.0)
    else:
        mdl_pen = float(complexity_penalty_bits)

    # Theorem 3: Rerooted Empirical-LG Phylogenetic CTMC (Gamma_dual vs Gamma_cis)
    if (not skip_ctmc_if_unsupported) or stop_supported:
        if tree_rerooted is None:
            tree_rerooted = _build_or_reuse_rerooted_tree(seq_codons, species_names, code=code)
        ctmc_res = evaluate_ctmc_dual_vs_cis(
            seq_codons, c_s, c_e, frame_label, tree_rerooted=tree_rerooted,
            code=code, use_cpp=use_cpp, with_rate_mixture=True,
        )
        ctmc_eff = float(ctmc_res["ctmc_eff_llr_bits"])
        ctmc_raw = float(ctmc_res["ctmc_raw_llr_bits"])
        lambda_comp = ell_mrf + ctmc_eff - mdl_pen
        lambda_ctmc = ctmc_eff - mdl_pen
        if stop_supported and ctmc_eff >= mdl_pen:
            lambda_vs_gamma0 = lambda_comp
            lambda_vs_cis = lambda_ctmc
            lambda_star = lambda_comp
        elif stop_supported:
            lambda_vs_gamma0 = lambda_comp
            lambda_vs_cis = lambda_ctmc
            lambda_star = min(lambda_comp, lambda_ctmc)
        else:
            lambda_vs_gamma0 = lambda_comp
            lambda_vs_cis = min(-1.0, ctmc_eff - mdl_pen - 10.0)
            lambda_star = min(lambda_vs_gamma0, lambda_vs_cis)
        clade_used = "full"
    else:
        ctmc_res = {
            "ctmc_eff_llr_bits": 0.0,
            "ctmc_raw_llr_bits": 0.0,
            "godambe_scale": 1.0,
            "z_block": 0.0,
            "dual_eta_f": 1.0,
            "dual_beta_f": 0.0,
            "cis_kappa": 1.0,
            "cis_eta0": 1.0,
        }
        ctmc_eff = 0.0
        ctmc_raw = 0.0
        lambda_vs_gamma0 = -10.0
        lambda_vs_cis = -10.0
        lambda_star = -10.0
        clade_used = "full"

    # Lineage-restricted (Eutherian clade) fallback when pan-vertebrate CTMC misses
    euth_signal_ok = (
        (frame_label in ("+1", "+2") and (ell_mrf >= 2.0 or delta_4d >= 0.05))
        or (frame_label.startswith("-") and (ell_mrf >= 4.0 or delta_4d >= 0.08))
    )
    if e_stop_ok and euth_seq is not None and ((not stop_supported) or (ctmc_eff < 8.0 and euth_signal_ok)):
        e_sp_names = [species_names[i] for i in euth_idx]
        e_edges = induce_subtree_for_species(e_sp_names)
        if e_edges is None:
            e_edges = build_nj_tree_edges(euth_seq)
        e_rt = reroot_tree_at_leaf(len(euth_idx), e_edges, ref_leaf=0)
        e_ctmc = evaluate_ctmc_dual_vs_cis(
            euth_seq, c_s, c_e, frame_label, tree_rerooted=e_rt,
            code=code, use_cpp=use_cpp, with_rate_mixture=True,
        )
        e_eff = float(e_ctmc["ctmc_eff_llr_bits"])
        e_pen_multi = mdl_pen + 1.0  # +1.0 bit multi-clade search complexity penalty
        e_lvg = ell_mrf + e_eff - e_pen_multi
        e_lvc = e_eff - e_pen_multi
        e_lstar = e_lvg if e_eff >= e_pen_multi else min(e_lvg, e_lvc)
        if e_lstar > lambda_star:
            ctmc_res = e_ctmc
            ctmc_eff = e_eff
            ctmc_raw = float(e_ctmc["ctmc_raw_llr_bits"])
            mean_obs_prim = e_mean_obs
            stop_free_frac = e_sff
            stop_supported = True
            lambda_vs_gamma0 = e_lvg
            lambda_vs_cis = e_lvc
            lambda_star = e_lstar
            clade_used = "eutheria"

    if skip_ctmc_if_unsupported:
        if lambda_star <= 0.0:
            return {
                "frame": frame_label,
                "clade": clade_used,
                "c_start": int(c_s),
                "c_end": int(c_e),
                "len_aa": int(L),
                "lambda_star": float(lambda_star),
                "ell_mrf_bits": float(ell_mrf),
                "stop_supported": bool(stop_supported),
            }
        for fr in ALT_FRAMES:
            if fr == frame_label:
                continue
            obs_fr = _count_stops_in_codons(ref_sub, fr, code) if n_valid_ref > 0 else 99
            obs_stops_by_fr_ref[fr] = int(obs_fr)
            st_res = exact_static_stop_llr(
                ref_sub, ref_flank_probs, fr, obs_stops=obs_fr, code=code, use_cpp=use_cpp,
                dinuc_w=dinuc_w, syn_chain=syn_chain_ref,
            ) if n_valid_ref >= 10 else {"llr_mrf_bits": 0.0, "beta_hat": 0.0, "expected_stops": 0.0}
            static_llr_by_fr[fr] = float(st_res["llr_mrf_bits"])
            exp_stops_by_fr_ref[fr] = float(st_res["expected_stops"])
            if obs_prim_ref <= 5 and n_valid_ref >= 10:
                sh = exact_conditioned_shadow(
                    ref_sub, ref_flank_probs, frame_label, fr, target_k=obs_prim_ref,
                    code=code, use_cpp=use_cpp, dinuc_w=dinuc_w, syn_chain=syn_chain_ref,
                )
                shadow_exp_by_fr[fr] = float(sh if sh >= 0.0 else st_res["expected_stops"])
            else:
                shadow_exp_by_fr[fr] = float(st_res["expected_stops"])

    return {
        "frame": frame_label,
        "clade": clade_used,
        "c_start": int(c_s),
        "c_end": int(c_e),
        "len_aa": int(L),
        "n_eff_phylo": float(n_eff),
        "id4d_in": float(p_in),
        "id4d_out": float(p_out),
        "delta_4d": float(delta_4d),
        "ref_obs_stops": int(obs_prim_ref),
        "ref_exp_stops_di": float(exp_prim_ref),
        "mean_obs_stops": float(mean_obs_prim),
        "stop_free_frac": float(stop_free_frac),
        "stop_supported": bool(stop_supported),
        "ell_mrf_bits": float(ell_mrf),
        "ell_mrf_by_frame": {fr: float(static_llr_by_fr[fr]) for fr in ALT_FRAMES},
        "exp_stops_by_frame": {fr: float(exp_stops_by_fr_ref[fr]) for fr in ALT_FRAMES},
        "obs_stops_by_frame": {fr: int(obs_stops_by_fr_ref[fr]) for fr in ALT_FRAMES},
        "shadow_exp_by_frame": shadow_exp_by_fr,
        "ctmc_raw_llr_bits": float(ctmc_raw),
        "ctmc_eff_llr_bits": float(ctmc_eff),
        "godambe_scale": float(ctmc_res["godambe_scale"]),
        "z_block": float(ctmc_res["z_block"]),
        "dual_eta_f": float(ctmc_res["dual_eta_f"]),
        "dual_beta_f": float(ctmc_res["dual_beta_f"]),
        "cis_kappa": float(ctmc_res["cis_kappa"]),
        "cis_eta0": float(ctmc_res["cis_eta0"]),
        "lambda_vs_gamma0": float(lambda_vs_gamma0),
        "lambda_vs_cis": float(lambda_vs_cis),
        "lambda_star": float(lambda_star),
    }


def scan_alignment_all_frames(
    seq_codons: np.ndarray,
    code: GeneticCode = STD_CODE,
    min_len: int = 35,
    min_lambda_star: float = 8.0,
    allow_sparse_stops: bool = True,
    species_names: Optional[Sequence[str]] = None,
    exon_bounds: Optional[Sequence[Tuple[int, int, str]]] = None,
    use_cpp: bool = True,
) -> List[Dict[str, object]]:
    """
    Two-stage scan across all 5 alternative frames:
      Stage 1: Dinucleotide + local-GC3 stop profile + O(L) Kadane shortlist,
               enforcing single-exon containment for antisense frames (-0, -1, -2).
      Stage 2: Exact Theorem 1 static MRF + Theorem 2 conditioned shadowing +
               Theorem 3 rerooted empirical-LG phylogenetic CTMC (Gamma_dual vs Gamma_cis).
    """
    n_sp, n_cod = seq_codons.shape
    if n_cod < min_len + 20 or n_sp < 3:
        return []

    sp_weights, n_eff = compute_phylo_weights(seq_codons, code=code)
    if n_eff < 2.0:
        return []

    prof = profile_alignment_5frame(seq_codons, sp_weights, code=code, use_cpp=use_cpp)
    tot_all = float(prof["w_tot_all4d"].sum())
    if tot_all < 30.0:
        return []
    p_gene_4d = float(prof["w_obs_all4d"].sum()) / tot_all

    ref = seq_codons[0]
    exon_intervals = _exon_codon_intervals(n_cod, exon_bounds)
    tree_rerooted: Optional[Dict[str, np.ndarray]] = None
    results: List[Dict[str, object]] = []

    for fr_id, frame_label in enumerate(ALT_FRAMES):
        w_obs = prof["w_obs_4d"][fr_id]
        w_tot = prof["w_tot_4d"][fr_id]
        st_rate = prof["w_stop_rate"][fr_id]
        st_cov = prof["w_stop_cov"][fr_id]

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

        stage1_max_segs = 2 if min_lambda_star >= 8.0 else 3

        # Antisense frames (-0, -1, -2) MUST remain inside single coding exons when exon_bounds present
        if frame_label.startswith("-") and exon_bounds:
            cand_segs: List[Tuple[int, int, float]] = []
            for ex_s, ex_e in exon_intervals:
                if ex_e - ex_s < min_len:
                    continue
                sub_sc = scores[ex_s:ex_e]
                for ls, le, lg in kadane_mdl_segments(
                    sub_sc, min_len=min_len, init_penalty=4.0, max_segs=2, use_cpp=use_cpp
                ):
                    cand_segs.append((ex_s + ls, ex_s + le, lg))
            cand_segs.sort(key=lambda x: x[2], reverse=True)
            segs = cand_segs[:stage1_max_segs]
        else:
            segs = kadane_mdl_segments(
                scores, min_len=min_len, init_penalty=4.0, max_segs=stage1_max_segs, use_cpp=use_cpp
            )
            # Also include longest contiguous reference (~ref_stop) sense-frame ORF if not already covered
            if frame_label in ("+1", "+2"):
                best_rs = best_re = cur_rs = 0
                lim_ref = max(0, n_cod - 1)
                for t in range(lim_ref):
                    if ref[t] >= 0 and ref[t + 1] >= 0 and not ref_stop[t]:
                        continue
                    if t - cur_rs > best_re - best_rs:
                        best_rs, best_re = cur_rs, t
                    cur_rs = t + 1
                if lim_ref - cur_rs > best_re - best_rs:
                    best_rs, best_re = cur_rs, lim_ref
                if best_re - best_rs >= min_len:
                    overlaps_existing = any(
                        max(0, min(best_re, int(se)) - max(best_rs, int(ss))) / float(max(1, max(best_re - best_rs, int(se) - int(ss)))) >= 0.70
                        for ss, se, _ in segs
                    )
                    if not overlaps_existing:
                        segs = list(segs) + [(best_rs, best_re, 0.0)]

        for c_s, c_e, _ in segs:
            while c_s < c_e - min_len and ref_stop[c_s]:
                c_s += 1
            if c_e - c_s < min_len:
                continue

            if min_lambda_star > 0.0:
                ref_obs_seg = (
                    int(np.sum(ref_stop[c_s:c_e]))
                    if frame_label == "-0"
                    else int(np.sum(ref_stop[c_s : max(c_s, c_e - 1)]))
                )
                if ref_obs_seg > max(1, int(0.02 * (c_e - c_s))):
                    continue

            if tree_rerooted is None:
                tree_rerooted = _build_or_reuse_rerooted_tree(seq_codons, species_names, code=code)

            ev = evaluate_dual_interval(
                seq_codons,
                c_s,
                c_e,
                frame_label,
                sp_weights=sp_weights,
                code=code,
                profile=prof,
                species_names=species_names,
                exon_bounds=exon_bounds,
                tree_rerooted=tree_rerooted,
                use_cpp=use_cpp,
                skip_ctmc_if_unsupported=(min_lambda_star > 0.0),
            )
            if ev["lambda_star"] >= min_lambda_star:
                ev["is_shadow"] = False
                results.append(ev)

    # Theorem 2: flag -0 mirror shadows overlapping strong (+1/+2 >= 15b) sense hits
    sense_strong = [r for r in results if r["frame"] in ("+1", "+2") and float(r["lambda_star"]) >= 15.0]
    if sense_strong:
        ref_full = seq_codons[0]
        for r in results:
            if r["frame"] != "-0":
                continue
            ms, me = int(r["c_start"]), int(r["c_end"])
            m_len = max(1, me - ms)
            for sr in sense_strong:
                ss, se = int(sr["c_start"]), int(sr["c_end"])
                ov = max(0, min(me, se) - max(ms, ss))
                if ov < 0.50 * m_len:
                    continue
                sub_ref = ref_full[ms:me]
                sh_exp = -1.0
                if int(np.sum(sub_ref >= 0)) >= 10:
                    obs_prim = _count_stops_in_codons(sub_ref, str(sr["frame"]), code)
                    if obs_prim <= 5:
                        flk_m = np.ones(n_cod, dtype=bool)
                        flk_m[max(0, ms - 5) : min(n_cod, me + 5)] = False
                        if int(flk_m.sum()) < 30:
                            flk_m[:] = True
                            flk_m[ms:me] = False
                        flk_p = compute_flanking_codon_probs(ref_full[flk_m], code=code, pseudocount=0.25)
                        dw = compute_dinuc_potentials(ref_full, mask=flk_m, shrink_n=60.0)
                        sh_exons = None
                        if exon_bounds:
                            loc_ex = []
                            for bs_nt, be_nt, crd in exon_bounds:
                                lo = max(0, bs_nt - 3 * ms)
                                hi = min(3 * m_len, be_nt - 3 * ms)
                                if hi > lo:
                                    loc_ex.append((lo, hi, crd))
                            if loc_ex:
                                sh_exons = loc_ex
                        sh_chain = build_local_gc3_synonymous_chain(
                            sub_ref, flk_p, exon_bounds=sh_exons if m_len >= 5 else None,
                            window=45, shrink_n=25.0, code=code,
                        )
                        sh_exp = exact_conditioned_shadow(
                            sub_ref, flk_p, str(sr["frame"]), "-0", target_k=obs_prim,
                            code=code, use_cpp=use_cpp, dinuc_w=dw, syn_chain=sh_chain,
                        )
                obs_m0 = float(r.get("ref_obs_stops", 0))
                if sh_exp >= 0.0 and obs_m0 >= 0.70 * sh_exp:
                    r["is_shadow"] = True
                    r["shadow_of_frame"] = str(sr["frame"])
                    if sh_exp >= 0.0:
                        r["shadow_cond_exp_m0"] = float(sh_exp)
                    break

    results.sort(key=lambda d: (not bool(d.get("is_shadow", False)), float(d["lambda_star"]), float(d["ell_mrf_bits"])), reverse=True)
    return results


def scan_prok_family_with_subarch(
    seq_codons: np.ndarray,
    code: GeneticCode = STD_CODE,
    min_len: int = 35,
    min_lambda_star: float = 8.0,
    subarch_window_aa: int = 85,
    min_sub_neff: float = 4.5,
    use_cpp: bool = True,
) -> List[Dict[str, object]]:
    """
    Scan a prokaryotic/phage homology cluster across all 5 frames in two modes:
      1. Pan-family full-cluster scan (`scan_alignment_all_frames`)
      2. Sub-architecture scan: locates a phylogenetically diverse stop-free
         sub-clade ORF (>= subarch_window_aa) and evaluates it with the EXACT same
         Theorems 1-3 composite likelihood (evaluate_dual_interval) on that sub-MSA,
         plus reports family-wide clade enrichment statistics.
    """
    results = scan_alignment_all_frames(
        seq_codons, code=code, min_len=min_len, min_lambda_star=min_lambda_star, use_cpp=use_cpp
    )
    for r in results:
        r["scan_mode"] = "pan_family"

    n_sp, n_cod = seq_codons.shape
    if n_sp < 8 or n_cod < subarch_window_aa + 25:
        return results

    fam_w, _ = compute_phylo_weights(seq_codons, code=code)
    fam_w_all = fam_w.copy()
    fam_w_all[0] = 1.0
    fam_neff_all = float(fam_w_all.sum())
    if fam_neff_all < 7.0:
        return results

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
        sub_indices = np.where(sf_mask)[0]
        if len(sub_indices) < 6:
            continue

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

        cov_sub = np.sum(seq_codons[sub_indices, c_s:c_e] >= 0, axis=1)
        sub_indices = sub_indices[np.argsort(-cov_sub)]
        # Cap sub_mat at 36 most representative/diverse genomes so CTMC stays sub-15ms
        if len(sub_indices) > 36:
            sel = np.linspace(0, len(sub_indices) - 1, 36, dtype=int)
            sub_idx_eval = sub_indices[sel]
        else:
            sub_idx_eval = sub_indices
        sub_mat = seq_codons[sub_idx_eval]

        ev = evaluate_dual_interval(
            sub_mat, c_s, c_e, frame_label, code=code, use_cpp=use_cpp
        )
        if ev["lambda_star"] >= min_lambda_star:
            ev["scan_mode"] = "sub_architecture"
            ev["n_sub_genomes"] = int(len(sub_indices))
            ev["n_tot_genomes"] = int(n_sp)
            ev["k_eff_sub"] = round(float(np.sum(fam_w_all[sub_indices])), 2)
            ev["sub_indices"] = sub_indices.tolist()
            best_sub_hits.append(ev)

    by_frame: Dict[str, Dict[str, object]] = {}
    for h in results + best_sub_hits:
        fr = str(h["frame"])
        if fr not in by_frame or h["lambda_star"] > by_frame[fr]["lambda_star"]:
            by_frame[fr] = h
    merged = sorted(by_frame.values(), key=lambda x: x["lambda_star"], reverse=True)
    return merged


def make_exon_codon_reversed_decoy(
    seq_codons: np.ndarray,
    exon_bounds: Optional[Sequence[Tuple[int, int, str]]] = None,
) -> np.ndarray:
    """
    Construct a real-data empirical decoy by reversing codon column order within
    each coding exon (preserving exact species phylogeny, per-column conservation,
    amino-acid and codon composition, and exon GC heterogeneity, while breaking
    real consecutive overlapping codons for +1/+2/-1/-2 empirical FDR).
    """
    n_sp, n_cod = seq_codons.shape
    decoy = seq_codons.copy()
    for ex_s, ex_e in _exon_codon_intervals(n_cod, exon_bounds):
        if ex_e - ex_s >= 2:
            decoy[:, ex_s:ex_e] = seq_codons[:, ex_s:ex_e][:, ::-1]
    return decoy


def make_dinuc_synonymous_decoy(
    seq_codons: np.ndarray,
    rng: np.random.Generator,
    exon_bounds: Optional[Sequence[Tuple[int, int, str]]] = None,
    code: GeneticCode = STD_CODE,
) -> np.ndarray:
    """
    Construct a Frame-0-preserving empirical decoy by jointly permuting aligned
    columns within synonymous Frame-0 AA classes inside each exon (preserving
    per-column phylogeny and local GC/amino acid sequence while breaking `-0`
    overlapping ORF continuity).
    """
    n_sp, n_cod = seq_codons.shape
    decoy = seq_codons.copy()
    ref = seq_codons[0]
    for ex_s, ex_e in _exon_codon_intervals(n_cod, exon_bounds):
        by_aa: Dict[str, List[int]] = {}
        for t in range(ex_s, ex_e):
            cr = int(ref[t])
            if 0 <= cr < 64 and not code.stop_mask[cr]:
                aa = code.aa_by_idx[cr]
                by_aa.setdefault(aa, []).append(t)
        for idxs in by_aa.values():
            if len(idxs) > 1:
                perm = rng.permutation(idxs)
                decoy[:, idxs] = seq_codons[:, perm]
    return decoy
