"""
Exact Phylogenetic CTMC & Adversarial RNA-Stem / Decoding-Table Simulator (RESCODE v2).

Generates controlled multi-species alignments along bifurcating phylogenetic trees
using exact matrix exponentials exp(t * Q) with empirical Le & Gascuel (2008) Frame-0
amino-acid chemistry (testing the Frame-0 position-1 vs position-2 physico-chemical
asymmetry directly!):
  - 'gamma0': Single-frame LG-HKY CTMC along tree.
  - 'gamma_cis': Single-frame LG-HKY CTMC PLUS heterogeneous RNA stem/loop conservation
    and compensatory Watson-Crick / G:U stem covariation (zero alt-frame coding).
  - 'gamma_dual': Coupled dual-frame CTMC with Frame-0 LG + Frame-f LG conservation
    and stop suppression along tree branches.
  - simulate_code_perturbation_hits: Synthetic BTOP hits for canonical, sense->stop,
    stop->sense, sense->sense, programmed +1 frameshifts, and homopolymer-indel
    sequencing drafts.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from rescode.ctmc_dual import build_reversible_frame_matrices, reroot_tree_at_leaf
from rescode.genetics import (
    ALT_FRAMES,
    BASES,
    CODONS,
    CODON_TO_IDX,
    FRAME_TO_ID,
    GeneticCode,
    STANDARD_TABLE_STR,
    STD_CODE,
)


def _gc3_codon_probs(gc3: float, code: GeneticCode = STD_CODE) -> np.ndarray:
    """Return 64-entry codon probability vector with specified GC3 within sense families."""
    p = np.zeros(64, dtype=np.float64)
    for aa, idxs in code.aa_to_codons.items():
        if aa == "*":
            continue
        w = np.array(
            [gc3 / 2.0 if CODONS[i][2] in ("G", "C") else (1.0 - gc3) / 2.0 for i in idxs],
            dtype=np.float64,
        )
        w /= w.sum()
        for idx, val in zip(idxs, w):
            p[idx] = float(val)
    return p


def _balanced_tree_edges(n_species: int, total_branch_scale: float) -> List[Tuple[int, int, float]]:
    """Build a balanced bifurcating tree over leaves 0..n_species-1."""
    active = list(range(n_species))
    nxt = n_species
    edges: List[Tuple[int, int, float]] = []
    depth = 1
    while len(active) > 1:
        new_act = []
        i = 0
        while i + 1 < len(active):
            u, v = active[i], active[i + 1]
            bl = max(0.02, total_branch_scale * (0.28 / math.sqrt(depth)))
            edges.append((nxt, u, bl))
            edges.append((nxt, v, bl))
            new_act.append(nxt)
            nxt += 1
            i += 2
        if i < len(active):
            new_act.append(active[i])
        active = new_act
        depth += 1
    return edges


def _evolve_pmat_from_sym(S: np.ndarray, pi: np.ndarray, t: float) -> np.ndarray:
    w, V = np.linalg.eigh(S)
    w = np.minimum(0.0, w)
    pi_sq = np.sqrt(pi)
    inv_sq = 1.0 / np.maximum(pi_sq, 1e-12)
    P = (inv_sq[:, None] * ((V * np.exp(w * t)[None, :]) @ V.T)) * pi_sq[None, :]
    P = np.maximum(P, 0.0)
    P /= P.sum(axis=1, keepdims=True)
    return P


def _flank_h_for(prev_c: int, next_c: int, frame_label: str) -> int:
    if frame_label in ("+1", "-2"):
        p1 = (prev_c >> 2) & 3
        p2 = prev_c & 3
        n0 = (next_c >> 4) & 3
        return (p1 << 4) | (p2 << 2) | n0
    if frame_label in ("+2", "-1"):
        p2 = prev_c & 3
        n0 = (next_c >> 4) & 3
        n1 = (next_c >> 2) & 3
        return (p2 << 4) | (n0 << 2) | n1
    return 0


def _wc_pair_ok(b1: int, b2: int) -> bool:
    # A=0, C=1, G=2, T=3 -> AT(0,3), TA(3,0), CG(1,2), GC(2,1), GT(2,3), TG(3,2)
    return (b1 + b2 == 3) or ({b1, b2} == {2, 3})


def simulate_alignment(
    mode: str,
    n_species: int = 16,
    n_cod_total: int = 240,
    ov_start: int = 40,
    ov_end: int = 120,
    frame_label: str = "+2",
    gc3: float = 0.50,
    d_4d: float = 0.80,
    f0_aa_div: float = 0.14,
    cis_conserve_prob: float = 0.85,
    rng: Optional[np.random.Generator] = None,
    code: GeneticCode = STD_CODE,
) -> np.ndarray:
    """
    Simulate an aligned species x codon matrix (row 0 = leaf 0) along an additive
    bifurcating phylogenetic tree using exact 61-state empirical-LG CTMC evolution.
    """
    if rng is None:
        rng = np.random.default_rng(123)

    q64 = _gc3_codon_probs(gc3, code)
    pi_sense = np.array([q64[c] for c in code.sense_codons], dtype=np.float64)
    pi_sense /= pi_sense.sum()
    N = code.n_sense

    # Build bifurcating tree; node `root_id` = max node ID, leaves = 0..n_species-1
    edges = _balanced_tree_edges(n_species, total_branch_scale=max(0.15, d_4d))
    all_nodes = sorted({u for e in edges for u in e[:2]})
    root_node = max(all_nodes)
    # Build rooted tree traversal top-down from root_node
    children: Dict[int, List[Tuple[int, float]]] = {}
    adj: Dict[int, List[Tuple[int, float]]] = {}
    for u, v, d in edges:
        adj.setdefault(u, []).append((v, d))
        adj.setdefault(v, []).append((u, d))
    top_order: List[int] = [root_node]
    parent_map: Dict[int, Tuple[int, float]] = {}
    head = 0
    while head < len(top_order):
        u = top_order[head]
        head += 1
        for v, d in adj[u]:
            if v != parent_map.get(u, (-1, 0.0))[0]:
                parent_map[v] = (u, d)
                children.setdefault(u, []).append((v, d))
                top_order.append(v)

    n_nodes = len(all_nodes)
    node_codons = np.zeros((n_nodes, n_cod_total), dtype=np.int32)

    # Sample root state in sense-index space (0..N-1)
    root_s = rng.choice(N, size=n_cod_total, p=pi_sense)
    node_codons[root_node] = code.sense_codons[root_s]

    fr_id = FRAME_TO_ID[frame_label]
    ps = code.pair_stop[fr_id]

    if mode == "gamma_dual":
        # Equilibrate root sequence inside [ov_start, ov_end) via 5 Gibbs sweeps under
        # dual stop-suppression (beta=10) so anc starts in the dual-coding Boltzmann law.
        anc = node_codons[root_node]
        sense_c = code.sense_codons
        for _sw in range(5):
            for t in range(ov_start, ov_end):
                p_gibbs = pi_sense.copy()
                if t > ov_start:
                    p_gibbs *= np.exp(-10.0 * ps[int(anc[t - 1]), sense_c])
                if t + 1 < ov_end:
                    p_gibbs *= np.exp(-10.0 * ps[sense_c, int(anc[t + 1])])
                if frame_label == "-0":
                    p_gibbs *= np.exp(-10.0 * code.single_stop_m0[sense_c])
                p_gibbs /= p_gibbs.sum()
                anc[t] = int(sense_c[int(rng.choice(N, p=p_gibbs))])
        # Final deterministic sweep if any rare pair remains
        for t in range(ov_start, ov_end - 1):
            c1, c2 = int(anc[t]), int(anc[t + 1])
            if ps[c1, c2]:
                cands = [int(i) for i in sense_c if not ps[c1, int(i)] and (t + 2 >= ov_end or not ps[int(i), int(anc[t + 2])])]
                if cands:
                    anc[t + 1] = int(rng.choice(cands))

        # Enforce stem pairing compatibility in root for gamma_cis too (realistic RNA stem)
    stem_pairs: List[Tuple[int, int]] = []
    stem_partner: Dict[int, int] = {}
    if mode == "gamma_cis":
        ov_len = ov_end - ov_start
        n_pairs = ov_len // 3
        for k in range(n_pairs):
            i = ov_start + k
            j = ov_end - 1 - k
            if i < j - 1:
                stem_pairs.append((i, j))
                stem_partner[i] = j
                stem_partner[j] = i
                # Match 3rd base WC pairing in root
                ci = int(node_codons[root_node, i])
                cj = int(node_codons[root_node, j])
                if not _wc_pair_ok(ci & 3, cj & 3):
                    # Synonymous flip of j's 3rd base to pair with ci&3 if possible
                    want = {0: (3,), 3: (0, 2), 1: (2,), 2: (1, 3)}[ci & 3]
                    syns_j = [int(x) for x in code.aa_to_codons[code.aa_by_idx[cj]] if (int(x) & 3) in want]
                    if syns_j:
                        node_codons[root_node, j] = syns_j[0]

    # Prebuild base Frame-0 LG single-frame Q (eta_0 = 1.0, kappa = 2.5) -> eigendecomposition once!
    eta0_true = 1.0
    kap_true = 2.5
    sym0_all, pi0_all = build_reversible_frame_matrices(
        pi_sense, np.array([0], dtype=np.int32), "-0",
        kappa=kap_true, gamma_cpg=1.0, eta_0=eta0_true, eta_f=0.0, beta_f=0.0, code=code,
    )
    S0, pi0 = sym0_all[0], pi0_all[0]
    w0, V0 = np.linalg.eigh(S0)
    w0 = np.minimum(0.0, w0)
    pi0_sq = np.sqrt(pi0)
    inv0_sq = 1.0 / pi0_sq

    # Map f0_aa_div / d_4d cleanly: rho_base controls branch rate
    rho_base = max(0.25, 0.55)
    rho_stem = max(0.05, 1.0 - float(cis_conserve_prob)) * 0.8
    rho_loop = 0.65

    def pmat_0(t: float) -> np.ndarray:
        P = (inv0_sq[:, None] * ((V0 * np.exp(w0 * t)[None, :]) @ V0.T)) * pi0_sq[None, :]
        P = np.maximum(P, 0.0)
        P /= P.sum(axis=1, keepdims=True)
        return P

    # Cache dual matrices by (h, round(blen, 4)) when simulating gamma_dual
    dual_pmat_cache: Dict[Tuple[int, float], np.ndarray] = {}
    if mode == "gamma_dual":
        h_all = np.arange(1 if frame_label == "-0" else 64, dtype=np.int32)
        sym_d_all, pi_d_all = build_reversible_frame_matrices(
            pi_sense, h_all, frame_label,
            kappa=kap_true, gamma_cpg=1.0, eta_0=eta0_true, eta_f=1.35, beta_f=4.5, code=code,
        )
        decomp_d = {}
        for hi in range(len(h_all)):
            wd, Vd = np.linalg.eigh(sym_d_all[hi])
            wd = np.minimum(0.0, wd)
            psq = np.sqrt(pi_d_all[hi])
            ipsq = 1.0 / np.maximum(psq, 1e-12)
            decomp_d[hi] = (wd, Vd, psq, ipsq)

        def get_dual_pmat(h: int, bl: float) -> np.ndarray:
            key = (h, round(bl, 4))
            if key not in dual_pmat_cache:
                wd, Vd, psq, ipsq = decomp_d[h]
                P = (ipsq[:, None] * ((Vd * np.exp(wd * bl)[None, :]) @ Vd.T)) * psq[None, :]
                P = np.maximum(P, 0.0)
                P /= P.sum(axis=1, keepdims=True)
                dual_pmat_cache[key] = P
            return dual_pmat_cache[key]

    # Top-down CTMC simulation down every branch
    pmat0_cache: Dict[float, np.ndarray] = {}
    for child in top_order[1:]:
        par, bl = parent_map[child]
        par_row = node_codons[par]
        ch_row = par_row.copy()

        bl_out = round(bl * rho_base, 5)
        if bl_out not in pmat0_cache:
            pmat0_cache[bl_out] = pmat_0(bl_out)
        P_out = pmat0_cache[bl_out]

        if mode == "gamma0":
            for t in range(n_cod_total):
                si = int(code.idx64_to_sense[par_row[t]])
                ns = int(rng.choice(N, p=P_out[si]))
                ch_row[t] = code.sense_codons[ns]
        elif mode == "gamma_cis":
            bl_lp = round(bl * rho_loop, 5)
            bl_st = round(bl * rho_stem, 5)
            if bl_lp not in pmat0_cache:
                pmat0_cache[bl_lp] = pmat_0(bl_lp)
            if bl_st not in pmat0_cache:
                pmat0_cache[bl_st] = pmat_0(bl_st)
            P_lp = pmat0_cache[bl_lp]
            P_st = pmat0_cache[bl_st]
            # Evolve non-stem sites cleanly
            for t in range(n_cod_total):
                if t in stem_partner:
                    continue
                P_use = P_lp if (ov_start <= t < ov_end) else P_out
                si = int(code.idx64_to_sense[par_row[t]])
                ns = int(rng.choice(N, p=P_use[si]))
                ch_row[t] = code.sense_codons[ns]
            # Evolve paired WC RNA stem pairs jointly (preserving WC/GU pairing at 3rd bases!)
            for i_st, j_st in stem_pairs:
                si = int(code.idx64_to_sense[par_row[i_st]])
                sj = int(code.idx64_to_sense[par_row[j_st]])
                ci_new = int(code.sense_codons[int(rng.choice(N, p=P_st[si]))])
                cj_new = int(code.sense_codons[int(rng.choice(N, p=P_st[sj]))])
                b_i = ci_new & 3
                b_j = cj_new & 3
                if not _wc_pair_ok(b_i, b_j):
                    # Compensatory mutation of partner 3rd base to maintain RNA duplex!
                    want = {0: (3,), 3: (0, 2), 1: (2,), 2: (1, 3)}[b_i]
                    syns_j = [int(x) for x in code.aa_to_codons[code.aa_by_idx[cj_new]] if (int(x) & 3) in want]
                    if syns_j:
                        cj_new = int(rng.choice(syns_j))
                    else:
                        # Revert i 3rd base if compensatory mutation is nonsynonymous in j
                        want_i = {0: (3,), 3: (0, 2), 1: (2,), 2: (1, 3)}[int(par_row[j_st]) & 3]
                        syns_i = [int(x) for x in code.aa_to_codons[code.aa_by_idx[ci_new]] if (int(x) & 3) in want_i]
                        ci_new = int(rng.choice(syns_i)) if syns_i else int(par_row[i_st])
                        cj_new = int(par_row[j_st])
                ch_row[i_st] = ci_new
                ch_row[j_st] = cj_new
        elif mode == "gamma_dual":
            bl_d = max(0.02, bl * rho_base * 0.9)
            for t in range(n_cod_total):
                if not (ov_start <= t < ov_end):
                    si = int(code.idx64_to_sense[par_row[t]])
                    ch_row[t] = code.sense_codons[int(rng.choice(N, p=P_out[si]))]
                else:
                    prev_c = int(ch_row[t - 1]) if t > 0 else 0
                    next_c = int(par_row[t + 1]) if t + 1 < n_cod_total else 0
                    h = _flank_h_for(prev_c, next_c, frame_label) if frame_label != "-0" else 0
                    P_d = get_dual_pmat(h, bl_d)
                    si = int(code.idx64_to_sense[par_row[t]])
                    ch_row[t] = code.sense_codons[int(rng.choice(N, p=P_d[si]))]
            # Clean any residual stop pairs induced across right neighbor
            for t in range(ov_start, ov_end - 1):
                c1, c2 = int(ch_row[t]), int(ch_row[t + 1])
                if ps[c1, c2]:
                    for cand in code.aa_to_codons[code.aa_by_idx[c2]]:
                        if not ps[c1, cand]:
                            ch_row[t + 1] = cand
                            break
        else:
            raise ValueError(f"Unknown simulation mode: {mode}")

        node_codons[child] = ch_row

    return node_codons[:n_species].copy()


def simulate_code_perturbation_hits(
    mode: str,
    target_codon: str = "CGA",
    alt_aa: str = "*",
    n_genes: int = 250,
    gene_len: int = 160,
    gc3: float = 0.50,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[List[dict], Dict[str, str]]:
    """
    Generate synthetic DIAMOND-style BTOP alignment hits + synthetic contigs
    for validating Gamma_code (canonical, sense_to_stop, stop_to_sense,
    sense_to_sense, frameshift_plus1, homopolymer_indels).
    """
    if rng is None:
        rng = np.random.default_rng(77)

    q = _gc3_codon_probs(gc3, STD_CODE)
    sense_aas = [aa for aa in STD_CODE.aa_to_codons if aa != "*"]
    contigs: Dict[str, str] = {}
    hits: List[dict] = []
    seq_parts: List[str] = []
    cursor = 0

    for g in range(n_genes):
        cods = []
        ref_aas = []
        for pos_i in range(gene_len):
            if mode == "homopolymer_indels" and pos_i in (45, 95) and rng.random() < 0.35:
                c_str = "AAA" if (pos_i == 45) else "TTT"
                cods.append(c_str)
                ref_aas.append(STANDARD_TABLE_STR[c_str])
                continue
            aa = sense_aas[int(rng.integers(len(sense_aas)))]
            syns = STD_CODE.aa_to_codons[aa]
            if mode == "sense_to_stop" and aa == STANDARD_TABLE_STR[target_codon] and len(syns) > 1:
                syns2 = [i for i in syns if CODONS[i] != target_codon]
                if rng.random() < 0.005:
                    c_idx = CODON_TO_IDX[target_codon]
                else:
                    probs = np.array([q[i] for i in syns2])
                    probs /= probs.sum()
                    c_idx = int(rng.choice(syns2, p=probs))
            else:
                probs = np.array([q[i] for i in syns])
                probs /= probs.sum()
                c_idx = int(rng.choice(syns, p=probs))

            if mode == "stop_to_sense" and g < int(0.45 * n_genes) and rng.random() < 0.02:
                c_str = target_codon
                cods.append(c_str)
                ref_aas.append(alt_aa)
            elif mode == "frameshift_plus1" and rng.random() < 0.012:
                cods.append(target_codon)
                ref_aas.append(STANDARD_TABLE_STR[target_codon])
            else:
                c_str = CODONS[c_idx]
                cods.append(c_str)
                ref_aas.append(STANDARD_TABLE_STR[c_str])

        if mode == "sense_to_stop" and rng.random() < 0.25:
            term = target_codon
            dn_tail = "".join(BASES[int(rng.integers(4))] for _ in range(4)) + "TTTTTT" + "".join(
                BASES[int(rng.integers(4))] for _ in range(30)
            )
        else:
            term = ["TAA", "TAG", "TGA"][int(rng.integers(3))]
            dn_tail = "".join(BASES[int(rng.integers(4))] for _ in range(40))

        dna_chunks = []
        btop_toks = []
        run = 0
        for pos_i, (c_str, r_aa) in enumerate(zip(cods, ref_aas)):
            if mode == "sense_to_sense" and c_str == target_codon:
                r_aa = alt_aa
            std_aa = STANDARD_TABLE_STR[c_str]
            if mode == "homopolymer_indels" and c_str in ("AAA", "TTT") and pos_i in (45, 95) and 15 <= pos_i < gene_len - 15:
                if run > 0:
                    btop_toks.append(str(run))
                    run = 0
                btop_toks.append("\\-")
                # Create explicit >=4nt homopolymer tract (AAAA / TTTT)
                dna_chunks.append(c_str + c_str[0])
                run += 1
                continue
            if mode == "frameshift_plus1" and c_str == target_codon and 15 <= pos_i < gene_len - 15:
                if run > 0:
                    btop_toks.append(str(run))
                    run = 0
                btop_toks.append("\\-")
                # Non-homopolymer insertion after target_codon
                ins = "T" if c_str[-1] not in ("T",) else "C"
                dna_chunks.append(c_str + ins)
                run += 1
                continue
            dna_chunks.append(c_str)
            if std_aa != r_aa:
                if run > 0:
                    btop_toks.append(str(run))
                    run = 0
                btop_toks.append(f"{std_aa}{r_aa}")
            else:
                run += 1
        if run > 0:
            btop_toks.append(str(run))

        dna = "".join(dna_chunks)
        q_start = cursor + 1
        q_end = cursor + len(dna)
        seq_parts.append(dna + term + dn_tail)
        cursor += len(dna) + len(term) + len(dn_tail)

        hits.append(
            {
                "contig": "sim_ctg",
                "sseqid": f"sp|SIM{g:04d}|GENE{g}_SIM",
                "pident": 65.0,
                "aln_len": gene_len,
                "qstart": q_start,
                "qend": q_end,
                "sstart": 1,
                "send": gene_len,
                "slen": gene_len,
                "evalue": 1e-50,
                "bitscore": 250.0,
                "qframe": 1,
                "qseq": dna,
                "btop": "".join(btop_toks),
            }
        )

    contigs["sim_ctg"] = "".join(seq_parts)
    return hits, contigs
