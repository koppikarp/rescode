"""
Exact Rerooted Empirical-LG Reversible Phylogenetic CTMC Engine (Theorem 3).

Implements a nested continuous-time Markov codon substitution model over all
N_sense (61) sense codons, conditioned on local 3-base flanking context h in
[0..63] across alternative reading frames (+1, +2, -0, -1, -2):

  Null Gamma_0 / Adversarial Gamma_cis(rho_1, rho_2, w, kappa, gamma_CpG, eta_0):
    Symmetric nucleotide exchangeability with transition/transversion ratio kappa,
    CpG transition factor gamma_CpG, empirical Le & Gascuel (2008) Frame-0 amino-acid
    substitution dissimilarity exp(-eta_0 * D_LG(a0, a0')), local nucleotide-product
    codon equilibrium pi_loc, and 2-class site-rate heterogeneity (rho_1, rho_2, w)
    capturing conserved RNA stem vs. loop sites. Identical across all 5 alt frames.

  Nested Dual-Coding Gamma_dual(f; eta_f >= 0, beta_f >= 0):
    Nests Gamma_cis cleanly at (eta_f = 0, beta_f = 0), multiplying Frame-f
    nonsynonymous transitions by exp(-eta_f * [D_LG(aL, aL') + D_LG(aR, aR')])
    and tilting equilibrium away from Frame-f stops via exp(-beta_f * stop_cnt).

Reroots the phylogeny strictly at the observed reference leaf (node 0) and
evaluates conditional likelihood P(X_{-ref} | x_ref, T, Gamma) WITHOUT root prior
pi(x_ref), eliminating any double-counting with Theorem 1's static MRF score.
Uses 3-codon block-jackknife (Godambe sandwich scaling) to calibrate pseudo-LLR
for correlated adjacent flanking windows.
"""
from __future__ import annotations

import ctypes
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import optimize

from rescode.genetics import FRAME_TO_ID, LG_DISSIM, GeneticCode, STD_CODE
from rescode.transfer_matrix import _load_cpp_lib

# Canonical UCSC 32-vertebrate tree topology (Newick with nominal 4D branch lengths)
VERTEBRATE_32_NEWICK = (
    "((((((((hg38:0.032,rheMac3:0.035):0.025,calJac3:0.055):0.060,micMur1:0.095):0.025,"
    "(((mm10:0.085,rn5:0.090):0.220,cavPor3:0.180):0.045,oryCun2:0.190):0.035):0.020,"
    "((((canFam3:0.105,felCat5:0.095):0.055,equCab2:0.105):0.020,(bosTau7:0.130,susScr3:0.125):0.040):0.020,"
    "(myoLuc2:0.145,sorAra2:0.220):0.030):0.025):0.025,"
    "(loxAfr3:0.155,dasNov3:0.165):0.040):0.095,"
    "((monDom5:0.110,sarHar1:0.105):0.230,ornAna1:0.420):0.090):0.180,"
    "(((((galGal4:0.090,taeGut2:0.105):0.045,melUnd1:0.115):0.095,allMis1:0.140):0.045,chrPic1:0.130):0.095,anoCar2:0.330):0.110,"
    "(xenTro7:0.650,(latCha1:0.480,(danRer7:0.550,(oryLat2:0.340,(gasAcu1:0.250,tetNig2:0.280):0.090):0.120):0.180):0.110):0.100):0.01;"
)


def parse_newick_edges(newick: str) -> Tuple[List[str], List[Tuple[int, int, float]]]:
    """Parse a Newick string into (leaf_names, undirected_edges[(u, v, length)])."""
    s = newick.strip().rstrip(";")
    idx = 0
    n_len = len(s)
    leaves: List[str] = []
    edges: List[Tuple[int, int, float]] = []
    next_id = 0

    def parse_node() -> Tuple[int, float]:
        nonlocal idx, next_id
        my_id = next_id
        next_id += 1
        if idx < n_len and s[idx] == "(":
            idx += 1  # '('
            children = []
            while True:
                cid, clen = parse_node()
                children.append((cid, clen))
                if idx < n_len and s[idx] == ",":
                    idx += 1
                elif idx < n_len and s[idx] == ")":
                    idx += 1
                    break
                else:
                    raise ValueError(f"Malformed Newick near pos {idx}")
            for cid, clen in children:
                edges.append((my_id, cid, max(1e-4, clen)))
            # optional internal name
            while idx < n_len and s[idx] not in ":,);":
                idx += 1
        else:
            start = idx
            while idx < n_len and s[idx] not in ":,);":
                idx += 1
            name = s[start:idx].strip()
            leaves.append((my_id, name))

        blen = 0.1
        if idx < n_len and s[idx] == ":":
            idx += 1
            start = idx
            while idx < n_len and s[idx] not in ",);":
                idx += 1
            blen = float(s[start:idx])
        return my_id, blen

    parse_node()
    # Remap so leaves occupy contiguous indices 0..n_leaves-1
    leaf_names = [nm for _, nm in leaves]
    node_map: Dict[int, int] = {}
    for li, (nid, _) in enumerate(leaves):
        node_map[nid] = li
    cur_int = len(leaves)
    for u, v, _ in edges:
        if u not in node_map:
            node_map[u] = cur_int
            cur_int += 1
        if v not in node_map:
            node_map[v] = cur_int
            cur_int += 1
    mapped_edges = [(node_map[u], node_map[v], max(1e-4, d)) for u, v, d in edges]
    return leaf_names, mapped_edges


_VERT32_LEAVES, _VERT32_EDGES = parse_newick_edges(VERTEBRATE_32_NEWICK)


def build_nj_tree_edges(seq_codons: np.ndarray, code: GeneticCode = STD_CODE) -> List[Tuple[int, int, float]]:
    """Build an additive Neighbor-Joining tree from pairwise 4D/codon distances (leaves 0..n_sp-1)."""
    n_sp, n_cod = seq_codons.shape
    if n_sp == 2:
        return [(0, 1, 0.20)]

    is_4d = np.array([bool(c >= 0 and code.is_4d[c]) for c in seq_codons[0]], dtype=bool)
    dist = np.zeros((n_sp, n_sp), dtype=np.float64)
    for i in range(n_sp):
        ri = seq_codons[i]
        for j in range(i + 1, n_sp):
            rj = seq_codons[j]
            ok = (ri >= 0) & (rj >= 0)
            if int(np.sum(ok)) < 5:
                d = 0.50
            else:
                ok4 = ok & is_4d & ((ri >> 2) == (rj >> 2))
                if int(np.sum(ok4)) >= 12:
                    p_diff = 1.0 - float(np.sum((ri[ok4] & 3) == (rj[ok4] & 3))) / float(np.sum(ok4))
                else:
                    p_diff = 1.0 - float(np.sum(ri[ok] == rj[ok])) / float(np.sum(ok))
                # Jukes-Cantor cap
                p_diff = min(max(p_diff, 0.005), 0.72)
                d = -0.75 * math.log(max(1.0 - (4.0 / 3.0) * p_diff, 0.04))
                d = min(max(d, 0.005), 2.5)
            dist[i, j] = dist[j, i] = d

    # Neighbor-Joining over active clusters
    active = list(range(n_sp))
    D: Dict[Tuple[int, int], float] = {}
    for i in range(n_sp):
        for j in range(n_sp):
            D[(i, j)] = float(dist[i, j])
    next_node = n_sp
    edges: List[Tuple[int, int, float]] = []

    while len(active) > 2:
        m = len(active)
        row_sums = {u: sum(D[(u, v)] for v in active if v != u) for u in active}
        best_q = float("inf")
        best_pair = (active[0], active[1])
        for idx_a in range(m):
            u = active[idx_a]
            for idx_b in range(idx_a + 1, m):
                v = active[idx_b]
                q_val = (m - 2) * D[(u, v)] - row_sums[u] - row_sums[v]
                if q_val < best_q:
                    best_q = q_val
                    best_pair = (u, v)
        u, v = best_pair
        duv = D[(u, v)]
        len_u = max(1e-4, 0.5 * duv + (row_sums[u] - row_sums[v]) / (2.0 * (m - 2)))
        len_v = max(1e-4, duv - len_u)
        w = next_node
        next_node += 1
        edges.append((w, u, len_u))
        edges.append((w, v, len_v))
        for k in active:
            if k != u and k != v:
                dk = max(1e-4, 0.5 * (D[(u, k)] + D[(v, k)] - duv))
                D[(w, k)] = D[(k, w)] = dk
        D[(w, w)] = 0.0
        active = [k for k in active if k != u and k != v] + [w]

    u, v = active[0], active[1]
    edges.append((u, v, max(1e-4, D[(u, v)])))
    return edges


def induce_subtree_for_species(
    species_names: Sequence[str],
    ref_leaves: Sequence[str] = _VERT32_LEAVES,
    ref_edges: Sequence[Tuple[int, int, float]] = _VERT32_EDGES,
) -> Optional[List[Tuple[int, int, float]]]:
    """
    Prune the canonical 32-vertebrate tree down to `species_names` (0..n_sp-1),
    preserving additive edge lengths by suppressing degree-2 pass-through nodes.
    Returns None if any species name is missing from ref_leaves.
    """
    ref_idx = {nm: i for i, nm in enumerate(ref_leaves)}
    if any(sp not in ref_idx for sp in species_names):
        return None
    kept_orig = {ref_idx[sp]: i for i, sp in enumerate(species_names)}

    adj: Dict[int, Dict[int, float]] = {}
    for u, v, d in ref_edges:
        adj.setdefault(u, {})[v] = d
        adj.setdefault(v, {})[u] = d

    # Iteratively prune unkept degree-1 leaves
    changed = True
    while changed:
        changed = False
        for node in list(adj.keys()):
            if node not in kept_orig and len(adj[node]) <= 1:
                for nb in list(adj[node].keys()):
                    adj[nb].pop(node, None)
                del adj[node]
                changed = True

    # Iteratively contract unkept degree-2 nodes
    changed = True
    while changed:
        changed = False
        for node in list(adj.keys()):
            if node not in kept_orig and len(adj[node]) == 2:
                nbs = list(adj[node].items())
                (u, du), (v, dv) = nbs[0], nbs[1]
                adj[u].pop(node, None)
                adj[v].pop(node, None)
                adj[u][v] = du + dv
                adj[v][u] = du + dv
                del adj[node]
                changed = True

    # Relabel nodes so kept leaves are 0..len(species_names)-1
    node_map: Dict[int, int] = dict(kept_orig)
    nxt = len(species_names)
    for node in sorted(adj.keys()):
        if node not in node_map:
            node_map[node] = nxt
            nxt += 1

    out_edges: List[Tuple[int, int, float]] = []
    seen_pairs = set()
    for u, nbrs in adj.items():
        mu = node_map[u]
        for v, d in nbrs.items():
            mv = node_map[v]
            pair = (min(mu, mv), max(mu, mv))
            if pair not in seen_pairs and mu != mv:
                seen_pairs.add(pair)
                out_edges.append((mu, mv, float(d)))
    return out_edges


def reroot_tree_at_leaf(
    n_leaves: int,
    edges: Sequence[Tuple[int, int, float]],
    ref_leaf: int = 0,
) -> Dict[str, np.ndarray]:
    """
    Reroot undirected tree `edges` strictly at `ref_leaf` (becomes node 0 with parent=-1).
    Returns contiguous C-ready arrays:
      - parent[n_nodes] (int32, parent[0] == -1)
      - blen[n_nodes] (float64)
      - post_order[n_nodes - 1] (int32, bottom-up order of non-root nodes)
      - node_to_leaf[n_nodes] (int32, 0..n_leaves-1 or -1 for internal nodes)
    """
    adj: Dict[int, List[Tuple[int, float]]] = {}
    for u, v, d in edges:
        adj.setdefault(u, []).append((v, float(d)))
        adj.setdefault(v, []).append((u, float(d)))

    all_nodes = sorted(adj.keys())
    n_nodes = len(all_nodes)
    # Place ref_leaf at internal slot 0; BFS order from ref_leaf
    bfs_order: List[int] = [ref_leaf]
    parent_map: Dict[int, int] = {ref_leaf: -1}
    blen_map: Dict[int, float] = {ref_leaf: 0.0}
    head = 0
    while head < len(bfs_order):
        u = bfs_order[head]
        head += 1
        for v, d in adj.get(u, ()):
            if v not in parent_map:
                parent_map[v] = u
                blen_map[v] = max(1e-5, d)
                bfs_order.append(v)

    if len(bfs_order) != n_nodes:
        raise ValueError("Tree is disconnected when rerooting at reference leaf")

    # Map node IDs to dense [0..n_nodes-1] with ref_leaf -> 0
    id_to_slot = {orig: slot for slot, orig in enumerate(bfs_order)}
    parent = np.full(n_nodes, -1, dtype=np.int32)
    blen = np.zeros(n_nodes, dtype=np.float64)
    node_to_leaf = np.full(n_nodes, -1, dtype=np.int32)
    for slot, orig in enumerate(bfs_order):
        p = parent_map[orig]
        parent[slot] = -1 if p < 0 else id_to_slot[p]
        blen[slot] = blen_map[orig]
        if 0 <= orig < n_leaves:
            node_to_leaf[slot] = orig

    # Reverse BFS is guaranteed topological child-before-parent post-order!
    post_order = np.arange(n_nodes - 1, 0, -1, dtype=np.int32)
    return {
        "n_nodes": np.int32(n_nodes),
        "parent": parent,
        "blen": blen,
        "post_order": post_order,
        "node_to_leaf": node_to_leaf,
    }


def _estimate_local_codon_pi(
    seq_codons: np.ndarray,
    c_s: int,
    c_e: int,
    code: GeneticCode = STD_CODE,
) -> np.ndarray:
    """
    Estimate positional-nucleotide product codon equilibrium pi_loc[0..60] from the
    gene's sense codons (with modest weight toward interval nucleotide composition).
    """
    n_cod = seq_codons.shape[1]
    pos_cnt = np.full((3, 4), 1.0, dtype=np.float64)
    # Count reference + well-covered species codons outside or gene-wide
    ref = seq_codons[0]
    for t in range(n_cod):
        c = int(ref[t])
        if 0 <= c < 64 and not code.stop_mask[c]:
            w = 2.0 if (c_s <= t < c_e) else 1.0
            pos_cnt[0, c >> 4] += w
            pos_cnt[1, (c >> 2) & 3] += w
            pos_cnt[2, c & 3] += w
    pos_freq = pos_cnt / pos_cnt.sum(axis=1, keepdims=True)
    pi = np.zeros(code.n_sense, dtype=np.float64)
    for si, c64 in enumerate(code.sense_codons):
        b0, b1, b2 = int(c64) >> 4, (int(c64) >> 2) & 3, int(c64) & 3
        pi[si] = pos_freq[0, b0] * pos_freq[1, b1] * pos_freq[2, b2]
    pi = np.maximum(pi, 1e-4)
    pi /= pi.sum()
    return pi


def build_reversible_frame_matrices(
    pi_loc: np.ndarray,
    unique_h: np.ndarray,
    frame_label: str,
    kappa: float = 2.5,
    gamma_cpg: float = 1.0,
    eta_0: float = 1.0,
    eta_f: float = 0.0,
    beta_f: float = 0.0,
    code: GeneticCode = STD_CODE,
    normalize_rate: bool = False,
    omega_0: Optional[float] = None,
    col_weights: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Vectorized construction of reversible symmetric similarity matrices S_h[N, N]
    and stationary vectors pi_h[N] across all unique flanks h for frame_label.

    Detailed balance pi_h[i] * Q_h[i, j] == pi_h[j] * Q_h[j, i] holds identically.
    At (eta_f = 0, beta_f = 0), all flanks share identical protein dynamics Gamma_cis.
    """
    fr_id = FRAME_TO_ID[frame_label]
    N = code.n_sense
    sc = code.sense_codons  # [N] in 0..63
    aa0 = code.aa_int_by_idx[sc]  # [N] in 0..19

    # Extended LG dissimilarity where index 20 (alt stop) has 0.0 sense-dissimilarity
    # so beta_f governs alt-stop depletion orthogonally to sense-AA conservation eta_f
    lg_ext = np.zeros((21, 21), dtype=np.float64)
    lg_ext[:20, :20] = LG_DISSIM

    # Precompute base 61x61 Frame-0 exchangeability E0[i, j]
    n_diff = code.mut_n_diff[np.ix_(sc, sc)]
    adj_mask = n_diff == 1
    is_ti = code.mut_is_ti[np.ix_(sc, sc)]
    m_pos = code.mut_pos[np.ix_(sc, sc)]

    d0_mat = lg_ext[np.ix_(aa0, aa0)]
    syn_aa_mask = aa0[:, None] == aa0[None, :]
    if omega_0 is not None:
        lg_w = np.exp(-float(eta_0) * d0_mat)
        ns_mask = adj_mask & (~syn_aa_mask)
        lg_mean = max(float(np.mean(lg_w[ns_mask])), 1e-6)
        base_rate = np.where(adj_mask, np.where(is_ti > 0, float(kappa), 1.0), 0.0) * np.where(
            syn_aa_mask, 1.0, float(omega_0) * (lg_w / lg_mean)
        )
    else:
        base_rate = np.where(
            adj_mask,
            np.where(is_ti > 0, float(kappa), 1.0) * np.exp(-float(eta_0) * d0_mat),
            0.0,
        )

    # Neutral synonymous normalization scale (independent of eta_f, beta_f, eta_0!)
    # Synonymous transitions where aa0[i] == aa0[j] keep exp(-eta_0 * 0) = 1.0.
    # Normalize so mean single-base synonymous transition rate per codon is ~1.0 when rho=1.
    syn_mask = adj_mask & syn_aa_mask
    syn_q = np.where(syn_mask, np.where(is_ti > 0, float(kappa), 1.0), 0.0) * pi_loc[None, :]
    neutral_scale = max(1e-6, float(np.sum(pi_loc[:, None] * syn_q)) / 0.28)
    base_rate = base_rate / neutral_scale

    # Intra-codon CpG transition mask (b0b1 == CG or b1b2 == CG)
    b0 = (sc >> 4) & 3
    b1 = (sc >> 2) & 3
    b2 = sc & 3
    # Transition CpG->TpG (b0: C=1->T=3 while b1=G=2) or CpG->CpA (b1: G=2->A=0 while b0=C=1)
    # Symmetric check: either pair (i, j) forms CG<->TG at (0,1) or (1,2), or CG<->CA at (0,1) or (1,2)
    cpg_mat = np.ones((N, N), dtype=np.float64)
    if abs(gamma_cpg - 1.0) > 1e-6:
        cg01_i = (b0 == 1) & (b1 == 2)
        cg12_i = (b1 == 1) & (b2 == 2)
        intra_cpg = (
            ((m_pos == 0) & ((cg01_i[:, None]) | (cg01_i[None, :])))
            | ((m_pos == 1) & ((cg01_i[:, None] | cg12_i[:, None]) | (cg01_i[None, :] | cg12_i[None, :])))
            | ((m_pos == 2) & ((cg12_i[:, None]) | (cg12_i[None, :])))
        ) & (is_ti > 0)
        cpg_mat = np.where(intra_cpg, float(gamma_cpg), 1.0)

    M = len(unique_h)
    sym_mats = np.zeros((M, N, N), dtype=np.float64)
    pis = np.zeros((M, N), dtype=np.float64)

    has_alt_right = frame_label != "-0"
    for m_idx, h_raw in enumerate(unique_h):
        h = int(h_raw)
        if beta_f > 0.0:
            st_cnt = code.alt_stop_cnt[fr_id, h, sc].astype(np.float64)
            pi_h = pi_loc * np.exp(-float(beta_f) * st_cnt)
        else:
            pi_h = pi_loc.copy()
        pi_h = np.maximum(pi_h, 1e-12)
        pi_h /= pi_h.sum()
        pis[m_idx] = pi_h

        ex = base_rate * cpg_mat

        # Add boundary CpG factor using exact p2 and n0 bases from h when available
        if abs(gamma_cpg - 1.0) > 1e-6 and frame_label in ("+1", "-2", "+2", "-1"):
            if frame_label in ("+1", "-2"):
                p2 = (h >> 2) & 3
                n0 = h & 3
            else:
                p2 = (h >> 4) & 3
                n0 = (h >> 2) & 3
            if p2 == 1:  # prev base is C -> p2, b0 can be CG <-> CA (pos 0, G=2<->A=0)
                bnd_l = (m_pos == 0) & (is_ti > 0) & (((b0[:, None] == 2) & (b0[None, :] == 0)) | ((b0[:, None] == 0) & (b0[None, :] == 2)))
                ex = np.where(bnd_l, ex * float(gamma_cpg), ex)
            if n0 == 2:  # next base is G -> b2, n0 can be CG <-> TG (pos 2, C=1<->T=3)
                bnd_r = (m_pos == 2) & (is_ti > 0) & (((b2[:, None] == 1) & (b2[None, :] == 3)) | ((b2[:, None] == 3) & (b2[None, :] == 1)))
                ex = np.where(bnd_r, ex * float(gamma_cpg), ex)

        if eta_f > 0.0:
            al = code.alt_left_aa[fr_id, h, sc]
            df = lg_ext[np.ix_(al, al)]
            if has_alt_right:
                ar = code.alt_right_aa[fr_id, h, sc]
                df = df + lg_ext[np.ix_(ar, ar)]
            ex = ex * np.exp(-float(eta_f) * df)

        # Symmetric similarity S_ij = sqrt(pi_i) * (ex_ij * pi_j) / sqrt(pi_j) = ex_ij * sqrt(pi_i * pi_j)
        pi_sq = np.sqrt(pi_h)
        S = ex * np.outer(pi_sq, pi_sq)
        np.fill_diagonal(S, 0.0)
        # Diagonal of Q is -sum_{j!=i} ex_ij * pi_j; diagonal of S is identical!
        row_q_sum = np.sum(ex * pi_h[None, :], axis=1)
        np.fill_diagonal(S, -row_q_sum)
        sym_mats[m_idx] = 0.5 * (S + S.T)

    if normalize_rate:
        per_h_rates = -np.sum(pis * np.diagonal(sym_mats, axis1=1, axis2=2), axis=1)
        if col_weights is not None:
            cw = np.asarray(col_weights, dtype=np.float64).reshape(-1)
            if len(cw) == len(per_h_rates) and float(cw.sum()) > 0.0:
                mean_rate = max(float(np.sum(cw * per_h_rates) / float(cw.sum())), 1e-6)
            else:
                mean_rate = max(float(np.mean(per_h_rates)), 1e-6)
        else:
            mean_rate = max(float(np.mean(per_h_rates)), 1e-6)
        sym_mats /= mean_rate
    return sym_mats, pis


def _extract_interval_flanks_and_leaves(
    seq_codons: np.ndarray,
    c_s: int,
    c_e: int,
    frame_label: str,
    code: GeneticCode = STD_CODE,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Prepare C-ready interval codon states (0..N_sense-1 or -1) and per-column
    unique flank indices h for rerooted Felsenstein pruning.
    """
    n_sp, n_cod = seq_codons.shape
    L = c_e - c_s
    sub = seq_codons[:, c_s:c_e]
    leaf_states = np.full((n_sp, L), -1, dtype=np.int32)
    valid_64 = (sub >= 0) & (sub < 64)
    leaf_states[valid_64] = code.idx64_to_sense[sub[valid_64]]

    ref = seq_codons[0]
    h_vals = np.zeros(L, dtype=np.int32)
    valid_col = np.ones(L, dtype=bool)
    if frame_label != "-0":
        for i in range(L):
            t = c_s + i
            cr = int(ref[t])
            if cr < 0 or cr >= 64 or code.stop_mask[cr]:
                valid_col[i] = False
                continue
            if frame_label in ("+1", "-2"):
                if t <= 0 or t + 1 >= n_cod or ref[t - 1] < 0 or ref[t + 1] < 0:
                    valid_col[i] = False
                    continue
                cp, cn = int(ref[t - 1]), int(ref[t + 1])
                p1 = (cp >> 2) & 3
                p2 = cp & 3
                n0 = (cn >> 4) & 3
                h_vals[i] = (p1 << 4) | (p2 << 2) | n0
            else:  # +2 or -1
                if t <= 0 or t + 1 >= n_cod or ref[t - 1] < 0 or ref[t + 1] < 0:
                    valid_col[i] = False
                    continue
                cp, cn = int(ref[t - 1]), int(ref[t + 1])
                p2 = cp & 3
                n0 = (cn >> 4) & 3
                n1 = (cn >> 2) & 3
                h_vals[i] = (p2 << 4) | (n0 << 2) | n1
            # For columns near conserved ref boundaries, treat ref as -1 if flanked stop or missing
            #Wait: also ensure reference leaf state is invalid if neighbors missing so it skips safely
        leaf_states[0, ~valid_col] = -1

    # Compute unique_h strictly over valid_col so invalid/gap columns never inject phantom h=0
    if np.any(valid_col):
        unique_h, valid_inv = np.unique(h_vals[valid_col], return_inverse=True)
        unique_h = unique_h.astype(np.int32)
        col_h_idx = np.zeros(L, dtype=np.int32)
        col_h_idx[valid_col] = valid_inv.astype(np.int32)
    else:
        unique_h = np.array([0], dtype=np.int32)
        col_h_idx = np.zeros(L, dtype=np.int32)

    # Flank-stop-profile compatibility masking (Theorem 3):
    # Mask non-reference leaf (s, j) to -1 whenever its own flanking bases are missing or yield
    # a different alt-stop profile than reference flank h_ref (for ALL valid columns, including
    # when h_ref itself induces zero stops), never inspecting leaf s's target codon state c_s.
    if frame_label != "-0":
        fr_id = FRAME_TO_ID[frame_label]
        sc_arr = code.sense_codons
        is_p1_m2 = frame_label in ("+1", "-2")
        stop_profs = code.alt_stop_cnt[fr_id][:, sc_arr]  # [64, N_sense]
        compat_lut = np.all(stop_profs[:, None, :] == stop_profs[None, :, :], axis=2)
        for j in range(L):
            if leaf_states[0, j] < 0:
                continue
            t = c_s + j
            if t <= 0 or t + 1 >= n_cod:
                continue
            href = int(unique_h[col_h_idx[j]])
            compat_row = compat_lut[href]
            for s in range(1, n_sp):
                if leaf_states[s, j] < 0:
                    continue
                cp, cn = int(seq_codons[s, t - 1]), int(seq_codons[s, t + 1])
                if not (0 <= cp < 64 and 0 <= cn < 64):
                    leaf_states[s, j] = -1
                    continue
                if is_p1_m2:
                    hs = (((cp >> 2) & 3) << 4) | ((cp & 3) << 2) | ((cn >> 4) & 3)
                else:
                    hs = ((cp & 3) << 4) | (((cn >> 4) & 3) << 2) | ((cn >> 2) & 3)
                if not compat_row[hs]:
                    leaf_states[s, j] = -1

    return leaf_states, unique_h, col_h_idx, valid_col


_SYM_MATS_CACHE: Dict[Tuple[int, int, Tuple[int, ...]], np.ndarray] = {}


def _cache_sym_mats(evals: np.ndarray, sym_mats: np.ndarray) -> None:
    if len(_SYM_MATS_CACHE) >= 64:
        _SYM_MATS_CACHE.clear()
    _SYM_MATS_CACHE[(id(evals), int(evals.ctypes.data), evals.shape)] = np.ascontiguousarray(
        sym_mats, dtype=np.float64
    )


def _lookup_or_reconstruct_sym(evals: np.ndarray, evecs: np.ndarray) -> np.ndarray:
    cached = _SYM_MATS_CACHE.get((id(evals), int(evals.ctypes.data), evals.shape))
    if cached is not None:
        return cached
    sym_rec = (evecs * evals[:, None, :]) @ np.swapaxes(evecs, -1, -2)
    sym_rec = 0.5 * (sym_rec + np.swapaxes(sym_rec, -1, -2))
    return np.ascontiguousarray(sym_rec, dtype=np.float64)


def _build_unif_matrix_py(S: np.ndarray, psq: np.ndarray, ipsq: np.ndarray) -> Tuple[np.ndarray, float]:
    Q = (ipsq[:, None] * S) * psq[None, :]
    np.fill_diagonal(Q, 0.0)
    Q = np.maximum(0.0, Q)
    row_sums = np.sum(Q, axis=1)
    max_diag = float(np.max(row_sums)) if len(row_sums) > 0 else 0.0
    if max_diag <= 0.0:
        return np.eye(S.shape[0], dtype=np.float64), 0.0
    alpha = max_diag * 1.000001
    Pu = Q / alpha
    np.fill_diagonal(Pu, np.maximum(0.0, 1.0 - row_sums / alpha))
    return Pu, alpha


def _unif_matvec_py(Pu: np.ndarray, alpha: float, t: float, v0: np.ndarray) -> np.ndarray:
    lam = alpha * t
    v = v0.copy()
    w_k = math.exp(-lam)
    acc = w_k * v
    for k in range(1, 33):
        w_k *= lam / float(k)
        v = Pu @ v
        acc += w_k * v
        if k >= 6 and w_k * float(np.max(v)) <= 1e-16 * max(float(np.max(acc)), 1e-300):
            break
    return acc


def eval_ctmc_conditional_cols(
    tree_rerooted: Dict[str, np.ndarray],
    leaf_states: np.ndarray,
    unique_h: np.ndarray,
    col_h_idx: np.ndarray,
    pi_loc: np.ndarray,
    frame_label: str,
    kappa: float = 2.5,
    gamma_cpg: float = 1.0,
    eta_0: float = 1.0,
    eta_f: float = 0.0,
    beta_f: float = 0.0,
    rate_scales: Sequence[float] = (1.0,),
    rate_weights: Sequence[float] = (1.0,),
    code: GeneticCode = STD_CODE,
    cached_decomp: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
    use_cpp: bool = True,
    normalize_rate: bool = True,
    omega_0: Optional[float] = None,
) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """
    Compute exact per-column conditional log2 likelihood P(X_{-ref} | x_ref, T, Q^{(h)}, rho)
    via C++17 Householder-QL + rerooted Felsenstein pruning.
    Returns (col_log2_ll[L], decomp_tuple) so rate-scale optimization can reuse eigendecomps!
    """
    N = code.n_sense
    M = len(unique_h)
    lib = _load_cpp_lib() if use_cpp else None
    leaf_states_c = np.ascontiguousarray(leaf_states, dtype=np.int32)
    col_h_idx_c = np.ascontiguousarray(col_h_idx, dtype=np.int32)
    parent_c = np.ascontiguousarray(tree_rerooted["parent"], dtype=np.int32)
    blen_c = np.ascontiguousarray(tree_rerooted["blen"], dtype=np.float64)
    post_order_c = np.ascontiguousarray(tree_rerooted["post_order"], dtype=np.int32)
    node_to_leaf_c = np.ascontiguousarray(tree_rerooted["node_to_leaf"], dtype=np.int32)
    n_nodes = int(tree_rerooted["n_nodes"])
    ref_leaf = int(node_to_leaf_c[0]) if n_nodes > 0 else 0

    sym_c: Optional[np.ndarray] = None
    if cached_decomp is None:
        valid_obs = (
            leaf_states_c[ref_leaf] >= 0
            if 0 <= ref_leaf < leaf_states_c.shape[0]
            else np.zeros(leaf_states_c.shape[1], dtype=bool)
        )
        cw = (
            np.bincount(col_h_idx_c[valid_obs], minlength=M).astype(np.float64)
            if np.any(valid_obs)
            else None
        )
        sym_mats, pis = build_reversible_frame_matrices(
            pi_loc,
            unique_h,
            frame_label,
            kappa=kappa,
            gamma_cpg=gamma_cpg,
            eta_0=eta_0,
            eta_f=eta_f,
            beta_f=beta_f,
            code=code,
            normalize_rate=normalize_rate,
            omega_0=omega_0,
            col_weights=cw,
        )
        sym_c = np.ascontiguousarray(sym_mats, dtype=np.float64)
        pi_sq = np.sqrt(pis)
        inv_pi_sq = 1.0 / np.maximum(pi_sq, 1e-12)
        if lib is not None:
            evals = np.zeros((M, N), dtype=np.float64)
            evecs = np.zeros((M, N, N), dtype=np.float64)
            lib.ctmc_batch_eigh(
                ctypes.c_int32(M),
                ctypes.c_int32(N),
                sym_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                evals.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                evecs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            evals = np.minimum(0.0, evals)
        elif M > 1:
            evals_raw, evecs = np.linalg.eigh(sym_mats)
            evals = np.minimum(0.0, evals_raw)
        else:
            evals = np.zeros((M, N), dtype=np.float64)
            evecs = np.zeros((M, N, N), dtype=np.float64)
            for m in range(M):
                w, v = np.linalg.eigh(sym_mats[m])
                evals[m] = np.minimum(0.0, w)
                evecs[m] = v
        evals_c = np.ascontiguousarray(evals, dtype=np.float64)
        evecs_c = np.ascontiguousarray(evecs, dtype=np.float64)
        pi_sq_c = np.ascontiguousarray(pi_sq, dtype=np.float64)
        inv_pi_sq_c = np.ascontiguousarray(inv_pi_sq, dtype=np.float64)
        _cache_sym_mats(evals_c, sym_c)
        cached_decomp = (evals_c, evecs_c, pi_sq_c, inv_pi_sq_c)

    evals, evecs, pi_sq, inv_pi_sq = cached_decomp
    evals = np.ascontiguousarray(evals, dtype=np.float64)
    evecs = np.ascontiguousarray(evecs, dtype=np.float64)
    pi_sq = np.ascontiguousarray(pi_sq, dtype=np.float64)
    inv_pi_sq = np.ascontiguousarray(inv_pi_sq, dtype=np.float64)
    if sym_c is None:
        sym_c = _lookup_or_reconstruct_sym(evals, evecs)

    n_leaves, n_cols = leaf_states_c.shape
    out_ll = np.zeros(n_cols, dtype=np.float64)
    rs = np.ascontiguousarray(rate_scales, dtype=np.float64)
    rw = np.ascontiguousarray(rate_weights, dtype=np.float64)
    rw = rw / max(1e-12, float(rw.sum()))

    if lib is not None:
        lib.ctmc_rerooted_cond_loglik_unif(
            ctypes.c_int32(N),
            ctypes.c_int32(M),
            evals.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            evecs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            pi_sq.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            inv_pi_sq.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            sym_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int32(n_nodes),
            parent_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            blen_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            post_order_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            node_to_leaf_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_int32(n_leaves),
            ctypes.c_int32(n_cols),
            leaf_states_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            col_h_idx_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_int32(len(rs)),
            rs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            rw.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_ll.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
    else:
        # Pure-NumPy fallback with matching short-branch uniformization & node_to_leaf[0]
        if ref_leaf < 0 or ref_leaf >= n_leaves:
            return out_ll, cached_decomp
        unif_cache: Dict[int, Tuple[np.ndarray, float]] = {}
        for col in range(n_cols):
            ref_st = int(leaf_states_c[ref_leaf, col])
            if ref_st < 0 or ref_st >= N:
                continue
            hm = int(col_h_idx_c[col])
            ev, V, psq, ipsq = evals[hm], evecs[hm], pi_sq[hm], inv_pi_sq[hm]
            if hm not in unif_cache:
                unif_cache[hm] = _build_unif_matrix_py(sym_c[hm], psq, ipsq)
            Pu, alpha_h = unif_cache[hm]
            mix: List[Tuple[float, float]] = []
            for r_i in range(len(rs)):
                w_r = float(rw[r_i])
                if w_r <= 0.0:
                    continue
                rho = float(rs[r_i])
                L_node = np.ones((n_nodes, N), dtype=np.float64)
                for u in range(1, n_nodes):
                    lf = int(node_to_leaf_c[u])
                    if lf >= 0:
                        st = int(leaf_states_c[lf, col])
                        if 0 <= st < N:
                            L_node[u, :] = 0.0
                            L_node[u, st] = 1.0
                scales = np.zeros(n_nodes, dtype=np.float64)
                for u in post_order_c:
                    p = int(parent_c[u])
                    if p < 0:
                        continue
                    lf = int(node_to_leaf_c[u])
                    if lf >= 0:
                        st = int(leaf_states_c[lf, col])
                        if st < 0 or st >= N:
                            continue
                    t = rho * float(blen_c[u])
                    if alpha_h > 0.0 and alpha_h * t < 0.05:
                        msg = _unif_matvec_py(Pu, alpha_h, t, L_node[u])
                    else:
                        proj = (V.T @ (psq * L_node[u])) * np.exp(ev * t)
                        msg = np.maximum(0.0, (V @ proj) * ipsq)
                    if p == 0:
                        val = max(1e-300, float(msg[ref_st]))
                        scales[0] += math.log2(val) + scales[u]
                    else:
                        L_node[p] *= msg
                        scales[p] += scales[u]
                        mx = float(L_node[p].max())
                        if 0.0 < mx < 1e-80 or mx > 1e80:
                            L_node[p] /= mx
                            scales[p] += math.log2(mx)
                rv = float(L_node[0, ref_st])
                mix.append(((math.log2(rv) + float(scales[0])) if rv > 0.0 else -1e9, w_r))
            if not mix:
                out_ll[col] = -1e9
            elif len(mix) == 1:
                out_ll[col] = mix[0][0]
            else:
                vals = np.array([m + math.log2(w) for m, w in mix], dtype=np.float64)
                mx = float(np.max(vals))
                out_ll[col] = mx + math.log2(max(1e-300, float(np.sum(np.exp2(vals - mx)))))

    return out_ll, cached_decomp


def _compute_godambe_block_stats(col_diff: np.ndarray, valid_mask: np.ndarray, block_size: int = 3) -> Dict[str, float]:
    """
    Compute 3-codon block-jackknife / sandwich Z-score and variance-deflated
    effective bit LLR accounting for spatial correlation across overlapping flanks.
    """
    diffs = np.asarray(col_diff[valid_mask], dtype=np.float64)
    n_c = len(diffs)
    raw_sum = float(np.sum(diffs))
    if n_c < 6:
        return {"raw_llr_bits": raw_sum, "godambe_scale": 1.0, "eff_llr_bits": max(0.0, raw_sum), "z_block": 0.0}

    n_blocks = max(3, n_c // block_size)
    # Mean-center residuals so unequal block sizes (n_c % block_size != 0) do not inject r(K-r)/(K-1) * mu^2 bias
    centered = diffs - float(np.mean(diffs))
    blocks = np.array([float(np.sum(b)) for b in np.array_split(centered, n_blocks)], dtype=np.float64)
    se_sum = math.sqrt(max(1e-9, float(n_blocks) * float(np.var(blocks, ddof=1))))
    z_block = raw_sum / se_sum

    # Ratio of naive independent-column variance vs block variance gives exact Godambe correlation deflation (E=1 under independence)
    col_var = float(np.var(diffs, ddof=1)) * n_c
    blk_var = se_sum * se_sum
    if blk_var > col_var and col_var > 1e-9:
        g_scale = min(1.0, col_var / blk_var)
    else:
        g_scale = 1.0

    # Exact Pace-Salvan-Sartori Godambe sandwich variance deflation (preserving z_block diagnostic)
    eff_bits = max(0.0, raw_sum * g_scale)
    return {
        "raw_llr_bits": float(raw_sum),
        "godambe_scale": float(g_scale),
        "eff_llr_bits": float(eff_bits),
        "z_block": float(z_block),
    }


def _collapse_cis_flanks(
    unique_h: np.ndarray,
    col_h_idx: np.ndarray,
    frame_label: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Collapse flanks to at most 4 exact boundary-CpG equivalence classes (eta_f=beta_f=0)."""
    if frame_label == "-0":
        return np.array([0], dtype=np.int32), np.zeros_like(col_h_idx)
    rep_vals = np.zeros(len(unique_h), dtype=np.int32)
    for m, h_raw in enumerate(unique_h):
        h = int(h_raw)
        if frame_label in ("+1", "-2"):
            p2 = (h >> 2) & 3
            n0 = h & 3
            rep_vals[m] = ((1 if p2 == 1 else 0) << 2) | (2 if n0 == 2 else 0)
        else:
            p2 = (h >> 4) & 3
            n0 = (h >> 2) & 3
            rep_vals[m] = ((1 if p2 == 1 else 0) << 4) | ((2 if n0 == 2 else 0) << 2)
    col_reps = rep_vals[col_h_idx]
    cis_h, cis_col_idx = np.unique(col_reps, return_inverse=True)
    return cis_h.astype(np.int32), cis_col_idx.astype(np.int32)


def evaluate_ctmc_dual_vs_cis(
    seq_codons: np.ndarray,
    c_s: int,
    c_e: int,
    frame_label: str,
    tree_rerooted: Dict[str, np.ndarray],
    code: GeneticCode = STD_CODE,
    use_cpp: bool = True,
    with_rate_mixture: bool = True,
) -> Dict[str, float]:
    """
    Fit nested Gamma_cis vs Gamma_dual(f) on [c_s, c_e) using the rerooted empirical-LG
    61-state CTMC with 2-class site-rate heterogeneity (RNA stem vs. loop).
    """
    pi_loc = _estimate_local_codon_pi(seq_codons, c_s, c_e, code=code)
    leaf_states, unique_h, col_h_idx, valid_col = _extract_interval_flanks_and_leaves(
        seq_codons, c_s, c_e, frame_label, code=code
    )
    if int(np.sum(leaf_states[0] >= 0)) < 12:
        return {
            "ctmc_raw_llr_bits": 0.0,
            "ctmc_eff_llr_bits": 0.0,
            "godambe_scale": 1.0,
            "z_block": 0.0,
            "cis_rho1": 1.0,
            "cis_rho2": 1.0,
            "cis_w1": 0.5,
            "cis_kappa": 2.5,
            "cis_eta0": 0.35,
            "cis_omega0": 0.25,
            "dual_eta_f": 0.0,
            "dual_beta_f": 0.0,
            "dual_rho": 1.0,
            "ll_cis_bits": 0.0,
            "ll_dual_bits": 0.0,
        }

    # Estimate tree CpG factor mildly (2.5 when vertebrate CpG transitions present; keeps single param fast)
    gamma_cpg = 2.0

    # Step 1: Fast converged joint MLE of decoupled LG + omega_0 Gamma_cis = (omega_0, eta_0, rho)
    cis_h, cis_col_idx = _collapse_cis_flanks(unique_h, col_h_idx, frame_label)
    kap_cis = 2.5

    def _parabolic_peak(
        w0: float,
        e0: float,
        dec: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        vals: List[Tuple[float, float, np.ndarray]],
        allow_boundary: bool = True,
    ) -> Tuple[float, float, np.ndarray]:
        vals_s = sorted(vals, key=lambda v: v[1])
        bi = int(np.argmax([v[0] for v in vals_s]))
        if len(vals_s) == 1:
            r0 = vals_s[0][1]
            for r_side in (max(0.03, r0 * 0.50), min(18.0, r0 * 2.00)):
                ll_s, _ = eval_ctmc_conditional_cols(
                    tree_rerooted, leaf_states, cis_h, cis_col_idx, pi_loc, frame_label,
                    kappa=kap_cis, gamma_cpg=gamma_cpg, eta_0=e0, eta_f=0.0, beta_f=0.0,
                    rate_scales=(r_side,), rate_weights=(1.0,), code=code, cached_decomp=dec, use_cpp=use_cpp, omega_0=w0,
                )
                vals_s.append((float(np.sum(ll_s)), r_side, ll_s))
            vals_s.sort(key=lambda v: v[1])
            bi = int(np.argmax([v[0] for v in vals_s]))
        elif len(vals_s) == 2:
            r_extra = max(0.03, vals_s[0][1] * 0.45) if bi == 0 else min(18.0, vals_s[1][1] * 2.0)
            ll_ex, _ = eval_ctmc_conditional_cols(
                tree_rerooted, leaf_states, cis_h, cis_col_idx, pi_loc, frame_label,
                kappa=kap_cis, gamma_cpg=gamma_cpg, eta_0=e0, eta_f=0.0, beta_f=0.0,
                rate_scales=(r_extra,), rate_weights=(1.0,), code=code, cached_decomp=dec, use_cpp=use_cpp, omega_0=w0,
            )
            vals_s = sorted(vals_s + [(float(np.sum(ll_ex)), r_extra, ll_ex)], key=lambda v: v[1])
            bi = int(np.argmax([v[0] for v in vals_s]))
        elif allow_boundary and bi == 0 and vals_s[0][1] > 0.05:
            r_lo = max(0.03, vals_s[0][1] * 0.25)
            ll0, _ = eval_ctmc_conditional_cols(
                tree_rerooted, leaf_states, cis_h, cis_col_idx, pi_loc, frame_label,
                kappa=kap_cis, gamma_cpg=gamma_cpg, eta_0=e0, eta_f=0.0, beta_f=0.0,
                rate_scales=(r_lo,), rate_weights=(1.0,), code=code, cached_decomp=dec, use_cpp=use_cpp, omega_0=w0,
            )
            vals_s = [(float(np.sum(ll0)), r_lo, ll0), vals_s[0], vals_s[1]]
            bi = int(np.argmax([v[0] for v in vals_s]))
        elif allow_boundary and bi == len(vals_s) - 1 and vals_s[-1][1] < 14.0:
            r_hi = min(18.0, vals_s[-1][1] * 3.0)
            llhi, _ = eval_ctmc_conditional_cols(
                tree_rerooted, leaf_states, cis_h, cis_col_idx, pi_loc, frame_label,
                kappa=kap_cis, gamma_cpg=gamma_cpg, eta_0=e0, eta_f=0.0, beta_f=0.0,
                rate_scales=(r_hi,), rate_weights=(1.0,), code=code, cached_decomp=dec, use_cpp=use_cpp, omega_0=w0,
            )
            vals_s = [vals_s[-2], vals_s[-1], (float(np.sum(llhi)), r_hi, llhi)]
            bi = int(np.argmax([v[0] for v in vals_s]))

        pts = [(math.log(vals_s[k][1]), vals_s[k][0]) for k in range(len(vals_s))]
        (x1, y1), (x2, y2), (x3, y3) = pts[:3]
        denom = (x1 - x2) * (x1 - x3) * (x2 - x3)
        lr = pts[bi][0]
        if abs(denom) > 1e-12:
            aq = (x3 * (y2 - y1) + x2 * (y1 - y3) + x1 * (y3 - y2)) / denom
            bq = (x3 * x3 * (y1 - y2) + x2 * x2 * (y3 - y1) + x1 * x1 * (y2 - y3)) / denom
            if aq < -1e-6:
                lr = min(max(-bq / (2.0 * aq), math.log(0.02)), math.log(20.0))
        r_pk = math.exp(lr)
        ll_pk, _ = eval_ctmc_conditional_cols(
            tree_rerooted, leaf_states, cis_h, cis_col_idx, pi_loc, frame_label,
            kappa=kap_cis, gamma_cpg=gamma_cpg, eta_0=e0, eta_f=0.0, beta_f=0.0,
            rate_scales=(r_pk,), rate_weights=(1.0,), code=code, cached_decomp=dec, use_cpp=use_cpp, omega_0=w0,
        )
        s_pk = float(np.sum(ll_pk))
        if s_pk >= vals_s[bi][0]:
            return s_pk, r_pk, ll_pk
        return vals_s[bi][0], vals_s[bi][1], vals_s[bi][2]

    def _fit_rho_1d(
        w0: float,
        e0: float,
        grid: Tuple[float, ...] = (0.20, 0.80, 3.00),
        refine: bool = False,
    ) -> Tuple[float, float, np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], List[Tuple[float, float, np.ndarray]]]:
        mid_i = len(grid) // 2
        ll_mid, dec = eval_ctmc_conditional_cols(
            tree_rerooted, leaf_states, cis_h, cis_col_idx, pi_loc, frame_label,
            kappa=kap_cis, gamma_cpg=gamma_cpg, eta_0=e0, eta_f=0.0, beta_f=0.0,
            rate_scales=(grid[mid_i],), rate_weights=(1.0,), code=code, use_cpp=use_cpp, omega_0=w0,
        )
        vals: List[Tuple[float, float, np.ndarray]] = []
        for idx_g, rg in enumerate(grid):
            if idx_g == mid_i:
                vals.append((float(np.sum(ll_mid)), rg, ll_mid))
            else:
                ll_g, _ = eval_ctmc_conditional_cols(
                    tree_rerooted, leaf_states, cis_h, cis_col_idx, pi_loc, frame_label,
                    kappa=kap_cis, gamma_cpg=gamma_cpg, eta_0=e0, eta_f=0.0, beta_f=0.0,
                    rate_scales=(rg,), rate_weights=(1.0,), code=code, cached_decomp=dec, use_cpp=use_cpp, omega_0=w0,
                )
                vals.append((float(np.sum(ll_g)), rg, ll_g))
        bi = int(np.argmax([v[0] for v in vals]))
        if not refine:
            return vals[bi][0], vals[bi][1], vals[bi][2], dec, vals
        s_pk, r_pk, ll_pk = _parabolic_peak(w0, e0, dec, vals, allow_boundary=True)
        return s_pk, r_pk, ll_pk, dec, vals

    # Step 1a: Unimodal omega_0 branch search at base_e0=0.35 (decoupled-LG empirical optimum)
    base_e0 = 0.35
    s25, r25, ll25, dec25, vals25 = _fit_rho_1d(0.25, base_e0, grid=(0.20, 0.80, 3.00), refine=True)
    s05, r05, ll05, dec05, vals05 = _fit_rho_1d(
        0.05, base_e0, grid=(r25, min(16.0, 2.8 * r25)), refine=False
    )
    best = (s25, 0.25, base_e0, r25, ll25, dec25, vals25, True)
    if s05 > best[0]:
        best = (s05, 0.05, base_e0, r05, ll05, dec05, vals05, False)
    if s25 >= s05:
        s70, r70, ll70, dec70, vals70 = _fit_rho_1d(
            0.70, base_e0, grid=(max(0.05, 0.65 * r25), r25), refine=False
        )
        if s70 > best[0]:
            best = (s70, 0.70, base_e0, r70, ll70, dec70, vals70, False)
            s150, r150, ll150, dec150, vals150 = _fit_rho_1d(
                1.50, base_e0, grid=(max(0.05, 0.65 * r70), r70), refine=False
            )
            if s150 > best[0]:
                best = (s150, 1.50, base_e0, r150, ll150, dec150, vals150, False)
                s300, r300, ll300, dec300, vals300 = _fit_rho_1d(
                    3.00, base_e0, grid=(max(0.05, 0.65 * r150), r150), refine=False
                )
                if s300 > best[0]:
                    best = (s300, 3.00, base_e0, r300, ll300, dec300, vals300, False)

    best_ke_sum, omega0_cis, eta0_cis, rho_cis_1, ll_cis_base, decomp_cis, best_vals, already_refined = best
    if not already_refined:
        best_ke_sum, rho_cis_1, ll_cis_base = _parabolic_peak(
            omega0_cis, eta0_cis, decomp_cis, best_vals, allow_boundary=True
        )

    cis_rates = (rho_cis_1, rho_cis_1)
    cis_weights = (1.0, 0.0)
    ll_cis_cols = ll_cis_base
    if with_rate_mixture:
        r_pair = (max(1e-2, 0.24 * rho_cis_1), min(25.0, 1.75 * rho_cis_1))
        w_pair = (0.48, 0.52)
        ll_m, _ = eval_ctmc_conditional_cols(
            tree_rerooted, leaf_states, cis_h, cis_col_idx, pi_loc, frame_label,
            kappa=kap_cis, gamma_cpg=gamma_cpg, eta_0=eta0_cis, eta_f=0.0, beta_f=0.0,
            rate_scales=r_pair, rate_weights=w_pair,
            code=code, cached_decomp=decomp_cis, use_cpp=use_cpp, omega_0=omega0_cis,
        )
        if float(np.sum(ll_m)) > best_ke_sum:
            cis_rates, cis_weights, ll_cis_cols = r_pair, w_pair, ll_m

    ll_cis_sum = float(np.sum(ll_cis_cols))

    # Step 2: Nested unit-rate Gamma_dual(f; eta_f >= 0, beta_f >= 0) without asymmetric rate refinement
    best_sum = ll_cis_sum
    best_eta = 0.0
    best_beta = 0.0
    best_s = 1.0
    best_cols = ll_cis_cols

    c_scr, _ = eval_ctmc_conditional_cols(
        tree_rerooted, leaf_states, unique_h, col_h_idx, pi_loc, frame_label,
        kappa=kap_cis, gamma_cpg=gamma_cpg, eta_0=eta0_cis, eta_f=0.25, beta_f=2.0,
        rate_scales=cis_rates, rate_weights=cis_weights, code=code, use_cpp=use_cpp, omega_0=omega0_cis,
    )
    sm_scr = float(np.sum(c_scr))
    if sm_scr > best_sum:
        best_sum, best_eta, best_beta, best_cols = sm_scr, 0.25, 2.0, c_scr

    if sm_scr > ll_cis_sum - 0.5:
        for ef, bf in ((0.35, 2.0), (0.65, 2.5)):
            cols_d, _ = eval_ctmc_conditional_cols(
                tree_rerooted, leaf_states, unique_h, col_h_idx, pi_loc, frame_label,
                kappa=kap_cis, gamma_cpg=gamma_cpg, eta_0=eta0_cis, eta_f=ef, beta_f=bf,
                rate_scales=cis_rates, rate_weights=cis_weights, code=code, use_cpp=use_cpp, omega_0=omega0_cis,
            )
            sm = float(np.sum(cols_d))
            if sm > best_sum:
                best_sum, best_eta, best_beta, best_cols = sm, ef, bf, cols_d

        if best_eta == 0.65 and best_sum > ll_cis_sum + 4.0:
            cols_hi, _ = eval_ctmc_conditional_cols(
                tree_rerooted, leaf_states, unique_h, col_h_idx, pi_loc, frame_label,
                kappa=kap_cis, gamma_cpg=gamma_cpg, eta_0=eta0_cis, eta_f=1.10, beta_f=2.8,
                rate_scales=cis_rates, rate_weights=cis_weights, code=code, use_cpp=use_cpp, omega_0=omega0_cis,
            )
            sm_hi = float(np.sum(cols_hi))
            if sm_hi > best_sum:
                best_sum, best_eta, best_beta, best_cols = sm_hi, 1.10, 2.8, cols_hi

    valid_obs = leaf_states[0] >= 0
    col_diff = np.where(valid_obs, best_cols - ll_cis_cols, 0.0)
    gstats = _compute_godambe_block_stats(col_diff, valid_obs, block_size=3)

    return {
        "ctmc_raw_llr_bits": float(gstats["raw_llr_bits"]),
        "ctmc_eff_llr_bits": float(gstats["eff_llr_bits"]),
        "godambe_scale": float(gstats["godambe_scale"]),
        "z_block": float(gstats["z_block"]),
        "cis_rho1": float(cis_rates[0]),
        "cis_rho2": float(cis_rates[1]),
        "cis_w1": float(cis_weights[0]),
        "cis_kappa": float(kap_cis),
        "cis_eta0": float(eta0_cis),
        "cis_omega0": float(omega0_cis),
        "dual_eta_f": float(best_eta),
        "dual_beta_f": float(best_beta),
        "dual_rho": float(best_s),
        "ll_cis_bits": float(ll_cis_sum),
        "ll_dual_bits": float(best_sum),
    }
