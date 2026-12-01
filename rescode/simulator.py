"""
Adversarial Synthetic-Genome & Evolutionary Simulator for RESCODE Calibration.

Generates controlled multi-species alignments across four competing grammars:
  - Gamma_0: Neutral single-frame evolution (varying GC3 and d_4D)
  - Gamma_cis: Adversarial frame-symmetric cis-RNA/DNA constraint null
    (strong 4D conservation boost delta_4D in [+0.20, +0.40] with symmetric
    or slightly elevated sequence freezing, zero true alternative-frame coding)
  - Gamma_dual: Genuine coupled multi-frame overprinting across frames (+1/+2/-0/-1/-2),
    lengths (25-150 aa), and divergence depths (d_4D in [0.15, 3.0]), plus pure +1
    shadowing stress tests
  - Gamma_code: Sense-to-stop, stop-to-sense, sense-to-sense, and +1 frameshift benchmarks
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from rescode.genetics import (
    ALT_FRAMES,
    BASES,
    CODONS,
    CODON_TO_IDX,
    FRAME_TO_ID,
    GeneticCode,
    STANDARD_TABLE_STR,
    STD_CODE,
    revcomp_codon_idx,
)


def _gc3_codon_probs(gc3: float, code: GeneticCode = STD_CODE) -> np.ndarray:
    """Return codon probability vector over 64 codons matching target GC3."""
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


def _sample_f0_sequence(
    n_cod: int,
    gc3: float,
    rng: np.random.Generator,
    code: GeneticCode = STD_CODE,
) -> np.ndarray:
    """Sample a random Frame-0 sense sequence of length n_cod."""
    sense_codons = np.array([i for i in range(64) if not code.stop_mask[i]], dtype=np.int32)
    # Draw uniform AAs then GC3-weighted synonymous codons
    sense_aas = [aa for aa in code.aa_to_codons if aa != "*"]
    q = _gc3_codon_probs(gc3, code)
    out = np.empty(n_cod, dtype=np.int32)
    for t in range(n_cod):
        aa = sense_aas[int(rng.integers(len(sense_aas)))]
        idxs = code.aa_to_codons[aa]
        probs = np.array([q[i] for i in idxs], dtype=np.float64)
        probs /= probs.sum()
        out[t] = int(rng.choice(idxs, p=probs))
    return out


def _alt_aa_at(c_t: int, b_adj: int, frame_label: str, code: GeneticCode) -> str:
    if frame_label == "-0":
        return code.aa_by_idx[revcomp_codon_idx(c_t)]
    if frame_label == "+1":
        return code.aa_by_idx[((c_t & 15) << 2) | b_adj]
    if frame_label == "-2":
        return code.aa_by_idx[revcomp_codon_idx(((c_t & 15) << 2) | b_adj)]
    if frame_label == "+2":
        return code.aa_by_idx[(b_adj << 4) | (c_t >> 2)]
    if frame_label == "-1":
        return code.aa_by_idx[revcomp_codon_idx((b_adj << 4) | (c_t >> 2))]
    raise ValueError(frame_label)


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
    Simulate an aligned species x codon matrix (row 0 = reference) under:
      - 'gamma0': strictly single-frame Frame-0 protein evolution
      - 'gamma_cis': single-frame evolution PLUS strong frame-symmetric cis-RNA/DNA
        nucleotide constraint inside [ov_start, ov_end) preserving ~cis_conserve_prob
        of bases/4D sites symmetrically across all frames
      - 'gamma_dual': coupled dual-frame overprinting inside [ov_start, ov_end) in
        `frame_label`, purifying Frame-f stops AND preferring Frame-f AA preservation
    """
    if rng is None:
        rng = np.random.default_rng(123)

    q = _gc3_codon_probs(gc3, code)
    sense_aas = [aa for aa in code.aa_to_codons if aa != "*"]
    fr_id = FRAME_TO_ID[frame_label]
    ps = code.pair_stop[fr_id]

    # Build ancestor sequence
    anc = _sample_f0_sequence(n_cod_total, gc3, rng, code)

    if mode == "gamma_dual":
        # Enforce stop-free ancestor in [ov_start, ov_end) via greedy resampling
        for t in range(ov_start, ov_end - 1):
            c1, c2 = int(anc[t]), int(anc[t + 1])
            if ps[c1, c2]:
                # Try synonymous replacements of c2, then c1, then change AA
                fixed = False
                for cand in code.aa_to_codons[code.aa_by_idx[c2]]:
                    if not ps[c1, cand]:
                        anc[t + 1] = cand
                        fixed = True
                        break
                if not fixed:
                    for _ in range(30):
                        aa_new = sense_aas[int(rng.integers(len(sense_aas)))]
                        cand = code.aa_to_codons[aa_new][0]
                        if not ps[c1, cand]:
                            anc[t + 1] = cand
                            fixed = True
                            break
        if frame_label == "-0":
            for t in range(ov_start, ov_end):
                if code.single_stop_m0[int(anc[t])]:
                    for _ in range(20):
                        aa_new = sense_aas[int(rng.integers(len(sense_aas)))]
                        cand = code.aa_to_codons[aa_new][0]
                        if not code.single_stop_m0[cand]:
                            anc[t] = cand
                            break

    # Star-plus-subclade phylogeny: independent evolutionary turnover rates
    syn_mut_prob = 1.0 - math.exp(-d_4d)
    mat = np.empty((n_species, n_cod_total), dtype=np.int32)

    for s in range(n_species):
        # Reference (s=0) gets slightly lower divergence from ancestor to mirror tree root-to-tip
        p_syn = 0.55 * syn_mut_prob if s == 0 else syn_mut_prob
        p_aa = 0.55 * f0_aa_div if s == 0 else f0_aa_div
        row = anc.copy()

        for t in range(n_cod_total):
            c_anc = int(anc[t])
            aa_anc = code.aa_by_idx[c_anc]
            in_ov = ov_start <= t < ov_end

            if mode == "gamma_cis" and in_ov:
                # Cis constraint freezes DNA with probability cis_conserve_prob
                if rng.random() < cis_conserve_prob:
                    continue

            # Frame-0 AA evolution
            target_aa = aa_anc
            if rng.random() < p_aa:
                # Conservative-ish non-stop AA change (exclude M/W rarely)
                target_aa = sense_aas[int(rng.integers(len(sense_aas)))]

            syns = code.aa_to_codons[target_aa]
            probs = np.array([q[i] for i in syns], dtype=np.float64)
            probs /= probs.sum()

            if target_aa == aa_anc:
                if rng.random() < p_syn:
                    c_new = int(rng.choice(syns, p=probs))
                else:
                    c_new = c_anc
            else:
                c_new = int(rng.choice(syns, p=probs))

            if mode == "gamma_dual" and in_ov:
                # Apply dual-frame purifying selection on BOTH overlapping Frame-f codons
                # touching c_t (preserving Frame-f amino acids & avoiding Frame-f stops)
                prev_c = int(row[t - 1]) if t > 0 else 0
                next_c_anc = int(anc[t + 1]) if t + 1 < n_cod_total else 0
                prev_c_anc = int(anc[t - 1]) if t > 0 else 0

                def _both_alt_aas(c_val: int, p_val: int, n_val: int):
                    if frame_label == "-0":
                        return (_alt_aa_at(c_val, 0, "-0", code), "")
                    if frame_label in ("+1", "-2"):
                        return (
                            _alt_aa_at(p_val, c_val >> 4, frame_label, code),
                            _alt_aa_at(c_val, n_val >> 4, frame_label, code),
                        )
                    # +2 or -1
                    return (
                        _alt_aa_at(c_val, p_val & 3, frame_label, code),
                        _alt_aa_at(n_val, c_val & 3, frame_label, code),
                    )

                alt_l_anc, alt_r_anc = _both_alt_aas(c_anc, prev_c_anc, next_c_anc)

                valid_cands = []
                pres_cands = []
                for cand in syns:
                    st_prev = (t > ov_start) and bool(ps[prev_c, cand])
                    st_m0 = (frame_label == "-0") and bool(code.single_stop_m0[cand])
                    if st_prev or st_m0:
                        continue
                    valid_cands.append(cand)
                    al, ar = _both_alt_aas(cand, prev_c, next_c_anc)
                    if al == alt_l_anc and ar == alt_r_anc:
                        pres_cands.append(cand)

                if pres_cands and rng.random() < 0.85:
                    if c_new not in pres_cands:
                        p_pr = np.array([q[i] for i in pres_cands], dtype=np.float64)
                        p_pr /= p_pr.sum()
                        c_new = int(rng.choice(pres_cands, p=p_pr))
                elif valid_cands and c_new not in valid_cands:
                    p_va = np.array([q[i] for i in valid_cands], dtype=np.float64)
                    p_va /= p_va.sum()
                    c_new = int(rng.choice(valid_cands, p=p_va))
                elif not valid_cands and target_aa != aa_anc:
                    c_new = c_anc

            row[t] = c_new

        # Final forward pass cleanup for gamma_dual so boundary stops are purged
        if mode == "gamma_dual":
            for t in range(ov_start, ov_end - 1):
                c1, c2 = int(row[t]), int(row[t + 1])
                if ps[c1, c2]:
                    for cand in code.aa_to_codons[code.aa_by_idx[c2]]:
                        if not ps[c1, cand]:
                            row[t + 1] = cand
                            break
        mat[s] = row

    return mat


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
    for validating Gamma_code (sense->stop, stop->sense, sense->sense, +1 fs, canonical).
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
        for _ in range(gene_len):
            aa = sense_aas[int(rng.integers(len(sense_aas)))]
            syns = STD_CODE.aa_to_codons[aa]
            if mode == "sense_to_stop" and aa == STANDARD_TABLE_STR[target_codon] and len(syns) > 1:
                # 99% purged internally
                syns2 = [i for i in syns if CODONS[i] != target_codon]
                if rng.random() < 0.01:
                    c_idx = CODON_TO_IDX[target_codon]
                else:
                    probs = np.array([q[i] for i in syns2])
                    probs /= probs.sum()
                    c_idx = int(rng.choice(syns2, p=probs))
            else:
                probs = np.array([q[i] for i in syns])
                probs /= probs.sum()
                c_idx = int(rng.choice(syns, p=probs))

            if mode == "stop_to_sense" and g < int(0.45 * n_genes) and rng.random() < 0.015:
                c_str = target_codon
                cods.append(c_str)
                ref_aas.append(alt_aa)
            elif mode == "frameshift_plus1" and rng.random() < 0.008:
                # Insert +1 frameshift at target_codon
                cods.append(target_codon)
                ref_aas.append(STANDARD_TABLE_STR[target_codon])
            else:
                c_str = CODONS[c_idx]
                cods.append(c_str)
                ref_aas.append(STANDARD_TABLE_STR[c_str])

        # Terminal codon + 40 nt downstream
        if mode == "sense_to_stop" and rng.random() < 0.22:
            term = target_codon
            dn_tail = "".join(BASES[int(rng.integers(4))] for _ in range(4)) + "TTTTTT" + "".join(
                BASES[int(rng.integers(4))] for _ in range(30)
            )
        else:
            term = ["TAA", "TAG", "TGA"][int(rng.integers(3))]
            dn_tail = "".join(BASES[int(rng.integers(4))] for _ in range(40))

        # Build synchronized DNA and BTOP string encoding any internal stop/sense/fs events
        dna_chunks = []
        btop_toks = []
        run = 0
        for pos_i, (c_str, r_aa) in enumerate(zip(cods, ref_aas)):
            if mode == "sense_to_sense" and c_str == target_codon:
                r_aa = alt_aa
            std_aa = STANDARD_TABLE_STR[c_str]
            if mode == "frameshift_plus1" and c_str == target_codon and 15 <= pos_i < gene_len - 15:
                if run > 0:
                    btop_toks.append(str(run))
                    run = 0
                btop_toks.append("\\-")
                # Insert 1 extra nucleotide right after target_codon so dna[nt:nt+3] == target_codon
                dna_chunks.append(c_str)
                dna_chunks.append("A" if c_str[-1] != "A" else "G")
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
