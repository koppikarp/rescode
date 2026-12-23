"""
Unified 64-Codon Symbol-Table Perturbation MDL Engine (Gamma_code vs Gamma_0).

Aligns raw genomic contigs directly in 6 frames against a reviewed reference proteome
(UniProtKB/Swiss-Prot) via DIAMOND blastx (-F 15) and scores all four decoding-table
perturbations in a single MDL bit-savings currency:
  1. Sense-to-stop reassignments (e.g. Tardisphaera CGA -> *)
  2. Stop-to-sense reassignments (e.g. Mycoplasma TGA -> W, Gracilibacteria TGA -> G,
     Methanosarcina TAG -> Pyl, recoded phage TAG -> Q)
  3. Sense-to-sense reassignments
  4. Codon-specific +1 / -1 programmed frameshifting (e.g. TANB77 CGG +1)
Together with whole-genome 6-frame ORF restoration MDL and downstream terminator / +4 entropy.
"""
from __future__ import annotations

import gzip
import math
import os
import re
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

from rescode.genetics import (
    AA_LIST,
    AA_TO_INT,
    CODONS,
    CODON_TO_IDX,
    LG_PI,
    PROK_STARTS,
    STANDARD_TABLE_STR,
    lg_transition_matrix,
    revcomp,
)

VALID_BASES = set("ACGT")
STOPS_STD = {"TAA", "TAG", "TGA"}
BS = chr(92)
BTOP_RE = re.compile(r"(\d+|\\-|/-|[A-Z*-]{2})")

# Precompute binned evolutionary LG mixture log2-likelihood tables for pident 30..100 (5% bins)
_PIDENT_BINS = np.arange(30.0, 101.0, 5.0, dtype=np.float64)  # 15 bins
_N_PBINS = len(_PIDENT_BINS)
_LG_EPS = 0.05
_LOG2_PI_LG = np.log2(np.maximum(LG_PI, 1e-12))
_LOG2_M_LG = np.zeros((_N_PBINS, 20, 20), dtype=np.float64)  # [bin, anc_aa, obs_aa]
for _bi, _pid in enumerate(_PIDENT_BINS):
    _pid_frac = min(max(_pid / 100.0, 0.25), 0.96)
    _t = -0.85 * math.log(max((_pid_frac - 0.05) / 0.95, 0.15))
    _p_lg = lg_transition_matrix(_t)
    _mix = (1.0 - _LG_EPS) * _p_lg + _LG_EPS * LG_PI[None, :]
    _LOG2_M_LG[_bi] = np.log2(np.maximum(_mix, 1e-12))

# Precomputed canonical AA integer index for all 64 codons (-1 for stops)
_STD_AA_INT = np.array(
    [-1 if STANDARD_TABLE_STR[c] == "*" else AA_TO_INT[STANDARD_TABLE_STR[c]] for c in CODONS],
    dtype=np.int32,
)


def _pident_to_bin(pident: float) -> int:
    idx = int(round((min(max(pident, 30.0), 100.0) - 30.0) / 5.0))
    return min(max(idx, 0), _N_PBINS - 1)


def read_fasta_any(path: str | Path) -> Dict[str, str]:
    """Read plain or .gz FASTA into {seq_id: UPPERCASE_SEQ}."""
    p = str(path)
    op = gzip.open if p.endswith(".gz") else open
    seqs: Dict[str, str] = {}
    name: Optional[str] = None
    chunks: List[str] = []
    with op(p, "rt", errors="ignore") as f:
        for line in f:
            if line.startswith(">"):
                if name is not None:
                    seqs[name] = "".join(chunks).upper()
                name = line[1:].strip().split()[0]
                chunks = []
            else:
                chunks.append(line.strip())
    if name is not None:
        seqs[name] = "".join(chunks).upper()
    return seqs


def run_batched_diamond_blastx(
    fasta_items: Sequence[Tuple[str, str | Path]] | None,
    db_dmnd: str | Path,
    out_tsv: str | Path,
    threads: int = 8,
    fast_mode: bool = True,
    multi_fasta_gz: Optional[str | Path] = None,
    evalue: str = "1e-10",
    force: bool = False,
) -> Path:
    """
    Run a single batched DIAMOND blastx (-F 15 --range-culling -k 1 --query-gencode 11)
    either from a list of (genome_id, fna_path) pairs (prefixing contigs with `{id}__`)
    or directly from a multi-FASTA file (e.g., INPHARED phages).
    Caches output at `out_tsv`.
    """
    out_p = Path(out_tsv)
    if out_p.exists() and out_p.stat().st_size > 0 and not force:
        return out_p
    out_p.parent.mkdir(parents=True, exist_ok=True)

    tmp_fa = None
    if multi_fasta_gz is not None:
        query_arg = str(multi_fasta_gz)
    else:
        assert fasta_items is not None
        tf = tempfile.NamedTemporaryFile(mode="w", suffix=".fna", delete=False)
        tmp_fa = tf.name
        try:
            for gid, fpath in fasta_items:
                p = str(fpath)
                if not os.path.exists(p):
                    continue
                op = gzip.open if p.endswith(".gz") else open
                with op(p, "rt", errors="ignore") as gf:
                    for line in gf:
                        if line.startswith(">"):
                            ctg = line[1:].strip().split()[0]
                            tf.write(f">{gid}__{ctg}\n")
                        else:
                            tf.write(line)
        finally:
            tf.close()
        query_arg = tmp_fa

    try:
        cmd = [
            "diamond",
            "blastx",
            "-d",
            str(db_dmnd),
            "-q",
            query_arg,
            "-F",
            "15",
            "--query-gencode",
            "11",
            "--range-culling",
            "-k",
            "1",
            "--evalue",
            str(evalue),
            "--threads",
            str(threads),
            "--quiet",
            "--outfmt",
            "6",
            "qseqid",
            "sseqid",
            "pident",
            "length",
            "qstart",
            "qend",
            "sstart",
            "send",
            "slen",
            "evalue",
            "bitscore",
            "qframe",
            "qseq",
            "btop",
            "-o",
            str(out_p),
        ]
        if fast_mode:
            cmd.append("--fast")
        subprocess.run(cmd, check=True)
    finally:
        if tmp_fa and os.path.exists(tmp_fa):
            os.remove(tmp_fa)
    return out_p


def parse_diamond_hits_grouped(
    tsv_path: str | Path,
    split_prefix: bool = True,
) -> Dict[str, List[dict]]:
    """
    Parse DIAMOND blastx outfmt 6 TSV into {genome_or_seq_id: [hit_dicts]}.
    If split_prefix=True, expects qseqid `{gid}__{contig}`.
    """
    hits_by_id: Dict[str, List[dict]] = defaultdict(list)
    with open(tsv_path, "rt", errors="ignore") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 14:
                continue
            if split_prefix and "__" in p[0]:
                gid, ctg = p[0].split("__", 1)
            else:
                gid, ctg = p[0], p[0]
            hits_by_id[gid].append(
                {
                    "contig": ctg,
                    "sseqid": p[1],
                    "pident": float(p[2]),
                    "aln_len": int(p[3]),
                    "qstart": int(p[4]),
                    "qend": int(p[5]),
                    "sstart": int(p[6]),
                    "send": int(p[7]),
                    "slen": int(p[8]),
                    "evalue": float(p[9]),
                    "bitscore": float(p[10]),
                    "qframe": int(p[11]),
                    "qseq": p[12],
                    "btop": p[13],
                }
            )
    return hits_by_id


def _max_homopolymer_around(dna: str, pos: int) -> Tuple[str, int]:
    n = len(dna)
    best_b, best_l = "", 0
    for p in range(max(0, pos - 2), min(n, pos + 3)):
        b = dna[p]
        if b not in VALID_BASES:
            continue
        l = p
        while l > 0 and dna[l - 1] == b:
            l -= 1
        r = p
        while r + 1 < n and dna[r + 1] == b:
            r += 1
        run = r - l + 1
        if run > best_l:
            best_l = run
            best_b = b
    return best_b, best_l


def compute_orf_restoration_stats(
    contigs: Dict[str, str],
    extra_stop: Optional[str] = None,
    min_aa: int = 60,
) -> Dict[str, float]:
    """
    Compute 6-frame ORF length distribution under standard stops vs {standard + extra_stop}.
    Measures median ORF length (>= min_aa) and total ORF count.
    """
    stops = set(STOPS_STD)
    if extra_stop:
        stops.add(extra_stop)
    lengths: List[int] = []
    for seq in contigs.values():
        if len(seq) < 3 * min_aa:
            continue
        for strand_seq in (seq, revcomp(seq)):
            L = len(strand_seq)
            for frame in range(3):
                in_orf = False
                start_pos = 0
                for p in range(frame, L - 2, 3):
                    cod = strand_seq[p : p + 3]
                    if cod in stops:
                        if in_orf:
                            aa_len = (p - start_pos) // 3
                            if aa_len >= min_aa:
                                lengths.append(aa_len)
                            in_orf = False
                    elif not in_orf and cod in PROK_STARTS:
                        in_orf = True
                        start_pos = p
    if not lengths:
        return {"n_orfs": 0, "median_aa": 0.0, "mean_aa": 0.0}
    arr = np.array(lengths, dtype=np.float64)
    return {
        "n_orfs": int(len(arr)),
        "median_aa": float(np.median(arr)),
        "mean_aa": float(np.mean(arr)),
    }


def _binom_one_sided_llr_bits(k: int, n: int, p0: float, greater: bool = True) -> float:
    """Exact Binomial log2-likelihood ratio in bits for H1: p > p0 (or p < p0)."""
    if n <= 0:
        return 0.0
    p0 = min(max(p0, 1e-7), 1.0 - 1e-7)
    phat = min(max(k / n, 1e-7), 1.0 - 1e-7)
    if greater and phat <= p0:
        return 0.0
    if (not greater) and phat >= p0:
        return 0.0
    llr_nat = (k * math.log(phat / p0)) + ((n - k) * math.log((1.0 - phat) / (1.0 - p0)))
    return max(0.0, llr_nat / math.log(2.0))


def score_genome_code_residuals(
    gid: str,
    hits: List[dict],
    contigs: Optional[Dict[str, str]] = None,
    min_aligned_codons: int = 3000,
) -> Dict[str, object]:
    """
    Composition-invariant, homopolymer-masked evolutionary likelihood & conditional
    decoding-table residual engine (RESCODE v2 Gamma_code vs Gamma_0).

    Evaluates four strictly conditional, non-double-counting channels:
      1. Sense->Stop (c -> *): Disjoint C-terminal capture (Event A) + premature
         truncation (Event B) against c's own interior rate + internal LG bleed-through
         likelihood against canonical AA conservation (Event C).
      2. Stop->Sense (s -> a): Evolutionary LG mixture likelihood ratio over background
         LG stationary frequencies across internal stop codons (no arbitrary gene bonuses).
      3. Sense->Sense (c -> a'): Evolutionary LG mixture likelihood ratio over canonical
         C_0(c) across conserved internal sites (length- and GC3-invariant).
      4. Programmed Frameshift (+1/-1 at c): Homopolymer-masked (>= 4 nt) per-occurrence
         slip-rate Binomial LLR against genome-wide non-homopolymer indel rate plus
         post-slip conserved amino-acid specificity.
    """
    hits_sorted = sorted(hits, key=lambda h: h["bitscore"], reverse=True)
    kept_hits: List[dict] = []
    intervals_by_cs: Dict[Tuple[str, str], List[Tuple[int, int]]] = defaultdict(list)

    for h in hits_sorted:
        if h["pident"] < 32.0 or h["aln_len"] < 55:
            continue
        c = h["contig"]
        strand = "+" if h["qframe"] > 0 else "-"
        s, e = min(h["qstart"], h["qend"]), max(h["qstart"], h["qend"])
        ov = False
        for os_, oe_ in intervals_by_cs[(c, strand)]:
            inter = min(e, oe_) - max(s, os_) + 1
            if inter > 0.30 * min(e - s + 1, oe_ - os_ + 1):
                ov = True
                break
        if ov:
            continue
        intervals_by_cs[(c, strand)].append((s, e))
        kept_hits.append(h)

    # Counts matrix [codon 0..63, pident_bin 0..14, obs_aa 0..19]
    obs_counts_by_bin = np.zeros((64, _N_PBINS, 20), dtype=np.int64)
    cod_total = np.zeros(64, dtype=np.int64)
    cod_genes: List[set] = [set() for _ in range(64)]

    # Disjoint C-terminal (Event A) and premature truncation (Event B) counts
    cterm_exact_next: Counter = Counter()
    cterm_win_codons: Counter = Counter()
    premature_next_cod: Counter = Counter()

    # Stop->Sense internal observations
    internal_stop_bins = np.zeros((3, _N_PBINS, 20), dtype=np.int64)  # TAA, TAG, TGA
    internal_stop_genes: Dict[str, set] = defaultdict(set)
    stop_to_slot = {"TAA": 0, "TAG": 1, "TGA": 2}

    # Homopolymer-masked (>= 4 nt) +-1 frameshift events + post-slip AA context
    plus1_cod: Counter = Counter()
    minus1_cod: Counter = Counter()
    plus1_genes: Dict[str, set] = defaultdict(set)
    minus1_genes: Dict[str, set] = defaultdict(set)
    plus1_post_aa: Dict[str, Counter] = defaultdict(Counter)
    minus1_post_aa: Dict[str, Counter] = defaultdict(Counter)
    total_plus1 = 0
    total_minus1 = 0

    for h in kept_hits:
        c = h["contig"]
        sseqid = h["sseqid"]
        qframe = h["qframe"]
        dna = revcomp(h["qseq"]) if qframe < 0 else h["qseq"]
        dna = dna.upper()
        dna_len = len(dna)
        btop = h["btop"]
        pident = float(h["pident"])
        pbin = _pident_to_bin(pident)
        send, slen = h["send"], h["slen"]

        dn = ""
        if contigs is not None and c in contigs:
            ctg_seq = contigs[c]
            ctg_len = len(ctg_seq)
            if qframe > 0:
                p1 = h["qend"]
                dn = ctg_seq[p1 : min(ctg_len, p1 + 60)]
            else:
                p1 = h["qend"] - 1
                dn = revcomp(ctg_seq[max(0, p1 - 60) : p1])

        # Disjoint boundary capture (Event A: send >= slen - 2; Event B: send <= slen - 20)
        if pident >= 38.0 and dn:
            if send >= slen - 2:
                off = (slen - send) * 3
                if off + 3 <= len(dn):
                    ec = dn[off : off + 3]
                    if set(ec) <= VALID_BASES:
                        cterm_exact_next[ec] += 1
                found_canon_stop = False
                for k in range(0, min(len(dn) - 3, 24), 3):
                    cod = dn[k : k + 3]
                    if cod in STOPS_STD:
                        if k <= off + 6:
                            found_canon_stop = True
                        break
                if not found_canon_stop:
                    for k in range(off, min(len(dn) - 2, off + 12), 3):
                        wc = dn[k : k + 3]
                        if len(wc) == 3 and set(wc) <= VALID_BASES:
                            cterm_win_codons[wc] += 1
            elif send <= slen - 20 and h["aln_len"] >= 70 and len(dn) >= 3:
                pc = dn[0:3]
                if set(pc) <= VALID_BASES:
                    premature_next_cod[pc] += 1

        # Walk BTOP tokens
        nt = 0
        aa_idx = 0
        aln_aa_est = h["aln_len"]
        margin = 10
        tokens = BTOP_RE.findall(btop)
        n_tok = len(tokens)
        for ti, t in enumerate(tokens):
            if t[0].isdigit():
                k = int(t)
                if pident >= 40.0:
                    j_lo = max(0, margin - aa_idx)
                    j_hi = min(k, (aln_aa_est - margin) - aa_idx)
                    for j in range(j_lo, j_hi):
                        cod = dna[nt + 3 * j : nt + 3 * j + 3]
                        cidx = CODON_TO_IDX.get(cod)
                        if cidx is not None:
                            aa_int = int(_STD_AA_INT[cidx])
                            if aa_int >= 0:
                                obs_counts_by_bin[cidx, pbin, aa_int] += 1
                                cod_total[cidx] += 1
                                cod_genes[cidx].add(sseqid)
                nt += 3 * k
                aa_idx += k
            elif t == BS + "-":
                if margin <= aa_idx < aln_aa_est - margin and 6 <= nt <= dna_len - 7:
                    _, hl = _max_homopolymer_around(dna, nt)
                    if hl < 4:
                        total_plus1 += 1
                        cod = dna[nt : nt + 3]
                        if set(cod) <= VALID_BASES:
                            plus1_cod[cod] += 1
                            plus1_genes[cod].add(sseqid)
                            # Check next residue amino acid after +1 slip
                            if ti + 1 < n_tok:
                                nxt_tok = tokens[ti + 1]
                                if nxt_tok[0].isdigit() and nt + 4 <= dna_len:
                                    post_c = dna[nt + 1 : nt + 4]
                                    if set(post_c) <= VALID_BASES:
                                        paa = STANDARD_TABLE_STR[post_c]
                                        if paa != "*":
                                            plus1_post_aa[cod][paa] += 1
                                elif len(nxt_tok) == 2 and nxt_tok[1] in AA_TO_INT and nxt_tok[1] != "*":
                                    plus1_post_aa[cod][nxt_tok[1]] += 1
                nt += 1
            elif t == "/-":
                if margin <= aa_idx < aln_aa_est - margin and 6 <= nt <= dna_len - 7:
                    _, hl = _max_homopolymer_around(dna, nt - 1)
                    if hl < 4:
                        total_minus1 += 1
                        cod = dna[nt - 3 : nt]
                        if set(cod) <= VALID_BASES:
                            minus1_cod[cod] += 1
                            minus1_genes[cod].add(sseqid)
                            if ti + 1 < n_tok:
                                nxt_tok = tokens[ti + 1]
                                if nxt_tok[0].isdigit() and nt + 2 <= dna_len:
                                    post_c = dna[nt - 1 : nt + 2]
                                    if set(post_c) <= VALID_BASES:
                                        paa = STANDARD_TABLE_STR[post_c]
                                        if paa != "*":
                                            minus1_post_aa[cod][paa] += 1
                                elif len(nxt_tok) == 2 and nxt_tok[1] in AA_TO_INT and nxt_tok[1] != "*":
                                    minus1_post_aa[cod][nxt_tok[1]] += 1
                nt -= 1
            else:
                q_ch, s_ch = t[0], t[1]
                if q_ch != "-" and s_ch != "-":
                    if margin <= aa_idx < aln_aa_est - margin and nt + 3 <= dna_len:
                        cod = dna[nt : nt + 3]
                        cidx = CODON_TO_IDX.get(cod)
                        if cidx is not None and s_ch in AA_TO_INT and s_ch != "*":
                            s_ai = AA_TO_INT[s_ch]
                            if pident >= 40.0 and _STD_AA_INT[cidx] >= 0:
                                obs_counts_by_bin[cidx, pbin, s_ai] += 1
                                cod_total[cidx] += 1
                                cod_genes[cidx].add(sseqid)
                            if cod in stop_to_slot and pident >= 38.0:
                                internal_stop_bins[stop_to_slot[cod], pbin, s_ai] += 1
                                internal_stop_genes[cod].add(sseqid)
                    nt += 3
                    aa_idx += 1
                elif q_ch != "-":
                    nt += 3
                elif s_ch != "-":
                    aa_idx += 1

    tot_aligned_codons = int(np.sum(cod_total))
    tot_cterm_exact = sum(cterm_exact_next.values())
    tot_cterm_win = sum(cterm_win_codons.values())
    tot_premature = sum(premature_next_cod.values())

    gc3_cnt = int(sum(int(cod_total[i]) for i, c in enumerate(CODONS) if c not in STOPS_STD and c[2] in ("G", "C")))
    gc3 = gc3_cnt / tot_aligned_codons if tot_aligned_codons > 0 else 0.5
    gc3 = min(max(gc3, 0.10), 0.90)

    # Vectorized exact evolutionary LG log2-likelihoods for all 64 codons across 20 target AAs!
    # ll_vs_bg[c, a] = sum_{i in int(c)} log2( M_LG(b_i | a, t_i) / pi_LG(b_i) )
    ll_vs_bg = np.einsum("cpo,pao->ca", obs_counts_by_bin.astype(np.float64), _LOG2_M_LG)
    bg_term = np.einsum("cpo,o->c", obs_counts_by_bin.astype(np.float64), _LOG2_PI_LG)
    ll_vs_bg = ll_vs_bg - bg_term[:, None]

    # 1. Sense-to-Stop (Disjoint Event A + Event B + Event C internal bleed likelihood)
    best_s2stop_mdl = 0.0
    best_s2stop_cod = ""
    best_s2stop_detail: Dict[str, object] = {}

    if tot_aligned_codons >= min_aligned_codons and (tot_cterm_exact >= 10 or tot_cterm_win >= 12):
        for cidx, cod in enumerate(CODONS):
            a0 = int(_STD_AA_INT[cidx])
            if a0 < 0:
                continue
            k_int = int(cod_total[cidx])
            int_rate = k_int / max(tot_aligned_codons, 1)
            ct_cnt = cterm_exact_next[cod]
            win_cnt = cterm_win_codons[cod]
            pm_cnt = premature_next_cod[cod]
            if ct_cnt < 4 and win_cnt < 6:
                continue

            enr1 = ((ct_cnt / tot_cterm_exact) / max(int_rate, 1e-6)) if (tot_cterm_exact >= 10 and ct_cnt >= 4) else 0.0
            enr2 = ((win_cnt / tot_cterm_win) / max(int_rate, 1e-6)) if (tot_cterm_win >= 12 and win_cnt >= 6) else 0.0
            enr = max(enr1, enr2)
            if enr < 5.0:
                continue

            # Event A: C-terminal enrichment vs codon's OWN empirical interior rate
            llr_a = max(
                _binom_one_sided_llr_bits(ct_cnt, tot_cterm_exact, max(int_rate, 1e-6), greater=True)
                if (tot_cterm_exact >= 10 and ct_cnt >= 4)
                else 0.0,
                _binom_one_sided_llr_bits(win_cnt, tot_cterm_win, max(int_rate, 1e-6), greater=True)
                if (tot_cterm_win >= 12 and win_cnt >= 6)
                else 0.0,
            )

            # Event B: Disjoint premature truncation boundary enrichment vs own interior rate
            llr_b = (
                _binom_one_sided_llr_bits(pm_cnt, tot_premature, max(int_rate, 1e-6), greater=True)
                if (tot_premature >= 8 and pm_cnt >= 2)
                else 0.0
            )

            # Event C: Internal conserved-AA likelihood log2(pi_LG / M_LG(a0)) = -ll_vs_bg[c, a0]
            # Strictly negative whenever codon c translates as canonical a0 inside conserved interiors!
            llr_c = -float(ll_vs_bg[cidx, a0])

            pen_bits = math.log2(61.0) + math.log2(max(tot_cterm_exact, tot_cterm_win, 2) + 1.0)
            mdl_bits = llr_a + llr_b + llr_c - pen_bits

            if mdl_bits > best_s2stop_mdl:
                best_s2stop_mdl = mdl_bits
                best_s2stop_cod = cod
                best_s2stop_detail = {
                    "codon": cod,
                    "enr": round(enr, 2),
                    "ct_cnt": ct_cnt,
                    "tot_cterm": tot_cterm_exact,
                    "win_cnt": win_cnt,
                    "tot_win": tot_cterm_win,
                    "int_cnt": k_int,
                    "int_rate": round(int_rate, 6),
                    "llr_a_cterm_bits": round(llr_a, 2),
                    "llr_b_trunc_bits": round(llr_b, 2),
                    "llr_c_int_lg_bits": round(llr_c, 2),
                    "premature_cnt": pm_cnt,
                }

    if best_s2stop_cod and best_s2stop_mdl > 12.0 and contigs is not None:
        base_orf = compute_orf_restoration_stats(contigs, extra_stop=None)
        cand_orf = compute_orf_restoration_stats(contigs, extra_stop=best_s2stop_cod)
        best_s2stop_detail["orf_median_base_aa"] = base_orf["median_aa"]
        best_s2stop_detail["orf_median_cand_aa"] = cand_orf["median_aa"]
        best_s2stop_detail["orf_delta_median_aa"] = round(cand_orf["median_aa"] - base_orf["median_aa"], 1)

    # 2. Stop-to-Sense (Exact LG evolutionary mixture likelihood ratio vs pi_LG)
    best_stop2s_mdl = 0.0
    best_stop2s_desc = ""
    best_stop2s_detail: Dict[str, object] = {}
    stop_ll_mat = np.einsum("spo,pao->sa", internal_stop_bins.astype(np.float64), _LOG2_M_LG)
    stop_bg = np.einsum("spo,o->s", internal_stop_bins.astype(np.float64), _LOG2_PI_LG)
    stop_llr_mat = stop_ll_mat - stop_bg[:, None]

    for s_idx, st in enumerate(("TAA", "TAG", "TGA")):
        ng = len(internal_stop_genes[st])
        tot_st = int(np.sum(internal_stop_bins[s_idx]))
        if ng < 4 or tot_st < 6:
            continue
        best_a_idx = int(np.argmax(stop_llr_mat[s_idx]))
        best_aa = AA_LIST[best_a_idx]
        raw_llr = float(stop_llr_mat[s_idx, best_a_idx])
        top_c = int(np.sum(internal_stop_bins[s_idx, :, best_a_idx]))
        pen = 0.5 * math.log2(max(tot_st, 2)) + math.log2(60.0)
        mdl_st = raw_llr - pen
        if mdl_st > best_stop2s_mdl:
            best_stop2s_mdl = mdl_st
            best_stop2s_desc = f"{st}->{best_aa}({top_c}/{tot_st},{ng}g)"
            best_stop2s_detail = {
                "stop": st,
                "alt_aa": best_aa,
                "top_count": top_c,
                "tot_internal": tot_st,
                "n_genes": ng,
                "raw_lg_llr_bits": round(raw_llr, 2),
                "mdl_bits": round(mdl_st, 2),
            }

    # 3. Sense-to-Sense (Strictly conditional LG mixture likelihood ratio vs canonical a0)
    best_s2s_mdl = 0.0
    best_s2s_desc = ""
    min_s2s_genes = 4 if tot_aligned_codons < 8000 else 5
    for cidx, cod in enumerate(CODONS):
        a0 = int(_STD_AA_INT[cidx])
        if a0 < 0:
            continue
        tot_c = int(cod_total[cidx])
        ng = len(cod_genes[cidx])
        if tot_c < 12 or ng < min_s2s_genes:
            continue
        ll_canon = float(ll_vs_bg[cidx, a0])
        diffs = ll_vs_bg[cidx] - ll_canon
        diffs[a0] = -1e9
        alt_idx = int(np.argmax(diffs))
        raw_s2s = float(diffs[alt_idx])
        pen = 0.5 * math.log2(max(tot_c, 2)) + math.log2(61.0 * 19.0)
        mdl_s2s = raw_s2s - pen
        if mdl_s2s > best_s2s_mdl:
            best_s2s_mdl = mdl_s2s
            alt_aa = AA_LIST[alt_idx]
            std_aa = STANDARD_TABLE_STR[cod]
            alt_cnt = int(np.sum(obs_counts_by_bin[cidx, :, alt_idx]))
            std_cnt = int(np.sum(obs_counts_by_bin[cidx, :, a0]))
            best_s2s_desc = f"{cod}:{std_aa}->{alt_aa}({alt_cnt}/{tot_c},std={std_cnt},{ng}g)"

    # 4. Codon-Specific +-1 Frameshift (Homopolymer >= 4nt masked, per-occurrence slip rate vs eps_bg)
    best_fs_mdl = 0.0
    best_fs_desc = ""
    best_fs_detail: Dict[str, object] = {}
    for label, cnts, genes_map, post_map, tot_fs in (
        ("+1", plus1_cod, plus1_genes, plus1_post_aa, total_plus1),
        ("-1", minus1_cod, minus1_genes, minus1_post_aa, total_minus1),
    ):
        if tot_fs < 6 or not cnts or tot_aligned_codons <= 0:
            continue
        # Genome-wide background non-homopolymer slip rate per aligned codon
        eps_bg = tot_fs / max(tot_aligned_codons + tot_fs, 1)
        eps_bg = min(max(eps_bg, 1e-6), 0.25)
        for cod, k_fs in cnts.most_common(5):
            ng = len(genes_map[cod])
            if k_fs < 6 or ng < 4:
                continue
            cidx = CODON_TO_IDX.get(cod)
            k_int = int(cod_total[cidx]) if cidx is not None else 0
            n_occ = k_int + k_fs
            eps_codon = k_fs / max(n_occ, 1)
            llr_rate = _binom_one_sided_llr_bits(k_fs, n_occ, eps_bg, greater=True)
            if llr_rate < 10.0 or eps_codon < 0.08:
                continue
            # Post-slip conserved AA specificity (bonus if concentrated on 1 AA vs random 1/20)
            post_cnts = post_map.get(cod)
            aa_spec_bits = 0.0
            if post_cnts:
                tot_pa = sum(post_cnts.values())
                if tot_pa >= 4:
                    _, top_pa = post_cnts.most_common(1)[0]
                    aa_spec_bits = _binom_one_sided_llr_bits(top_pa, tot_pa, 0.10, greater=True)
            pen = 0.5 * math.log2(max(n_occ, 2)) + math.log2(122.0)
            mdl_fs = llr_rate + aa_spec_bits - pen
            if mdl_fs > best_fs_mdl:
                best_fs_mdl = mdl_fs
                best_fs_desc = f"{label}:{cod}({k_fs}/{n_occ},{ng}g)"
                best_fs_detail = {
                    "dir": label,
                    "codon": cod,
                    "k_fs": k_fs,
                    "k_int": k_int,
                    "n_occ": n_occ,
                    "n_genes": ng,
                    "eps_codon": round(k_fs / max(n_occ, 1), 4),
                    "eps_bg": round(eps_bg, 6),
                    "llr_rate_bits": round(llr_rate, 2),
                    "aa_spec_bits": round(aa_spec_bits, 2),
                }

    candidates = [
        ("sense_to_stop", best_s2stop_mdl, best_s2stop_cod),
        ("stop_to_sense", best_stop2s_mdl, best_stop2s_desc),
        ("sense_to_sense", best_s2s_mdl, best_s2s_desc),
        ("frameshift", best_fs_mdl, best_fs_desc),
    ]
    candidates.sort(key=lambda x: x[1], reverse=True)
    top_class, top_mdl, top_label = candidates[0]

    return {
        "id": gid,
        "kept_hits": len(kept_hits),
        "tot_aligned_codons": int(tot_aligned_codons),
        "gc3": round(gc3, 4),
        "top_class": top_class if top_mdl > 0 else "canonical",
        "top_mdl_bits": round(float(top_mdl), 2),
        "top_label": top_label,
        "s2stop_mdl_bits": round(float(best_s2stop_mdl), 2),
        "s2stop_codon": best_s2stop_cod,
        "s2stop_detail": best_s2stop_detail,
        "stop2s_mdl_bits": round(float(best_stop2s_mdl), 2),
        "stop2s_desc": best_stop2s_desc,
        "stop2s_detail": best_stop2s_detail,
        "s2s_mdl_bits": round(float(best_s2s_mdl), 2),
        "s2s_desc": best_s2s_desc,
        "fs_mdl_bits": round(float(best_fs_mdl), 2),
        "fs_desc": best_fs_desc,
        "fs_detail": best_fs_detail,
    }


def score_genome_triplet_ablation(
    gid: str,
    hits: List[dict],
    min_aligned_codons: int = 1000,
) -> Dict[str, object]:
    """
    Internal triplet-only LG ablation on the exact same DIAMOND/Swiss-Prot alignments:
    Evaluates internal aligned Swiss-Prot residues for all 64 codons using the
    exact LG mixture substitution profile (decoded to amino acids A vs canonical/stop),
    without C-terminal sense->stop or +-1 frameshift channels.
    """
    hits_sorted = sorted(hits, key=lambda h: h["bitscore"], reverse=True)
    kept_hits: List[dict] = []
    intervals_by_cs: Dict[Tuple[str, str], List[Tuple[int, int]]] = defaultdict(list)
    for h in hits_sorted:
        if h["pident"] < 32.0 or h["aln_len"] < 55:
            continue
        c = h["contig"]
        strand = "+" if h["qframe"] > 0 else "-"
        s, e = min(h["qstart"], h["qend"]), max(h["qstart"], h["qend"])
        if any(min(e, oe) - max(s, os) + 1 > 0.30 * min(e - s + 1, oe - os + 1) for os, oe in intervals_by_cs[(c, strand)]):
            continue
        intervals_by_cs[(c, strand)].append((s, e))
        kept_hits.append(h)

    obs_bins = np.zeros((64, _N_PBINS, 20), dtype=np.int64)
    cod_total = np.zeros(64, dtype=np.int64)
    cod_genes: List[set] = [set() for _ in range(64)]

    for h in kept_hits:
        qframe = h["qframe"]
        dna = (revcomp(h["qseq"]) if qframe < 0 else h["qseq"]).upper()
        dna_len = len(dna)
        pident = float(h["pident"])
        if pident < 38.0:
            continue
        pbin = _pident_to_bin(pident)
        sseqid = h["sseqid"]
        nt = 0
        aa_idx = 0
        est = h["aln_len"]
        margin = 10
        for t in BTOP_RE.findall(h["btop"]):
            if t[0].isdigit():
                k = int(t)
                for j in range(max(0, margin - aa_idx), min(k, (est - margin) - aa_idx)):
                    cod = dna[nt + 3 * j : nt + 3 * j + 3]
                    cidx = CODON_TO_IDX.get(cod)
                    if cidx is not None and _STD_AA_INT[cidx] >= 0:
                        obs_bins[cidx, pbin, int(_STD_AA_INT[cidx])] += 1
                        cod_total[cidx] += 1
                        cod_genes[cidx].add(sseqid)
                nt += 3 * k
                aa_idx += k
            elif t[0] == BS:
                nt += 1
            elif t[0] == "/":
                nt -= 1
            else:
                q_ch, s_ch = t[0], t[1]
                if q_ch != "-" and s_ch != "-":
                    if margin <= aa_idx < est - margin and nt + 3 <= dna_len:
                        cod = dna[nt : nt + 3]
                        cidx = CODON_TO_IDX.get(cod)
                        if cidx is not None and s_ch in AA_TO_INT and s_ch != "*":
                            obs_bins[cidx, pbin, AA_TO_INT[s_ch]] += 1
                            cod_total[cidx] += 1
                            cod_genes[cidx].add(sseqid)
                    nt += 3
                    aa_idx += 1
                elif q_ch != "-":
                    nt += 3
                elif s_ch != "-":
                    aa_idx += 1

    tot_cod = int(np.sum(cod_total))
    if tot_cod < min_aligned_codons:
        return {"id": gid, "top_class": "canonical", "top_bits": 0.0, "top_label": ""}

    ll_a = np.einsum("cpo,pao->ca", obs_bins.astype(np.float64), _LOG2_M_LG)
    ll_bg = np.einsum("cpo,o->c", obs_bins.astype(np.float64), _LOG2_PI_LG)
    # Posterior over 21 states (20 AAs via M_LG, 1 '?'/noncoding via pi_LG)
    # Report highest non-canonical decoding LLR against canonical/noncoding baseline
    best_bits = 0.0
    best_cls = "canonical"
    best_lbl = ""
    for cidx, cod in enumerate(CODONS):
        n_c = int(cod_total[cidx])
        ng = len(cod_genes[cidx])
        if n_c < 6 or ng < 4:
            continue
        a0 = int(_STD_AA_INT[cidx])
        if a0 < 0:
            # Stop codon -> look for best AA vs background
            best_alt = int(np.argmax(ll_a[cidx]))
            llr = float(ll_a[cidx, best_alt] - ll_bg[cidx]) - 0.5 * math.log2(n_c) - math.log2(64.0 * 20.0)
            if llr > best_bits:
                best_bits = llr
                best_cls = "stop_to_sense"
                best_lbl = f"{cod}->{AA_LIST[best_alt]}"
        elif n_c >= 12:
            # Sense codon -> look for non-canonical AA vs canonical a0
            diffs = ll_a[cidx] - float(ll_a[cidx, a0])
            diffs[a0] = -1e9
            best_alt = int(np.argmax(diffs))
            llr = float(diffs[best_alt]) - 0.5 * math.log2(n_c) - math.log2(64.0 * 20.0)
            if llr > best_bits:
                best_bits = llr
                best_cls = "sense_to_sense"
                best_lbl = f"{cod}:{STANDARD_TABLE_STR[cod]}->{AA_LIST[best_alt]}"

    return {
        "id": gid,
        "top_class": best_cls if best_bits > 0 else "canonical",
        "top_bits": round(float(best_bits), 2),
        "top_label": best_lbl,
    }


score_genome_codetta_exact = score_genome_triplet_ablation  # backward-compatible alias for legacy scripts
