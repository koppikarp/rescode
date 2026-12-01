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

from rescode.genetics import CODONS, PROK_STARTS, STANDARD_TABLE_STR, revcomp

VALID_BASES = set("ACGT")
STOPS_STD = {"TAA", "TAG", "TGA"}
BS = chr(92)
BTOP_RE = re.compile(r"(\d+|\\-|/-|[A-Z*-]{2})")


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
    Score all 4 symbol-table residual classes (sense->stop, stop->sense, sense->sense,
    codon-specific +-1 frameshift) for a single genome or phage from its DIAMOND hits.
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

    cod_to_aa: Dict[str, Counter] = defaultdict(Counter)
    cod_total: Counter = Counter()
    cterm_exact_next: Counter = Counter()
    cterm_win_codons: Counter = Counter()
    premature_next_cod: Counter = Counter()
    cterm_dn_seqs: Dict[str, List[str]] = defaultdict(list)
    int_dn_seqs: Dict[str, List[str]] = defaultdict(list)

    internal_stop_aa: Dict[str, Counter] = defaultdict(Counter)
    internal_stop_genes: Dict[str, set] = defaultdict(set)

    plus1_cod: Counter = Counter()
    minus1_cod: Counter = Counter()
    total_plus1 = 0
    total_minus1 = 0

    for h in kept_hits:
        c = h["contig"]
        qframe = h["qframe"]
        dna = revcomp(h["qseq"]) if qframe < 0 else h["qseq"]
        dna = dna.upper()
        dna_len = len(dna)
        btop = h["btop"]
        pident = h["pident"]
        sstart, send, slen = h["sstart"], h["send"], h["slen"]

        # Downstream helper if contigs provided; otherwise only internal stats + qseq bounds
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

        if pident >= 38.0 and dn:
            if send >= slen - 3:
                off = (slen - send) * 3
                if off + 4 <= len(dn):
                    ec = dn[off : off + 3]
                    if set(ec) <= VALID_BASES:
                        cterm_exact_next[ec] += 1
                        cterm_dn_seqs[ec].append(dn[off + 3 : off + 35])
                found_canon_stop = False
                for k in range(0, min(len(dn) - 3, 30), 3):
                    cod = dn[k : k + 3]
                    if cod in STOPS_STD:
                        if k <= off + 12:
                            found_canon_stop = True
                        break
                if not found_canon_stop:
                    for k in range(off, min(len(dn) - 2, off + 15), 3):
                        wc = dn[k : k + 3]
                        if len(wc) == 3 and set(wc) <= VALID_BASES:
                            cterm_win_codons[wc] += 1
            elif send < slen - 25 and h["aln_len"] >= 70 and len(dn) >= 3:
                pc = dn[0:3]
                if set(pc) <= VALID_BASES:
                    premature_next_cod[pc] += 1

        # Walk BTOP
        nt = 0
        aa_idx = 0
        aln_aa_est = h["aln_len"]
        margin = 10
        tokens = BTOP_RE.findall(btop)
        for t in tokens:
            if t[0].isdigit():
                k = int(t)
                if pident >= 40.0:
                    for j in range(k):
                        pos_aa = aa_idx + j
                        if margin <= pos_aa < aln_aa_est - margin:
                            cod = dna[nt + 3 * j : nt + 3 * j + 3]
                            if len(cod) == 3 and set(cod) <= VALID_BASES:
                                aa = STANDARD_TABLE_STR[cod]
                                if aa != "*":
                                    cod_to_aa[cod][aa] += 1
                                    cod_total[cod] += 1
                                    if len(int_dn_seqs[cod]) < 400 and nt + 3 * j + 33 <= dna_len:
                                        int_dn_seqs[cod].append(dna[nt + 3 * j + 3 : nt + 3 * j + 33])
                nt += 3 * k
                aa_idx += k
            elif t == BS + "-":
                if margin <= aa_idx < aln_aa_est - margin and 6 <= nt <= dna_len - 7:
                    _, hl = _max_homopolymer_around(dna, nt)
                    if hl < 6:
                        total_plus1 += 1
                        cod = dna[nt : nt + 3]
                        if set(cod) <= VALID_BASES:
                            plus1_cod[cod] += 1
                nt += 1
            elif t == "/-":
                if margin <= aa_idx < aln_aa_est - margin and 6 <= nt <= dna_len - 7:
                    _, hl = _max_homopolymer_around(dna, nt - 1)
                    if hl < 6:
                        total_minus1 += 1
                        cod = dna[nt - 3 : nt]
                        if set(cod) <= VALID_BASES:
                            minus1_cod[cod] += 1
                nt -= 1
            else:
                q_ch, s_ch = t[0], t[1]
                if q_ch != "-" and s_ch != "-":
                    if margin <= aa_idx < aln_aa_est - margin and nt + 3 <= dna_len:
                        cod = dna[nt : nt + 3]
                        if set(cod) <= VALID_BASES:
                            if pident >= 40.0 and s_ch != "*":
                                cod_to_aa[cod][s_ch] += 1
                                cod_total[cod] += 1
                            if cod in STOPS_STD and s_ch != "*":
                                internal_stop_aa[cod][s_ch] += 1
                                internal_stop_genes[cod].add(h["sseqid"])
                    nt += 3
                    aa_idx += 1
                elif q_ch != "-":
                    nt += 3
                elif s_ch != "-":
                    aa_idx += 1

    tot_aligned_codons = sum(cod_total.values())
    tot_cterm_exact = sum(cterm_exact_next.values())
    tot_cterm_win = sum(cterm_win_codons.values())

    # Estimate GC3 from conserved aligned codons for zero-external-prior synonymous baseline
    gc3_cnt = sum(cod_total[c] for c in CODONS if c not in STOPS_STD and c[2] in ("G", "C"))
    gc3 = gc3_cnt / tot_aligned_codons if tot_aligned_codons > 0 else 0.5
    gc3 = min(max(gc3, 0.10), 0.90)

    # Synonymous family totals
    aa_totals: Dict[str, int] = defaultdict(int)
    for c, cnt in cod_total.items():
        aa_totals[STANDARD_TABLE_STR[c]] += cnt

    # 1. Sense-to-stop MDL scoring across all 61 sense codons
    best_s2stop_mdl = 0.0
    best_s2stop_cod = ""
    best_s2stop_detail: Dict[str, object] = {}

    if tot_aligned_codons >= min_aligned_codons and (tot_cterm_exact >= 12 or tot_cterm_win >= 15):
        for cod in CODONS:
            if cod in STOPS_STD:
                continue
            k_int = cod_total[cod]
            int_rate = k_int / tot_aligned_codons
            ct_cnt = cterm_exact_next[cod]
            win_cnt = cterm_win_codons[cod]
            pm_cnt = premature_next_cod[cod]

            # Must show substantial C-terminal signal and internal rarity
            if ct_cnt < 4 and win_cnt < 6:
                continue
            enr1 = (
                (ct_cnt / tot_cterm_exact) / max(int_rate, 1e-5)
                if (tot_cterm_exact >= 12 and ct_cnt >= 4)
                else 0.0
            )
            enr2 = (
                (win_cnt / tot_cterm_win) / max(int_rate, 1e-5)
                if (tot_cterm_win >= 15 and win_cnt >= 6)
                else 0.0
            )
            enr = max(enr1, enr2)
            if enr < 5.0:
                continue

            # C-terminal LLR (bits)
            llr_term = max(
                _binom_one_sided_llr_bits(ct_cnt, tot_cterm_exact, max(int_rate, 1e-5), greater=True)
                if tot_cterm_exact >= 12 and ct_cnt >= 4
                else 0.0,
                _binom_one_sided_llr_bits(win_cnt, tot_cterm_win, max(int_rate, 1e-5), greater=True)
                if tot_cterm_win >= 15 and win_cnt >= 6
                else 0.0,
            )

            # Internal synonymous depletion LLR against GC3-weighted synonymous family prior
            aa = STANDARD_TABLE_STR[cod]
            n_aa = aa_totals[aa]
            syns = [c2 for c2 in CODONS if STANDARD_TABLE_STR[c2] == aa]
            # GC3-derived prior inside synonymous family
            raw_w = [gc3 / 2.0 if c2[2] in ("G", "C") else (1.0 - gc3) / 2.0 for c2 in syns]
            sum_w = sum(raw_w)
            pi_gc3 = raw_w[syns.index(cod)] / sum_w if sum_w > 0 else 1.0 / len(syns)
            # Only reward internal depletion if codon is depleted vs GC3 prior
            llr_int = (
                _binom_one_sided_llr_bits(k_int, n_aa, pi_gc3, greater=False)
                if len(syns) > 1 and n_aa >= 50
                else 0.0
            )

            # Terminator poly-T + +4 entropy check
            dn_list = cterm_dn_seqs.get(cod, [])
            bg_list = int_dn_seqs.get(cod, [])
            term_bits = 0.0
            polyt_cterm = 0.0
            polyt_bg = 0.0
            h4 = 0.0
            if len(dn_list) >= 4:
                p4_counts = Counter(s[0] for s in dn_list if s and s[0] in VALID_BASES)
                tot_p4 = sum(p4_counts.values())
                if tot_p4 >= 4:
                    h4 = -sum(
                        (v / tot_p4) * math.log2(v / tot_p4)
                        for v in p4_counts.values()
                        if v > 0
                    )
                k_pt = sum(1 for s in dn_list if "TTTT" in s[:30])
                polyt_cterm = k_pt / len(dn_list)
                if len(bg_list) >= 20:
                    k_bg = sum(1 for s in bg_list if "TTTT" in s[:30])
                    polyt_bg = (k_bg + 0.5) / (len(bg_list) + 1.0)
                    if polyt_cterm > polyt_bg:
                        term_bits = _binom_one_sided_llr_bits(k_pt, len(dn_list), polyt_bg, greater=True)

            # MDL complexity penalty: log2(61) + 0.5 * log2(N)
            pen_bits = math.log2(61.0) + 0.5 * math.log2(max(tot_aligned_codons, 10))
            prem_pen = 3.0 * pm_cnt
            # Combine C-terminal capture + internal synonymous depletion (capped at 0.5 * llr_term to avoid
            # extreme GC codon bias alone triggering without C-terminal signal) + terminator bits
            mdl_bits = llr_term + min(llr_int, 2.0 * llr_term) + term_bits - prem_pen - pen_bits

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
                    "n_aa": n_aa,
                    "pi_gc3": round(pi_gc3, 4),
                    "llr_term_bits": round(llr_term, 2),
                    "llr_int_bits": round(llr_int, 2),
                    "term_bits": round(term_bits, 2),
                    "polyt_cterm": round(polyt_cterm, 3),
                    "polyt_bg": round(polyt_bg, 3),
                    "h4_entropy": round(h4, 3),
                    "premature_cnt": pm_cnt,
                }

    # Optional 6-frame ORF restoration validation for top s2stop hit if contigs are supplied
    if best_s2stop_cod and best_s2stop_mdl > 15.0 and contigs is not None:
        base_orf = compute_orf_restoration_stats(contigs, extra_stop=None)
        cand_orf = compute_orf_restoration_stats(contigs, extra_stop=best_s2stop_cod)
        delta_med = cand_orf["median_aa"] - base_orf["median_aa"]
        best_s2stop_detail["orf_median_base_aa"] = base_orf["median_aa"]
        best_s2stop_detail["orf_median_cand_aa"] = cand_orf["median_aa"]
        best_s2stop_detail["orf_delta_median_aa"] = round(delta_med, 1)
        # If adding the stop severely fragments ORFs (delta_med < -30), reject as false sense-to-stop
        if delta_med < -30.0:
            best_s2stop_mdl = max(0.0, best_s2stop_mdl + delta_med)

    # 2. Stop-to-sense MDL scoring (TAA, TAG, TGA -> AA)
    best_stop2s_mdl = 0.0
    best_stop2s_desc = ""
    best_stop2s_detail: Dict[str, object] = {}
    for st in ("TAA", "TAG", "TGA"):
        ng = len(internal_stop_genes[st])
        tot_st = sum(internal_stop_aa[st].values())
        if ng >= 4 and tot_st >= 6:
            top_aa, top_c = internal_stop_aa[st].most_common(1)[0]
            # Under null random readthrough/error across 20 AAs, max match is ~1/20 = 0.05 (or 0.15 conservative)
            llr_aa = _binom_one_sided_llr_bits(top_c, tot_st, 0.15, greater=True)
            # Also require multi-gene evidence
            pen = math.log2(60.0) + 0.5 * math.log2(max(tot_st, 2))
            mdl_st = llr_aa + 2.0 * min(ng, 50) - pen
            if ng >= 8 and mdl_st > best_stop2s_mdl:
                best_stop2s_mdl = mdl_st
                best_stop2s_desc = f"{st}->{top_aa}({top_c}/{tot_st},{ng}g)"
                best_stop2s_detail = {
                    "stop": st,
                    "alt_aa": top_aa,
                    "top_count": top_c,
                    "tot_internal": tot_st,
                    "n_genes": ng,
                    "mdl_bits": round(mdl_st, 2),
                }

    # 3. Sense-to-sense MDL scoring
    best_s2s_mdl = 0.0
    best_s2s_desc = ""
    for cod in CODONS:
        if cod in STOPS_STD:
            continue
        tot = cod_total[cod]
        if tot < 20:
            continue
        std_aa = STANDARD_TABLE_STR[cod]
        std_cnt = cod_to_aa[cod][std_aa]
        nonstd = [(aa, cnt) for aa, cnt in cod_to_aa[cod].items() if aa != std_aa]
        if not nonstd:
            continue
        nonstd.sort(key=lambda x: x[1], reverse=True)
        alt_aa, alt_cnt = nonstd[0]
        if alt_cnt > std_cnt and alt_cnt >= 10:
            # Test against p0 = 0.50 (alt beats std!)
            llr_s2s = _binom_one_sided_llr_bits(alt_cnt, alt_cnt + std_cnt, 0.50, greater=True)
            pen = math.log2(61.0 * 19.0) + 0.5 * math.log2(tot)
            mdl_s2s = llr_s2s - pen
            if mdl_s2s > best_s2s_mdl:
                best_s2s_mdl = mdl_s2s
                best_s2s_desc = f"{cod}:{std_aa}->{alt_aa}({alt_cnt}/{tot},std={std_cnt})"

    # 4. Codon-specific +-1 frameshift MDL
    best_fs_mdl = 0.0
    best_fs_desc = ""
    for label, cnts, tot_fs in (
        ("+1", plus1_cod, total_plus1),
        ("-1", minus1_cod, total_minus1),
    ):
        if tot_fs >= 10 and cnts:
            top_cod, top_c = cnts.most_common(1)[0]
            bg_p = max(cod_total.get(top_cod, 0) / max(tot_aligned_codons, 1), 1.0 / 61.0)
            llr_fs = _binom_one_sided_llr_bits(top_c, tot_fs, min(0.25, max(bg_p, 0.02)), greater=True)
            pen = math.log2(61.0) + 0.5 * math.log2(tot_fs)
            mdl_fs = llr_fs - pen
            if top_c >= 6 and mdl_fs > best_fs_mdl:
                best_fs_mdl = mdl_fs
                best_fs_desc = f"{label}:{top_cod}({top_c}/{tot_fs})"

    # Unified winning grammar perturbation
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
    }
