"""
Core genetic code tables, base-4 codon indexing, programmatic 5-frame stop-indicator
matrices I_f(c1, c2), and exact non-stop-risk 4D site indicators.

Base-4 convention: A=0, C=1, G=2, T=3; codon index c = 16*b0 + 4*b1 + b2 in [0, 63].
Complement of base b is (3 - b).
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

BASES = ("A", "C", "G", "T")
BASE_TO_INT = {"A": 0, "C": 1, "G": 2, "T": 3}
COMP_TRANS = str.maketrans("ACGTNacgtn-", "TGCANtgcan-")

ALT_FRAMES = ("+1", "+2", "-0", "-1", "-2")
FRAME_TO_ID = {fr: idx for idx, fr in enumerate(ALT_FRAMES)}

STANDARD_TABLE_STR: Dict[str, str] = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}

CODONS: Tuple[str, ...] = tuple(
    BASES[i] + BASES[j] + BASES[k] for i in range(4) for j in range(4) for k in range(4)
)
CODON_TO_IDX: Dict[str, int] = {c: idx for idx, c in enumerate(CODONS)}

FOUR_FOLD_PREFIXES: Set[str] = {"CT", "GT", "TC", "CC", "AC", "GC", "CG", "GG"}
CANON_STARTS: Set[str] = {"ATG", "GTG", "TTG"}
PROK_STARTS: Set[str] = {"ATG", "GTG", "TTG"}

AA_LIST: Tuple[str, ...] = tuple(sorted(set(STANDARD_TABLE_STR.values()) - {"*"})) + ("*",)
AA_TO_INT: Dict[str, int] = {aa: idx for idx, aa in enumerate(AA_LIST)}

# Official Le & Gascuel (2008) LG amino-acid substitution model (PAML lg.dat)
# Order in lg.dat: A R N D C Q E G H I L K M F P S T W Y V
_LG_PAML_ORDER = "ARNDCQEGHILKMFPSTWYV"
_LG_PI_PAML = (
    0.079066, 0.055941, 0.041977, 0.053052, 0.012937,
    0.040767, 0.071586, 0.057337, 0.022355, 0.062157,
    0.099081, 0.064600, 0.022951, 0.042302, 0.044040,
    0.061197, 0.053287, 0.012066, 0.034155, 0.069147,
)
_LG_LOWER_TRI_PAML: Tuple[Tuple[float, ...], ...] = (
    (0.425093,),
    (0.276818, 0.751878),
    (0.395144, 0.123954, 5.076149),
    (2.489084, 0.534551, 0.528768, 0.062556),
    (0.969894, 2.807908, 1.695752, 0.523386, 0.084808),
    (1.038545, 0.363970, 0.541712, 5.243870, 0.003499, 4.128591),
    (2.066040, 0.390192, 1.437645, 0.844926, 0.569265, 0.267959, 0.348847),
    (0.358858, 2.426601, 4.509238, 0.927114, 0.640543, 4.813505, 0.423881, 0.311484),
    (0.149830, 0.126991, 0.191503, 0.010690, 0.320627, 0.072854, 0.044265, 0.008705, 0.108882),
    (0.395337, 0.301848, 0.068427, 0.015076, 0.594007, 0.582457, 0.069673, 0.044261, 0.366317, 4.145067),
    (0.536518, 6.326067, 2.145078, 0.282959, 0.013266, 3.234294, 1.807177, 0.296636, 0.697264, 0.159069, 0.137500),
    (1.124035, 0.484133, 0.371004, 0.025548, 0.893680, 1.672569, 0.173735, 0.139538, 0.442472, 4.273607, 6.312358, 0.656604),
    (0.253701, 0.052722, 0.089525, 0.017416, 1.105251, 0.035855, 0.018811, 0.089586, 0.682139, 1.112727, 2.592692, 0.023918, 1.798853),
    (1.177651, 0.332533, 0.161787, 0.394456, 0.075382, 0.624294, 0.419409, 0.196961, 0.508851, 0.078281, 0.249060, 0.390322, 0.099849, 0.094464),
    (4.727182, 0.858151, 4.008358, 1.240275, 2.784478, 1.223828, 0.611973, 1.739990, 0.990012, 0.064105, 0.182287, 0.748683, 0.346960, 0.361819, 1.338132),
    (2.139501, 0.578987, 2.000679, 0.425860, 1.143480, 1.080136, 0.604545, 0.129836, 0.584262, 1.033739, 0.302936, 1.136863, 2.020366, 0.165001, 0.571468, 6.472279),
    (0.180717, 0.593607, 0.045376, 0.029890, 0.670128, 0.236199, 0.077852, 0.268491, 0.597054, 0.111660, 0.619632, 0.049906, 0.696175, 2.457121, 0.095131, 0.248862, 0.140825),
    (0.218959, 0.314440, 0.612025, 0.135107, 1.165532, 0.257336, 0.120037, 0.054679, 5.306834, 0.232523, 0.299648, 0.131932, 0.481306, 7.803902, 0.089613, 0.400547, 0.245841, 3.151815),
    (2.547870, 0.170887, 0.083688, 0.037967, 1.959291, 0.210332, 0.245034, 0.076701, 0.119013, 10.649107, 1.702745, 0.185202, 1.898718, 0.654683, 0.296501, 0.098369, 2.188158, 0.189510, 0.249313),
)


def _build_lg_tables():
    pi = np.zeros(20, dtype=np.float64)
    s_mat = np.zeros((20, 20), dtype=np.float64)
    for pi_idx, aa in enumerate(_LG_PAML_ORDER):
        pi[AA_TO_INT[aa]] = _LG_PI_PAML[pi_idx]
    pi /= pi.sum()
    for i in range(1, 20):
        row = _LG_LOWER_TRI_PAML[i - 1]
        ai = AA_TO_INT[_LG_PAML_ORDER[i]]
        for j in range(i):
            aj = AA_TO_INT[_LG_PAML_ORDER[j]]
            s_mat[ai, aj] = row[j]
            s_mat[aj, ai] = row[j]

    # Symmetric evolutionary dissimilarity D_LG(a, b) = -ln(S_LG(a, b) / max_offdiag) >= 0, D(a, a) = 0
    max_off = float(np.max(s_mat))
    dissim = np.zeros((20, 20), dtype=np.float64)
    for a in range(20):
        for b in range(20):
            if a != b:
                dissim[a, b] = -np.log(max(s_mat[a, b], 1e-6) / max_off)

    # Normalized reversible rate matrix Q_LG (mean rate = 1.0 subst/site/unit time) and eigendecomposition
    q_lg = s_mat * pi[None, :]
    np.fill_diagonal(q_lg, -np.sum(q_lg, axis=1))
    mean_rate = -float(np.sum(pi * np.diag(q_lg)))
    q_lg /= mean_rate
    pi_sqrt = np.sqrt(pi)
    inv_pi_sqrt = 1.0 / pi_sqrt
    sym = (pi_sqrt[:, None] * q_lg) * inv_pi_sqrt[None, :]
    sym = 0.5 * (sym + sym.T)
    evals, evecs = np.linalg.eigh(sym)
    return pi, s_mat, dissim, evals, evecs, pi_sqrt, inv_pi_sqrt


LG_PI, LG_EXCHANGE, LG_DISSIM, _LG_EVALS, _LG_EVECS, _LG_PI_SQRT, _LG_INV_PI_SQRT = _build_lg_tables()
_LG_PMAT_CACHE: Dict[int, np.ndarray] = {}


def lg_transition_matrix(t: float) -> np.ndarray:
    """Return 20x20 LG Markov transition matrix P(t) = exp(t * Q_LG) cleanly cached by binned t."""
    t_clamped = min(max(float(t), 1e-4), 10.0)
    key = int(round(t_clamped * 200.0))
    if key in _LG_PMAT_CACHE:
        return _LG_PMAT_CACHE[key]
    tk = key / 200.0
    exp_d = np.exp(np.minimum(_LG_EVALS * tk, 0.0))
    p = (_LG_INV_PI_SQRT[:, None] * (_LG_EVECS * exp_d[None, :]) @ _LG_EVECS.T) * _LG_PI_SQRT[None, :]
    p = np.maximum(p, 1e-12)
    p /= p.sum(axis=1, keepdims=True)
    _LG_PMAT_CACHE[key] = p
    return p


def revcomp(seq: str) -> str:
    """Return reverse complement of a DNA string."""
    return seq.translate(COMP_TRANS)[::-1]


def revcomp_codon_idx(c: int) -> int:
    """Return codon index of reverse complement of codon c."""
    b0 = c >> 4
    b1 = (c >> 2) & 3
    b2 = c & 3
    return 16 * (3 - b2) + 4 * (3 - b1) + (3 - b0)


def encode_codons(dna: str) -> np.ndarray:
    """Encode an upper-case Frame-0 DNA string (multiple of 3) into int32 indices [0..63], -1 if ambiguous."""
    n = len(dna) // 3
    out = np.full(n, -1, dtype=np.int32)
    for t in range(n):
        c = dna[3 * t : 3 * t + 3]
        idx = CODON_TO_IDX.get(c)
        if idx is not None:
            out[t] = idx
    return out


class GeneticCode:
    """
    Encapsulates any codon-to-amino-acid decoding table, synonymous partitions,
    exact 64x64 adjacent-codon stop-indicator tensors I_f(c1, c2) across all 5
    alternative frames, and exact non-stop-risk 4D codon-prefix rules.
    """

    def __init__(
        self,
        name: str = "standard",
        overrides: Optional[Dict[str, str]] = None,
    ) -> None:
        self.name = name
        self.table: Dict[str, str] = dict(STANDARD_TABLE_STR)
        if overrides:
            for k, v in overrides.items():
                self.table[k.upper()] = v.upper()

        self.stops: Set[str] = {c for c, aa in self.table.items() if aa == "*"}
        self.stop_mask = np.array(
            [1 if self.table[c] == "*" else 0 for c in CODONS], dtype=np.uint8
        )
        self.aa_by_idx: Tuple[str, ...] = tuple(self.table[c] for c in CODONS)
        self.aa_int_by_idx = np.array(
            [AA_TO_INT[self.table[c]] for c in CODONS], dtype=np.int32
        )

        # Synonymous codon groups indexed by AA int (0..19, 20 for '*')
        self.aa_to_codons: Dict[str, Tuple[int, ...]] = {}
        tmp: Dict[str, List[int]] = defaultdict(list)
        for idx, c in enumerate(CODONS):
            tmp[self.table[c]].append(idx)
        for aa, idxs in tmp.items():
            self.aa_to_codons[aa] = tuple(idxs)

        # 4D prefixes under this genetic code: 2-nt prefix where all 4 third bases encode the same non-stop AA
        self.fourfold_prefixes: Set[str] = set()
        for b0 in BASES:
            for b1 in BASES:
                pref = b0 + b1
                aas = {self.table[pref + b2] for b2 in BASES}
                if len(aas) == 1 and "*" not in aas:
                    self.fourfold_prefixes.add(pref)

        # Exact 64x64 pair-stop indicator matrices for the 5 alternative frames:
        #   frame 0 (+1): codon (b1_t, b2_t, b0_{t+1})
        #   frame 1 (+2): codon (b2_t, b0_{t+1}, b1_{t+1})
        #   frame 2 (-0): revcomp(c_t)  [depends only on c_t; terminal c_{N-1} handled separately]
        #   frame 3 (-1): revcomp(b2_t, b0_{t+1}, b1_{t+1})
        #   frame 4 (-2): revcomp(b1_t, b2_t, b0_{t+1})
        self.pair_stop = np.zeros((5, 64, 64), dtype=np.uint8)
        self.single_stop_m0 = np.zeros(64, dtype=np.uint8)
        for c1 in range(64):
            b1 = (c1 >> 2) & 3
            b2 = c1 & 3
            rc1 = revcomp_codon_idx(c1)
            self.single_stop_m0[c1] = self.stop_mask[rc1]
            for c2 in range(64):
                d0 = c2 >> 4
                d1 = (c2 >> 2) & 3
                p1 = 16 * b1 + 4 * b2 + d0
                p2 = 16 * b2 + 4 * d0 + d1
                m1 = revcomp_codon_idx(p2)
                m2 = revcomp_codon_idx(p1)
                self.pair_stop[0, c1, c2] = self.stop_mask[p1]
                self.pair_stop[1, c1, c2] = self.stop_mask[p2]
                self.pair_stop[2, c1, c2] = self.stop_mask[rc1]
                self.pair_stop[3, c1, c2] = self.stop_mask[m1]
                self.pair_stop[4, c1, c2] = self.stop_mask[m2]

        # Precompute exact non-stop-risk 4D boolean table: nsr_4d[frame_id, c_t, c_{t+1}]
        # True iff c_t is a 4D codon AND no synonymous 3rd-base mutation x in ACGT at c_t
        # creates a stop codon in frame_id given c_{t+1}.
        self.nsr_4d = np.zeros((5, 64, 64), dtype=np.uint8)
        is_4d_idx = np.array(
            [1 if CODONS[c][:2] in self.fourfold_prefixes else 0 for c in range(64)],
            dtype=np.uint8,
        )
        self.is_4d = is_4d_idx
        for c1 in range(64):
            if not is_4d_idx[c1]:
                continue
            pref_c1 = c1 & 0x3C  # clear last 2 bits (16*b0 + 4*b1)
            for c2 in range(64):
                for fr_id in range(5):
                    risk = False
                    for x in range(4):
                        c1_mut = pref_c1 | x
                        if self.pair_stop[fr_id, c1_mut, c2]:
                            risk = True
                            break
                    self.nsr_4d[fr_id, c1, c2] = 0 if risk else 1

        # 61-sense-codon indexing (or N_sense under non-standard genetic codes) and 3-base flank tables
        self.sense_codons = np.array(
            [c for c in range(64) if not self.stop_mask[c]], dtype=np.int32
        )
        self.n_sense = int(len(self.sense_codons))
        self.idx64_to_sense = np.full(64, -1, dtype=np.int32)
        for s_idx, c64 in enumerate(self.sense_codons):
            self.idx64_to_sense[c64] = s_idx

        # Exact 3-base flanking context tables across all 5 alternative frames:
        #   +1 / -2: h = 16*p1 + 4*p2 + n0  (p1=b1_{t-1}, p2=b2_{t-1}, n0=b0_{t+1})
        #   +2 / -1: h = 16*p2 + 4*n0 + n1  (p2=b2_{t-1}, n0=b0_{t+1}, n1=b1_{t+1})
        #   -0     : h = 0 (single alt-codon; right AA = -1 unused)
        self.alt_left_aa = np.full((5, 64, 64), -1, dtype=np.int32)
        self.alt_right_aa = np.full((5, 64, 64), -1, dtype=np.int32)
        self.alt_stop_cnt = np.zeros((5, 64, 64), dtype=np.uint8)
        for c in range(64):
            b0 = (c >> 4) & 3
            b1 = (c >> 2) & 3
            b2 = c & 3
            rc_c = revcomp_codon_idx(c)
            rc_aa = int(self.aa_int_by_idx[rc_c])
            rc_st = int(self.stop_mask[rc_c])
            for h in range(64):
                f0 = (h >> 4) & 3
                f1 = (h >> 2) & 3
                f2 = h & 3
                # +1 (0) and -2 (4)
                p1_l = 16 * f0 + 4 * f1 + b0
                p1_r = 16 * b1 + 4 * b2 + f2
                self.alt_left_aa[0, h, c] = int(self.aa_int_by_idx[p1_l])
                self.alt_right_aa[0, h, c] = int(self.aa_int_by_idx[p1_r])
                self.alt_stop_cnt[0, h, c] = int(self.stop_mask[p1_l] + self.stop_mask[p1_r])

                m2_l = revcomp_codon_idx(p1_r)
                m2_r = revcomp_codon_idx(p1_l)
                self.alt_left_aa[4, h, c] = int(self.aa_int_by_idx[m2_l])
                self.alt_right_aa[4, h, c] = int(self.aa_int_by_idx[m2_r])
                self.alt_stop_cnt[4, h, c] = int(self.stop_mask[m2_l] + self.stop_mask[m2_r])

                # +2 (1) and -1 (3)
                p2_l = 16 * f0 + 4 * b0 + b1
                p2_r = 16 * b2 + 4 * f1 + f2
                self.alt_left_aa[1, h, c] = int(self.aa_int_by_idx[p2_l])
                self.alt_right_aa[1, h, c] = int(self.aa_int_by_idx[p2_r])
                self.alt_stop_cnt[1, h, c] = int(self.stop_mask[p2_l] + self.stop_mask[p2_r])

                m1_l = revcomp_codon_idx(p2_r)
                m1_r = revcomp_codon_idx(p2_l)
                self.alt_left_aa[3, h, c] = int(self.aa_int_by_idx[m1_l])
                self.alt_right_aa[3, h, c] = int(self.aa_int_by_idx[m1_r])
                self.alt_stop_cnt[3, h, c] = int(self.stop_mask[m1_l] + self.stop_mask[m1_r])

                # -0 (2)
                self.alt_left_aa[2, h, c] = rc_aa
                self.alt_right_aa[2, h, c] = -1
                self.alt_stop_cnt[2, h, c] = rc_st

        # Precompute transition vs transversion and changed-position lookup for sense pairs (64x64)
        self.mut_n_diff = np.zeros((64, 64), dtype=np.uint8)
        self.mut_pos = np.full((64, 64), -1, dtype=np.int8)
        self.mut_is_ti = np.zeros((64, 64), dtype=np.uint8)
        # Transition partners in {0:A, 1:C, 2:G, 3:T}: A<->G (0<->2), C<->T (1<->3)
        for c1 in range(64):
            a_b = ((c1 >> 4) & 3, (c1 >> 2) & 3, c1 & 3)
            for c2 in range(64):
                b_b = ((c2 >> 4) & 3, (c2 >> 2) & 3, c2 & 3)
                diffs = [p for p in range(3) if a_b[p] != b_b[p]]
                self.mut_n_diff[c1, c2] = len(diffs)
                if len(diffs) == 1:
                    p = diffs[0]
                    self.mut_pos[c1, c2] = p
                    if (a_b[p] ^ b_b[p]) == 2:
                        self.mut_is_ti[c1, c2] = 1

    def translate(self, dna: str, frame: int = 0) -> str:
        """Translate DNA sequence starting at offset frame (0, 1, 2)."""
        s = dna[frame:].upper()
        n = len(s) // 3
        return "".join(self.table.get(s[3 * i : 3 * i + 3], "X") for i in range(n))

    def translate_alt_frame(self, dna: str, frame_label: str) -> str:
        """Translate DNA sequence (length multiple of 3) in one of '+1','+2','-0','-1','-2'."""
        if frame_label == "+1":
            return self.translate(dna, 1)
        if frame_label == "+2":
            return self.translate(dna, 2)
        rc = revcomp(dna)
        if frame_label == "-0":
            return self.translate(rc, 0)
        if frame_label == "-1":
            return self.translate(rc, 1)
        if frame_label == "-2":
            return self.translate(rc, 2)
        raise ValueError(f"Unknown frame label: {frame_label}")

    def count_stops_all_frames(self, dna: str) -> Dict[str, int]:
        """Brute-force stop count across all 5 alternative frames on a Frame-0 CDS."""
        dna = dna.upper()
        rc = revcomp(dna)
        out = {}
        for fr, seq in (
            ("+1", dna[1:]),
            ("+2", dna[2:]),
            ("-0", rc[0:]),
            ("-1", rc[1:]),
            ("-2", rc[2:]),
        ):
            cnt = 0
            for k in range(0, len(seq) - 2, 3):
                if self.table.get(seq[k : k + 3]) == "*":
                    cnt += 1
            out[fr] = cnt
        return out


STD_CODE = GeneticCode("standard")
CODE_11 = STD_CODE
CODE_4 = GeneticCode("table4", {"TGA": "W"})
CODE_25 = GeneticCode("table25", {"TGA": "G"})
CODE_TARDISPHAERA = GeneticCode("tardisphaera_4stop", {"CGA": "*"})


def kozak_class(context_minus3_to_plus4: str) -> str:
    """
    Classify 7-mer [-3..+4] around ATG (indices 0..6, ATG at 3,4,5; +4 at 6).
    Strong: purine at -3 (A/G) AND G at +4.
    Adequate: purine at -3 OR G at +4.
    Weak: neither.
    """
    s = context_minus3_to_plus4.upper()
    if len(s) < 7:
        return "unknown"
    r_m3 = s[0] in ("A", "G")
    g_p4 = s[6] == "G"
    if r_m3 and g_p4:
        return "strong"
    if r_m3 or g_p4:
        return "adequate"
    return "weak"
