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
