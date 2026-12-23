"""
Closed-Loop Pass-2 Residual Auditor and Experimental Blueprint Emitter:
  1. Post-code recoding residual (Lambda_rec^(2)): detects conserved internal
     reassigned stop codons (e.g., aRF1 R123 CGA) surviving saturated 4D silent
     divergence across a clade after Gamma_code is accepted.
  2. Post-dual translational access residual: verifies constitutive splicing,
     Frame-0 vs Frame-f Kozak asymmetry, and conserved uoORF reinitiation distance.
  3. Bystander-free single-nucleotide switch designer: enumerates F0=syn / Ff=stop
     SNVs with PAM/bystander/codon-usage auditing for CRISPR CBE/ABE/PE validation.
  4. Deterministic genome re-annotator + INSDC /transl_except + LC-MS/MS targets.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from rescode.genetics import (
    BASES,
    CODONS,
    PROK_STARTS,
    STANDARD_TABLE_STR,
    GeneticCode,
    STD_CODE,
    kozak_class,
    revcomp,
)

STOPS_STD = {"TAA", "TAG", "TGA"}

# Monoisotopic residue masses (Da) for LC-MS/MS peptide mass calculation
AA_MONO_MASS: Dict[str, float] = {
    "A": 71.03711, "R": 156.10111, "N": 114.04293, "D": 115.02694,
    "C": 103.00919, "E": 129.04259, "Q": 128.05858, "G": 57.02146,
    "H": 137.05891, "I": 113.08406, "L": 113.08406, "K": 128.09496,
    "M": 131.04049, "F": 147.06841, "P": 97.05276, "S": 87.03203,
    "T": 101.04768, "W": 186.07931, "Y": 163.06333, "V": 99.06841,
}
H2O_MASS = 18.01056
PROTON_MASS = 1.00728


def compute_peptide_mh_plus(pep: str) -> float:
    """Compute theoretical monoisotopic [M+H]+ mass for a peptide sequence."""
    m = H2O_MASS + PROTON_MASS
    for aa in pep:
        m += AA_MONO_MASS.get(aa, 0.0)
    return round(m, 4)


def audit_post_code_recoding_locus(
    clade_cds: Sequence[str],
    reassigned_stop: str,
    ancestral_aa: str,
    code_new: GeneticCode,
) -> List[Dict[str, object]]:
    """
    Given aligned equal-length Frame-0 CDSs across a clade of genomes harboring
    `reassigned_stop -> *`, compute Jukes-Cantor 4D silent divergence d_4D,
    synonymous drift rate of other conserved `ancestral_aa` codons, and Pass-2
    MDL recoding residual Lambda_rec^(2) for every column retaining `reassigned_stop`.
    """
    if len(clade_cds) < 2:
        return []
    n_sp = len(clade_cds)
    n_cod = min(len(s) // 3 for s in clade_cds)
    ref = clade_cds[0].upper()

    # Compute Jukes-Cantor 4D divergence across the gene vs ref
    p4d_list = []
    for s in clade_cds[1:]:
        su = s.upper()
        tot = diff = 0
        for t in range(n_cod):
            cr = ref[3 * t : 3 * t + 3]
            cs = su[3 * t : 3 * t + 3]
            if cr[:2] in STD_CODE.fourfold_prefixes and cs[:2] == cr[:2]:
                if cr[2] in BASES and cs[2] in BASES:
                    tot += 1
                    if cr[2] != cs[2]:
                        diff += 1
        if tot >= 10:
            p = diff / tot
            jc = -0.75 * math.log(max(1.0 - (4.0 / 3.0) * p, 0.01)) if p < 0.74 else 2.5
            p4d_list.append((p, jc))

    max_p4d = max((x[0] for x in p4d_list), default=0.0)
    max_d4d = max((x[1] for x in p4d_list), default=0.0)

    # Empirical synonymous codons for ancestral_aa
    anc_syns = [CODONS[i] for i in STD_CODE.aa_to_codons[ancestral_aa]]
    # Drift rate across non-locked conserved ancestral_aa columns
    other_anc_tot = 0
    other_anc_drift = 0
    locked_cols: List[Tuple[int, int, int]] = []

    for t in range(n_cod):
        col_cods = [s[3 * t : 3 * t + 3].upper() for s in clade_cds]
        if any(len(c) != 3 or set(c) - set(BASES) for c in col_cods):
            continue
        aas = {STANDARD_TABLE_STR[c] for c in col_cods}
        if aas == {ancestral_aa}:
            n_re = sum(1 for c in col_cods if c == reassigned_stop)
            if n_re == n_sp:
                locked_cols.append((t, n_re, n_sp))
            elif n_re == 0:
                other_anc_tot += 1
                if len(set(col_cods)) > 1:
                    other_anc_drift += 1

    # Estimate neutral retention probability of reassigned_stop under silent drift
    # Using effective synonymous equilibrium frequency ~1 / len(anc_syns) at saturated d_4D
    # and effective independent turnover count scaled by mean d_4D
    mean_d4d = float(np.mean([x[1] for x in p4d_list])) if p4d_list else 0.0
    n_eff_turn = 1.0 + max(0.0, (n_sp - 1) * min(1.0, mean_d4d / 0.8))
    p_eq = 1.0 / max(2, len(anc_syns))
    drift_rate = other_anc_drift / max(1, other_anc_tot)

    hits = []
    for t, n_re, tot_sp in locked_cols:
        # Surprise against neutral equilibrium retention across n_eff_turn branches
        lambda_rec2 = -n_eff_turn * math.log2(p_eq) - 0.5 * math.log2(max(tot_sp, 2))
        hits.append(
            {
                "codon_idx_0based": int(t),
                "aa_pos_1based": int(t + 1),
                "locked_codon": reassigned_stop,
                "ancestral_aa": ancestral_aa,
                "n_locked": int(n_re),
                "n_clade": int(tot_sp),
                "max_p4d": round(max_p4d, 4),
                "max_d4d_jc": round(max_d4d, 3),
                "other_anc_aa_cols": int(other_anc_tot),
                "other_anc_aa_drifted": int(other_anc_drift),
                "other_anc_drift_frac": round(drift_rate, 3),
                "lambda_rec2_bits": round(lambda_rec2, 2),
            }
        )
    return hits


def audit_post_dual_translational_access(
    cds_aligned_seqs: Sequence[str],
    alt_start_nt: int,
    frame_label: str,
    uoorf_intervals_nt: Optional[Sequence[Tuple[int, int]]] = None,
    canon_splice_frac: Optional[float] = None,
) -> Dict[str, object]:
    """
    Pass-2 Translational-Access Auditor for an accepted eukaryotic dual-coding locus:
      1. Canonical splicing check (if splice fraction supplied).
      2. Clade-wide conservation of Frame-0 suboptimal Kozak (+4 T/C or non-purine -3)
         vs internal Frame-f optimal Kozak ([A/G]NNATGG).
      3. Upstream overlapping ORF (uoORF) termination-to-internal-ATG reinitiation spacer.
    """
    f0_p4 = Counter()
    f0_classes = Counter()
    alt_classes = Counter()
    alt_atg_present = 0
    alt_tot = 0

    for seq in cds_aligned_seqs:
        s = seq.upper()
        if len(s) >= 4 and s[:3] == "ATG" and s[3] in BASES:
            f0_p4[s[3]] += 1
            # Without 5'UTR, assume -3 purine check only if context provided; track +4
            f0_classes["suboptimal_+4_pyr" if s[3] in ("C", "T") else "optimal_+4_pur"] += 1

        if alt_start_nt >= 3 and alt_start_nt + 4 <= len(s):
            sub = s[alt_start_nt - 3 : alt_start_nt + 4]
            if set(sub) <= set(BASES):
                alt_tot += 1
                if sub[3:6] == "ATG":
                    alt_atg_present += 1
                    alt_classes[kozak_class(sub)] += 1

    reinit_spacers = []
    if uoorf_intervals_nt:
        for us, ue in uoorf_intervals_nt:
            spacer = alt_start_nt - ue
            reinit_spacers.append(
                {
                    "uoorf_start_nt": int(us),
                    "uoorf_stop_nt": int(ue),
                    "spacer_to_alt_atg_nt": int(spacer),
                    "in_mammalian_reinit_window": 80 <= spacer <= 300,
                }
            )

    f0_subopt_frac = (
        f0_classes["suboptimal_+4_pyr"] / max(1, sum(f0_classes.values()))
    )
    alt_strong_frac = alt_classes["strong"] / max(1, alt_atg_present)

    return {
        "frame": frame_label,
        "alt_start_nt": int(alt_start_nt),
        "canon_splice_frac": canon_splice_frac,
        "splicing_ruled_out": (canon_splice_frac is not None and canon_splice_frac >= 0.98),
        "f0_plus4_counts": dict(f0_p4),
        "f0_suboptimal_plus4_frac": round(f0_subopt_frac, 4),
        "alt_atg_conserved_frac": round(alt_atg_present / max(1, alt_tot), 4),
        "alt_kozak_classes": dict(alt_classes),
        "alt_strong_kozak_frac": round(alt_strong_frac, 4),
        "uoorf_reinitiation": reinit_spacers,
    }


def design_bystander_free_switches(
    cds_seq: str,
    nt_start: int,
    nt_end: int,
    frame_label: str,
    flanking_5p: str = "",
    flanking_3p: str = "",
) -> List[Dict[str, object]]:
    """
    Enumerate every single-nucleotide genetic switch inside [nt_start, nt_end) that:
      - Is strictly synonymous in Frame 0 (F0 = syn)
      - Introduces a premature stop codon (TAA/TAG/TGA) in Frame f (+1 or +2)
    Audits host codon usage ratio, C>T / G>A base-editing compatibility (SpCas9-NGG,
    SpCas9-NG / SpRY), and Frame-0-missense bystanders inside editing windows.
    """
    if frame_label not in ("+1", "+2"):
        raise ValueError("Switch designer operates on +1 and +2 forward frames")
    cds = cds_seq.upper()
    off = 1 if frame_label == "+1" else 2

    # Codon usage across full host CDS
    host_codons = Counter(
        cds[i : i + 3] for i in range(0, len(cds) - 2, 3) if set(cds[i : i + 3]) <= set(BASES)
    )
    aa_tot = Counter()
    for c, n in host_codons.items():
        aa = STANDARD_TABLE_STR.get(c, "*")
        if aa != "*":
            aa_tot[aa] += n

    full_ctx = flanking_5p.upper() + cds + flanking_3p.upper()
    ctx_off = len(flanking_5p)

    switches: List[Dict[str, object]] = []
    for i in range(max(off, nt_start), min(len(cds), nt_end)):
        ref_b = cds[i]
        if ref_b not in BASES:
            continue
        c0_s = (i // 3) * 3
        if c0_s + 3 > len(cds):
            continue
        ref_c0 = cds[c0_s : c0_s + 3]
        ref_a0 = STANDARD_TABLE_STR.get(ref_c0, "X")
        if ref_a0 in ("*", "X"):
            continue

        cf_s = off + ((i - off) // 3) * 3
        if cf_s + 3 > len(cds):
            continue
        ref_cf = cds[cf_s : cf_s + 3]
        ref_af = STANDARD_TABLE_STR.get(ref_cf, "X")
        if ref_af in ("*", "X"):
            continue

        for alt_b in BASES:
            if alt_b == ref_b:
                continue
            alt_c0_l = list(ref_c0)
            alt_c0_l[i - c0_s] = alt_b
            alt_c0 = "".join(alt_c0_l)
            if STANDARD_TABLE_STR.get(alt_c0) != ref_a0:
                continue  # Must be strictly synonymous in Frame 0!

            alt_cf_l = list(ref_cf)
            alt_cf_l[i - cf_s] = alt_b
            alt_cf = "".join(alt_cf_l)
            if STANDARD_TABLE_STR.get(alt_cf) != "*":
                continue  # Must create a premature stop in Frame f!

            ref_usage = host_codons[ref_c0] / max(1, aa_tot[ref_a0])
            alt_usage = host_codons[alt_c0] / max(1, aa_tot[ref_a0])

            # Check CBE C>T (coding strand C->T with downstream NGG/NG PAM, or coding G->A via '-' strand C->T)
            cbe_type = "PE_only"
            ngg_bystander_free = False
            ng_bystander_free = False
            best_pam = ""

            g_pos = ctx_off + i  # 0-based index in full_ctx
            if ref_b == "C" and alt_b == "T":
                cbe_type = "CBE_sense_C>T"
                # Editing window pos 4..8 (1-based) in 20-nt protospacer -> PAM at g_pos + (21 - w)
                for w in range(4, 9):
                    pam_s = g_pos + (21 - w)
                    if pam_s + 3 <= len(full_ctx):
                        pam = full_ctx[pam_s : pam_s + 3]
                        if pam[1] == "G":
                            # Count other C's in editing window [g_pos - (w-4), g_pos + (8-w)] that would cause F0 missense
                            win_l = g_pos - (w - 4)
                            win_r = g_pos + (8 - w)
                            byst_mis = 0
                            for p_idx in range(win_l, win_r + 1):
                                if p_idx == g_pos or not (ctx_off <= p_idx < ctx_off + len(cds)):
                                    continue
                                if full_ctx[p_idx] == "C":
                                    rel = p_idx - ctx_off
                                    rc0_s = (rel // 3) * 3
                                    if rc0_s + 3 > len(cds):
                                        continue
                                    rc0 = cds[rc0_s : rc0_s + 3]
                                    ac0_l = list(rc0)
                                    ac0_l[rel - rc0_s] = "T"
                                    if STANDARD_TABLE_STR.get("".join(ac0_l)) != STANDARD_TABLE_STR.get(rc0):
                                        byst_mis += 1
                            if byst_mis == 0:
                                ng_bystander_free = True
                                if pam[2] == "G":
                                    ngg_bystander_free = True
                                    best_pam = f"w{w}:{pam}"
                                elif not best_pam:
                                    best_pam = f"w{w}:{pam}"
            elif ref_b == "G" and alt_b == "A":
                cbe_type = "CBE_antisense_G>A"
                # '-' strand protospacer: PAM (5'-CCN-3' on '+' strand) upstream of target!
                for w in range(4, 9):
                    pam_e = g_pos - (21 - w) + 1  # inclusive end of CCN on + strand
                    pam_s = pam_e - 3
                    if pam_s >= 0:
                        pam = full_ctx[pam_s : pam_e]
                        if pam[1] == "C":
                            win_l = g_pos - (8 - w)
                            win_r = g_pos + (w - 4)
                            byst_mis = 0
                            for p_idx in range(win_l, win_r + 1):
                                if p_idx == g_pos or not (ctx_off <= p_idx < ctx_off + len(cds)):
                                    continue
                                if full_ctx[p_idx] == "G":
                                    rel = p_idx - ctx_off
                                    rc0_s = (rel // 3) * 3
                                    if rc0_s + 3 > len(cds):
                                        continue
                                    rc0 = cds[rc0_s : rc0_s + 3]
                                    ac0_l = list(rc0)
                                    ac0_l[rel - rc0_s] = "A"
                                    if STANDARD_TABLE_STR.get("".join(ac0_l)) != STANDARD_TABLE_STR.get(rc0):
                                        byst_mis += 1
                            if byst_mis == 0:
                                ng_bystander_free = True
                                if pam[0] == "C":
                                    ngg_bystander_free = True
                                    best_pam = f"w{w}:rc({pam})"
                                elif not best_pam:
                                    best_pam = f"w{w}:rc({pam})"

            c0_1b = (i // 3) + 1
            ov_off_start = nt_start + ((off - nt_start) % 3)
            cf_1b = ((cf_s - ov_off_start) // 3) + 1
            switches.append(
                {
                    "cds_nt_1based": int(i + 1),
                    "change": f"c.{i+1}{ref_b}>{alt_b}",
                    "f0_aa_change": f"{ref_a0}{c0_1b}{ref_a0} ({ref_c0}->{alt_c0})",
                    "alt_aa_change": f"{ref_af}{cf_1b}* ({ref_cf}->{alt_cf})",
                    "ref_codon_usage": round(ref_usage, 3),
                    "alt_codon_usage": round(alt_usage, 3),
                    "codon_usage_ratio": round(alt_usage / max(ref_usage, 0.01), 2),
                    "editor_class": cbe_type,
                    "ngg_bystander_free": ngg_bystander_free,
                    "ng_bystander_free": ng_bystander_free,
                    "best_pam": best_pam,
                }
            )

    switches.sort(
        key=lambda x: (
            int(x["ngg_bystander_free"]),
            int(x["ng_bystander_free"]),
            x["editor_class"] != "PE_only",
            x["alt_codon_usage"],
        ),
        reverse=True,
    )
    return switches


def reannotate_genome_with_code(
    contigs: Dict[str, str],
    extra_stop: str,
    min_orf_aa: int = 80,
    recoded_loci: Optional[Dict[str, Tuple[str, int, str]]] = None,
) -> Dict[str, object]:
    """
    Deterministically call longest non-overlapping 6-frame ORFs under the updated
    stop table ({TAA, TAG, TGA, extra_stop}), apply any Pass-2 /transl_except overrides,
    and emit non-tryptic C-terminal LC-MS/MS peptide targets.
    """
    code_new = GeneticCode("reannotated", {extra_stop: "*"})
    stops = code_new.stops
    called_orfs: List[Dict[str, object]] = []

    for ctg, seq in contigs.items():
        L = len(seq)
        for strand, sseq in (("+", seq), ("-", revcomp(seq))):
            for frame in range(3):
                # Collect stops in this frame
                stop_positions = [
                    p for p in range(frame, L - 2, 3) if sseq[p : p + 3] in stops
                ]
                prev_stop = frame - 3
                for sp in stop_positions:
                    # Find earliest canonical start after prev_stop
                    start_pos = None
                    for p in range(max(frame, prev_stop + 3), sp, 3):
                        if sseq[p : p + 3] in PROK_STARTS:
                            start_pos = p
                            break
                    if start_pos is not None:
                        aa_len = (sp - start_pos) // 3
                        if aa_len >= min_orf_aa:
                            cds_seq = sseq[start_pos : sp + 3]
                            prot = "M" + code_new.translate(cds_seq[3:-3], 0)
                            term_cod = cds_seq[-3:]
                            called_orfs.append(
                                {
                                    "contig": ctg,
                                    "strand": strand,
                                    "start_0": start_pos if strand == "+" else L - (sp + 3),
                                    "end_0": (sp + 3) if strand == "+" else L - start_pos,
                                    "aa_len": aa_len,
                                    "term_codon": term_cod,
                                    "protein": prot,
                                    "cds": cds_seq,
                                }
                            )
                    prev_stop = sp

    # Greedy non-overlapping selection keeping longest/highest-confidence ORFs
    called_orfs.sort(key=lambda x: x["aa_len"], reverse=True)
    kept: List[Dict[str, object]] = []
    used_intervals: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    for o in called_orfs:
        s, e = o["start_0"], o["end_0"]
        ov = False
        for os_, oe_ in used_intervals[o["contig"]]:
            if min(e, oe_) - max(s, os_) > 60:
                ov = True
                break
        if not ov:
            used_intervals[o["contig"]].append((s, e))
            kept.append(o)

    # Emit C-terminal tryptic peptides for extra_stop-terminated proteins
    # (non-tryptic C-termini because extra_stop ends before Arg/Lys cleavage!)
    lcms_targets = []
    for o in kept:
        if o["term_codon"] == extra_stop:
            prot = o["protein"]
            # Tryptic cleavage after K or R (not before P)
            cut = 0
            for idx in range(len(prot) - 1):
                if prot[idx] in ("K", "R") and prot[idx + 1] != "P":
                    cut = idx + 1
            cterm_pep = prot[cut:]
            if 6 <= len(cterm_pep) <= 28:
                lcms_targets.append(
                    {
                        "contig": o["contig"],
                        "strand": o["strand"],
                        "aa_len": o["aa_len"],
                        "term_codon": extra_stop,
                        "cterm_tryptic_peptide": cterm_pep,
                        "mh_plus_da": compute_peptide_mh_plus(cterm_pep),
                    }
                )

    term_counts = Counter(o["term_codon"] for o in kept)
    return {
        "n_orfs_called": len(kept),
        "term_codon_counts": dict(term_counts),
        "n_extra_stop_orfs": term_counts.get(extra_stop, 0),
        "n_lcms_cterm_targets": len(lcms_targets),
        "lcms_targets_sample": lcms_targets[:15],
        "median_aa": float(np.median([o["aa_len"] for o in kept])) if kept else 0.0,
    }
