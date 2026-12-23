#!/usr/bin/env python3
"""
Gate 3C Step 4B: Theorem 4 Exact 3-Stratum gnomAD v4.1 CMH Audit (Individual & Pooled Cohort).

Maps every cached gnomAD v4.1 SNV (GRCh38, both + and - strands verified against hg38 CDS)
onto exact Frame-0 and alternative-frame coordinates for:
  - Controls: HEXD, POLG, PRRC2A, PRRC2B
  - Literature DCR: CAMKK2 (Goubert et al. 2026)
  - All surviving genuinely novel clean human dual-coding leads

Computes:
  1. Per-locus exact 3-stratum CMH (F0=syn: alt-STOP vs alt-SENSE; CpG Ti / non-CpG Ti / Tv)
     for BOTH all gnomAD variants (AC >= 1) and non-singleton variants (AC >= 2).
  2. Pooled exact 3-stratum CMH across the surviving novel human dual-coding cohort
     (separately for AC >= 1 and AC >= 2, and with Goubert et al. / CAMKK2 excluded).

Writes results/gate3c_gnomad_cohort.json.
"""

from __future__ import annotations

import collections
import gzip
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rescode.genetics import BASES, STANDARD_TABLE_STR, revcomp
from rescode.pop_genetics import _mut_stratum, audit_cds_population_selection, exact_cmh_3stratum

RESULTS_DIR = ROOT / "results"
GNOMAD_CACHE = RESULTS_DIR / "cache" / "gnomad_v4"
PRE_CACHE = Path("/Users/pratik/Development/Sequencing/human_relevance_screen/results")
EXONNUC_PATH = Path("/Users/pratik/Development/Sequencing/human_relevance_screen/data/knownCanonical.exonNuc.fa.gz")

COMP = {"A": "T", "T": "A", "C": "G", "G": "C"}


def _load_hg38_cds_sequences(tx_ids: set) -> Dict[str, str]:
    exons: Dict[str, Dict[int, str]] = {t: {} for t in tx_ids}
    cur_t = cur_e = None
    buf: List[str] = []

    def _flush():
        nonlocal cur_t, cur_e, buf
        if cur_t is not None and cur_e is not None:
            exons[cur_t][cur_e] = "".join(buf).upper()
        cur_t = cur_e = None
        buf = []

    with gzip.open(EXONNUC_PATH, "rt", errors="ignore") as f:
        for line in f:
            if line.startswith(">"):
                _flush()
                toks = line[1:].strip().split()[0].rsplit("_", 3)
                if len(toks) == 4 and toks[0] in tx_ids and toks[1] == "hg38":
                    cur_t, cur_e, buf = toks[0], int(toks[2]), []
            elif cur_t is not None:
                buf.append(line.strip())
        _flush()

    return {
        t: "".join(exons[t][ei] for ei in sorted(exons[t].keys()))
        for t in tx_ids
    }


def _load_gene_variants(gene: str) -> Dict[Tuple[str, int, str, str], int]:
    """Load unique SNVs (chrom, pos_1based, ref, alt) -> total_ac across exome+genome."""
    files: List[Path] = []
    if gene == "PRRC2A" and (PRE_CACHE / "gnomad_PRRC2A_plus2_region.json").exists():
        files = [PRE_CACHE / "gnomad_PRRC2A_plus2_region.json"]
    elif gene == "PRRC2B" and (PRE_CACHE / "gnomad_PRRC2B_plus2_region.json").exists():
        files = [PRE_CACHE / "gnomad_PRRC2B_plus2_region.json"]
    else:
        files = sorted(GNOMAD_CACHE.glob(f"{gene}_reg*.json"))

    snvs: Dict[Tuple[str, int, str, str], int] = {}
    for fp in files:
        d = json.loads(fp.read_text())
        for v in (d.get("data", {}).get("region") or {}).get("variants", []):
            vid = v.get("variant_id", "")
            parts = vid.split("-")
            if len(parts) != 4:
                continue
            ch, pos_s, ref, alt = parts[0], parts[1], parts[2].upper(), parts[3].upper()
            if len(ref) != 1 or len(alt) != 1 or ref not in BASES or alt not in BASES:
                continue
            ac = 0
            for src in ("exome", "genome"):
                sub = v.get(src)
                if sub and sub.get("ac") and not sub.get("filters"):
                    ac += int(sub["ac"])
            if ac > 0:
                key = (ch.replace("chr", ""), int(pos_s), ref, alt)
                snvs[key] = max(snvs.get(key, 0), ac)
    return snvs


def _map_variants_to_cds(
    cds: str,
    exons: List[dict],
    snvs: Dict[Tuple[str, int, str, str], int],
    min_ac: int = 1,
) -> Tuple[Set[Tuple[int, str]], int, int]:
    """Map genomic SNVs onto 0-based CDS coordinates verifying reference base identity."""
    gmap: Dict[Tuple[str, int], Tuple[int, str]] = {}
    for ex in exons:
        ch = str(ex["chrom"]).replace("chr", "")
        gs, ge, strand = int(ex["g_start"]), int(ex["g_end"]), ex["strand"]
        c0 = int(ex["cds_nt_start"])
        nlen = int(ex["nt_len"])
        if ge - gs + 1 != nlen:
            raise ValueError(f"Exon length mismatch {ge - gs + 1} vs {nlen} for chr{ch}:{gs}-{ge}")
        if strand == "+":
            for offset in range(nlen):
                gmap[(ch, gs + offset)] = (c0 + offset, "+")
        else:
            for offset in range(nlen):
                gmap[(ch, ge - offset)] = (c0 + offset, "-")

    obs: Set[Tuple[int, str]] = set()
    n_mapped = 0
    n_mismatch = 0
    for (ch, pos, ref, alt), ac in snvs.items():
        if ac < min_ac:
            continue
        hit = gmap.get((ch, pos))
        if hit is None:
            continue
        idx, strand = hit
        exp_ref = ref if strand == "+" else COMP[ref]
        exp_alt = alt if strand == "+" else COMP[alt]
        if idx >= len(cds) or cds[idx] != exp_ref:
            n_mismatch += 1
            continue
        obs.add((idx, exp_alt))
        n_mapped += 1
    return obs, n_mapped, n_mismatch


def _extract_syn_strata(cds_seq: str, nt_start: int, nt_end: int, frame_label: str, obs_snvs: Set[Tuple[int, str]]) -> List[Tuple[int, int, int, int]]:
    """Return raw 3-stratum (a, b, c, d) tuples for F0=syn alt-STOP vs alt-SENSE."""
    cds = cds_seq.upper()
    off = 1 if frame_label == "+1" else 2
    counts = collections.defaultdict(lambda: [0, 0])
    for i in range(max(0, nt_start), min(len(cds), nt_end)):
        ref_b = cds[i]
        if ref_b not in BASES:
            continue
        c0_s = (i // 3) * 3
        if c0_s + 3 > len(cds):
            continue
        ref_c0 = cds[c0_s : c0_s + 3]
        ref_a0 = STANDARD_TABLE_STR.get(ref_c0, "X")
        if ref_a0 in ("*", "X") or i < off:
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
            ac0 = list(ref_c0); ac0[i - c0_s] = alt_b
            aa0 = STANDARD_TABLE_STR.get("".join(ac0), "X")
            if aa0 != ref_a0:
                continue  # strictly F0 = syn
            acf = list(ref_cf); acf[i - cf_s] = alt_b
            aaf = STANDARD_TABLE_STR.get("".join(acf), "X")
            ff_cat = "stop" if aaf == "*" else "nonstop"
            strat = _mut_stratum(cds, i, alt_b)
            counts[(strat, ff_cat)][1] += 1
            if (i, alt_b) in obs_snvs:
                counts[(strat, ff_cat)][0] += 1
    strata = []
    for s_name in ("cpg_ti", "noncpg_ti", "tv"):
        a, r1 = counts[(s_name, "stop")]
        c, r2 = counts[(s_name, "nonstop")]
        strata.append((a, r1 - a, c, r2 - c))
    return strata


def _fmt_num(x: float) -> float | None:
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return None
    return x


def _bh_fdr(pvals: List[float]) -> List[float]:
    n = len(pvals)
    if n == 0:
        return []
    order = sorted(range(n), key=lambda i: pvals[i])
    q = [1.0] * n
    cur_min = 1.0
    for rank_rev in range(n - 1, -1, -1):
        idx = order[rank_rev]
        val = pvals[idx] * n / (rank_rev + 1)
        cur_min = min(cur_min, val)
        q[idx] = min(1.0, cur_min)
    return q


def main():
    triage = json.loads((RESULTS_DIR / "gate3c_human_triage.json").read_text())
    classes = triage["classes"]
    records = (
        [(r, "peer_reviewed_control") for r in classes.get("peer_reviewed_control", [])]
        + [(r, "literature_preprint_control") for r in classes.get("literature_preprint_control", [])]
        + [(r, "prior_preprint_prrc2") for r in classes.get("prior_preprint_prrc2", [])]
        + [(r, "clean_novel_human_lead") for r in classes.get("clean_novel_human_lead", [])]
    )
    cds_map = _load_hg38_cds_sequences({r["tx_id"] for r, _ in records})

    per_locus = []
    alt_contig_excluded: List[str] = []
    missing_gnomad_cache: List[str] = []
    valid_ch = {str(i) for i in range(1, 23)} | {"X", "Y"}
    novel_strata_ac1 = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
    novel_strata_ac2 = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
    all_ctrl_strata_ac1 = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]

    print("=== Theorem 4 Exact 3-Stratum gnomAD v4.1 Audit (F0=syn: Alt-STOP vs Alt-Sense) ===")
    for rec, cls in records:
        gene = rec["gene"]
        tx_id = rec["tx_id"]
        ex_ch = {str(e.get("chrom", "")).replace("chr", "") for e in rec.get("overlap_exons_hg38", [])}
        if ex_ch and not (ex_ch & valid_ch):
            alt_contig_excluded.append(gene)
            print(f"  [ALT CONTIG EXCLUDED] {gene} ({tx_id}, {rec['frame']}): {sorted(ex_ch)} not indexed in gnomAD v4.1")
            continue
        has_cache = bool(
            (gene == "PRRC2A" and (PRE_CACHE / "gnomad_PRRC2A_plus2_region.json").exists())
            or (gene == "PRRC2B" and (PRE_CACHE / "gnomad_PRRC2B_plus2_region.json").exists())
            or list(GNOMAD_CACHE.glob(f"{gene}_reg*.json"))
        )
        if not has_cache:
            missing_gnomad_cache.append(gene)
            print(f"  [MISSING CACHE] {gene} ({tx_id}, {rec['frame']}): skipping gnomAD CMH until fetched")
            continue

        cds = cds_map[tx_id]
        nt_s = 3 * int(rec["c_start"])
        nt_e = 3 * int(rec["c_end"])
        fr = rec["frame"]
        exons = rec.get("overlap_exons_hg38", [])
        snvs = _load_gene_variants(gene)

        obs1, n_map1, n_mis1 = _map_variants_to_cds(cds, exons, snvs, min_ac=1)
        obs2, n_map2, _ = _map_variants_to_cds(cds, exons, snvs, min_ac=2)
        if n_mis1 > 0:
            print(f"  [WARN] {gene}: {n_mis1} ref-base mismatches out of {n_map1 + n_mis1}!")

        res1 = audit_cds_population_selection(cds, nt_s, nt_e, fr, obs1)["f0_syn_stop_vs_nonstop"]
        res2 = audit_cds_population_selection(cds, nt_s, nt_e, fr, obs2)["f0_syn_stop_vs_nonstop"]
        st1 = _extract_syn_strata(cds, nt_s, nt_e, fr, obs1)
        st2 = _extract_syn_strata(cds, nt_s, nt_e, fr, obs2)

        if cls == "clean_novel_human_lead":
            for si in range(3):
                for j in range(4):
                    novel_strata_ac1[si][j] += st1[si][j]
                    novel_strata_ac2[si][j] += st2[si][j]
        else:
            for si in range(3):
                for j in range(4):
                    all_ctrl_strata_ac1[si][j] += st1[si][j]

        row = {
            "gene": gene,
            "tx_id": tx_id,
            "class": cls,
            "frame": fr,
            "len_aa": int(rec["len_aa"]),
            "lambda_star": rec["lambda_star"],
            "n_snvs_mapped_ac1": n_map1,
            "n_ref_mismatch": n_mis1,
            "ac1": {k: _fmt_num(v) for k, v in res1.items()},
            "ac2": {k: _fmt_num(v) for k, v in res2.items()},
            "strata_ac1": st1,
        }
        per_locus.append(row)
        print(
            f"  {gene:15s} [{cls[:8]:8s}] {fr} {rec['len_aa']:3d}aa | "
            f"AC>=1 stop={res1['obs_test']:2d}/{res1['poss_test']:2d} ctrl={res1['obs_ctrl']:3d}/{res1['poss_ctrl']:3d} "
            f"OR={row['ac1']['exact_mle_or'] if row['ac1']['exact_mle_or'] is not None else 'inf'} "
            f"p_less={res1['p_exact_one_sided_less']:.4f} | AC>=2 p={res2['p_exact_one_sided_less']:.4f}"
        )

    # Apply Benjamini-Hochberg FDR and Bonferroni strictly across tested novel cohort loci
    novel_indices = [i for i, r in enumerate(per_locus) if r["class"] == "clean_novel_human_lead"]
    if novel_indices:
        p1 = [float(per_locus[i]["ac1"]["p_exact_one_sided_less"]) for i in novel_indices]
        p2 = [float(per_locus[i]["ac2"]["p_exact_one_sided_less"]) for i in novel_indices]
        q1 = _bh_fdr(p1)
        q2 = _bh_fdr(p2)
        m_n = len(novel_indices)
        for k, idx in enumerate(novel_indices):
            per_locus[idx]["q_bh_ac1"] = round(q1[k], 4)
            per_locus[idx]["p_bonf_ac1"] = round(min(1.0, p1[k] * m_n), 4)
            per_locus[idx]["q_bh_ac2"] = round(q2[k], 4)
            per_locus[idx]["p_bonf_ac2"] = round(min(1.0, p2[k] * m_n), 4)

    def _pool_stats(st):
        cmh = exact_cmh_3stratum([tuple(s) for s in st])
        return {
            "obs_stop": sum(s[0] for s in st),
            "poss_stop": sum(s[0] + s[1] for s in st),
            "obs_sense": sum(s[2] for s in st),
            "poss_sense": sum(s[2] + s[3] for s in st),
            "strata": st,
            **{k: _fmt_num(v) for k, v in cmh.items()},
        }

    pooled = {
        "controls_ac1": _pool_stats(all_ctrl_strata_ac1),
        "novel_cohort_ac1": _pool_stats(novel_strata_ac1),
        "novel_cohort_ac2": _pool_stats(novel_strata_ac2),
    }

    print("\n=== Pooled Exact 3-Stratum CMH Summaries ===")
    for k, v in pooled.items():
        print(
            f"  {k:30s}: stop={v['obs_stop']}/{v['poss_stop']} ({100*v['obs_stop']/max(1,v['poss_stop']):.1f}%) vs "
            f"sense={v['obs_sense']}/{v['poss_sense']} ({100*v['obs_sense']/max(1,v['poss_sense']):.1f}%) | "
            f"exact_OR={v['exact_mle_or']} (CI {v['exact_ci_lo']}-{v['exact_ci_hi']}) | "
            f"p_exact_1s={v['p_exact_one_sided_less']:.4e} | mdl_pop={v['mdl_pop_bits']:.2f}b"
        )
    if alt_contig_excluded:
        print(f"EXCLUDED alt-haplotype loci (not in gnomAD v4.1): {alt_contig_excluded}")
    if missing_gnomad_cache:
        print(f"MISSING gnomAD cache for {len(missing_gnomad_cache)} novel loci: {missing_gnomad_cache}")

    out = {"per_locus": per_locus, "pooled": pooled, "alt_contig_excluded": alt_contig_excluded, "missing_gnomad_cache": missing_gnomad_cache}
    out_path = RESULTS_DIR / "gate3c_gnomad_cohort.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
