#!/usr/bin/env python3
"""
Gate 3C Step 2: Calibrated Human Discovery Cohort Triage & hg38 Genomic Coordinate Extraction.

Reads results/gate3_dual_sweep.json and knownCanonical.exonNuc.fa.gz:
  1. Computes calibrated Target-Decoy Empirical FDR tables under composite Lambda*
     gating (with Garwood 95% Poisson confidence intervals on decoy counts).
  2. Partitions all passing unique sense leads (+ HEXD, POLG, TAF15, PLEKHA1 checks) into:
       - Class 1: Published Peer-Reviewed Controls (HEXD, POLG)
       - Class 2: Swiss-Prot Canonical Isoform / Paralogue Matches
       - Class 3: C2H2 Zinc-Finger / KRTAP / Low-Complexity Tandem Repeats
       - Class 4: Prior Preprint Controls (PRRC2A, PRRC2B)
       - Class 5: Clean Novel Human Dual-Coding Discovery Cohort
  3. Extracts verified 1-based hg38 genomic coordinates (chrom, start, end, strand)
     for every exon overlapping [c_start, c_end) across Classes 1, 4, 5 (plus TAF15/PLEKHA1).

Writes results/gate3c_human_triage.json.
"""

from __future__ import annotations

import gzip
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RESULTS_DIR = ROOT / "results"
EXONNUC_PATH = Path("/Users/pratik/Development/Sequencing/human_relevance_screen/data/knownCanonical.exonNuc.fa.gz")

ZNF_RE = re.compile(r"C.{2,4}C.{10,14}H.{3,5}H")


def _shannon_aa(seq: str) -> float:
    if not seq:
        return 0.0
    n = len(seq)
    cnt = Counter(seq)
    return -sum((c / n) * math.log2(c / n) for c in cnt.values())


def _is_repeat_or_znf(gene: str, alt_pep: str) -> Tuple[bool, str]:
    if gene.startswith(("ZNF", "KRTAP", "GOLGA", "PRR", "OR")) and ZNF_RE.search(alt_pep):
        return True, "znf_c2h2_repeat"
    if gene.startswith(("ZNF", "KRTAP", "GOLGA", "ANKRD")):
        return True, f"repeat_family_{gene[:4]}"
    if ZNF_RE.search(alt_pep):
        return True, "c2h2_motif_repeat"
    ent = _shannon_aa(alt_pep)
    if ent < 2.65:
        return True, f"low_complexity_H={ent:.2f}"
    if len(alt_pep) >= 15:
        km5 = Counter(alt_pep[i : i + 5] for i in range(len(alt_pep) - 4))
        top_kmer, top_cnt = km5.most_common(1)[0]
        if top_cnt >= 3:
            return True, f"tandem_repeat_{top_kmer}x{top_cnt}"
    return False, ""


def _parse_hg38_exons(tx_ids: set) -> Dict[str, List[dict]]:
    """Extract exact hg38 exons (1-based inclusive genomic coords & CDS nt bounds) for target transcripts."""
    exons_by_tx: Dict[str, Dict[int, Tuple[str, int]]] = {t: {} for t in tx_ids}
    cur_t = cur_e = None
    cur_coord = ""
    buf: List[str] = []

    def _flush():
        nonlocal cur_t, cur_e, cur_coord, buf
        if cur_t is not None and cur_e is not None:
            exons_by_tx[cur_t][cur_e] = (cur_coord, len("".join(buf)))
        cur_t = cur_e = None
        cur_coord = ""
        buf = []

    with gzip.open(EXONNUC_PATH, "rt", errors="ignore") as f:
        for line in f:
            if line.startswith(">"):
                _flush()
                parts = line[1:].strip().split()
                toks = parts[0].rsplit("_", 3)
                if len(toks) == 4 and toks[0] in tx_ids and toks[1] == "hg38":
                    cur_t = toks[0]
                    cur_e = int(toks[2])
                    cur_coord = parts[4] if len(parts) >= 5 else ""
                    buf = []
            elif cur_t is not None:
                buf.append(line.strip())
        _flush()

    out: Dict[str, List[dict]] = {}
    for tid, ex_map in exons_by_tx.items():
        cur_nt = 0
        rows = []
        for ei in sorted(ex_map.keys()):
            cstr, slen = ex_map[ei]
            strand = cstr[-1]
            chrom, span = cstr[:-1].split(":")
            gs, ge = map(int, span.split("-"))
            rows.append({
                "exon_idx": ei,
                "chrom": chrom.replace("chr", ""),
                "g_start": gs,
                "g_end": ge,
                "strand": strand,
                "cds_nt_start": cur_nt,
                "cds_nt_end": cur_nt + slen,
                "cds_cod_start": cur_nt // 3,
                "cds_cod_end": (cur_nt + slen + 2) // 3,
                "nt_len": slen,
            })
            cur_nt += slen
        out[tid] = rows
    return out


def main():
    d = json.loads((RESULTS_DIR / "gate3_dual_sweep.json").read_text())
    h = d["human"]
    n_scanned = h["funnel"]["n_transcripts_scanned"]
    hits_all = h["hits_ge12b"]

    decoy_1to1_path = RESULTS_DIR / "gate3_decoys_1to1_20919.json"
    if decoy_1to1_path.exists():
        d1 = json.loads(decoy_1to1_path.read_text())
        n_dec = d1["n_decoys_scanned"]
        dec_hits = d1["decoy_hits_ge10b"]
        decoy_source = decoy_1to1_path.name
    else:
        n_dec = h["funnel"]["n_decoys_scanned"]
        dec_hits = h["decoy_hits_ge10b"]
        decoy_source = "gate3_dual_sweep.json"

    # Normalize ENST00000611155 / XBP1_HUMAN cleanly to XBP1 before deduplication
    for x in hits_all:
        sp_id = (x.get("sprot_hit") or {}).get("sseqid", "")
        if x.get("tx_id", "").startswith("ENST00000611155") or sp_id.endswith("XBP1_HUMAN"):
            x["gene"] = "XBP1"

    def _dedup_hits(rows: List[dict], pred, score_key: str = "lambda_star") -> List[dict]:
        seen = set()
        out = []
        for x in sorted(rows, key=lambda r: r[score_key], reverse=True):
            if not pred(x):
                continue
            g = x["gene"]
            if g in seen:
                continue
            seen.add(g)
            out.append(x)
        return out

    uniq_sense = _dedup_hits(hits_all, lambda x: x["frame"] in ("+1", "+2"))
    uniq_all5 = _dedup_hits(hits_all, lambda x: True)
    uniq_dec_sense = _dedup_hits(dec_hits, lambda x: x.get("frame") in ("+1", "+2"), score_key="score")
    uniq_dec_all5 = _dedup_hits(dec_hits, lambda x: True, score_key="score")

    thresholds = [12.0, 15.0, 17.0, 18.0, 20.0, 25.0, 30.0]

    def _fdr_tbl(uniq_list: List[dict], uniq_dec_list: List[dict], pred_h, pred_d):
        tbl = []
        for thr in thresholds:
            nh = sum(1 for x in uniq_list if x["lambda_star"] >= thr and pred_h(x))
            nd = sum(1 for x in uniq_dec_list if x["score"] >= thr and pred_d(x))
            p_dec = nd / max(1, n_dec)
            fdr = min(1.0, (n_scanned * p_dec) / max(1, nh))
            lo_k = 0.0 if nd == 0 else 0.5 * float(chi2.ppf(0.025, 2 * nd))
            hi_k = 0.5 * float(chi2.ppf(0.975, 2 * (nd + 1)))
            fdr_lo = min(1.0, (n_scanned * (lo_k / max(1, n_dec))) / max(1, nh))
            fdr_hi = min(1.0, (n_scanned * (hi_k / max(1, n_dec))) / max(1, nh))
            tbl.append({
                "threshold_bits": thr,
                "n_human_hits": nh,
                "n_decoy_hits": nd,
                "decoy_ci95": [round(lo_k, 3), round(hi_k, 3)],
                "p_decoy": round(p_dec, 5),
                "empirical_fdr": round(fdr, 4),
                "fdr_ci95": [round(fdr_lo, 4), round(fdr_hi, 4)],
            })
        return tbl

    fdr_sense = _fdr_tbl(
        uniq_sense,
        uniq_dec_sense,
        lambda x: x["frame"] in ("+1", "+2"),
        lambda x: x.get("frame") in ("+1", "+2"),
    )
    fdr_sense_z175 = _fdr_tbl(
        uniq_sense,
        uniq_dec_sense,
        lambda x: x["frame"] in ("+1", "+2") and x["z_block"] >= 1.75,
        lambda x: x.get("frame") in ("+1", "+2") and x.get("z_block", 0.0) >= 1.75,
    )
    fdr_all5_z175 = _fdr_tbl(
        uniq_all5,
        uniq_dec_all5,
        lambda x: x["z_block"] >= 1.75,
        lambda x: x.get("z_block", 0.0) >= 1.75,
    )

    print(f"=== Calibrated Unique-Gene Empirical FDR Tables (Composite Lambda*, {n_dec} Decoys) ===")
    print("Sense +1/+2 (composite):", json.dumps(fdr_sense, indent=2))
    print("Sense +1/+2 & z_block >= 1.75 (composite):", json.dumps(fdr_sense_z175, indent=2))
    print("All-5 & z_block >= 1.75 (composite):", json.dumps(fdr_all5_z175, indent=2))

    # Cohort uses the exact same rule as fdr_sense_z175 at lambda_star >= 17.0 (no ad hoc external mrf gate, no special-case overrides)
    cohort = [
        x for x in uniq_sense
        if x["lambda_star"] >= 17.0 and x["z_block"] >= 1.75
    ]

    classes = {
        "peer_reviewed_control": [],
        "literature_preprint_control": [],
        "prior_preprint_prrc2": [],
        "sprot_isoform_or_readthrough": [],
        "high_gc_or_exon1_cpg": [],
        "repeat_or_znf": [],
        "clean_novel_human_lead": [],
    }

    for x in cohort:
        g = x["gene"]
        if g in ("HEXD", "POLG", "XBP1"):
            classes["peer_reviewed_control"].append(x)
        elif g == "CAMKK2":
            classes["literature_preprint_control"].append(x)
        elif g in ("PRRC2A", "PRRC2B"):
            classes["prior_preprint_prrc2"].append(x)
        elif x.get("is_sprot_isoform_match", False):
            classes["sprot_isoform_or_readthrough"].append(x)
        elif x["gc3_in"] >= 0.80 or (x["is_exon1"] and x["gc3_in"] >= 0.72):
            classes["high_gc_or_exon1_cpg"].append(x)
        else:
            is_rep, rep_why = _is_repeat_or_znf(g, x["alt_pep"])
            if is_rep:
                x["repeat_reason"] = rep_why
                classes["repeat_or_znf"].append(x)
            else:
                x["shannon_aa"] = round(_shannon_aa(x["alt_pep"]), 3)
                classes["clean_novel_human_lead"].append(x)

    assert sum(len(v) for v in classes.values()) == len(cohort), "Class counts must match cohort exactly"

    # Also check clean novel -0/-1 leads (z>=1.75, lambda_star>=25, non-sprot, non-repeat, non-highGC)
    seen_anti = set()
    anti_leads = []
    for x in sorted(hits_all, key=lambda r: r["lambda_star"], reverse=True):
        if x["frame"] in ("+1", "+2"):
            continue
        g = x["gene"]
        if g in seen_anti:
            continue
        seen_anti.add(g)
        if x["lambda_star"] >= 25.0 and x["z_block"] >= 1.75:
            if not x.get("is_sprot_isoform_match") and x["gc3_in"] < 0.75 and not (x["is_exon1"] and x["gc3_in"] >= 0.70):
                is_rep, _ = _is_repeat_or_znf(g, x["alt_pep"])
                if not is_rep:
                    anti_leads.append(x)

    # Extract genomic exons for controls, CAMKK2, PRRC2A/B, novel leads + PLEKHA1
    tx_targets = set()
    for cls_name in ("peer_reviewed_control", "literature_preprint_control", "prior_preprint_prrc2", "clean_novel_human_lead"):
        for x in classes[cls_name]:
            tx_targets.add(x["tx_id"])
    for x in classes["sprot_isoform_or_readthrough"]:
        if x["gene"] == "PLEKHA1":
            tx_targets.add(x["tx_id"])
    for x in anti_leads:
        tx_targets.add(x["tx_id"])

    exons_map = _parse_hg38_exons(tx_targets)
    for x in (
        classes["peer_reviewed_control"]
        + classes["literature_preprint_control"]
        + classes["prior_preprint_prrc2"]
        + classes["clean_novel_human_lead"]
        + [r for r in classes["sprot_isoform_or_readthrough"] if r["gene"] == "PLEKHA1"]
        + anti_leads
    ):
        all_ex = exons_map.get(x["tx_id"], [])
        ov_ex = [ex for ex in all_ex if ex["cds_cod_start"] < x["c_end"] and ex["cds_cod_end"] > x["c_start"]]
        x["all_exons_hg38"] = all_ex
        x["overlap_exons_hg38"] = ov_ex

    print(f"\n=== Triage Summary (Cohort N={len(cohort)}, Exact Partition Sum={sum(len(v) for v in classes.values())}) ===")
    for k, v in classes.items():
        print(f"  {k:30s}: {len(v)} -> {[r['gene'] for r in v]}")
    print(f"  antisense_z175_ge25b          : {len(anti_leads)} -> {[(r['gene'], r['frame'], r['lambda_star']) for r in anti_leads]}")

    print("\n=== Clean Novel Sense Leads Detailed ===")
    for x in classes["clean_novel_human_lead"]:
        ov_str = ";".join(f"chr{e['chrom']}:{e['g_start']}-{e['g_end']}({e['strand']})" for e in x.get("overlap_exons_hg38", []))
        print(
            f"  {x['gene']:12s} {x['tx_id']:18s} {x['frame']} [{x['c_start']:4d}:{x['c_end']:4d}] {x['len_aa']:3d}aa "
            f"[{x['clade']:8s}] L*={x['lambda_star']:6.2f} mrf={x['ell_mrf_bits']:4.1f} z={x['z_block']:4.2f} "
            f"st={x['start_codon']}({x['kozak']}) H={x['shannon_aa']:.2f} | {ov_str}"
        )

    sense_decoy_ge17 = [
        x for x in uniq_dec_sense
        if x["score"] >= 17.0 and x.get("z_block", 0.0) >= 1.75
    ]
    print(f"\n=== 1:1 Matched Sense Decoys Passing (>=17b, z>=1.75): {len(sense_decoy_ge17)} ===")
    for x in sense_decoy_ge17[:12]:
        print(f"  DECOY {x['gene']:14s} {x['tx_id']:18s} {x['frame']} L*={x['score']:6.2f} mrf={x['ell_mrf_bits']:4.1f} z={x['z_block']:4.2f}")

    out = {
        "n_cohort_total": len(cohort),
        "n_decoys_scanned": n_dec,
        "decoy_calibration_source": decoy_source,
        "fdr_tables": {
            "sense_composite": fdr_sense,
            "sense_composite_z175": fdr_sense_z175,
            "all5_composite_z175": fdr_all5_z175,
        },
        "decoy_hits_sense_z175_ge17": sense_decoy_ge17,
        "classes": classes,
        "antisense_z175_ge25b": anti_leads,
    }
    out_path = RESULTS_DIR / "gate3c_human_triage.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
