#!/usr/bin/env python3
"""
Gate 3C Step 4A: Fetch gnomAD v4.1 (GRCh38) Region Variants via Official Skill Wrapper.

Uses /Users/pratik/.gemini/config/plugins/genomics/skills/gnomad_database/scripts/search_variants.py
(polite_http rate-limited) to fetch variants across exact dual-coding exon spans for:
  - Peer-reviewed controls: HEXD, POLG
  - Prior preprint controls: PRRC2A, PRRC2B (symlinks/reuses cached region JSON if valid)
  - Clean novel human sense cohort (all 17 Class 5 leads)

Note: Run sandboxed first; only use BypassSandbox=true if network is blocked.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
GNOMAD_CACHE = RESULTS_DIR / "cache" / "gnomad_v4"
WRAPPER = Path("/Users/pratik/.gemini/config/plugins/genomics/skills/gnomad_database/scripts/search_variants.py")
PRE_CACHE = Path("/Users/pratik/Development/Sequencing/human_relevance_screen/results")


def _merge_spans(exons: List[dict], max_gap: int = 15000) -> List[Tuple[str, int, int]]:
    if not exons:
        return []
    by_chr: Dict[str, List[Tuple[int, int]]] = {}
    for ex in exons:
        ch = str(ex["chrom"]).replace("chr", "")
        gs, ge = int(ex["g_start"]), int(ex["g_end"])
        by_chr.setdefault(ch, []).append((min(gs, ge), max(gs, ge)))
    merged: List[Tuple[str, int, int]] = []
    for ch, spans in sorted(by_chr.items()):
        spans.sort()
        cs, ce = spans[0]
        for s, e in spans[1:]:
            if s - ce <= max_gap:
                ce = max(ce, e)
            else:
                merged.append((ch, cs, ce))
                cs, ce = s, e
        merged.append((ch, cs, ce))
    return merged


def _is_valid_json(p: Path) -> bool:
    if not p.exists() or p.stat().st_size == 0:
        return False
    try:
        d = json.loads(p.read_text())
        return "data" in d and d["data"].get("region") is not None
    except Exception:
        return False


def _load_manifest(manifest_path: Path) -> Dict[str, List[int]]:
    if not manifest_path.exists():
        return {}
    try:
        return json.loads(manifest_path.read_text())
    except Exception:
        return {}


def _span_covered(cached_span: List[int] | None, ch: str, gs: int, ge: int) -> bool:
    if not cached_span or len(cached_span) != 3:
        return False
    c_ch, c_gs, c_ge = str(cached_span[0]), int(cached_span[1]), int(cached_span[2])
    return c_ch == str(ch) and c_gs <= int(gs) and c_ge >= int(ge)


def main():
    GNOMAD_CACHE.mkdir(parents=True, exist_ok=True)
    manifest_path = GNOMAD_CACHE / "span_manifest.json"
    manifest = _load_manifest(manifest_path)
    triage = json.loads((RESULTS_DIR / "gate3c_human_triage.json").read_text())
    classes = triage["classes"]

    targets = (
        classes.get("peer_reviewed_control", [])
        + classes.get("literature_preprint_control", [])
        + classes.get("prior_preprint_prrc2", [])
        + classes.get("clean_novel_human_lead", [])
    )

    jobs: List[Tuple[str, str, int, int, Path]] = []
    for rec in targets:
        gene = rec["gene"]
        if gene == "PRRC2A" and (PRE_CACHE / "gnomad_PRRC2A_plus2_region.json").exists():
            print(f"[SKIP] {gene}: reusing {PRE_CACHE / 'gnomad_PRRC2A_plus2_region.json'}")
            continue
        if gene == "PRRC2B" and (PRE_CACHE / "gnomad_PRRC2B_plus2_region.json").exists():
            print(f"[SKIP] {gene}: reusing {PRE_CACHE / 'gnomad_PRRC2B_plus2_region.json'}")
            continue
        spans = _merge_spans(rec.get("overlap_exons_hg38", []), max_gap=15000)
        valid_ch = {str(i) for i in range(1, 23)} | {"X", "Y"}
        for idx, (ch, gs, ge) in enumerate(spans):
            if ch not in valid_ch:
                print(f"[SKIP ALT CONTIG] {gene} chr{ch}:{gs}-{ge} (not indexed in gnomAD v4.1)")
                continue
            out_p = GNOMAD_CACHE / f"{gene}_reg{idx}.json"
            key = out_p.name
            if _is_valid_json(out_p):
                if key not in manifest or _span_covered(manifest.get(key), ch, gs, ge):
                    if key not in manifest:
                        # Record baseline span from existing pre-manifest cache
                        manifest[key] = [str(ch), int(gs), int(ge)]
                    print(f"[CACHED] {gene} chr{ch}:{gs}-{ge} -> {out_p.name}")
                    continue
                print(f"[EXPAND] {gene} chr{ch}:{gs}-{ge} exceeds cached {manifest.get(key)}; re-fetching")
            jobs.append((gene, ch, gs, ge, out_p))

    print(f"\nTotal gnomAD region queries to fetch via official wrapper: {len(jobs)}")
    for i, (gene, ch, gs, ge, out_p) in enumerate(jobs, 1):
        print(f"  [{i}/{len(jobs)}] Fetching {gene} chr{ch}:{gs}-{ge}...", flush=True)
        subprocess.run([
            "uv", "run", str(WRAPPER),
            "--chrom", str(ch),
            "--start", str(gs),
            "--end", str(ge),
            "--dataset", "gnomad_r4",
            "--output", str(out_p),
        ], check=True)
        if not _is_valid_json(out_p):
            raise RuntimeError(f"gnomAD returned invalid/empty region payload for {gene} chr{ch}:{gs}-{ge}")
        manifest[out_p.name] = [str(ch), int(gs), int(ge)]
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))

    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    print("\nAll gnomAD v4.1 cohort regions cached successfully.")


if __name__ == "__main__":
    main()
