#!/usr/bin/env python3
"""
1:1 Matched Exon-Codon-Reversed Decoy Calibration Across All 20,919 Human Transcripts.

Streams every canonical human protein-coding transcript identically to
scripts/08_run_gate3_dual_sweep.py (min_species=8, min_codons=80), constructs its
exact exon-codon-reversed real-data decoy, and evaluates scan_alignment_all_frames
under the exact same thresholds and frame selection rule (top-scoring frame
dhits[0] with min_len=35, min_lambda_star=10.0) to match real human hits 1:1.

Writes results/gate3_decoys_1to1_20919.json.
"""

from __future__ import annotations

import concurrent.futures
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rescode.alignments import iter_ucsc_exon_nuc_transcripts, load_kgxref
from rescode.mdl_dual import make_exon_codon_reversed_decoy, scan_alignment_all_frames

RESULTS_DIR = ROOT / "results"
KGXREF_PATH = Path("/Users/pratik/Development/Sequencing/human_relevance_screen/data/kgXref.txt.gz")
EXONNUC_PATH = Path("/Users/pratik/Development/Sequencing/human_relevance_screen/data/knownCanonical.exonNuc.fa.gz")


def _scan_one_decoy(
    item: Tuple[str, str, List[str], np.ndarray, List[Tuple[int, int, str]]]
) -> Tuple[float, Optional[dict]]:
    """Worker: scan one exon-codon-reversed decoy transcript identically to target scan."""
    tx_id, gene, species, seq_codons, exon_bounds = item
    rev = make_exon_codon_reversed_decoy(seq_codons, exon_bounds=exon_bounds)
    dhits = scan_alignment_all_frames(
        rev,
        min_len=35,
        min_lambda_star=10.0,
        allow_sparse_stops=True,
        species_names=species,
        exon_bounds=exon_bounds,
    )
    if not dhits:
        return 0.0, None
    db = dhits[0]
    sc = float(db["lambda_star"])
    info = {
        "score": round(sc, 3),
        "gene": gene,
        "tx_id": tx_id,
        "frame": db["frame"],
        "len_aa": int(db["len_aa"]),
        "ell_mrf_bits": round(float(db["ell_mrf_bits"]), 3),
        "z_block": round(float(db["z_block"]), 3),
        "delta_4d": round(float(db["delta_4d"]), 4),
    }
    return sc, info


def main(workers: int = 8) -> None:
    print("=" * 72)
    print("GATE 3B-1TO1: Full 20,919-Transcript Matched Exon-Reversed Decoy Scan")
    print("=" * 72)
    t0 = time.time()
    xref = load_kgxref(KGXREF_PATH)
    special_map = {"ENST00000357304": "PRRC2B"}

    batch: List[Tuple[str, str, List[str], np.ndarray, List[Tuple[int, int, str]]]] = []
    n_scanned = 0
    decoy_scores: List[float] = []
    decoy_hits_ge10b: List[dict] = []

    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        for rec in iter_ucsc_exon_nuc_transcripts(EXONNUC_PATH, min_species=8, min_codons=80):
            n_scanned += 1
            tid = rec["tx_id"]
            base = tid.split(".")[0]
            gene = special_map.get(base) or xref.get(tid, xref.get(base, {})).get("gene", "") or tid
            eb = [(int(x[0]), int(x[1]), str(x[2]) if len(x) > 2 else "") for x in rec["exon_bounds"]]
            batch.append((tid, gene, rec["species"], rec["seq_codons"], eb))

            if len(batch) >= 300:
                for sc, info in ex.map(_scan_one_decoy, batch, chunksize=20):
                    decoy_scores.append(sc)
                    if info is not None and sc >= 10.0:
                        decoy_hits_ge10b.append(info)
                batch.clear()
                if n_scanned % 3000 < 300:
                    n_sense17 = sum(
                        1 for d in decoy_hits_ge10b
                        if d["score"] >= 17.0 and d["frame"] in ("+1", "+2") and d["z_block"] >= 1.75
                    )
                    print(
                        f"  Progress: {n_scanned} decoys, {len(decoy_hits_ge10b)} hits >=10b, "
                        f"sense(>=17b,z>=1.75)={n_sense17} ({time.time() - t0:.1f}s)"
                    )

        if batch:
            for sc, info in ex.map(_scan_one_decoy, batch, chunksize=20):
                decoy_scores.append(sc)
                if info is not None and sc >= 10.0:
                    decoy_hits_ge10b.append(info)

    decoy_hits_ge10b.sort(key=lambda d: d["score"], reverse=True)
    dec_arr = np.asarray(decoy_scores, dtype=np.float64)
    elapsed = round(time.time() - t0, 2)

    out = {
        "n_decoys_scanned": int(n_scanned),
        "elapsed_s": elapsed,
        "decoy_max": round(float(np.max(dec_arr)), 3) if len(dec_arr) else 0.0,
        "decoy_p99": round(float(np.percentile(dec_arr, 99.0)), 3) if len(dec_arr) else 0.0,
        "decoy_p999": round(float(np.percentile(dec_arr, 99.9)), 3) if len(dec_arr) else 0.0,
        "decoy_hits_ge10b": decoy_hits_ge10b,
    }
    out_path = RESULTS_DIR / "gate3_decoys_1to1_20919.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nCompleted {n_scanned} 1:1 decoys in {elapsed}s -> {out_path}")
    print(f"Total decoy hits >=10b: {len(decoy_hits_ge10b)} | max={out['decoy_max']}b | p99={out['decoy_p99']}b | p999={out['decoy_p999']}b")


if __name__ == "__main__":
    main()
