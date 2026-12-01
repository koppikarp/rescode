#!/usr/bin/env python3
"""
Step 5: Annotation-Blind Pan-Phage & Prokaryotic Dual-Coding Overprint Discovery.

Reuses the cached DIAMOND BTOP TSVs from Step 4 (291 prokaryotes + 5,063 INPHARED
bacteriophages) — ZERO C5-MTase hardcoding!
Projects EVERY qualifying Swiss-Prot gene family into Frame-0 codon-aligned Star-MSAs
and scans all 5 alternative reading frames via exact Transfer-Matrix stop-null +
Conditioned Shadowing + 3-phase preservation + adversarial Gamma_cis arbitration.

Also cross-checks the full 30-genome C5-MTase Arch 1 cohort vs 26 homology-negative
controls and emits bystander-free F0=syn / F+1=stop alleles in phage P1 dmt and
top newly surfaced phage/prokaryotic dual-coding leads.

Saves results to rescode/results/prok_phage_dual_audit.json.
"""
from __future__ import annotations

import concurrent.futures
import json
import time
from pathlib import Path

import numpy as np

from rescode.alignments import cluster_sprot_hits_to_family_msas
from rescode.genetics import STD_CODE, encode_codons
from rescode.mdl_code import parse_diamond_hits_grouped, read_fasta_any
from rescode.mdl_dual import evaluate_dual_interval, scan_prok_family_with_subarch
from rescode.pass2 import design_bystander_free_switches
from rescode.transfer_matrix import (
    compute_flanking_codon_probs,
    exact_conditioned_shadow,
    exact_stop_null,
)

SEQ_ROOT = Path("/Users/pratik/Development/Sequencing")
RES_DIR = Path(__file__).resolve().parents[1] / "results"
CACHE_DIR = RES_DIR / "cache"
OUT_PATH = RES_DIR / "prok_phage_dual_audit.json"


SPROT_FASTA = SEQ_ROOT / "shared_data" / "uniprot" / "uniprot_sprot.fasta.gz"


def _eval_family_worker(item: tuple[str, dict]) -> list[dict]:
    fkey, msa = item
    res = scan_prok_family_with_subarch(
        msa["seq_codons"], min_len=35, min_lambda_star=12.0
    )
    out = []
    pos_map = msa["ref_aa_positions"]
    for r in res:
        r["family"] = fkey
        r["rep_sseqid"] = msa["rep_sseqid"]
        r["n_sprot_merged"] = msa.get("n_sprot_merged", 1)
        r["rep_slen"] = msa["rep_slen"]
        r["n_genomes_in_msa"] = len(msa["genome_ids"])
        r["ref_aa_start"] = int(pos_map[r["c_start"]]) + 1
        r["ref_aa_end"] = int(pos_map[r["c_end"] - 1]) + 1
        sub_idx = r.pop("sub_indices", None)
        if sub_idx:
            r["sample_genomes"] = [msa["genome_ids"][i] for i in sub_idx[:8]]
        else:
            r["sample_genomes"] = msa["genome_ids"][:6]
        out.append(r)
    return out


def scan_corpus_diamond_msas(tsv_path: Path, split_prefix: bool, min_genomes: int) -> dict:
    t0 = time.time()
    hits_by_gid = parse_diamond_hits_grouped(tsv_path, split_prefix=split_prefix)
    msas = cluster_sprot_hits_to_family_msas(
        hits_by_gid, SPROT_FASTA, min_genomes=min_genomes, min_pident=30.0, min_cov_frac=0.45, min_len_aa=110
    )
    print(f"[{tsv_path.name}] Projected {len(msas)} homology-clustered gene-family Star-MSAs ({time.time()-t0:.1f}s)...", flush=True)

    all_hits = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        for res_list in ex.map(_eval_family_worker, msas.items(), chunksize=16):
            all_hits.extend(res_list)

    all_hits.sort(key=lambda x: x["lambda_star"], reverse=True)
    return {
        "n_families_tested": len(msas),
        "n_hits_ge12bits": len(all_hits),
        "n_hits_ge15bits": sum(1 for h in all_hits if h["lambda_star"] >= 15.0),
        "n_hits_ge20bits": sum(1 for h in all_hits if h["lambda_star"] >= 20.0),
        "elapsed_s": round(time.time() - t0, 2),
        "top_40": all_hits[:40],
    }


def audit_c5mtase_30_cohort() -> dict:
    """
    Reproduce exact Transfer-Matrix stop-purging and Conditioned Shadowing across
    the 30 canonical-PCQ Arch 1 C5-MTase genomes vs 26 homology-negative controls.
    """
    c5_path = SEQ_ROOT / "c5mtase-plus1-overprint/data/gtdb2339_c5mtase_plus1_census.json"
    ctrl_path = SEQ_ROOT / "c5mtase-plus1-overprint/data/gtdb2339_ctrl_c5mtases.json"
    p1_path = SEQ_ROOT / "c5mtase-plus1-overprint/data/phage_p1_dmt_cds.fna"

    c5_data = json.loads(c5_path.read_text())
    ctrl_data = json.loads(ctrl_path.read_text())

    # Deduplicate to unique genomes carrying canonical-PCQ Arch 1 (FPCQ/TPCQ/SPCQ)
    arch1_recs = []
    seen_acc = set()
    for r in c5_data["overprinted"]:
        if r.get("arch") == "ARCH1_OVERPRINTED_FULL_IX" and r["motif4"] in ("FPCQ", "TPCQ", "SPCQ"):
            if r["acc"] not in seen_acc:
                seen_acc.add(r["acc"])
                arch1_recs.append(r)

    def eval_single_mtase(rec: dict, is_ctrl: bool = False) -> dict | None:
        hnt = rec["hnt"].upper()
        n_cod = len(hnt) // 3
        if n_cod < 200:
            return None
        cods = encode_codons(hnt[: 3 * n_cod])
        # Center on PCQ motif (index `pcq` if present, else search PCQ)
        pcq = rec.get("pcq")
        if pcq is None:
            pcq = rec["hprot"].find("PCQ") - 1
        if pcq < 35 or pcq + 120 > n_cod:
            return None
        c_s = max(0, pcq - 30)
        c_e = min(n_cod, pcq + 120)
        flank = np.concatenate([cods[: max(0, c_s - 5)], cods[min(n_cod, c_e + 5) :]])
        sub = cods[c_s:c_e]
        if np.any(sub < 0) or len(flank) < 30:
            return None
        probs = compute_flanking_codon_probs(flank, pseudocount=0.25)

        obs_by_fr = STD_CODE.count_stops_all_frames(hnt[3 * c_s : 3 * c_e])
        tm_p1 = exact_stop_null(sub, probs, "+1", obs_stops=obs_by_fr["+1"])
        tm_m0 = exact_stop_null(sub, probs, "-0", obs_stops=obs_by_fr["-0"])
        cond_m0 = exact_conditioned_shadow(
            sub, probs, "+1", "-0", target_k=obs_by_fr["+1"]
        ) if obs_by_fr["+1"] <= 5 else tm_m0["expected_stops"]

        return {
            "acc": rec["acc"],
            "motif4": rec["motif4"],
            "obs_p1": obs_by_fr["+1"],
            "exp_p1": round(tm_p1["expected_stops"], 3),
            "p_p1": tm_p1["p_tail"],
            "bits_p1": round(tm_p1["surprise_bits"], 2),
            "obs_m0": obs_by_fr["-0"],
            "uncond_exp_m0": round(tm_m0["expected_stops"], 3),
            "cond_exp_m0": round(cond_m0, 3),
            "obs_p2": obs_by_fr["+2"],
            "obs_m1": obs_by_fr["-1"],
            "obs_m2": obs_by_fr["-2"],
        }

    ov_rows = [x for r in arch1_recs if (x := eval_single_mtase(r)) is not None]
    ctrl_rows = [x for r in ctrl_data["controls"] if (x := eval_single_mtase(r, True)) is not None]

    # Full MAFFT codon-MSA RESCODE MDL evaluation of Arch-1 vs Controls
    def _mafft_msa_rescode(recs: list[dict]) -> list[dict]:
        import subprocess, tempfile
        from rescode.genetics import CODON_TO_IDX
        from rescode.mdl_dual import scan_alignment_all_frames
        seen = set(); uniq = []
        for r in recs:
            if r["acc"] not in seen and len(r.get("hnt", "")) >= 600:
                seen.add(r["acc"]); uniq.append(r)
        with tempfile.TemporaryDirectory() as td:
            faa = Path(td) / "in.faa"
            with open(faa, "w") as f:
                for r in uniq:
                    f.write(f">{r['acc']}\n{r['hprot']}\n")
            res = subprocess.run(["mafft", "--quiet", "--auto", str(faa)], capture_output=True, text=True, check=True)
            seqs = {}; cur = None; buf = []
            for l in res.stdout.splitlines():
                if l.startswith(">"):
                    if cur: seqs[cur] = "".join(buf)
                    cur = l[1:].split()[0]; buf = []
                else:
                    buf.append(l.strip())
            if cur: seqs[cur] = "".join(buf)
        L = len(next(iter(seqs.values())))
        mat = np.full((len(uniq), L), -1, dtype=np.int32)
        for ri, r in enumerate(uniq):
            aseq = seqs[r["acc"]]; hnt = r["hnt"].upper(); ci = 0
            for col, ch in enumerate(aseq):
                if ch != "-":
                    if 3 * ci + 3 <= len(hnt):
                        mat[ri, col] = CODON_TO_IDX.get(hnt[3 * ci : 3 * ci + 3], -1)
                    ci += 1
        keep = np.where((mat[0] >= 0) & (np.mean(mat >= 0, axis=0) >= 0.70))[0]
        return scan_alignment_all_frames(mat[:, keep], min_len=35, min_lambda_star=-20.0, allow_sparse_stops=True)

    arch1_msa_hits = _mafft_msa_rescode(arch1_recs)
    ctrl_msa_hits = _mafft_msa_rescode(ctrl_data["controls"])

    # Phage P1 dmt switch design (overprint spans ~FPCQ-30..FPCQ+130)
    p1_seqs = read_fasta_any(p1_path)
    p1_cds = next(iter(p1_seqs.values()))
    p1_prot = STD_CODE.translate(p1_cds, 0)
    pcq_idx = p1_prot.find("PCQ")
    p1_nt_s = max(1, (pcq_idx - 20) * 3)
    p1_nt_e = min(len(p1_cds) - 3, (pcq_idx + 125) * 3)
    p1_switches = design_bystander_free_switches(p1_cds, p1_nt_s, p1_nt_e, "+1")

    return {
        "n_arch1_evaluated": len(ov_rows),
        "n_ctrl_evaluated": len(ctrl_rows),
        "arch1_median_obs_p1": float(np.median([r["obs_p1"] for r in ov_rows])),
        "arch1_median_exp_p1": float(np.median([r["exp_p1"] for r in ov_rows])),
        "arch1_median_obs_m0": float(np.median([r["obs_m0"] for r in ov_rows])),
        "arch1_median_uncond_exp_m0": float(np.median([r["uncond_exp_m0"] for r in ov_rows])),
        "arch1_median_cond_exp_m0": float(np.median([r["cond_exp_m0"] for r in ov_rows])),
        "ctrl_median_obs_p1": float(np.median([r["obs_p1"] for r in ctrl_rows])),
        "ctrl_median_exp_p1": float(np.median([r["exp_p1"] for r in ctrl_rows])),
        "arch1_msa_rescode_hits": arch1_msa_hits,
        "ctrl_msa_rescode_hits": ctrl_msa_hits,
        "arch1_rows": ov_rows,
        "p1_dmt_switches_top10": p1_switches[:10],
    }


def main():
    t0 = time.time()
    prok_tsv = CACHE_DIR / "prok_panel_sprot.tsv"
    phage_tsv = CACHE_DIR / "inphared_5063_sprot.tsv"

    print("1. Scanning annotation-blind prokaryotic family Star-MSAs...")
    prok_dual = scan_corpus_diamond_msas(prok_tsv, split_prefix=True, min_genomes=8)
    print(f"Prok families tested: {prok_dual['n_families_tested']}, hits >=15b: {prok_dual['n_hits_ge15bits']}")
    for h in prok_dual["top_40"][:10]:
        print(f"  {h['family']:14s} {h['frame']:3s} {h['len_aa']:3d}aa d4d={h['delta_4d']:.3f} L*={h['lambda_star']:6.1f}b (n={h['n_genomes_in_msa']})")

    print("2. Scanning annotation-blind INPHARED 5,063-phage family Star-MSAs...")
    phage_dual = scan_corpus_diamond_msas(phage_tsv, split_prefix=False, min_genomes=8)
    print(f"Phage families tested: {phage_dual['n_families_tested']}, hits >=15b: {phage_dual['n_hits_ge15bits']}")
    for h in phage_dual["top_40"][:10]:
        print(f"  {h['family']:14s} {h['frame']:3s} {h['len_aa']:3d}aa d4d={h['delta_4d']:.3f} L*={h['lambda_star']:6.1f}b (n={h['n_genomes_in_msa']})")

    print("3. Auditing 30-genome C5-MTase Arch 1 cohort & Phage P1 dmt switches...")
    c5_audit = audit_c5mtase_30_cohort()

    payload = {
        "elapsed_s": round(time.time() - t0, 2),
        "prokaryote_blind_scan": prok_dual,
        "phage_blind_scan": phage_dual,
        "c5mtase_cohort_audit": c5_audit,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(f"Saved -> {OUT_PATH}")


if __name__ == "__main__":
    main()
