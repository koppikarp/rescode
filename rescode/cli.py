"""
Command-Line Interface for RESCODE (Residual Evolutionary Selection under Competing
Decodings).

Subcommands:
  - benchmark:   Run synthetic transfer-matrix vs Monte Carlo and Gamma_cis calibration
  - code-scan:   Scan raw FASTA genome(s) for genetic code perturbations (Gamma_code)
  - prok-dual:   Scan DIAMOND BTOP family star-MSAs for overlapping genes (Gamma_dual)
  - dual-scan:   Scan UCSC knownCanonical exon alignments across 5 alternative frames
  - pop-audit:   Run 3-stratum exact CMH population-genetic purifying selection test
  - pass2:       Run closed-loop Pass-2 recoding / translational-access auditing
  - switches:    Design bystander-free F0=syn / Ff=stop single-nucleotide switches
  - reannotate:  Re-annotate a genome FASTA under an updated genetic code + LC-MS targets
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from rescode import __version__
from rescode.alignments import (
    iter_ucsc_exon_nuc_transcripts,
    load_kgxref,
    project_diamond_hits_to_family_msas,
)
from rescode.genetics import GeneticCode, STD_CODE, encode_codons
from rescode.mdl_code import (
    parse_diamond_hits_grouped,
    read_fasta_any,
    run_batched_diamond_blastx,
    score_genome_code_residuals,
)
from rescode.mdl_dual import evaluate_dual_interval, scan_alignment_all_frames
from rescode.pass2 import (
    audit_post_code_recoding_locus,
    audit_post_dual_translational_access,
    design_bystander_free_switches,
    reannotate_genome_with_code,
)
from rescode.pop_genetics import audit_cds_population_selection
from rescode.simulator import simulate_alignment
from rescode.transfer_matrix import (
    compute_flanking_codon_probs,
    exact_conditioned_shadow,
    exact_stop_null,
)


def _cmd_benchmark(args: argparse.Namespace) -> int:
    rng = np.random.default_rng(args.seed)
    n_rep = args.n_rep
    results = {"gamma0": [], "gamma_cis": [], "gamma_dual": []}
    for mode in ("gamma0", "gamma_cis", "gamma_dual"):
        for _ in range(n_rep):
            mat = simulate_alignment(mode=mode, frame_label=args.frame, rng=rng)
            ev = evaluate_dual_interval(mat, 40, 120, args.frame)
            results[mode].append(ev["lambda_star"])
    summary = {
        k: {
            "n": len(v),
            "median_lambda_star": round(float(np.median(v)), 2),
            "frac_gt_15": round(float(np.mean(np.array(v) > 15.0)), 4),
            "frac_gt_20": round(float(np.mean(np.array(v) > 20.0)), 4),
        }
        for k, v in results.items()
    }
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_code_scan(args: argparse.Namespace) -> int:
    t0 = time.time()
    contigs = read_fasta_any(args.fasta)
    tsv_path = Path(args.cache_tsv) if args.cache_tsv else Path(args.fasta + ".rescode_dmnd.tsv")
    run_batched_diamond_blastx(
        [(args.id, args.fasta)],
        args.db,
        tsv_path,
        threads=args.threads,
        fast_mode=not args.sensitive,
    )
    hits = parse_diamond_hits_grouped(tsv_path, split_prefix=True).get(args.id, [])
    res = score_genome_code_residuals(args.id, hits, contigs=contigs)
    res["elapsed_s"] = round(time.time() - t0, 2)
    out_txt = json.dumps(res, indent=2)
    if args.out:
        Path(args.out).write_text(out_txt)
    else:
        print(out_txt)
    return 0


def _cmd_prok_dual(args: argparse.Namespace) -> int:
    hits_by_gid = parse_diamond_hits_grouped(args.diamond_tsv, split_prefix=not args.no_prefix)
    msas = project_diamond_hits_to_family_msas(
        hits_by_gid, min_genomes=args.min_genomes
    )
    hits = []
    for fkey, msa in msas.items():
        res = scan_alignment_all_frames(
            msa["seq_codons"], min_len=args.min_len, min_lambda_star=args.min_bits
        )
        for r in res:
            r["family"] = fkey
            r["rep_sseqid"] = msa["rep_sseqid"]
            r["n_genomes"] = len(msa["genome_ids"])
            hits.append(r)
    hits.sort(key=lambda x: x["lambda_star"], reverse=True)
    out = {"n_families_tested": len(msas), "n_hits": len(hits), "hits": hits[: args.top]}
    txt = json.dumps(out, indent=2)
    if args.out:
        Path(args.out).write_text(txt)
    else:
        print(txt)
    return 0


def _cmd_dual_scan(args: argparse.Namespace) -> int:
    xref = load_kgxref(args.kgxref) if args.kgxref else {}
    hits = []
    n_scanned = 0
    for rec in iter_ucsc_exon_nuc_transcripts(args.exon_nuc):
        n_scanned += 1
        tx = rec["tx_id"]
        info = xref.get(tx) or xref.get(tx.split(".")[0]) or {"gene": tx}
        eb = [
            (int(x[0]), int(x[1]), str(x[2]) if len(x) > 2 else "")
            for x in rec.get("exon_bounds", [])
        ] or None
        res = scan_alignment_all_frames(
            rec["seq_codons"],
            min_len=args.min_len,
            min_lambda_star=args.min_bits,
            species_names=rec.get("species"),
            exon_bounds=eb,
        )
        for r in res:
            r["tx_id"] = tx
            r["gene"] = info.get("gene", tx)
            hits.append(r)
        if args.limit and n_scanned >= args.limit:
            break
    hits.sort(key=lambda x: x["lambda_star"], reverse=True)
    out = {"n_transcripts": n_scanned, "n_hits": len(hits), "hits": hits[: args.top]}
    txt = json.dumps(out, indent=2)
    if args.out:
        Path(args.out).write_text(txt)
    else:
        print(txt)
    return 0


def _cmd_pop_audit(args: argparse.Namespace) -> int:
    seqs = read_fasta_any(args.fasta)
    cds = next(iter(seqs.values()))
    snvs = set()
    with open(args.snvs) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            p = line.split("\t")
            if len(p) >= 2:
                snvs.add((int(p[0]), p[1].upper()))
    res = audit_cds_population_selection(cds, args.nt_start, args.nt_end, args.frame, snvs)
    print(json.dumps(res, indent=2))
    return 0


def _cmd_pass2(args: argparse.Namespace) -> int:
    seqs = read_fasta_any(args.fasta)
    clade = list(seqs.values())
    code_new = GeneticCode("custom", {args.reassigned_stop: "*"})
    res = audit_post_code_recoding_locus(clade, args.reassigned_stop, args.ancestral_aa, code_new)
    print(json.dumps({"n_locked": len(res), "hits": res}, indent=2))
    return 0


def _cmd_switches(args: argparse.Namespace) -> int:
    seqs = read_fasta_any(args.fasta)
    cds = next(iter(seqs.values()))
    sw = design_bystander_free_switches(cds, args.nt_start, args.nt_end, args.frame)
    print(json.dumps({"n_switches": len(sw), "switches": sw[: args.top]}, indent=2))
    return 0


def _cmd_reannotate(args: argparse.Namespace) -> int:
    contigs = read_fasta_any(args.fasta)
    res = reannotate_genome_with_code(contigs, extra_stop=args.extra_stop, min_orf_aa=args.min_aa)
    txt = json.dumps(res, indent=2)
    if args.out:
        Path(args.out).write_text(txt)
    else:
        print(txt)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="rescode",
        description="RESCODE: Residual Evolutionary Selection under Competing Decodings",
    )
    p.add_argument("--version", action="version", version=f"rescode {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("benchmark", help="Run synthetic calibration benchmark")
    pb.add_argument("--n-rep", type=int, default=30)
    pb.add_argument("--frame", default="+2")
    pb.add_argument("--seed", type=int, default=42)
    pb.set_defaults(func=_cmd_benchmark)

    pc = sub.add_parser("code-scan", help="Scan a genome FASTA for genetic code shifts")
    pc.add_argument("fasta")
    pc.add_argument("--db", required=True, help="DIAMOND Swiss-Prot .dmnd database")
    pc.add_argument("--id", default="query")
    pc.add_argument("--cache-tsv", default=None)
    pc.add_argument("--threads", type=int, default=8)
    pc.add_argument("--sensitive", action="store_true")
    pc.add_argument("--out", default=None)
    pc.set_defaults(func=_cmd_code_scan)

    pp = sub.add_parser("prok-dual", help="Discover overprinted genes from DIAMOND TSV")
    pp.add_argument("diamond_tsv")
    pp.add_argument("--min-genomes", type=int, default=8)
    pp.add_argument("--min-len", type=int, default=35)
    pp.add_argument("--min-bits", type=float, default=15.0)
    pp.add_argument("--no-prefix", action="store_true")
    pp.add_argument("--top", type=int, default=50)
    pp.add_argument("--out", default=None)
    pp.set_defaults(func=_cmd_prok_dual)

    pd = sub.add_parser("dual-scan", help="Scan UCSC exonNuc alignment for dual-coding genes")
    pd.add_argument("exon_nuc")
    pd.add_argument("--kgxref", default=None)
    pd.add_argument("--min-len", type=int, default=35)
    pd.add_argument("--min-bits", type=float, default=15.0)
    pd.add_argument("--limit", type=int, default=0)
    pd.add_argument("--top", type=int, default=100)
    pd.add_argument("--out", default=None)
    pd.set_defaults(func=_cmd_dual_scan)

    ps = sub.add_parser("switches", help="Design bystander-free F0=syn / Ff=stop switches")
    ps.add_argument("fasta")
    ps.add_argument("--nt-start", type=int, required=True)
    ps.add_argument("--nt-end", type=int, required=True)
    ps.add_argument("--frame", required=True, choices=("+1", "+2"))
    ps.add_argument("--top", type=int, default=20)
    ps.set_defaults(func=_cmd_switches)

    ppo = sub.add_parser("pop-audit", help="Run 3-stratum exact CMH population-genetic test")
    ppo.add_argument("fasta")
    ppo.add_argument("--snvs", required=True, help="TSV of 0-based nt_pos and alt_base")
    ppo.add_argument("--nt-start", type=int, required=True)
    ppo.add_argument("--nt-end", type=int, required=True)
    ppo.add_argument("--frame", required=True, choices=("+1", "+2"))
    ppo.set_defaults(func=_cmd_pop_audit)

    pp2 = sub.add_parser("pass2", help="Run Pass-2 post-code recoding residual audit on aligned clade CDSs")
    pp2.add_argument("fasta")
    pp2.add_argument("--reassigned-stop", required=True)
    pp2.add_argument("--ancestral-aa", required=True)
    pp2.set_defaults(func=_cmd_pass2)

    pr = sub.add_parser("reannotate", help="Re-annotate genome under reassigned stop codon")
    pr.add_argument("fasta")
    pr.add_argument("--extra-stop", required=True)
    pr.add_argument("--min-aa", type=int, default=80)
    pr.add_argument("--out", default=None)
    pr.set_defaults(func=_cmd_reannotate)

    return p


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
