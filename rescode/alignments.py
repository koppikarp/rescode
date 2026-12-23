"""
Alignment ingestion and projection utilities:
  1. Streaming parser for UCSC knownCanonical.exonNuc.fa.gz + kgXref.txt.gz.
  2. Annotation-blind DIAMOND BTOP-to-Codon Star-MSA projector for raw prokaryotic
     and bacteriophage genomes (zero Prodigal/PGAP/MAFFT dependency).
"""
from __future__ import annotations

import collections
import gzip
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from rescode.genetics import CODON_TO_IDX, STANDARD_TABLE_STR, encode_codons, revcomp

VALID_BASES = set("ACGT")
BS = chr(92)
BTOP_RE = re.compile(r"(\d+|\\-|/-|[A-Z*-]{2})")

PANEL_32_SPECIES: Tuple[str, ...] = (
    "hg38", "rheMac3", "calJac3", "micMur1",
    "mm10", "rn5", "cavPor3", "oryCun2",
    "canFam3", "felCat5", "equCab2", "bosTau7", "susScr3", "myoLuc2", "sorAra2",
    "loxAfr3", "dasNov3",
    "monDom5", "sarHar1", "ornAna1",
    "galGal4", "taeGut2", "melUnd1", "allMis1", "chrPic1", "anoCar2",
    "xenTro7",
    "latCha1", "danRer7", "oryLat2", "gasAcu1", "tetNig2",
)


def load_kgxref(kgxref_path: str | Path) -> Dict[str, Dict[str, str]]:
    """Load UCSC kgXref.txt.gz mapping transcript IDs to gene symbols & descriptions."""
    xref: Dict[str, Dict[str, str]] = {}
    with gzip.open(kgxref_path, "rt", errors="ignore") as f:
        for line in f:
            cols = line.rstrip("\n").split("\t")
            if len(cols) >= 8:
                kg = cols[0]
                rec = {
                    "refseq": cols[1],
                    "uniprot": cols[2],
                    "sp_id": cols[3],
                    "gene": cols[4],
                    "desc": cols[7][:140],
                }
                xref[kg] = rec
                kg_base = kg.split(".")[0]
                if kg_base not in xref:
                    xref[kg_base] = rec
    return xref


def iter_ucsc_exon_nuc_transcripts(
    exon_nuc_path: str | Path,
    species_panel: Sequence[str] = PANEL_32_SPECIES,
    min_species: int = 8,
    min_codons: int = 80,
) -> Iterator[Dict[str, object]]:
    """
    Stream UCSC knownCanonical.exonNuc.fa.gz transcript-by-transcript and yield
    stitched Frame-0 alignments encoded as int32 matrices (row 0 = hg38).
    """
    panel_set = set(species_panel)
    sp_order = [sp for sp in species_panel if sp != "hg38"]

    cur_tx: Optional[str] = None
    exons: Dict[int, Dict[str, str]] = collections.defaultdict(dict)
    exon_coords: Dict[int, str] = {}

    cur_sp: Optional[str] = None
    cur_ei: Optional[int] = None
    buf: List[str] = []

    def flush_entry():
        nonlocal cur_sp, cur_ei, buf
        if cur_tx is not None and cur_sp is not None and cur_ei is not None and cur_sp in panel_set:
            exons[cur_ei][cur_sp] = "".join(buf).upper()
        cur_sp = None
        cur_ei = None
        buf = []

    def build_transcript(tx_id: str) -> Optional[Dict[str, object]]:
        if not exons:
            return None
        ord_idx = sorted(exons.keys())
        hg_parts = []
        exon_bounds = []
        cur_nt = 0
        for ei in ord_idx:
            s_hg = exons[ei].get("hg38")
            if not s_hg:
                return None
            exon_bounds.append((cur_nt, cur_nt + len(s_hg), exon_coords.get(ei, "")))
            hg_parts.append(s_hg)
            cur_nt += len(s_hg)
        hg_cds = "".join(hg_parts)
        L_nt = len(hg_cds)
        if L_nt < 3 * min_codons or L_nt % 3 != 0:
            return None

        kept_names = ["hg38"]
        kept_seqs = [hg_cds]
        for sp in sp_order:
            parts = []
            valid_nt = 0
            for ei in ord_idx:
                s_hg = exons[ei]["hg38"]
                s_sp = exons[ei].get(sp)
                if s_sp and len(s_sp) == len(s_hg):
                    parts.append(s_sp)
                    valid_nt += len(s_sp) - s_sp.count("-") - s_sp.count("N")
                else:
                    parts.append("-" * len(s_hg))
            if valid_nt >= 0.45 * L_nt:
                kept_names.append(sp)
                kept_seqs.append("".join(parts))

        if len(kept_names) < min_species:
            return None

        n_cod = L_nt // 3
        mat = np.full((len(kept_names), n_cod), -1, dtype=np.int32)
        for r_idx, seq_s in enumerate(kept_seqs):
            mat[r_idx] = encode_codons(seq_s)

        return {
            "tx_id": tx_id,
            "species": kept_names,
            "hg_cds": hg_cds,
            "seq_codons": mat,
            "exon_bounds": exon_bounds,
            "n_exons": len(ord_idx),
        }

    with gzip.open(exon_nuc_path, "rt", errors="ignore") as f:
        for line in f:
            if line.startswith(">"):
                flush_entry()
                parts = line[1:].strip().split()
                toks = parts[0].rsplit("_", 3)
                if len(toks) != 4:
                    continue
                tx, sp, ei_s = toks[0], toks[1], toks[2]
                if cur_tx is not None and tx != cur_tx:
                    rec = build_transcript(cur_tx)
                    if rec is not None:
                        yield rec
                    exons = collections.defaultdict(dict)
                    exon_coords = {}
                cur_tx = tx
                if sp in panel_set:
                    cur_sp = sp
                    cur_ei = int(ei_s)
                    if sp == "hg38" and len(parts) >= 5:
                        exon_coords[cur_ei] = parts[4]
                else:
                    cur_sp = None
                    cur_ei = None
            elif cur_sp is not None:
                buf.append(line.strip())

    flush_entry()
    if cur_tx is not None:
        rec = build_transcript(cur_tx)
        if rec is not None:
            yield rec


def _project_hit_to_ref_grid(hit: dict) -> Optional[np.ndarray]:
    """
    Project a single DIAMOND blastx BTOP hit onto the reference protein's amino-acid
    coordinate array [0 .. slen), storing codon index [0..63] or -1.
    Marks codons immediately preceding gaps/frameshifts as -1 to preserve true
    physical DNA adjacency between consecutive reference columns.
    """
    slen = int(hit["slen"])
    sstart = int(hit["sstart"]) - 1  # 0-based
    qframe = int(hit["qframe"])
    dna = revcomp(hit["qseq"]) if qframe < 0 else hit["qseq"]
    dna = dna.upper()
    dna_len = len(dna)
    btop = hit["btop"]

    arr = np.full(slen, -1, dtype=np.int32)
    nt = 0
    s_pos = sstart
    tokens = BTOP_RE.findall(btop)
    prev_s = -1

    for tok in tokens:
        if tok[0].isdigit():
            k = int(tok)
            for j in range(k):
                if 0 <= s_pos < slen and nt + 3 <= dna_len:
                    cidx = CODON_TO_IDX.get(dna[nt : nt + 3], -1)
                    if cidx >= 0:
                        arr[s_pos] = cidx
                        prev_s = s_pos
                nt += 3
                s_pos += 1
        elif tok == BS + "-":
            if 0 <= prev_s < slen:
                arr[prev_s] = -1
            nt += 1
        elif tok == "/-":
            if 0 <= prev_s < slen:
                arr[prev_s] = -1
            nt -= 1
        else:
            q_ch, s_ch = tok[0], tok[1]
            if q_ch != "-" and s_ch != "-":
                if 0 <= s_pos < slen and nt + 3 <= dna_len:
                    cidx = CODON_TO_IDX.get(dna[nt : nt + 3], -1)
                    if cidx >= 0:
                        arr[s_pos] = cidx
                        prev_s = s_pos
                nt += 3
                s_pos += 1
            elif q_ch != "-":
                if 0 <= prev_s < slen:
                    arr[prev_s] = -1
                nt += 3
            elif s_ch != "-":
                if 0 <= prev_s < slen:
                    arr[prev_s] = -1
                s_pos += 1
    return arr


def _gene_family_key(sseqid: str) -> str:
    """Group Swiss-Prot accessions by gene prefix (e.g. sp|P12345|DNMT1_HUMAN -> DNMT1; tr|..|.. -> sseqid)."""
    parts = sseqid.split("|")
    entry = parts[-1]
    if "_" in entry:
        return entry.split("_", 1)[0]
    return sseqid


def _trim_with_gap_sentinels(raw_mat: np.ndarray, keep_cols: np.ndarray) -> Tuple[np.ndarray, List[int]]:
    """
    Slice raw_mat along keep_cols while inserting a single -1 sentinel column
    wherever dropped columns break reference DNA adjacency (keep_cols[k+1] != keep_cols[k] + 1).
    Prevents non-adjacent codons from being stitched into phantom adjacent pairs.
    """
    n_sp = raw_mat.shape[0]
    out_cols: List[np.ndarray] = []
    out_pos: List[int] = []
    prev_c: Optional[int] = None
    gap_col = np.full((n_sp, 1), -1, dtype=raw_mat.dtype)
    for c_raw in keep_cols:
        c = int(c_raw)
        if prev_c is not None and c != prev_c + 1:
            out_cols.append(gap_col)
            out_pos.append(-1)
        out_cols.append(raw_mat[:, c : c + 1])
        out_pos.append(c)
        prev_c = c
    if not out_cols:
        return np.empty((n_sp, 0), dtype=raw_mat.dtype), []
    return np.hstack(out_cols), out_pos


def project_diamond_hits_to_family_msas(
    hits_by_gid: Dict[str, List[dict]],
    min_genomes: int = 8,
    min_pident: float = 32.0,
    min_cov_frac: float = 0.50,
    min_len_aa: int = 120,
    group_by_gene_prefix: bool = True,
) -> Dict[str, Dict[str, object]]:
    """
    Annotation-blind projection of raw DIAMOND blastx hits across genomes/phages into
    Frame-0 codon-aligned Star-MSAs grouped by Swiss-Prot gene family (selecting the
    representative sseqid with maximal length/coverage per family, and keeping best hit
    per genome).
    """
    # Collect best hit per (family_key, gid)
    by_family_sseq: Dict[str, Dict[str, List[Tuple[str, dict]]]] = collections.defaultdict(
        lambda: collections.defaultdict(list)
    )
    for gid, hits in hits_by_gid.items():
        for h in hits:
            if h["pident"] < min_pident or h["slen"] < min_len_aa:
                continue
            cov = (h["send"] - h["sstart"] + 1) / max(1, h["slen"])
            if cov < min_cov_frac:
                continue
            fkey = _gene_family_key(h["sseqid"]) if group_by_gene_prefix else h["sseqid"]
            by_family_sseq[fkey][h["sseqid"]].append((gid, h))

    msas: Dict[str, Dict[str, object]] = {}
    for fkey, sseq_dict in by_family_sseq.items():
        # Pick the representative sseqid with the most unique genomes (tiebreak by max bitscore sum)
        best_sseq = None
        best_score = (-1, -1.0)
        for sseq, items in sseq_dict.items():
            uniq_g = len({g for g, _ in items})
            tot_bs = sum(h["bitscore"] for _, h in items)
            if (uniq_g, tot_bs) > best_score:
                best_score = (uniq_g, tot_bs)
                best_sseq = sseq
        if best_sseq is None or best_score[0] < min_genomes:
            continue

        # Deduplicate 1 best hit per genome for this representative sseqid
        best_per_gid: Dict[str, dict] = {}
        for gid, h in sseq_dict[best_sseq]:
            if gid not in best_per_gid or h["bitscore"] > best_per_gid[gid]["bitscore"]:
                best_per_gid[gid] = h

        if len(best_per_gid) < min_genomes:
            continue

        # Project onto reference AA grid, choose the best-covered genome as row 0 (reference)
        rows = []
        for gid, h in best_per_gid.items():
            arr = _project_hit_to_ref_grid(h)
            if arr is not None:
                n_cov = int(np.sum(arr >= 0))
                if n_cov >= min_len_aa * 0.5:
                    rows.append((n_cov, h["bitscore"], gid, h, arr))

        if len(rows) < min_genomes:
            continue

        rows.sort(key=lambda x: (x[0], x[1]), reverse=True)
        # Keep columns covered in >= 40% of aligned genomes and valid in row 0
        raw_mat = np.vstack([r[4] for r in rows])
        col_cov = np.mean(raw_mat >= 0, axis=0)
        keep_cols = np.where((raw_mat[0] >= 0) & (col_cov >= 0.45))[0]
        if len(keep_cols) < 100:
            continue

        # Preserve -1 sentinels wherever dropped columns break reference codon adjacency
        trimmed, ref_pos = _trim_with_gap_sentinels(raw_mat, keep_cols)
        msas[fkey] = {
            "family": fkey,
            "rep_sseqid": best_sseq,
            "rep_slen": int(rows[0][3]["slen"]),
            "genome_ids": [r[2] for r in rows],
            "hit_meta": [
                {
                    "gid": r[2],
                    "contig": r[3]["contig"],
                    "qstart": r[3]["qstart"],
                    "qend": r[3]["qend"],
                    "qframe": r[3]["qframe"],
                    "pident": r[3]["pident"],
                }
                for r in rows
            ],
            "ref_aa_positions": ref_pos,
            "seq_codons": trimmed,
        }
    return msas


def cluster_sprot_hits_to_family_msas(
    hits_by_gid: Dict[str, List[dict]],
    sprot_fasta_gz: str | Path,
    min_genomes: int = 8,
    min_pident: float = 30.0,
    min_cov_frac: float = 0.45,
    min_len_aa: int = 110,
    threads: int = 8,
) -> Dict[str, Dict[str, object]]:
    """
    Annotation-blind Homology-Clustered Star-MSA projection:
      1. Extracts unique Swiss-Prot proteins hit in DIAMOND blastx output.
      2. Runs fast all-vs-all DIAMOND blastp across those reference proteins to build
         sequence-homology connected components (uniting families like C5-MTases that
         carry ~30 distinct restriction-enzyme gene names in Swiss-Prot).
      3. Re-aligns DNA hits of multi-protein clusters onto each cluster's single
         representative hub protein in one batched DIAMOND blastx call so every
         homolog projects onto one unified Frame-0 codon alignment grid.
    """
    # Collect qualifying hits
    qual_hits: Dict[str, List[Tuple[str, dict]]] = collections.defaultdict(list)
    for gid, hits in hits_by_gid.items():
        for h in hits:
            if h["pident"] < min_pident or h["slen"] < min_len_aa:
                continue
            cov = (h["send"] - h["sstart"] + 1) / max(1, h["slen"])
            if cov < min_cov_frac:
                continue
            qual_hits[h["sseqid"]].append((gid, h))

    if not qual_hits:
        return {}

    target_ids = set(qual_hits.keys())
    ref_seqs: Dict[str, str] = {}
    cur_id: Optional[str] = None
    buf: List[str] = []
    with gzip.open(sprot_fasta_gz, "rt", errors="ignore") as f:
        for line in f:
            if line.startswith(">"):
                if cur_id is not None:
                    ref_seqs[cur_id] = "".join(buf)
                tok = line[1:].strip().split()[0]
                if tok in target_ids:
                    cur_id = tok
                    buf = []
                else:
                    cur_id = None
            elif cur_id is not None:
                buf.append(line.strip())
        if cur_id is not None:
            ref_seqs[cur_id] = "".join(buf)

    # Union-Find over sseqids via fast all-vs-all diamond blastp
    parent = {s: s for s in target_ids}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    with tempfile.TemporaryDirectory() as tmpd:
        tmp_dir = Path(tmpd)
        ref_faa = tmp_dir / "refs.faa"
        with open(ref_faa, "w") as f:
            for sid, seq in ref_seqs.items():
                f.write(f">{sid}\n{seq}\n")

        ref_dmnd = tmp_dir / "refs.dmnd"
        subprocess.run(
            ["diamond", "makedb", "--in", str(ref_faa), "-d", str(ref_dmnd), "--quiet"],
            check=True,
        )
        ava_tsv = tmp_dir / "ava.tsv"
        subprocess.run(
            [
                "diamond", "blastp",
                "-d", str(ref_dmnd),
                "-q", str(ref_faa),
                "--sensitive", "--evalue", "1e-4", "-k", "50",
                "--threads", str(threads), "--quiet",
                "--outfmt", "6", "qseqid", "sseqid", "pident", "length",
                "-o", str(ava_tsv),
            ],
            check=True,
        )
        with open(ava_tsv) as f:
            for line in f:
                p = line.rstrip("\n").split("\t")
                if len(p) >= 4 and p[0] != p[1]:
                    if int(p[3]) >= 60:
                        if p[0] in parent and p[1] in parent:
                            union(p[0], p[1])

        comps: Dict[str, List[str]] = collections.defaultdict(list)
        for sid in target_ids:
            comps[find(sid)].append(sid)

        # Keep components with >= min_genomes distinct genomes
        single_comps = []
        multi_comps = []
        hub_by_comp: Dict[str, str] = {}
        for root, sids in comps.items():
            uniq_g = {gid for sid in sids for gid, _ in qual_hits[sid]}
            if len(uniq_g) < min_genomes:
                continue
            # Choose hub sseqid with highest genome count + bitscore
            hub = max(
                sids,
                key=lambda sid: (
                    len({g for g, _ in qual_hits[sid]}),
                    sum(h["bitscore"] for _, h in qual_hits[sid]),
                ),
            )
            hub_by_comp[root] = hub
            if len(sids) == 1:
                single_comps.append((root, hub))
            else:
                multi_comps.append((root, hub, sids))

        # Re-align DNA of multi-member clusters against their single hub protein
        hub_hits: Dict[str, Dict[str, dict]] = collections.defaultdict(dict)
        if multi_comps:
            hub_faa = tmp_dir / "hubs.faa"
            with open(hub_faa, "w") as f:
                for root, hub, _ in multi_comps:
                    if hub in ref_seqs:
                        f.write(f">{hub}\n{ref_seqs[hub]}\n")
            hub_dmnd = tmp_dir / "hubs.dmnd"
            subprocess.run(
                ["diamond", "makedb", "--in", str(hub_faa), "-d", str(hub_dmnd), "--quiet"],
                check=True,
            )

            dna_fna = tmp_dir / "cluster_loci.fna"
            idx_to_meta = {}
            q_idx = 0
            with open(dna_fna, "w") as f:
                for root, hub, sids in multi_comps:
                    # Collect up to 2 distinct non-overlapping loci per genome in this cluster
                    loci_by_gid: Dict[str, List[dict]] = collections.defaultdict(list)
                    for sid in sids:
                        for gid, h in qual_hits[sid]:
                            loci_by_gid[gid].append(h)
                    for gid, hlist in loci_by_gid.items():
                        hlist.sort(key=lambda x: x["bitscore"], reverse=True)
                        kept_locs = []
                        for h in hlist:
                            s, e = min(h["qstart"], h["qend"]), max(h["qstart"], h["qend"])
                            if any(
                                h["contig"] == kh["contig"]
                                and min(e, max(kh["qstart"], kh["qend"])) - max(s, min(kh["qstart"], kh["qend"])) > 100
                                for kh in kept_locs
                            ):
                                continue
                            kept_locs.append(h)
                            if len(kept_locs) >= 2:
                                break
                        for loc_i, h in enumerate(kept_locs):
                            dna = revcomp(h["qseq"]) if int(h["qframe"]) < 0 else h["qseq"]
                            dna = dna.upper()
                            qid = f"Q{q_idx}"
                            locus_tag = gid if loc_i == 0 else f"{gid}#loc{loc_i}"
                            idx_to_meta[qid] = (root, hub, locus_tag, h["contig"])
                            f.write(f">{qid}\n{dna}\n")
                            q_idx += 1

            re_tsv = tmp_dir / "realign.tsv"
            subprocess.run(
                [
                    "diamond", "blastx",
                    "-d", str(hub_dmnd),
                    "-q", str(dna_fna),
                    "--sensitive", "--query-gencode", "11",
                    "--evalue", "1e-4", "-k", "8",
                    "--threads", str(threads), "--quiet",
                    "--outfmt", "6",
                    "qseqid", "sseqid", "pident", "length", "qstart", "qend",
                    "sstart", "send", "slen", "evalue", "bitscore", "qframe", "qseq", "btop",
                    "-o", str(re_tsv),
                ],
                check=True,
            )
            with open(re_tsv) as f:
                for line in f:
                    p = line.rstrip("\n").split("\t")
                    if len(p) < 14:
                        continue
                    qid, target_hub = p[0], p[1]
                    root, expected_hub, gid, orig_ctg = idx_to_meta[qid]
                    if target_hub != expected_hub:
                        continue
                    bs = float(p[10])
                    if gid not in hub_hits[root] or bs > hub_hits[root][gid]["bitscore"]:
                        hub_hits[root][gid] = {
                            "contig": orig_ctg,
                            "sseqid": target_hub,
                            "pident": float(p[2]),
                            "aln_len": int(p[3]),
                            "qstart": int(p[4]),
                            "qend": int(p[5]),
                            "sstart": int(p[6]),
                            "send": int(p[7]),
                            "slen": int(p[8]),
                            "evalue": float(p[9]),
                            "bitscore": bs,
                            "qframe": int(p[11]),
                            "qseq": p[12],
                            "btop": p[13],
                        }

        # Project all components into codon MSAs
        msas: Dict[str, Dict[str, object]] = {}
        all_build = []
        for root, hub in single_comps:
            best_per_gid: Dict[str, dict] = {}
            for gid, h in qual_hits[hub]:
                if gid not in best_per_gid or h["bitscore"] > best_per_gid[gid]["bitscore"]:
                    best_per_gid[gid] = h
            all_build.append((root, hub, best_per_gid, 1))
        for root, hub, sids in multi_comps:
            all_build.append((root, hub, hub_hits[root], len(sids)))

        for root, hub, best_per_gid, n_sids in all_build:
            if len(best_per_gid) < min_genomes:
                continue
            rows = []
            for gid, h in best_per_gid.items():
                arr = _project_hit_to_ref_grid(h)
                if arr is not None:
                    n_cov = int(np.sum(arr >= 0))
                    if n_cov >= min_len_aa * 0.5:
                        rows.append((n_cov, h["bitscore"], gid, h, arr))
            if len(rows) < min_genomes:
                continue
            rows.sort(key=lambda x: (x[0], x[1]), reverse=True)
            raw_mat = np.vstack([r[4] for r in rows])
            col_cov = np.mean(raw_mat >= 0, axis=0)
            keep_cols = np.where((raw_mat[0] >= 0) & (col_cov >= 0.45))[0]
            if len(keep_cols) < 100:
                continue
            fkey = _gene_family_key(hub)
            if fkey in msas:
                fkey = f"{fkey}_{len(msas)}"
            trimmed, ref_pos = _trim_with_gap_sentinels(raw_mat, keep_cols)
            msas[fkey] = {
                "family": fkey,
                "rep_sseqid": hub,
                "n_sprot_merged": n_sids,
                "rep_slen": int(rows[0][3]["slen"]),
                "genome_ids": [r[2] for r in rows],
                "ref_aa_positions": ref_pos,
                "seq_codons": trimmed,
            }
        return msas
