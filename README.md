# RESCODE: Residual Evolutionary Selection under Competing Decoding Grammars

**RESCODE** is a unified Minimum Description Length (MDL) statistical framework and compiled C++17 / Python toolkit for discovering non-canonical genetic codes, programmed ribosomal frameshifts, overlapping ("overprinted") protein-coding genes, and second-order autoregulatory recoding circuits directly from comparative genomic sequence and human population variation.

## Core Mathematical Architecture

RESCODE replaces ad hoc single-anomaly scanners with a formal hierarchy of competing decoding grammars $\Gamma = (\mathcal{C}, \mathcal{F}, \mathcal{E})$ evaluated via tree-weighted MDL bit savings and an adversarial cis-RNA/compositional margin $\Lambda^* = \min(\Lambda_{\text{vs }\Gamma_0}, \Lambda_{\text{vs }\Gamma_{\text{cis}}})$:

1. **Exact $O(L)$ Transfer-Matrix Stop-Codon Null (`rescode_fast.cpp`)**: Computes exact zero-stop log-probabilities $\log_2 p_0(f)$ and exact stop-count distributions across all five alternative frames ($+1, +2, -0, -1, -2$) without Monte Carlo sampling variance ($412\times\text{--}487\times$ faster than $10^5$-draw permutation at $0.19\text{--}0.48\,\mathrm{ms}$ per interval).
2. **Conditioned Cross-Frame Shadowing Theorem**: Forward--backward dynamic programming computes exact induced opposite-strand stop depletion $\mathbf{E}_{\Gamma_0}[S_{f_2} \mid S_{f_1}=s_1]$, eliminating $-0$ mirror shadows cast by $+1/+2$ dual-coding genes.
3. **3-Phase AA-Transition-Conditioned Preservation & Adversarial $\Gamma_{\mathrm{cis}}$ Null**: Separates dual protein-coding selection from RNA secondary-structure hairpins and editing duplexes (suppressing $\Gamma_{\mathrm{cis}}$ false positives from $83.67\%$ to $0.33\%$ at $\Lambda^* \ge 15\,\mathrm{bits}$, and $0.00\%$ at $\ge 20\,\mathrm{bits}$).
4. **Exact 3-Stratum Noncentral Hypergeometric CMH (`pop_genetics.py`)**: Convolves `CpG_Ti`, `nonCpG_Ti`, and `Tv` strata without asymptotic $\chi^2$ approximations for sparse human resequencing polymorphism counts.
5. **Closed-Loop Pass-2 & Wet-Lab Outputs (`pass2.py`)**: Performs release-factor autoregulatory lock audits (e.g., *aRF1* Arg123 under `CGA->*`), GTEx splice/Kozak/uoORF reinitiation audits, 4-stop proteome re-annotation (GFF3/FAA/FFN + non-tryptic LC-MS/MS precursor $\mathrm{MH}^+$), and bystander-free SpCas9 NGG-PAM CBE/prime-editor switch design.

## Repository Structure

```text
rescode/
├── pyproject.toml                 # Package metadata & console script entry point
├── CITATION.cff                   # Citation metadata
├── LICENSE                        # MIT license
├── rescode/                       # Core Python package + compiled C++17 kernels
│   ├── _fast/rescode_fast.cpp     # O(L) transfer matrix, forward-backward shadow, Kadane DP
│   ├── genetics.py                # Codon tables, 64x64 pair_stop & nsr_4d tensors
│   ├── transfer_matrix.py         # ctypes interface + pure-NumPy parity fallback
│   ├── mdl_code.py                # Unified 64-codon DIAMOND BTOP perturbation channel
│   ├── mdl_dual.py                # Multi-species GSC-weighted & Star-MSA dual-frame scanner
│   ├── pop_genetics.py            # Exact 3-stratum Fisher noncentral hypergeometric CMH
│   ├── pass2.py                   # Release-factor lock, Kozak/uoORF access, CBE switches, GFF3/LC-MS
│   ├── alignments.py              # UCSC 100-way reader & Swiss-Prot Star-MSA builder
│   ├── simulator.py               # Adversarial cis-RNA, dual-coding & code-shift simulator
│   └── cli.py                     # Unified `rescode` CLI
├── tests/test_rescode_core.py     # Mathematical parity & null-calibration unit suite
├── scripts/
│   ├── 01_run_synthetic_calibration.py
│   ├── 02_run_prok_phage_code_audit.py
│   ├── 03_run_prok_phage_dual_audit.py
│   ├── 04_run_human_100way_audit.py
│   └── 05_compile_master_results.py
├── results/master_rescode_results.json
└── preprint/
    ├── rescode_preprint.tex / .pdf
    ├── rescode_supplement.tex / .pdf
    └── figures/ (Fignimble + Matplotlib vector PDFs)
```

## Installation & Build

Dependencies: Python $\ge 3.10$, `numpy`, `scipy`; external CLI tools `diamond` and `mafft` are required only for raw metagenome/MSA scans. To rebuild the C++17 shared library from source:

```bash
clang++ -O3 -std=c++17 -shared -fPIC rescode/_fast/rescode_fast.cpp -o rescode/_fast/_rescode_fast.so
pip install -e .
```

Or run directly without system installation via `uv`:

```bash
PYTHONPATH=/Users/pratik/Development/Sequencing/rescode uv run --offline --with numpy --with scipy python -m rescode.cli --help
```

## CLI Usage

```bash
rescode benchmark --len 120 --n-mc 100000
rescode code-scan --fasta genomes/ --sprot swissprot.dmnd --out code_audit.json
rescode prok-dual --fasta genomes/ --sprot swissprot.dmnd --out dual_hits.json
rescode dual-scan --msa alignment.fa --out transcript_hits.json
rescode pop-audit --variants gnomad.tsv --cds cds.fa --frame +2 --out cmh.json
rescode pass2 --mode code --msa arf1_clade.fa --codon CGA
rescode switches --cds gene.fa --frame +2 --cstart 68 --cend 226
rescode reannotate --fasta contig.fa --stop-codon CGA --out-prefix repaired
```

## Verification & Reproducibility

Run the full mathematical unit suite (`8/8` parity tests covering C++17 vs. NumPy, $10^5$-draw MC convergence, Conditioned Shadowing Theorem, 3-stratum CMH, 3-phase neutral calibration, and prefix-sum Kadane optimality):

```bash
PYTHONPATH=/Users/pratik/Development/Sequencing/rescode uv run --offline --with numpy --with scipy python -m unittest discover -s tests -v
```

Reproduce all manuscript figures and PDFs:

```bash
./preprint/figures/build_all.sh
cd preprint && tectonic rescode_preprint.tex && tectonic rescode_supplement.tex
```
