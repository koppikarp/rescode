# RESCODE: Residual Evolutionary Selection under Competing Decodings

**RESCODE** is a two-layer generative auditing suite and compiled C++17 / Python toolkit for discovering non-canonical genetic codes, programmed ribosomal frameshifts, overlapping ("overprinted") protein-coding genes, and second-order autoregulatory recoding circuits directly from comparative genomic sequences and human population variation.

## Two-Layer Statistical Architecture

Rather than claiming one approximate joint probability over incompatible alignment formats, RESCODE operates as an explicitly separated two-layer generative auditing suite:

1. **Layer 1 ($\Gamma_{\mathrm{code}}$; `mdl_code.py`)**: Audits 64-codon translation rules directly from six-frame `diamond blastx -F 15` BTOP alignments against Swiss-Prot using conditional Le--Gascuel (LG) amino-acid substitution likelihoods (`stop_to_sense`, `sense_to_sense`), mutually exclusive Event A/B/C boundary scoring (`sense_to_stop`), and $\ge 4$-nt homopolymer-masked per-occurrence Binomial frameshift likelihoods (`llr_rate >= 10.0` bits and codon slip rate $\ge 8\%$). Matches unmodified `Codetta` on standard shifts (`1.000` vs. `0.894` ROC-AUC across `Codetta`'s 7-clade domain, where the gap hinges on `MG676224`) while extending coverage to sense-to-stop reassignments and programmed frameshifts (`1.000` vs. `0.839` across all 8 clades; `0.993` vs. `0.830` when adding the high-GC `AGG:R->K` confounder `GCA_026989495.1`) with `0/35` canonical negative false positives.
2. **Layer 2 ($\Gamma_{\mathrm{dual}}$; `transfer_matrix.py`, `ctmc_dual.py`, `mdl_dual.py`)**: Serves as a high-specificity, frame-resolving adjudication filter and cross-frame shadow subtractor downstream of fast synonymous pre-screens ($Z_{4\mathrm{D}}$):
   - **Theorem 1 (Dinucleotide-Coupled Local-$\mathrm{GC}_3$ Transfer Matrix)**: Exact $O(L)$ Boltzmann MRF stop-codon null with junction dinucleotide potentials compiled in C++17 (`2,421x` to `5,917x` faster than $10^5$-draw backward-pass Boltzmann chain samples, matching Monte Carlo within $|z| \le 1.21$).
   - **Theorem 2 (Conditioned Cross-Frame Shadowing)**: Forward--backward dynamic programming computes exact induced opposite-strand stop depletion $\mathbf{E}_{\Gamma_0}[S_{f_2} \mid S_{f_1}=s_1]$, suppressing $-0$ mirror shadows cast by $+1/+2$ overprints.
   - **Theorem 3 (Leaf-Rerooted 61-State Decoupled-LG CTMC)**: Rerooting the phylogeny at the observed reference leaf eliminates static stop-depletion double-counting, decouples empirical LG chemistry ($\eta_0 = 0.35$) from $\omega_0$ to prevent Frame-0 position-1/position-2 polarity traps against two-class cis-RNA nulls ($\Gamma_{\mathrm{cis}}$), applies stop-alphabet flank-compatibility masking, and calibrates block correlation via unbiased (`ddof=1`) 3-codon block-variance scaling (a Godambe-inspired sandwich approximation). Achieves `0.897` ROC-AUC on published conserved overlaps vs. 34 hard negatives (`0.505` for unmodified `OLGenie.pl`, `0.922` for $Z_{4\mathrm{D}}$; `0.912` across all 9 conserved overlaps including `Arch-1` C5-MTase and `PRRC2A/B`), running `26.5x` faster than `OLGenie.pl` (`1,778.2 ms` vs. `47,204.7 ms`; `Z_4D` `44.1 ms`) with `0%` non-readthrough hard-negative FPR, `0/100` random exon-reversed decoys at $\ge 12\,$bits, and a `32.4%` (`95%` CI `22.6%--45.1%`) empirical human sense FDR calibrated against 1:1 (`20,919`) matched exon-reversed decoys.
   - **Theorem 4 (Exact 3-Stratum Fisher Noncentral Hypergeometric CMH; `pop_genetics.py`)**: Convolves `CpG_Ti`, `nonCpG_Ti`, and `Tv` strata without asymptotic $\chi^2$ approximations on gnomAD v4.1 variants, with Benjamini--Hochberg multiple-testing control.
3. **Closed-Loop Pass-2 & Wet-Lab Outputs (`pass2.py`)**: Release-factor lock auditing (e.g. *aRF1* R123 / *RF2* checks), translational access context, 4-stop GFF3/FAA/FFN re-annotation, and bystander-free SpCas9-NGG/NG CBE & Prime Editing knockout switches.

## Repository Structure

```text
rescode/
├── pyproject.toml
├── CITATION.cff
├── LICENSE                                  # MIT license
├── rescode/
│   ├── _fast/rescode_fast.cpp               # C++17 dinucleotide TM, FB shadow, Householder-QL, Kadane DP
│   ├── genetics.py                          # Genetic codes, 64x64 pair_stop, LG exchangeability matrices
│   ├── transfer_matrix.py                   # ctypes bindings + NumPy fallback for Theorems 1 & 2
│   ├── ctmc_dual.py                         # Leaf-rerooted 61-state CTMC, flank-compatibility mask, block scaling
│   ├── mdl_code.py                          # Layer 1 conditional LG, Events A/B/C, homopolymer masking
│   ├── mdl_dual.py                          # Layer 2 composite scanner & GSC tree weighting
│   ├── pop_genetics.py                      # Exact 3-stratum Fisher noncentral hypergeometric CMH
│   ├── pass2.py                             # Release-factor locks, splice/Kozak, CBE/PE switches, GFF3/LC-MS
│   ├── alignments.py                        # UCSC 100-way reader & Swiss-Prot Star-MSA builder
│   ├── simulator.py                         # 61-state LG-CTMC, WC-stem cis-RNA & homopolymer simulator
│   └── cli.py                               # `rescode` CLI
├── tests/
│   ├── test_rescode_core.py                   # 9-test mathematical parity & null-calibration unit suite
│   ├── test_pop_and_eval_regressions.py       # 3-test CMH, PR-AUC tie, and N-terminal start regression suite
│   └── test_layer2_numerical_and_safety_regressions.py # 10-test Layer 2 stability, CTMC, C++ & gap-sentinel suite
├── scripts/
│   ├── 06b_run_gate2_real_baselines.py      # Head-to-head vs unmodified Codetta (HMMER 3.4) & OLGenie.pl
│   ├── 07_run_gate3_code_sweep.py           # 708 prokaryotes + 4,279 INPHARED phages Layer 1 sweep
│   ├── 08_run_gate3_dual_sweep.py           # 20,919 human transcripts + prok/phage MSAs
│   ├── 09_audit_prok_phage_leads.py         # GTDB CheckM/RF1-RF2 & Swiss-Prot BLASTP audit
│   ├── 10_human_cohort_triage.py            # Empirical FDR triage & exact hg38 exon mapping
│   ├── 11_fetch_gnomad_v4_cohort.py         # gnomAD v4.1 cohort fetch
│   ├── 12_compute_gnomad_cmh_cohort.py      # Theorem 4 per-locus, BH-adjusted & pooled CMH audit
│   ├── 13_run_v2_synthetic_calibration.py   # TM speedup, +1/+2 cis stress, power horizon & shadowing
│   ├── 14_run_1to1_human_decoys.py          # Full 1:1 matched 20,919 exon-reversed human decoy sweep
│   └── ...
├── results/                                 # Reproducible JSON outputs (cache/ gitignored)
└── preprint/
    ├── rescode_preprint.tex / .pdf
    ├── rescode_supplement.tex / .pdf
    └── figures/ (Matplotlib vector PDFs & PNGs)
```

## Installation, Build & Verification

Requires Python $\ge 3.10$, `numpy`, and `scipy` (and `clang++` to recompile the optional C++17 accelerator). Build the C++17 shared library and run the 22-test unit and regression suite:

```bash
clang++ -O3 -std=c++17 -shared -fPIC rescode/_fast/rescode_fast.cpp -o rescode/_fast/_rescode_fast.so
PYTHONPATH=. uv run --offline --with numpy --with scipy python3 tests/test_rescode_core.py -v
PYTHONPATH=. uv run --offline --with numpy --with scipy python3 tests/test_pop_and_eval_regressions.py -v
PYTHONPATH=. uv run --offline --with numpy --with scipy python3 tests/test_layer2_numerical_and_safety_regressions.py -v
```

Reproduce the benchmarks, synthetic calibration, figures, and PDFs:

```bash
PYTHONPATH=. uv run --offline --with numpy --with scipy python3 scripts/06b_run_gate2_real_baselines.py
PYTHONPATH=. uv run --offline --with numpy --with scipy python3 scripts/13_run_v2_synthetic_calibration.py
./preprint/figures/build_all.sh
cd preprint && tectonic rescode_preprint.tex && tectonic rescode_supplement.tex
```
