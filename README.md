# Modeling Cotranscriptional Riboswitch Regulation from Sequence Using Pretrained RNA Representations and Continuous-Time Markov Kinetics

This repository implements a prefix-based neural-kinetic model of cotranscriptional ZTP riboswitch regulation. Rather than applying an RNA encoder only to the completed transcript, we evaluate a pretrained RNA structure encoder ([RibonanzaNet](https://github.com/Shujun-He/RibonanzaNet)) on truncated $5'$ transcript prefixes ($20, 40, \dots, L\,$nt) and propagate folding probabilities through a three-state continuous-time Markov chain (CTMC) conditioned on ligand concentration ($z$) and nucleoside triphosphate (NTP) time-scaling factor ($\gamma_N$).

---

## Repository Structure

```text
ztp-cotrans-ctmc/
├── src/
│   └── prefix_ctmc.py                  # Prefix RibonanzaNet wrapper, top-J pair module, FP64 K-state CTMC, Beta-Binomial loss & LoRA
├── models/
│   └── ribonanzanet_pretrained/          # RibonanzaNet architecture & config (place RibonanzaNet.pt here)
├── scripts/
│   ├── prepare_canonical_splits.py       # 4x4 crossed 5'- and 3'-region haplotype splits (Section 2)
│   ├── stage0_clean_manifest_and_external.py  # Raw Zenodo TECdisplay + external dataset preprocessing
│   ├── test_kinetic_decoder.py           # Mathematical, causality, and FP64 autograd unit test suite
│   ├── stage2_primary_and_ablations.py   # 15-position benchmarks, H1/H2 condition holdouts, K/J/order ablations
│   ├── stage3_transfer_and_scaling.py    # Out-of-library zero-shot transfer, PDB 9BZC contacts, SHAPE-Seq, 524k LoRA scaling
│   ├── stage3_pretraining_ablation.py    # Random-initialization vs. pretrained LoRA ablation (Fig. 4a)
│   ├── stage3_extended_diagnostics.py    # Extended zero-shot transfer and checkpoint diagnostics
│   ├── stage4_heldout_test.py            # Held-out test evaluation across primary and out-of-library splits
│   ├── analyze_epistasis_and_seeds.py    # Walsh-Hadamard epistasis decomposition & 5-seed non-identifiability
│   ├── verify_paper_metrics.py           # Standalone verification of reported manuscript metrics
│   ├── export_figure_tables.py           # Exports TSV summary tables consumed by TikZ figures
│   └── render_pdb_9bzc_assets.py         # Renders 3D apo/holo ribbon diagrams from PDB 9BZC
├── data/
│   ├── README.md                         # Processed .npz data dictionary & download/preprocessing instructions
│   └── pdb/pdb_00009bzc.cif              # Experimental ZTP aptamer crystal structure (PDB 9BZC)
├── results/                              # JSON evaluation summaries & statistical bootstrap logs
└── paper/
    ├── ztp_cotrans_ctmc_report.tex           # 6-page report source (plus References and Appendices A-B)
    ├── ztp_cotrans_ctmc_report.pdf           # Compiled report PDF
    ├── references.bib                    # Bibliography
    ├── build_paper.sh                    # One-command build script for all TikZ figures and report PDF
    ├── figures/                          # Compiled vector figure PDFs and 3D PDB 9BZC assets
    └── figures_tikz/                     # Standalone TikZ/PGFPlots vector figure sources and TSV plot data
```

---

## Setup & Installation

Requires Python 3.10+ (tested on Python 3.12 with PyTorch 2.4+):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Data & Pretrained Weights

1. **Pretrained RibonanzaNet Weights:**  
   Download `RibonanzaNet.pt` from the official [RibonanzaNet weights release](https://www.kaggle.com/datasets/shujun717/ribonanzanet-weights) and place it at `models/ribonanzanet_pretrained/RibonanzaNet.pt` (see [`models/ribonanzanet_pretrained/README.md`](models/ribonanzanet_pretrained/README.md)).
2. **Raw Sequencing Counts & Dataset Preprocessing:**  
   Raw TECdisplay sequencing counts from Kelly et al. (2025) are publicly archived on Zenodo ([`10.5281/zenodo.13829757`](https://doi.org/10.5281/zenodo.13829757)). Place the Zenodo archive under `data/zenodo/` (see [`data/README.md`](data/README.md) for external supplements and full `.npz` array schemas) and run:
   ```bash
   python scripts/prepare_canonical_splits.py
   python scripts/stage0_clean_manifest_and_external.py
   ```

---

## Reproducing Results & Figures

1. **Verify Reported Summary Metrics Immediately (no GPU or large `.npz` download required):**
   ```bash
   python scripts/verify_paper_metrics.py
   ```

2. **Run Mathematical & Autograd Unit Tests (requires `RibonanzaNet.pt` and `data/processed/`):**
   ```bash
   python scripts/test_kinetic_decoder.py
   ```

3. **Run Primary 15-Position Benchmarks, Condition Holdouts, and Decoder Ablations (Sections 3.1–3.2):**
   ```bash
   python scripts/stage2_primary_and_ablations.py
   ```

4. **Run Pretraining Ablation, Out-of-Library Transfer, and 524,000-Sequence LoRA Scaling (Section 3.3):**
   ```bash
   python scripts/stage3_transfer_and_scaling.py
   python scripts/stage3_pretraining_ablation.py
   ```

5. **Run Held-Out Test Evaluation and Walsh–Hadamard / Multi-Seed Identifiability Analyses (Sections 3.1–4):**
   ```bash
   python scripts/stage4_heldout_test.py
   python scripts/analyze_epistasis_and_seeds.py
   ```

6. **Compile Vector Figures and the Final Report PDF (requires TeX Live / `pdflatex` + `bibtex`):**
   ```bash
   cd paper && ./build_paper.sh
   ```
