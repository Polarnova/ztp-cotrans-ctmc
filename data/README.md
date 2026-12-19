# Processed Data Dictionary & Raw Data Sources

Large binary `.npz` arrays and raw sequencing archives are excluded from Git tracking and generated locally from their public upstream archives via `scripts/prepare_canonical_splits.py` and `scripts/stage0_clean_manifest_and_external.py`.

## 1. Public Raw Data Sources

- **TECdisplay ZTP Riboswitch Sequencing Counts (Kelly et al., 2025):**  
  Zenodo DOI: [`10.5281/zenodo.13829757`](https://doi.org/10.5281/zenodo.13829757) (`pfl_ZTP_TECdisplay_data.zip`, placed at `data/zenodo/pfl_ZTP_TECdisplay_data.zip` if rebuilding from scratch).
- **Live-Cell Transcriptional Riboswitch Assays (Bushhouse et al., 2025):**  
  263 constructs across seven riboswitch families (`data/processed/bushhouse2025_sealed.npz`).
- **Cotranscriptional SHAPE-Seq Profiles (Strobel et al., 2019):**  
  Wild-type and pseudoknot-mutant reactivity profiles (`data/processed/strobel2019_shapeseq.npz`).
- **Heterologous *E. coli* Intrinsic Terminators (Chen et al., 2013):**  
  466 characterized terminators (`data/processed/chen2013_cleaned.npz`).
- **ZTP Aptamer Crystal Structure (Jones et al., 2024; PDB ID `9BZC`):**  
  Included directly in this repository at `data/pdb/pdb_00009bzc.cif`.

## 2. Processed `.npz` Files (`data/processed/` and `data/canonical_split/`)

Running the preprocessing scripts populates `data/canonical_split/` and `data/processed/` with the following files:

| File Path | Contents & Key Arrays |
|---|---|
| `data/canonical_split/metadata.json` | Frozen $4 \times 4$ crossed $5'$- and $3'$-region haplotype block assignments and SHA-256 verification digest. |
| `data/canonical_split/training_only.npz` | Canonical $15$-position binary variant split masks (`16,384` training, `8,192` validation, `8,192` test). |
| `data/processed/tec_u004_u019_dev_sealed.npz` | Tokenized sequences (`u004_tokens`, shape `[32768, 134]`), split masks (`train_dev_mask`, `inner_val_mask`, `outer_test_mask`), $32$ calibration variant indices (`anchor32_inner_train_idx`), and per-replicate readthrough (`*_bound`) and terminated (`*_unbound`) counts across all $7$ primary conditions plus `132`-nt $\Delta\mathrm{U113}/\Delta\mathrm{C116}$ bulge-deletion counts (`u019_*`). |
| `data/processed/tec_u015_u016_dev_sealed.npz` | Combined intact (`u015`, $134\,$nt) and $\Delta\mathrm{U113}/\Delta\mathrm{C116}$ bulge-deleted (`u016`, $132\,$nt) P2-loop mutational libraries (`524,288` training and `262,144` validation variants across crossed backgrounds `bg15_id`). |
| `data/processed/tec_aux_sublibraries_dev_sealed.npz` | Out-of-library TECdisplay sublibraries: $4$-nt substitution variants (`U018`) and combined stem-and-loop variants (`U020`). |
| `data/processed/bushhouse2025_sealed.npz` | Sequences, family labels, regulatory polarities (ON vs. OFF), and live-cell fluorescence fold-change measurements for $263$ constructs. |
| `data/processed/strobel2019_shapeseq.npz` | Length-resolved wild-type cotranscriptional and equilibrium-refolded SHAPE-Seq reactivity matrices ($0$ vs. $1\,\mathrm{mM}$ ZMP). |
| `data/processed/chen2013_cleaned.npz` | Sequences and termination efficiencies for $466$ heterologous *E. coli* intrinsic terminators. |
| `data/processed/eternabench_rs_cleaned.npz` | Auxiliary chemical-reactivity distillation reference profiles. |
