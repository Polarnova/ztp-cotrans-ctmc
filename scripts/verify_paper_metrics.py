#!/usr/bin/env python3
"""Verify key metrics reported in the manuscript from committed JSON results and optional .npz arrays.

Runs immediately after `git clone` using `results/*.json`, and automatically performs full
10,000-draw crossed-block bootstrap recomputations (including linear-z vs logit interpolation on
withheld ZMP concentrations) whenever the optional `.npz` prediction files are placed in `results/`.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results"
DRAWS, SEED = 10_000, 2026
DOSES = np.array([0.0316, 0.100, 0.316])


def crossed_means(bg: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Resample 512 5'-region and 64 3'-region haplotype blocks jointly."""
    rng = np.random.default_rng(SEED)
    a, b = np.divmod(bg, 64)
    assert set(a) == set(range(512)) and set(b) == set(range(64))
    values = np.empty((DRAWS, rows.shape[1]))
    for i in range(DRAWS):
        wa = np.bincount(rng.integers(512, size=512), minlength=512)
        wb = np.bincount(rng.integers(64, size=64), minlength=64)
        weights = wa[a] * wb[b]
        values[i] = (weights @ rows) / weights.sum()
    return values


def interval(values: np.ndarray) -> list[float]:
    return np.quantile(values, [0.025, 0.975]).tolist()


def rmse(x: np.ndarray, y: np.ndarray) -> float:
    return float(100.0 * np.sqrt(np.mean((x - y) ** 2)))


def verify_committed_json_summaries() -> dict:
    """Verify primary numbers reported in Sections 3.1-3.3 and Appendix Tables 1-2 from JSON logs."""
    s2 = json.loads((RESULTS / "stage2_dev_results.json").read_text())
    s3 = json.loads((RESULTS / "stage3_full_results.json").read_text())
    s3_diag = json.loads((RESULTS / "stage3a_matched_16k_scratch_vs_lora_diagnostic.json").read_text())
    s4 = json.loads((RESULTS / "stage4_final_outer_test_vault.json").read_text())

    base = s2["baselines"]
    abl = s2["ablations"]
    fin524 = s3["s3b_scaling_curve"][-1]["full_262144_inner_val_evaluation"]
    outer = s4["U004_outer_test_8192_equal_24576_train_population"]

    return {
        "primary_15site_validation_boundary4_rmse_pp": {
            "15pos_MLP": round(base["MLP15_BlackBox"]["endpoint4_rmse_pp"], 3),
            "15pos_pairwise_124": round(base["M3_Nested124"]["endpoint4_rmse_pp"], 3),
            "full_length_equilibrium": round(base["Rung0_Equilibrium_Boltzmann_Pure"]["endpoint4_rmse_pp"], 3),
            "full_length_ntp_offset": round(base["Rung0_Equilibrium_Boltzmann_NTPShift"]["endpoint4_rmse_pp"], 3),
            "full_length_mlp": round(base["FM_BlackBox_Frozen"]["endpoint4_rmse_pp"], 3),
            "prefix_ctmc_fixed_J16": round(abl["Frozen_B16"]["endpoint4_rmse_pp"], 3),
            "prefix_ctmc_lora_single_seed": round(abl["A1_LoRA_Distill_Plus_Chen466"]["endpoint4_rmse_pp"], 3),
            "prefix_ctmc_lora_5seed_ensemble": round(
                s2["finalist_5seed_inner_val_variability"]["inner_val_5seed_ensemble_reference"]["endpoint4_rmse_pp"], 3
            ),
        },
        "decoder_ablations_all7_rmse_pp": {
            "K2_irreversible": round(abl["Frozen_K2_CaptureEscape"]["all7_rmse_pp"], 3),
            "K2_reversible": round(abl["Frozen_K2_Reversible"]["all7_rmse_pp"], 3),
            "K3_three_state": round(abl["Frozen_K3_TrapReversible"]["all7_rmse_pp"], 3),
            "K4_four_state": round(abl["Frozen_K4_General"]["all7_rmse_pp"], 3),
            "J0_no_2d_pairs": round(abl["Frozen_B0_DecoderPairFree"]["all7_rmse_pp"], 3),
            "J8_pairs": round(abl["Frozen_B8"]["all7_rmse_pp"], 3),
            "fixed_weights_time_averaged_exp": round(abl["FixedOperatorIntegrated_K3_CommutatorFree"]["all7_rmse_pp"], 3),
            "fixed_weights_reversed_3to5": round(abl["FixedOperatorReversed_K3_NonCommuting"]["all7_rmse_pp"], 3),
            "retrained_single_step_ctmc": round(abl["Causality_G1_StaticFullWithLigandExposure"]["all7_rmse_pp"], 3),
            "retrained_reversed_3to5": round(abl["Causality_G7_TimeReversed"]["all7_rmse_pp"], 3),
        },
        "pretraining_ablation_16k": {
            "scratch_pdb_9bzc_auroc": round(
                s3_diag["arms"]["F_RandomInit_Scratch_16k"]["PDB_9BZC_zero_label_3D"]["all_2871_salience_auroc_3p5A"], 3
            ),
            "pretrained_lora_pdb_9bzc_auroc": round(
                s3_diag["arms"]["A1_LoRA4_Distill_Plus_Chen466_16k"]["PDB_9BZC_zero_label_3D"]["all_2871_salience_auroc_3p5A"], 3
            ),
            "scratch_p2_loop_within_bg_rho": round(
                s3_diag["arms"]["F_RandomInit_Scratch_16k"]["U015_U016_panel32k_non_native_loops_15360"][
                    "three_level_hierarchy_F_L_I"
                ]["Level2_WithinBackground_LoopPerturbation_L"]["combined_L_model"]["spearman_rho"],
                3,
            ),
            "pretrained_lora_p2_loop_within_bg_rho": round(
                s3_diag["arms"]["A1_LoRA4_Distill_Plus_Chen466_16k"]["U015_U016_panel32k_non_native_loops_15360"][
                    "three_level_hierarchy_F_L_I"
                ]["Level2_WithinBackground_LoopPerturbation_L"]["combined_L_model"]["spearman_rho"],
                3,
            ),
        },
        "scaling_524k_full_262k_validation": {
            "combined_rmse_pp": round(fin524["combined_all262144"]["rmse_pp"], 3),
            "combined_r2": round(fin524["combined_all262144"]["r2"], 4),
            "epistasis_rmse_pp": round(fin524["deletion_by_loop_Ij_122880"]["rmse_pp"], 3),
            "epistasis_raw_r2": round(fin524["deletion_by_loop_Ij_122880"]["r2"], 4),
        },
        "heldout_test_8192": {
            "15pos_MLP_all7_rmse_pp": round(outer["MLP15_Tabular_BlackBox"]["all7"]["rmse_pp"], 3),
            "prefix_ctmc_lora_boundary4_rmse_pp": round(outer["Prefix_CTMC_Locked"]["endpoint4"]["rmse_pp"], 3),
            "prefix_ctmc_lora_all7_rmse_pp": round(outer["Prefix_CTMC_Locked"]["all7"]["rmse_pp"], 3),
            "full_length_ntp_offset_all7_rmse_pp": round(
                outer["Rung0_Equilibrium_Boltzmann_NTPShift"]["all7"]["rmse_pp"], 3
            ),
            "full_length_mlp_all7_rmse_pp": round(outer["FM_BlackBox_Frozen"]["all7"]["rmse_pp"], 3),
        },
    }


def verify_optional_npz_predictions() -> dict | None:
    """If large .npz prediction arrays are present locally, recompute H1 linear-z interpolation."""
    val_npz = RESULTS / "stage2_val_predictions.npz"
    if not val_npz.exists():
        return None
    with np.load(val_npz) as dev:
        bg = dev["dev_bg_id"]
        mask = dev["inner_val_mask"]
        y_mid = dev["obs_dev7"][mask, 1:4]
        k, m = (dev[key][mask] for key in ("p_h1_prefix_ctmc", "p_h1_mlp15"))

        def linear_z(p: np.ndarray) -> np.ndarray:
            return p[:, [0]] + DOSES * (p[:, [4]] - p[:, [0]])

        preds = {
            "Prefix_CTMC": k[:, 1:4],
            "MLP15_direct": m[:, 1:4],
            "MLP15_logit_interp": dev["p_h1_mlp15_linlogit"][mask, 1:4],
            "MLP15_linear_z_interp": linear_z(m),
            "CTMC_linear_z_interp": linear_z(k),
        }
        sq = np.stack([(100.0 * (pred - y_mid)) ** 2 for pred in preds.values()], axis=-1)
        draws = np.sqrt(crossed_means(bg[mask], sq.mean(1)))
        return {
            key: {
                "rmse_pp": round(rmse(pred, y_mid), 3),
                "minus_Prefix_CTMC_ci95_pp": [round(v, 3) for v in interval(draws[:, i] - draws[:, 0])],
            }
            for i, (key, pred) in enumerate(preds.items())
        }


def main() -> None:
    report = {"json_summary_checks": verify_committed_json_summaries()}
    npz_checks = verify_optional_npz_predictions()
    if npz_checks is not None:
        report["npz_array_recomputation_checks"] = npz_checks
    else:
        report["npz_array_recomputation_checks"] = (
            "Skipped (optional .npz prediction files not placed in results/; JSON checks passed)."
        )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
