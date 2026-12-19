"""Supplementary multi-checkpoint diagnostics for pretraining ablation and zero-shot transfer (Section 3.3)."""
from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
import torch

PROJ_ROOT = Path(__file__).resolve().parents[1]
if str(PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJ_ROOT))

from scripts.stage3_pretraining_ablation import (  # noqa: E402
    NATIVE_LOOP_IDX,
    NON_NAT_IDX,
    evaluate_three_level_hierarchy,
    run_e1_same_backbone_h2_clock_decomposition,
)
from scripts.stage3_transfer_and_scaling import (  # noqa: E402
    PDB_CIF,
    TOK_MAP,
    WT_RNA_134,
    empirical_frac_from_2reps_compact,
    evaluate_zero_label_9bzc_for_model,
    extract_physical_and_lora_anatomy,
    fit_facs_hill,
    load_9bzc_distances,
    native_centered_interaction,
    predict_batched_tokens,
    predict_paired_u015_u016_tokens,
    rmse_and_r2,
)
from src.prefix_ctmc import PrefixCTMCModel  # noqa: E402

MODEL_DIR = PROJ_ROOT / "models/ribonanzanet_pretrained"
PROC_DIR = PROJ_ROOT / "data/processed"
RES_DIR = PROJ_ROOT / "results"
CKPT_DIR = PROJ_ROOT / "checkpoints"


def _atomic_write_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False))
    tmp.replace(path)


def _rep_ruler(a_r1: np.ndarray, a_r2: np.ndarray, a_pool: np.ndarray) -> dict:
    ok = np.isfinite(a_r1) & np.isfinite(a_r2) & np.isfinite(a_pool)
    d1, d2, dp = a_r1[ok] * 100.0, a_r2[ok] * 100.0, a_pool[ok] * 100.0
    noise_var = float(np.mean((d1 - d2) ** 2) / 4.0)
    tot_ms = float(np.mean(dp ** 2))
    tot_var = float(np.var(dp))
    r2_zero_ceil = max(0.0, 1.0 - noise_var / max(tot_ms, 1e-12))
    r2_var_ceil = max(0.0, 1.0 - noise_var / max(tot_var, 1e-12))
    return {
        "n_valid": int(ok.sum()),
        "zero_null_rmse_pp": math.sqrt(tot_ms),
        "std_pp": math.sqrt(tot_var),
        "two_rep_noise_floor_rmse_pp": math.sqrt(noise_var),
        "noise_share_of_zero_null_mse_pct": 100.0 * noise_var / max(tot_ms, 1e-12),
        "single_rep_pearson_r": float(np.corrcoef(d1, d2)[0, 1]),
        "max_explainable_r2_vs_zero_ceiling": r2_zero_ceil,
        "max_explainable_r2_vs_mean_ceiling": r2_var_ceil,
        "max_explainable_corr_ceiling": math.sqrt(r2_var_ceil),
    }


def main() -> None:
    t0 = time.time()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_locked = CKPT_DIR / "locked_s2_prefix_ctmc.pt"
    cfg_lk = (
        torch.load(ckpt_locked, map_location="cpu", weights_only=True)["config"]
        if ckpt_locked.exists()
        else {"tf32_enabled": True, "use_bf16_trunk": False}
    )
    use_bf16_trunk = bool(cfg_lk.get("use_bf16_trunk", False))
    torch.backends.cuda.matmul.allow_tf32 = bool(cfg_lk.get("tf32_enabled", True))
    torch.backends.cudnn.allow_tf32 = bool(cfg_lk.get("tf32_enabled", True))

    e1_e2_out_p = RES_DIR / "stage3_posthoc_e1_e2_diagnostics.json"
    s3a_diag_out_p = RES_DIR / "stage3a_matched_16k_scratch_vs_lora_diagnostic.json"

    # --------------------------------------------------------------------------
    # STEP 1: E1 — Same-Backbone H2 1-Scalar Clock vs Logit-Shift Decomposition (~6 min)
    # --------------------------------------------------------------------------
    e1_res = run_e1_same_backbone_h2_clock_decomposition(device)
    _atomic_write_json(
        e1_e2_out_p,
        {
            "diagnostic": "POSTHOC_DEVELOPMENT_DIAGNOSTICS_E1_CLOCK_AND_E2_PERTURBATION_HIERARCHY",
            "status": "E1_COMPLETE_E2_IN_PROGRESS",
            "elapsed_sec": round(time.time() - t0, 2),
            "E1_SameBackbone_H2_Clock_vs_Shift_Decomposition": e1_res,
        },
    )
    print(f"[Wave1-Fast] Saved E1 checkpoint to {e1_e2_out_p} ({time.time() - t0:.1f}s)", flush=True)

    # --------------------------------------------------------------------------
    # STEP 2: Load Evaluation Cohorts Once for Unified S3A-Diag + E2
    # --------------------------------------------------------------------------
    pos15_set = {16, 17, 18, 19, 24, 27, 43, 44, 46, 49, 50, 89, 92, 112, 117}
    dist_9bzc = load_9bzc_distances(PDB_CIF, WT_RNA_134)
    pair_coords = [(i, j) for (i, j) in sorted(dist_9bzc.keys()) if j - i >= 12]
    y35 = np.array([dist_9bzc[p] < 3.5 for p in pair_coords], dtype=np.int32)
    zero_mut_m = np.array([(i not in pos15_set) and (j not in pos15_set) for i, j in pair_coords], dtype=bool)
    no_clamp_m = np.array([(i not in {43, 44, 46}) and (j not in {43, 44, 46}) for i, j in pair_coords], dtype=bool)
    assert int(zero_mut_m.sum()) == 2068 and int(no_clamp_m.sum()) == 2679

    with np.load(PROC_DIR / "tec_u004_u019_dev_sealed.npz") as z4:
        dev_m = z4["train_dev_mask"].astype(bool)
        val_m = z4["inner_val_mask"].astype(bool)
        val_loc = val_m[dev_m]
        u4_val_toks = z4["u004_tokens"][dev_m][val_loc]
        u19_val_toks = z4["u019_tokens"][dev_m][val_loc]
        u4_0_v = empirical_frac_from_2reps_compact(
            z4["u004_500_0_rep1_bound"][dev_m][val_loc], z4["u004_500_0_rep1_unbound"][dev_m][val_loc],
            z4["u004_500_0_rep2_bound"][dev_m][val_loc], z4["u004_500_0_rep2_unbound"][dev_m][val_loc],
        )
        u4_1_v = empirical_frac_from_2reps_compact(
            z4["u004_500_1_rep1_bound"][dev_m][val_loc], z4["u004_500_1_rep1_unbound"][dev_m][val_loc],
            z4["u004_500_1_rep2_bound"][dev_m][val_loc], z4["u004_500_1_rep2_unbound"][dev_m][val_loc],
        )
        u19_0_v = empirical_frac_from_2reps_compact(
            z4["u019_500_0_rep1_bound"][dev_m][val_loc], z4["u019_500_0_rep1_unbound"][dev_m][val_loc],
            z4["u019_500_0_rep2_bound"][dev_m][val_loc], z4["u019_500_0_rep2_unbound"][dev_m][val_loc],
        )
        u19_1_v = empirical_frac_from_2reps_compact(
            z4["u019_500_1_rep1_bound"][dev_m][val_loc], z4["u019_500_1_rep1_unbound"][dev_m][val_loc],
            z4["u019_500_1_rep2_bound"][dev_m][val_loc], z4["u019_500_1_rep2_unbound"][dev_m][val_loc],
        )

    with np.load(PROC_DIR / "tec_aux_sublibraries_dev_sealed.npz") as az:
        u17_sealed = az["u017_sealed_mask"].astype(bool)
        s_u17_bytes = {row.tobytes() for row in az["u017_tokens"][u17_sealed]}
        u18_strict_dev = ~(az["u018_sealed_mask"].astype(bool) | np.array([row.tobytes() in s_u17_bytes for row in az["u018_tokens"]], dtype=bool))
        u18_toks_d = az["u018_tokens"][u18_strict_dev]
        u18_novel_m = az["u018_u004_bg"][u18_strict_dev] < 0
        obs_u18_d = empirical_frac_from_2reps_compact(
            az["u018_0_rep1_bound"][u18_strict_dev], az["u018_0_rep1_unbound"][u18_strict_dev],
            az["u018_0_rep2_bound"][u18_strict_dev], az["u018_0_rep2_unbound"][u18_strict_dev],
        )
        u20_dev = ~az["u020_sealed_mask"].astype(bool)
        u20_toks_d = az["u020_tokens"][u20_dev]
        u20_nonnat_m = ~((u20_toks_d[:, 34] == 2) & (u20_toks_d[:, 36] == 3))
        assert int(u20_nonnat_m.sum()) == 5760
        obs_u20_d = empirical_frac_from_2reps_compact(
            az["u020_0_rep1_bound"][u20_dev], az["u020_0_rep1_unbound"][u20_dev],
            az["u020_0_rep2_bound"][u20_dev], az["u020_0_rep2_unbound"][u20_dev],
        )

    with np.load(PROC_DIR / "tec_u015_u016_dev_sealed.npz") as sz:
        tr15 = sz["inner_train_mask"].astype(bool)
        iv15 = sz["inner_val_mask"].astype(bool)
        dev15 = tr15 | iv15
        iv15_loc_in_dev = iv15[dev15]
        bg_all = sz["bg15_id"].astype(np.int64)
        iv_bg = np.unique(bg_all[iv15])
        bg_iv = bg_all[iv15].reshape(-1, 16)[:, 0]
        assert len(iv_bg) == 8192 and np.array_equal(iv_bg, bg_iv)

        # Canonical Stage S3B 1,024-background x 16-loop x 2-lib = 32,768 stratified validation panel (rng(202612))
        rng_ev = np.random.default_rng(202612)
        eval_bgs_1024 = np.sort(rng_ev.choice(iv_bg, size=1024, replace=False))
        eval_rows_16k = (eval_bgs_1024[:, None] * 16 + np.arange(16)).reshape(-1)
        bset_1024 = set(eval_bgs_1024.tolist())
        m1024 = np.array([int(x) in bset_1024 for x in bg_iv], dtype=bool)
        assert np.array_equal(bg_iv[m1024], eval_bgs_1024)

        u15_panel_toks = sz["u015_tokens"][eval_rows_16k]
        u16_panel_toks = sz["u016_tokens"][eval_rows_16k]
        nonnat15_panel = ~((u15_panel_toks[:, 34] == 2) & (u15_panel_toks[:, 36] == 3))
        assert int(nonnat15_panel.sum()) == 15360

        def _f1(mask: np.ndarray, k: str) -> np.ndarray:
            b, u = sz[f"{k}_bound"][mask].astype(np.float64), sz[f"{k}_unbound"][mask].astype(np.float64)
            return np.where(b + u >= 1.0, b / np.maximum(b + u, 1.0), np.nan)

        def _f2(mask: np.ndarray, k1: str, k2: str) -> np.ndarray:
            return empirical_frac_from_2reps_compact(sz[f"{k1}_bound"][mask], sz[f"{k1}_unbound"][mask], sz[f"{k2}_bound"][mask], sz[f"{k2}_unbound"][mask])

        y15_tr = np.stack([_f2(tr15, "u015_100_0_rep1", "u015_100_0_rep2"), _f2(tr15, "u015_100_1_rep1", "u015_100_1_rep2")], axis=1).reshape(-1, 16, 2)
        y16_tr = np.stack([_f2(tr15, "u016_100_0_rep1", "u016_100_0_rep2"), _f2(tr15, "u016_100_1_rep1", "u016_100_1_rep2")], axis=1).reshape(-1, 16, 2)
        s15_tr, s16_tr = y15_tr[:, :, 1] - y15_tr[:, :, 0], y16_tr[:, :, 1] - y16_tr[:, :, 0]
        L15_tr = s15_tr[:, NON_NAT_IDX] - s15_tr[:, [NATIVE_LOOP_IDX]]
        L16_tr = s16_tr[:, NON_NAT_IDX] - s16_tr[:, [NATIVE_LOOP_IDX]]
        train_mean_L15 = np.nanmean(L15_tr, axis=0)
        train_mean_L16 = np.nanmean(L16_tr, axis=0)
        train_mean_I = np.nanmean(L16_tr - L15_tr, axis=0)

        obs15_iv = np.stack([_f2(iv15, "u015_100_0_rep1", "u015_100_0_rep2"), _f2(iv15, "u015_100_1_rep1", "u015_100_1_rep2")], axis=1)
        obs16_iv = np.stack([_f2(iv15, "u016_100_0_rep1", "u016_100_0_rep2"), _f2(iv15, "u016_100_1_rep1", "u016_100_1_rep2")], axis=1)
        obs15_panel = np.stack([_f2(eval_rows_16k, "u015_100_0_rep1", "u015_100_0_rep2"), _f2(eval_rows_16k, "u015_100_1_rep1", "u015_100_1_rep2")], axis=1)
        obs16_panel = np.stack([_f2(eval_rows_16k, "u016_100_0_rep1", "u016_100_0_rep2"), _f2(eval_rows_16k, "u016_100_1_rep1", "u016_100_1_rep2")], axis=1)
        ij_obs_panel = native_centered_interaction(obs15_panel, obs16_panel)

        r1_15 = np.stack([_f1(iv15, "u015_100_0_rep1"), _f1(iv15, "u015_100_1_rep1")], axis=1).reshape(-1, 16, 2)
        r2_15 = np.stack([_f1(iv15, "u015_100_0_rep2"), _f1(iv15, "u015_100_1_rep2")], axis=1).reshape(-1, 16, 2)
        r1_16 = np.stack([_f1(iv15, "u016_100_0_rep1"), _f1(iv15, "u016_100_1_rep1")], axis=1).reshape(-1, 16, 2)
        r2_16 = np.stack([_f1(iv15, "u016_100_0_rep2"), _f1(iv15, "u016_100_1_rep2")], axis=1).reshape(-1, 16, 2)

    p15_iv_b, p16_iv_b = obs15_iv.reshape(-1, 16, 2), obs16_iv.reshape(-1, 16, 2)
    L15_r1 = (r1_15[:, :, 1] - r1_15[:, :, 0])[:, NON_NAT_IDX] - (r1_15[:, :, 1] - r1_15[:, :, 0])[:, [NATIVE_LOOP_IDX]]
    L15_r2 = (r2_15[:, :, 1] - r2_15[:, :, 0])[:, NON_NAT_IDX] - (r2_15[:, :, 1] - r2_15[:, :, 0])[:, [NATIVE_LOOP_IDX]]
    L15_pl = (p15_iv_b[:, :, 1] - p15_iv_b[:, :, 0])[:, NON_NAT_IDX] - (p15_iv_b[:, :, 1] - p15_iv_b[:, :, 0])[:, [NATIVE_LOOP_IDX]]
    L16_r1 = (r1_16[:, :, 1] - r1_16[:, :, 0])[:, NON_NAT_IDX] - (r1_16[:, :, 1] - r1_16[:, :, 0])[:, [NATIVE_LOOP_IDX]]
    L16_r2 = (r2_16[:, :, 1] - r2_16[:, :, 0])[:, NON_NAT_IDX] - (r2_16[:, :, 1] - r2_16[:, :, 0])[:, [NATIVE_LOOP_IDX]]
    L16_pl = (p16_iv_b[:, :, 1] - p16_iv_b[:, :, 0])[:, NON_NAT_IDX] - (p16_iv_b[:, :, 1] - p16_iv_b[:, :, 0])[:, [NATIVE_LOOP_IDX]]

    rep_rulers_full = {
        "Level1_F_nonnative_both": _rep_ruler(
            np.concatenate([r1_15[:, NON_NAT_IDX, :], r1_16[:, NON_NAT_IDX, :]], axis=1),
            np.concatenate([r2_15[:, NON_NAT_IDX, :], r2_16[:, NON_NAT_IDX, :]], axis=1),
            np.concatenate([p15_iv_b[:, NON_NAT_IDX, :], p16_iv_b[:, NON_NAT_IDX, :]], axis=1),
        ),
        "Level2_L_u015": _rep_ruler(L15_r1, L15_r2, L15_pl),
        "Level2_L_u016": _rep_ruler(L16_r1, L16_r2, L16_pl),
        "Level2_L_combined": _rep_ruler(np.concatenate([L15_r1, L16_r1], axis=1), np.concatenate([L15_r2, L16_r2], axis=1), np.concatenate([L15_pl, L16_pl], axis=1)),
        "Level3_I_epistasis": _rep_ruler(L16_r1 - L15_r1, L16_r2 - L15_r2, L16_pl - L15_pl),
    }
    rep_rulers_panel32k = {
        "Level1_F_nonnative_both": _rep_ruler(
            np.concatenate([r1_15[m1024][:, NON_NAT_IDX, :], r1_16[m1024][:, NON_NAT_IDX, :]], axis=1),
            np.concatenate([r2_15[m1024][:, NON_NAT_IDX, :], r2_16[m1024][:, NON_NAT_IDX, :]], axis=1),
            np.concatenate([p15_iv_b[m1024][:, NON_NAT_IDX, :], p16_iv_b[m1024][:, NON_NAT_IDX, :]], axis=1),
        ),
        "Level2_L_combined": _rep_ruler(
            np.concatenate([L15_r1[m1024], L16_r1[m1024]], axis=1),
            np.concatenate([L15_r2[m1024], L16_r2[m1024]], axis=1),
            np.concatenate([L15_pl[m1024], L16_pl[m1024]], axis=1),
        ),
        "Level3_I_epistasis": _rep_ruler((L16_r1 - L15_r1)[m1024], (L16_r2 - L15_r2)[m1024], (L16_pl - L15_pl)[m1024]),
    }

    # Instant 0.2s evaluation of Locked S3A A1 (24k) on BOTH full 262,144 inner_val AND 32kpanel from saved S3A predictions!
    zeroshot_full_evals = {}
    zeroshot_panel32k_evals = {}
    s3a_npz = RES_DIR / "stage3a_tec_zeroshot_predictions.npz"
    if s3a_npz.exists():
        with np.load(s3a_npz) as zs:
            p15_lk_iv = zs["p_u015_dev393k"].astype(np.float64)[iv15_loc_in_dev]
            p16_lk_iv = zs["p_u016_dev393k"].astype(np.float64)[iv15_loc_in_dev]
        zeroshot_full_evals["S3A_Locked_A1_24k_ZeroShot"] = evaluate_three_level_hierarchy(
            p15_lk_iv, p16_lk_iv, obs15_iv, obs16_iv, bg_iv, train_mean_L15, train_mean_L16, train_mean_I
        )
        m1024_rows = np.repeat(m1024, 16)
        zeroshot_panel32k_evals["S3A_Locked_A1_24k_ZeroShot"] = evaluate_three_level_hierarchy(
            p15_lk_iv[m1024_rows], p16_lk_iv[m1024_rows], obs15_panel, obs16_panel, eval_bgs_1024, train_mean_L15, train_mean_L16, train_mean_I
        )

    bulk_meta = json.loads((PROC_DIR / "bushhouse2025_bulk_metadata.json").read_text())["records"]
    with np.load(PROC_DIR / "bushhouse2025_sealed.npz") as bz:
        facs_seqs = [str(s) for s in bz["facs_sequences"]]
        obs_log_ec50 = bz["facs_log_ec50"].astype(np.float64)
        obs_log_fc = bz["facs_log_fc"].astype(np.float64)
        facs_toks = np.array([[TOK_MAP[ch] for ch in s] for s in facs_seqs], dtype=np.uint8)
        z_facs_assay = np.array([0.0, 0.01, 0.10, 0.32, 1.0], dtype=np.float64)

        bulk_seqs = [str(s) for s in bz["bulk_sequences"]]
        dose_cid = bz["dose_construct_id"].astype(np.int64)
        dose_mM = bz["dose_raw_value"].astype(np.float64) * 1000.0
        dose_mean = np.nanmean(bz["dose_reps_9"].astype(np.float64), axis=1)
        uniq_doses_mM = np.unique(np.concatenate([[0.0], np.round(dose_mM, 9)]))
        dose_to_col = {float(d): idx for idx, d in enumerate(uniq_doses_mM)}

    z2_fast = torch.tensor([0.0, 1.0], dtype=torch.float64, device=device)
    s2_fast = torch.tensor([False, False], dtype=torch.bool, device=device)
    z2_slow = torch.tensor([0.0, 1.0], dtype=torch.float64, device=device)
    s2_slow = torch.tensor([True, True], dtype=torch.bool, device=device)
    z0_f = torch.tensor([0.0], dtype=torch.float64, device=device)
    s0_f = torch.tensor([False], dtype=torch.bool, device=device)

    arm_dir = CKPT_DIR / "s2_arm_cache"
    arm_specs = [
        ("F_RandomInit_Scratch_16k", arm_dir / "F_RandomInit_Scratch_v4nat_iid_mrandom_init_r4_a8.0_ep6_sh6_bf0_lp0_dw0.00_c0_e0_K3_irr0_B8_sd2026_inner_train_idx.pt", "random_init", 4),
        ("F1_LoRA4_NoDistill_16k", arm_dir / "F1_LoRA4_NoDistill_v4nat_iid_mlora_r4_a8.0_ep4_sh4_bf0_lp1_dw0.00_c0_e0_K3_irr0_B8_sd2026_inner_train_idx.pt", "lora", 4),
        ("F3_LoRA8_Distill_16k", arm_dir / "F3_LoRA8_Distill_v4nat_iid_mlora_r8_a8.0_ep4_sh4_bf0_lp1_dw0.10_c0_e0_K3_irr0_B8_sd2026_inner_train_idx.pt", "lora", 8),
        ("A1_LoRA4_Distill_Plus_Chen466_16k", arm_dir / "A1_LoRA_Distill_Plus_Chen466_v4nat_iid_mlora_r4_a8.0_ep4_sh4_bf0_lp1_dw0.10_c1_e0_K3_irr0_B8_sd2026_inner_train_idx.pt", "lora", 4),
    ]

    diag_arms = {}
    facs_fits_by_arm = {}
    t_diag0 = time.time()

    for arm_lbl, pt_path, bb_mode, rk_val in arm_specs:
        if not pt_path.exists():
            raise FileNotFoundError(f"Missing 16k diagnostic arm checkpoint: {pt_path}")
        t_arm = time.time()
        print(f"[S3A-Diag+E2] Evaluating arm {arm_lbl}...", flush=True)
        saved_c = torch.load(pt_path, map_location="cpu", weights_only=False)
        m_d = PrefixCTMCModel(
            MODEL_DIR,
            backbone_mode=bb_mode,
            lora_rank=rk_val,
            lora_alpha=8.0,
            k_states=3,
            n_stages=2,
            top_b=8,
            irreversible_k2=False,
            load_pretrained=(bb_mode != "random_init"),
        ).to(device).eval()
        m_d.load_state_dict({k: v.to(device) for k, v in saved_c["best_pack"]["model_state_dict"].items()}, strict=True)

        # 1. Full zero-label PDB 9BZC 3D structure audit
        pdb_ev = evaluate_zero_label_9bzc_for_model(m_d, dist_9bzc, device, n_perm=10000, use_bf16_trunk=use_bf16_trunk)
        sal_m = pdb_ev["arrays"]["wt_salience_134x134"]
        wt_toks = torch.tensor([[TOK_MAP[c] for c in WT_RNA_134]], dtype=torch.long, device=device)
        with torch.no_grad():
            _, p134_d, _ = m_d.backbone(wt_toks)
            p_sym_d = (0.5 * (p134_d.float() + p134_d.float().transpose(1, 2)))[0].norm(dim=-1).detach().cpu().numpy()
        s_sal_vec = np.array([sal_m[i - 1, j - 1] for i, j in pair_coords], dtype=np.float64)
        s_pnorm_vec = np.array([p_sym_d[i - 1, j - 1] for i, j in pair_coords], dtype=np.float64)
        pdb_summary = {
            "all_2871_salience_auroc_3p5A": pdb_ev["metrics"]["terminal_salience_metrics"]["auroc_3p5A"],
            "all_2871_salience_auprc_3p5A": pdb_ev["metrics"]["terminal_salience_metrics"]["auprc_3p5A"],
            "all_2871_backbone_pairnorm_auroc_3p5A": pdb_ev["metrics"]["current_backbone_pairnorm_retention"]["auroc_3p5A"],
            "all_2871_linear_cka_vs_pretrained": pdb_ev["metrics"]["current_backbone_pairnorm_retention"]["linear_cka_vs_pretrained_2871x64"],
            "zero_mutable_2068_salience_auroc_3p5A": float(roc_auc_score(y35[zero_mut_m], s_sal_vec[zero_mut_m])),
            "zero_mutable_2068_backbone_pairnorm_auroc_3p5A": float(roc_auc_score(y35[zero_mut_m], s_pnorm_vec[zero_mut_m])),
            "excl_clamp_2679_salience_auroc_3p5A": float(roc_auc_score(y35[no_clamp_m], s_sal_vec[no_clamp_m])),
            "excl_clamp_2679_backbone_pairnorm_auroc_3p5A": float(roc_auc_score(y35[no_clamp_m], s_pnorm_vec[no_clamp_m])),
            "topB_hits_3p5A": pdb_ev["metrics"]["terminal_salience_metrics"]["topB_hits_3p5A"],
            "topB_evaluable_denom": pdb_ev["metrics"]["terminal_salience_metrics"]["n_actual_selected_topB_in_evaluable_9bzc_lr"],
            "topB_perm_pvalue_3p5A": pdb_ev["metrics"]["terminal_salience_metrics"]["topB_sep_matched_perm_pvalue_3p5A"],
            "key_clamp_ranks_of_2871": pdb_ev["metrics"]["key_tertiary_clamp_and_pk_salience_ranks_of_2871"],
        }

        # 2. Paired U004 (134 nt) + U019 (132 nt) sharing 20..100 nt nascent prefixes ONCE!
        p_u4_v, p_u19_v = predict_paired_u015_u016_tokens(
            m_d, u4_val_toks, u19_val_toks, z2_fast, s2_fast, device, use_bf16_trunk=use_bf16_trunk, return_kinetics=False
        )
        assert isinstance(p_u4_v, np.ndarray) and isinstance(p_u19_v, np.ndarray)

        # 3. Full U018 (15,359 strict dev / 12,287 novel 4-base alleles) & Full U020 (5,760 non-native P1xP2 loops)
        p_u18_v = predict_batched_tokens(m_d, u18_toks_d, z0_f, s0_f, device, use_bf16_trunk=use_bf16_trunk)[:, 0]
        p_u20_v = predict_batched_tokens(m_d, u20_toks_d, z0_f, s0_f, device, use_bf16_trunk=use_bf16_trunk)[:, 0]
        g24_44 = u18_toks_d[:, 23].astype(np.int32) * 4 + u18_toks_d[:, 43].astype(np.int32)
        p18_cent = np.full_like(p_u18_v, np.nan)
        y18_cent = np.full_like(obs_u18_d, np.nan)
        for gid in range(16):
            mg = (g24_44 == gid) & np.isfinite(obs_u18_d)
            if int(mg.sum()) >= 2:
                p18_cent[mg] = p_u18_v[mg] - float(np.mean(p_u18_v[mg]))
                y18_cent[mg] = obs_u18_d[mg] - float(np.mean(obs_u18_d[mg]))

        # 4. Shared single-pass U015 + U016 canonical stratified 32,768-sequence `32kpanel` (serves BOTH S3A-Diag & E2!)
        p15_p, p16_p = predict_paired_u015_u016_tokens(
            m_d, u15_panel_toks, u16_panel_toks, z2_slow, s2_slow, device, use_bf16_trunk=use_bf16_trunk, return_kinetics=False
        )
        assert isinstance(p15_p, np.ndarray) and isinstance(p16_p, np.ndarray)
        ij_prd_p = native_centered_interaction(p15_p, p16_p)
        zeroshot_panel32k_evals[f"{arm_lbl}_ZeroShot"] = evaluate_three_level_hierarchy(
            p15_p, p16_p, obs15_panel, obs16_panel, eval_bgs_1024, train_mean_L15, train_mean_L16, train_mean_I
        )

        # 5. Full Bushhouse 2025 FACS-seq (3,289) + 7-family Bulk (263 titrated)
        p_facs_d = predict_batched_tokens(
            m_d, facs_toks, torch.tensor(z_facs_assay, dtype=torch.float64, device=device),
            torch.zeros(len(z_facs_assay), dtype=torch.bool, device=device), device, use_bf16_trunk=use_bf16_trunk,
        )
        pr_ec50 = np.full(len(facs_seqs), np.nan, dtype=np.float64)
        pr_fc = np.full(len(facs_seqs), np.nan, dtype=np.float64)
        for idx_f in range(len(facs_seqs)):
            ft = fit_facs_hill(z_facs_assay, p_facs_d[idx_f], h=1.12)
            if ft is not None:
                pr_ec50[idx_f] = ft["log_ec50"]
                pr_fc[idx_f] = ft["log_fc"]
        idm = np.isfinite(pr_ec50) & np.isfinite(pr_fc)
        facs_fits_by_arm[arm_lbl] = (idm, pr_ec50, pr_fc)

        by_len_b = defaultdict(list)
        for cid, s_b in enumerate(bulk_seqs):
            by_len_b[len(s_b)].append(cid)
        b_grid = np.zeros((len(bulk_seqs), len(uniq_doses_mM)), dtype=np.float64)
        zg_t = torch.tensor(uniq_doses_mM, dtype=torch.float64, device=device)
        sg_t = torch.zeros(len(uniq_doses_mM), dtype=torch.bool, device=device)
        for _, cids in by_len_b.items():
            ta = np.array([[TOK_MAP[ch] for ch in bulk_seqs[c]] for c in cids], dtype=np.uint8)
            b_grid[cids] = predict_batched_tokens(m_d, ta, zg_t, sg_t, device, batch_size=64, use_bf16_trunk=use_bf16_trunk)

        os_l, ps_l, op_l, pp_l = [], [], [], []
        for cid in range(len(bulk_seqs)):
            mc = dose_cid == cid
            dc = np.round(dose_mM[mc], 9)
            if np.unique(dc).size < 2:
                continue
            flc = dose_mean[mc]
            d_lo, d_hi = float(dc[int(np.argmin(dc))]), float(dc[int(np.argmax(dc))])
            o_lo, o_hi = float(flc[int(np.argmin(dc))]), float(flc[int(np.argmax(dc))])
            mtc = bulk_meta[cid]
            if mtc["fold_change"] is not None and mtc["hill_n"] is not None and mtc["fold_change"] > 0:
                op = 1 if mtc["hill_n"] > 0 else -1
                osg = float(op * math.log(max(mtc["fold_change"], 1.0)))
            else:
                osg = float(math.log(max(o_hi, 1e-6) / max(o_lo, 1e-6)))
                op = 1 if osg >= 0.0 else -1
            plo = float(np.clip(b_grid[cid, dose_to_col[d_lo]], 1e-6, 1.0 - 1e-6))
            phi_v = float(np.clip(b_grid[cid, dose_to_col[d_hi]], 1e-6, 1.0 - 1e-6))
            psg = float(math.log(phi_v / plo))
            os_l.append(osg)
            ps_l.append(psg)
            op_l.append(op)
            pp_l.append(1 if psg >= 0.0 else -1)

        os_a, ps_a, op_a, pp_a = np.array(os_l), np.array(ps_l), np.array(op_l), np.array(pp_l)
        tpr = float(np.mean(pp_a[op_a > 0] > 0))
        tnr = float(np.mean(pp_a[op_a < 0] < 0))

        diag_arms[arm_lbl] = {
            "wall_sec": round(time.time() - t_arm, 2),
            "selected_epoch": int(saved_c["best_pack"].get("selected_epoch", -1)),
            "epoch_history": saved_c["best_pack"].get("epoch_history", []),
            "learned_physical_and_lora_anatomy": extract_physical_and_lora_anatomy(m_d),
            "PDB_9BZC_zero_label_3D": pdb_summary,
            "U019_inner_val_8192_raw_zeroshot": {
                "pooled_0_1mM": rmse_and_r2(p_u19_v.ravel(), np.stack([u19_0_v, u19_1_v], axis=1).ravel()),
                "deletion_shift_0mM": rmse_and_r2(p_u19_v[:, 0] - p_u4_v[:, 0], u19_0_v - u4_0_v),
                "deletion_shift_1mM": rmse_and_r2(p_u19_v[:, 1] - p_u4_v[:, 1], u19_1_v - u4_1_v),
            },
            "U018_out_of_allele_4base": {
                "novel_12287_raw": rmse_and_r2(p_u18_v[u18_novel_m], obs_u18_d[u18_novel_m]),
                "within_fixed_24_44_centered_contrast_all15359": rmse_and_r2(p18_cent, y18_cent),
                "zero_contrast_coordinate_null_all15359": rmse_and_r2(np.zeros_like(y18_cent), y18_cent),
            },
            "U020_strict_non_native_loops_5760": rmse_and_r2(p_u20_v[u20_nonnat_m], obs_u20_d[u20_nonnat_m]),
            "U015_U016_panel32k_non_native_loops_15360": {
                "panel_definition": "Canonical Stage S3B stratified 1,024-background x 16-loop x 2-lib = 32,768 panel (15,360 non-native contrasts)",
                "u015_novel_loops_pooled": rmse_and_r2(p15_p[nonnat15_panel].ravel(), obs15_panel[nonnat15_panel].ravel()),
                "u016_novel_loops_pooled": rmse_and_r2(p16_p[nonnat15_panel].ravel(), obs16_panel[nonnat15_panel].ravel()),
                "native_centered_loop_x_deletion_Ij_15360": rmse_and_r2(ij_prd_p.ravel(), ij_obs_panel.ravel()),
                "zero_interaction_coordinate_null_Ij_15360": rmse_and_r2(np.zeros_like(ij_obs_panel).ravel(), ij_obs_panel.ravel()),
                "three_level_hierarchy_F_L_I": zeroshot_panel32k_evals[f"{arm_lbl}_ZeroShot"],
            },
            "Bushhouse2025_external_live_cell": {
                "FACSseq_n_identifiable": int(idm.sum()),
                "FACSseq_log_FC_spearman": float(spearmanr(pr_fc[idm], obs_log_fc[idm]).statistic) if idm.sum() > 2 else None,
                "FACSseq_log_EC50_spearman": float(spearmanr(pr_ec50[idm], obs_log_ec50[idm]).statistic) if idm.sum() > 2 else None,
                "Bulk263_signed_log_response_spearman": float(spearmanr(ps_a, os_a).statistic) if np.ptp(ps_a) > 0 else None,
                "Bulk263_ON_sensitivity": tpr,
                "Bulk263_OFF_specificity": tnr,
                "Bulk263_polarity_balanced_accuracy": 0.5 * (tpr + tnr),
            },
        }
        del m_d
        if device.type == "cuda":
            torch.cuda.empty_cache()

        _atomic_write_json(
            s3a_diag_out_p,
            {
                "diagnostic": "MATCHED_16384_TRAINED_SCRATCH_VS_PRETRAINED_LORA_ZERO_SHOT_FALSIFICATION",
                "status": "IN_PROGRESS" if len(diag_arms) < len(arm_specs) else "COMPLETE",
                "elapsed_sec": round(time.time() - t_diag0, 2),
                "arms": diag_arms,
            },
        )
        print(f"[S3A-Diag+E2] Completed arm {arm_lbl} in {time.time() - t_arm:.1f}s ({len(diag_arms)}/{len(arm_specs)})", flush=True)

    # Common identifiable FACS-seq intersection across all 4 arms
    common_idm = np.ones(len(facs_seqs), dtype=bool)
    for idm_a, _, _ in facs_fits_by_arm.values():
        common_idm &= idm_a
    common_facs = {"n_common_identifiable": int(common_idm.sum()), "per_arm": {}}
    if int(common_idm.sum()) > 2:
        for arm_lbl, (_, pr_ec50, pr_fc) in facs_fits_by_arm.items():
            common_facs["per_arm"][arm_lbl] = {
                "log_FC_spearman": float(spearmanr(pr_fc[common_idm], obs_log_fc[common_idm]).statistic),
                "log_EC50_spearman": float(spearmanr(pr_ec50[common_idm], obs_log_ec50[common_idm]).statistic),
            }

    _atomic_write_json(
        s3a_diag_out_p,
        {
            "diagnostic": "MATCHED_16384_TRAINED_SCRATCH_VS_PRETRAINED_LORA_ZERO_SHOT_FALSIFICATION",
            "status": "COMPLETE",
            "elapsed_sec": round(time.time() - t_diag0, 2),
            "common_identifiable_facs_comparison": common_facs,
            "arms": diag_arms,
        },
    )

    # --------------------------------------------------------------------------
    # STEP 3: Assemble Complete E2 (`zeroshot` + exact arm-resolved `S3B` scaling)
    # --------------------------------------------------------------------------
    part_dir = RES_DIR / "s3b_partial"
    s3b_panel32k_hierarchy = {}
    s3b_full262k_hierarchy = {}
    for b in [2048, 8192, 24576, 98304, 262144, 524288]:
        s3b_panel32k_hierarchy[str(b)] = {}
        for arm in ("frozen", "lora"):
            npzs = sorted(part_dir.glob(f"budget_{b}_uniform_paired_frozen_lora_v4_{arm}_*_panel32k_preds.npz"))
            if npzs:
                with np.load(npzs[0]) as zp:
                    bgs_1024 = zp["eval_bgs_1024"].astype(np.int64)
                    y15_p, y16_p = zp["u015_obs_panel"], zp["u016_obs_panel"]
                    p15_p, p16_p = zp["u015_pred_panel"], zp["u016_pred_panel"]
                s3b_panel32k_hierarchy[str(b)][arm] = evaluate_three_level_hierarchy(
                    p15_p, p16_p, y15_p, y16_p, bgs_1024, train_mean_L15, train_mean_L16, train_mean_I
                )
            full_npzs = sorted(part_dir.glob(f"budget_{b}_uniform_paired_frozen_lora_v4_{arm}_*_full262k_preds.npz"))
            if full_npzs:
                with np.load(full_npzs[0]) as zf:
                    p15_f, p16_f = zf["u015_pred_full"], zf["u016_pred_full"]
                s3b_full262k_hierarchy[f"{b}_{arm}"] = evaluate_three_level_hierarchy(
                    p15_f, p16_f, obs15_iv, obs16_iv, bg_iv, train_mean_L15, train_mean_L16, train_mean_I
                )

    e2_res = {
        "replicate_noise_rulers_full_inner_val_122880": rep_rulers_full,
        "replicate_noise_rulers_panel32k_15360": rep_rulers_panel32k,
        "zeroshot_full_inner_val_hierarchy": zeroshot_full_evals,
        "zeroshot_panel32k_hierarchy": zeroshot_panel32k_evals,
        "s3b_scaling_panel32k_hierarchy": s3b_panel32k_hierarchy,
        "s3b_scaling_full262k_hierarchy": s3b_full262k_hierarchy,
    }
    _atomic_write_json(
        e1_e2_out_p,
        {
            "diagnostic": "POSTHOC_DEVELOPMENT_DIAGNOSTICS_E1_CLOCK_AND_E2_PERTURBATION_HIERARCHY",
            "status": "COMPLETE",
            "governance_note": (
                "Post-hoc development-set diagnostics strictly using locked Stage S2/S3A/S3B checkpoints and inner_train/inner_val splits. "
                "Zero Stage S4 outer-test labels accessed; zero locked artifacts modified."
            ),
            "elapsed_sec": round(time.time() - t0, 2),
            "E1_SameBackbone_H2_Clock_vs_Shift_Decomposition": e1_res,
            "E2_ThreeLevel_Perturbation_Hierarchy_F_L_I": e2_res,
        },
    )
    print(f"[WAVE1-FAST COMPLETE] Wrote {s3a_diag_out_p} and {e1_e2_out_p} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
