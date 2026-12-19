"""Matched 16,384-variant random-initialization vs. pretrained RibonanzaNet LoRA ablation (Section 3.3, Fig. 4a)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.stats import spearmanr
import torch
import torch.nn as nn

PROJ_ROOT = Path(__file__).resolve().parents[1]
if str(PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJ_ROOT))

from scripts.stage2_primary_and_ablations import (  # noqa: E402
    GRID7,
    evaluate_predictions_comprehensive,
    load_stage2_dev_only,
    paired_crossed_block_bootstrap_ci,
)
from scripts.stage3_transfer_and_scaling import (  # noqa: E402
    empirical_frac_from_2reps_compact,
    predict_paired_u015_u016_tokens,
    rmse_and_r2,
)
from src.prefix_ctmc import (  # noqa: E402
    RibonanzaBackbone,
    PrefixCTMCModel,
    UniversalKineticDecoder,
    beta_binomial_nll_fp64,
)

MODEL_DIR = PROJ_ROOT / "models/ribonanzanet_pretrained"
PROC_DIR = PROJ_ROOT / "data/processed"
RES_DIR = PROJ_ROOT / "results"
CKPT_DIR = PROJ_ROOT / "checkpoints"
NATIVE_LOOP_IDX = 11  # 35G (2), 37U (3) -> 2*4 + 3 = 11
NON_NAT_IDX = [j for j in range(16) if j != NATIVE_LOOP_IDX]


def crossed_block_paired_gain_ci(
    err_base_sq_by_bg: np.ndarray,
    err_new_sq_by_bg: np.ndarray,
    cnt_by_bg: np.ndarray,
    bg_ids: np.ndarray,
    n_boot: int = 10000,
    seed: int = 202617,
) -> dict:
    """Paired A/B crossed-block (`512 x 64`) Bayesian Dirichlet bootstrap CI for `RMSE(base) - RMSE(new)` in pp."""
    tot_c = max(1.0, float(cnt_by_bg.sum()))
    rmse_b = 100.0 * math.sqrt(float(err_base_sq_by_bg.sum()) / tot_c)
    rmse_n = 100.0 * math.sqrt(float(err_new_sq_by_bg.sum()) / tot_c)

    a_idx = (bg_ids // 64).astype(np.int64)
    b_idx = (bg_ids % 64).astype(np.int64)
    uniq_a, inv_a = np.unique(a_idx, return_inverse=True)
    uniq_b, inv_b = np.unique(b_idx, return_inverse=True)

    rng = np.random.default_rng(seed)
    gains = np.empty(n_boot, dtype=np.float64)
    # Chunked vectorized crossed-block exponential weights w_{ab} = E_a * E_b
    chunk = 500
    for s in range(0, n_boot, chunk):
        m = min(chunk, n_boot - s)
        wa = rng.exponential(1.0, size=(m, len(uniq_a)))[:, inv_a]
        wb = rng.exponential(1.0, size=(m, len(uniq_b)))[:, inv_b]
        w = wa * wb
        denom = np.maximum(1e-12, w @ cnt_by_bg)
        rb = 100.0 * np.sqrt(np.maximum(0.0, (w @ err_base_sq_by_bg) / denom))
        rn = 100.0 * np.sqrt(np.maximum(0.0, (w @ err_new_sq_by_bg) / denom))
        gains[s : s + m] = rb - rn

    return {
        "base_rmse_pp": rmse_b,
        "new_rmse_pp": rmse_n,
        "rmse_gain_pp": rmse_b - rmse_n,
        "ci95_lo_pp": float(np.percentile(gains, 2.5)),
        "ci95_hi_pp": float(np.percentile(gains, 97.5)),
    }


def run_e1_same_backbone_h2_clock_decomposition(device: torch.device) -> dict:
    """Experiment E1: Same-backbone H2 fast->slow NTP 1-scalar calibration & clock decomposition."""
    print("[E1] Loading Stage S2 dev data & frozen H2 fast-only (rxn0..6) K=3_rev B=16 checkpoint...", flush=True)
    t0 = time.time()
    data = load_stage2_dev_only(device)
    val_mask = data["inner_val_mask"]
    obs_np = data["p_obs7_np"]
    bg_id = data["dev_bg_id"]

    dec_pt = (
        CKPT_DIR
        / "s2_cached_decoder_arms"
        / "decv2iid_c20_40_60_80_100_120_134_K3_irr0_B16_rev0_rxn0_1_2_3_4_5_6_ep36_sd2026_inner_train_idx_fl0.pt"
    )
    if not dec_pt.exists():
        raise FileNotFoundError(f"Missing H2 fast-only decoder checkpoint: {dec_pt}")
    saved_d = torch.load(dec_pt, map_location="cpu", weights_only=False)

    dec = UniversalKineticDecoder(k_states=3, n_stages=2, top_b=16, irreversible_k2=False).to(device)
    dec.load_state_dict({k: v.to(device) for k, v in saved_d["best_state"].items()})
    fixed_log_phi = saved_d["best_log_phi"].to(device=device, dtype=torch.float64).detach()
    dec.eval()
    dec.requires_grad_(False)

    # Stream prefix encoding with exact CompactDevPrefixCache dtype matching (bfloat16 <= 80, float16 > 80) in <2 GiB VRAM!
    bb = RibonanzaBackbone(MODEL_DIR, mode="frozen").to(device).eval()
    toks_np = data["tokens_cpu"]
    n_dev = len(toks_np)
    tr_full: list[torch.Tensor] = []
    vel_full: list[torch.Tensor] = []
    dwells = [float(GRID7[g + 1] - GRID7[g]) / 20.0 for g in range(len(GRID7) - 1)]
    term_lr_full: torch.Tensor | None = None

    with torch.no_grad():
        for g_idx, ell in enumerate(GRID7):
            is_term = g_idx == (len(GRID7) - 1)
            sub = np.ascontiguousarray(toks_np[:, :ell])
            v = sub.view(np.dtype((np.void, sub.shape[1] * sub.dtype.itemsize))).ravel()
            _, fi, inv = np.unique(v, return_index=True, return_inverse=True)
            u_toks = sub[fi]
            ii, jj = torch.triu_indices(ell, ell, offset=4, device=device)
            dt_cast = torch.bfloat16 if ell <= 80 else torch.float16
            inv_t = torch.tensor(inv, dtype=torch.long, device=device)

            if not is_term:
                vel_u, tr_u = [], []
                for s in range(0, len(u_toks), 128):
                    bt = torch.tensor(u_toks[s : s + 128], dtype=torch.long, device=device)
                    h, p, _ = bb(bt)
                    p_sym = 0.5 * (p[:, ii, jj, :] + p[:, jj, ii, :])
                    hc = h.to(torch.bfloat16) if dt_cast == torch.bfloat16 else h.float().to(torch.float16)
                    pc = p_sym.to(torch.bfloat16) if dt_cast == torch.bfloat16 else p_sym.float().to(torch.float16)
                    sc = dec.score_unique_prefix_bucket(hc, pc, is_terminal=False)
                    vel_u.append(sc["clock_vel"].detach())
                    tr_u.append(sc["transient_log_rates"].detach())
                vel_full.append(torch.cat(vel_u, dim=0)[inv_t])
                tr_full.append(torch.cat(tr_u, dim=0)[inv_t])
            else:
                tm_u = []
                for s in range(0, len(u_toks), 128):
                    bt = torch.tensor(u_toks[s : s + 128], dtype=torch.long, device=device)
                    h, p, _ = bb(bt)
                    p_sym = 0.5 * (p[:, ii, jj, :] + p[:, jj, ii, :])
                    hc = h.float().to(torch.float16)
                    pc = p_sym.float().to(torch.float16)
                    sc = dec.score_unique_prefix_bucket(hc, pc, is_terminal=True)
                    tm_u.append(sc["terminal_log_ratios"].detach())
                term_lr_full = torch.cat(tm_u, dim=0)[inv_t]

    del bb
    torch.cuda.empty_cache()
    assert term_lr_full is not None

    anc_t = torch.as_tensor(data["anchor32_idx"], dtype=torch.long, device=device)
    tr_anc = [t[anc_t] for t in tr_full]
    vel_anc = [v[anc_t] for v in vel_full]
    term_anc = term_lr_full[anc_t]
    b_anc = data["bound11"][anc_t, 7:11]
    u_anc = data["unbound11"][anc_t, 7:11]
    z_slow2 = data["z_cond7"][5:]
    s_slow2 = data["slow_cond7"][5:]

    def _propagate_all7(g_tr_val: float, g_esc_val: float, logit_delta_slow: float = 0.0) -> np.ndarray:
        out = np.zeros((n_dev, 7), dtype=np.float64)
        g_tr_t = torch.tensor(g_tr_val, dtype=torch.float64, device=device)
        g_esc_t = torch.tensor(g_esc_val, dtype=torch.float64, device=device)
        with torch.no_grad():
            for s in range(0, n_dev, 2048):
                e = min(n_dev, s + 2048)
                p7 = dec.propagate_kinetics_fp64(
                    [t[s:e] for t in tr_full],
                    [v[s:e] for v in vel_full],
                    dwells,
                    term_lr_full[s:e],
                    data["z_cond7"],
                    data["slow_cond7"],
                    gamma_override=g_tr_t,
                    gamma_esc_override=g_esc_t,
                )["p_rt"]
                if logit_delta_slow != 0.0:
                    p_slow = p7[:, 5:].clamp(1e-12, 1.0 - 1e-12)
                    p7 = p7.clone()
                    p7[:, 5:] = torch.sigmoid(torch.logit(p_slow) + logit_delta_slow)
                out[s:e] = p7.detach().cpu().numpy()
        return out

    def _slow_val_nll(p7_np: np.ndarray) -> float:
        iv_t = torch.as_tensor(data["inner_val_idx"], dtype=torch.long, device=device)
        p_slow4 = torch.tensor(p7_np[val_mask][:, 5:], dtype=torch.float64, device=device).repeat_interleave(2, dim=1)
        with torch.no_grad():
            nll, _ = beta_binomial_nll_fp64(data["bound11"][iv_t, 7:11], data["unbound11"][iv_t, 7:11], p_slow4, fixed_log_phi)
        return float(nll.item())

    # 0. Uncalibrated (gamma_tr = 1, gamma_esc = 1, delta = 0)
    p_uncal = _propagate_all7(1.0, 1.0, 0.0)

    # 1. Global logit shift on the EXACT SAME fast-only PrefixCTMC predictions (gamma_tr = 1, gamma_esc = 1, 1 scalar delta)
    with torch.no_grad():
        p_anc_fast2 = dec.propagate_kinetics_fp64(
            tr_anc, vel_anc, dwells, term_anc, z_slow2, s_slow2,
            gamma_override=torch.tensor(1.0, dtype=torch.float64, device=device),
            gamma_esc_override=torch.tensor(1.0, dtype=torch.float64, device=device),
        )["p_rt"].clamp(1e-12, 1.0 - 1e-12)
        logit_anc_fast2 = torch.logit(p_anc_fast2).detach()

    delta_param = nn.Parameter(torch.tensor(0.0, dtype=torch.float64, device=device))
    opt_d = torch.optim.LBFGS([delta_param], lr=0.5, max_iter=80, line_search_fn="strong_wolfe")

    def _clos_shift():
        opt_d.zero_grad()
        p2 = torch.sigmoid(logit_anc_fast2 + delta_param)
        loss, _ = beta_binomial_nll_fp64(b_anc, u_anc, p2.repeat_interleave(2, dim=1), fixed_log_phi)
        loss.backward()
        return loss

    opt_d.step(_clos_shift)
    fitted_delta = float(delta_param.detach().item())
    p_shift = _propagate_all7(1.0, 1.0, fitted_delta)

    # 2, 3, 4: Transient-only clock, Escape-only clock, Tied physical clock
    def _fit_clock_mode(mode: str) -> tuple[float, float, np.ndarray, float]:
        theta = nn.Parameter(torch.tensor(math.log(2.5), dtype=torch.float64, device=device))
        opt_c = torch.optim.LBFGS([theta], lr=0.5, max_iter=80, line_search_fn="strong_wolfe")
        one_c = torch.tensor(1.0, dtype=torch.float64, device=device)

        def _clos_c():
            opt_c.zero_grad()
            g = theta.clamp(-10.0, 10.0).exp()
            gt = g if mode in ("transient", "tied") else one_c
            ge = g if mode in ("escape", "tied") else one_c
            p2 = dec.propagate_kinetics_fp64(
                tr_anc, vel_anc, dwells, term_anc, z_slow2, s_slow2,
                gamma_override=gt, gamma_esc_override=ge,
            )["p_rt"]
            loss, _ = beta_binomial_nll_fp64(b_anc, u_anc, p2.repeat_interleave(2, dim=1), fixed_log_phi)
            loss.backward()
            return loss

        anc_nll = float(opt_c.step(_clos_c).item()) if False else 0.0
        opt_c.step(_clos_c)
        with torch.no_grad():
            g_v = float(theta.detach().clamp(-10.0, 10.0).exp().item())
            gt_f = g_v if mode in ("transient", "tied") else 1.0
            ge_f = g_v if mode in ("escape", "tied") else 1.0
            p2_f = dec.propagate_kinetics_fp64(
                tr_anc, vel_anc, dwells, term_anc, z_slow2, s_slow2,
                gamma_override=torch.tensor(gt_f, dtype=torch.float64, device=device),
                gamma_esc_override=torch.tensor(ge_f, dtype=torch.float64, device=device),
            )["p_rt"]
            anc_nll = float(beta_binomial_nll_fp64(b_anc, u_anc, p2_f.repeat_interleave(2, dim=1), fixed_log_phi)[0].item())
        return gt_f, ge_f, _propagate_all7(gt_f, ge_f, 0.0), anc_nll

    gt_tr, ge_tr, p_tr, nll_anc_tr = _fit_clock_mode("transient")
    gt_es, ge_es, p_es, nll_anc_es = _fit_clock_mode("escape")
    gt_ti, ge_ti, p_ti, nll_anc_ti = _fit_clock_mode("tied")

    # Anchor empirical mean Delta S baseline (1-scalar constant shift on Delta S!)
    anc_np = data["anchor32_idx"]
    ds_anc_obs = (obs_np[anc_np, 6] - obs_np[anc_np, 5]) - (obs_np[anc_np, 4] - obs_np[anc_np, 0])
    mean_anc_ds = float(np.nanmean(ds_anc_obs))
    ds_val_obs = (obs_np[val_mask, 6] - obs_np[val_mask, 5]) - (obs_np[val_mask, 4] - obs_np[val_mask, 0])

    def _pack_arm(p7: np.ndarray, meta: dict) -> dict:
        ev = evaluate_predictions_comprehensive(p7, data, val_mask, None)
        ds_p = (p7[val_mask, 6] - p7[val_mask, 5]) - (p7[val_mask, 4] - p7[val_mask, 0])
        ok = np.isfinite(ds_val_obs) & np.isfinite(ds_p)
        rho_ds = float(spearmanr(ds_p[ok], ds_val_obs[ok]).statistic) if np.ptp(ds_p[ok]) > 1e-12 else 0.0
        return {
            **meta,
            "slow100_2cond_rmse_pp": ev["slow100_2cond_rmse_pp"],
            "endpoint4_rmse_pp": ev["endpoint4_rmse_pp"],
            "all7_rmse_pp": ev["all7_rmse_pp"],
            "slow_ntp_delta_switch_rmse_pp": ev["slow_ntp_delta_switch_rmse_pp"],
            "slow_ntp_delta_switch_r2": ev["slow_ntp_delta_switch_r2"],
            "slow_ntp_delta_switch_spearman_rho": rho_ds,
            "mean_pred_delta_switch_pp": float(np.nanmean(ds_p) * 100.0),
            "heldout_slow100_betabinom_nll": _slow_val_nll(p7),
            "per_condition_rmse_pp": ev["per_condition_rmse_pp"],
        }

    ds_obs_1d = ((obs_np[:, 6] - obs_np[:, 5]) - (obs_np[:, 4] - obs_np[:, 0]))[:, None]
    def _ds1d(p7: np.ndarray) -> np.ndarray:
        return ((p7[:, 6] - p7[:, 5]) - (p7[:, 4] - p7[:, 0]))[:, None]

    res = {
        "elapsed_sec": round(time.time() - t0, 2),
        "observed_val_mean_delta_switch_pp": float(np.nanmean(ds_val_obs) * 100.0),
        "anchor32_empirical_mean_delta_switch_pp": mean_anc_ds * 100.0,
        "constant_zero_delta_switch_rmse_pp": rmse_and_r2(np.zeros_like(ds_val_obs), ds_val_obs)["rmse_pp"],
        "constant_anchor32_mean_delta_switch_rmse_pp": rmse_and_r2(np.full_like(ds_val_obs, mean_anc_ds), ds_val_obs)["rmse_pp"],
        "arms": {
            "H2_0_Uncalibrated": _pack_arm(p_uncal, {"n_scalars": 0, "gamma_tr": 1.0, "gamma_esc": 1.0, "logit_delta": 0.0}),
            "H2_1_SamePrefixCTMC_GlobalLogitShift": _pack_arm(p_shift, {"n_scalars": 1, "gamma_tr": 1.0, "gamma_esc": 1.0, "logit_delta": fitted_delta}),
            "H2_2_SamePrefixCTMC_TransientClockOnly": _pack_arm(p_tr, {"n_scalars": 1, "gamma_tr": gt_tr, "gamma_esc": ge_tr, "anchor_nll": nll_anc_tr}),
            "H2_3_SamePrefixCTMC_EscapeClockOnly": _pack_arm(p_es, {"n_scalars": 1, "gamma_tr": gt_es, "gamma_esc": ge_es, "anchor_nll": nll_anc_es}),
            "H2_4_SamePrefixCTMC_TiedPhysicalClock": _pack_arm(p_ti, {"n_scalars": 1, "gamma_tr": gt_ti, "gamma_esc": ge_ti, "anchor_nll": nll_anc_ti}),
        },
        "paired_crossed_block_95ci": {
            "Tied_vs_GlobalLogitShift_slow2": paired_crossed_block_bootstrap_ci(p_shift, p_ti, obs_np, val_mask, cols=(5, 6), bg_id=bg_id),
            "Tied_vs_TransientOnly_slow2": paired_crossed_block_bootstrap_ci(p_tr, p_ti, obs_np, val_mask, cols=(5, 6), bg_id=bg_id),
            "Tied_vs_EscapeOnly_slow2": paired_crossed_block_bootstrap_ci(p_es, p_ti, obs_np, val_mask, cols=(5, 6), bg_id=bg_id),
            "Tied_vs_GlobalLogitShift_deltaS": paired_crossed_block_bootstrap_ci(_ds1d(p_shift), _ds1d(p_ti), ds_obs_1d, val_mask, cols=(0,), bg_id=bg_id),
            "EscapeOnly_vs_GlobalLogitShift_slow2": paired_crossed_block_bootstrap_ci(p_shift, p_es, obs_np, val_mask, cols=(5, 6), bg_id=bg_id),
        },
    }
    print(
        f"[E1 DONE] slow100 RMSE: Uncal={res['arms']['H2_0_Uncalibrated']['slow100_2cond_rmse_pp']:.3f} | "
        f"SamePrefixCTMC+Shift={res['arms']['H2_1_SamePrefixCTMC_GlobalLogitShift']['slow100_2cond_rmse_pp']:.3f} | "
        f"TransientOnly={res['arms']['H2_2_SamePrefixCTMC_TransientClockOnly']['slow100_2cond_rmse_pp']:.3f} | "
        f"EscapeOnly={res['arms']['H2_3_SamePrefixCTMC_EscapeClockOnly']['slow100_2cond_rmse_pp']:.3f} | "
        f"Tied={res['arms']['H2_4_SamePrefixCTMC_TiedPhysicalClock']['slow100_2cond_rmse_pp']:.3f}",
        flush=True,
    )
    return res


def evaluate_three_level_hierarchy(
    p15: np.ndarray,
    p16: np.ndarray,
    obs15: np.ndarray,
    obs16: np.ndarray,
    bg_ids: np.ndarray,
    train_mean_L15: np.ndarray | None = None,
    train_mean_L16: np.ndarray | None = None,
    train_mean_I: np.ndarray | None = None,
) -> dict:
    """Evaluate Level 1 (`F`), Level 2 (`L`), and Level 3 (`I`) on non-native P2 loops `[N_bg, 15, ...]`."""
    n_bg = len(bg_ids)
    p15_b = p15.reshape(n_bg, 16, 2)
    p16_b = p16.reshape(n_bg, 16, 2)
    y15_b = obs15.reshape(n_bg, 16, 2)
    y16_b = obs16.reshape(n_bg, 16, 2)

    # Level 1: Non-native loop overall readthrough F_{xjd}(z) vs Copy-Native-Loop null F_{x,nat,d}(z)
    f_prd_15 = p15_b[:, NON_NAT_IDX, :]
    f_obs_15 = y15_b[:, NON_NAT_IDX, :]
    f_copy_mod_15 = np.broadcast_to(p15_b[:, [NATIVE_LOOP_IDX], :], f_prd_15.shape)
    f_copy_emp_15 = np.broadcast_to(y15_b[:, [NATIVE_LOOP_IDX], :], f_prd_15.shape)

    f_prd_16 = p16_b[:, NON_NAT_IDX, :]
    f_obs_16 = y16_b[:, NON_NAT_IDX, :]
    f_copy_mod_16 = np.broadcast_to(p16_b[:, [NATIVE_LOOP_IDX], :], f_prd_16.shape)

    ok_f15 = np.isfinite(f_obs_15)
    c_f15 = ok_f15.sum(axis=(1, 2)).astype(np.float64)
    sse_f15_mod = np.where(ok_f15, (f_prd_15 - f_obs_15) ** 2, 0.0).sum(axis=(1, 2))
    sse_f15_cpy = np.where(ok_f15, (f_copy_mod_15 - f_obs_15) ** 2, 0.0).sum(axis=(1, 2))

    # Level 2: Within-background P2-loop switching perturbation L_{xjd} = S_{xjd} - S_{x,nat,d}
    s15_p, s15_y = p15_b[:, :, 1] - p15_b[:, :, 0], y15_b[:, :, 1] - y15_b[:, :, 0]
    s16_p, s16_y = p16_b[:, :, 1] - p16_b[:, :, 0], y16_b[:, :, 1] - y16_b[:, :, 0]

    L15_p = s15_p[:, NON_NAT_IDX] - s15_p[:, [NATIVE_LOOP_IDX]]
    L15_y = s15_y[:, NON_NAT_IDX] - s15_y[:, [NATIVE_LOOP_IDX]]
    L16_p = s16_p[:, NON_NAT_IDX] - s16_p[:, [NATIVE_LOOP_IDX]]
    L16_y = s16_y[:, NON_NAT_IDX] - s16_y[:, [NATIVE_LOOP_IDX]]
    L_both_p = np.concatenate([L15_p, L16_p], axis=1)
    L_both_y = np.concatenate([L15_y, L16_y], axis=1)

    ok_l15 = np.isfinite(L15_y)
    sse_l15_p = np.where(ok_l15, (L15_p - L15_y) ** 2, 0.0).sum(axis=1)
    sse_l15_0 = np.where(ok_l15, L15_y ** 2, 0.0).sum(axis=1)

    ok_lb = np.isfinite(L_both_y)
    sse_lb_p = np.where(ok_lb, (L_both_p - L_both_y) ** 2, 0.0).sum(axis=1)
    sse_lb_0 = np.where(ok_lb, L_both_y ** 2, 0.0).sum(axis=1)

    # Level 3: Deletion-by-loop switching interaction I_{xj} = L_{xj1} - L_{xj0}
    I_p = L16_p - L15_p
    I_y = L16_y - L15_y
    ok_i = np.isfinite(I_y)
    sse_i_p = np.where(ok_i, (I_p - I_y) ** 2, 0.0).sum(axis=1)
    sse_i_0 = np.where(ok_i, I_y ** 2, 0.0).sum(axis=1)

    out = {
        "Level1_Overall_Readthrough_NonNativeLoops": {
            "u015_model": rmse_and_r2(f_prd_15.ravel(), f_obs_15.ravel()),
            "u015_copy_model_native_loop_null": rmse_and_r2(f_copy_mod_15.ravel(), f_obs_15.ravel()),
            "u015_copy_empirical_native_loop_null": rmse_and_r2(f_copy_emp_15.ravel(), f_obs_15.ravel()),
            "u015_gain_over_copy_native_ci95": crossed_block_paired_gain_ci(sse_f15_cpy, sse_f15_mod, c_f15, bg_ids),
            "combined_u015_u016_model": rmse_and_r2(
                np.concatenate([f_prd_15.ravel(), f_prd_16.ravel()]),
                np.concatenate([f_obs_15.ravel(), f_obs_16.ravel()]),
            ),
            "combined_copy_model_native_loop_null": rmse_and_r2(
                np.concatenate([f_copy_mod_15.ravel(), f_copy_mod_16.ravel()]),
                np.concatenate([f_obs_15.ravel(), f_obs_16.ravel()]),
            ),
        },
        "Level2_WithinBackground_LoopPerturbation_L": {
            "u015_model": rmse_and_r2(L15_p.ravel(), L15_y.ravel()),
            "u015_zero_null": rmse_and_r2(np.zeros_like(L15_y).ravel(), L15_y.ravel()),
            "u015_gain_over_zero_ci95": crossed_block_paired_gain_ci(sse_l15_0, sse_l15_p, ok_l15.sum(axis=1).astype(np.float64), bg_ids),
            "u016_model": rmse_and_r2(L16_p.ravel(), L16_y.ravel()),
            "u016_zero_null": rmse_and_r2(np.zeros_like(L16_y).ravel(), L16_y.ravel()),
            "combined_L_model": rmse_and_r2(L_both_p.ravel(), L_both_y.ravel()),
            "combined_L_zero_null": rmse_and_r2(np.zeros_like(L_both_y).ravel(), L_both_y.ravel()),
            "combined_L_gain_over_zero_ci95": crossed_block_paired_gain_ci(sse_lb_0, sse_lb_p, ok_lb.sum(axis=1).astype(np.float64), bg_ids),
        },
        "Level3_DeletionByLoop_Epistasis_I": {
            "model": rmse_and_r2(I_p.ravel(), I_y.ravel()),
            "zero_null": rmse_and_r2(np.zeros_like(I_y).ravel(), I_y.ravel()),
            "gain_over_zero_ci95": crossed_block_paired_gain_ci(sse_i_0, sse_i_p, ok_i.sum(axis=1).astype(np.float64), bg_ids),
        },
    }

    if train_mean_L15 is not None and train_mean_L16 is not None and train_mean_I is not None:
        tm15 = np.broadcast_to(train_mean_L15[None, :], L15_y.shape)
        tm16 = np.broadcast_to(train_mean_L16[None, :], L16_y.shape)
        tmb = np.concatenate([tm15, tm16], axis=1)
        tmi = np.broadcast_to(train_mean_I[None, :], I_y.shape)

        sse_lb_tm = np.where(ok_lb, (tmb - L_both_y) ** 2, 0.0).sum(axis=1)
        sse_i_tm = np.where(ok_i, (tmi - I_y) ** 2, 0.0).sum(axis=1)
        # Centered background-specific correlation (after subtracting per-loop training mean!)
        ok_l15_f = np.isfinite(L15_y)
        l15_p_bg = (L15_p - tm15)[ok_l15_f]
        l15_y_bg = (L15_y - tm15)[ok_l15_f]
        lb_p_bg = (L_both_p - tmb)[ok_lb]
        lb_y_bg = (L_both_y - tmb)[ok_lb]
        i_p_bg = (I_p - tmi)[ok_i]
        i_y_bg = (I_y - tmi)[ok_i]

        out["Level2_WithinBackground_LoopPerturbation_L"]["combined_per_loop_train_mean_baseline"] = rmse_and_r2(tmb.ravel(), L_both_y.ravel())
        out["Level2_WithinBackground_LoopPerturbation_L"]["combined_gain_over_per_loop_train_mean_ci95"] = crossed_block_paired_gain_ci(
            sse_lb_tm, sse_lb_p, ok_lb.sum(axis=1).astype(np.float64), bg_ids
        )
        out["Level2_WithinBackground_LoopPerturbation_L"]["u015_bg_specific_residual_spearman"] = float(spearmanr(l15_p_bg, l15_y_bg).statistic)
        out["Level2_WithinBackground_LoopPerturbation_L"]["combined_bg_specific_residual_spearman"] = float(spearmanr(lb_p_bg, lb_y_bg).statistic)

        out["Level3_DeletionByLoop_Epistasis_I"]["per_loop_train_mean_baseline"] = rmse_and_r2(tmi.ravel(), I_y.ravel())
        out["Level3_DeletionByLoop_Epistasis_I"]["gain_over_per_loop_train_mean_ci95"] = crossed_block_paired_gain_ci(
            sse_i_tm, sse_i_p, ok_i.sum(axis=1).astype(np.float64), bg_ids
        )
        out["Level3_DeletionByLoop_Epistasis_I"]["bg_specific_residual_spearman"] = float(spearmanr(i_p_bg, i_y_bg).statistic)

    return out


def run_e2_three_level_perturbation_and_replicate_audit(device: torch.device) -> dict:
    """Experiment E2: Replicate ceilings & 3-level hierarchy F -> L -> I across S3A, Scratch-vs-LoRA, and S3B."""
    print("[E2] Computing empirical two-replicate shot-noise ceilings & 3-level F -> L -> I perturbation hierarchy...", flush=True)
    t0 = time.time()
    with np.load(PROC_DIR / "tec_u015_u016_dev_sealed.npz") as sz:
        tr_m = sz["inner_train_mask"].astype(bool)
        iv_m = sz["inner_val_mask"].astype(bool)
        bg_iv = sz["bg15_id"][iv_m].reshape(-1, 16)[:, 0]
        u15_iv_toks = sz["u015_tokens"][iv_m]
        u16_iv_toks = sz["u016_tokens"][iv_m]

        def _f1(mask: np.ndarray, k: str) -> np.ndarray:
            b, u = sz[f"{k}_bound"][mask].astype(np.float64), sz[f"{k}_unbound"][mask].astype(np.float64)
            return np.where(b + u >= 1.0, b / np.maximum(b + u, 1.0), np.nan)

        def _f2(mask: np.ndarray, k1: str, k2: str) -> np.ndarray:
            return empirical_frac_from_2reps_compact(sz[f"{k1}_bound"][mask], sz[f"{k1}_unbound"][mask], sz[f"{k2}_bound"][mask], sz[f"{k2}_unbound"][mask])

        # Inner-train per-loop empirical means (strictly from 16,384 inner_train backgrounds!)
        y15_tr = np.stack([_f2(tr_m, "u015_100_0_rep1", "u015_100_0_rep2"), _f2(tr_m, "u015_100_1_rep1", "u015_100_1_rep2")], axis=1).reshape(-1, 16, 2)
        y16_tr = np.stack([_f2(tr_m, "u016_100_0_rep1", "u016_100_0_rep2"), _f2(tr_m, "u016_100_1_rep1", "u016_100_1_rep2")], axis=1).reshape(-1, 16, 2)
        s15_tr = y15_tr[:, :, 1] - y15_tr[:, :, 0]
        s16_tr = y16_tr[:, :, 1] - y16_tr[:, :, 0]
        L15_tr = s15_tr[:, NON_NAT_IDX] - s15_tr[:, [NATIVE_LOOP_IDX]]
        L16_tr = s16_tr[:, NON_NAT_IDX] - s16_tr[:, [NATIVE_LOOP_IDX]]
        I_tr = L16_tr - L15_tr
        train_mean_L15 = np.nanmean(L15_tr, axis=0)
        train_mean_L16 = np.nanmean(L16_tr, axis=0)
        train_mean_I = np.nanmean(I_tr, axis=0)

        # Inner-val pooled & replicate-split observations
        obs15_iv = np.stack([_f2(iv_m, "u015_100_0_rep1", "u015_100_0_rep2"), _f2(iv_m, "u015_100_1_rep1", "u015_100_1_rep2")], axis=1)
        obs16_iv = np.stack([_f2(iv_m, "u016_100_0_rep1", "u016_100_0_rep2"), _f2(iv_m, "u016_100_1_rep1", "u016_100_1_rep2")], axis=1)
        r1_15 = np.stack([_f1(iv_m, "u015_100_0_rep1"), _f1(iv_m, "u015_100_1_rep1")], axis=1).reshape(-1, 16, 2)
        r2_15 = np.stack([_f1(iv_m, "u015_100_0_rep2"), _f1(iv_m, "u015_100_1_rep2")], axis=1).reshape(-1, 16, 2)
        r1_16 = np.stack([_f1(iv_m, "u016_100_0_rep1"), _f1(iv_m, "u016_100_1_rep1")], axis=1).reshape(-1, 16, 2)
        r2_16 = np.stack([_f1(iv_m, "u016_100_0_rep2"), _f1(iv_m, "u016_100_1_rep2")], axis=1).reshape(-1, 16, 2)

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

    # 1. Evaluate zero-shot checkpoints on full 131,072 inner_val rows per library (Locked S2, Scratch 16k, F1 LoRA4 16k)
    z2_slow = torch.tensor([0.0, 1.0], dtype=torch.float64, device=device)
    s2_slow = torch.tensor([True, True], dtype=torch.bool, device=device)
    zeroshot_full_evals = {}

    ckpt_locked = CKPT_DIR / "locked_s2_prefix_ctmc.pt"
    if ckpt_locked.exists():
        ck = torch.load(ckpt_locked, map_location="cpu", weights_only=True)
        cfg = ck["config"]
        m_lk = PrefixCTMCModel(
            MODEL_DIR, backbone_mode=cfg.get("backbone_mode", "lora"), lora_rank=int(cfg["lora_rank"]),
            lora_alpha=float(cfg.get("lora_alpha", 8.0)), k_states=int(cfg["k_states"]),
            n_stages=int(cfg.get("n_stages", 2)), top_b=int(cfg["top_b"]), irreversible_k2=bool(cfg["irreversible_k2"]),
        ).to(device)
        m_lk.load_state_dict({k: v.to(device) for k, v in ck["model_state_dict"].items()}, strict=True)
        p15_lk, p16_lk = predict_paired_u015_u016_tokens(m_lk, u15_iv_toks, u16_iv_toks, z2_slow, s2_slow, device, use_bf16_trunk=False)
        del m_lk
        torch.cuda.empty_cache()
        zeroshot_full_evals["S3A_Locked_A1_24k_ZeroShot"] = evaluate_three_level_hierarchy(
            p15_lk, p16_lk, obs15_iv, obs16_iv, bg_iv, train_mean_L15, train_mean_L16, train_mean_I
        )

    arm_dir = CKPT_DIR / "s2_arm_cache"
    for arm_name, fn, bb_m, rk in [
        ("Scratch_16k_ZeroShot", "F_RandomInit_Scratch_v4nat_iid_mrandom_init_r4_a8.0_ep6_sh6_bf0_lp0_dw0.00_c0_e0_K3_irr0_B8_sd2026_inner_train_idx.pt", "random_init", 4),
        ("F1_LoRA4_NoDistill_16k_ZeroShot", "F1_LoRA4_NoDistill_v4nat_iid_mlora_r4_a8.0_ep4_sh4_bf0_lp1_dw0.00_c0_e0_K3_irr0_B8_sd2026_inner_train_idx.pt", "lora", 4),
    ]:
        pt_p = arm_dir / fn
        if pt_p.exists():
            sc = torch.load(pt_p, map_location="cpu", weights_only=False)
            m_a = PrefixCTMCModel(
                MODEL_DIR, backbone_mode=bb_m, lora_rank=rk, lora_alpha=8.0, k_states=3, n_stages=2, top_b=8,
                irreversible_k2=False, load_pretrained=(bb_m != "random_init"),
            ).to(device)
            m_a.load_state_dict({k: v.to(device) for k, v in sc["best_pack"]["model_state_dict"].items()}, strict=True)
            p15_a, p16_a = predict_paired_u015_u016_tokens(m_a, u15_iv_toks, u16_iv_toks, z2_slow, s2_slow, device, use_bf16_trunk=False)
            del m_a
            torch.cuda.empty_cache()
            zeroshot_full_evals[arm_name] = evaluate_three_level_hierarchy(
                p15_a, p16_a, obs15_iv, obs16_iv, bg_iv, train_mean_L15, train_mean_L16, train_mean_I
            )

    # 2. Evaluate all available S3B scaling budgets on common 32kpanel (and 524k full 262k where saved!)
    part_dir = RES_DIR / "s3b_partial"
    s3b_panel32k_hierarchy = {}
    s3b_full262k_hierarchy = {}
    rep_rulers_panel32k = None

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
                if rep_rulers_panel32k is None:
                    bset = set(bgs_1024.tolist())
                    m1024 = np.array([int(x) in bset for x in bg_iv], dtype=bool)
                    rep_rulers_panel32k = {
                        "Level2_L_combined": _rep_ruler(
                            np.concatenate([L15_r1[m1024], L16_r1[m1024]], axis=1),
                            np.concatenate([L15_r2[m1024], L16_r2[m1024]], axis=1),
                            np.concatenate([L15_pl[m1024], L16_pl[m1024]], axis=1),
                        ),
                        "Level3_I_epistasis": _rep_ruler(
                            (L16_r1 - L15_r1)[m1024], (L16_r2 - L15_r2)[m1024], (L16_pl - L15_pl)[m1024]
                        ),
                    }

            full_npzs = sorted(part_dir.glob(f"budget_{b}_uniform_paired_frozen_lora_v4_{arm}_*_full262k_preds.npz"))
            if full_npzs:
                with np.load(full_npzs[0]) as zf:
                    p15_f, p16_f = zf["u015_pred_full"], zf["u016_pred_full"]
                s3b_full262k_hierarchy[f"{b}_{arm}"] = evaluate_three_level_hierarchy(
                    p15_f, p16_f, obs15_iv, obs16_iv, bg_iv, train_mean_L15, train_mean_L16, train_mean_I
                )

    print(f"[E2 DONE] Completed 3-level F->L->I hierarchy in {time.time()-t0:.1f}s", flush=True)
    return {
        "elapsed_sec": round(time.time() - t0, 2),
        "replicate_noise_rulers_full_inner_val_122880": rep_rulers_full,
        "replicate_noise_rulers_panel32k_15360": rep_rulers_panel32k,
        "zeroshot_full_inner_val_hierarchy": zeroshot_full_evals,
        "s3b_scaling_panel32k_hierarchy": s3b_panel32k_hierarchy,
        "s3b_scaling_full262k_hierarchy": s3b_full262k_hierarchy,
    }


def main() -> None:
    t0 = time.time()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    e1_res = run_e1_same_backbone_h2_clock_decomposition(device)
    e2_res = run_e2_three_level_perturbation_and_replicate_audit(device)

    out_p = RES_DIR / "stage3_posthoc_e1_e2_diagnostics.json"
    payload = {
        "diagnostic": "POSTHOC_DEVELOPMENT_DIAGNOSTICS_E1_CLOCK_AND_E2_PERTURBATION_HIERARCHY",
        "governance_note": (
            "Post-hoc development-set diagnostics strictly using locked Stage S2/S3A/S3B checkpoints and inner_train/inner_val splits. "
            "Zero Stage S4 outer-test labels accessed; zero locked artifacts modified."
        ),
        "elapsed_sec": round(time.time() - t0, 2),
        "E1_SameBackbone_H2_Clock_vs_Shift_Decomposition": e1_res,
        "E2_ThreeLevel_Perturbation_Hierarchy_F_L_I": e2_res,
    }
    out_p.write_text(json.dumps(payload, indent=2, allow_nan=False))
    print(f"[POSTHOC E1+E2 DONE] Wrote {out_p} ({payload['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
