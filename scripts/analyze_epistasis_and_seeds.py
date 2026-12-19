"""Walsh-Hadamard epistasis decomposition, prefix-interval attribution, and 5-seed non-identifiability analysis (Sections 3.2 & 4)."""
from __future__ import annotations

import argparse
from itertools import combinations
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import lsqr
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score as roc_auc_rank
import torch

PROJ_ROOT = Path(__file__).resolve().parents[1]
if str(PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJ_ROOT))

from scripts.stage2_primary_and_ablations import (  # noqa: E402
    GRID7,
    POS_15,
    load_stage2_dev_only,
)
from scripts.stage3_pretraining_ablation import (  # noqa: E402
    NATIVE_LOOP_IDX,
    NON_NAT_IDX,
    crossed_block_paired_gain_ci,
    evaluate_three_level_hierarchy,
)
from scripts.stage3_transfer_and_scaling import (  # noqa: E402
    PDB_CIF,
    TOK_MAP,
    WT_RNA_134,
    empirical_frac_from_2reps_compact,
    load_9bzc_distances,
)
from src.prefix_ctmc import (  # noqa: E402
    RibonanzaBackbone,
    PrefixCTMCModel,
    UniversalKineticDecoder,
    stochastic_matrix_exp_fp64,
)

MODEL_DIR = PROJ_ROOT / "models/ribonanzanet_pretrained"
PROC_DIR = PROJ_ROOT / "data/processed"
RES_DIR = PROJ_ROOT / "results"
CKPT_DIR = PROJ_ROOT / "checkpoints"
OUT_JSON = RES_DIR / "posthoc_curiosity_wave2.json"
S3B_ARCH_SIG = "K3_S2_B8_irr0_r4_bf0_82c7601adb0d"


# ==============================================================================
# Safe JSON-clean statistical helpers (zero NaN/Inf under allow_nan=False)
# ==============================================================================
def safe_mean(vals: list[float] | np.ndarray) -> float | None:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(np.mean(arr)) if arr.size >= 1 else None


def safe_sd(vals: list[float] | np.ndarray) -> float | None:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(np.std(arr, ddof=1)) if arr.size >= 2 else None


def safe_pearson(a: np.ndarray, b: np.ndarray) -> float | None:
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    ok = np.isfinite(x) & np.isfinite(y)
    if int(ok.sum()) < 3:
        return None
    xv, yv = x[ok], y[ok]
    if float(np.std(xv)) <= 1e-13 or float(np.std(yv)) <= 1e-13:
        return None
    r = float(np.corrcoef(xv, yv)[0, 1])
    return r if math.isfinite(r) else None


def safe_spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    ok = np.isfinite(x) & np.isfinite(y)
    if int(ok.sum()) < 3:
        return None
    xv, yv = x[ok], y[ok]
    if float(np.ptp(xv)) <= 1e-13 or float(np.ptp(yv)) <= 1e-13:
        return None
    rho = float(spearmanr(xv, yv).statistic)
    return rho if math.isfinite(rho) else None


def safe_auroc(y_bin: np.ndarray, scores: np.ndarray) -> float | None:
    yb = np.asarray(y_bin, dtype=np.int32).ravel()
    sc = np.asarray(scores, dtype=np.float64).ravel()
    ok = np.isfinite(sc)
    if int(ok.sum()) < 3 or np.unique(yb[ok]).size < 2:
        return None
    val = float(roc_auc_rank(yb[ok], sc[ok]))
    return val if math.isfinite(val) else None


def sanitize_for_json(obj):
    """Replace any nonfinite float in exploratory correlation sub-dicts ONLY after asserting model predictions finite."""
    if isinstance(obj, dict):
        return {k: sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_for_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    return obj


def save_incremental(payload: dict) -> None:
    tmp = OUT_JSON.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(sanitize_for_json(payload), indent=2, allow_nan=False))
    tmp.replace(OUT_JSON)


def crossed_block_mean_ci(
    vals_by_bg: np.ndarray,
    bg_ids: np.ndarray,
    weights_by_bg: np.ndarray | None = None,
    n_boot: int = 10000,
    seed: int = 202619,
) -> dict:
    """Crossed-block (`512 x 64` = `bg // 64` x `bg % 64`) Bayesian Dirichlet bootstrap CI for a weighted mean."""
    v = np.asarray(vals_by_bg, dtype=np.float64)
    w0 = np.ones_like(v) if weights_by_bg is None else np.asarray(weights_by_bg, dtype=np.float64)
    ok = np.isfinite(v) & np.isfinite(w0) & (w0 > 0.0)
    if int(ok.sum()) == 0:
        return {"n_bg": 0, "estimate": None, "ci95_lo": None, "ci95_hi": None}
    v = v[ok]
    w0 = w0[ok]
    bgs = np.asarray(bg_ids, dtype=np.int64)[ok]
    pt = float(np.sum(w0 * v) / max(1e-30, float(np.sum(w0))))

    a_idx = bgs // 64
    b_idx = bgs % 64
    uniq_a, inv_a = np.unique(a_idx, return_inverse=True)
    uniq_b, inv_b = np.unique(b_idx, return_inverse=True)

    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    wv = w0 * v
    chunk = 500
    for s in range(0, n_boot, chunk):
        m = min(chunk, n_boot - s)
        wa = rng.exponential(1.0, size=(m, len(uniq_a)))[:, inv_a]
        wb = rng.exponential(1.0, size=(m, len(uniq_b)))[:, inv_b]
        wt = wa * wb
        boots[s : s + m] = (wt @ wv) / np.maximum(1e-30, wt @ w0)

    return {
        "n_bg": int(len(v)),
        "estimate": pt,
        "ci95_lo": float(np.percentile(boots, 2.5)),
        "ci95_hi": float(np.percentile(boots, 97.5)),
    }


def compute_wt_terminal_salience_matrix(
    model: PrefixCTMCModel,
    device: torch.device,
    use_bf16_trunk: bool = False,
) -> np.ndarray:
    """Dense symmetric `134 x 134` terminal-stage salience matrix `sal_all[:, -1]` on WT `9BZC` (under `no_grad`)."""
    model.eval()
    wt_toks = torch.tensor([[TOK_MAP[c] for c in WT_RNA_134]], dtype=torch.long, device=device)
    amp_on = bool(use_bf16_trunk and device.type == "cuda")
    with torch.no_grad():
        with torch.autocast(device_type="cuda" if device.type == "cuda" else "cpu", dtype=torch.bfloat16, enabled=amp_on):
            h134, p134, _ = model.backbone(wt_toks)
        p_sym134 = 0.5 * (p134.float() + p134.float().transpose(1, 2))
        ii, jj = torch.triu_indices(134, 134, offset=model.decoder.min_seq_sep, device=device)
        hp = model.decoder.single_proj(h134.float())
        rel_f = model.decoder._relsep_features(ii, jj, torch.float32).unsqueeze(0)
        zp = model.decoder.pair_trunk(
            torch.cat([p_sym134[:, ii, jj, :], 0.5 * (hp[:, ii] + hp[:, jj]), (hp[:, ii] - hp[:, jj]).abs(), rel_f], dim=-1)
        )
        sal_all = model.decoder.salience_head(zp)[0].detach().cpu().numpy()
        ii_np, jj_np = ii.cpu().numpy(), jj.cpu().numpy()
        sal_term_mat = np.full((134, 134), -1e9, dtype=np.float64)
        sal_term_mat[ii_np, jj_np] = sal_all[:, -1]
        sal_term_mat[jj_np, ii_np] = sal_all[:, -1]
    return sal_term_mat


def score_decoders_chunked(
    backbone: RibonanzaBackbone,
    decoders: dict[int, UniversalKineticDecoder],
    u_toks: np.ndarray,
    is_terminal: bool,
    device: torch.device,
    use_bf16_trunk: bool = False,
    initial_chunk: int = 64,
) -> dict[int, dict[str, torch.Tensor]]:
    """Stream backbone + decoder scoring in small 64-row chunks (< 2.5 GiB peak VRAM on L4, zero full-panel P accumulation)."""
    chunk = initial_chunk
    amp_on = bool(use_bf16_trunk and device.type == "cuda")
    ell = int(u_toks.shape[1])

    while True:
        try:
            acc: dict[int, dict[str, list[torch.Tensor]]] = {
                sd: ({"terminal_log_ratios": []} if is_terminal else {"clock_vel": [], "transient_log_rates": []})
                for sd in decoders
            }
            with torch.no_grad():
                for s in range(0, len(u_toks), chunk):
                    bt = torch.tensor(u_toks[s : min(s + chunk, len(u_toks))], dtype=torch.long, device=device)
                    with torch.autocast(device_type="cuda" if device.type == "cuda" else "cpu", dtype=torch.bfloat16, enabled=amp_on):
                        hg, pg, _ = backbone(bt)
                    for sd, d_mod in decoders.items():
                        sc = d_mod.score_unique_prefix_bucket(hg, pg, is_terminal=is_terminal)
                        if is_terminal:
                            acc[sd]["terminal_log_ratios"].append(sc["terminal_log_ratios"].detach())
                        else:
                            acc[sd]["clock_vel"].append(sc["clock_vel"].detach())
                            acc[sd]["transient_log_rates"].append(sc["transient_log_rates"].detach())
                        del sc
                    del bt, hg, pg
            return {
                sd: {k: torch.cat(v, dim=0) for k, v in sub.items()}
                for sd, sub in acc.items()
            }
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if chunk <= 16:
                raise
            chunk = chunk // 2
            print(f"    [VRAM Fallback] Reduced backbone+decoder chunk size to {chunk} at ell={ell}", flush=True)


def compute_cross_replicate_latent_metrics(
    pred_pp: np.ndarray,
    rep1_pp: np.ndarray,
    rep2_pp: np.ndarray,
    bg_ids: np.ndarray | None = None,
) -> dict:
    """Depth-distribution-free cross-replicate latent MSE diagnostics:
      1. `raw`: `R_raw(m) = mean((m - T^(1))*(m - T^(2)))` (unbiased for fixed `m` under zero tube offsets);
      2. `within_column_centered`: `mean_c <H_c(m - T^(1)), H_c(m - T^(2))>` (exact additive-offset invariant!);
      3. `half_diff_offset_sensitivity`: sensitivity check shifting `T^(1), T^(2)` by `+/- 0.5 * mean(T^(1) - T^(2))`.
    Note: square-root (`pp`) and ratio (`1 - R/E`) quantities are plug-in summaries, not unbiased estimators.
    """
    m = np.asarray(pred_pp, dtype=np.float64)
    if not np.isfinite(m).all():
        raise FloatingPointError("Nonfinite model prediction passed to compute_cross_replicate_latent_metrics")
    t1 = np.asarray(rep1_pp, dtype=np.float64)
    t2 = np.asarray(rep2_pp, dtype=np.float64)
    ok = np.isfinite(t1) & np.isfinite(t2)
    if int(ok.sum()) == 0:
        return {"n_valid": 0, "raw": None, "within_column_centered": None, "half_diff_offset_sensitivity": None}

    def _core(mf: np.ndarray, a1: np.ndarray, a2: np.ndarray) -> dict:
        r_lat = float(np.mean((mf - a1) * (mf - a2)))
        e_sig0 = float(np.mean(a1 * a2))
        gain0 = float(np.mean(mf * (a1 + a2) - mf * mf))
        a1c = a1 - float(np.mean(a1))
        a2c = a2 - float(np.mean(a2))
        e_var = float(np.mean(a1c * a2c))
        return {
            "n_valid": int(len(mf)),
            "latent_mse_pp2": r_lat,
            "signed_sqrt_latent_mse_pp": math.copysign(math.sqrt(abs(r_lat)), r_lat),
            "clipped_sqrt_latent_mse_pp": math.sqrt(max(0.0, r_lat)),
            "signal_ms_zero_pp2": e_sig0,
            "signal_rms_zero_plugin_pp": math.sqrt(max(0.0, e_sig0)),
            "signal_var_pp2": e_var,
            "signal_std_plugin_pp": math.sqrt(max(0.0, e_var)),
            "signal_gain_over_zero_pp2": gain0,
            "plugin_r2_vs_zero": (gain0 / e_sig0) if e_sig0 > 1e-9 else None,
            "plugin_r2_vs_global_mean": (1.0 - r_lat / e_var) if e_var > 1e-9 else None,
        }

    raw_res = _core(m[ok], t1[ok], t2[ok])

    flat_cols = 1 if m.ndim == 1 else int(np.prod(m.shape[1:]))
    m2 = m.reshape(m.shape[0], flat_cols)
    x1 = t1.reshape(t1.shape[0], flat_cols)
    x2 = t2.reshape(t2.shape[0], flat_cols)
    ok2 = ok.reshape(ok.shape[0], flat_cols)

    # Exact columnwise additive-offset-invariant centered latent risk: <H_c(m - x1), H_c(m - x2)>
    mc_list, x1c_list, x2c_list = [], [], []
    x1_hd = x1.copy()
    x2_hd = x2.copy()
    within_prod_by_bg = np.zeros(m2.shape[0], dtype=np.float64)
    within_sig_by_bg = np.zeros(m2.shape[0], dtype=np.float64)

    for c in range(flat_cols):
        mc = ok2[:, c]
        if int(mc.sum()) >= 2:
            m_sub = m2[mc, c] - float(np.mean(m2[mc, c]))
            a1_sub = x1[mc, c] - float(np.mean(x1[mc, c]))
            a2_sub = x2[mc, c] - float(np.mean(x2[mc, c]))
            mc_list.append(m_sub)
            x1c_list.append(a1_sub)
            x2c_list.append(a2_sub)
            within_prod_by_bg[mc] += (m_sub - a1_sub) * (m_sub - a2_sub)
            within_sig_by_bg[mc] += a1_sub * a2_sub
            hd = 0.5 * float(np.mean(x1[mc, c] - x2[mc, c]))
            x1_hd[mc, c] -= hd
            x2_hd[mc, c] += hd

    within_res = _core(np.concatenate(mc_list), np.concatenate(x1c_list), np.concatenate(x2c_list)) if mc_list else None
    hd_res = _core(m2[ok2], x1_hd[ok2], x2_hd[ok2])

    if bg_ids is not None and len(bg_ids) == m2.shape[0]:
        raw_prod_bg = np.where(ok2, (m2 - x1) * (m2 - x2), 0.0).sum(axis=1)
        raw_sig_bg = np.where(ok2, x1 * x2, 0.0).sum(axis=1)
        cnt_bg = ok2.sum(axis=1).astype(np.float64)
        raw_res["gain_over_zero_pp2_ci95"] = crossed_block_mean_ci(
            (raw_sig_bg - raw_prod_bg) / np.maximum(cnt_bg, 1.0), bg_ids, weights_by_bg=cnt_bg
        )
        if within_res is not None:
            within_res["within_col_gain_pp2_ci95"] = crossed_block_mean_ci(
                (within_sig_by_bg - within_prod_by_bg) / np.maximum(cnt_bg, 1.0), bg_ids, weights_by_bg=cnt_bg
            )

    return {
        "raw": raw_res,
        "within_column_centered_offset_invariant": within_res,
        "half_diff_offset_sensitivity": hd_res,
    }


def _load_stage2_model_labels() -> dict[str, str]:
    """Resolve `p_finalist_*` and `K3_rev` labels from `results/stage2_dev_results.json` metadata when present."""
    s2_json = RES_DIR / "stage2_dev_results.json"
    fin_lbl = "Finalist_LoRA_B8"
    if s2_json.exists():
        meta = json.loads(s2_json.read_text())
        sel = meta.get("S2_5_peft_and_data_augmentation", {}).get("selected_finalist_arm", "A1")
        fin_lbl = f"Finalist_{sel}_LoRA_K3_B8"
    return {
        "finalist_single": f"{fin_lbl}_Single",
        "finalist_5seed": f"{fin_lbl}_5SeedEns",
    }


# ==============================================================================
# MODULE 0: Wave 1 Exact Arm-Resolved Re-Audit + Cross-Replicate Latent Risk
# ==============================================================================
def run_module0_wave1_reaudit() -> dict:
    print("[Wave2-M0] Running exact arm-resolved S3B F->L->I re-audit & cross-replicate latent risk...", flush=True)
    t0 = time.time()
    with np.load(PROC_DIR / "tec_u015_u016_dev_sealed.npz") as sz:
        outer_m = sz["outer_test_mask"].astype(bool)
        assert np.all(sz["u015_100_0_rep1_bound"][outer_m] == -1), "Outer seal check failed on u015"
        tr_m = sz["inner_train_mask"].astype(bool)
        iv_m = sz["inner_val_mask"].astype(bool)
        bg_all = sz["bg15_id"].astype(np.int64)
        it_bg = np.unique(bg_all[tr_m])
        bg_iv = bg_all[iv_m].reshape(-1, 16)[:, 0]

        def _f1(mask: np.ndarray, k: str) -> np.ndarray:
            b = sz[f"{k}_bound"][mask].astype(np.float64)
            u = sz[f"{k}_unbound"][mask].astype(np.float64)
            return np.where(b + u >= 1.0, b / np.maximum(b + u, 1.0), np.nan)

        def _f2(mask: np.ndarray, k1: str, k2: str) -> np.ndarray:
            return empirical_frac_from_2reps_compact(
                sz[f"{k1}_bound"][mask], sz[f"{k1}_unbound"][mask],
                sz[f"{k2}_bound"][mask], sz[f"{k2}_unbound"][mask],
            )

        y15_tr = np.stack([_f2(tr_m, "u015_100_0_rep1", "u015_100_0_rep2"), _f2(tr_m, "u015_100_1_rep1", "u015_100_1_rep2")], axis=1).reshape(-1, 16, 2)
        y16_tr = np.stack([_f2(tr_m, "u016_100_0_rep1", "u016_100_0_rep2"), _f2(tr_m, "u016_100_1_rep1", "u016_100_1_rep2")], axis=1).reshape(-1, 16, 2)
        s15_tr = y15_tr[:, :, 1] - y15_tr[:, :, 0]
        s16_tr = y16_tr[:, :, 1] - y16_tr[:, :, 0]
        L15_tr_all = s15_tr[:, NON_NAT_IDX] - s15_tr[:, [NATIVE_LOOP_IDX]]
        L16_tr_all = s16_tr[:, NON_NAT_IDX] - s16_tr[:, [NATIVE_LOOP_IDX]]
        I_tr_all = L16_tr_all - L15_tr_all

        obs15_iv = np.stack([_f2(iv_m, "u015_100_0_rep1", "u015_100_0_rep2"), _f2(iv_m, "u015_100_1_rep1", "u015_100_1_rep2")], axis=1)
        obs16_iv = np.stack([_f2(iv_m, "u016_100_0_rep1", "u016_100_0_rep2"), _f2(iv_m, "u016_100_1_rep1", "u016_100_1_rep2")], axis=1)
        r1_15 = np.stack([_f1(iv_m, "u015_100_0_rep1"), _f1(iv_m, "u015_100_1_rep1")], axis=1).reshape(-1, 16, 2)
        r2_15 = np.stack([_f1(iv_m, "u015_100_0_rep2"), _f1(iv_m, "u015_100_1_rep2")], axis=1).reshape(-1, 16, 2)
        r1_16 = np.stack([_f1(iv_m, "u016_100_0_rep1"), _f1(iv_m, "u016_100_1_rep1")], axis=1).reshape(-1, 16, 2)
        r2_16 = np.stack([_f1(iv_m, "u016_100_0_rep2"), _f1(iv_m, "u016_100_1_rep2")], axis=1).reshape(-1, 16, 2)

    tm_L15_full = np.nanmean(L15_tr_all, axis=0)
    tm_L16_full = np.nanmean(L16_tr_all, axis=0)
    tm_I_full = np.nanmean(I_tr_all, axis=0)

    assert len(it_bg) == 16384
    it_bg_to_pos = {int(bg): idx for idx, bg in enumerate(it_bg.tolist())}
    bg_order = np.random.default_rng(777).permutation(it_bg)

    L15_r1 = (r1_15[:, :, 1] - r1_15[:, :, 0])[:, NON_NAT_IDX] - (r1_15[:, :, 1] - r1_15[:, :, 0])[:, [NATIVE_LOOP_IDX]]
    L15_r2 = (r2_15[:, :, 1] - r2_15[:, :, 0])[:, NON_NAT_IDX] - (r2_15[:, :, 1] - r2_15[:, :, 0])[:, [NATIVE_LOOP_IDX]]
    L16_r1 = (r1_16[:, :, 1] - r1_16[:, :, 0])[:, NON_NAT_IDX] - (r1_16[:, :, 1] - r1_16[:, :, 0])[:, [NATIVE_LOOP_IDX]]
    L16_r2 = (r2_16[:, :, 1] - r2_16[:, :, 0])[:, NON_NAT_IDX] - (r2_16[:, :, 1] - r2_16[:, :, 0])[:, [NATIVE_LOOP_IDX]]
    Lb_r1_full = np.concatenate([L15_r1, L16_r1], axis=1) * 100.0
    Lb_r2_full = np.concatenate([L15_r2, L16_r2], axis=1) * 100.0
    I_r1_full = (L16_r1 - L15_r1) * 100.0
    I_r2_full = (L16_r2 - L15_r2) * 100.0
    F_r1_full = np.concatenate([r1_15[:, NON_NAT_IDX, :], r1_16[:, NON_NAT_IDX, :]], axis=1) * 100.0
    F_r2_full = np.concatenate([r2_15[:, NON_NAT_IDX, :], r2_16[:, NON_NAT_IDX, :]], axis=1) * 100.0

    def _latent_bundle(p15: np.ndarray, p16: np.ndarray, f_r1: np.ndarray, f_r2: np.ndarray, lb_r1: np.ndarray, lb_r2: np.ndarray, i_r1: np.ndarray, i_r2: np.ndarray, bgs: np.ndarray) -> dict:
        p15_b = p15.reshape(-1, 16, 2)
        p16_b = p16.reshape(-1, 16, 2)
        f_m = np.concatenate([p15_b[:, NON_NAT_IDX, :], p16_b[:, NON_NAT_IDX, :]], axis=1) * 100.0
        s15_m = p15_b[:, :, 1] - p15_b[:, :, 0]
        s16_m = p16_b[:, :, 1] - p16_b[:, :, 0]
        l15_m = s15_m[:, NON_NAT_IDX] - s15_m[:, [NATIVE_LOOP_IDX]]
        l16_m = s16_m[:, NON_NAT_IDX] - s16_m[:, [NATIVE_LOOP_IDX]]
        lb_m = np.concatenate([l15_m, l16_m], axis=1) * 100.0
        i_m = (l16_m - l15_m) * 100.0
        return {
            "Level1_F_nonnative": compute_cross_replicate_latent_metrics(f_m, f_r1, f_r2, bgs),
            "Level2_L_combined": compute_cross_replicate_latent_metrics(lb_m, lb_r1, lb_r2, bgs),
            "Level3_I_epistasis": compute_cross_replicate_latent_metrics(i_m, i_r1, i_r2, bgs),
        }

    part_dir = RES_DIR / "s3b_partial"
    s3b_panel32k_exact = {}
    s3b_full262k_exact = {}
    m1024 = None
    ref_bgs_1024 = None

    for b in [2048, 8192, 24576, 98304, 262144, 524288]:
        sel_bgs = bg_order[: b // 32]
        sel_idx = np.array([it_bg_to_pos[int(x)] for x in sel_bgs], dtype=np.int64)
        tm_L15_b = np.nanmean(L15_tr_all[sel_idx], axis=0)
        tm_L16_b = np.nanmean(L16_tr_all[sel_idx], axis=0)
        tm_I_b = np.nanmean(I_tr_all[sel_idx], axis=0)

        s3b_panel32k_exact[str(b)] = {"n_train_backgrounds": int(len(sel_idx))}
        loaded_arms_panel = {}
        for arm in ("frozen", "lora"):
            arm_meta_p = part_dir / f"arm_{arm}_budget_{b}_uniform_paired_frozen_lora_v4_{S3B_ARCH_SIG}.json"
            panel_npz_p = part_dir / f"budget_{b}_uniform_paired_frozen_lora_v4_{arm}_{S3B_ARCH_SIG}_panel32k_preds.npz"
            if arm_meta_p.exists() and panel_npz_p.exists():
                with np.load(panel_npz_p) as zp:
                    bgs_1024 = zp["eval_bgs_1024"].astype(np.int64)
                    y15_p, y16_p = zp["u015_obs_panel"], zp["u016_obs_panel"]
                    p15_p, p16_p = zp["u015_pred_panel"], zp["u016_pred_panel"]
                if m1024 is None:
                    bset = set(bgs_1024.tolist())
                    m1024 = np.array([int(x) in bset for x in bg_iv], dtype=bool)
                    ref_bgs_1024 = bgs_1024.copy()
                assert m1024 is not None and ref_bgs_1024 is not None
                assert np.array_equal(bg_iv[m1024], bgs_1024) and np.array_equal(ref_bgs_1024, bgs_1024)
                loaded_arms_panel[arm] = (p15_p, p16_p, y15_p, y16_p, bgs_1024)

                h_matched = evaluate_three_level_hierarchy(p15_p, p16_p, y15_p, y16_p, bgs_1024, tm_L15_b, tm_L16_b, tm_I_b)
                h_full16k = evaluate_three_level_hierarchy(p15_p, p16_p, y15_p, y16_p, bgs_1024, tm_L15_full, tm_L16_full, tm_I_full)
                lat_b = _latent_bundle(
                    p15_p, p16_p,
                    F_r1_full[m1024], F_r2_full[m1024],
                    Lb_r1_full[m1024], Lb_r2_full[m1024],
                    I_r1_full[m1024], I_r2_full[m1024],
                    bgs_1024,
                )
                s3b_panel32k_exact[str(b)][arm] = {
                    "source_file": panel_npz_p.name,
                    "hierarchy_vs_matched_budget_loop_mean": h_matched,
                    "hierarchy_vs_full16k_loop_mean": {
                        "Level2_per_loop_train_mean_baseline": h_full16k["Level2_WithinBackground_LoopPerturbation_L"]["combined_per_loop_train_mean_baseline"],
                        "Level3_per_loop_train_mean_baseline": h_full16k["Level3_DeletionByLoop_Epistasis_I"]["per_loop_train_mean_baseline"],
                    },
                    "cross_replicate_latent_risk": lat_b,
                }

            full_npz_p = part_dir / f"budget_{b}_uniform_paired_frozen_lora_v4_{arm}_{S3B_ARCH_SIG}_full262k_preds.npz"
            if arm_meta_p.exists() and full_npz_p.exists():
                with np.load(full_npz_p) as zf:
                    p15_f, p16_f = zf["u015_pred_full"], zf["u016_pred_full"]
                s3b_full262k_exact[f"{b}_{arm}"] = {
                    "source_file": full_npz_p.name,
                    "hierarchy_vs_matched_budget_loop_mean": evaluate_three_level_hierarchy(
                        p15_f, p16_f, obs15_iv, obs16_iv, bg_iv, tm_L15_b, tm_L16_b, tm_I_b
                    ),
                    "cross_replicate_latent_risk": _latent_bundle(
                        p15_f, p16_f, F_r1_full, F_r2_full, Lb_r1_full, Lb_r2_full, I_r1_full, I_r2_full, bg_iv
                    ),
                }

        if "frozen" in loaded_arms_panel and "lora" in loaded_arms_panel:
            pf15, pf16, y15_f, y16_f, bgs_f = loaded_arms_panel["frozen"]
            pl15, pl16, y15_l, y16_l, bgs_l = loaded_arms_panel["lora"]
            assert np.array_equal(bgs_f, bgs_l)
            assert np.allclose(y15_f, y15_l, equal_nan=True) and np.allclose(y16_f, y16_l, equal_nan=True)
            assert not np.allclose(pf15, pl15), f"Frozen and LoRA panel predictions unexpectedly identical at budget={b}!"

            def _extract_F_L_I(p15: np.ndarray, p16: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                b15 = p15.reshape(-1, 16, 2)
                b16 = p16.reshape(-1, 16, 2)
                f_nn = np.concatenate([b15[:, NON_NAT_IDX, :], b16[:, NON_NAT_IDX, :]], axis=1).reshape(-1, 60)
                s15 = b15[:, :, 1] - b15[:, :, 0]
                s16 = b16[:, :, 1] - b16[:, :, 0]
                l15 = s15[:, NON_NAT_IDX] - s15[:, [NATIVE_LOOP_IDX]]
                l16 = s16[:, NON_NAT_IDX] - s16[:, [NATIVE_LOOP_IDX]]
                return f_nn, np.concatenate([l15, l16], axis=1), (l16 - l15)

            F_f, Lb_f, I_f = _extract_F_L_I(pf15, pf16)
            F_l, Lb_l, I_l = _extract_F_L_I(pl15, pl16)
            F_y, Lb_y, I_y = _extract_F_L_I(y15_f, y16_f)
            ok_f = np.isfinite(F_y)
            ok_lb = np.isfinite(Lb_y)
            ok_i = np.isfinite(I_y)
            s3b_panel32k_exact[str(b)]["paired_frozen_minus_lora_gain_ci95"] = {
                "Level1_F_nonnative": crossed_block_paired_gain_ci(
                    np.where(ok_f, (F_f - F_y) ** 2, 0.0).sum(axis=1),
                    np.where(ok_f, (F_l - F_y) ** 2, 0.0).sum(axis=1),
                    ok_f.sum(axis=1).astype(np.float64),
                    bgs_f,
                ),
                "Level2_L_combined": crossed_block_paired_gain_ci(
                    np.where(ok_lb, (Lb_f - Lb_y) ** 2, 0.0).sum(axis=1),
                    np.where(ok_lb, (Lb_l - Lb_y) ** 2, 0.0).sum(axis=1),
                    ok_lb.sum(axis=1).astype(np.float64),
                    bgs_f,
                ),
                "Level3_I_epistasis": crossed_block_paired_gain_ci(
                    np.where(ok_i, (I_f - I_y) ** 2, 0.0).sum(axis=1),
                    np.where(ok_i, (I_l - I_y) ** 2, 0.0).sum(axis=1),
                    ok_i.sum(axis=1).astype(np.float64),
                    bgs_f,
                ),
            }

    w1_p = RES_DIR / "stage3_posthoc_e1_e2_diagnostics.json"
    inherited_zeroshot = None
    if w1_p.exists():
        w1 = json.loads(w1_p.read_text())
        inherited_zeroshot = w1.get("E2_ThreeLevel_Perturbation_Hierarchy_F_L_I", {}).get("zeroshot_full_inner_val_hierarchy")

    print(f"[Wave2-M0 DONE] Completed in {time.time() - t0:.1f}s", flush=True)
    return {
        "elapsed_sec": round(time.time() - t0, 2),
        "exploratory_governance_note": "Development-set evaluation on inner_val; models selected via inner_val carry standard development selection optimism.",
        "zeroshot_full_inner_val_hierarchy_from_wave1": inherited_zeroshot,
        "s3b_panel32k_arm_resolved_hierarchy_and_latent_risk": s3b_panel32k_exact,
        "s3b_full262k_arm_resolved_hierarchy_and_latent_risk": s3b_full262k_exact,
    }


# ==============================================================================
# Shared Rank-1 Cauchy-Binet + Eckart-Young + Opposite-Logit-Offset Analysis
# ==============================================================================
def estimate_tube_pair_logit_offset_eta(
    s_tr_r1: np.ndarray,
    s_tr_r2: np.ndarray,
    f_tr_r1: np.ndarray,
    f_tr_r2: np.ndarray,
) -> float:
    """Estimate `eta_hat = 0.5 * log(C_01^train / C_10^train)` strictly on `inner_train`."""
    ok = np.isfinite(s_tr_r1) & np.isfinite(s_tr_r2) & np.isfinite(f_tr_r1) & np.isfinite(f_tr_r2)
    assert int(ok.sum()) >= 100, "Insufficient inner_train support for tube logit-offset calibration"
    m1_0 = s_tr_r1[ok] * (1.0 - f_tr_r1[ok])
    m1_1 = f_tr_r1[ok] * (1.0 - s_tr_r1[ok])
    m2_0 = s_tr_r2[ok] * (1.0 - f_tr_r2[ok])
    m2_1 = f_tr_r2[ok] * (1.0 - s_tr_r2[ok])
    c01 = float(np.mean(m1_0 * m2_1))
    c10 = float(np.mean(m1_1 * m2_0))
    assert c01 > 1e-12 and c10 > 1e-12
    return 0.5 * math.log(c01 / c10)


def analyze_rank1_common_odds_pair(
    s_r1: np.ndarray,
    s_r2: np.ndarray,
    f_r1: np.ndarray,
    f_r2: np.ndarray,
    bgs: np.ndarray,
    eta_train: float,
    include_lifted4_translation_control: bool = True,
) -> dict:
    """Unsymmetrized Cauchy-Binet determinant `det(C)`, raw & `inner_train`-calibrated symmetric `lambda_min`,
    finite-sample one-sided 95% certificate `Lambda_lo`, calibration-free positive-shift witness `C_00 - C_11`,
    and translation-invariant 4-column lifted determinant `det(W_1^T W_2 / n)`.
    """
    ok = np.isfinite(s_r1) & np.isfinite(s_r2) & np.isfinite(f_r1) & np.isfinite(f_r2)
    s1, s2 = s_r1[ok], s_r2[ok]
    f1, f2 = f_r1[ok], f_r2[ok]
    bgv = bgs[ok]
    n_g = len(s1)
    assert n_g >= 20, f"Insufficient valid pairs n_g={n_g}"

    m_a = np.stack([s1 * (1.0 - f1), f1 * (1.0 - s1)], axis=1)
    m_b = np.stack([s2 * (1.0 - f2), f2 * (1.0 - s2)], axis=1)

    cross = (m_a.T @ m_b) / float(n_g)
    g_sym = 0.5 * (cross + cross.T)
    det_cb = float(cross[0, 0] * cross[1, 1] - cross[0, 1] * cross[1, 0])
    det_sym = float(np.linalg.det(g_sym))
    sym_pen = 0.25 * float((cross[0, 1] - cross[1, 0]) ** 2)

    eig_raw = np.linalg.eigvalsh(g_sym)
    lmin_raw = float(eig_raw[0])
    lmax_raw = float(eig_raw[1])
    hoeff_pen_95 = 1.5 * math.sqrt(math.log(20.0) / (2.0 * float(n_g)))
    lmin_lo_cert = lmin_raw - hoeff_pen_95

    # Independently inner_train-calibrated off-diagonal G_tilde_01 = 0.5 * (e^{-eta} C_01 + e^{eta} C_10)
    g01_cal = 0.5 * (math.exp(-eta_train) * float(cross[0, 1]) + math.exp(eta_train) * float(cross[1, 0]))
    g_cal = np.array([[float(cross[0, 0]), g01_cal], [g01_cal, float(cross[1, 1])]], dtype=np.float64)
    lmin_cal = float(np.linalg.eigvalsh(g_cal)[0])

    # Calibration-free opposite-logit-offset positive-shift witness T = C_00 - C_11 (and negative-shift C_11 - C_00)
    t_pos = float(cross[0, 0] - cross[1, 1])
    t_hoeff_95 = math.sqrt(2.0 * math.log(20.0) / float(n_g))
    t_pos_lo = t_pos - t_hoeff_95
    t_neg = -t_pos
    t_neg_lo = t_neg - t_hoeff_95

    # Crossed-block bootstrap for unsymmetrized det(C), raw Eckart-Young, calibrated Eckart-Young, and witness T
    ua, ia = np.unique(bgv // 64, return_inverse=True)
    ub, ib = np.unique(bgv % 64, return_inverse=True)
    rng = np.random.default_rng(202633)
    p00 = m_a[:, 0] * m_b[:, 0]
    p11 = m_a[:, 1] * m_b[:, 1]
    p01 = m_a[:, 0] * m_b[:, 1]
    p10 = m_a[:, 1] * m_b[:, 0]

    det_cb_b = np.empty(5000, dtype=np.float64)
    ey_raw_b = np.empty(5000, dtype=np.float64)
    ey_cal_b = np.empty(5000, dtype=np.float64)
    t_pos_b = np.empty(5000, dtype=np.float64)
    for st in range(0, 5000, 500):
        w = rng.exponential(1.0, size=(500, len(ua)))[:, ia] * rng.exponential(1.0, size=(500, len(ub)))[:, ib]
        wn = w / np.sum(w, axis=1, keepdims=True)
        g00 = wn @ p00
        g11 = wn @ p11
        g01 = wn @ p01
        g10 = wn @ p10
        det_cb_b[st : st + 500] = g00 * g11 - g01 * g10
        off_s = 0.5 * (g01 + g10)
        off_c = 0.5 * (math.exp(-eta_train) * g01 + math.exp(eta_train) * g10)
        tr = g00 + g11
        lmin_s = 0.5 * (tr - np.sqrt(np.maximum(0.0, (g00 - g11) ** 2 + 4.0 * off_s * off_s)))
        lmin_c = 0.5 * (tr - np.sqrt(np.maximum(0.0, (g00 - g11) ** 2 + 4.0 * off_c * off_c)))
        ey_raw_b[st : st + 500] = 50.0 * np.sqrt(np.maximum(0.0, lmin_s))
        ey_cal_b[st : st + 500] = 50.0 * np.sqrt(np.maximum(0.0, lmin_c))
        t_pos_b[st : st + 500] = g00 - g11

    out = {
        "n_valid": int(n_g),
        "unsym_cross_gram_2x2": cross.tolist(),
        "unsym_cauchy_binet_det": det_cb,
        "unsym_cauchy_binet_det_ci95": [float(np.percentile(det_cb_b, 2.5)), float(np.percentile(det_cb_b, 97.5))],
        "sym_det": det_sym,
        "symmetrization_penalty_0p25_diff2": sym_pen,
        "sym_eigenvalues_raw": [lmin_raw, lmax_raw],
        "eckart_young_two_endpoint_prob_rmse_lb_raw_plugin_pp": 50.0 * math.sqrt(max(0.0, lmin_raw)),
        "eckart_young_lb_raw_ci95_pp": [float(np.percentile(ey_raw_b, 2.5)), float(np.percentile(ey_raw_b, 97.5))],
        "finite_sample_one_sided95_lambda_min_lo": lmin_lo_cert,
        "finite_sample_one_sided95_certified_rmse_lb_pp": 50.0 * math.sqrt(max(0.0, lmin_lo_cert)),
        "inner_train_estimated_eta_logit_offset": eta_train,
        "offset_calibrated_lambda_min": lmin_cal,
        "offset_calibrated_eckart_young_rmse_lb_pp": 50.0 * math.sqrt(max(0.0, lmin_cal)),
        "offset_calibrated_eckart_young_lb_ci95_pp": [float(np.percentile(ey_cal_b, 2.5)), float(np.percentile(ey_cal_b, 97.5))],
        "calibration_free_positive_shift_witness_C00_minus_C11": {
            "T_pos": t_pos,
            "T_pos_ci95": [float(np.percentile(t_pos_b, 2.5)), float(np.percentile(t_pos_b, 97.5))],
            "plugin_two_endpoint_rmse_lb_50Tpos_pp": 50.0 * max(0.0, t_pos),
            "one_sided95_certified_two_endpoint_rmse_lb_pp": 50.0 * max(0.0, t_pos_lo),
            "reverse_direction_plugin_lb_50Tneg_pp": 50.0 * max(0.0, t_neg),
            "reverse_direction_one_sided95_certified_lb_pp": 50.0 * max(0.0, t_neg_lo),
        },
    }

    if include_lifted4_translation_control and n_g >= 8:
        W1 = np.stack([np.ones(n_g), f1, s1, f1 * s1], axis=1)
        W2 = np.stack([np.ones(n_g), f2, s2, f2 * s2], axis=1)
        G4 = (W1.T @ W2) / float(n_g)
        out["translation_invariant_4col_lifted_det_W1T_W2"] = float(np.linalg.det(G4))

    return out


# ==============================================================================
# MODULE 1: Model-Free Escape-Only Jensen & K=2 Cauchy-Binet Impossibility Tests
# ==============================================================================
def run_module1_clock_restrictions() -> dict:
    print("[Wave2-M1] Running model-free Escape-Only Jensen & K=2 Cauchy-Binet impossibility bounds...", flush=True)
    t0 = time.time()
    s2_npz_p = RES_DIR / "stage2_val_predictions.npz"
    if not s2_npz_p.exists():
        raise FileNotFoundError(f"Required Stage S2 prediction archive missing: {s2_npz_p}")

    with np.load(PROC_DIR / "tec_u004_u019_dev_sealed.npz") as z:
        outer_m = z["outer_test_mask"].astype(bool)
        assert np.all(z["u004_500_0_rep1_bound"][outer_m] == -1), "Outer seal check failed on u004"
        tr_m = z["inner_train_mask"].astype(bool)
        iv_m = z["inner_val_mask"].astype(bool)
        bg_iv = np.flatnonzero(iv_m).astype(np.int64)

        def _f_mask(mask: np.ndarray, k: str) -> np.ndarray:
            b = z[f"{k}_bound"][mask].astype(np.float64)
            u = z[f"{k}_unbound"][mask].astype(np.float64)
            return np.where(b + u >= 1.0, b / np.maximum(b + u, 1.0), np.nan)

        f500_0_r1, f500_0_r2 = _f_mask(iv_m, "u004_500_0_rep1"), _f_mask(iv_m, "u004_500_0_rep2")
        f500_1_r1, f500_1_r2 = _f_mask(iv_m, "u004_500_1_rep1"), _f_mask(iv_m, "u004_500_1_rep2")
        f100_0_r1, f100_0_r2 = _f_mask(iv_m, "u004_100_0_rep1"), _f_mask(iv_m, "u004_100_0_rep2")
        f100_1_r1, f100_1_r2 = _f_mask(iv_m, "u004_100_1_rep1"), _f_mask(iv_m, "u004_100_1_rep2")

        eta_z0_tr = estimate_tube_pair_logit_offset_eta(
            _f_mask(tr_m, "u004_100_0_rep1"), _f_mask(tr_m, "u004_100_0_rep2"),
            _f_mask(tr_m, "u004_500_0_rep1"), _f_mask(tr_m, "u004_500_0_rep2"),
        )
        eta_z1_tr = estimate_tube_pair_logit_offset_eta(
            _f_mask(tr_m, "u004_100_1_rep1"), _f_mask(tr_m, "u004_100_1_rep2"),
            _f_mask(tr_m, "u004_500_1_rep1"), _f_mask(tr_m, "u004_500_1_rep2"),
        )

        def _haldane_logit_iv(k: str) -> np.ndarray:
            b = z[f"{k}_bound"][iv_m].astype(np.float64)
            u = z[f"{k}_unbound"][iv_m].astype(np.float64)
            ok_d = (b + u) >= 1.0
            p = np.where(ok_d, (b + 0.5) / np.maximum(b + u + 1.0, 1.0), np.nan)
            return np.where(ok_d, np.log(p / (1.0 - p)), np.nan)

        dy1 = _haldane_logit_iv("u004_100_0_rep1") - _haldane_logit_iv("u004_500_0_rep1")
        dy2 = _haldane_logit_iv("u004_100_0_rep2") - _haldane_logit_iv("u004_500_0_rep2")

    # 1. Universal Escape-Only Jensen Impossibility Audit (`gamma_esc >= 1 => F_100 <= F_500`; `gamma_esc <= 1 => F_100 >= F_500`)
    def _escape_only_violation_audit(
        s_r1: np.ndarray, s_r2: np.ndarray, f_r1: np.ndarray, f_r2: np.ndarray, eta_tr: float, label: str
    ) -> dict:
        d1 = (s_r1 - f_r1) * 100.0
        d2 = (s_r2 - f_r2) * 100.0
        ok = np.isfinite(d1) & np.isfinite(d2)
        d1v, d2v, bgv = d1[ok], d2[ok], bg_iv[ok]
        n = len(d1v)
        assert n >= 100

        def _directional_cs_bound(sign_mult: float) -> dict:
            # sign_mult = +1 tests violations of s <= f (i.e. gamma_esc >= 1); sign_mult = -1 tests violations of s >= f (gamma_esc <= 1)
            x1 = sign_mult * d1v
            x2 = sign_mult * d2v
            thresh_stats = {}
            for tau in [0.0, 2.0, 5.0, 10.0]:
                sel1 = x1 > tau
                sel2 = x2 > tau
                t12 = crossed_block_mean_ci(x2[sel1], bgv[sel1]) if int(sel1.sum()) >= 10 else {"n_bg": int(sel1.sum()), "estimate": None, "ci95_lo": None, "ci95_hi": None}
                t21 = crossed_block_mean_ci(x1[sel2], bgv[sel2]) if int(sel2.sum()) >= 10 else {"n_bg": int(sel2.sum()), "estimate": None, "ci95_lo": None, "ci95_hi": None}
                both_pos = (
                    t12["ci95_lo"] is not None and t21["ci95_lo"] is not None
                    and t12["ci95_lo"] > 0.0 and t21["ci95_lo"] > 0.0
                )
                thresh_stats[f"tau_{int(tau)}pp"] = {
                    "n_rep1_above_tau": int(sel1.sum()),
                    "frac_rep1_above_tau": float(np.mean(sel1)),
                    "frac_both_reps_above_tau": float(np.mean(sel1 & sel2)),
                    "out_of_replicate_mean_1to2_pp": t12,
                    "out_of_replicate_mean_2to1_pp": t21,
                    "intersection_union_both_directions_ci95_gt_0": bool(both_pos),
                }

            p1 = np.maximum(x1, 0.0)
            p2 = np.maximum(x2, 0.0)
            n1 = float(np.linalg.norm(p1))
            n2 = float(np.linalg.norm(p2))
            lb_12 = float(np.dot(p1, x2) / (n1 * math.sqrt(n))) if n1 > 1e-12 else 0.0
            lb_21 = float(np.dot(p2, x1) / (n2 * math.sqrt(n))) if n2 > 1e-12 else 0.0
            lb_sym = 0.5 * (lb_12 + lb_21)

            # Simultaneous one-sided 95% Hoeffding correction (alpha/2 = 0.025 per direction)
            hoeff_corr = 100.0 * math.sqrt(2.0 * math.log(40.0) / float(n))
            lb_12_lo = lb_12 - hoeff_corr
            lb_21_lo = lb_21 - hoeff_corr
            lb_min_dir_lo = min(lb_12_lo, lb_21_lo)  # Intersection-union robust to opposite logit offsets!

            ua, ia = np.unique(bgv // 64, return_inverse=True)
            ub, ib = np.unique(bgv % 64, return_inverse=True)
            rng = np.random.default_rng(202631 if sign_mult > 0 else 202632)
            boots_sym = np.empty(5000, dtype=np.float64)
            boots_min = np.empty(5000, dtype=np.float64)
            for st in range(0, 5000, 500):
                w = rng.exponential(1.0, size=(500, len(ua)))[:, ia] * rng.exponential(1.0, size=(500, len(ub)))[:, ib]
                wn = w / np.sum(w, axis=1, keepdims=True)
                b12 = (wn @ (p1 * x2)) / np.sqrt(np.maximum(1e-24, wn @ (p1 * p1)))
                b21 = (wn @ (p2 * x1)) / np.sqrt(np.maximum(1e-24, wn @ (p2 * p2)))
                boots_sym[st : st + 500] = 0.5 * (b12 + b21)
                boots_min[st : st + 500] = np.minimum(b12, b21)

            return {
                "threshold_split_sample_tests": thresh_stats,
                "shift_rmse_lb_1to2_pp": lb_12,
                "shift_rmse_lb_2to1_pp": lb_21,
                "shift_rmse_lb_sym_pp": lb_sym,
                "shift_rmse_lb_sym_ci95_pp": [float(np.percentile(boots_sym, 2.5)), float(np.percentile(boots_sym, 97.5))],
                "intersection_union_min_dir_shift_lb_pp": min(lb_12, lb_21),
                "intersection_union_min_dir_shift_lb_ci95_pp": [float(np.percentile(boots_min, 2.5)), float(np.percentile(boots_min, 97.5))],
                # Pooled two-endpoint RMSE = sqrt((||e_s||^2 + ||e_f||^2)/(2n)) >= ||e_s - e_f|| / (2*sqrt(n)) = L_shift / 2!
                "pooled_two_endpoint_prob_rmse_lb_sym_pp": 0.5 * lb_sym,
                "pooled_two_endpoint_prob_rmse_lb_sym_ci95_pp": [
                    0.5 * float(np.percentile(boots_sym, 2.5)),
                    0.5 * float(np.percentile(boots_sym, 97.5)),
                ],
                "hoeffding_one_sided95_intersection_union_endpoint_rmse_lb_pp": 0.5 * max(0.0, lb_min_dir_lo),
            }

        rank_witness = analyze_rank1_common_odds_pair(s_r1, s_r2, f_r1, f_r2, bg_iv, eta_tr)
        pos_dir = _directional_cs_bound(+1.0)
        neg_dir = _directional_cs_bound(-1.0)
        return {
            "condition": label,
            "n_valid_genotypes": int(n),
            "physical_slow_escape_gamma_ge_1_falsification_F100_gt_F500": pos_dir,
            "reverse_fast_escape_gamma_le_1_falsification_F100_lt_F500": neg_dir,
            "unrestricted_any_gamma_esc_min_of_two_directions_endpoint_rmse_lb_pp": min(
                pos_dir["pooled_two_endpoint_prob_rmse_lb_sym_pp"],
                neg_dir["pooled_two_endpoint_prob_rmse_lb_sym_pp"],
            ),
            "calibration_free_opposite_logit_offset_witness": rank_witness["calibration_free_positive_shift_witness_C00_minus_C11"],
        }

    jensen_z1 = _escape_only_violation_audit(f100_1_r1, f100_1_r2, f500_1_r1, f500_1_r2, eta_z1_tr, "z=1mM_holo_100_minus_500")
    jensen_z0 = _escape_only_violation_audit(f100_0_r1, f100_0_r2, f500_0_r1, f500_0_r2, eta_z0_tr, "z=0mM_apo_100_minus_500")

    # 2. Unsymmetrized Cauchy-Binet & Eckart-Young Rank-1 Test at z = 0 (`K=2` & Common-Odds Basal Shift)
    k2_rank1_audit = analyze_rank1_common_odds_pair(f100_0_r1, f100_0_r2, f500_0_r1, f500_0_r2, bg_iv, eta_z0_tr)

    # 3. Stage S2 Architecture Ladder Basal Clock Shift Recovery (Probability-Space Odds Residual + Smoothed-Logit Proxy)
    ok_p = np.isfinite(f500_0_r1) & np.isfinite(f500_0_r2) & np.isfinite(f100_0_r1) & np.isfinite(f100_0_r2)
    x1_r1, x2_r1 = f100_0_r1[ok_p] * (1.0 - f500_0_r1[ok_p]), f500_0_r1[ok_p] * (1.0 - f100_0_r1[ok_p])
    x1_r2, x2_r2 = f100_0_r2[ok_p] * (1.0 - f500_0_r2[ok_p]), f500_0_r2[ok_p] * (1.0 - f100_0_r2[ok_p])

    ok_d = np.isfinite(dy1) & np.isfinite(dy2)
    dy1_c = dy1[ok_d] - float(np.mean(dy1[ok_d]))
    dy2_c = dy2[ok_d] - float(np.mean(dy2[ok_d]))
    smoothed_logit_cross_var = float(np.mean(dy1_c * dy2_c))
    dy_bar_c = 0.5 * (dy1_c + dy2_c)

    lbl_meta = _load_stage2_model_labels()
    model_basal_recovery = {}
    with np.load(s2_npz_p) as s2z:
        iv_s2 = s2z["inner_val_mask"].astype(bool)
        assert np.array_equal(s2z["dev_bg_id"][iv_s2].astype(np.int64), bg_iv), "Stage S2 inner_val bg_id mismatch!"
        obs_iv = s2z["obs_dev7"][iv_s2]
        model_keys = [
            ("Rung0_Pure", "p_rung0_pure_inner"),
            ("Rung0_NTPShift", "p_rung0_inner"),
            ("K2_irr_B16", "p_k2_irr_inner"),
            ("K2_rev_B16", "p_k2_rev_inner"),
            ("K3_rev_Frozen_B16", "p_k3_rev_inner"),
            ("K3_FixedOp_Integrated_B16", "p_fixedop_k3_integrated"),
            ("K3_FixedOp_Reversed_B16", "p_fixedop_k3_reversed"),
            ("K4_dir_Frozen_B16", "p_k4_gen_inner"),
            ("B0_1D_Only_K3", "p_b0_inner"),
            ("B8_Frozen_K3", "p_b8_inner"),
            (lbl_meta["finalist_single"], "p_finalist_single_inner"),
            (lbl_meta["finalist_5seed"], "p_finalist_5seed_ens_inner"),
            ("FM_BlackBox_Frozen", "p_fm_blackbox_inner"),
            ("MLP15_BlackBox", "p_mlp15_inner"),
        ]
        for lbl, mk in model_keys:
            if mk not in s2z:
                continue
            p_raw = np.asarray(s2z[mk], dtype=np.float64)
            assert p_raw.shape == (iv_s2.size, 7), f"Unexpected shape {p_raw.shape} for {mk}"
            pm = p_raw[iv_s2]
            if not np.isfinite(pm).all() or ((pm < 0.0) | (pm > 1.0)).any():
                raise ValueError(f"Invalid probability values in {mk}")

            f_m = np.clip(pm[:, 0], 1e-12, 1.0 - 1e-12)
            s_m = np.clip(pm[:, 5], 1e-12, 1.0 - 1e-12)
            dm = np.log(s_m / (1.0 - s_m)) - np.log(f_m / (1.0 - f_m))

            # Probability-space cross-replicate odds residual r_i^(j) = (x_{i1}^(j) - kappa_i x_{i2}^(j)) / sqrt(1 + kappa_i^2)
            kap = np.exp(np.clip(dm[ok_p], -20.0, 20.0))
            denom_k = np.sqrt(1.0 + kap * kap)
            res_r1 = (x1_r1 - kap * x2_r1) / denom_k
            res_r2 = (x1_r2 - kap * x2_r2) / denom_k
            prob_odds_cross_mse = float(np.mean(res_r1 * res_r2))

            # Replicate-crossed Haldane smoothed-logit recovery proxy
            dm_c = dm[ok_d] - float(np.mean(dm[ok_d]))
            var_m = float(np.mean(dm_c * dm_c))
            cov_m = float(np.mean(dm_c * dy_bar_c))
            gm = 2.0 * cov_m - var_m

            ok_p0 = np.isfinite(obs_iv[:, 0]) & np.isfinite(obs_iv[:, 5])
            rmse_z0_pair = 100.0 * math.sqrt(
                0.5 * float(np.mean((pm[ok_p0, 0] - obs_iv[ok_p0, 0]) ** 2 + (pm[ok_p0, 5] - obs_iv[ok_p0, 5]) ** 2))
            )
            model_basal_recovery[lbl] = {
                "prob_space_odds_residual_cross_ms": prob_odds_cross_mse,
                "prob_space_odds_implied_rmse_scale_pp": 50.0 * math.sqrt(max(0.0, prob_odds_cross_mse)),
                "pred_logit_shift_var": var_m,
                "smoothed_logit_centered_variance_reduction_Gm": gm,
                "smoothed_logit_proxy_fraction_explained": gm / max(smoothed_logit_cross_var, 1e-12),
                "observed_two_endpoint_z0_prob_rmse_pp": rmse_z0_pair,
            }

    print(f"[Wave2-M1 DONE] Completed in {time.time() - t0:.1f}s", flush=True)
    return {
        "elapsed_sec": round(time.time() - t0, 2),
        "universal_escape_only_jensen_tests": {
            "z1_holo_1mM": jensen_z1,
            "z0_apo_0mM": jensen_z0,
        },
        "k2_zero_ligand_cauchy_binet_and_eckart_young": k2_rank1_audit,
        "zero_ligand_basal_clock_recovery_across_s2_ladder": {
            "n_valid_prob_odds": int(ok_p.sum()),
            "n_valid_smoothed_logit": int(ok_d.sum()),
            "cross_replicate_smoothed_logit_var_proxy": smoothed_logit_cross_var,
            "models": model_basal_recovery,
        },
    }


# ==============================================================================
# MODULE 2: 5-Seed Identifiability, Compensation, Susceptibility & z=0 Scalar Theorem
# ==============================================================================
def _detailed_k3_seed_rollout(
    dec: UniversalKineticDecoder,
    tr_list: list[torch.Tensor],
    vel_list: list[torch.Tensor],
    dwells: list[float],
    term_lr: torch.Tensor,
    z_vec: list[float],
    gamma_vec: list[float],
) -> dict[str, np.ndarray | float | dict]:
    """Exact FP64 rollout returning `F`, `p_fwd`, `q_bwd`, localized susceptibilities `J_g`,
    8-pt vs 16-pt Gauss-Legendre attributions `C_g`, BOTH fixed-stage and clock-coupled `2x` pause
    counterfactuals, and exact `z = 0` 1D scalar affine recurrence & four-factor adjacent-order decomposition.
    """
    assert dec.k_states == 3 and dec.n_stages == 2 and not dec.separate_escape_clock
    device = term_lr.device
    with torch.no_grad():
        W, u_traj = dec.compute_stage_weights_fp64(vel_list, dwells)
        n_seq = W.shape[0]
        g_pre = len(tr_list)
        n_st = dec.n_stages
        H_tot = g_pre * n_st  # 12 stage slots across 6 prefix windows

        r_term = torch.exp(term_lr.to(torch.float64).clamp(-25.0, 25.0))  # [N, 3]
        gamma_learned = float(torch.exp(dec.log_gamma_100.to(torch.float64).clamp(-10.0, 10.0)).item())

        # Extract per-slot durations tau0_h = d_g * W_{gs} and zero-ligand trap/untrap rates for exact scalar z=0 theorem!
        tau0_slots = []
        ktrap_slots = []
        kuntrap_slots = []

        def _build_A_segments(z_scalar: float, capture_z0_scalar: bool = False) -> torch.Tensor:
            A_list = []
            for g in range(g_pre):
                d_g = float(dwells[g])
                rates_g = torch.exp(tr_list[g].to(torch.float64).clamp(-25.0, dec.max_general_log_rate))  # [N, 2, 4]
                for s in range(n_st):
                    tau0 = d_g * W[:, g, s]  # [N]
                    if capture_z0_scalar:
                        tau0_slots.append(tau0)
                        ktrap_slots.append(rates_g[:, s, 2])    # U -> M
                        kuntrap_slots.append(rates_g[:, s, 3])  # M -> U
                    Q = torch.zeros((n_seq, 3, 3), dtype=torch.float64, device=device)
                    for ch_idx, (src_a, dst_b, is_lig) in enumerate(dec.transitions):
                        kv = rates_g[:, s, ch_idx]
                        Q[:, src_a, dst_b] = Q[:, src_a, dst_b] + (z_scalar * kv if is_lig else kv)
                    Q[:, 0, 0] = -(Q[:, 0, 1] + Q[:, 0, 2])
                    Q[:, 1, 1] = -Q[:, 1, 0]
                    Q[:, 2, 2] = -Q[:, 2, 0]
                    A_list.append(tau0.unsqueeze(-1).unsqueeze(-1) * Q)
            return torch.stack(A_list, dim=1)  # [N, 12, 3, 3]

        A_z0 = _build_A_segments(0.0, capture_z0_scalar=True)
        A_z1 = _build_A_segments(1.0, capture_z0_scalar=False)

        def _eval_at_gamma(
            A_seg: torch.Tensor, gam: float
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            P_all = stochastic_matrix_exp_fp64(gam * A_seg)
            p_cur = torch.zeros((n_seq, 3), dtype=torch.float64, device=device)
            p_cur[:, 0] = 1.0
            p_fwd = [p_cur]
            for h in range(H_tot):
                p_cur = torch.matmul(p_cur.unsqueeze(1), P_all[:, h]).squeeze(1)
                p_fwd.append(p_cur)
            p_fwd_t = torch.stack(p_fwd, dim=1)  # [N, 13, 3]

            s_vec = 1.0 / (1.0 + gam * r_term)
            q_cur = s_vec
            q_bwd: list[torch.Tensor] = [torch.empty(0)] * (H_tot + 1)
            q_bwd[H_tot] = q_cur
            for h in range(H_tot - 1, -1, -1):
                q_cur = torch.matmul(P_all[:, h], q_cur.unsqueeze(-1)).squeeze(-1)
                q_bwd[h] = q_cur
            q_bwd_t = torch.stack(q_bwd, dim=1)  # [N, 13, 3]

            F_val = (p_fwd_t[:, H_tot, :] * s_vec).sum(dim=-1)
            Aq = torch.matmul(A_seg, q_bwd_t[:, 1:, :].unsqueeze(-1)).squeeze(-1)
            J_seg = gam * (p_fwd_t[:, 1:, :] * Aq).sum(dim=-1)  # [N, 12]
            J_pref = J_seg.view(n_seq, g_pre, n_st).sum(dim=-1)  # [N, 6]
            ds_dlogg = -(gam * r_term) / ((1.0 + gam * r_term) ** 2)
            J_esc = (p_fwd_t[:, H_tot, :] * ds_dlogg).sum(dim=-1)
            return F_val, p_fwd_t, q_bwd_t, J_pref, J_esc, P_all

        # 1. Standard 7-condition predictions + verification against custom rollout
        z7_t = torch.tensor(z_vec, dtype=torch.float64, device=device)
        s7_t = torch.tensor([False, False, False, False, False, True, True], dtype=torch.bool, device=device)
        kin7 = dec.propagate_kinetics_fp64(tr_list, vel_list, dwells, term_lr, z7_t, s7_t)
        p_rt7_t = kin7["p_rt"]
        p_rt7 = p_rt7_t.cpu().numpy()

        F0_fast, p0_fast, q0_fast, J0_fast, Je0_fast, P0_fast = _eval_at_gamma(A_z0, 1.0)
        F1_fast, p1_fast, q1_fast, J1_fast, Je1_fast, P1_fast = _eval_at_gamma(A_z1, 1.0)
        F0_slow, p0_slow, q0_slow, J0_slow, Je0_slow, P0_slow = _eval_at_gamma(A_z0, gamma_learned)
        F1_slow, p1_slow, q1_slow, J1_slow, Je1_slow, P1_slow = _eval_at_gamma(A_z1, gamma_learned)
        _, p1_gam25, _, _, _, _ = _eval_at_gamma(A_z1, 2.5)

        rollout_match_err = float(
            max(
                torch.amax(torch.abs(F0_fast - p_rt7_t[:, 0])).item(),
                torch.amax(torch.abs(F1_fast - p_rt7_t[:, 4])).item(),
                torch.amax(torch.abs(F0_slow - p_rt7_t[:, 5])).item(),
                torch.amax(torch.abs(F1_slow - p_rt7_t[:, 6])).item(),
            )
        )
        assert rollout_match_err < 1e-12, f"Custom rollout mismatch vs decoder: {rollout_match_err}"

        # Verify p_h @ q_h == F across all 13 boundaries h = 0..12
        pq_err = float(torch.amax(torch.abs((p1_slow * q1_slow).sum(dim=-1) - F1_slow.unsqueeze(1))).item())
        assert pq_err < 1e-12, f"Forward-backward boundary product mismatch: {pq_err}"

        # 2. Sampled common-gamma response surface across gamma_vec
        surf_z0, surf_z1 = [], []
        for gv in gamma_vec:
            f0_g, _, _, _, _, _ = _eval_at_gamma(A_z0, gv)
            f1_g, _, _, _, _, _ = _eval_at_gamma(A_z1, gv)
            surf_z0.append(f0_g.cpu().numpy())
            surf_z1.append(f1_g.cpu().numpy())

        # 3. Finite-difference verification of differential sum rule at BOTH z=0 and z=1
        eps_fd = 1e-6
        F1_hi, _, _, _, _, _ = _eval_at_gamma(A_z1, gamma_learned * math.exp(eps_fd))
        F1_lo, _, _, _, _, _ = _eval_at_gamma(A_z1, gamma_learned * math.exp(-eps_fd))
        F0_hi, _, _, _, _, _ = _eval_at_gamma(A_z0, gamma_learned * math.exp(eps_fd))
        F0_lo, _, _, _, _, _ = _eval_at_gamma(A_z0, gamma_learned * math.exp(-eps_fd))
        sum_rule_err = max(
            float(torch.amax(torch.abs((J1_slow.sum(dim=-1) + Je1_slow) - (F1_hi - F1_lo) / (2.0 * eps_fd))).item()),
            float(torch.amax(torch.abs((J0_slow.sum(dim=-1) + Je0_slow) - (F0_hi - F0_lo) / (2.0 * eps_fd))).item()),
        )

        # 4. 8-point vs 16-point Gauss-Legendre quadrature convergence & additive Delta S decomposition
        def _gl_integrate(n_pts: int) -> tuple[torch.Tensor, torch.Tensor]:
            nodes_np, weights_np = np.polynomial.legendre.leggauss(n_pts)
            log_g = math.log(gamma_learned)
            c_p = torch.zeros((n_seq, g_pre), dtype=torch.float64, device=device)
            c_e = torch.zeros(n_seq, dtype=torch.float64, device=device)
            for xi, wi in zip(nodes_np.tolist(), weights_np.tolist()):
                gam_pt = math.exp(0.5 * log_g * (xi + 1.0))
                w_pt = 0.5 * log_g * wi
                _, _, _, j0_p, je0_p, _ = _eval_at_gamma(A_z0, gam_pt)
                _, _, _, j1_p, je1_p, _ = _eval_at_gamma(A_z1, gam_pt)
                c_p = c_p + w_pt * (j1_p - j0_p)
                c_e = c_e + w_pt * (je1_p - je0_p)
            return c_p, c_e

        C_pref_8, C_esc_8 = _gl_integrate(8)
        C_pref_16, C_esc_16 = _gl_integrate(16)
        dS_exact = (F1_slow - F0_slow) - (F1_fast - F0_fast)
        gl16_sum_err = float(torch.amax(torch.abs((C_pref_16.sum(dim=-1) + C_esc_16) - dS_exact)).item())
        gl_8_vs_16_comp_err = max(
            float(torch.amax(torch.abs(C_pref_16 - C_pref_8)).item()),
            float(torch.amax(torch.abs(C_esc_16 - C_esc_8)).item()),
        )

        # 5. BOTH Fixed-Stage (`P_{g,0}^2 P_{g,1}^2`) AND Clock-Coupled (`d_g -> 2 d_g`) 2x Pause Counterfactuals
        pause_fixed_ddS = []
        pause_coupled_ddS = []
        post_stage1_agree_errs = []
        z4 = torch.tensor([0.0, 1.0, 0.0, 1.0], dtype=torch.float64, device=device)
        slow4 = torch.tensor([False, False, True, True], dtype=torch.bool, device=device)

        for g in range(g_pre):
            h0, h1 = 2 * g, 2 * g + 1

            def _pause_F(p_f: torch.Tensor, q_b: torch.Tensor, P_seg: torch.Tensor, F_base: torch.Tensor) -> torch.Tensor:
                P0_sq = torch.matmul(P_seg[:, h0], P_seg[:, h0])
                P1_sq = torch.matmul(P_seg[:, h1], P_seg[:, h1])
                diff_P = torch.matmul(P0_sq, P1_sq) - torch.matmul(P_seg[:, h0], P_seg[:, h1])
                dq = torch.matmul(diff_P, q_b[:, h1 + 1, :].unsqueeze(-1)).squeeze(-1)
                return F_base + (p_f[:, h0, :] * dq).sum(dim=-1)

            S_fast_fix = _pause_F(p1_fast, q1_fast, P1_fast, F1_fast) - _pause_F(p0_fast, q0_fast, P0_fast, F0_fast)
            S_slow_fix = _pause_F(p1_slow, q1_slow, P1_slow, F1_slow) - _pause_F(p0_slow, q0_slow, P0_slow, F0_slow)
            ddS_fix = (S_slow_fix - S_fast_fix) - dS_exact
            pause_fixed_ddS.append(ddS_fix.cpu().numpy())

            dwells_cf = list(dwells)
            dwells_cf[g] = 2.0 * dwells_cf[g]
            f_cf = dec.propagate_kinetics_fp64(tr_list, vel_list, dwells_cf, term_lr, z4, slow4)["p_rt"]
            ddS_cpl = ((f_cf[:, 3] - f_cf[:, 2]) - (f_cf[:, 1] - f_cf[:, 0])) - dS_exact
            pause_coupled_ddS.append(ddS_cpl.cpu().numpy())

            # Numerical control: whenever internal clock u_g >= 1.0 BEFORE window g, fixed-stage and clock-coupled pauses MUST coincide!
            already_stage1 = u_traj[:, g] >= 1.0 + 1e-12
            if bool(already_stage1.any().item()):
                post_stage1_agree_errs.append(float(torch.amax(torch.abs(ddS_fix[already_stage1] - ddS_cpl[already_stage1])).item()))

        # 6. Exact z = 0 1D Scalar Recurrence & Four-Factor Adjacent-Segment Order Theorem (at slow clock gamma_learned)
        tau_mat = torch.stack(tau0_slots, dim=1) * gamma_learned  # [N, 12]
        kt_mat = torch.stack(ktrap_slots, dim=1)                  # [N, 12]
        ku_mat = torch.stack(kuntrap_slots, dim=1)                # [N, 12]
        ksum = kt_mat + ku_mat
        rho_mat = kt_mat / ksum.clamp(min=1e-30)                  # [N, 12]
        xh = tau_mat * ksum
        ah_mat = torch.exp(-xh)                                   # [N, 12]
        one_minus_ah = -torch.expm1(-xh)                          # [N, 12], cancellation-safe!

        m_cur = torch.zeros(n_seq, dtype=torch.float64, device=device)
        for h in range(H_tot):
            m_cur = ah_mat[:, h] * m_cur + one_minus_ah[:, h] * rho_mat[:, h]

        s_slow_3 = 1.0 / (1.0 + gamma_learned * r_term)           # [N, 3]: U=0, B=1, M=2
        F0_scalar = s_slow_3[:, 0] + (s_slow_3[:, 2] - s_slow_3[:, 0]) * m_cur
        z0_scalar_vs_matrix_err = float(torch.amax(torch.abs(F0_scalar - F0_slow)).item())

        # Four-factor adjacent-swap identity across h = 0..10:
        # F_orig - F_swap(h, h+1) = (s_M - s_U) * (rho_{h+1} - rho_h) * (1 - a_h)(1 - a_{h+1}) * prod_{j > h+1} a_j
        adj_swap_4factor_pp = []
        adj_swap_suffix_atten = []
        max_swap_formula_err = 0.0
        for h in range(H_tot - 1):
            suff = torch.ones(n_seq, dtype=torch.float64, device=device)
            for j in range(h + 2, H_tot):
                suff = suff * ah_mat[:, j]
            df_formula = (
                (s_slow_3[:, 2] - s_slow_3[:, 0])
                * (rho_mat[:, h + 1] - rho_mat[:, h])
                * one_minus_ah[:, h]
                * one_minus_ah[:, h + 1]
                * suff
            )
            # Direct matrix swap verification: p_h @ (P_h P_{h+1} - P_{h+1} P_h) @ q_{h+2}
            P_orig_2 = torch.matmul(P0_slow[:, h], P0_slow[:, h + 1])
            P_swap_2 = torch.matmul(P0_slow[:, h + 1], P0_slow[:, h])
            dq_sw = torch.matmul(P_orig_2 - P_swap_2, q0_slow[:, h + 2, :].unsqueeze(-1)).squeeze(-1)
            df_matrix = (p0_slow[:, h, :] * dq_sw).sum(dim=-1)
            max_swap_formula_err = max(max_swap_formula_err, float(torch.amax(torch.abs(df_formula - df_matrix)).item()))
            adj_swap_4factor_pp.append((df_formula.cpu().numpy() * 100.0))
            adj_swap_suffix_atten.append(float(suff.mean().item()))

        s_fast_3 = (1.0 / (1.0 + r_term)).cpu().numpy()

    return {
        "gamma_100": gamma_learned,
        "p_rt7": p_rt7,
        "dS": dS_exact.cpu().numpy(),
        "surf_z0": np.stack(surf_z0, axis=1),
        "surf_z1": np.stack(surf_z1, axis=1),
        "p_fwd_z1_slow": p1_slow.cpu().numpy(),
        "q_bwd_z1_slow": q1_slow.cpu().numpy(),
        "p_pre_z1_common_gam2p5": p1_gam25[:, H_tot, :].cpu().numpy(),
        "s_fast_3": s_fast_3,
        "C_pref_dS_pp": (C_pref_16.cpu().numpy() * 100.0),
        "C_esc_dS_pp": (C_esc_16.cpu().numpy() * 100.0),
        "J1_slow_pref_pp": (J1_slow.cpu().numpy() * 100.0),
        "J1_slow_esc_pp": (Je1_slow.cpu().numpy() * 100.0),
        "J0_slow_pref_pp": (J0_slow.cpu().numpy() * 100.0),
        "J0_slow_esc_pp": (Je0_slow.cpu().numpy() * 100.0),
        "pause2x_fixed_stage_ddS_pp": (np.stack(pause_fixed_ddS, axis=1) * 100.0),
        "pause2x_clock_coupled_ddS_pp": (np.stack(pause_coupled_ddS, axis=1) * 100.0),
        "z0_adj_swap_ddF_pp": np.stack(adj_swap_4factor_pp, axis=1),  # [N, 11]
        "z0_adj_swap_mean_suffix_attenuation": adj_swap_suffix_atten,
        "numerical_checks": {
            "rollout_vs_decoder_max_err": rollout_match_err,
            "fwd_bwd_boundary_product_max_err": pq_err,
            "sum_rule_vs_fd_max_err": sum_rule_err,
            "gl16_sum_vs_exact_dS_max_err": gl16_sum_err,
            "gl8_vs_gl16_componentwise_max_err": gl_8_vs_16_comp_err,
            "post_stage1_fixed_vs_coupled_pause_max_err": max(post_stage1_agree_errs) if post_stage1_agree_errs else 0.0,
            "z0_scalar_recurrence_vs_matrix_max_err": z0_scalar_vs_matrix_err,
            "z0_four_factor_swap_vs_matrix_max_err": max_swap_formula_err,
        },
    }


def _summarize_5seed_family(
    seed_runs: dict[int, dict],
    wt_saliences: dict[int, np.ndarray],
    y35: np.ndarray,
    zero_mut_m: np.ndarray,
    expected_seeds: list[int],
) -> dict:
    seeds = sorted(seed_runs.keys())
    missing = [s for s in expected_seeds if s not in seed_runs]
    pair_f_rmsd, pair_f_r = [], []
    pair_ds_rmsd, pair_ds_r = [], []
    pair_surf_rmsd = []
    pair_ppre_learned_rmsd = {0: [], 1: [], 2: []}
    pair_ppre_learned_r = {0: [], 1: [], 2: []}
    pair_ppre_common_rmsd = {0: [], 1: [], 2: []}
    pair_ppre_common_r = {0: [], 1: [], 2: []}
    pair_c_pref_r = []
    pair_j1_r = []
    pair_pause_fix_r = []
    pair_pause_cpl_r = []
    pair_z0_swap_r = []
    pair_sal_rho = []

    comp_by_h = {
        h: {"ms_F_pp2": [], "ms_A_pp2": [], "ms_B_pp2": [], "two_mean_AB_pp2": [], "var_F_pp2": [], "var_A_pp2": [], "var_B_pp2": [], "two_cov_AB_pp2": [], "corr_AB": []}
        for h in range(1, 13)
    }

    for s_i, s_j in combinations(seeds, 2):
        ri, rj = seed_runs[s_i], seed_runs[s_j]
        fi, fj = ri["p_rt7"] * 100.0, rj["p_rt7"] * 100.0
        pair_f_rmsd.append(float(np.sqrt(np.mean((fi - fj) ** 2))))
        r_f = safe_pearson(fi, fj)
        if r_f is not None:
            pair_f_r.append(r_f)

        dsi, dsj = ri["dS"] * 100.0, rj["dS"] * 100.0
        pair_ds_rmsd.append(float(np.sqrt(np.mean((dsi - dsj) ** 2))))
        r_ds = safe_pearson(dsi, dsj)
        if r_ds is not None:
            pair_ds_r.append(r_ds)

        sfi = np.concatenate([ri["surf_z0"], ri["surf_z1"]], axis=1) * 100.0
        sfj = np.concatenate([rj["surf_z0"], rj["surf_z1"]], axis=1) * 100.0
        pair_surf_rmsd.append(float(np.sqrt(np.mean((sfi - sfj) ** 2))))

        for a in (0, 1, 2):
            pi_a = ri["p_fwd_z1_slow"][:, 12, a] * 100.0
            pj_a = rj["p_fwd_z1_slow"][:, 12, a] * 100.0
            pair_ppre_learned_rmsd[a].append(float(np.sqrt(np.mean((pi_a - pj_a) ** 2))))
            ra = safe_pearson(pi_a, pj_a)
            if ra is not None:
                pair_ppre_learned_r[a].append(ra)

            ci_a = ri["p_pre_z1_common_gam2p5"][:, a] * 100.0
            cj_a = rj["p_pre_z1_common_gam2p5"][:, a] * 100.0
            pair_ppre_common_rmsd[a].append(float(np.sqrt(np.mean((ci_a - cj_a) ** 2))))
            rca = safe_pearson(ci_a, cj_a)
            if rca is not None:
                pair_ppre_common_r[a].append(rca)

        for lst, arr_i, arr_j in [
            (pair_c_pref_r, ri["C_pref_dS_pp"], rj["C_pref_dS_pp"]),
            (pair_j1_r, ri["J1_slow_pref_pp"], rj["J1_slow_pref_pp"]),
            (pair_pause_fix_r, ri["pause2x_fixed_stage_ddS_pp"], rj["pause2x_fixed_stage_ddS_pp"]),
            (pair_pause_cpl_r, ri["pause2x_clock_coupled_ddS_pp"], rj["pause2x_clock_coupled_ddS_pp"]),
            (pair_z0_swap_r, ri["z0_adj_swap_ddF_pp"], rj["z0_adj_swap_ddF_pp"]),
        ]:
            rv = safe_pearson(arr_i, arr_j)
            if rv is not None:
                lst.append(rv)

        rho_s = safe_spearman(wt_saliences[s_i], wt_saliences[s_j])
        if rho_s is not None:
            pair_sal_rho.append(rho_s)

        for h in range(1, 13):
            pi_h, pj_h = ri["p_fwd_z1_slow"][:, h, :], rj["p_fwd_z1_slow"][:, h, :]
            qi_h, qj_h = ri["q_bwd_z1_slow"][:, h, :], rj["q_bwd_z1_slow"][:, h, :]
            p_bar = 0.5 * (pi_h + pj_h)
            q_bar = 0.5 * (qi_h + qj_h)
            A_h = np.sum((pi_h - pj_h) * q_bar, axis=1) * 100.0
            B_h = np.sum(p_bar * (qi_h - qj_h), axis=1) * 100.0
            F_diff = (ri["p_rt7"][:, 6] - rj["p_rt7"][:, 6]) * 100.0
            id_err = float(np.max(np.abs((A_h + B_h) - F_diff)))
            assert id_err < 1e-8, f"Compensation identity error {id_err} at h={h}"

            comp_by_h[h]["ms_F_pp2"].append(float(np.mean(F_diff ** 2)))
            comp_by_h[h]["ms_A_pp2"].append(float(np.mean(A_h ** 2)))
            comp_by_h[h]["ms_B_pp2"].append(float(np.mean(B_h ** 2)))
            comp_by_h[h]["two_mean_AB_pp2"].append(float(2.0 * np.mean(A_h * B_h)))

            Ac = A_h - float(np.mean(A_h))
            Bc = B_h - float(np.mean(B_h))
            Fc = F_diff - float(np.mean(F_diff))
            comp_by_h[h]["var_F_pp2"].append(float(np.mean(Fc ** 2)))
            comp_by_h[h]["var_A_pp2"].append(float(np.mean(Ac ** 2)))
            comp_by_h[h]["var_B_pp2"].append(float(np.mean(Bc ** 2)))
            comp_by_h[h]["two_cov_AB_pp2"].append(float(2.0 * np.mean(Ac * Bc)))
            cab = safe_pearson(A_h, B_h)
            if cab is not None:
                comp_by_h[h]["corr_AB"].append(cab)

    gammas = [float(seed_runs[s]["gamma_100"]) for s in seeds]
    auroc_all = [v for v in (safe_auroc(y35, wt_saliences[s]) for s in seeds) if v is not None]
    auroc_zm = [v for v in (safe_auroc(y35[zero_mut_m], wt_saliences[s][zero_mut_m]) for s in seeds) if v is not None]
    strict_order_fracs = [
        float(np.mean((seed_runs[s]["s_fast_3"][:, 1] > seed_runs[s]["s_fast_3"][:, 0]) & (seed_runs[s]["s_fast_3"][:, 0] > seed_runs[s]["s_fast_3"][:, 2])))
        for s in seeds
    ]

    win_names = ["20_to_40nt", "40_to_60nt", "60_to_80nt", "80_to_100nt", "100_to_120nt", "120_to_134nt"]
    C_pref_stack = np.stack([seed_runs[s]["C_pref_dS_pp"].mean(axis=0) for s in seeds], axis=0)
    C_esc_vec = np.array([float(seed_runs[s]["C_esc_dS_pp"].mean()) for s in seeds])
    J1_stack = np.stack([seed_runs[s]["J1_slow_pref_pp"].mean(axis=0) for s in seeds], axis=0)
    J1_esc_vec = np.array([float(seed_runs[s]["J1_slow_esc_pp"].mean()) for s in seeds])
    pfix_stack = np.stack([seed_runs[s]["pause2x_fixed_stage_ddS_pp"].mean(axis=0) for s in seeds], axis=0)
    pcpl_stack = np.stack([seed_runs[s]["pause2x_clock_coupled_ddS_pp"].mean(axis=0) for s in seeds], axis=0)
    z0_swap_rms_stack = np.stack([np.sqrt(np.mean(seed_runs[s]["z0_adj_swap_ddF_pp"] ** 2, axis=0)) for s in seeds], axis=0)
    z0_atten_stack = np.stack([np.asarray(seed_runs[s]["z0_adj_swap_mean_suffix_attenuation"]) for s in seeds], axis=0)

    comp_summary = {}
    for w_i, h in enumerate([2, 4, 6, 8, 10, 12]):
        msf = float(np.mean(comp_by_h[h]["ms_F_pp2"]))
        msa = float(np.mean(comp_by_h[h]["ms_A_pp2"]))
        msb = float(np.mean(comp_by_h[h]["ms_B_pp2"]))
        msab = float(np.mean(comp_by_h[h]["two_mean_AB_pp2"]))
        vf = float(np.mean(comp_by_h[h]["var_F_pp2"]))
        va = float(np.mean(comp_by_h[h]["var_A_pp2"]))
        vb = float(np.mean(comp_by_h[h]["var_B_pp2"]))
        vab = float(np.mean(comp_by_h[h]["two_cov_AB_pp2"]))
        comp_summary[f"after_window_{win_names[w_i]}_slot{h}"] = {
            "second_moment_ms_F_pp2": msf,
            "second_moment_ms_forward_A_pp2": msa,
            "second_moment_ms_backward_B_pp2": msb,
            "second_moment_2E_AB_pp2": msab,
            "second_moment_cancellation_fraction": (-msab / (msa + msb)) if (msa + msb) > 1e-12 else None,
            "centered_var_F_pp2": vf,
            "centered_var_forward_A_pp2": va,
            "centered_var_backward_B_pp2": vb,
            "centered_2cov_AB_pp2": vab,
            "centered_variance_cancellation_fraction": (-vab / (va + vb)) if (va + vb) > 1e-12 else None,
            "mean_corr_AB": safe_mean(comp_by_h[h]["corr_AB"]),
        }

    num_keys = list(seed_runs[seeds[0]]["numerical_checks"].keys())
    return {
        "seed_coverage": {
            "expected_seeds": expected_seeds,
            "evaluated_seeds": seeds,
            "missing_seeds": missing,
            "n_seeds": len(seeds),
            "n_dependent_seed_pairs": len(pair_f_rmsd),
            "complete_5seed_coverage": len(missing) == 0,
        },
        "learned_gamma_100": {"per_seed": gammas, "mean": safe_mean(gammas), "sd": safe_sd(gammas)},
        "terminal_state_ordering_sB_gt_sU_gt_sM_fraction": {
            "per_seed": strict_order_fracs,
            "mean": safe_mean(strict_order_fracs),
        },
        "observable_reproducibility_across_seed_pairs": {
            "F_7cond_rmsd_pp_mean": safe_mean(pair_f_rmsd),
            "F_7cond_rmsd_pp_sd": safe_sd(pair_f_rmsd),
            "F_7cond_pearson_r_mean": safe_mean(pair_f_r),
            "DeltaS_rmsd_pp_mean": safe_mean(pair_ds_rmsd),
            "DeltaS_pearson_r_mean": safe_mean(pair_ds_r),
            "sampled_common_gamma_surface_0p5_to_5p0_rmsd_pp_mean": safe_mean(pair_surf_rmsd),
        },
        "microscopic_occupancy_variation_z1": {
            "at_seed_learned_gamma_100": {
                "p_pre_U_rmsd_pp_mean": safe_mean(pair_ppre_learned_rmsd[0]),
                "p_pre_U_pearson_r_mean": safe_mean(pair_ppre_learned_r[0]),
                "p_pre_B_rmsd_pp_mean": safe_mean(pair_ppre_learned_rmsd[1]),
                "p_pre_B_pearson_r_mean": safe_mean(pair_ppre_learned_r[1]),
                "p_pre_M_rmsd_pp_mean": safe_mean(pair_ppre_learned_rmsd[2]),
                "p_pre_M_pearson_r_mean": safe_mean(pair_ppre_learned_r[2]),
            },
            "at_common_fixed_gamma_2p5": {
                "p_pre_U_rmsd_pp_mean": safe_mean(pair_ppre_common_rmsd[0]),
                "p_pre_U_pearson_r_mean": safe_mean(pair_ppre_common_r[0]),
                "p_pre_B_rmsd_pp_mean": safe_mean(pair_ppre_common_rmsd[1]),
                "p_pre_B_pearson_r_mean": safe_mean(pair_ppre_common_r[1]),
                "p_pre_M_rmsd_pp_mean": safe_mean(pair_ppre_common_rmsd[2]),
                "p_pre_M_pearson_r_mean": safe_mean(pair_ppre_common_r[2]),
            },
        },
        "forward_backward_compensation_z1_slow": comp_summary,
        "localized_clock_susceptibility_J_z1_slow_pp": {
            "pairwise_seed_pearson_r_mean": safe_mean(pair_j1_r),
            "windows_mean_pp": {w: float(J1_stack[:, idx].mean()) for idx, w in enumerate(win_names)},
            "windows_sd_across_seeds_pp": {w: safe_sd(J1_stack[:, idx]) for idx, w in enumerate(win_names)},
            "terminal_escape_mean_pp": float(J1_esc_vec.mean()),
            "terminal_escape_sd_across_seeds_pp": safe_sd(J1_esc_vec),
        },
        "gauss_legendre_16pt_DeltaS_window_attribution_pp": {
            "pairwise_seed_pearson_r_mean": safe_mean(pair_c_pref_r),
            "windows_mean_pp": {w: float(C_pref_stack[:, idx].mean()) for idx, w in enumerate(win_names)},
            "windows_sd_across_seeds_pp": {w: safe_sd(C_pref_stack[:, idx]) for idx, w in enumerate(win_names)},
            "terminal_escape_mean_pp": float(C_esc_vec.mean()),
            "terminal_escape_sd_across_seeds_pp": safe_sd(C_esc_vec),
        },
        "finite_2x_pause_counterfactuals_ddS_pp": {
            "primary_fixed_stage_operator_pause": {
                "pairwise_seed_pearson_r_mean": safe_mean(pair_pause_fix_r),
                "windows_mean_pp": {w: float(pfix_stack[:, idx].mean()) for idx, w in enumerate(win_names)},
                "windows_sd_across_seeds_pp": {w: safe_sd(pfix_stack[:, idx]) for idx, w in enumerate(win_names)},
            },
            "clock_coupled_dwell_doubling_sensitivity": {
                "pairwise_seed_pearson_r_mean": safe_mean(pair_pause_cpl_r),
                "windows_mean_pp": {w: float(pcpl_stack[:, idx].mean()) for idx, w in enumerate(win_names)},
                "windows_sd_across_seeds_pp": {w: safe_sd(pcpl_stack[:, idx]) for idx, w in enumerate(win_names)},
            },
            "stage_reallocation_difference_coupled_minus_fixed_mean_pp": {
                w: float((pcpl_stack[:, idx] - pfix_stack[:, idx]).mean()) for idx, w in enumerate(win_names)
            },
        },
        "z0_exact_scalar_adjacent_order_decomposition": {
            "pairwise_seed_pearson_r_mean": safe_mean(pair_z0_swap_r),
            "adjacent_slot_swap_rms_effect_mean_pp": [float(x) for x in z0_swap_rms_stack.mean(axis=0)],
            "adjacent_slot_mean_suffix_attenuation": [float(x) for x in z0_atten_stack.mean(axis=0)],
        },
        "wt_9bzc_3d_terminal_salience_reproducibility": {
            "pairwise_spearman_rho_mean": safe_mean(pair_sal_rho),
            "pairwise_spearman_rho_min": float(np.min(pair_sal_rho)) if pair_sal_rho else None,
            "auroc_3p5A_all2871_mean": safe_mean(auroc_all),
            "auroc_3p5A_all2871_sd": safe_sd(auroc_all),
            "auroc_3p5A_zeromut2068_mean": safe_mean(auroc_zm),
            "auroc_3p5A_zeromut2068_sd": safe_sd(auroc_zm),
        },
        "numerical_verification_max_across_seeds": {
            nk: max(float(seed_runs[s]["numerical_checks"][nk]) for s in seeds) for nk in num_keys
        },
    }


def _run_theorem1_fp64_positive_control() -> dict:
    """Exact FP64 verification of Theorem 1's spectral equivalence deformation `(0.5*R, 0.5*R, S)` vs `(0.75*R, 0.25*R, S)`:
    - Chronological, reversed, and integrated outputs are invariant across all `gamma`;
    - Full-window doubling `(2*t_1, 2*t_2)` ALSO preserves equivalence;
    - Localized subsegment doubling `(2*t_1, t_2)` and intermediate occupancy `p_1` break the equivalence!
    """
    R = torch.tensor([[-1.4, 0.9, 0.5], [0.4, -0.4, 0.0], [0.7, 0.0, -0.7]], dtype=torch.float64)
    S = torch.tensor([[-2.1, 1.8, 0.3], [0.2, -0.2, 0.0], [1.5, 0.0, -1.5]], dtype=torch.float64)
    comm_norm = float(torch.linalg.norm(R @ S - S @ R).item())
    r_vec = torch.tensor([2.4, 0.18, 9.5], dtype=torch.float64)
    e0 = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)

    gammas = [0.4, 1.0, 1.8, 2.5, 4.0]
    max_diff_fwd, max_diff_rev, max_diff_int, max_diff_fullwin2x = 0.0, 0.0, 0.0, 0.0
    max_diff_p1, max_diff_subseg1_2x = 0.0, 0.0
    for g in gammas:
        s_g = 1.0 / (1.0 + g * r_vec)
        P1_a, P2_a, P3 = torch.linalg.matrix_exp(g * 0.5 * R), torch.linalg.matrix_exp(g * 0.5 * R), torch.linalg.matrix_exp(g * S)
        P1_b, P2_b = torch.linalg.matrix_exp(g * 0.75 * R), torch.linalg.matrix_exp(g * 0.25 * R)

        f_fwd_a = float((e0 @ P1_a @ P2_a @ P3 @ s_g).item())
        f_fwd_b = float((e0 @ P1_b @ P2_b @ P3 @ s_g).item())
        f_rev_a = float((e0 @ P3 @ P2_a @ P1_a @ s_g).item())
        f_rev_b = float((e0 @ P3 @ P2_b @ P1_b @ s_g).item())
        f_int_a = float((e0 @ torch.linalg.matrix_exp(g * (0.5 * R + 0.5 * R + S)) @ s_g).item())
        f_int_b = float((e0 @ torch.linalg.matrix_exp(g * (0.75 * R + 0.25 * R + S)) @ s_g).item())

        p1_a = e0 @ P1_a
        p1_b = e0 @ P1_b
        subseg1_a = float((e0 @ (P1_a @ P1_a) @ P2_a @ P3 @ s_g).item()) - f_fwd_a
        subseg1_b = float((e0 @ (P1_b @ P1_b) @ P2_b @ P3 @ s_g).item()) - f_fwd_b
        fullwin_a = float((e0 @ (P1_a @ P1_a) @ (P2_a @ P2_a) @ P3 @ s_g).item()) - f_fwd_a
        fullwin_b = float((e0 @ (P1_b @ P1_b) @ (P2_b @ P2_b) @ P3 @ s_g).item()) - f_fwd_b

        max_diff_fwd = max(max_diff_fwd, abs(f_fwd_a - f_fwd_b))
        max_diff_rev = max(max_diff_rev, abs(f_rev_a - f_rev_b))
        max_diff_int = max(max_diff_int, abs(f_int_a - f_int_b))
        max_diff_fullwin2x = max(max_diff_fullwin2x, abs(fullwin_a - fullwin_b))
        max_diff_p1 = max(max_diff_p1, float(torch.amax(torch.abs(p1_a - p1_b)).item()))
        max_diff_subseg1_2x = max(max_diff_subseg1_2x, abs(subseg1_a - subseg1_b))

    return {
        "commutator_frobenius_norm": comm_norm,
        "max_abs_diff_F_chronological": max_diff_fwd,
        "max_abs_diff_F_reversed": max_diff_rev,
        "max_abs_diff_F_integrated": max_diff_int,
        "max_abs_diff_full_split_window_2x_pause_invariant": max_diff_fullwin2x,
        "max_abs_diff_intermediate_occupancy_p1_pp": 100.0 * max_diff_p1,
        "max_abs_diff_subsegment1_only_2x_pause_breaks_invariance_pp": 100.0 * max_diff_subseg1_2x,
    }


def run_module2_seed_identifiability(device: torch.device, use_bf16_trunk: bool) -> dict:
    print("[Wave2-M2] Running 5-seed (`sd2026..2030`) online-matched LP36 vs A1 LoRA identifiability & susceptibility audit...", flush=True)
    t0 = time.time()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    data = load_stage2_dev_only(device)
    iv_idx = data["inner_val_idx"]
    toks_iv = data["tokens_cpu"][iv_idx]
    dwells = [float(GRID7[g + 1] - GRID7[g]) / 20.0 for g in range(len(GRID7) - 1)]
    z_vec = [0.0, 0.0316, 0.100, 0.316, 1.0, 0.0, 1.0]
    gamma_grid = [0.5, 1.0, 1.5, 2.0, 2.5, 3.5, 5.0]
    expected_seeds = [2026, 2027, 2028, 2029, 2030]

    pos15_set = set(POS_15)
    dist_9bzc = load_9bzc_distances(PDB_CIF, WT_RNA_134)
    pair_coords = [(i, j) for (i, j) in sorted(dist_9bzc.keys()) if j - i >= 12]
    y35 = np.array([dist_9bzc[p] < 3.5 for p in pair_coords], dtype=np.int32)
    zero_mut_m = np.array([(i not in pos15_set) and (j not in pos15_set) for i, j in pair_coords], dtype=bool)
    assert (len(pair_coords), int(y35.sum()), int(zero_mut_m.sum())) == (2871, 69, 2068)

    dedup_iv = []
    for ell in GRID7:
        sub = np.ascontiguousarray(toks_iv[:, :ell])
        v = sub.view(np.dtype((np.void, sub.shape[1] * sub.dtype.itemsize))).ravel()
        _, fi, inv = np.unique(v, return_index=True, return_inverse=True)
        dedup_iv.append((ell, sub[fi], torch.tensor(inv, dtype=torch.long, device=device)))

    dec_dir = CKPT_DIR / "s2_cached_decoder_arms"
    arm_dir = CKPT_DIR / "s2_arm_cache"
    lp36_paths = {
        sd: dec_dir / f"decv2iid_c20_40_60_80_100_120_134_K3_irr0_B8_rev0_rxnall11_ep36_sd{sd}_inner_train_idx_fl1.pt"
        for sd in expected_seeds
    }
    a1_paths = {
        2026: arm_dir / "A1_LoRA_Distill_Plus_Chen466_v4nat_iid_mlora_r4_a8.0_ep4_sh4_bf0_lp1_dw0.10_c1_e0_K3_irr0_B8_sd2026_inner_train_idx.pt",
        **{
            sd: arm_dir / f"SeedAudit_A1_LoRA_Distill_Plus_Chen466_v4nat_iid_mlora_r4_a8.0_ep4_sh4_bf0_lp1_dw0.10_c1_e0_K3_irr0_B8_sd{sd}_inner_train_idx.pt"
            for sd in range(2027, 2031)
        },
    }
    missing_lp36 = [sd for sd, p in lp36_paths.items() if not p.exists()]
    missing_a1 = [sd for sd, p in a1_paths.items() if not p.exists()]
    if missing_lp36 or missing_a1:
        raise FileNotFoundError(f"Missing required 5-seed checkpoints: LP36={missing_lp36}, A1={missing_a1}")

    # 1. Evaluate all 5 Frozen LP36 seeds (`sd2026..2030`) with ONLINE-MATCHED precision (matching A1!)
    lp36_runs: dict[int, dict] = {}
    lp36_sal: dict[int, np.ndarray] = {}
    online_vs_cached_max_diff_pp = {}

    decs_lp = {}
    saved_lp_preds = {}
    for sd, pt_p in lp36_paths.items():
        sv = torch.load(pt_p, map_location="cpu", weights_only=False)
        d = UniversalKineticDecoder(k_states=3, n_stages=2, top_b=8, irreversible_k2=False).to(device).eval()
        d.load_state_dict({k: v.to(device) for k, v in sv["best_state"].items()}, strict=True)
        decs_lp[sd] = d
        if "dev_preds" in sv:
            saved_lp_preds[sd] = np.asarray(sv["dev_preds"], dtype=np.float64)[iv_idx]

    wrap_frz = PrefixCTMCModel(
        MODEL_DIR, backbone_mode="frozen", k_states=3, n_stages=2, top_b=8, irreversible_k2=False
    ).to(device).eval()

    tr_by_sd = {sd: [] for sd in expected_seeds}
    vel_by_sd = {sd: [] for sd in expected_seeds}
    term_by_sd: dict[int, torch.Tensor] = {}

    with torch.no_grad():
        for g_i, (ell, u_toks, inv_t) in enumerate(dedup_iv):
            is_term = g_i == (len(GRID7) - 1)
            scored_map = score_decoders_chunked(
                wrap_frz.backbone, decs_lp, u_toks, is_terminal=is_term, device=device, use_bf16_trunk=use_bf16_trunk, initial_chunk=64
            )
            for sd in decs_lp:
                if not is_term:
                    vel_by_sd[sd].append(scored_map[sd]["clock_vel"][inv_t])
                    tr_by_sd[sd].append(scored_map[sd]["transient_log_rates"][inv_t])
                else:
                    term_by_sd[sd] = scored_map[sd]["terminal_log_ratios"][inv_t]
            del scored_map
            if device.type == "cuda":
                torch.cuda.empty_cache()

        for sd, d_mod in decs_lp.items():
            wrap_frz.decoder.load_state_dict(d_mod.state_dict(), strict=True)
            sal_mat = compute_wt_terminal_salience_matrix(wrap_frz, device, use_bf16_trunk=use_bf16_trunk)
            lp36_sal[sd] = np.array([sal_mat[i - 1, j - 1] for i, j in pair_coords], dtype=np.float64)
            lp36_runs[sd] = _detailed_k3_seed_rollout(d_mod, tr_by_sd[sd], vel_by_sd[sd], dwells, term_by_sd[sd], z_vec, gamma_grid)
            if sd in saved_lp_preds:
                online_vs_cached_max_diff_pp[str(sd)] = float(np.max(np.abs(lp36_runs[sd]["p_rt7"] - saved_lp_preds[sd])) * 100.0)

    del wrap_frz, decs_lp, tr_by_sd, vel_by_sd, term_by_sd
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"  [Wave2-M2] Completed all 5 Frozen LP36 seeds in {time.time() - t0:.1f}s", flush=True)

    # 2. Evaluate all 5 End-to-End A1 LoRA seeds (`sd2026..2030`) with identical online precision!
    a1_runs: dict[int, dict] = {}
    a1_sal: dict[int, np.ndarray] = {}
    a1_saved_pred_max_diff_pp = {}

    for sd, pt_p in a1_paths.items():
        t_sd = time.time()
        sc_ckpt = torch.load(pt_p, map_location="cpu", weights_only=False)
        bp = sc_ckpt["best_pack"]
        m_a1 = PrefixCTMCModel(
            MODEL_DIR, backbone_mode="lora", lora_rank=4, lora_alpha=8.0, k_states=3, n_stages=2, top_b=8, irreversible_k2=False
        ).to(device).eval()
        m_a1.load_state_dict({k: v.to(device) for k, v in bp["model_state_dict"].items()}, strict=True)

        tr_sd, vel_sd = [], []
        term_sd = None
        with torch.no_grad():
            for g_i, (ell, u_toks, inv_t) in enumerate(dedup_iv):
                is_term = g_i == (len(GRID7) - 1)
                scored_one = score_decoders_chunked(
                    m_a1.backbone, {sd: m_a1.decoder}, u_toks, is_terminal=is_term, device=device, use_bf16_trunk=use_bf16_trunk, initial_chunk=64
                )[sd]
                if not is_term:
                    vel_sd.append(scored_one["clock_vel"][inv_t])
                    tr_sd.append(scored_one["transient_log_rates"][inv_t])
                else:
                    term_sd = scored_one["terminal_log_ratios"][inv_t]
                del scored_one
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            assert term_sd is not None
            sal_mat = compute_wt_terminal_salience_matrix(m_a1, device, use_bf16_trunk=use_bf16_trunk)
            a1_sal[sd] = np.array([sal_mat[i - 1, j - 1] for i, j in pair_coords], dtype=np.float64)
            a1_runs[sd] = _detailed_k3_seed_rollout(m_a1.decoder, tr_sd, vel_sd, dwells, term_sd, z_vec, gamma_grid)
            if "val_preds" in sc_ckpt:
                vp = np.asarray(sc_ckpt["val_preds"], dtype=np.float64)
                if vp.shape == a1_runs[sd]["p_rt7"].shape:
                    a1_saved_pred_max_diff_pp[str(sd)] = float(np.max(np.abs(a1_runs[sd]["p_rt7"] - vp)) * 100.0)

        del m_a1, tr_sd, vel_sd, term_sd
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"  [Wave2-M2] Evaluated A1 LoRA seed={sd} in {time.time() - t_sd:.1f}s", flush=True)

    c_corrs = [v for v in (safe_pearson(lp36_runs[s]["C_pref_dS_pp"], a1_runs[s]["C_pref_dS_pp"]) for s in expected_seeds) if v is not None]
    sal_rhos = [v for v in (safe_spearman(lp36_sal[s], a1_sal[s]) for s in expected_seeds) if v is not None]
    swap_corrs = [v for v in (safe_pearson(lp36_runs[s]["z0_adj_swap_ddF_pp"], a1_runs[s]["z0_adj_swap_ddF_pp"]) for s in expected_seeds) if v is not None]

    peak_alloc_gib = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)) if device.type == "cuda" else 0.0
    peak_res_gib = float(torch.cuda.max_memory_reserved(device) / (1024.0 ** 3)) if device.type == "cuda" else 0.0

    out = {
        "elapsed_sec": round(time.time() - t0, 2),
        "precision_policy": {
            "online_matched_precision": True,
            "use_bf16_trunk": use_bf16_trunk,
            "tf32_enabled": bool(torch.backends.cuda.matmul.allow_tf32),
            "peak_gpu_allocated_gib": round(peak_alloc_gib, 3),
            "peak_gpu_reserved_gib": round(peak_res_gib, 3),
            "lp36_online_vs_fp16cached_max_abs_diff_pp": online_vs_cached_max_diff_pp,
            "a1_recomputed_vs_saved_val_preds_max_abs_diff_pp": a1_saved_pred_max_diff_pp,
        },
        "theorem1_fp64_segment_split_positive_control": _run_theorem1_fp64_positive_control(),
        "Frozen_LP36_OnlineMatched_5Seeds": _summarize_5seed_family(lp36_runs, lp36_sal, y35, zero_mut_m, expected_seeds),
        "EndToEnd_A1_LoRA_5Seeds": _summarize_5seed_family(a1_runs, a1_sal, y35, zero_mut_m, expected_seeds),
        "Paired_LP36_vs_A1_BySeed_Comparison": {
            "n_paired_seeds": len(expected_seeds),
            "DeltaS_window_attribution_pearson_r_mean": safe_mean(c_corrs),
            "z0_adjacent_order_swap_pearson_r_mean": safe_mean(swap_corrs),
            "wt_9bzc_terminal_salience_spearman_rho_mean": safe_mean(sal_rhos),
        },
    }
    print(f"[Wave2-M2 DONE] Completed in {out['elapsed_sec']}s (peak VRAM={peak_alloc_gib:.2f} GiB)", flush=True)
    return out


# ==============================================================================
# MODULE 3: Nonparametric Marginal Common-Odds & Masked Bilinear Coupling Tests
# ==============================================================================
def _demean_masked_panel_lsqr(Y_mat: np.ndarray, ok_mask: np.ndarray, col_groups: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """Exact least-squares projection `(I - X X^+) y` removing row and column main effects on observed cells `Omega`.

    If `col_groups` is None: removes `row_u + col_dc` (`upstream + downstream_x_cond`).
    If `col_groups` (`[96]` condition index `0..5`) is given: removes `(upstream x cond) + (downstream x cond)`,
    isolating strictly `upstream x downstream` coupling free of condition-specific upstream shifts!
    """
    rows_i, cols_j = np.nonzero(ok_mask)
    n_obs = len(rows_i)
    y_vec = Y_mat[rows_i, cols_j]
    n_rows, n_cols = Y_mat.shape

    if col_groups is None:
        n_r_params = n_rows
        r_param_idx = rows_i
    else:
        n_cond = int(np.max(col_groups) + 1)
        n_r_params = n_rows * n_cond
        r_param_idx = rows_i * n_cond + col_groups[cols_j]

    data_vals = np.ones(2 * n_obs, dtype=np.float64)
    obs_idx = np.concatenate([np.arange(n_obs), np.arange(n_obs)])
    par_idx = np.concatenate([r_param_idx, n_r_params + cols_j])
    X = csr_matrix((data_vals, (obs_idx, par_idx)), shape=(n_obs, n_r_params + n_cols))

    sol = lsqr(X, y_vec, atol=1e-14, btol=1e-14, iter_lim=10000)
    res_vec = y_vec - (X @ sol[0])

    # Verify exact zero-margin conditions on X^T r
    margin_max_err = float(np.max(np.abs(X.T @ res_vec)))
    R_dense = np.zeros_like(Y_mat, dtype=np.float64)
    R_dense[rows_i, cols_j] = res_vec
    return R_dense, {
        "n_observed_cells": int(n_obs),
        "lsqr_iters": int(sol[2]),
        "max_abs_observed_margin_residual": margin_max_err,
    }


def run_module3_deletion_mechanisms() -> dict:
    print("[Wave2-M3] Running marginal common-odds deletion falsification & masked-panel LSQR spectrum...", flush=True)
    t0 = time.time()

    with np.load(PROC_DIR / "tec_u004_u019_dev_sealed.npz") as z4:
        tr_m = z4["inner_train_mask"].astype(bool)
        iv_m = z4["inner_val_mask"].astype(bool)
        bg_iv = np.flatnonzero(iv_m).astype(np.int64)
        toks_iv = z4["u004_tokens"][iv_m]

        def _f_m(mask: np.ndarray, k: str) -> np.ndarray:
            b = z4[f"{k}_bound"][mask].astype(np.float64)
            u = z4[f"{k}_unbound"][mask].astype(np.float64)
            return np.where(b + u >= 1.0, b / np.maximum(b + u, 1.0), np.nan)

        u4_0_r1, u4_0_r2 = _f_m(iv_m, "u004_500_0_rep1"), _f_m(iv_m, "u004_500_0_rep2")
        u4_1_r1, u4_1_r2 = _f_m(iv_m, "u004_500_1_rep1"), _f_m(iv_m, "u004_500_1_rep2")
        u19_0_r1, u19_0_r2 = _f_m(iv_m, "u019_500_0_rep1"), _f_m(iv_m, "u019_500_0_rep2")
        u19_1_r1, u19_1_r2 = _f_m(iv_m, "u019_500_1_rep1"), _f_m(iv_m, "u019_500_1_rep2")
        f100_0_r1, f100_0_r2 = _f_m(iv_m, "u004_100_0_rep1"), _f_m(iv_m, "u004_100_0_rep2")
        f100_1_r1, f100_1_r2 = _f_m(iv_m, "u004_100_1_rep1"), _f_m(iv_m, "u004_100_1_rep2")

        eta_c1_z0 = estimate_tube_pair_logit_offset_eta(
            _f_m(tr_m, "u019_500_0_rep1"), _f_m(tr_m, "u019_500_0_rep2"),
            _f_m(tr_m, "u004_500_0_rep1"), _f_m(tr_m, "u004_500_0_rep2"),
        )
        eta_c1_z1 = estimate_tube_pair_logit_offset_eta(
            _f_m(tr_m, "u019_500_1_rep1"), _f_m(tr_m, "u019_500_1_rep2"),
            _f_m(tr_m, "u004_500_1_rep1"), _f_m(tr_m, "u004_500_1_rep2"),
        )

    down4_idx = [p - 1 for p in [89, 92, 112, 117]]
    down_bits = (np.isin(toks_iv[:, down4_idx], [2, 3]).astype(np.int32) << np.arange(4)).sum(axis=1)
    for h_d in range(16):
        sub_after50 = toks_iv[down_bits == h_d, 50:]
        assert len(sub_after50) >= 200, f"Insufficient genotypes in downstream haplotype {h_d}: {len(sub_after50)}"
        assert np.all(sub_after50 == sub_after50[:1]), f"Unexpected sequence variation >50 nt in downstream haplotype {h_d}"

    def _within_downstream_rank1_test(
        f4_r1: np.ndarray, f4_r2: np.ndarray, f19_r1: np.ndarray, f19_r2: np.ndarray, eta_tr: float
    ) -> dict:
        per_hap = {}
        weighted_signed_lmin_raw = 0.0
        weighted_signed_lmin_cal = 0.0
        weighted_det_cb = 0.0
        tot_n = 0
        det_cb_by_hap = np.zeros(16, dtype=np.float64)

        for h_d in range(16):
            mh = (down_bits == h_d) & np.isfinite(f4_r1) & np.isfinite(f4_r2) & np.isfinite(f19_r1) & np.isfinite(f19_r2)
            nh = int(mh.sum())
            assert nh >= 100, f"Insufficient valid observations in downstream haplotype {h_d}: {nh}"
            M1 = np.stack([f19_r1[mh] * (1.0 - f4_r1[mh]), f4_r1[mh] * (1.0 - f19_r1[mh])], axis=1)
            M2 = np.stack([f19_r2[mh] * (1.0 - f4_r2[mh]), f4_r2[mh] * (1.0 - f19_r2[mh])], axis=1)
            Ch = (M1.T @ M2) / float(nh)
            Gh = 0.5 * (Ch + Ch.T)
            lmin_h = float(np.linalg.eigvalsh(Gh)[0])
            g01_c = 0.5 * (math.exp(-eta_tr) * float(Ch[0, 1]) + math.exp(eta_tr) * float(Ch[1, 0]))
            lmin_hc = float(np.linalg.eigvalsh(np.array([[Ch[0, 0], g01_c], [g01_c, Ch[1, 1]]]))[0])
            det_cb_h = float(Ch[0, 0] * Ch[1, 1] - Ch[0, 1] * Ch[1, 0])

            det_cb_by_hap[h_d] = det_cb_h
            weighted_signed_lmin_raw += nh * lmin_h  # Pool SIGNED eigenvalues before clipping!
            weighted_signed_lmin_cal += nh * lmin_hc
            weighted_det_cb += nh * det_cb_h
            tot_n += nh

            W1 = np.stack([np.ones(nh), f4_r1[mh], f19_r1[mh], f4_r1[mh] * f19_r1[mh]], axis=1)
            W2 = np.stack([np.ones(nh), f4_r2[mh], f19_r2[mh], f4_r2[mh] * f19_r2[mh]], axis=1)
            per_hap[f"down_hap_{h_d:02d}"] = {
                "n": nh,
                "unsym_cauchy_binet_det": det_cb_h,
                "signed_lambda_min_raw": lmin_h,
                "eckart_young_lb_plugin_pp": 50.0 * math.sqrt(max(0.0, lmin_h)),
                "lifted4_translation_invariant_det": float(np.linalg.det((W1.T @ W2) / float(nh))),
            }

        ok_all = np.isfinite(f4_r1) & np.isfinite(f4_r2) & np.isfinite(f19_r1) & np.isfinite(f19_r2)
        bgs = bg_iv[ok_all]
        hb = down_bits[ok_all]
        m1_all = np.stack([f19_r1[ok_all] * (1.0 - f4_r1[ok_all]), f4_r1[ok_all] * (1.0 - f19_r1[ok_all])], axis=1)
        m2_all = np.stack([f19_r2[ok_all] * (1.0 - f4_r2[ok_all]), f4_r2[ok_all] * (1.0 - f19_r2[ok_all])], axis=1)
        p00 = m1_all[:, 0] * m2_all[:, 0]
        p11 = m1_all[:, 1] * m2_all[:, 1]
        p01 = m1_all[:, 0] * m2_all[:, 1]
        p10 = m1_all[:, 1] * m2_all[:, 0]

        ua, ia = np.unique(bgs // 64, return_inverse=True)
        ub, ib = np.unique(bgs % 64, return_inverse=True)
        rng = np.random.default_rng(202641)
        det_boots = np.empty(4000, dtype=np.float64)
        ey_raw_boots = np.empty(4000, dtype=np.float64)
        ey_cal_boots = np.empty(4000, dtype=np.float64)
        H_ind = np.stack([(hb == h_d).astype(np.float64) for h_d in range(16)], axis=1)

        for st in range(0, 4000, 400):
            w = rng.exponential(1.0, size=(400, len(ua)))[:, ia] * rng.exponential(1.0, size=(400, len(ub)))[:, ib]
            wh = w @ H_ind
            g00 = ((w * p00) @ H_ind) / np.maximum(wh, 1e-12)
            g11 = ((w * p11) @ H_ind) / np.maximum(wh, 1e-12)
            g01 = ((w * p01) @ H_ind) / np.maximum(wh, 1e-12)
            g10 = ((w * p10) @ H_ind) / np.maximum(wh, 1e-12)
            dets = g00 * g11 - g01 * g10
            off_s = 0.5 * (g01 + g10)
            off_c = 0.5 * (math.exp(-eta_tr) * g01 + math.exp(eta_tr) * g10)
            tr = g00 + g11
            # Signed per-haplotype minimum eigenvalues pooled BEFORE clipping!
            lmins_s = 0.5 * (tr - np.sqrt(np.maximum(0.0, (g00 - g11) ** 2 + 4.0 * off_s * off_s)))
            lmins_c = 0.5 * (tr - np.sqrt(np.maximum(0.0, (g00 - g11) ** 2 + 4.0 * off_c * off_c)))
            wn_h = wh / np.sum(wh, axis=1, keepdims=True)
            det_boots[st : st + 400] = np.sum(wn_h * dets, axis=1)
            ey_raw_boots[st : st + 400] = 50.0 * np.sqrt(np.maximum(0.0, np.sum(wn_h * lmins_s, axis=1)))
            ey_cal_boots[st : st + 400] = 50.0 * np.sqrt(np.maximum(0.0, np.sum(wn_h * lmins_c, axis=1)))

        pooled_lmin_raw = weighted_signed_lmin_raw / float(tot_n)
        pooled_lmin_cal = weighted_signed_lmin_cal / float(tot_n)
        hoeff_pen_95 = 1.5 * math.sqrt(math.log(20.0) / (2.0 * float(tot_n)))
        pooled_lmin_lo = pooled_lmin_raw - hoeff_pen_95

        return {
            "tested_marginal_null": "logit F_019(x,z) - logit F_004(x,z) = delta_{downstream_haplotype(x), z}",
            "n_total": tot_n,
            "n_positive_unsym_det_haplotypes_of_16": int(np.sum(det_cb_by_hap > 0)),
            "weighted_mean_unsym_cauchy_binet_det": weighted_det_cb / float(tot_n),
            "weighted_mean_unsym_det_ci95": [float(np.percentile(det_boots, 2.5)), float(np.percentile(det_boots, 97.5))],
            "pooled_signed_lambda_min_raw": pooled_lmin_raw,
            "pooled_16haplotype_eckart_young_prob_rmse_lb_raw_pp": 50.0 * math.sqrt(max(0.0, pooled_lmin_raw)),
            "pooled_16haplotype_eckart_young_lb_raw_ci95_pp": [float(np.percentile(ey_raw_boots, 2.5)), float(np.percentile(ey_raw_boots, 97.5))],
            "finite_sample_one_sided95_certified_rmse_lb_pp": 50.0 * math.sqrt(max(0.0, pooled_lmin_lo)),
            "inner_train_eta_logit_offset": eta_tr,
            "offset_calibrated_pooled_eckart_young_rmse_lb_pp": 50.0 * math.sqrt(max(0.0, pooled_lmin_cal)),
            "offset_calibrated_pooled_eckart_young_lb_ci95_pp": [float(np.percentile(ey_cal_boots, 2.5)), float(np.percentile(ey_cal_boots, 97.5))],
            "per_downstream_haplotype": per_hap,
        }

    c1_z0 = _within_downstream_rank1_test(u4_0_r1, u4_0_r2, u19_0_r1, u19_0_r2, eta_c1_z0)
    c1_z1 = _within_downstream_rank1_test(u4_1_r1, u4_1_r2, u19_1_r1, u19_1_r2, eta_c1_z1)

    # 2. Test C2: Per-background 16-loop unsymmetrized Cauchy-Binet & signed-pooled lambda_min test on U015 x U016
    with np.load(PROC_DIR / "tec_u015_u016_dev_sealed.npz") as sz:
        tr15 = sz["inner_train_mask"].astype(bool)
        iv15 = sz["inner_val_mask"].astype(bool)
        bg15_iv = sz["bg15_id"][iv15].reshape(-1, 16)[:, 0].astype(np.int64)

        def _f15(mask: np.ndarray, k: str) -> np.ndarray:
            b = sz[f"{k}_bound"][mask].astype(np.float64)
            u = sz[f"{k}_unbound"][mask].astype(np.float64)
            return np.where(b + u >= 1.0, b / np.maximum(b + u, 1.0), np.nan).reshape(-1, 16)

        u15_0_r1, u15_0_r2 = _f15(iv15, "u015_100_0_rep1"), _f15(iv15, "u015_100_0_rep2")
        u15_1_r1, u15_1_r2 = _f15(iv15, "u015_100_1_rep1"), _f15(iv15, "u015_100_1_rep2")
        u16_0_r1, u16_0_r2 = _f15(iv15, "u016_100_0_rep1"), _f15(iv15, "u016_100_0_rep2")
        u16_1_r1, u16_1_r2 = _f15(iv15, "u016_100_1_rep1"), _f15(iv15, "u016_100_1_rep2")

        eta_c2_z0 = estimate_tube_pair_logit_offset_eta(
            _f15(tr15, "u016_100_0_rep1").ravel(), _f15(tr15, "u016_100_0_rep2").ravel(),
            _f15(tr15, "u015_100_0_rep1").ravel(), _f15(tr15, "u015_100_0_rep2").ravel(),
        )
        eta_c2_z1 = estimate_tube_pair_logit_offset_eta(
            _f15(tr15, "u016_100_1_rep1").ravel(), _f15(tr15, "u016_100_1_rep2").ravel(),
            _f15(tr15, "u015_100_1_rep1").ravel(), _f15(tr15, "u015_100_1_rep2").ravel(),
        )

    def _per_bg_16loop_rank1_test(
        f0_r1: np.ndarray, f0_r2: np.ndarray, f1_r1: np.ndarray, f1_r2: np.ndarray, eta_tr: float
    ) -> dict:
        ok = np.isfinite(f0_r1) & np.isfinite(f0_r2) & np.isfinite(f1_r1) & np.isfinite(f1_r2)
        cnt = ok.sum(axis=1)
        hist = {str(k): int(np.sum(cnt == k)) for k in range(17) if int(np.sum(cnt == k)) > 0}

        m1_0 = np.where(ok, f1_r1 * (1.0 - f0_r1), 0.0)
        m1_1 = np.where(ok, f0_r1 * (1.0 - f1_r1), 0.0)
        m2_0 = np.where(ok, f1_r2 * (1.0 - f0_r2), 0.0)
        m2_1 = np.where(ok, f0_r2 * (1.0 - f1_r2), 0.0)

        cn = np.maximum(cnt.astype(np.float64), 1.0)
        g00 = (m1_0 * m2_0).sum(axis=1) / cn
        g11 = (m1_1 * m2_1).sum(axis=1) / cn
        g01 = (m1_0 * m2_1).sum(axis=1) / cn
        g10 = (m1_1 * m2_0).sum(axis=1) / cn
        det_cb_bg = g00 * g11 - g01 * g10
        off_s = 0.5 * (g01 + g10)
        off_c = 0.5 * (math.exp(-eta_tr) * g01 + math.exp(eta_tr) * g10)
        tr = g00 + g11
        lmin_raw_bg = 0.5 * (tr - np.sqrt(np.maximum(0.0, (g00 - g11) ** 2 + 4.0 * off_s * off_s)))
        lmin_cal_bg = 0.5 * (tr - np.sqrt(np.maximum(0.0, (g00 - g11) ** 2 + 4.0 * off_c * off_c)))

        def _sub_summary(mask_bg: np.ndarray, weighted: bool) -> dict:
            n_b = int(mask_bg.sum())
            w_bg = cn[mask_bg] if weighted else None
            det_ci = crossed_block_mean_ci(det_cb_bg[mask_bg], bg15_iv[mask_bg], weights_by_bg=w_bg)
            lmin_raw_ci = crossed_block_mean_ci(lmin_raw_bg[mask_bg], bg15_iv[mask_bg], weights_by_bg=w_bg)
            lmin_cal_ci = crossed_block_mean_ci(lmin_cal_bg[mask_bg], bg15_iv[mask_bg], weights_by_bg=w_bg)
            # Background-level conservative Hoeffding bound (N = n_backgrounds independent background blocks!)
            hoeff_bg = 1.5 * math.sqrt(math.log(20.0) / (2.0 * max(1.0, float(n_b))))
            est_raw = lmin_raw_ci["estimate"] or 0.0
            est_cal = lmin_cal_ci["estimate"] or 0.0
            return {
                "n_independent_backgrounds": n_b,
                "n_total_valid_loop_rows": int(cnt[mask_bg].sum()),
                "unsym_cauchy_binet_det_ci95": det_ci,
                "pooled_signed_lambda_min_raw_ci95": lmin_raw_ci,
                "eckart_young_prob_rmse_lb_raw_plugin_pp": 50.0 * math.sqrt(max(0.0, est_raw)),
                "eckart_young_lb_raw_ci95_pp": [
                    50.0 * math.sqrt(max(0.0, lmin_raw_ci["ci95_lo"] or 0.0)),
                    50.0 * math.sqrt(max(0.0, lmin_raw_ci["ci95_hi"] or 0.0)),
                ],
                "background_level_one_sided95_certified_rmse_lb_pp": 50.0 * math.sqrt(max(0.0, est_raw - hoeff_bg)),
                "offset_calibrated_eckart_young_rmse_lb_pp": 50.0 * math.sqrt(max(0.0, est_cal)),
                "offset_calibrated_eckart_young_lb_ci95_pp": [
                    50.0 * math.sqrt(max(0.0, lmin_cal_ci["ci95_lo"] or 0.0)),
                    50.0 * math.sqrt(max(0.0, lmin_cal_ci["ci95_hi"] or 0.0)),
                ],
            }

        return {
            "tested_marginal_null": "logit F_016(x,j,z) - logit F_015(x,j,z) = delta_{x,z} across P2 loops j=0..15",
            "inner_train_eta_logit_offset": eta_tr,
            "valid_loops_per_background_histogram": hist,
            "primary_cnt_ge_8_loop_weighted": _sub_summary(cnt >= 8, weighted=True),
            "complete_16_of_16_loops_sensitivity": _sub_summary(cnt == 16, weighted=False),
        }

    c2_z0 = _per_bg_16loop_rank1_test(u15_0_r1, u15_0_r2, u16_0_r1, u16_0_r2, eta_c2_z0)
    c2_z1 = _per_bg_16loop_rank1_test(u15_1_r1, u15_1_r2, u16_1_r1, u16_1_r2, eta_c2_z1)

    # 3. Test C3: Exact Observed-Cell LSQR Demeaned Spectrum on Masked Factorial `Upstream x (Downstream x Condition)` Panel
    up11_idx = [p - 1 for p in POS_15[:11]]
    up_bits = (np.isin(toks_iv[:, up11_idx], [2, 3]).astype(np.int32) << np.arange(11)).sum(axis=1)
    uniq_up, inv_up = np.unique(up_bits, return_inverse=True)
    n_up = len(uniq_up)

    Y1_mat = np.full((n_up, 16 * 6), np.nan, dtype=np.float64)
    Y2_mat = np.full((n_up, 16 * 6), np.nan, dtype=np.float64)
    filled_cell = np.zeros((n_up, 16), dtype=bool)
    c_r1 = [u4_0_r1, u4_1_r1, f100_0_r1, f100_1_r1, u19_0_r1, u19_1_r1]
    c_r2 = [u4_0_r2, u4_1_r2, f100_0_r2, f100_1_r2, u19_0_r2, u19_1_r2]
    for row_i in range(len(toks_iv)):
        u_i = int(inv_up[row_i])
        d_i = int(down_bits[row_i])
        assert not filled_cell[u_i, d_i], f"Duplicate (upstream={u_i}, downstream={d_i}) cell in inner_val!"
        filled_cell[u_i, d_i] = True
        for c_k in range(6):
            Y1_mat[u_i, d_i * 6 + c_k] = c_r1[c_k][row_i] * 100.0
            Y2_mat[u_i, d_i * 6 + c_k] = c_r2[c_k][row_i] * 100.0

    ok_m = np.isfinite(Y1_mat) & np.isfinite(Y2_mat)
    col_cond_groups = np.tile(np.arange(6, dtype=np.int64), 16)

    def _spectral_summary(col_grp: np.ndarray | None) -> dict:
        R1, diag1 = _demean_masked_panel_lsqr(Y1_mat, ok_m, col_groups=col_grp)
        R2, diag2 = _demean_masked_panel_lsqr(Y2_mat, ok_m, col_groups=col_grp)
        assert diag1["max_abs_observed_margin_residual"] < 1e-9 and diag2["max_abs_observed_margin_residual"] < 1e-9
        cov96 = 0.5 * ((R1.T @ R2) + (R2.T @ R1)) / float(max(1, int(ok_m.sum())))
        eig96 = np.sort(np.linalg.eigvalsh(cov96))[::-1]
        pos_sum = float(np.sum(np.maximum(eig96, 0.0)))
        return {
            "n_observed_cells": int(ok_m.sum()),
            "max_margin_residual_pp": max(diag1["max_abs_observed_margin_residual"], diag2["max_abs_observed_margin_residual"]),
            "signed_trace_interaction_ms_pp2": float(np.sum(eig96)),
            "top8_cross_replicate_eigenvalues_pp2": [float(x) for x in eig96[:8]],
            "bottom4_negative_tail_noise_check_pp2": [float(x) for x in eig96[-4:]],
            "descriptive_positive_spectrum_cumulative_share_pct": {
                f"rank_{r}": 100.0 * float(np.sum(np.maximum(eig96[:r], 0.0))) / max(pos_sum, 1e-12)
                for r in [1, 2, 3, 4, 5, 6]
            },
        }

    print(f"[Wave2-M3 DONE] Completed in {time.time() - t0:.1f}s", flush=True)
    return {
        "elapsed_sec": round(time.time() - t0, 2),
        "C1_DownstreamFixed_16Haplotypes_U004xU019_MarginalCommonOdds": {
            "z0_apo_500uM": c1_z0,
            "z1_holo_500uM": c1_z1,
        },
        "C2_PerBackground_16Loop_U015xU016_MarginalCommonOdds": {
            "z0_apo_100uM": c2_z0,
            "z1_holo_100uM": c2_z1,
        },
        "C3_ObservedCell_LSQR_Upstream_x_DownstreamCondition_Spectrum": {
            "n_unique_upstream_haplotypes": int(n_up),
            "row_plus_col_additive_removed": _spectral_summary(None),
            "strict_upstream_by_cond_plus_downstream_by_cond_removed": _spectral_summary(col_cond_groups),
        },
    }


# ==============================================================================
# MODULE 4: Restricted Boolean Fourier / Walsh-Hadamard Epistasis Hierarchy
# ==============================================================================
def run_module4_restricted_walsh() -> dict:
    print("[Wave2-M4] Running exact FP64 QR restricted Boolean polynomial / Walsh epistasis hierarchy...", flush=True)
    t0 = time.time()
    with np.load(PROC_DIR / "tec_u004_u019_dev_sealed.npz") as z:
        dev_m = z["train_dev_mask"].astype(bool)
        iv_full = z["inner_val_mask"].astype(bool)
        iv_loc = iv_full[dev_m]
        dev_bg_expected = np.flatnonzero(dev_m).astype(np.int64)
        toks_iv = z["u004_tokens"][iv_full]

        def _f1(k: str) -> np.ndarray:
            b = z[f"{k}_bound"][iv_full].astype(np.float64)
            u = z[f"{k}_unbound"][iv_full].astype(np.float64)
            return np.where(b + u >= 1.0, b / np.maximum(b + u, 1.0), np.nan)

        s500_r1 = (_f1("u004_500_1_rep1") - _f1("u004_500_0_rep1")) * 100.0
        s500_r2 = (_f1("u004_500_1_rep2") - _f1("u004_500_0_rep2")) * 100.0
        s100_r1 = (_f1("u004_100_1_rep1") - _f1("u004_100_0_rep1")) * 100.0
        s100_r2 = (_f1("u004_100_1_rep2") - _f1("u004_100_0_rep2")) * 100.0

    ds_r1 = s100_r1 - s500_r1
    ds_r2 = s100_r2 - s500_r2
    ok = np.isfinite(ds_r1) & np.isfinite(ds_r2)
    n_v = int(ok.sum())
    assert n_v >= 576, f"Insufficient valid genotypes n_v={n_v} < 576 for degree-3 Walsh QR"

    x15 = np.where(np.isin(toks_iv[ok][:, [p - 1 for p in POS_15]], [2, 3]), 1.0, -1.0).astype(np.float64)
    cols_0 = [np.ones(n_v, dtype=np.float64)]
    cols_1 = [x15[:, i] for i in range(15)]
    cols_2 = [x15[:, i] * x15[:, j] for i in range(15) for j in range(i + 1, 15)]
    cols_3 = [x15[:, i] * x15[:, j] * x15[:, k] for i in range(15) for j in range(i + 1, 15) for k in range(j + 1, 15)]
    Phi = np.column_stack(cols_0 + cols_1 + cols_2 + cols_3)
    assert Phi.shape == (n_v, 576)

    Q, R = np.linalg.qr(Phi, mode="reduced")
    diag_abs = np.abs(np.diag(R))
    min_r_diag = float(np.min(diag_abs))
    cond_r = float(np.linalg.cond(R))
    ortho_err = float(np.max(np.abs(Q.T @ Q - np.eye(576))))
    assert min_r_diag > 1.0, f"Rank deficiency in restricted Walsh design up to degree 3: min |R_ii| = {min_r_diag}"

    slices = {
        "deg0_mean": slice(0, 1),
        "deg1_additive": slice(1, 16),
        "deg2_pairwise": slice(16, 121),
        "deg3_cubic": slice(121, 576),
    }

    lbl_meta = _load_stage2_model_labels()
    s2_npz = np.load(RES_DIR / "stage2_val_predictions.npz")
    assert np.array_equal(s2_npz["dev_bg_id"].astype(np.int64), dev_bg_expected)
    assert np.array_equal(s2_npz["inner_val_mask"].astype(bool), iv_loc)

    model_specs = [
        ("Rung0_Pure", "p_rung0_pure_inner"),
        ("Rung0_NTPShift", "p_rung0_inner"),
        ("K2_irr_B16", "p_k2_irr_inner"),
        ("K2_rev_B16", "p_k2_rev_inner"),
        ("K3_Chronological_Frozen_B16", "p_k3_rev_inner"),
        ("K3_FixedOp_Integrated_B16", "p_fixedop_k3_integrated"),
        ("K3_FixedOp_Reversed_B16", "p_fixedop_k3_reversed"),
        ("K3_Static134_G1_B8", "p_causality_g1_static"),
        ("K3_RetrainedReversed_G7_B8", "p_causality_g7_reversed"),
        ("K4_dir_Frozen_B16", "p_k4_gen_inner"),
        ("B0_1D_Only_K3", "p_b0_inner"),
        ("B8_Frozen_K3", "p_b8_inner"),
        ("RandomInit_Scratch_K3_B8", "p_random_scratch_inner"),
        (lbl_meta["finalist_single"], "p_finalist_single_inner"),
        (lbl_meta["finalist_5seed"], "p_finalist_5seed_ens_inner"),
        ("FM_BlackBox_Frozen", "p_fm_blackbox_inner"),
        ("MLP15_BlackBox", "p_mlp15_inner"),
    ]

    def _analyze_observable(y1: np.ndarray, y2: np.ndarray, extract_fn) -> dict:
        # Primary raw projections WITHOUT half-difference shift (nonconstant orthogonal increments already annihilate global shifts!)
        c1 = Q.T @ y1
        c2 = Q.T @ y2
        y1_gt3 = y1 - Q @ c1
        y2_gt3 = y2 - Q @ c2

        sig_energy = {}
        for k_lbl, sl in slices.items():
            sig_energy[k_lbl] = float(np.dot(c1[sl], c2[sl]) / float(n_v))
        sig_energy["deg_ge4_higher_order"] = float(np.dot(y1_gt3, y2_gt3) / float(n_v))
        tot_e = float(np.dot(y1, y2) / float(n_v))
        parseval_sig_err = abs(sum(sig_energy.values()) - tot_e)
        var_e = tot_e - sig_energy["deg0_mean"]

        hd = 0.5 * float(np.mean(y1 - y2))
        deg0_hd_sensitivity_pp2 = sig_energy["deg0_mean"] + hd * hd

        sig_shares_of_variance_pct = {
            k_lbl: (100.0 * val / var_e if var_e > 1e-6 else None)
            for k_lbl, val in sig_energy.items()
            if k_lbl != "deg0_mean"
        }

        models_out = {}
        max_parseval_risk_err = 0.0
        for lbl, mk in model_specs:
            if mk not in s2_npz:
                continue
            p_raw = np.asarray(s2_npz[mk], dtype=np.float64)
            assert p_raw.shape == (len(iv_loc), 7)
            pm_iv = p_raw[iv_loc]
            if not np.isfinite(pm_iv).all():
                raise FloatingPointError(f"Nonfinite predictions in {mk}")
            m_vec = extract_fn(pm_iv)[ok] * 100.0
            cm = Q.T @ m_vec
            m_gt3 = m_vec - Q @ cm

            deg_res = {}
            sum_rk = 0.0
            for k_lbl, sl in slices.items():
                rk = float(np.dot(cm[sl] - c1[sl], cm[sl] - c2[sl]) / float(n_v))
                ek = sig_energy[k_lbl]
                sum_rk += rk
                deg_res[k_lbl] = {
                    "latent_mse_pp2": rk,
                    "signed_signal_gain_pp2": ek - rk,
                    "plugin_explained_fraction": (1.0 - rk / ek) if ek > 1e-3 else None,
                }
            r_gt3 = float(np.dot(m_gt3 - y1_gt3, m_gt3 - y2_gt3) / float(n_v))
            e_gt3 = sig_energy["deg_ge4_higher_order"]
            sum_rk += r_gt3
            deg_res["deg_ge4_higher_order"] = {
                "latent_mse_pp2": r_gt3,
                "signed_signal_gain_pp2": e_gt3 - r_gt3,
                "plugin_explained_fraction": (1.0 - r_gt3 / e_gt3) if e_gt3 > 1e-3 else None,
            }
            r_tot = float(np.dot(m_vec - y1, m_vec - y2) / float(n_v))
            max_parseval_risk_err = max(max_parseval_risk_err, abs(sum_rk - r_tot))
            r_nonconst = r_tot - deg_res["deg0_mean"]["latent_mse_pp2"]
            models_out[lbl] = {
                "total_raw_latent_mse_pp2": r_tot,
                "total_clipped_sqrt_latent_mse_pp": math.sqrt(max(0.0, r_tot)),
                "nonconstant_signed_signal_gain_pp2": var_e - r_nonconst,
                "nonconstant_plugin_r2_latent": (1.0 - r_nonconst / var_e) if var_e > 1e-3 else None,
                "by_degree": deg_res,
            }

        return {
            "n_valid_genotypes": n_v,
            "total_raw_cross_replicate_signal_ms_pp2": tot_e,
            "nonconstant_cross_replicate_signal_var_pp2": var_e,
            "deg0_half_diff_offset_sensitivity_pp2": deg0_hd_sensitivity_pp2,
            "parseval_signal_sum_abs_err": parseval_sig_err,
            "parseval_model_risk_max_abs_err": max_parseval_risk_err,
            "signal_energy_by_degree_pp2": sig_energy,
            "nonconstant_variance_share_by_degree_pct": sig_shares_of_variance_pct,
            "models": models_out,
        }

    res_ds = _analyze_observable(ds_r1[ok], ds_r2[ok], lambda p: (p[:, 6] - p[:, 5]) - (p[:, 4] - p[:, 0]))
    res_s500 = _analyze_observable(s500_r1[ok], s500_r2[ok], lambda p: p[:, 4] - p[:, 0])
    res_s100 = _analyze_observable(s100_r1[ok], s100_r2[ok], lambda p: p[:, 6] - p[:, 5])
    s2_npz.close()

    print(f"[Wave2-M4 DONE] Completed in {time.time() - t0:.1f}s", flush=True)
    return {
        "elapsed_sec": round(time.time() - t0, 2),
        "exploratory_governance_note": "Restricted orthogonal polynomial increments V_k cap V_{k-1}^perp on inner_val empirical measure.",
        "qr_numerical_health": {
            "n_valid_genotypes": n_v,
            "basis_dim_up_to_deg3": 576,
            "higher_order_complement_dim": n_v - 576,
            "min_abs_R_diag": min_r_diag,
            "R_condition_number": cond_r,
            "max_orthonormality_err": ortho_err,
        },
        "DeltaS_kinetic_switching_shift": res_ds,
        "S500_fast_switching_amplitude": res_s500,
        "S100_slow_switching_amplitude": res_s100,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-cpu", action="store_true", help="Allow CPU fallback (disabled by default on GPU workers)")
    args = parser.parse_args()

    t0 = time.time()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError("CUDA GPU required for Wave 2 M2 seed audit (pass --allow-cpu only for explicit non-GPU testing)")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Match exact locked Stage S2 precision policy (`tf32_enabled=True, use_bf16_trunk=False`)
    ckpt_locked = CKPT_DIR / "locked_s2_prefix_ctmc.pt"
    cfg_lk = (
        torch.load(ckpt_locked, map_location="cpu", weights_only=True)["config"]
        if ckpt_locked.exists()
        else {"tf32_enabled": True, "use_bf16_trunk": False}
    )
    tf32_on = bool(cfg_lk.get("tf32_enabled", True))
    use_bf16_trunk = bool(cfg_lk.get("use_bf16_trunk", False))
    torch.backends.cuda.matmul.allow_tf32 = tf32_on
    torch.backends.cudnn.allow_tf32 = tf32_on

    payload: dict = {
        "diagnostic": "WAVE2_CURIOSITY_PHYSICS_IMPOSSIBILITY_IDENTIFIABILITY_AND_WALSH_SUITE",
        "governance_note": (
            "Post-hoc development-set scientific discovery experiments strictly using locked Stage S2/S3A/S3B "
            "checkpoints and inner_train/inner_val splits. Zero Stage S4 outer-test labels accessed; "
            "zero locked artifacts modified."
        ),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "status": "IN_PROGRESS",
    }

    if OUT_JSON.exists():
        try:
            prev = json.loads(OUT_JSON.read_text())
            if isinstance(prev, dict) and prev.get("diagnostic") == "WAVE2_CURIOSITY_PHYSICS_IMPOSSIBILITY_IDENTIFIABILITY_AND_WALSH_SUITE":
                payload = prev
                payload["status"] = "IN_PROGRESS"
        except Exception:
            pass

    if "M0_Wave1_ArmResolved_ReAudit_and_LatentRisk" not in payload:
        payload["M0_Wave1_ArmResolved_ReAudit_and_LatentRisk"] = run_module0_wave1_reaudit()
        save_incremental(payload)
    else:
        print("[Wave2-M0] Resumed cached M0 from posthoc_curiosity_wave2.json", flush=True)

    if "M1_ClockRestrictions_Jensen_and_CauchyBinet" not in payload:
        payload["M1_ClockRestrictions_Jensen_and_CauchyBinet"] = run_module1_clock_restrictions()
        save_incremental(payload)
    else:
        print("[Wave2-M1] Resumed cached M1 from posthoc_curiosity_wave2.json", flush=True)

    payload["M2_FiveSeed_Identifiability_Compensation_and_Susceptibility"] = run_module2_seed_identifiability(
        device, use_bf16_trunk=use_bf16_trunk
    )
    save_incremental(payload)

    payload["M3_DeletionMechanisms_NonLocality_and_SigmoidFalsification"] = run_module3_deletion_mechanisms()
    save_incremental(payload)

    payload["M4_RestrictedWalsh_BooleanFourier_EpistasisHierarchy"] = run_module4_restricted_walsh()
    payload["status"] = "COMPLETE"
    payload["total_elapsed_sec"] = round(time.time() - t0, 2)
    save_incremental(payload)
    print(f"[WAVE2 COMPLETE] Wrote {OUT_JSON} ({payload['total_elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
