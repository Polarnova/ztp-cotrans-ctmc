"""Primary 15-position benchmarks, withheld-condition (H1/H2) holdouts, and K/J/order ablations (Sections 3.1-3.2)."""
from __future__ import annotations

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from scipy.stats import spearmanr
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJ_ROOT = Path(__file__).resolve().parents[1]
if str(PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJ_ROOT))

from src.prefix_ctmc import (  # noqa: E402
    RibonanzaBackbone,
    PrefixCTMCModel,
    UniversalKineticDecoder,
    beta_binomial_nll_fp64,
    chen_student_t_nll_fp64,
    safe_logit,
)

MODEL_DIR = PROJ_ROOT / "models/ribonanzanet_pretrained"
PROC_DIR = PROJ_ROOT / "data/processed"
SPLIT_DIR = PROJ_ROOT / "data/canonical_split"
RES_DIR = PROJ_ROOT / "results"
CKPT_DIR = PROJ_ROOT / "checkpoints"
CACHE_DIR = Path("/content/frozen_cache") if Path("/content").exists() else (PROJ_ROOT / "_frozen_cache_tmp")

POS_15 = [16, 17, 18, 19, 24, 27, 43, 44, 46, 49, 50, 89, 92, 112, 117]
BLOCK_A_IDX = [0, 1, 2, 3, 6, 7, 8, 9, 10]
BLOCK_B_IDX = [4, 5, 11, 12, 13, 14]
GRID7 = (20, 40, 60, 80, 100, 120, 134)
GRID_HUMAN3 = (62, 105, 122, 134)
TOK_MAP = {"A": 0, "C": 1, "G": 2, "U": 3}


def make_adaptive_prefix_grid(seq_len: int) -> tuple[int, ...]:
    cuts = [ell for ell in range(20, seq_len, 20)]
    if not cuts or cuts[-1] != seq_len:
        cuts.append(seq_len)
    if len(cuts) == 1:
        cuts = [max(4, seq_len // 2), seq_len]
    return tuple(cuts)


FROZEN_SPLIT_SHA256 = "9873887ffd585f02c152255814fada404496cbd7c5b4bbd36e03322bb35b788c"


def verify_canonical_split_metadata() -> dict:
    meta_path = SPLIT_DIR / "metadata.json"
    meta = json.loads(meta_path.read_text())
    if meta.get("frozen_split_sha256") != FROZEN_SPLIT_SHA256:
        raise RuntimeError(f"Canonical split SHA256 mismatch: {meta.get('frozen_split_sha256')} != {FROZEN_SPLIT_SHA256}")
    return meta


def load_stage2_dev_only(device: torch.device) -> dict:
    """Load strictly the 24,576 `train_dev` rows (`outer_test` 8,192 rows are verified `-1` and discarded)."""
    meta = verify_canonical_split_metadata()
    with np.load(PROC_DIR / "tec_u004_u019_dev_sealed.npz") as z:
        inner_train_full = z["inner_train_mask"].astype(bool)
        inner_val_full = z["inner_val_mask"].astype(bool)
        train_dev_full = z["train_dev_mask"].astype(bool)
        outer_test_full = z["outer_test_mask"].astype(bool)
        unseen_96_full = z["unseen_96_val_mask"].astype(bool)
        anchor32_bg = z["anchor32_inner_train_idx"].astype(np.int64)

        if int(inner_train_full.sum()) != 16384 or int(inner_val_full.sum()) != 8192 or int(outer_test_full.sum()) != 8192:
            raise RuntimeError("Canonical U004 split cardinality mismatch")
        if np.any(inner_train_full & inner_val_full):
            raise RuntimeError("inner_train and inner_val overlap!")
        if np.any(train_dev_full & outer_test_full) or not np.array_equal(train_dev_full, inner_train_full | inner_val_full):
            raise RuntimeError("train_dev / outer_test partition violation")
        if int(train_dev_full.sum()) != 24576:
            raise RuntimeError("train_dev cardinality != 24,576")

        rxn_names = [
            "u004_500_0_rep1", "u004_500_0_rep2",
            "u004_500_0p031_rep1", "u004_500_0p100_rep1", "u004_500_0p316_rep1",
            "u004_500_1_rep1", "u004_500_1_rep2",
            "u004_100_0_rep1", "u004_100_0_rep2",
            "u004_100_1_rep1", "u004_100_1_rep2",
        ]
        b_full_list, u_full_list = [], []
        for rn in rxn_names:
            b_arr = z[f"{rn}_bound"]
            u_arr = z[f"{rn}_unbound"]
            if not (np.all(b_arr[outer_test_full] == -1) and np.all(u_arr[outer_test_full] == -1)):
                raise RuntimeError(f"Outer-test seal violated on {rn}")
            if np.any(b_arr[train_dev_full] < 0) or np.any(u_arr[train_dev_full] < 0):
                raise RuntimeError(f"Negative count in development cohort on {rn}")
            b_full_list.append(b_arr)
            u_full_list.append(u_arr)

        # Compact immediately to the 24,576 development rows ONLY!
        dev_bg_id = np.flatnonzero(train_dev_full).astype(np.int32)
        bg_to_local = np.full(32768, -1, dtype=np.int32)
        bg_to_local[dev_bg_id] = np.arange(len(dev_bg_id), dtype=np.int32)

        toks_dev_np = np.ascontiguousarray(z["u004_tokens"][dev_bg_id])
        gid_80_dev = np.ascontiguousarray(z["u004_prefix_gid_80"][dev_bg_id])

    inner_train_local = inner_train_full[dev_bg_id]
    inner_val_local = inner_val_full[dev_bg_id]
    unseen_96_local = unseen_96_full[dev_bg_id]
    anchor32_local = bg_to_local[anchor32_bg]
    if len(anchor32_local) != 32 or len(np.unique(anchor32_local)) != 32 or not np.all(inner_train_local[anchor32_local]):
        raise RuntimeError("32 canonical anchors failed inner_train membership check")

    b_dev_np = np.stack([b[dev_bg_id] for b in b_full_list], axis=1).astype(np.int32)
    u_dev_np = np.stack([u[dev_bg_id] for u in u_full_list], axis=1).astype(np.int32)

    toks_dev = torch.tensor(toks_dev_np, dtype=torch.long, device=device)
    bound11 = torch.tensor(b_dev_np, dtype=torch.int32, device=device)
    unbound11 = torch.tensor(u_dev_np, dtype=torch.int32, device=device)

    rxn_to_cond = torch.tensor([0, 0, 1, 2, 3, 4, 4, 5, 5, 6, 6], dtype=torch.long, device=device)
    z_cond7 = torch.tensor([0.0, 0.0316, 0.100, 0.316, 1.0, 0.0, 1.0], dtype=torch.float64, device=device)
    slow_cond7 = torch.tensor([False, False, False, False, False, True, True], dtype=torch.bool, device=device)

    p_obs7_np = np.full((len(dev_bg_id), 7), np.nan, dtype=np.float64)
    cond_rxns = {0: (0, 1), 1: (2,), 2: (3,), 3: (4,), 4: (5, 6), 5: (7, 8), 6: (9, 10)}
    zero_depth_counts = {}
    for c_i, r_tup in cond_rxns.items():
        b_sum = sum(b_dev_np[:, r].astype(np.float64) for r in r_tup)
        u_sum = sum(u_dev_np[:, r].astype(np.float64) for r in r_tup)
        n_sum = b_sum + u_sum
        zero_depth_counts[f"cond_{c_i}"] = int(np.sum(n_sum < 1.0))
        p_obs7_np[:, c_i] = np.where(n_sum >= 1.0, b_sum / np.maximum(n_sum, 1.0), np.nan)

    p_obs7 = torch.tensor(p_obs7_np, dtype=torch.float64, device=device)
    x15_pm1 = np.where(np.isin(toks_dev_np[:, [p - 1 for p in POS_15]], [2, 3]), 1.0, -1.0).astype(np.float64)

    return {
        "n_dev": len(dev_bg_id),
        "dev_bg_id": dev_bg_id,
        "split_sha256": meta.get("frozen_split_sha256", "verified"),
        "zero_depth_dev_audit": zero_depth_counts,
        "tokens": toks_dev,
        "tokens_cpu": toks_dev_np,
        "x15_pm1": x15_pm1,
        "inner_train_mask": inner_train_local,
        "inner_val_mask": inner_val_local,
        "train_dev_mask": np.ones(len(dev_bg_id), dtype=bool),
        "unseen_96_val_mask": unseen_96_local,
        "inner_train_idx": np.flatnonzero(inner_train_local),
        "inner_val_idx": np.flatnonzero(inner_val_local),
        "train_dev_idx": np.arange(len(dev_bg_id), dtype=np.int64),
        "anchor32_idx": anchor32_local.astype(np.int64),
        "bound11": bound11,
        "unbound11": unbound11,
        "p_obs7": p_obs7,
        "p_obs7_np": p_obs7_np,
        "rxn_to_cond": rxn_to_cond,
        "z_cond7": z_cond7,
        "slow_cond7": slow_cond7,
        "gid_80": gid_80_dev,
    }


def build_epistasis_squares_compact(x15_pm1: np.ndarray, subset_mask: np.ndarray) -> dict[str, np.ndarray]:
    """Enumerate exact double-mutant squares `(r00, r10, r01, r11)` in compact indices where all 4 lie in `subset_mask`."""
    bits = ((x15_pm1 > 0).astype(np.int32) << np.arange(15)).sum(axis=1)
    bit_to_row = np.full(32768, -1, dtype=np.int32)
    valid_rows = np.flatnonzero(subset_mask)
    bit_to_row[bits[valid_rows]] = valid_rows.astype(np.int32)

    squares = {"within_A": [], "within_B": [], "cross": []}
    set_a = set(BLOCK_A_IDX)
    all_bits = np.arange(32768, dtype=np.int32)
    r00_all = bit_to_row[all_bits]

    for i in range(15):
        bi = 1 << i
        for j in range(i + 1, 15):
            bj = 1 << j
            kind = "within_A" if (i in set_a and j in set_a) else ("within_B" if (i not in set_a and j not in set_a) else "cross")
            ref_ok = ((all_bits & bi) == 0) & ((all_bits & bj) == 0) & (r00_all >= 0)
            b_ref = all_bits[ref_ok]
            r00 = r00_all[ref_ok]
            r10 = bit_to_row[b_ref | bi]
            r01 = bit_to_row[b_ref | bj]
            r11 = bit_to_row[b_ref | bi | bj]
            ok4 = (r10 >= 0) & (r01 >= 0) & (r11 >= 0)
            if np.any(ok4):
                squares[kind].append(np.stack([r00[ok4], r10[ok4], r01[ok4], r11[ok4]], axis=1))

    return {
        k: (np.concatenate(v, axis=0).astype(np.int32) if v else np.empty((0, 4), dtype=np.int32))
        for k, v in squares.items()
    }


def safe_prob_metrics(pred: np.ndarray, obs: np.ndarray) -> dict:
    """Finite-support probability RMSE (pp), R^2, and Spearman rho (fails loudly on nonfinite predictions)."""
    pred = np.asarray(pred, dtype=np.float64)
    obs = np.asarray(obs, dtype=np.float64)
    if pred.shape != obs.shape:
        raise ValueError(f"Shape mismatch: {pred.shape} vs {obs.shape}")
    valid = np.isfinite(obs)
    if not valid.any():
        return {"n": 0, "rmse_pp": None, "r2": None, "spearman_rho": None}
    if not np.isfinite(pred[valid]).all():
        raise FloatingPointError("Nonfinite model prediction encountered at evaluable observation")
    p = pred[valid]
    y = obs[valid]
    sse = float(np.square(p - y).sum())
    sst = float(np.square(y - y.mean()).sum())
    has_var = bool(np.ptp(y) > 1e-12 and sst > 1e-12 * len(y))
    rho = float(spearmanr(p, y).statistic) if (len(y) > 2 and has_var and np.ptp(p) > 1e-12) else None
    return {
        "n": int(valid.sum()),
        "rmse_pp": float(100.0 * math.sqrt(sse / len(y))),
        "r2": float(1.0 - sse / sst) if has_var else None,
        "spearman_rho": rho,
    }


def evaluate_predictions_comprehensive(
    p_pred7: np.ndarray,
    data: dict,
    eval_mask: np.ndarray,
    val_squares: dict[str, np.ndarray] | None = None,
) -> dict:
    obs = data["p_obs7_np"]
    pred = np.asarray(p_pred7, dtype=np.float64)
    ep_cols = [0, 4, 5, 6]
    mid_cols = [1, 2, 3]

    ep_m = safe_prob_metrics(pred[eval_mask][:, ep_cols], obs[eval_mask][:, ep_cols])
    mid_m = safe_prob_metrics(pred[eval_mask][:, mid_cols], obs[eval_mask][:, mid_cols])
    all7_m = safe_prob_metrics(pred[eval_mask], obs[eval_mask])
    slow2_m = safe_prob_metrics(pred[eval_mask][:, [5, 6]], obs[eval_mask][:, [5, 6]])

    u96_mask = eval_mask & data["unseen_96_val_mask"]
    u96_m = safe_prob_metrics(pred[u96_mask][:, ep_cols], obs[u96_mask][:, ep_cols])

    # Unseen-96nt per-B-state & leave-one-B-state-out breakdown (P1-01B: spans 5 Block-B states)
    u96_b_breakdown = {}
    if np.any(u96_mask):
        u96_bg = data["dev_bg_id"][u96_mask]
        b_states = u96_bg % 64
        uniq_b = np.unique(b_states)
        per_b = {}
        lobo = {}
        for bs in uniq_b:
            mb = b_states == bs
            per_b[f"B_{int(bs)}"] = safe_prob_metrics(
                pred[u96_mask][mb][:, ep_cols], obs[u96_mask][mb][:, ep_cols]
            )["rmse_pp"]
            if len(uniq_b) > 1:
                lobo[f"drop_B_{int(bs)}"] = safe_prob_metrics(
                    pred[u96_mask][~mb][:, ep_cols], obs[u96_mask][~mb][:, ep_cols]
                )["rmse_pp"]
        u96_b_breakdown = {
            "n_distinct_A_states": int(np.unique(u96_bg // 64).size),
            "n_distinct_B_states": int(uniq_b.size),
            "per_B_state_endpoint4_rmse_pp": per_b,
            "leave_one_B_out_endpoint4_rmse_pp": lobo,
        }

    ds_obs = (obs[eval_mask, 6] - obs[eval_mask, 5]) - (obs[eval_mask, 4] - obs[eval_mask, 0])
    ds_prd = (pred[eval_mask, 6] - pred[eval_mask, 5]) - (pred[eval_mask, 4] - pred[eval_mask, 0])
    ds_m = safe_prob_metrics(ds_prd, ds_obs)

    out = {
        "endpoint4_rmse_pp": ep_m["rmse_pp"],
        "endpoint4_r2": ep_m["r2"],
        "intermediate3_rmse_pp": mid_m["rmse_pp"],
        "intermediate3_r2": mid_m["r2"],
        "slow100_2cond_rmse_pp": slow2_m["rmse_pp"],
        "all7_rmse_pp": all7_m["rmse_pp"],
        "all7_r2": all7_m["r2"],
        "unseen96_endpoint4_rmse_pp": u96_m["rmse_pp"],
        "unseen96_blockB_sensitivity": u96_b_breakdown,
        "slow_ntp_delta_switch_rmse_pp": ds_m["rmse_pp"],
        "slow_ntp_delta_switch_r2": ds_m["r2"],
        "per_condition_rmse_pp": [
            safe_prob_metrics(pred[eval_mask, c], obs[eval_mask, c])["rmse_pp"] for c in range(7)
        ],
    }

    if val_squares is not None and len(val_squares["cross"]) > 0:
        ep_metrics = {}
        for sq_kind, sq in val_squares.items():
            if len(sq) == 0:
                continue
            i_obs = obs[sq[:, 3]][:, ep_cols] - obs[sq[:, 1]][:, ep_cols] - obs[sq[:, 2]][:, ep_cols] + obs[sq[:, 0]][:, ep_cols]
            i_prd = pred[sq[:, 3]][:, ep_cols] - pred[sq[:, 1]][:, ep_cols] - pred[sq[:, 2]][:, ep_cols] + pred[sq[:, 0]][:, ep_cols]
            mi = safe_prob_metrics(i_prd, i_obs)
            ep_metrics[f"{sq_kind}_n_squares"] = int(len(sq))
            ep_metrics[f"{sq_kind}_I_rmse_pp"] = mi["rmse_pp"]
            ep_metrics[f"{sq_kind}_I_r2"] = mi["r2"]

        sq_c = val_squares["cross"]
        for c_lbl, c_id in [("316uM", 3), ("1mM_500", 4), ("1mM_100", 6)]:
            c0 = 5 if c_id == 6 else 0
            di_obs = (
                (obs[sq_c[:, 3], c_id] - obs[sq_c[:, 1], c_id] - obs[sq_c[:, 2], c_id] + obs[sq_c[:, 0], c_id])
                - (obs[sq_c[:, 3], c0] - obs[sq_c[:, 1], c0] - obs[sq_c[:, 2], c0] + obs[sq_c[:, 0], c0])
            )
            di_prd = (
                (pred[sq_c[:, 3], c_id] - pred[sq_c[:, 1], c_id] - pred[sq_c[:, 2], c_id] + pred[sq_c[:, 0], c_id])
                - (pred[sq_c[:, 3], c0] - pred[sq_c[:, 1], c0] - pred[sq_c[:, 2], c0] + pred[sq_c[:, 0], c0])
            )
            md = safe_prob_metrics(di_prd, di_obs)
            ep_metrics[f"cross_DeltaI_{c_lbl}_rmse_pp"] = md["rmse_pp"]
            ep_metrics[f"cross_DeltaI_{c_lbl}_r2"] = md["r2"]
        out["epistasis"] = ep_metrics

    return out


def paired_crossed_block_bootstrap_ci(
    pred_base: np.ndarray,
    pred_cand: np.ndarray,
    obs7: np.ndarray,
    eval_mask: np.ndarray,
    cols: tuple[int, ...] = tuple(range(7)),
    n_boot: int = 10000,
    seed: int = 2026,
    *,
    bg_id: np.ndarray | None = None,
) -> dict:
    """Exact full-precision Owen two-way crossed-block pigeonhole bootstrap 95% CI (Codex P1-01 verified)."""
    take = np.flatnonzero(eval_mask)
    ids = take if bg_id is None else np.asarray(bg_id)[take]

    y, b, c = [
        np.asarray(x, dtype=np.float64)[np.ix_(take, cols)]
        for x in (obs7, pred_base, pred_cand)
    ]
    ok = np.isfinite(y)
    if not ok.any():
        raise ValueError("No evaluable observations in bootstrap cohort")
    if not (np.isfinite(b[ok]).all() and np.isfinite(c[ok]).all()):
        raise FloatingPointError("Nonfinite prediction in paired bootstrap")

    n = ok.sum(axis=1).astype(np.float64)
    eb, ec = [np.square(np.where(ok, x - y, 0.0)).sum(axis=1) for x in (b, c)]
    ia_idx = ids // 64
    ib_idx = ids % 64

    def delta(w: np.ndarray) -> float | None:
        denom = float(w @ n)
        if denom <= 0.0:
            return None
        return float(100.0 * (math.sqrt(float(w @ eb) / denom) - math.sqrt(float(w @ ec) / denom)))

    point = delta(np.ones(len(ids), dtype=np.float64))
    assert point is not None
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot, dtype=np.float64)
    got = 0
    while got < n_boot:
        wa = np.bincount(rng.integers(512, size=512), minlength=512).astype(np.float64)
        wb = np.bincount(rng.integers(64, size=64), minlength=64).astype(np.float64)
        v = delta(wa[ia_idx] * wb[ib_idx])
        if v is not None:
            draws[got] = v
            got += 1

    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {
        "rmse_improvement_pp": float(point),
        "ci95_lo_pp": float(lo),
        "ci95_hi_pp": float(hi),
        "exceeds_0p25pp_margin": bool(lo > 0.25),
        "decision_0p25pp": classify_ci_bounds(float(lo), float(hi), margin=0.25),
        "n_rows": int(len(ids)),
        "n_observations": int(n.sum()),
        "n_A": int(np.unique(ia_idx).size),
        "n_B": int(np.unique(ib_idx).size),
    }


def paired_square_delta_i_bootstrap_ci(
    pred_base: np.ndarray,
    pred_cand: np.ndarray,
    obs7: np.ndarray,
    squares: np.ndarray,
    bg_id: np.ndarray,
    c_hi: int = 3,
    c_lo: int = 0,
    n_boot: int = 5000,
    seed: int = 2026,
) -> dict:
    """Four-corner block-preserving pigeonhole bootstrap CI for `Delta I` RMSE improvement (pp)."""
    def _di(arr: np.ndarray) -> np.ndarray:
        return (
            (arr[squares[:, 3], c_hi] - arr[squares[:, 1], c_hi] - arr[squares[:, 2], c_hi] + arr[squares[:, 0], c_hi])
            - (arr[squares[:, 3], c_lo] - arr[squares[:, 1], c_lo] - arr[squares[:, 2], c_lo] + arr[squares[:, 0], c_lo])
        )

    y = _di(obs7)
    b = _di(pred_base)
    c = _di(pred_cand)
    ok = np.isfinite(y)
    if not ok.any():
        raise ValueError("No evaluable squares in square Delta I bootstrap")
    if not (np.isfinite(b[ok]).all() and np.isfinite(c[ok]).all()):
        raise FloatingPointError("Nonfinite prediction in square Delta I bootstrap")
    eb = np.where(ok, np.square(b - y), 0.0)
    ec = np.where(ok, np.square(c - y), 0.0)
    ok_f = ok.astype(np.float64)

    # Corner block coordinates for joint 4-corner multiplicity weight
    bg_corners = bg_id[squares]  # [N_sq, 4]
    a_u0, a_u1 = bg_corners[:, 0] // 64, bg_corners[:, 3] // 64
    b_u0, b_u1 = bg_corners[:, 0] % 64, bg_corners[:, 3] % 64
    same_a = a_u0 == a_u1
    same_b = b_u0 == b_u1

    point = float(100.0 * (math.sqrt(float(eb.sum() / ok_f.sum())) - math.sqrt(float(ec.sum() / ok_f.sum()))))
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot, dtype=np.float64)
    got = 0
    attempts = 0
    while got < n_boot:
        attempts += 1
        if attempts > n_boot * 50:
            raise RuntimeError("Insufficient block support in square Delta I bootstrap")
        wa = np.bincount(rng.integers(512, size=512), minlength=512).astype(np.float64)
        wb = np.bincount(rng.integers(64, size=64), minlength=64).astype(np.float64)
        mult_a = np.where(same_a, wa[a_u0], wa[a_u0] * wa[a_u1])
        mult_b = np.where(same_b, wb[b_u0], wb[b_u0] * wb[b_u1])
        w = mult_a * mult_b * ok_f
        denom = float(w.sum())
        if denom > 0.0:
            draws[got] = 100.0 * (math.sqrt(float((w @ eb) / denom)) - math.sqrt(float((w @ ec) / denom)))
            got += 1
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {
        "rmse_improvement_pp": point,
        "ci95_lo_pp": float(lo),
        "ci95_hi_pp": float(hi),
        "exceeds_0p25pp_margin": bool(lo > 0.25),
        "n_squares": int(ok.sum()),
    }


def classify_ci_bounds(lo: float, hi: float, margin: float = 0.25) -> str:
    if lo > margin:
        return "superior"
    if hi < -margin:
        return "inferior"
    if lo >= -margin and hi <= margin:
        return "equivalent"
    return "inconclusive"


def suite_paired_bootstrap_cis(p_base: np.ndarray, p_cand: np.ndarray, data: dict, val_squares: dict[str, np.ndarray]) -> dict:
    """Complete multi-estimand paired bootstrap CI bundle (P1-01 fix)."""
    vm = data["inner_val_mask"]
    obs = data["p_obs7_np"]
    bg = data["dev_bg_id"]

    ds_obs = ((obs[:, 6] - obs[:, 5]) - (obs[:, 4] - obs[:, 0]))[:, None]
    ds_b = ((p_base[:, 6] - p_base[:, 5]) - (p_base[:, 4] - p_base[:, 0]))[:, None]
    ds_c = ((p_cand[:, 6] - p_cand[:, 5]) - (p_cand[:, 4] - p_cand[:, 0]))[:, None]

    return {
        "endpoint4": paired_crossed_block_bootstrap_ci(p_base, p_cand, obs, vm, cols=(0, 4, 5, 6), bg_id=bg),
        "all7": paired_crossed_block_bootstrap_ci(p_base, p_cand, obs, vm, cols=(0, 1, 2, 3, 4, 5, 6), bg_id=bg),
        "intermediate3": paired_crossed_block_bootstrap_ci(p_base, p_cand, obs, vm, cols=(1, 2, 3), bg_id=bg),
        "unseen96_endpoint4": paired_crossed_block_bootstrap_ci(
            p_base, p_cand, obs, vm & data["unseen_96_val_mask"], cols=(0, 4, 5, 6), bg_id=bg
        ),
        "slow_ntp_delta_switch": paired_crossed_block_bootstrap_ci(ds_b, ds_c, ds_obs, vm, cols=(0,), bg_id=bg),
        "cross_DeltaI_316uM": paired_square_delta_i_bootstrap_ci(p_base, p_cand, obs, val_squares["cross"], bg),
    }


# ---------------------------------------------------------------------------
# Classical & Interim Report 15-Site Baselines (M0, M1, M2, M3_120, M3_Nested124, MLP15)
# ---------------------------------------------------------------------------
def build_interim_features(x15: np.ndarray, mode: str) -> np.ndarray:
    if mode == "M0":
        return x15.copy()
    varied_pairs = [(0, 10), (9, 1), (12, 4), (11, 5), (12, 13), (11, 14)]
    feats = [x15]
    pair_comp = []
    for pyr_i, pur_i in varied_pairs:
        pyr, pur = x15[:, pyr_i], x15[:, pur_i]
        is_mm = ((pyr < 0) & (pur < 0)).astype(np.float64)
        is_gu = ((pyr > 0) & (pur > 0)).astype(np.float64)
        feats.append(is_mm[:, None])
        feats.append(is_gu[:, None])
        pair_comp.append(1.0 - is_mm)

    if mode == "M1":
        return np.concatenate(feats, axis=1)

    p1_intact = (pair_comp[0] * pair_comp[1])[:, None]
    pk_intact = (pair_comp[2] * pair_comp[3])[:, None]
    tm_intact = (pair_comp[4] * pair_comp[5])[:, None]
    pk_x_tm = pk_intact * tm_intact
    struct4 = [p1_intact, pk_intact, tm_intact, pk_x_tm]

    if mode == "M2":
        return np.concatenate(feats + struct4, axis=1)
    prods = [(x15[:, i] * x15[:, j])[:, None] for i in range(15) for j in range(i + 1, 15)]
    if mode == "M3":
        return np.concatenate([x15] + prods, axis=1)
    if mode == "M3_Nested124":
        return np.concatenate([x15] + prods + struct4, axis=1)
    raise ValueError(mode)


def fit_tabular_logistic_per_condition(
    feat: np.ndarray,
    data: dict,
    device: torch.device,
    train_mask_key: str = "inner_train_mask",
    n_restarts: int = 3,
    seed: int = 2026,
) -> tuple[np.ndarray, dict]:
    """Multi-start LBFGS condition-specific logistic regression returning predictions & serializable weights."""
    X_t = torch.tensor(feat, dtype=torch.float64, device=device)
    it = torch.tensor(data[train_mask_key], dtype=torch.bool, device=device)
    obs = data["p_obs7"]
    preds = np.zeros((data["n_dev"], 7), dtype=np.float64)
    W_list, B_list = [], []

    for c in range(7):
        y_c = obs[it, c]
        valid = torch.isfinite(y_c)
        Xc = X_t[it][valid]
        yc = y_c[valid]
        best_loss = float("inf")
        best_w, best_b = None, None

        for r_i in range(n_restarts + 1):
            if r_i == 0:
                w = nn.Parameter(torch.zeros(Xc.shape[1], dtype=torch.float64, device=device))
                b = nn.Parameter(torch.tensor(0.0, dtype=torch.float64, device=device))
            else:
                g = torch.Generator(device=device).manual_seed(seed + 100 * c + r_i)
                w = nn.Parameter(0.05 * torch.randn(Xc.shape[1], generator=g, dtype=torch.float64, device=device))
                b = nn.Parameter(0.05 * torch.randn((), generator=g, dtype=torch.float64, device=device))
            opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=150, line_search_fn="strong_wolfe")

            def closure():
                opt.zero_grad()
                p = torch.sigmoid(b + Xc @ w)
                loss = torch.mean((p - yc) ** 2) + 1e-6 * torch.sum(w * w)
                loss.backward()
                return loss

            opt.step(closure)
            with torch.no_grad():
                cur_loss = float((torch.mean((torch.sigmoid(b + Xc @ w) - yc) ** 2) + 1e-6 * torch.sum(w * w)).item())
                if cur_loss < best_loss:
                    best_loss = cur_loss
                    best_w = w.detach().cpu().clone()
                    best_b = b.detach().cpu().clone()

        W_list.append(best_w)
        B_list.append(best_b)
        with torch.no_grad():
            preds[:, c] = torch.sigmoid(best_b.to(device) + X_t @ best_w.to(device)).detach().cpu().numpy()

    return preds, {"W": torch.stack(W_list, dim=0), "b": torch.stack(B_list, dim=0)}


def make_rxn_offset_vec(roff: torch.Tensor, device: torch.device) -> torch.Tensor:
    z0 = roff.new_zeros(())
    return torch.stack([
        roff[0], -roff[0], z0, z0, z0, roff[1], -roff[1], roff[2], -roff[2], roff[3], -roff[3]
    ]).unsqueeze(0)


def fit_mlp15_baseline(
    data: dict,
    device: torch.device,
    seed: int = 2026,
    train_mask_key: str = "inner_train_idx",
    allowed_rxn_cols: list[int] | None = None,
    fixed_epochs: int | None = None,
) -> tuple[np.ndarray, dict]:
    """Proposal/Interim 2-layer 128-unit black-box MLP on 15 binary alleles + (z, is_slow) under Beta-Binomial."""
    torch.manual_seed(seed)
    X_all = torch.tensor(data["x15_pm1"], dtype=torch.float32, device=device)
    cond_feats = torch.stack([
        torch.log10(data["z_cond7"].float() + 1e-3),
        (data["z_cond7"].float() > 0).float(),
        data["slow_cond7"].float(),
    ], dim=-1)

    net = nn.Sequential(
        nn.Linear(18, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 1)
    ).to(device)
    lphi = nn.Parameter(torch.tensor(4.5, dtype=torch.float64, device=device))
    roff = nn.Parameter(torch.zeros(4, dtype=torch.float64, device=device))
    all_params = list(net.parameters()) + [lphi, roff]
    opt = torch.optim.AdamW(all_params, lr=2e-3, weight_decay=1e-4)

    tr_idx = torch.tensor(data[train_mask_key], dtype=torch.long, device=device)
    iv_idx = torch.tensor(data["inner_val_idx"], dtype=torch.long, device=device)
    rxn_cols = list(range(11)) if allowed_rxn_cols is None else allowed_rxn_cols
    rxn_cols_t = torch.tensor(rxn_cols, dtype=torch.long, device=device)
    vis_conds = sorted(set(data["rxn_to_cond"][rxn_cols_t].tolist()))

    n_epochs = 60 if fixed_epochs is None else fixed_epochs
    best_val = float("inf")
    best_epoch = n_epochs
    best_pack = None

    for epoch in range(n_epochs):
        perm = tr_idx[torch.randperm(len(tr_idx), device=device)]
        net.train()
        for s in range(0, len(perm), 256):
            bt = perm[s : s + 256]
            xb = X_all[bt].unsqueeze(1).expand(-1, 7, -1)
            cb = cond_feats.unsqueeze(0).expand(len(bt), -1, -1)
            p7 = torch.sigmoid(net(torch.cat([xb, cb], dim=-1)).squeeze(-1)).to(torch.float64)
            p11 = p7[:, data["rxn_to_cond"]]
            off = make_rxn_offset_vec(roff, device)
            loss, _ = beta_binomial_nll_fp64(
                data["bound11"][bt][:, rxn_cols_t],
                data["unbound11"][bt][:, rxn_cols_t],
                p11[:, rxn_cols_t],
                lphi,
                off[:, rxn_cols_t],
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, 2.0, error_if_nonfinite=True)
            opt.step()

        if train_mask_key == "train_dev_idx":
            if epoch == n_epochs - 1:
                best_pack = {
                    "net_state": {k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
                    "log_phi": lphi.detach().cpu().clone(),
                    "roff": roff.detach().cpu().clone(),
                    "best_epoch": n_epochs,
                }
        elif (epoch + 1) % 5 == 0 or epoch == n_epochs - 1:
            net.eval()
            with torch.no_grad():
                xb = X_all[iv_idx].unsqueeze(1).expand(-1, 7, -1)
                cb = cond_feats.unsqueeze(0).expand(len(iv_idx), -1, -1)
                p_iv = torch.sigmoid(net(torch.cat([xb, cb], dim=-1)).squeeze(-1)).to(torch.float64)
                if not torch.isfinite(p_iv).all():
                    raise FloatingPointError("Nonfinite MLP15 validation prediction")
                y_iv = data["p_obs7"][iv_idx][:, vis_conds]
                ok = torch.isfinite(y_iv)
                val_err = float(torch.mean((p_iv[:, vis_conds][ok] - y_iv[ok]) ** 2).item())
                if val_err < best_val:
                    best_val = val_err
                    best_epoch = epoch + 1
                    best_pack = {
                        "net_state": {k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
                        "log_phi": lphi.detach().cpu().clone(),
                        "roff": roff.detach().cpu().clone(),
                        "best_epoch": best_epoch,
                    }

    assert best_pack is not None
    net.load_state_dict({k: v.to(device) for k, v in best_pack["net_state"].items()})
    net.eval()
    with torch.no_grad():
        xb = X_all.unsqueeze(1).expand(-1, 7, -1)
        cb = cond_feats.unsqueeze(0).expand(data["n_dev"], -1, -1)
        preds = torch.sigmoid(net(torch.cat([xb, cb], dim=-1)).squeeze(-1)).to(torch.float64).detach().cpu().numpy()
    return preds, best_pack


# ---------------------------------------------------------------------------
# Memory-Safe Compact Upper-Triangle Dev Cache (< 2.5 GiB GPU VRAM!)
# ---------------------------------------------------------------------------
class CompactDevPrefixCache:
    """Encodes unique nascent prefixes across ONLY the 24,576 `train_dev` sequences ONCE.

    Stores upper-triangle `P_cand` (`j - i >= 4`) in zero-thrash GPU VRAM + pinned/in-RAM CPU `torch.float16` tensors
    (falling back to NVMe `np.memmap` only if host RAM < 60 GiB):
      - `ell <= 80`: kept in GPU VRAM (`torch.bfloat16`).
      - `ell == 100`: kept in GPU VRAM (`torch.float16`, `~4.94 GiB`).
      - `ell > 100`: stored in in-RAM CPU `torch.float16` tensors (`0` disk page faults!), with optional `promote_to_gpu(120)`
        moving `ell == 120` (`~21.29 GiB`) into GPU HBM2 VRAM once backbone encoding finishes!
    """

    def __init__(
        self,
        backbone: RibonanzaBackbone,
        tokens_gpu: torch.Tensor,
        cuts: tuple[int, ...],
        cache_dir: Path,
        use_bf16_trunk: bool = True,
        shared_entries: dict | None = None,
    ):
        self.device = tokens_gpu.device
        self.cuts = cuts
        self.cache_dir = cache_dir
        if self.cache_dir.exists() and shared_entries is None:
            shutil.rmtree(self.cache_dir, ignore_errors=True)
        self.entries = {}
        self.teacher_r_dev: torch.Tensor | None = None

        toks_np = tokens_gpu.detach().cpu().numpy()
        n_tot_dev = len(toks_np)
        backbone.eval()
        t_c0 = time.time()
        amp_on = bool(use_bf16_trunk and tokens_gpu.is_cuda)
        gpu_max_ell = (
            134
            if (tokens_gpu.is_cuda and torch.cuda.get_device_properties(0).total_memory >= 70 * (1024 ** 3))
            else (122 if (tokens_gpu.is_cuda and torch.cuda.get_device_properties(0).total_memory >= 37 * (1024 ** 3)) else 80)
        )
        enc_bs = 128 if (tokens_gpu.is_cuda and torch.cuda.get_device_properties(0).total_memory >= 70 * (1024 ** 3)) else 64
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_on):
            for ell in cuts:
                if shared_entries is not None and ell in shared_entries:
                    self.entries[ell] = shared_entries[ell]
                    continue
                sub = np.ascontiguousarray(toks_np[:, :ell])
                v = sub.view(np.dtype((np.void, sub.shape[1] * sub.dtype.itemsize))).ravel()
                _, first_i, inv_i = np.unique(v, return_index=True, return_inverse=True)
                u_cnt = len(first_i)
                ii, jj = torch.triu_indices(ell, ell, offset=4, device=self.device)
                n_cand = int(ii.numel())

                if ell <= gpu_max_ell:
                    u_toks = tokens_gpu[torch.tensor(first_i, dtype=torch.long, device=self.device), :ell]
                    dt_gpu = torch.bfloat16 if ell <= 80 else torch.float16
                    h_buf = torch.empty((u_cnt, ell, 256), dtype=dt_gpu, device=self.device)
                    p_buf = torch.empty((u_cnt, n_cand, 64), dtype=dt_gpu, device=self.device)
                    r_u = torch.empty((u_cnt, ell, 2), dtype=torch.float32, device=self.device) if ell == 134 else None
                    for s in range(0, u_cnt, enc_bs):
                        e = min(s + enc_bs, u_cnt)
                        h, p, r_o = backbone(u_toks[s:e])
                        p_sym = 0.5 * (p[:, ii, jj, :] + p[:, jj, ii, :])
                        h_buf[s:e] = h.float().to(dt_gpu) if dt_gpu == torch.float16 else h.to(torch.bfloat16)
                        p_buf[s:e] = p_sym.float().to(dt_gpu) if dt_gpu == torch.float16 else p_sym.to(torch.bfloat16)
                        if r_u is not None:
                            r_u[s:e] = r_o.float()
                    inv_gpu_t = torch.tensor(inv_i, dtype=torch.long, device=self.device)
                    if r_u is not None:
                        self.teacher_r_dev = r_u[inv_gpu_t]
                    is_ident = bool(u_cnt == n_tot_dev and np.array_equal(inv_i, np.arange(n_tot_dev)))
                    self.entries[ell] = {
                        "on_gpu": True,
                        "is_identity": is_ident,
                        "H": h_buf,
                        "P_cand": p_buf,
                        "inv_gpu": inv_gpu_t,
                        "inv_cpu": inv_i.astype(np.int64),
                    }
                else:
                    # Pre-permute rows once by an i.i.d. random bijection so every contiguous 2,048-row CPU slice is an
                    # exact i.i.d. slab streamable directly to GPU with ZERO CPU index_select and ZERO extra host RAM!
                    slab_perm_np = np.random.default_rng(20261213 + ell).permutation(n_tot_dev).astype(np.int64)
                    inv_slab_np = np.empty(n_tot_dev, dtype=np.int64)
                    inv_slab_np[slab_perm_np] = np.arange(n_tot_dev, dtype=np.int64)
                    ord_toks = tokens_gpu[torch.tensor(slab_perm_np, dtype=torch.long, device=self.device), :ell]

                    h_cpu = torch.empty((n_tot_dev, ell, 256), dtype=torch.float16, device="cpu")
                    p_cpu = torch.empty((n_tot_dev, n_cand, 64), dtype=torch.float16, device="cpu")
                    r_ord = torch.empty((n_tot_dev, ell, 2), dtype=torch.float32, device=self.device) if ell == 134 else None
                    for s in range(0, n_tot_dev, enc_bs):
                        e = min(s + enc_bs, n_tot_dev)
                        h, p, r_o = backbone(ord_toks[s:e])
                        p_sym = 0.5 * (p[:, ii, jj, :] + p[:, jj, ii, :])
                        h_cpu[s:e] = h.float().to(torch.float16).cpu()
                        p_cpu[s:e] = p_sym.float().to(torch.float16).cpu()
                        if r_ord is not None:
                            r_ord[s:e] = r_o.float()
                    inv_slab_gpu = torch.tensor(inv_slab_np, dtype=torch.long, device=self.device)
                    if r_ord is not None:
                        self.teacher_r_dev = r_ord[inv_slab_gpu]
                    self.entries[ell] = {
                        "on_gpu": False,
                        "H_cpu": h_cpu,
                        "P_cpu": p_cpu,
                        "slab_dev_rows_gpu": torch.tensor(slab_perm_np, dtype=torch.long, device=self.device),
                        "inv_gpu": inv_slab_gpu,
                        "inv_cpu": inv_slab_np,
                    }
                print(
                    f"  [Cache] ell={ell:3d} | unique={u_cnt:5d} | n_cand={n_cand:4d} | gpu={ell<=gpu_max_ell}"
                    f" | vram={torch.cuda.memory_allocated()/1e9:.2f}GB | elapsed={time.time()-t_c0:.1f}s",
                    flush=True,
                )

    def promote_to_gpu(self, ell: int) -> None:
        ent = self.entries.get(ell)
        if ent is not None and not ent["on_gpu"]:
            ent["H"] = ent.pop("H_cpu").to(self.device)
            ent["P_cand"] = ent.pop("P_cpu").to(self.device)
            ent["on_gpu"] = True
            print(f"  [Cache] Promoted ell={ell} into GPU HBM2 VRAM (Allocated={torch.cuda.memory_allocated()/1e9:.2f} GB)", flush=True)

    def fetch_unique(self, ell: int, batch_rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        entry = self.entries[ell]
        if entry["on_gpu"]:
            if entry.get("is_identity", False):
                return (
                    entry["H"][batch_rows],
                    entry["P_cand"][batch_rows],
                    torch.arange(len(batch_rows), dtype=torch.long, device=batch_rows.device),
                )
            g_ids = entry["inv_gpu"][batch_rows]
            u_ids, local_inv = torch.unique(g_ids, return_inverse=True)
            return entry["H"][u_ids], entry["P_cand"][u_ids], local_inv
        g_ids = entry["inv_gpu"][batch_rows]
        u_ids_gpu, local_inv = torch.unique(g_ids, return_inverse=True)
        u_ids_cpu = u_ids_gpu.cpu()
        h_t = entry["H_cpu"].index_select(0, u_ids_cpu).to(device=self.device, non_blocking=True)
        p_t = entry["P_cpu"].index_select(0, u_ids_cpu).to(device=self.device, non_blocking=True)
        return h_t, p_t, local_inv

    def iter_contiguous_slabs(self, cuts: tuple[int, ...], slab_size: int = 2048, shuffle: bool = False):
        cpu_ells = [ell for ell in sorted(set(cuts)) if not self.entries[ell]["on_gpu"]]
        assert len(cpu_ells) <= 1, f"Expected at most 1 CPU-slab prefix (ell=134), got {cpu_ells}"
        if not cpu_ells:
            n_tot = int(self.entries[cuts[-1]]["inv_gpu"].shape[0])
            if shuffle:
                perm_all = torch.randperm(n_tot, dtype=torch.long, device=self.device)
                for k in range(0, n_tot, slab_size):
                    yield perm_all[k : min(k + slab_size, n_tot)], {}
            else:
                for k in range(0, n_tot, slab_size):
                    yield torch.arange(k, min(k + slab_size, n_tot), dtype=torch.long, device=self.device), {}
            return
        ell_c = cpu_ells[0]
        ent_c = self.entries[ell_c]
        n_tot = int(ent_c["H_cpu"].shape[0])
        ranges = [(k, min(k + slab_size, n_tot)) for k in range(0, n_tot, slab_size)]
        order = torch.randperm(len(ranges)).tolist() if shuffle else list(range(len(ranges)))
        for idx_r in order:
            sl_s, sl_e = ranges[idx_r]
            dev_rows = ent_c["slab_dev_rows_gpu"][sl_s:sl_e]
            h_sl = ent_c["H_cpu"][sl_s:sl_e].to(self.device)
            p_sl = ent_c["P_cpu"][sl_s:sl_e].to(self.device)
            yield dev_rows, {ell_c: (h_sl, p_sl)}
            del h_sl, p_sl

    def score_batch(
        self,
        decoder: UniversalKineticDecoder,
        batch_rows: torch.Tensor,
        cuts: tuple[int, ...],
        reverse_time: bool = False,
        slab_override: tuple[dict[int, tuple[torch.Tensor, torch.Tensor]], torch.Tensor] | None = None,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[float], torch.Tensor]:
        if cuts == (134, 134):
            # P1-03 fix: Static full-length control keeps positive total exposure 5.7 so ligand response is active!
            ordered_pre = [134]
            dwells = [(134.0 - 20.0) / 20.0]
        else:
            ordered_pre = list(cuts[:-1])
            dwells = [float(cuts[g + 1] - cuts[g]) / 20.0 for g in range(len(cuts) - 1)]
            if reverse_time:
                ordered_pre = list(reversed(ordered_pre))
                dwells = list(reversed(dwells))

        def _get_feat(ell_q: int):
            if slab_override is not None and ell_q in slab_override[0]:
                g_slab, loc_i = slab_override
                return g_slab[ell_q][0][loc_i], g_slab[ell_q][1][loc_i], None
            return self.fetch_unique(ell_q, batch_rows)

        tr_list, vel_list = [], []
        for ell in ordered_pre:
            h_u, p_u, l_inv = _get_feat(ell)
            sc = decoder.score_unique_prefix_bucket(h_u, p_u, is_terminal=False)
            vel_list.append(sc["clock_vel"][l_inv] if l_inv is not None else sc["clock_vel"])
            tr_list.append(sc["transient_log_rates"][l_inv] if l_inv is not None else sc["transient_log_rates"])

        ht_u, pt_u, tl_inv = _get_feat(cuts[-1])
        sc_tm = decoder.score_unique_prefix_bucket(ht_u, pt_u, is_terminal=True)
        term_lr = sc_tm["terminal_log_ratios"][tl_inv] if tl_inv is not None else sc_tm["terminal_log_ratios"]
        return tr_list, vel_list, dwells, term_lr

    def cleanup(self) -> None:
        self.entries.clear()
        if self.cache_dir.exists():
            shutil.rmtree(self.cache_dir, ignore_errors=True)


class Rung0EquilibriumHead(nn.Module):
    """Rung 0 Equilibrium Boltzmann Null on full-length `(H_134, P_134)`."""

    def __init__(self, top_b: int = 16, allow_ntp_shift: bool = False):
        super().__init__()
        self.inner_dec = UniversalKineticDecoder(k_states=3, n_stages=1, top_b=top_b)
        self.allow_ntp_shift = allow_ntp_shift
        self.ntp_logit_shift = nn.Parameter(torch.tensor(0.0, dtype=torch.float64), requires_grad=allow_ntp_shift)

    def forward_from_full(self, H134: torch.Tensor, P134: torch.Tensor, z_cond: torch.Tensor, slow_cond: torch.Tensor) -> torch.Tensor:
        sc = self.inner_dec.score_unique_prefix_bucket(H134, P134, is_terminal=True)
        pars = sc["terminal_log_ratios"].to(torch.float64)
        p_apo = torch.sigmoid(-pars[:, 0:1])
        p_holo = torch.sigmoid(-pars[:, 1:2])
        ka = torch.exp(pars[:, 2:3].clamp(-20.0, 20.0))
        z = z_cond.unsqueeze(0)
        w = (z * ka) / (1.0 + z * ka)
        p_eq = (1.0 - w) * p_apo + w * p_holo
        if self.allow_ntp_shift:
            shift = torch.where(slow_cond.unsqueeze(0), self.ntp_logit_shift, torch.zeros_like(z))
            p_eq = torch.sigmoid(safe_logit(p_eq) + shift)
        return p_eq


class FMBlackBoxHead(nn.Module):
    """Full-length Foundation Model + Condition-Concatenated Black-Box MLP (accepts 3D `P_cand` or 4D `P`)."""

    def __init__(self, d_single: int = 256, d_pair: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_single * 2 + d_pair + 3),
            nn.Linear(d_single * 2 + d_pair + 3, 128),
            nn.SiLU(),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward_from_full(self, H134: torch.Tensor, P134: torch.Tensor, z_cond: torch.Tensor, slow_cond: torch.Tensor) -> torch.Tensor:
        h32 = H134.float()
        p32 = P134.float()
        if p32.ndim == 4:
            ii, jj = torch.triu_indices(p32.shape[1], p32.shape[2], offset=4, device=p32.device)
            p_mean = (0.5 * (p32 + p32.transpose(1, 2)))[:, ii, jj, :].mean(dim=1)
        else:
            p_mean = p32.mean(dim=1)
        bsz = h32.shape[0]
        feat_seq = torch.cat([h32.mean(dim=1), h32.max(dim=1).values, p_mean], dim=-1)
        c_feat = torch.stack([
            torch.log10(z_cond.float() + 1e-3),
            (z_cond.float() > 0).float(),
            slow_cond.float(),
        ], dim=-1)
        inp = torch.cat([
            feat_seq.unsqueeze(1).expand(-1, c_feat.shape[0], -1),
            c_feat.unsqueeze(0).expand(bsz, -1, -1),
        ], dim=-1)
        return torch.sigmoid(self.net(inp).squeeze(-1)).to(torch.float64)


def train_full134_head_arm(
    head_mod: nn.Module,
    cache: CompactDevPrefixCache,
    data: dict,
    allowed_rxn_cols: list[int] | None = None,
    epochs: int = 35,
    seed: int = 2026,
    train_mask_key: str = "inner_train_idx",
) -> tuple[nn.Module, np.ndarray, dict]:
    torch.manual_seed(seed)
    device = data["tokens"].device
    lphi = nn.Parameter(torch.tensor(4.5, dtype=torch.float64, device=device))
    roff = nn.Parameter(torch.zeros(4, dtype=torch.float64, device=device))
    params = [p for p in head_mod.parameters() if p.requires_grad] + [lphi, roff]
    opt = torch.optim.AdamW(params, lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    tr_idx = torch.tensor(data[train_mask_key], dtype=torch.long, device=device)
    iv_idx = torch.tensor(data["inner_val_idx"], dtype=torch.long, device=device)
    rxn_cols = list(range(11)) if allowed_rxn_cols is None else allowed_rxn_cols
    rxn_cols_t = torch.tensor(rxn_cols, dtype=torch.long, device=device)
    vis_conds = sorted(set(data["rxn_to_cond"][rxn_cols_t].tolist()))

    best_val = float("inf")
    best_pack = None
    tr_bool = torch.zeros(data["n_dev"], dtype=torch.bool, device=device)
    tr_bool[tr_idx] = True
    iv_bool = torch.zeros(data["n_dev"], dtype=torch.bool, device=device)
    iv_bool[iv_idx] = True

    for ep in range(epochs):
        head_mod.train()
        for dev_rows_sl, gpu_slab in cache.iter_contiguous_slabs((134,), slab_size=2048, shuffle=True):
            act = torch.nonzero(tr_bool[dev_rows_sl], as_tuple=False).squeeze(-1)
            if act.numel() == 0:
                continue
            loc_perm = act[torch.randperm(len(act), device=device)]
            for s in range(0, len(loc_perm), 128):
                loc_i = loc_perm[s : s + 128]
                bt = dev_rows_sl[loc_i]
                if 134 in gpu_slab:
                    hu, pu = gpu_slab[134][0][loc_i], gpu_slab[134][1][loc_i]
                    p7 = head_mod.forward_from_full(hu, pu, data["z_cond7"], data["slow_cond7"])
                else:
                    hu, pu, linv = cache.fetch_unique(134, bt)
                    p7 = head_mod.forward_from_full(hu, pu, data["z_cond7"], data["slow_cond7"])[linv]
                p11 = p7[:, data["rxn_to_cond"]]
                off = make_rxn_offset_vec(roff, device)
                loss, _ = beta_binomial_nll_fp64(
                    data["bound11"][bt][:, rxn_cols_t],
                    data["unbound11"][bt][:, rxn_cols_t],
                    p11[:, rxn_cols_t],
                    lphi,
                    off[:, rxn_cols_t],
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 2.0, error_if_nonfinite=True)
                opt.step()
        sched.step()

        if train_mask_key == "train_dev_idx":
            if ep == epochs - 1:
                best_pack = {
                    "head_state": {k: v.detach().cpu().clone() for k, v in head_mod.state_dict().items()},
                    "log_phi": lphi.detach().cpu().clone(),
                    "roff": roff.detach().cpu().clone(),
                    "best_epoch": epochs,
                }
        elif (ep + 1) % 5 == 0 or ep == epochs - 1:
            head_mod.eval()
            with torch.no_grad():
                vp_full = torch.empty((data["n_dev"], 7), dtype=torch.float64, device=device)
                for dev_rows_sl, gpu_slab in cache.iter_contiguous_slabs((134,), slab_size=2048, shuffle=False):
                    act_v = torch.nonzero(iv_bool[dev_rows_sl], as_tuple=False).squeeze(-1)
                    for s in range(0, len(act_v), 256):
                        li = act_v[s : s + 256]
                        bt = dev_rows_sl[li]
                        if 134 in gpu_slab:
                            vp_full[bt] = head_mod.forward_from_full(gpu_slab[134][0][li], gpu_slab[134][1][li], data["z_cond7"], data["slow_cond7"])
                        else:
                            hu, pu, linv = cache.fetch_unique(134, bt)
                            vp_full[bt] = head_mod.forward_from_full(hu, pu, data["z_cond7"], data["slow_cond7"])[linv]
                vp = vp_full[iv_idx]
                if not torch.isfinite(vp).all():
                    raise FloatingPointError("Nonfinite head validation prediction")
                yv = data["p_obs7"][iv_idx][:, vis_conds]
                ok = torch.isfinite(yv)
                v_err = float(torch.mean((vp[:, vis_conds][ok] - yv[ok]) ** 2).item())
                if v_err < best_val:
                    best_val = v_err
                    best_pack = {
                        "head_state": {k: v.detach().cpu().clone() for k, v in head_mod.state_dict().items()},
                        "log_phi": lphi.detach().cpu().clone(),
                        "roff": roff.detach().cpu().clone(),
                        "best_epoch": ep + 1,
                    }

    assert best_pack is not None
    head_mod.load_state_dict({k: v.to(device) for k, v in best_pack["head_state"].items()})
    head_mod.eval()
    head_mod.register_buffer("fitted_log_phi", best_pack["log_phi"].to(device))
    head_mod.register_buffer("fitted_roff", best_pack["roff"].to(device))

    preds = np.zeros((data["n_dev"], 7), dtype=np.float64)
    with torch.no_grad():
        for dev_rows_sl, gpu_slab in cache.iter_contiguous_slabs((134,), slab_size=2048, shuffle=False):
            for s in range(0, len(dev_rows_sl), 256):
                li = torch.arange(s, min(s + 256, len(dev_rows_sl)), dtype=torch.long, device=device)
                bt = dev_rows_sl[li]
                if 134 in gpu_slab:
                    p_chunk = head_mod.forward_from_full(gpu_slab[134][0][li], gpu_slab[134][1][li], data["z_cond7"], data["slow_cond7"])
                else:
                    hu, pu, linv = cache.fetch_unique(134, bt)
                    p_chunk = head_mod.forward_from_full(hu, pu, data["z_cond7"], data["slow_cond7"])[linv]
                preds[bt.detach().cpu().numpy()] = p_chunk.detach().cpu().numpy()
    return head_mod, preds, best_pack


def train_cached_decoder_arm(
    cache: CompactDevPrefixCache,
    data: dict,
    cuts: tuple[int, ...],
    k_states: int = 3,
    top_b: int = 16,
    irreversible_k2: bool = True,
    reverse_time: bool = False,
    allowed_rxn_cols: list[int] | None = None,
    epochs: int = 36,
    seed: int = 2026,
    train_mask_key: str = "inner_train_idx",
    fixed_last: bool = False,
) -> tuple[UniversalKineticDecoder, np.ndarray]:
    """Train UniversalKineticDecoder on compact dev frozen prefix features (`< 2.5 GiB` VRAM)."""
    torch.manual_seed(seed)
    device = data["tokens"].device
    dec = UniversalKineticDecoder(
        k_states=k_states, n_stages=2, top_b=top_b, irreversible_k2=irreversible_k2
    ).to(device)
    dec_cache_dir = CKPT_DIR / "s2_cached_decoder_arms"
    dec_cache_dir.mkdir(parents=True, exist_ok=True)
    rxn_tag = "all11" if allowed_rxn_cols is None else "_".join(str(x) for x in allowed_rxn_cols)
    cuts_tag = "_".join(str(x) for x in cuts)
    dec_cache_pt = (
        dec_cache_dir
        / f"decv2iid_c{cuts_tag}_K{k_states}_irr{int(irreversible_k2)}_B{top_b}_rev{int(reverse_time)}_rxn{rxn_tag}_ep{epochs}_sd{seed}_{train_mask_key}_fl{int(fixed_last)}.pt"
    )
    if dec_cache_pt.exists():
        saved_d = torch.load(dec_cache_pt, map_location="cpu", weights_only=False)
        dec.load_state_dict({k: v.to(device) for k, v in saved_d["best_state"].items()})
        dec.register_buffer("fitted_log_phi", saved_d["best_log_phi"].to(device))
        dec.register_buffer("fitted_roff", saved_d["best_roff"].to(device))
        dec.eval()
        print(f"    [Resume-Decoder] Loaded cached decoder arm {dec_cache_pt.name}", flush=True)
        return dec, saved_d["dev_preds"]
    lphi = nn.Parameter(torch.tensor(4.5, dtype=torch.float64, device=device))
    roff = nn.Parameter(torch.zeros(4, dtype=torch.float64, device=device))
    params = [p for p in dec.parameters() if p.requires_grad] + [lphi, roff]
    opt = torch.optim.AdamW(params, lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    tr_idx = torch.tensor(data[train_mask_key], dtype=torch.long, device=device)
    iv_idx = torch.tensor(data["inner_val_idx"], dtype=torch.long, device=device)
    rxn_cols = list(range(11)) if allowed_rxn_cols is None else allowed_rxn_cols
    rxn_cols_t = torch.tensor(rxn_cols, dtype=torch.long, device=device)
    vis_conds = sorted(set(data["rxn_to_cond"][rxn_cols_t].tolist()))

    best_val = float("inf")
    best_state = None
    best_log_phi = None
    best_roff = None
    tr_bool = torch.zeros(data["n_dev"], dtype=torch.bool, device=device)
    tr_bool[tr_idx] = True
    iv_bool = torch.zeros(data["n_dev"], dtype=torch.bool, device=device)
    iv_bool[iv_idx] = True

    for ep in range(epochs):
        dec.train()
        for dev_rows_sl, gpu_slab in cache.iter_contiguous_slabs(cuts, slab_size=2048, shuffle=True):
            act = torch.nonzero(tr_bool[dev_rows_sl], as_tuple=False).squeeze(-1)
            if act.numel() == 0:
                continue
            loc_perm = act[torch.randperm(len(act), device=device)]
            for s in range(0, len(loc_perm), 64):
                loc_i = loc_perm[s : s + 64]
                bt = dev_rows_sl[loc_i]
                tr_l, vel_l, dw_l, term_lr = cache.score_batch(
                    dec, bt, cuts, reverse_time=reverse_time, slab_override=(gpu_slab, loc_i)
                )
                kin = dec.propagate_kinetics_fp64(tr_l, vel_l, dw_l, term_lr, data["z_cond7"], data["slow_cond7"])
                p11 = kin["p_rt"][:, data["rxn_to_cond"]]
                off = make_rxn_offset_vec(roff, device)
                loss, _ = beta_binomial_nll_fp64(
                    data["bound11"][bt][:, rxn_cols_t],
                    data["unbound11"][bt][:, rxn_cols_t],
                    p11[:, rxn_cols_t],
                    lphi,
                    off[:, rxn_cols_t],
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 2.0, error_if_nonfinite=True)
                opt.step()
        sched.step()

        if train_mask_key == "train_dev_idx" or fixed_last:
            if ep == epochs - 1:
                best_state = {k: v.detach().clone() for k, v in dec.state_dict().items()}
                best_log_phi = lphi.detach().clone()
                best_roff = roff.detach().clone()
        elif (ep + 1) % 4 == 0 or ep == epochs - 1:
            dec.eval()
            with torch.no_grad():
                vp_full = torch.empty((data["n_dev"], 7), dtype=torch.float64, device=device)
                for dev_rows_sl, gpu_slab in cache.iter_contiguous_slabs(cuts, slab_size=2048, shuffle=False):
                    act_v = torch.nonzero(iv_bool[dev_rows_sl], as_tuple=False).squeeze(-1)
                    for s in range(0, len(act_v), 128):
                        li = act_v[s : s + 128]
                        bt = dev_rows_sl[li]
                        tr_l, vel_l, dw_l, term_lr = cache.score_batch(
                            dec, bt, cuts, reverse_time=reverse_time, slab_override=(gpu_slab, li)
                        )
                        kin = dec.propagate_kinetics_fp64(tr_l, vel_l, dw_l, term_lr, data["z_cond7"], data["slow_cond7"])
                        vp_full[bt] = kin["p_rt"]
                vp = vp_full[iv_idx]
                if not torch.isfinite(vp).all():
                    raise FloatingPointError("Nonfinite decoder validation prediction")
                yv = data["p_obs7"][iv_idx][:, vis_conds]
                ok = torch.isfinite(yv)
                v_err = float(torch.mean((vp[:, vis_conds][ok] - yv[ok]) ** 2).item())
                if v_err < best_val:
                    best_val = v_err
                    best_state = {k: v.detach().clone() for k, v in dec.state_dict().items()}
                    best_log_phi = lphi.detach().clone()
                    best_roff = roff.detach().clone()

    assert best_state is not None and best_log_phi is not None and best_roff is not None
    dec.load_state_dict(best_state)
    dec.register_buffer("fitted_log_phi", best_log_phi)
    dec.register_buffer("fitted_roff", best_roff)
    dec.eval()

    dev_preds = np.zeros((data["n_dev"], 7), dtype=np.float64)
    with torch.no_grad():
        for dev_rows_sl, gpu_slab in cache.iter_contiguous_slabs(cuts, slab_size=2048, shuffle=False):
            for s in range(0, len(dev_rows_sl), 128):
                li = torch.arange(s, min(s + 128, len(dev_rows_sl)), dtype=torch.long, device=device)
                bt = dev_rows_sl[li]
                tr_l, vel_l, dw_l, term_lr = cache.score_batch(
                    dec, bt, cuts, reverse_time=reverse_time, slab_override=(gpu_slab, li)
                )
                kin = dec.propagate_kinetics_fp64(tr_l, vel_l, dw_l, term_lr, data["z_cond7"], data["slow_cond7"])
                dev_preds[bt.detach().cpu().numpy()] = kin["p_rt"].detach().cpu().numpy()
    tmp_dec_pt = dec_cache_pt.with_suffix(".tmp.pt")
    torch.save(
        {
            "best_state": {k: v.detach().cpu() for k, v in best_state.items()},
            "best_log_phi": best_log_phi.detach().cpu(),
            "best_roff": best_roff.detach().cpu(),
            "dev_preds": dev_preds,
        },
        tmp_dec_pt,
    )
    tmp_dec_pt.replace(dec_cache_pt)
    return dec, dev_preds


def prepare_auxiliary_datasets(device: torch.device) -> dict:
    """Load Chen 2013 (`466` train / `116` val) and EternaBench (`5,782` train / `1,446` val), keeping `is_val` strictly separate!"""
    with np.load(PROC_DIR / "chen2013_cleaned.npz") as cz:
        c_is_val = cz["is_val"].astype(bool)
        c_seqs_all = [str(s) for s in cz["sequences"]]
        c_y_all = cz["log_ts"].astype(np.float64)

    def _bucket_chen(mask: np.ndarray) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
        by_len = defaultdict(list)
        for idx in np.flatnonzero(mask):
            by_len[len(c_seqs_all[idx])].append(idx)
        out = {}
        for L_c, idxs in by_len.items():
            toks = np.array([[TOK_MAP[ch] for ch in c_seqs_all[i]] for i in idxs], dtype=np.int64)
            ys = c_y_all[idxs]
            out[L_c] = (
                torch.tensor(toks, dtype=torch.long, device=device),
                torch.tensor(ys, dtype=torch.float64, device=device),
            )
        return out

    chen_tr_buckets = _bucket_chen(~c_is_val)
    chen_val_buckets = _bucket_chen(c_is_val)
    chen_tr_flat = [(L_c, i) for L_c, (tk, _) in chen_tr_buckets.items() for i in range(len(tk))]

    with np.load(PROC_DIR / "eternabench_rs_cleaned.npz") as ez:
        e_is_val = ez["is_val"].astype(bool)
        e_seqs = [str(s) for s in ez["sequences"]]
        e_ligs = [str(s) for s in ez["ligands"]]
        e_y = ez["log_ar"].astype(np.float32)

    lig_map = {"FMN": 0, "Theo": 1, "Trp": 2}
    max_el = max(len(s) for s in e_seqs)
    e_toks_np = np.full((len(e_seqs), max_el), 4, dtype=np.int64)  # P2 fix: token 4 padding_idx!
    e_vm_np = np.zeros((len(e_seqs), max_el), dtype=bool)
    e_loh_np = np.zeros((len(e_seqs), 3), dtype=np.float32)
    e_lig_idx = np.zeros(len(e_seqs), dtype=np.int64)
    for i, s in enumerate(e_seqs):
        for j, ch in enumerate(s):
            e_toks_np[i, j] = TOK_MAP[ch]
            e_vm_np[i, j] = True
        li = lig_map[e_ligs[i]]
        e_loh_np[i, li] = 1.0
        e_lig_idx[i] = li

    return {
        "chen_tr_buckets": chen_tr_buckets,
        "chen_val_buckets": chen_val_buckets,
        "chen_tr_lengths": sorted(chen_tr_buckets.keys()),
        "chen_tr_weights": np.array([len(chen_tr_buckets[L][0]) for L in sorted(chen_tr_buckets.keys())], dtype=np.float64),
        "chen_n_train": int((~c_is_val).sum()),
        "chen_n_val": int(c_is_val.sum()),
        "e_tr_toks": torch.tensor(e_toks_np[~e_is_val], dtype=torch.long, device=device),
        "e_tr_vm": torch.tensor(e_vm_np[~e_is_val], dtype=torch.bool, device=device),
        "e_tr_loh": torch.tensor(e_loh_np[~e_is_val], dtype=torch.float32, device=device),
        "e_tr_y": torch.tensor(e_y[~e_is_val], dtype=torch.float32, device=device),
        "e_val_toks": torch.tensor(e_toks_np[e_is_val], dtype=torch.long, device=device),
        "e_val_vm": torch.tensor(e_vm_np[e_is_val], dtype=torch.bool, device=device),
        "e_val_loh": torch.tensor(e_loh_np[e_is_val], dtype=torch.float32, device=device),
        "e_val_y": e_y[e_is_val],
        "e_val_lig_idx": e_lig_idx[e_is_val],
    }


@torch.no_grad()
def predict_prefix_grid_global_dedup(
    model: PrefixCTMCModel,
    tokens_cpu_sub: np.ndarray,
    cuts: tuple[int, ...],
    z_cond: torch.Tensor,
    slow_cond: torch.Tensor,
    device: torch.device,
    use_bf16_trunk: bool = True,
    step_bs: int = 256,
) -> torch.Tensor:
    """Exact global per-prefix-length deduplicated inference (~2.5-3x faster, <2.5 GiB VRAM)."""
    model.eval()
    tokens_cpu_sub = np.ascontiguousarray(tokens_cpu_sub)
    n_tot = int(tokens_cpu_sub.shape[0])
    g_total = len(cuts)
    amp_on = bool(use_bf16_trunk and device.type == "cuda")
    tr_full, vel_full, dwells = [], [], []
    term_lr_full = None

    for g, ell in enumerate(cuts):
        is_term = g == (g_total - 1)
        sub = np.ascontiguousarray(tokens_cpu_sub[:, :ell])
        v = sub.view(np.dtype((np.void, sub.shape[1] * sub.dtype.itemsize))).ravel()
        _, fi, inv = np.unique(v, return_index=True, return_inverse=True)
        u_toks = sub[fi]
        u_cnt = len(u_toks)
        inv_t = torch.tensor(inv, dtype=torch.long, device=device)

        if not is_term:
            u_vel, u_tr = [], []
            for s in range(0, u_cnt, step_bs):
                bt = torch.tensor(u_toks[s : min(s + step_bs, u_cnt)], dtype=torch.long, device=device)
                with torch.autocast(device_type="cuda" if device.type == "cuda" else "cpu", dtype=torch.bfloat16, enabled=amp_on):
                    hg, pg, _ = model.backbone(bt)
                sc = model.decoder.score_unique_prefix_bucket(hg, pg, is_terminal=False)
                u_vel.append(sc["clock_vel"])
                u_tr.append(sc["transient_log_rates"])
            vel_full.append(torch.cat(u_vel, dim=0)[inv_t])
            tr_full.append(torch.cat(u_tr, dim=0)[inv_t])
            dwells.append(float(cuts[g + 1] - ell) / 20.0)
        else:
            u_tm = []
            for s in range(0, u_cnt, step_bs):
                bt = torch.tensor(u_toks[s : min(s + step_bs, u_cnt)], dtype=torch.long, device=device)
                with torch.autocast(device_type="cuda" if device.type == "cuda" else "cpu", dtype=torch.bfloat16, enabled=amp_on):
                    hg, pg, _ = model.backbone(bt)
                sc = model.decoder.score_unique_prefix_bucket(hg, pg, is_terminal=True)
                u_tm.append(sc["terminal_log_ratios"])
            term_lr_full = torch.cat(u_tm, dim=0)[inv_t]

    assert term_lr_full is not None
    out_chunks = []
    for s in range(0, n_tot, 4096):
        e = min(s + 4096, n_tot)
        kin = model.decoder.propagate_kinetics_fp64(
            [t[s:e] for t in tr_full], [vl[s:e] for vl in vel_full], dwells, term_lr_full[s:e], z_cond, slow_cond
        )
        out_chunks.append(kin["p_rt"])
    return torch.cat(out_chunks, dim=0)


@torch.no_grad()
def evaluate_auxiliary_out_of_cluster(
    model: PrefixCTMCModel,
    aux: dict,
    d_chen: torch.Tensor,
    ls_chen: torch.Tensor,
    eterna_head: nn.Module,
    use_chen: bool,
    use_eterna: bool,
    device: torch.device,
    use_bf16_trunk: bool = True,
) -> dict:
    """Out-of-cluster validation on Chen (`116` held-out scaffolds) and EternaBench (`1,446` held-out clusters)."""
    model.eval()
    eterna_head.eval()
    out = {}

    # Always score Chen 116 held-out scaffolds via length-specific causal prefix grids!
    z0 = torch.tensor([0.0], dtype=torch.float64, device=device)
    s0 = torch.tensor([False], dtype=torch.bool, device=device)
    c_preds_mu, c_obs_y = [], []
    c_nlls = []
    dc = float(d_chen.detach().item())
    for L_c, (tk_b, y_b) in aux["chen_val_buckets"].items():
        grid_c = make_adaptive_prefix_grid(L_c)
        res = model.forward_prefix_grid(tk_b, grid_c, z0, s0, use_bf16_trunk=use_bf16_trunk)
        p0 = res["p_rt"][:, 0]
        if use_chen:
            nll_b = float(chen_student_t_nll_fp64(y_b, p0, d_chen, ls_chen).item()) * len(y_b)
            c_nlls.append(nll_b)
        mu_ts = F.softplus(-safe_logit(p0) - dc).detach().cpu().numpy()
        c_preds_mu.append(mu_ts)
        c_obs_y.append(y_b.detach().cpu().numpy())

    cp = np.concatenate(c_preds_mu)
    cy = np.concatenate(c_obs_y)
    out["chen_val_116"] = {
        "n": int(len(cy)),
        "spearman_rho": float(spearmanr(cp, cy).statistic) if np.ptp(cp) > 0 else None,
        "rmse_log_ts": float(math.sqrt(float(np.mean((cp - cy) ** 2)))) if use_chen else None,
        "student_t_nll": float(sum(c_nlls) / len(cy)) if use_chen else None,
    }

    if use_eterna:
        ep_list = []
        for s in range(0, len(aux["e_val_toks"]), 128):
            e = min(s + 128, len(aux["e_val_toks"]))
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(use_bf16_trunk and device.type == "cuda")):
                He, _, _ = model.backbone(aux["e_val_toks"][s:e], valid_mask=aux["e_val_vm"][s:e])
            he32 = He.float()
            vm_b = aux["e_val_vm"][s:e]
            vm_f = vm_b.float().unsqueeze(-1)
            h_m = (he32 * vm_f).sum(dim=1) / vm_f.sum(dim=1).clamp(min=1.0)
            h_mx = he32.masked_fill(~vm_b.unsqueeze(-1), -torch.inf).max(dim=1).values
            pr = eterna_head(torch.cat([h_m, h_mx, aux["e_val_loh"][s:e]], dim=-1)).squeeze(-1)
            ep_list.append(pr.detach().cpu().numpy())
        ep_all = np.concatenate(ep_list)
        ey = aux["e_val_y"]
        per_lig = {}
        for l_nm, l_id in [("FMN", 0), ("Theo", 1), ("Trp", 2)]:
            ml = aux["e_val_lig_idx"] == l_id
            per_lig[l_nm] = float(spearmanr(ep_all[ml], ey[ml]).statistic) if np.ptp(ep_all[ml]) > 0 else None
        out["eterna_val_1446"] = {
            "n": int(len(ey)),
            "pooled_spearman_rho": float(spearmanr(ep_all, ey).statistic) if np.ptp(ep_all) > 0 else None,
            "per_ligand_spearman_rho": per_lig,
        }
    return out


def train_end_to_end_lora_arm(
    data: dict,
    aux: dict,
    k_states: int = 3,
    irreversible_k2: bool = True,
    top_b: int = 16,
    backbone_mode: str = "lora",
    lora_rank: int = 4,
    distill_weight: float = 0.10,
    use_chen: bool = False,
    use_eterna: bool = False,
    epochs: int = 4,
    batch_size: int = 64,
    seed: int = 2026,
    train_mask_key: str = "inner_train_idx",
    teacher_r_dev: torch.Tensor | None = None,
    use_bf16_trunk: bool = True,
    lp_init_pack: dict | None = None,
    resume_tag: str | None = None,
    lora_alpha: float = 8.0,
    schedule_horizon_epochs: int | None = None,
) -> tuple[PrefixCTMCModel, np.ndarray, dict]:
    """Train end-to-end PrefixCTMCModel strictly on dev indices (`16,384` inner_train or `24,576` train_dev)."""
    if distill_weight > 0.0 and teacher_r_dev is None:
        raise ValueError("Positive distill_weight requested without teacher_r_dev")

    sched_ep = int(epochs if schedule_horizon_epochs is None else schedule_horizon_epochs)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = data["tokens"].device

    model = PrefixCTMCModel(
        MODEL_DIR,
        backbone_mode=backbone_mode,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        k_states=k_states,
        n_stages=2,
        top_b=top_b,
        irreversible_k2=irreversible_k2,
        load_pretrained=(backbone_mode != "random_init"),
    ).to(device)

    arm_cache_dir = CKPT_DIR / "s2_arm_cache"
    arm_cache_dir.mkdir(parents=True, exist_ok=True)
    has_lp = int(lp_init_pack is not None and backbone_mode != "random_init")
    recipe_ver = (
        f"v4nat_iid_m{backbone_mode}_r{lora_rank}_a{lora_alpha:.1f}_ep{epochs}_sh{sched_ep}"
        f"_bf{int(use_bf16_trunk)}_lp{has_lp}_dw{distill_weight:.2f}_c{int(use_chen)}_e{int(use_eterna)}"
    )
    cache_pt = (
        arm_cache_dir / f"{resume_tag}_{recipe_ver}_K{k_states}_irr{int(irreversible_k2)}_B{top_b}_sd{seed}_{train_mask_key}.pt"
        if resume_tag is not None
        else None
    )
    if cache_pt is not None and cache_pt.exists():
        saved_c = torch.load(cache_pt, map_location="cpu", weights_only=False)
        model.load_state_dict({k: v.to(device) for k, v in saved_c["best_pack"]["model_state_dict"].items()})
        model.eval()
        print(f"    [Resume] Loaded cached S2 arm {cache_pt.name}", flush=True)
        return model, saved_c["dev_preds"], saved_c["best_pack"]

    if lp_init_pack is not None and backbone_mode != "random_init":
        # Kumar et al. (ICLR 2022) LP-FT initialization strictly from same train_mask_key & seed frozen probe!
        model.decoder.load_state_dict({k: v.to(device) for k, v in lp_init_pack["decoder_state"].items()}, strict=True)
        lphi = nn.Parameter(lp_init_pack["log_phi"].to(dtype=torch.float64, device=device).clone())
        roff = nn.Parameter(lp_init_pack["roff"].to(dtype=torch.float64, device=device).clone())
    else:
        lphi = nn.Parameter(torch.tensor(4.5, dtype=torch.float64, device=device))
        roff = nn.Parameter(torch.zeros(4, dtype=torch.float64, device=device))

    torch.manual_seed(seed + 7000)
    d_chen = nn.Parameter(torch.tensor(-0.2, dtype=torch.float64, device=device), requires_grad=use_chen)
    ls_chen = nn.Parameter(torch.tensor(0.0, dtype=torch.float64, device=device), requires_grad=use_chen)
    eterna_head = nn.Sequential(
        nn.LayerNorm(256 * 2 + 3), nn.Linear(256 * 2 + 3, 64), nn.SiLU(), nn.Linear(64, 1)
    ).to(device)
    if not use_eterna:
        eterna_head.requires_grad_(False)

    tr_indices = np.asarray(data[train_mask_key], dtype=np.int64)
    iv_idx = torch.tensor(data["inner_val_idx"], dtype=torch.long, device=device)
    steps_per_ep = max(1, math.ceil(len(tr_indices) / float(batch_size)))
    total_horizon_steps = max(1, sched_ep * steps_per_ep)
    w_d = max(1, math.ceil(0.05 * total_horizon_steps))
    w_l = max(1, math.ceil(0.10 * total_horizon_steps))

    def _cosine_tail(t_1based: int) -> float:
        denom = max(1, total_horizon_steps - w_l)
        prog = min(1.0, max(0, t_1based - w_l) / float(denom))
        return 0.1 + 0.45 * (1.0 + math.cos(math.pi * prog))

    def _dec_lr_lambda(k_zero: int) -> float:
        t = min(k_zero + 1, total_horizon_steps)
        return min(1.0, t / float(w_d)) * _cosine_tail(t)

    def _lora_lr_lambda(k_zero: int) -> float:
        t = min(k_zero + 1, total_horizon_steps)
        return min(1.0, t / float(w_l)) * _cosine_tail(t)

    core_dec_params = [p for p in model.decoder.parameters() if p.requires_grad]
    obs_params = [lphi, roff]
    dec_peak_lr = 1.0e-4 if (lp_init_pack is not None and backbone_mode != "random_init") else (1.5e-3 if backbone_mode == "random_init" else 1.2e-3)

    param_groups = []
    lr_lambdas = []
    all_opt_params: list[nn.Parameter] = []

    if backbone_mode == "lora":
        lora_b_params = [p for n, p in model.backbone.named_parameters() if p.requires_grad and n.endswith("lora_B")]
        lora_a_params = [p for n, p in model.backbone.named_parameters() if p.requires_grad and n.endswith("lora_A")]
        other_bb = [p for n, p in model.backbone.named_parameters() if p.requires_grad and not (n.endswith("lora_A") or n.endswith("lora_B"))]
        assert len(lora_b_params) == 102 and len(lora_a_params) == 102 and len(other_bb) == 0
        param_groups.append({"params": lora_b_params, "lr": 2.0e-4, "weight_decay": 0.0})
        lr_lambdas.append(_lora_lr_lambda)
        param_groups.append({"params": lora_a_params, "lr": 5.0e-5, "weight_decay": 0.0})
        lr_lambdas.append(_lora_lr_lambda)
        all_opt_params.extend(lora_b_params + lora_a_params)
    else:
        bb_params = [p for p in model.backbone.parameters() if p.requires_grad]
        if bb_params:
            param_groups.append({"params": bb_params, "lr": 5.0e-4, "weight_decay": 1.0e-4})
            lr_lambdas.append(_dec_lr_lambda)
            all_opt_params.extend(bb_params)

    param_groups.append({"params": core_dec_params, "lr": dec_peak_lr, "weight_decay": 1.0e-4})
    lr_lambdas.append(_dec_lr_lambda)
    param_groups.append({"params": obs_params, "lr": dec_peak_lr, "weight_decay": 0.0})
    lr_lambdas.append(_dec_lr_lambda)
    all_opt_params.extend(core_dec_params + obs_params)

    if use_chen:
        param_groups.append({"params": [d_chen, ls_chen], "lr": 1.5e-3, "weight_decay": 0.0})
        lr_lambdas.append(_dec_lr_lambda)
        all_opt_params.extend([d_chen, ls_chen])
    if use_eterna:
        et_ps = list(eterna_head.parameters())
        param_groups.append({"params": et_ps, "lr": 1.5e-3, "weight_decay": 1.0e-4})
        lr_lambdas.append(_dec_lr_lambda)
        all_opt_params.extend(et_ps)

    opt = torch.optim.AdamW(param_groups)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambdas)

    chen_probs = aux["chen_tr_weights"] / aux["chen_tr_weights"].sum()
    z0_c = torch.tensor([0.0], dtype=torch.float64, device=device)
    s0_c = torch.tensor([False], dtype=torch.bool, device=device)

    best_val = float("inf")
    best_pack = None
    epoch_history: list[dict] = []
    epoch0_val_mse = None

    def _eval_val_epoch_record(ep_num: int) -> tuple[float, dict]:
        model.eval()
        eterna_head.eval()
        with torch.no_grad():
            vp_e = predict_prefix_grid_global_dedup(
                model, data["tokens_cpu"][data["inner_val_idx"]], GRID7,
                data["z_cond7"], data["slow_cond7"], device, use_bf16_trunk=use_bf16_trunk,
            )
            if not torch.isfinite(vp_e).all():
                raise FloatingPointError(f"Nonfinite validation prediction at epoch {ep_num}")
            yv_e = data["p_obs7"][iv_idx]
            ok_e = torch.isfinite(yv_e)
            mse_e = float(torch.mean((vp_e[ok_e] - yv_e[ok_e]) ** 2).item())
            full_tmp = np.zeros((data["n_dev"], 7), dtype=np.float64)
            full_tmp[data["inner_val_idx"]] = vp_e.detach().cpu().numpy()
            ev_q = evaluate_predictions_comprehensive(full_tmp, data, data["inner_val_mask"])
            aux_q = evaluate_auxiliary_out_of_cluster(
                model, aux, d_chen.detach(), ls_chen.detach(), eterna_head,
                use_chen, use_eterna, device, use_bf16_trunk=use_bf16_trunk,
            )
            rec_e = {
                "epoch": ep_num,
                "val_all7_mse": mse_e,
                "all7_rmse_pp": ev_q["all7_rmse_pp"],
                "endpoint4_rmse_pp": ev_q["endpoint4_rmse_pp"],
                "unseen96_endpoint4_rmse_pp": ev_q["unseen96_endpoint4_rmse_pp"],
                "slow_ntp_delta_switch_rmse_pp": ev_q["slow_ntp_delta_switch_rmse_pp"],
                "auxiliary_out_of_cluster_val": aux_q,
            }
            return mse_e, rec_e

    if lp_init_pack is not None and backbone_mode != "random_init" and train_mask_key != "train_dev_idx":
        best_val, rec0 = _eval_val_epoch_record(0)
        epoch0_val_mse = best_val
        epoch_history.append(rec0)
        best_pack = {
            "model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "observation_state": {
                "log_phi": float(lphi.detach().cpu().item()),
                "roff": roff.detach().cpu().tolist(),
                "d_chen": float(d_chen.detach().cpu().item()),
                "ls_chen": float(ls_chen.detach().cpu().item()),
                "eterna_head": {k: v.detach().cpu().clone() for k, v in eterna_head.state_dict().items()},
            },
            "selected_epoch": 0,
            "epoch0_val_mse": epoch0_val_mse,
        }
    elif train_mask_key == "train_dev_idx" and epochs == 0:
        best_pack = {
            "model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "observation_state": {
                "log_phi": float(lphi.detach().cpu().item()),
                "roff": roff.detach().cpu().tolist(),
                "d_chen": float(d_chen.detach().cpu().item()),
                "ls_chen": float(ls_chen.detach().cpu().item()),
                "eterna_head": {k: v.detach().cpu().clone() for k, v in eterna_head.state_dict().items()},
            },
            "selected_epoch": 0,
            "epoch0_val_mse": None,
        }

    use_deterministic_dedup = backbone_mode != "random_init"

    for ep in range(epochs):
        model.train()
        if use_eterna:
            eterna_head.train()
        # Canonical uniform permutation without replacement directly on `tr_indices` (zero artificial prefix clustering!)
        rng_rows = np.random.default_rng([seed, ep, 0])
        rng_aux = np.random.default_rng([seed, ep, 1])
        ordered = rng_rows.permutation(tr_indices)

        for start in range(0, len(ordered), batch_size):
            b_np = np.asarray(ordered[start : start + batch_size], dtype=np.int64)
            bt = torch.tensor(b_np, dtype=torch.long, device=device)
            if use_deterministic_dedup:
                b_toks_np = data["tokens_cpu"][b_np]
                d_gpu = []
                for ell in GRID7:
                    if ell >= 120:
                        idx_a = torch.arange(len(bt), device=device)
                        d_gpu.append((idx_a, idx_a))
                    else:
                        sub = np.ascontiguousarray(b_toks_np[:, :ell])
                        v = sub.view(np.dtype((np.void, sub.shape[1] * sub.dtype.itemsize))).ravel()
                        _, fi, inv = np.unique(v, return_index=True, return_inverse=True)
                        d_gpu.append((torch.tensor(fi, dtype=torch.long, device=device), torch.tensor(inv, dtype=torch.long, device=device)))
            else:
                d_gpu = None

            out = model.forward_prefix_grid(
                data["tokens"][bt], GRID7, data["z_cond7"], data["slow_cond7"],
                prefix_dedup_groups=d_gpu, use_bf16_trunk=use_bf16_trunk,
            )
            p11 = out["p_rt"][:, data["rxn_to_cond"]]
            loss, _ = beta_binomial_nll_fp64(
                data["bound11"][bt], data["unbound11"][bt], p11, lphi, make_rxn_offset_vec(roff, device)
            )

            if distill_weight > 0.0:
                l_dist = torch.mean((out["terminal_reactivity"].float() - teacher_r_dev[bt]) ** 2)
                loss = loss + distill_weight * l_dist.to(torch.float64)

            if use_chen:
                L_pick = int(rng_aux.choice(aux["chen_tr_lengths"], p=chen_probs))
                tk_c, y_c = aux["chen_tr_buckets"][L_pick]
                ci_np = rng_aux.integers(0, len(tk_c), size=min(16, len(tk_c)), dtype=np.int64)
                ci = torch.tensor(ci_np, dtype=torch.long, device=device)
                kc = model.forward_prefix_grid(tk_c[ci], make_adaptive_prefix_grid(L_pick), z0_c, s0_c, use_bf16_trunk=use_bf16_trunk)
                loss = loss + 0.05 * chen_student_t_nll_fp64(y_c[ci], kc["p_rt"][:, 0], d_chen, ls_chen)

            if use_eterna:
                ei_np = rng_aux.integers(0, len(aux["e_tr_toks"]), size=32, dtype=np.int64)
                ei = torch.tensor(ei_np, dtype=torch.long, device=device)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(use_bf16_trunk and device.type == "cuda")):
                    He, _, _ = model.backbone(aux["e_tr_toks"][ei], valid_mask=aux["e_tr_vm"][ei])
                he32 = He.float()
                vm_b = aux["e_tr_vm"][ei]
                vm_f = vm_b.float().unsqueeze(-1)
                h_m = (he32 * vm_f).sum(dim=1) / vm_f.sum(dim=1).clamp(min=1.0)
                h_mx = he32.masked_fill(~vm_b.unsqueeze(-1), -torch.inf).max(dim=1).values
                pred_ar = eterna_head(torch.cat([h_m, h_mx, aux["e_tr_loh"][ei]], dim=-1)).squeeze(-1)
                loss = loss + 0.05 * F.huber_loss(pred_ar, aux["e_tr_y"][ei]).to(torch.float64)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_opt_params, 2.0, error_if_nonfinite=True)
            opt.step()
            sched.step()

        if train_mask_key == "train_dev_idx":
            if ep == epochs - 1:
                best_pack = {
                    "model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    "observation_state": {
                        "log_phi": float(lphi.detach().cpu().item()),
                        "roff": roff.detach().cpu().tolist(),
                        "d_chen": float(d_chen.detach().cpu().item()),
                        "ls_chen": float(ls_chen.detach().cpu().item()),
                        "eterna_head": {k: v.detach().cpu().clone() for k, v in eterna_head.state_dict().items()},
                    },
                    "selected_epoch": epochs,
                    "epoch0_val_mse": epoch0_val_mse,
                }
        else:
            v_err, rec_ep = _eval_val_epoch_record(ep + 1)
            epoch_history.append(rec_ep)
            if v_err < best_val:
                best_val = v_err
                best_pack = {
                    "model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    "observation_state": {
                        "log_phi": float(lphi.detach().cpu().item()),
                        "roff": roff.detach().cpu().tolist(),
                        "d_chen": float(d_chen.detach().cpu().item()),
                        "ls_chen": float(ls_chen.detach().cpu().item()),
                        "eterna_head": {k: v.detach().cpu().clone() for k, v in eterna_head.state_dict().items()},
                    },
                    "selected_epoch": ep + 1,
                    "epoch0_val_mse": epoch0_val_mse,
                }

    assert best_pack is not None
    best_pack["epoch_history"] = epoch_history
    model.load_state_dict({k: v.to(device) for k, v in best_pack["model_state_dict"].items()})
    eterna_head.load_state_dict({k: v.to(device) for k, v in best_pack["observation_state"]["eterna_head"].items()})
    d_c_best = torch.tensor(best_pack["observation_state"]["d_chen"], dtype=torch.float64, device=device)
    ls_c_best = torch.tensor(best_pack["observation_state"]["ls_chen"], dtype=torch.float64, device=device)
    best_pack["aux_val_metrics"] = evaluate_auxiliary_out_of_cluster(
        model, aux, d_c_best, ls_c_best, eterna_head, use_chen, use_eterna, device, use_bf16_trunk=use_bf16_trunk
    )

    model.eval()
    dev_preds = predict_prefix_grid_global_dedup(
        model, data["tokens_cpu"], GRID7, data["z_cond7"], data["slow_cond7"], device, use_bf16_trunk=use_bf16_trunk
    ).detach().cpu().numpy()
    if cache_pt is not None:
        tmp_pt = cache_pt.with_suffix(".tmp.pt")
        torch.save({"dev_preds": dev_preds, "best_pack": best_pack}, tmp_pt)
        tmp_pt.replace(cache_pt)
    return model, dev_preds, best_pack


def main():
    import argparse
    ap_s2 = argparse.ArgumentParser()
    ap_s2.add_argument("--s25-only-arms", type=str, default="", help="Optional comma-separated S2.5 arm names for parallel worker pre-caching")
    args_s2 = ap_s2.parse_args()
    s25_only_set = {x.strip() for x in args_s2.s25_only_arms.split(",") if x.strip()}

    t0 = time.time()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    data = load_stage2_dev_only(device)
    aux = prepare_auxiliary_datasets(device)
    val_mask = data["inner_val_mask"]
    obs_np = data["p_obs7_np"]
    bg_id = data["dev_bg_id"]
    val_squares = build_epistasis_squares_compact(data["x15_pm1"], val_mask)
    assert (len(val_squares["within_A"]), len(val_squares["cross"]), len(val_squares["within_B"])) == (1008, 6390, 128)

    s1_report_p = RES_DIR / "stage1_a100_report.json"
    if not s1_report_p.exists():
        raise FileNotFoundError(f"Mandatory Stage S1 report missing: {s1_report_p} (run Stage S1 before Stage S2!)")
    s1_rep = json.loads(s1_report_p.read_text())
    if s1_rep.get("status") != "STAGE1_ALL_GATES_PASSED":
        raise RuntimeError(f"Stage S1 gates did not pass ({s1_rep.get('status')}); refusing to launch Stage S2!")
    selected_trunk_mode = str(s1_rep["selected_trunk_mode"])
    if selected_trunk_mode not in ("bf16", "tf32", "true_fp32_required"):
        raise ValueError(f"Unknown Stage S1 selected_trunk_mode: {selected_trunk_mode}")
    use_bf16_trunk = selected_trunk_mode == "bf16"
    tf32_enabled = selected_trunk_mode != "true_fp32_required"
    torch.backends.cuda.matmul.allow_tf32 = tf32_enabled
    torch.backends.cudnn.allow_tf32 = tf32_enabled
    print(
        f"[S2.0] Validated trunk precision from Stage S1: {selected_trunk_mode} (use_bf16_trunk={use_bf16_trunk}, tf32_enabled={tf32_enabled})",
        flush=True,
    )

    s2_results = {
        "governance": {
            "n_dev_sequences_loaded": data["n_dev"],
            "n_outer_test_sequences_loaded": 0,
            "canonical_split_sha256": data["split_sha256"],
            "zero_depth_dev_audit": data["zero_depth_dev_audit"],
            "tf32_enabled": tf32_enabled,
            "selected_trunk_mode": selected_trunk_mode,
            "use_bf16_trunk": use_bf16_trunk,
            "structural_9bzc_used_in_s2_selection": False,
        },
        "baselines": {},
        "holdouts": {},
        "ablations": {},
        "bootstrap_comparisons": {},
    }
    saved_preds = {}

    # ------------------------------------------------------------------
    # PART 1: Classical / Interim & Black-Box / Equilibrium Baselines (Inner-Train -> Inner-Val)
    # ------------------------------------------------------------------
    print("[S2.1] Fitting M0, M1, M2, M3 (120), M3_Nested124 & MLP15 tabular baselines on 16,384 inner_train...", flush=True)
    for m_tag in ("M0", "M1", "M2", "M3", "M3_Nested124"):
        f_mat = build_interim_features(data["x15_pm1"], m_tag)
        p_m, _ = fit_tabular_logistic_per_condition(f_mat, data, device, train_mask_key="inner_train_mask")
        saved_preds[m_tag] = p_m
        s2_results["baselines"][m_tag] = evaluate_predictions_comprehensive(p_m, data, val_mask, val_squares)
        print(f"  {m_tag}: ep4 RMSE = {s2_results['baselines'][m_tag]['endpoint4_rmse_pp']:.3f} pp", flush=True)

    p_mlp15, mlp15_val_pack = fit_mlp15_baseline(data, device, train_mask_key="inner_train_idx")
    saved_preds["MLP15_BlackBox"] = p_mlp15
    s2_results["baselines"]["MLP15_BlackBox"] = evaluate_predictions_comprehensive(p_mlp15, data, val_mask, val_squares)
    print(f"  MLP15_BlackBox: ep4 RMSE = {s2_results['baselines']['MLP15_BlackBox']['endpoint4_rmse_pp']:.3f} pp", flush=True)

    print("[S2.2] Building zero-thrash VRAM+RAM compact upper-triangle frozen RibonanzaNet cache across 24,576 train_dev rows ONLY...", flush=True)
    bb_frozen = RibonanzaBackbone(MODEL_DIR, mode="frozen").to(device).eval()
    # Step A: Encode GRID_HUMAN3 = (62, 105, 122, 134) first (~0.5 GB VRAM + ~54 GB CPU RAM), fit Rung0/FM_BB/Human3, then free (62, 105, 122)
    # while retaining `134` + `teacher_r_dev` so peak CPU RAM stays <= 54 GB / 83.5 GB and peak GPU VRAM stays <= 16 GB / 39.5 GB!
    cache_human = CompactDevPrefixCache(bb_frozen, data["tokens"], GRID_HUMAN3, CACHE_DIR, use_bf16_trunk=use_bf16_trunk)
    teacher_r_dev = cache_human.teacher_r_dev
    assert teacher_r_dev is not None
    shared_134 = {134: cache_human.entries[134]}
    torch.cuda.empty_cache()

    print("[S2.2b] Fitting Rung-0 Equilibrium Boltzmann FM, Frozen FM-BlackBox-MLP, and Human-Landmark comparators...", flush=True)
    head_best_epochs = {}
    for tag_eq, head_mod in [
        ("Rung0_Equilibrium_Boltzmann_Pure", Rung0EquilibriumHead(top_b=16, allow_ntp_shift=False).to(device)),
        ("Rung0_Equilibrium_Boltzmann_NTPShift", Rung0EquilibriumHead(top_b=16, allow_ntp_shift=True).to(device)),
        ("FM_BlackBox_Frozen", FMBlackBoxHead().to(device)),
    ]:
        _, p_out, h_pack = train_full134_head_arm(head_mod, cache_human, data, epochs=35)
        head_best_epochs[tag_eq] = h_pack["best_epoch"]
        saved_preds[tag_eq] = p_out
        s2_results["baselines"][tag_eq] = evaluate_predictions_comprehensive(p_out, data, val_mask, val_squares)
        print(f"  {tag_eq}: ep4 RMSE = {s2_results['baselines'][tag_eq]['endpoint4_rmse_pp']:.3f} pp", flush=True)

    _, p_human3 = train_cached_decoder_arm(cache_human, data, GRID_HUMAN3, k_states=3, top_b=16, irreversible_k2=False)
    saved_preds["PrefixCTMC_FixedLandmarks_62_105_122"] = p_human3
    s2_results["baselines"]["PrefixCTMC_FixedLandmarks_62_105_122"] = evaluate_predictions_comprehensive(p_human3, data, val_mask, val_squares)
    print(f"  PrefixCTMC_FixedLandmarks_62_105_122: ep4 RMSE = {s2_results['baselines']['PrefixCTMC_FixedLandmarks_62_105_122']['endpoint4_rmse_pp']:.3f} pp", flush=True)
    cache_human.entries.clear()
    del cache_human
    torch.cuda.empty_cache()

    # Step B: Encode GRID7 = (20, 40, 60, 80, 100, 120, 134) reusing `134` (`20..100` in GPU VRAM = ~6.2 GB; `120, 134` in CPU RAM = ~47.8 GB)!
    cache = CompactDevPrefixCache(
        bb_frozen, data["tokens"], GRID7, CACHE_DIR, use_bf16_trunk=use_bf16_trunk, shared_entries=shared_134
    )
    del bb_frozen, shared_134
    torch.cuda.empty_cache()

    print(
        f"  [VRAM Audit] Allocated={torch.cuda.memory_allocated()/1e9:.2f} GB | MaxAllocated={torch.cuda.max_memory_allocated()/1e9:.2f} GB",
        flush=True,
    )
    s2_results["governance"]["post_cache_vram_allocated_gb"] = round(torch.cuda.memory_allocated() / 1e9, 3)

    # ------------------------------------------------------------------
    # PART 2: Clean Condition-Holdout Physical Laws BEFORE Joint 7-Condition Selection (P0-03, P0-04, P1-02)
    # ------------------------------------------------------------------
    print("[S2.3] Running Clean Condition Holdouts H1 (Endpoint-Only -> Unseen Doses) & H2 (500uM -> 1-Scalar 32-Anchor 100uM)...", flush=True)
    ep_rxns = [0, 1, 5, 6, 7, 8, 9, 10]

    # H1 independent K selection strictly on endpoint4 validation RMSE (ZERO intermediate-dose info!)
    h1_candidates = {}
    for k_nm, k_v, irr_v in [("K2_irr", 2, True), ("K2_rev", 2, False), ("K3_rev", 3, False)]:
        _, p_hk = train_cached_decoder_arm(cache, data, GRID7, k_states=k_v, top_b=16, irreversible_k2=irr_v, allowed_rxn_cols=ep_rxns)
        h1_candidates[k_nm] = p_hk
    ci_h1_2r = paired_crossed_block_bootstrap_ci(h1_candidates["K2_irr"], h1_candidates["K2_rev"], obs_np, val_mask, cols=(0, 4, 5, 6), bg_id=bg_id)
    h1_inc = "K2_rev" if ci_h1_2r["exceeds_0p25pp_margin"] else "K2_irr"
    ci_h1_3 = paired_crossed_block_bootstrap_ci(h1_candidates[h1_inc], h1_candidates["K3_rev"], obs_np, val_mask, cols=(0, 4, 5, 6), bg_id=bg_id)
    h1_winner = "K3_rev" if ci_h1_3["exceeds_0p25pp_margin"] else h1_inc
    p_h1_kin = h1_candidates[h1_winner]

    # Matched endpoint-only H1 controls!
    _, p_h1_rung0, _ = train_full134_head_arm(
        Rung0EquilibriumHead(top_b=16, allow_ntp_shift=True).to(device), cache, data, allowed_rxn_cols=ep_rxns, epochs=35
    )
    _, p_h1_fmbb, _ = train_full134_head_arm(
        FMBlackBoxHead().to(device), cache, data, allowed_rxn_cols=ep_rxns, epochs=35
    )
    p_h1_mlp15, _ = fit_mlp15_baseline(data, device, allowed_rxn_cols=ep_rxns)

    # Log-concentration linear logit interpolation control between 0 mM and 1 mM endpoints (on BOTH PrefixCTMC and MLP15 endpoints!)
    def _make_endpoint_linlogit(p_ep: np.ndarray) -> np.ndarray:
        lg0 = np.log(np.clip(p_ep[:, 0:1], 1e-6, 1 - 1e-6) / (1.0 - np.clip(p_ep[:, 0:1], 1e-6, 1 - 1e-6)))
        lg1 = np.log(np.clip(p_ep[:, 4:5], 1e-6, 1 - 1e-6) / (1.0 - np.clip(p_ep[:, 4:5], 1e-6, 1 - 1e-6)))
        wz = np.array([(math.log10(z) - (-2.0)) / (0.0 - (-2.0)) for z in (0.0316, 0.100, 0.316)], dtype=np.float64)[None, :]
        out_l = p_ep.copy()
        out_l[:, 1:4] = 1.0 / (1.0 + np.exp(-(lg0 + np.clip(wz, 0.0, 1.0) * (lg1 - lg0))))
        return out_l

    p_h1_lin = _make_endpoint_linlogit(p_h1_kin)
    p_h1_mlp15_lin = _make_endpoint_linlogit(p_h1_mlp15)

    s2_results["holdouts"]["H1_selected_K_strictly_on_endpoints"] = h1_winner
    for h1_nm, p_h1_arr in [
        ("H1_DoseInterp_PrefixCTMC_Selected", p_h1_kin),
        ("H1_DoseInterp_PrefixCTMC_FixedK3", h1_candidates["K3_rev"]),
        ("H1_DoseInterp_Rung0_Equilibrium_EndpointOnly", p_h1_rung0),
        ("H1_DoseInterp_FM_BlackBox_EndpointOnly", p_h1_fmbb),
        ("H1_DoseInterp_MLP15_EndpointOnly", p_h1_mlp15),
        ("H1_DoseInterp_LinearLogitControl", p_h1_lin),
        ("H1_DoseInterp_MLP15_LinearLogitControl", p_h1_mlp15_lin),
    ]:
        s2_results["holdouts"][h1_nm] = evaluate_predictions_comprehensive(p_h1_arr, data, val_mask, val_squares)

    s2_results["holdouts"]["H1_paired_bootstrap_cis"] = {
        "PrefixCTMC_vs_LinearLogitControl_intermediate3": paired_crossed_block_bootstrap_ci(
            p_h1_lin, p_h1_kin, obs_np, val_mask, cols=(1, 2, 3), bg_id=bg_id
        ),
        "PrefixCTMC_vs_Rung0_intermediate3": paired_crossed_block_bootstrap_ci(
            p_h1_rung0, p_h1_kin, obs_np, val_mask, cols=(1, 2, 3), bg_id=bg_id
        ),
        "PrefixCTMC_vs_FM_BlackBox_intermediate3": paired_crossed_block_bootstrap_ci(
            p_h1_fmbb, p_h1_kin, obs_np, val_mask, cols=(1, 2, 3), bg_id=bg_id
        ),
        "PrefixCTMC_vs_MLP15_intermediate3": paired_crossed_block_bootstrap_ci(
            p_h1_mlp15, p_h1_kin, obs_np, val_mask, cols=(1, 2, 3), bg_id=bg_id
        ),
        "PrefixCTMC_vs_MLP15_LinearLogit_intermediate3": paired_crossed_block_bootstrap_ci(
            p_h1_mlp15_lin, p_h1_kin, obs_np, val_mask, cols=(1, 2, 3), bg_id=bg_id
        ),
        "PrefixCTMC_vs_FM_BlackBox_DeltaI_316uM": paired_square_delta_i_bootstrap_ci(
            p_h1_fmbb, p_h1_kin, obs_np, val_squares["cross"], bg_id
        ),
        "PrefixCTMC_vs_MLP15_DeltaI_316uM": paired_square_delta_i_bootstrap_ci(
            p_h1_mlp15, p_h1_kin, obs_np, val_squares["cross"], bg_id
        ),
    }

    print(
        f"  [H1 Done] winner={h1_winner} | PrefixCTMC int3={s2_results['holdouts']['H1_DoseInterp_PrefixCTMC_Selected']['intermediate3_rmse_pp']:.3f} pp"
        f" | PrefixCTMC_LinLogit int3={s2_results['holdouts']['H1_DoseInterp_LinearLogitControl']['intermediate3_rmse_pp']:.3f} pp"
        f" | Rung0 int3={s2_results['holdouts']['H1_DoseInterp_Rung0_Equilibrium_EndpointOnly']['intermediate3_rmse_pp']:.3f} pp"
        f" | FM_BB int3={s2_results['holdouts']['H1_DoseInterp_FM_BlackBox_EndpointOnly']['intermediate3_rmse_pp']:.3f} pp"
        f" | MLP15 int3={s2_results['holdouts']['H1_DoseInterp_MLP15_EndpointOnly']['intermediate3_rmse_pp']:.3f} pp",
        flush=True,
    )

    # H2 independent K selection strictly on fast 500 uM reactions [0..6] (ZERO 100 uM NTP info!)
    fast_rxns = [0, 1, 2, 3, 4, 5, 6]
    h2_decs, h2_preds = {}, {}
    for k_nm, k_v, irr_v in [("K2_irr", 2, True), ("K2_rev", 2, False), ("K3_rev", 3, False)]:
        d_hk, p_hk = train_cached_decoder_arm(cache, data, GRID7, k_states=k_v, top_b=16, irreversible_k2=irr_v, allowed_rxn_cols=fast_rxns)
        h2_decs[k_nm] = d_hk
        h2_preds[k_nm] = p_hk
    ci_h2_2r = paired_crossed_block_bootstrap_ci(h2_preds["K2_irr"], h2_preds["K2_rev"], obs_np, val_mask, cols=(0, 1, 2, 3, 4), bg_id=bg_id)
    h2_inc = "K2_rev" if ci_h2_2r["exceeds_0p25pp_margin"] else "K2_irr"
    ci_h2_3 = paired_crossed_block_bootstrap_ci(h2_preds[h2_inc], h2_preds["K3_rev"], obs_np, val_mask, cols=(0, 1, 2, 3, 4), bg_id=bg_id)
    h2_winner = "K3_rev" if ci_h2_3["exceeds_0p25pp_margin"] else h2_inc

    def _calibrate_h2_single_scalar(dec_fast: UniversalKineticDecoder) -> tuple[np.ndarray, np.ndarray, float, int]:
        dec_fast.eval()
        dec_fast.requires_grad_(False)
        def _score_all_slabs(d_mod: UniversalKineticDecoder) -> np.ndarray:
            arr = np.zeros((data["n_dev"], 7), dtype=np.float64)
            with torch.no_grad():
                for dev_rows_sl, gpu_slab in cache.iter_contiguous_slabs(GRID7, slab_size=2048, shuffle=False):
                    for s in range(0, len(dev_rows_sl), 128):
                        li = torch.arange(s, min(s + 128, len(dev_rows_sl)), dtype=torch.long, device=device)
                        bt = dev_rows_sl[li]
                        tr_l, vel_l, dw_l, term_lr = cache.score_batch(d_mod, bt, GRID7, slab_override=(gpu_slab, li))
                        arr[bt.detach().cpu().numpy()] = d_mod.propagate_kinetics_fp64(
                            tr_l, vel_l, dw_l, term_lr, data["z_cond7"], data["slow_cond7"]
                        )["p_rt"].detach().cpu().numpy()
            return arr

        # First score uncalibrated gamma_100 == 1.0 (no slow-NTP slowdown)
        dec_fast.log_gamma_100.fill_(0.0)
        p_uncal = _score_all_slabs(dec_fast)

        # P0-04 fix: Optimize EXACTLY ONE SCALAR (log_gamma_100) with frozen fast-fitted dispersion!
        dec_fast.log_gamma_100.fill_(math.log(2.5))
        dec_fast.log_gamma_100.requires_grad_(True)
        anc_t = torch.as_tensor(data["anchor32_idx"], dtype=torch.long, device=device)
        assert anc_t.numel() == 32 and anc_t.unique().numel() == 32
        assert bool(data["inner_train_mask"][anc_t.detach().cpu().numpy()].all())

        with torch.no_grad():
            anchor_terms = cache.score_batch(dec_fast, anc_t, GRID7)
        fixed_log_phi = dec_fast.fitted_log_phi.detach()
        b_anc = data["bound11"][anc_t, 7:11]
        u_anc = data["unbound11"][anc_t, 7:11]
        n_nonzero_anc_rxns = int(((b_anc + u_anc) >= 1).sum().item())

        opt_anc = torch.optim.LBFGS([dec_fast.log_gamma_100], lr=0.5, max_iter=80, line_search_fn="strong_wolfe")

        def _anc_closure():
            opt_anc.zero_grad()
            kin = dec_fast.propagate_kinetics_fp64(*anchor_terms, data["z_cond7"][5:], data["slow_cond7"][5:])
            p4 = kin["p_rt"].repeat_interleave(2, dim=1)
            loss, _ = beta_binomial_nll_fp64(b_anc, u_anc, p4, fixed_log_phi)
            loss.backward()
            return loss

        opt_anc.step(_anc_closure)
        gamma_100 = float(dec_fast.log_gamma_100.detach().double().clamp(-10.0, 10.0).exp().item())
        p_cal = _score_all_slabs(dec_fast)
        return p_uncal, p_cal, gamma_100, n_nonzero_anc_rxns

    p_h2_uncal, p_h2_cal, gamma_h2_sel, n_anc_rxn = _calibrate_h2_single_scalar(h2_decs[h2_winner])
    _, p_h2_k3_cal, gamma_h2_k3, _ = _calibrate_h2_single_scalar(h2_decs["K3_rev"])

    # Matched 1-scalar 32-anchor Equilibrium Boltzmann comparator!
    r0_h2_mod, p_r0_h2_uncal, _ = train_full134_head_arm(
        Rung0EquilibriumHead(top_b=16, allow_ntp_shift=True).to(device), cache, data, allowed_rxn_cols=fast_rxns, epochs=35
    )
    r0_h2_mod.eval()
    r0_h2_mod.requires_grad_(False)
    r0_h2_mod.ntp_logit_shift.fill_(0.0)
    r0_h2_mod.ntp_logit_shift.requires_grad_(True)
    anc_t = torch.as_tensor(data["anchor32_idx"], dtype=torch.long, device=device)
    with torch.no_grad():
        hu_a, pu_a, linv_a = cache.fetch_unique(134, anc_t)
    opt_r0_anc = torch.optim.LBFGS([r0_h2_mod.ntp_logit_shift], lr=0.5, max_iter=80, line_search_fn="strong_wolfe")

    def _r0_anc_closure():
        opt_r0_anc.zero_grad()
        p2 = r0_h2_mod.forward_from_full(hu_a, pu_a, data["z_cond7"][5:], data["slow_cond7"][5:])[linv_a]
        loss, _ = beta_binomial_nll_fp64(
            data["bound11"][anc_t, 7:11], data["unbound11"][anc_t, 7:11], p2.repeat_interleave(2, dim=1), r0_h2_mod.fitted_log_phi.detach()
        )
        loss.backward()
        return loss

    opt_r0_anc.step(_r0_anc_closure)
    p_r0_h2_cal = np.zeros((data["n_dev"], 7), dtype=np.float64)
    with torch.no_grad():
        for dev_rows_sl, gpu_slab in cache.iter_contiguous_slabs((134,), slab_size=2048, shuffle=False):
            for s in range(0, len(dev_rows_sl), 256):
                li = torch.arange(s, min(s + 256, len(dev_rows_sl)), dtype=torch.long, device=device)
                bt = dev_rows_sl[li]
                if 134 in gpu_slab:
                    p_ck = r0_h2_mod.forward_from_full(gpu_slab[134][0][li], gpu_slab[134][1][li], data["z_cond7"], data["slow_cond7"])
                else:
                    hu, pu, linv = cache.fetch_unique(134, bt)
                    p_ck = r0_h2_mod.forward_from_full(hu, pu, data["z_cond7"], data["slow_cond7"])[linv]
                p_r0_h2_cal[bt.detach().cpu().numpy()] = p_ck.detach().cpu().numpy()

    ev_h2_cal = evaluate_predictions_comprehensive(p_h2_cal, data, val_mask, val_squares)
    ev_h2_cal["calibrated_1scalar_gamma_100"] = gamma_h2_sel
    ev_h2_cal["n_nonzero_anchor_reactions"] = n_anc_rxn
    ev_h2_cal["selected_K_strictly_on_fast500"] = h2_winner
    s2_results["holdouts"]["H2_SlowNTP_Uncalibrated_Gamma1_PrefixCTMC"] = evaluate_predictions_comprehensive(p_h2_uncal, data, val_mask, val_squares)
    s2_results["holdouts"]["H2_SlowNTP_1Scalar32Anchor_PrefixCTMC_Selected"] = ev_h2_cal
    ev_h2_k3 = evaluate_predictions_comprehensive(p_h2_k3_cal, data, val_mask, val_squares)
    ev_h2_k3["calibrated_1scalar_gamma_100"] = gamma_h2_k3
    s2_results["holdouts"]["H2_SlowNTP_1Scalar32Anchor_PrefixCTMC_FixedK3"] = ev_h2_k3
    s2_results["holdouts"]["H2_SlowNTP_1Scalar32Anchor_Rung0_Equilibrium"] = evaluate_predictions_comprehensive(p_r0_h2_cal, data, val_mask, val_squares)

    ds_obs_1d = ((obs_np[:, 6] - obs_np[:, 5]) - (obs_np[:, 4] - obs_np[:, 0]))[:, None]
    ds_r0_1d = ((p_r0_h2_cal[:, 6] - p_r0_h2_cal[:, 5]) - (p_r0_h2_cal[:, 4] - p_r0_h2_cal[:, 0]))[:, None]
    ds_kf_1d = ((p_h2_cal[:, 6] - p_h2_cal[:, 5]) - (p_h2_cal[:, 4] - p_h2_cal[:, 0]))[:, None]
    s2_results["holdouts"]["H2_paired_bootstrap_cis"] = {
        "PrefixCTMC_vs_Rung0_32Anchor_slow100_2cond": paired_crossed_block_bootstrap_ci(
            p_r0_h2_cal, p_h2_cal, obs_np, val_mask, cols=(5, 6), bg_id=bg_id
        ),
        "PrefixCTMC_vs_Rung0_32Anchor_DeltaS_switch": paired_crossed_block_bootstrap_ci(
            ds_r0_1d, ds_kf_1d, ds_obs_1d, val_mask, cols=(0,), bg_id=bg_id
        ),
    }

    print(
        f"  [H2 Done] winner={h2_winner} | gamma_100={gamma_h2_sel:.3f}"
        f" | PrefixCTMC_32Anc slow100={ev_h2_cal['slow100_2cond_rmse_pp']:.3f} pp (uncal={s2_results['holdouts']['H2_SlowNTP_Uncalibrated_Gamma1_PrefixCTMC']['slow100_2cond_rmse_pp']:.3f} pp)"
        f" | Rung0_32Anc slow100={s2_results['holdouts']['H2_SlowNTP_1Scalar32Anchor_Rung0_Equilibrium']['slow100_2cond_rmse_pp']:.3f} pp",
        flush=True,
    )

    # ------------------------------------------------------------------
    # PART 3A: Joint Frozen-Trunk Sweeps (Faithful K*, B*, and Causality Controls; ZERO 9BZC Peek!)
    # ------------------------------------------------------------------
    print("[S2.4] Running joint K-state escalation, Top-B contact sparsity, and causality sweeps...", flush=True)
    k_specs = [
        ("K2_CaptureEscape", 2, True),
        ("K2_Reversible", 2, False),
        ("K3_TrapReversible", 3, False),
        ("K4_General", 4, False),
    ]
    k_decs = {}
    for k_name, k_val, irr in k_specs:
        d_k, pk = train_cached_decoder_arm(cache, data, GRID7, k_states=k_val, top_b=16, irreversible_k2=irr)
        k_decs[k_name] = d_k
        saved_preds[f"Frozen_{k_name}"] = pk
        ev = evaluate_predictions_comprehensive(pk, data, val_mask, val_squares)
        s2_results["ablations"][f"Frozen_{k_name}"] = ev
        print(f"  Frozen_{k_name}: all7={ev['all7_rmse_pp']:.3f} pp | ep4={ev['endpoint4_rmse_pp']:.3f} pp", flush=True)

    # P1-05 fix: Unrounded step-up selection against the actual retained incumbent!
    inc_name, k_selected, irr_selected = "K2_CaptureEscape", 2, True
    for cand_name, cand_k, cand_irr in k_specs[1:]:
        ci_all = paired_crossed_block_bootstrap_ci(
            saved_preds[f"Frozen_{inc_name}"], saved_preds[f"Frozen_{cand_name}"], obs_np, val_mask, bg_id=bg_id
        )
        ds_inc = ((saved_preds[f"Frozen_{inc_name}"][:, 6] - saved_preds[f"Frozen_{inc_name}"][:, 5]) - (saved_preds[f"Frozen_{inc_name}"][:, 4] - saved_preds[f"Frozen_{inc_name}"][:, 0]))[:, None]
        ds_cnd = ((saved_preds[f"Frozen_{cand_name}"][:, 6] - saved_preds[f"Frozen_{cand_name}"][:, 5]) - (saved_preds[f"Frozen_{cand_name}"][:, 4] - saved_preds[f"Frozen_{cand_name}"][:, 0]))[:, None]
        ci_ds = paired_crossed_block_bootstrap_ci(ds_inc, ds_cnd, ds_obs_1d, val_mask, cols=(0,), bg_id=bg_id)
        s2_results["bootstrap_comparisons"][f"{cand_name}_vs_{inc_name}_all7"] = ci_all
        s2_results["bootstrap_comparisons"][f"{cand_name}_vs_{inc_name}_DeltaS"] = ci_ds
        if ci_all["exceeds_0p25pp_margin"] or (ci_all["ci95_lo_pp"] >= -0.10 and ci_ds["exceeds_0p25pp_margin"]):
            inc_name, k_selected, irr_selected = cand_name, cand_k, cand_irr
    print(f"  -> Selected K_arm = {inc_name} (K*={k_selected}, irr*={irr_selected})", flush=True)

    for b_val in (0, 8, 16, 32):
        lbl_b = "Frozen_B0_DecoderPairFree" if b_val == 0 else f"Frozen_B{b_val}"
        _, pb = train_cached_decoder_arm(cache, data, GRID7, k_states=k_selected, top_b=b_val, irreversible_k2=irr_selected)
        saved_preds[lbl_b] = pb
        s2_results["ablations"][lbl_b] = evaluate_predictions_comprehensive(pb, data, val_mask, val_squares)
        print(f"  {lbl_b}: all7={s2_results['ablations'][lbl_b]['all7_rmse_pp']:.3f} pp | ep4={s2_results['ablations'][lbl_b]['endpoint4_rmse_pp']:.3f} pp", flush=True)

    b_inc_lbl, b_selected = "Frozen_B0_DecoderPairFree", 0
    for b_cand in (8, 16, 32):
        c_lbl = f"Frozen_B{b_cand}"
        ci_b = paired_crossed_block_bootstrap_ci(saved_preds[b_inc_lbl], saved_preds[c_lbl], obs_np, val_mask, bg_id=bg_id)
        s2_results["bootstrap_comparisons"][f"B{b_cand}_vs_{b_inc_lbl}_all7"] = ci_b
        if ci_b["exceeds_0p25pp_margin"]:
            b_inc_lbl, b_selected = c_lbl, b_cand
    print(f"  -> Selected B* = {b_selected} (strict 0.25 pp parsimony rule, zero overrides)", flush=True)

    # Causality falsification controls (P1-03: G=1 static has positive total exposure 5.7!)
    _, pg1 = train_cached_decoder_arm(cache, data, (134, 134), k_states=k_selected, top_b=b_selected, irreversible_k2=irr_selected)
    saved_preds["Causality_G1_StaticFullWithLigandExposure"] = pg1
    s2_results["ablations"]["Causality_G1_StaticFullWithLigandExposure"] = evaluate_predictions_comprehensive(pg1, data, val_mask, val_squares)

    _, prev = train_cached_decoder_arm(cache, data, GRID7, k_states=k_selected, top_b=b_selected, irreversible_k2=irr_selected, reverse_time=True)
    saved_preds["Causality_G7_TimeReversed"] = prev
    s2_results["ablations"]["Causality_G7_TimeReversed"] = evaluate_predictions_comprehensive(prev, data, val_mask, val_squares)

    s2_results["bootstrap_comparisons"]["G7_Causal_vs_G1_Static"] = suite_paired_bootstrap_cis(pg1, saved_preds[b_inc_lbl], data, val_squares)
    s2_results["bootstrap_comparisons"]["G7_Causal_vs_G7_TimeReversed"] = suite_paired_bootstrap_cis(prev, saved_preds[b_inc_lbl], data, val_squares)

    # Fixed-checkpoint pure operator-order reversal & commutator-free integrated generator tests (Codex Physics Audit P0!):
    # Keeps EVERY stage weight W_{gs}, dwell d_g, generator Q_{gs}, and terminal readout s_a FIXED:
    #   (1) F_<- : reverses ONLY the chronological matrix-exponential product order (both K2_irr and K3_rev run through the
    #       exact same reversed matrix-product loop — zero tautological shortcuts!)
    #   (2) F_integrated : evaluates exp(sum_{g,s} tau_{gs} Q_{gs}) in a single exponential, removing Magnus commutators [A_h, A_j]!
    def _eval_fixed_operator_interventions(dec_fixed: UniversalKineticDecoder) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        from src.prefix_ctmc import stochastic_matrix_exp_fp64
        dec_fixed.eval()
        arr_fwd = np.zeros((data["n_dev"], 7), dtype=np.float64)
        arr_rev = np.zeros((data["n_dev"], 7), dtype=np.float64)
        arr_int = np.zeros((data["n_dev"], 7), dtype=np.float64)
        with torch.no_grad():
            for dev_rows_sl, gpu_slab in cache.iter_contiguous_slabs(GRID7, slab_size=2048, shuffle=False):
                for s in range(0, len(dev_rows_sl), 128):
                    li = torch.arange(s, min(s + 128, len(dev_rows_sl)), dtype=torch.long, device=device)
                    bt = dev_rows_sl[li]
                    tr_l, vel_l, dw_l, term_lr = cache.score_batch(dec_fixed, bt, GRID7, reverse_time=False, slab_override=(gpu_slab, li))
                    p_fwd_b = dec_fixed.propagate_kinetics_fp64(tr_l, vel_l, dw_l, term_lr, data["z_cond7"], data["slow_cond7"])["p_rt"]
                    W_orig, _ = dec_fixed.compute_stage_weights_fp64(vel_l, dw_l)
                    n_b_loc = len(bt)
                    n_c_loc = len(data["z_cond7"])
                    z64 = data["z_cond7"].to(torch.float64).unsqueeze(0).expand(n_b_loc, n_c_loc)
                    slow_b = data["slow_cond7"].unsqueeze(0).expand(n_b_loc, n_c_loc)
                    g100 = torch.exp(dec_fixed.log_gamma_100.to(torch.float64).clamp(-10.0, 10.0))
                    g_tr = torch.where(slow_b, g100, torch.ones_like(z64))
                    g_esc = (
                        torch.where(slow_b, torch.exp(dec_fixed.log_gamma_100_esc.to(torch.float64).clamp(-10.0, 10.0)), torch.ones_like(z64))
                        if dec_fixed.separate_escape_clock
                        else g_tr
                    )
                    r_tm = torch.exp(term_lr.to(torch.float64).clamp(-25.0, 25.0))
                    s_tm = 1.0 / (1.0 + g_esc.unsqueeze(-1) * r_tm.unsqueeze(1))

                    p_st_rev = torch.zeros((n_b_loc, n_c_loc, dec_fixed.k_states), dtype=torch.float64, device=device)
                    p_st_rev[:, :, 0] = 1.0
                    A_sum = torch.zeros((n_b_loc, n_c_loc, dec_fixed.k_states, dec_fixed.k_states), dtype=torch.float64, device=device)
                    d_idx = torch.arange(dec_fixed.k_states, device=device)

                    for g_rev in range(len(tr_l) - 1, -1, -1):
                        d_gv = float(dw_l[g_rev])
                        rates_g = torch.exp(tr_l[g_rev].to(torch.float64).clamp(-25.0, dec_fixed.max_general_log_rate))
                        for s_rev in range(dec_fixed.n_stages - 1, -1, -1):
                            tau_gs = g_tr * (d_gv * W_orig[:, g_rev, s_rev]).unsqueeze(1)
                            Q = torch.zeros((n_b_loc, n_c_loc, dec_fixed.k_states, dec_fixed.k_states), dtype=torch.float64, device=device)
                            for ch_i, (sa, db, is_l) in enumerate(dec_fixed.transitions):
                                kv = rates_g[:, s_rev, ch_i].unsqueeze(1)
                                Q[:, :, sa, db] = Q[:, :, sa, db] + ((z64 * kv) if is_l else kv.expand(-1, n_c_loc))
                            Q[:, :, d_idx, d_idx] = -Q.sum(dim=-1)
                            A_step = tau_gs.unsqueeze(-1).unsqueeze(-1) * Q
                            A_sum = A_sum + A_step
                            P_step = stochastic_matrix_exp_fp64(A_step)
                            p_st_rev = torch.matmul(p_st_rev.unsqueeze(-2), P_step).squeeze(-2)

                    P_int = stochastic_matrix_exp_fp64(A_sum)
                    p_st_int = P_int[:, :, 0, :]
                    bt_np = bt.detach().cpu().numpy()
                    arr_fwd[bt_np] = p_fwd_b.detach().cpu().numpy()
                    arr_rev[bt_np] = (p_st_rev * s_tm).sum(dim=-1).detach().cpu().numpy()
                    arr_int[bt_np] = (p_st_int * s_tm).sum(dim=-1).detach().cpu().numpy()
        return arr_fwd, arr_rev, arr_int

    p_k2irr_fixed_fwd, p_k2irr_fixed_rev, p_k2irr_fixed_int = _eval_fixed_operator_interventions(k_decs["K2_CaptureEscape"])
    p_k3rev_fixed_fwd, p_k3rev_fixed_rev, p_k3rev_fixed_int = _eval_fixed_operator_interventions(k_decs["K3_TrapReversible"])
    saved_preds["FixedOperatorReversed_K2_CaptureEscape"] = p_k2irr_fixed_rev
    saved_preds["FixedOperatorReversed_K3_TrapReversible"] = p_k3rev_fixed_rev
    saved_preds["FixedOperatorIntegrated_K3_TrapReversible"] = p_k3rev_fixed_int
    s2_results["ablations"]["FixedOperatorReversed_K2_CommutingControl"] = {
        "max_abs_diff_vs_forward_pp": float(100.0 * np.max(np.abs(p_k2irr_fixed_rev - p_k2irr_fixed_fwd))),
        "max_abs_diff_integrated_vs_forward_pp": float(100.0 * np.max(np.abs(p_k2irr_fixed_int - p_k2irr_fixed_fwd))),
        **evaluate_predictions_comprehensive(p_k2irr_fixed_rev, data, val_mask, val_squares),
    }
    s2_results["ablations"]["FixedOperatorReversed_K3_NonCommuting"] = {
        "mean_abs_diff_vs_forward_pp": float(100.0 * np.mean(np.abs(p_k3rev_fixed_rev[val_mask] - p_k3rev_fixed_fwd[val_mask]))),
        "p99_abs_diff_vs_forward_pp": float(100.0 * np.percentile(np.abs(p_k3rev_fixed_rev[val_mask] - p_k3rev_fixed_fwd[val_mask]), 99)),
        "max_abs_diff_vs_forward_pp": float(100.0 * np.max(np.abs(p_k3rev_fixed_rev[val_mask] - p_k3rev_fixed_fwd[val_mask]))),
        **evaluate_predictions_comprehensive(p_k3rev_fixed_rev, data, val_mask, val_squares),
    }
    s2_results["ablations"]["FixedOperatorIntegrated_K3_CommutatorFree"] = {
        "mean_abs_diff_vs_forward_pp": float(100.0 * np.mean(np.abs(p_k3rev_fixed_int[val_mask] - p_k3rev_fixed_fwd[val_mask]))),
        "p99_abs_diff_vs_forward_pp": float(100.0 * np.percentile(np.abs(p_k3rev_fixed_int[val_mask] - p_k3rev_fixed_fwd[val_mask]), 99)),
        "max_abs_diff_vs_forward_pp": float(100.0 * np.max(np.abs(p_k3rev_fixed_int[val_mask] - p_k3rev_fixed_fwd[val_mask]))),
        **evaluate_predictions_comprehensive(p_k3rev_fixed_int, data, val_mask, val_squares),
    }
    s2_results["bootstrap_comparisons"]["FixedOperator_K3_Forward_vs_Reversed"] = suite_paired_bootstrap_cis(
        p_k3rev_fixed_rev, p_k3rev_fixed_fwd, data, val_squares
    )
    s2_results["bootstrap_comparisons"]["FixedOperator_K3_Forward_vs_Integrated"] = suite_paired_bootstrap_cis(
        p_k3rev_fixed_int, p_k3rev_fixed_fwd, data, val_squares
    )
    del k_decs
    print(
        f"  [Causality Done] G7_Causal all7={s2_results['ablations'][b_inc_lbl]['all7_rmse_pp']:.3f} pp"
        f" | G1_Static all7={s2_results['ablations']['Causality_G1_StaticFullWithLigandExposure']['all7_rmse_pp']:.3f} pp"
        f" | G7_TimeReversed all7={s2_results['ablations']['Causality_G7_TimeReversed']['all7_rmse_pp']:.3f} pp"
        f" | FixedOp_K3_Rev all7={s2_results['ablations']['FixedOperatorReversed_K3_NonCommuting']['all7_rmse_pp']:.3f} pp"
        f" (p99_shift={s2_results['ablations']['FixedOperatorReversed_K3_NonCommuting']['p99_abs_diff_vs_forward_pp']:.3f} pp)"
        f" | FixedOp_K3_Int all7={s2_results['ablations']['FixedOperatorIntegrated_K3_CommutatorFree']['all7_rmse_pp']:.3f} pp"
        f" | K2_Rev_ctrl_maxdiff={s2_results['ablations']['FixedOperatorReversed_K2_CommutingControl']['max_abs_diff_vs_forward_pp']:.2e} pp",
        flush=True,
    )

    # Precompute strict split-and-seed-isolated LP-FT warm-start decoder packs BEFORE freeing frozen cache!
    print("[S2.4b] Precomputing split-and-seed-isolated LP-FT frozen-probe decoder initializations...", flush=True)
    lp_init_by_seed = {}
    for sd_lp in (2026, 2027, 2028, 2029, 2030):
        dec_lp, _ = train_cached_decoder_arm(
            cache, data, GRID7, k_states=k_selected, top_b=b_selected, irreversible_k2=irr_selected,
            seed=sd_lp, train_mask_key="inner_train_idx", fixed_last=True,
        )
        lp_init_by_seed[sd_lp] = {
            "decoder_state": {k: v.detach().cpu().clone() for k, v in dec_lp.state_dict().items() if not k.startswith("fitted_")},
            "log_phi": dec_lp.fitted_log_phi.detach().cpu().clone(),
            "roff": dec_lp.fitted_roff.detach().cpu().clone(),
        }
        del dec_lp
    dec_lp_dev, _ = train_cached_decoder_arm(
        cache, data, GRID7, k_states=k_selected, top_b=b_selected, irreversible_k2=irr_selected,
        seed=2026, train_mask_key="train_dev_idx",
    )
    lp_init_full_dev = {
        "decoder_state": {k: v.detach().cpu().clone() for k, v in dec_lp_dev.state_dict().items() if not k.startswith("fitted_")},
        "log_phi": dec_lp_dev.fitted_log_phi.detach().cpu().clone(),
        "roff": dec_lp_dev.fitted_roff.detach().cpu().clone(),
    }
    del dec_lp_dev

    # Free NVMe/VRAM frozen cache before end-to-end LoRA training!
    cache.cleanup()
    del cache
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # PART 3B: End-to-End Trainable Backbone & Multi-Scaffold Anti-Overfitting Ablations
    # ------------------------------------------------------------------
    print("[S2.5] Running End-to-End LP-FT LoRA, Reactivity Distillation, Scratch, and Multi-Scaffold Ablations...", flush=True)
    # Online TF32 matched frozen LP36 reference (eliminates BF16/FP16 cache quantization discrepancy vs LoRA epoch 0!)
    m_fref = PrefixCTMCModel(
        MODEL_DIR, backbone_mode="frozen", k_states=k_selected, n_stages=2, top_b=b_selected, irreversible_k2=irr_selected
    ).to(device).eval()
    m_fref.decoder.load_state_dict({k: v.to(device) for k, v in lp_init_by_seed[2026]["decoder_state"].items()}, strict=True)
    p_fref = predict_prefix_grid_global_dedup(
        m_fref, data["tokens_cpu"], GRID7, data["z_cond7"], data["slow_cond7"], device, use_bf16_trunk=use_bf16_trunk
    ).detach().cpu().numpy()
    dummy_et_head = nn.Sequential(nn.LayerNorm(256 * 2 + 3), nn.Linear(256 * 2 + 3, 64), nn.SiLU(), nn.Linear(64, 1)).to(device).eval()
    fref_aux_val = evaluate_auxiliary_out_of_cluster(
        m_fref, aux, torch.tensor(-0.2, dtype=torch.float64, device=device), torch.tensor(0.0, dtype=torch.float64, device=device),
        dummy_et_head, use_chen=False, use_eterna=False, device=device, use_bf16_trunk=use_bf16_trunk,
    )
    del m_fref, dummy_et_head
    torch.cuda.empty_cache()

    fref_lbl = "Frozen_LP36_OnlineMatched"
    saved_preds[fref_lbl] = p_fref
    ev_fref = evaluate_predictions_comprehensive(p_fref, data, val_mask, val_squares)
    ev_fref["auxiliary_out_of_cluster_val"] = fref_aux_val
    ev_fref["selected_epoch"] = 0
    s2_results["ablations"][fref_lbl] = ev_fref
    print(
        f"  {fref_lbl}: all7={ev_fref['all7_rmse_pp']:.3f} pp | ep4={ev_fref['endpoint4_rmse_pp']:.3f} pp"
        f" | unseen96={ev_fref['unseen96_endpoint4_rmse_pp']:.3f} pp | chen_rho={fref_aux_val['chen_val_116']['spearman_rho']:.3f}",
        flush=True,
    )

    lora_arms = [
        ("F1_LoRA4_NoDistill", "lora", 4, 0.0, False, False),
        ("F2_LoRA4_Distill", "lora", 4, 0.10, False, False),
        ("F3_LoRA8_Distill", "lora", 8, 0.10, False, False),
        ("F_RandomInit_Scratch", "random_init", 4, 0.0, False, False),
        ("A1_LoRA_Distill_Plus_Chen466", "lora", 4, 0.10, True, False),
        ("A2_LoRA_Distill_Plus_Eterna5782", "lora", 4, 0.10, False, True),
        ("A3_LoRA_Distill_Plus_Chen_Eterna", "lora", 4, 0.10, True, True),
    ]

    arm_packs = {
        fref_lbl: {
            "backbone_mode": "frozen",
            "lora_rank": 4,
            "distill_weight": 0.0,
            "use_chen": False,
            "use_eterna": False,
            "selected_epoch": 0,
            "aux_val": fref_aux_val,
        },
        b_inc_lbl: {
            "backbone_mode": "frozen",
            "lora_rank": 4,
            "distill_weight": 0.0,
            "use_chen": False,
            "use_eterna": False,
            "selected_epoch": 0,
            "aux_val": fref_aux_val,
        },
    }
    for arm_name, bb_m, rk, dw, u_c, u_e in lora_arms:
        if s25_only_set and arm_name not in s25_only_set:
            continue
        t_arm = time.time()
        ep_arm = 6 if bb_m == "random_init" else 4
        lp_arm = None if bb_m == "random_init" else lp_init_by_seed[2026]
        m_arm, p_arm, pack_arm = train_end_to_end_lora_arm(
            data, aux, k_states=k_selected, irreversible_k2=irr_selected, top_b=b_selected,
            backbone_mode=bb_m, lora_rank=rk, distill_weight=dw, use_chen=u_c, use_eterna=u_e,
            epochs=ep_arm, seed=2026, teacher_r_dev=teacher_r_dev, use_bf16_trunk=use_bf16_trunk,
            lp_init_pack=lp_arm, resume_tag=arm_name,
        )
        saved_preds[arm_name] = p_arm
        arm_packs[arm_name] = {
            "backbone_mode": bb_m,
            "lora_rank": rk,
            "distill_weight": dw,
            "use_chen": u_c,
            "use_eterna": u_e,
            "selected_epoch": int(pack_arm["selected_epoch"]),
            "aux_val": pack_arm["aux_val_metrics"],
        }
        ev = evaluate_predictions_comprehensive(p_arm, data, val_mask, val_squares)
        ev["auxiliary_out_of_cluster_val"] = pack_arm["aux_val_metrics"]
        ev["selected_epoch"] = int(pack_arm["selected_epoch"])
        ev["epoch0_val_mse"] = pack_arm.get("epoch0_val_mse")
        ev["epoch_history"] = pack_arm.get("epoch_history", [])
        ev["wall_sec"] = round(time.time() - t_arm, 1)
        s2_results["ablations"][arm_name] = ev
        print(
            f"  {arm_name} ({ev['wall_sec']}s, ep*={ev['selected_epoch']}): all7={ev['all7_rmse_pp']:.3f} pp"
            f" | ep4={ev['endpoint4_rmse_pp']:.3f} pp | unseen96={ev['unseen96_endpoint4_rmse_pp']:.3f} pp",
            flush=True,
        )
        del m_arm
        torch.cuda.empty_cache()

    if s25_only_set:
        print(f"[DONE-SHARD] Completed S2.5 worker shard arms {sorted(s25_only_set)} in {time.time()-t0:.1f}s", flush=True)
        return

    # Faithful unrounded Backbone & Auxiliary selection against matched online frozen LP36 incumbent!
    tec_candidates = [fref_lbl, "F1_LoRA4_NoDistill", "F2_LoRA4_Distill", "F3_LoRA8_Distill"]
    best_tec_arm = fref_lbl
    for cand_arm in tec_candidates[1:]:
        ci_c = paired_crossed_block_bootstrap_ci(saved_preds[best_tec_arm], saved_preds[cand_arm], obs_np, val_mask, bg_id=bg_id)
        s2_results["bootstrap_comparisons"][f"{cand_arm}_vs_{best_tec_arm}_all7"] = ci_c
        s2_results["bootstrap_comparisons"][f"{cand_arm}_vs_{b_inc_lbl}_all7"] = paired_crossed_block_bootstrap_ci(
            saved_preds[b_inc_lbl], saved_preds[cand_arm], obs_np, val_mask, bg_id=bg_id
        )
        if arm_packs[cand_arm]["selected_epoch"] > 0 and ci_c["exceeds_0p25pp_margin"]:
            best_tec_arm = cand_arm

    # Fit budget-matched Frozen-Backbone Eterna-only reference head (exact same init, 4x256=1024 steps, batch=32, LR=1.5e-3 & schedule as A2/A3!)
    torch.manual_seed(2026 + 7000)
    bb_et_ref = RibonanzaBackbone(MODEL_DIR, mode="frozen").to(device).eval()
    et_ref_head = nn.Sequential(nn.LayerNorm(256 * 2 + 3), nn.Linear(256 * 2 + 3, 64), nn.SiLU(), nn.Linear(64, 1)).to(device)
    with torch.no_grad():
        def _pool_et(t_et, vm_et):
            feats = []
            for s_i in range(0, len(t_et), 128):
                e_i = min(s_i + 128, len(t_et))
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(use_bf16_trunk and device.type == "cuda")):
                    he, _, _ = bb_et_ref(t_et[s_i:e_i], valid_mask=vm_et[s_i:e_i])
                he32 = he.float()
                vm_b = vm_et[s_i:e_i]
                vm_f = vm_b.float().unsqueeze(-1)
                hm = (he32 * vm_f).sum(dim=1) / vm_f.sum(dim=1).clamp(min=1.0)
                hmx = he32.masked_fill(~vm_b.unsqueeze(-1), -torch.inf).max(dim=1).values
                feats.append(torch.cat([hm, hmx], dim=-1))
            return torch.cat(feats, dim=0)
        et_tr_f = torch.cat([_pool_et(aux["e_tr_toks"], aux["e_tr_vm"]), aux["e_tr_loh"]], dim=-1)
        et_val_f = torch.cat([_pool_et(aux["e_val_toks"], aux["e_val_vm"]), aux["e_val_loh"]], dim=-1)
    del bb_et_ref
    steps_et_ep = max(1, math.ceil(len(data["inner_train_idx"]) / 64.0))
    tot_et_steps = 4 * steps_et_ep
    w_et_d = max(1, math.ceil(0.05 * tot_et_steps))
    w_et_l = max(1, math.ceil(0.10 * tot_et_steps))
    opt_et_ref = torch.optim.AdamW(et_ref_head.parameters(), lr=1.5e-3, weight_decay=1.0e-4)
    sched_et_ref = torch.optim.lr_scheduler.LambdaLR(
        opt_et_ref,
        lr_lambda=lambda k_z: min(1.0, min(k_z + 1, tot_et_steps) / float(w_et_d))
        * (0.1 + 0.45 * (1.0 + math.cos(math.pi * min(1.0, max(0, min(k_z + 1, tot_et_steps) - w_et_l) / float(max(1, tot_et_steps - w_et_l)))))),
    )
    best_et_ref_val = float("inf")
    best_et_ref_sd = None
    for ep_et in range(4):
        et_ref_head.train()
        rng_et = np.random.default_rng([2026, ep_et, 1])
        for _ in range(steps_et_ep):
            ei_np = rng_et.integers(0, len(et_tr_f), size=32, dtype=np.int64)
            idx_e = torch.tensor(ei_np, dtype=torch.long, device=device)
            opt_et_ref.zero_grad(set_to_none=True)
            l_er = F.huber_loss(et_ref_head(et_tr_f[idx_e]).squeeze(-1), aux["e_tr_y"][idx_e])
            l_er.backward()
            opt_et_ref.step()
            sched_et_ref.step()
        et_ref_head.eval()
        with torch.no_grad():
            v_et_l = float(F.huber_loss(et_ref_head(et_val_f).squeeze(-1), torch.tensor(aux["e_val_y"], dtype=torch.float32, device=device)).item())
            if v_et_l < best_et_ref_val:
                best_et_ref_val = v_et_l
                best_et_ref_sd = {k: v.detach().clone() for k, v in et_ref_head.state_dict().items()}
    if best_et_ref_sd is not None:
        et_ref_head.load_state_dict(best_et_ref_sd)
    et_ref_head.eval()
    with torch.no_grad():
        ep_ref = et_ref_head(et_val_f).squeeze(-1).detach().cpu().numpy()
    base_eterna_rho = float(spearmanr(ep_ref, aux["e_val_y"]).statistic) if np.ptp(ep_ref) > 0 else 0.0
    s2_results["baselines"]["Frozen_Ribonanza_EternaOnly_Reference"] = {"eterna_val_1446_pooled_spearman_rho": base_eterna_rho}
    del et_ref_head, et_tr_f, et_val_f

    # Evaluate Chen / Eterna auxiliary eligibility fairly (including when `best_tec_arm` is frozen!):
    # Requires: (1) selected_epoch > 0, (2) U004 non-inferiority ci95_lo >= -0.25 pp, AND (3) > +0.02 Spearman gain on every enabled auxiliary task!
    finalist_tag = best_tec_arm
    base_chen_rho = arm_packs[best_tec_arm]["aux_val"]["chen_val_116"]["spearman_rho"]
    eligible_aux_arms: list[str] = []
    for aux_arm in ("A1_LoRA_Distill_Plus_Chen466", "A2_LoRA_Distill_Plus_Eterna5782", "A3_LoRA_Distill_Plus_Chen_Eterna"):
        ci_aux = paired_crossed_block_bootstrap_ci(saved_preds[best_tec_arm], saved_preds[aux_arm], obs_np, val_mask, bg_id=bg_id)
        s2_results["bootstrap_comparisons"][f"{aux_arm}_vs_{best_tec_arm}_all7"] = ci_aux
        if arm_packs[aux_arm]["selected_epoch"] <= 0:
            continue
        c_rho = arm_packs[aux_arm]["aux_val"]["chen_val_116"]["spearman_rho"]
        e_rho = arm_packs[aux_arm]["aux_val"].get("eterna_val_1446", {}).get("pooled_spearman_rho")
        chen_ok = (not arm_packs[aux_arm]["use_chen"]) or (
            c_rho is not None and base_chen_rho is not None and math.isfinite(c_rho) and c_rho > base_chen_rho + 0.02
        )
        eterna_ok = (not arm_packs[aux_arm]["use_eterna"]) or (
            e_rho is not None and math.isfinite(e_rho) and e_rho > base_eterna_rho + 0.02
        )
        if ci_aux["ci95_lo_pp"] >= -0.25 and chen_ok and eterna_ok and (arm_packs[aux_arm]["use_chen"] or arm_packs[aux_arm]["use_eterna"]):
            eligible_aux_arms.append(aux_arm)
    if eligible_aux_arms:
        finalist_tag = min(eligible_aux_arms, key=lambda a_nm: s2_results["ablations"][a_nm]["all7_rmse_pp"])

    # Canonicalize any epoch-0 LoRA fallback cleanly to the matched frozen architecture!
    fin_spec = dict(arm_packs[finalist_tag])
    if fin_spec["backbone_mode"] == "lora" and int(fin_spec.get("selected_epoch", 0)) == 0:
        finalist_tag = fref_lbl
        fin_spec = dict(arm_packs[fref_lbl])

    print(
        f"[S2.6] Finalist selected strictly on Inner Val: {finalist_tag}"
        f" (mode={fin_spec['backbone_mode']}, ep*={fin_spec.get('selected_epoch', 0)}, K*={k_selected}, B*={b_selected})",
        flush=True,
    )

    # Comprehensive multi-estimand paired bootstrap CIs against every major baseline!
    for base_lbl, base_key in [
        ("M2_Interim", "M2"),
        ("M3_Nested124", "M3_Nested124"),
        ("Rung0_Equilibrium", "Rung0_Equilibrium_Boltzmann_NTPShift"),
        ("FM_BlackBox_Frozen", "FM_BlackBox_Frozen"),
        ("MLP15_Tabular", "MLP15_BlackBox"),
        ("Frozen_PrefixCTMC", b_inc_lbl),
        ("Frozen_LP36_OnlineMatched", fref_lbl),
        ("RandomScratch_PrefixCTMC", "F_RandomInit_Scratch"),
    ]:
        if base_key != finalist_tag:
            s2_results["bootstrap_comparisons"][f"Finalist_vs_{base_lbl}"] = suite_paired_bootstrap_cis(
                saved_preds[base_key], saved_preds[finalist_tag], data, val_squares
            )

    # 5-Seed Inner-Val Variability Audit (unrounded sample SD ddof=1; direct online evaluation of 5 cached LP seeds if frozen!)
    if fin_spec["backbone_mode"] == "frozen":
        seed_all7: list[float] = []
        seed_ep4: list[float] = []
        p_ens5 = np.zeros_like(saved_preds[finalist_tag])
        m_f5 = PrefixCTMCModel(
            MODEL_DIR, backbone_mode="frozen", k_states=k_selected, n_stages=2, top_b=b_selected, irreversible_k2=irr_selected
        ).to(device).eval()
        for sd in (2026, 2027, 2028, 2029, 2030):
            if sd == 2026:
                p_sd = saved_preds[fref_lbl]
            else:
                m_f5.decoder.load_state_dict({k: v.to(device) for k, v in lp_init_by_seed[sd]["decoder_state"].items()}, strict=True)
                p_sd = predict_prefix_grid_global_dedup(
                    m_f5, data["tokens_cpu"], GRID7, data["z_cond7"], data["slow_cond7"], device, use_bf16_trunk=use_bf16_trunk
                ).detach().cpu().numpy()
            ev_sd = evaluate_predictions_comprehensive(p_sd, data, val_mask)
            seed_all7.append(float(ev_sd["all7_rmse_pp"]))
            seed_ep4.append(float(ev_sd["endpoint4_rmse_pp"]))
            p_ens5 += p_sd
        del m_f5
        torch.cuda.empty_cache()
    else:
        seed_all7 = [float(s2_results["ablations"][finalist_tag]["all7_rmse_pp"])]
        seed_ep4 = [float(s2_results["ablations"][finalist_tag]["endpoint4_rmse_pp"])]
        p_ens5 = saved_preds[finalist_tag].copy()
        for sd in (2027, 2028, 2029, 2030):
            ep_sd = 6 if fin_spec["backbone_mode"] == "random_init" else 4
            lp_sd = None if fin_spec["backbone_mode"] == "random_init" else lp_init_by_seed[sd]
            m_sd, p_sd, _ = train_end_to_end_lora_arm(
                data, aux, k_states=k_selected, irreversible_k2=irr_selected, top_b=b_selected,
                backbone_mode=fin_spec["backbone_mode"], lora_rank=fin_spec["lora_rank"],
                distill_weight=fin_spec["distill_weight"], use_chen=fin_spec["use_chen"], use_eterna=fin_spec["use_eterna"],
                epochs=ep_sd, seed=sd, teacher_r_dev=teacher_r_dev, use_bf16_trunk=use_bf16_trunk,
                lp_init_pack=lp_sd, resume_tag=f"SeedAudit_{finalist_tag}",
            )
            ev_sd = evaluate_predictions_comprehensive(p_sd, data, val_mask)
            seed_all7.append(float(ev_sd["all7_rmse_pp"]))
            seed_ep4.append(float(ev_sd["endpoint4_rmse_pp"]))
            p_ens5 += p_sd
            del m_sd
            torch.cuda.empty_cache()

    p_ens5 /= 5.0
    s2_results["finalist_5seed_inner_val_variability"] = {
        "deployment_policy": "Prespecified single-seed (seed=2026) full-dev (24,576) refit locked for S3/S4; 5-seed inner-val distribution reported for training variability.",
        "selected_arm": finalist_tag,
        "selected_backbone_mode": fin_spec["backbone_mode"],
        "selected_epoch": int(fin_spec.get("selected_epoch", 0)),
        "selected_k_states": k_selected,
        "selected_irreversible_k2": irr_selected,
        "selected_top_b": b_selected,
        "per_seed_all7_rmse_pp": seed_all7,
        "mean_all7_rmse_pp": float(np.mean(seed_all7)),
        "sample_sd_all7_rmse_pp_ddof1": float(np.std(seed_all7, ddof=1)),
        "per_seed_endpoint4_rmse_pp": seed_ep4,
        "mean_endpoint4_rmse_pp": float(np.mean(seed_ep4)),
        "sample_sd_endpoint4_rmse_pp_ddof1": float(np.std(seed_ep4, ddof=1)),
        "inner_val_5seed_ensemble_reference": evaluate_predictions_comprehensive(p_ens5, data, val_mask, val_squares),
    }

    # ------------------------------------------------------------------
    # PART 4: Equal-Population Full-Dev (24,576) Refit of Locked Model AND Matched Baselines (P1-07, P1-21, P1-22)
    # ------------------------------------------------------------------
    print("[S2.7] Refitting locked Prefix CTMC AND matched baselines on identical 24,576 train_dev rows...", flush=True)
    if fin_spec["backbone_mode"] == "frozen":
        m_locked = PrefixCTMCModel(
            MODEL_DIR, backbone_mode="frozen", lora_rank=fin_spec["lora_rank"], lora_alpha=8.0,
            k_states=k_selected, n_stages=2, top_b=b_selected, irreversible_k2=irr_selected,
        ).to(device).eval()
        m_locked.decoder.load_state_dict({k: v.to(device) for k, v in lp_init_full_dev["decoder_state"].items()}, strict=True)
        p_locked_dev = predict_prefix_grid_global_dedup(
            m_locked, data["tokens_cpu"], GRID7, data["z_cond7"], data["slow_cond7"], device, use_bf16_trunk=use_bf16_trunk
        ).detach().cpu().numpy()
        locked_pack = {
            "model_state_dict": {k: v.detach().cpu().clone() for k, v in m_locked.state_dict().items()},
            "observation_state": {
                "log_phi": float(lp_init_full_dev["log_phi"].detach().cpu().item()),
                "roff": lp_init_full_dev["roff"].detach().cpu().tolist(),
                "d_chen": -0.2,
                "ls_chen": 0.0,
                "eterna_head": {},
            },
            "selected_epoch": 0,
        }
    else:
        ep_lock = 6 if fin_spec["backbone_mode"] == "random_init" else int(fin_spec["selected_epoch"])
        sh_lock = 6 if fin_spec["backbone_mode"] == "random_init" else 4
        lp_lock = None if fin_spec["backbone_mode"] == "random_init" else lp_init_full_dev
        m_locked, p_locked_dev, locked_pack = train_end_to_end_lora_arm(
            data, aux, k_states=k_selected, irreversible_k2=irr_selected, top_b=b_selected,
            backbone_mode=fin_spec["backbone_mode"], lora_rank=fin_spec["lora_rank"],
            distill_weight=fin_spec["distill_weight"], use_chen=fin_spec["use_chen"], use_eterna=fin_spec["use_eterna"],
            epochs=ep_lock, seed=2026, train_mask_key="train_dev_idx", teacher_r_dev=teacher_r_dev, use_bf16_trunk=use_bf16_trunk,
            lp_init_pack=lp_lock, resume_tag=f"LockedFullDev_{finalist_tag}",
            lora_alpha=8.0, schedule_horizon_epochs=sh_lock,
        )

    locked_ckpt_payload = {
        "config": {
            "backbone_mode": fin_spec["backbone_mode"],
            "lora_rank": fin_spec["lora_rank"],
            "lora_alpha": 8.0,
            "lora_scale_mode": "anchored_rs_r4",
            "selected_epoch": int(fin_spec.get("selected_epoch", 0)),
            "k_states": k_selected,
            "n_stages": 2,
            "top_b": b_selected,
            "irreversible_k2": irr_selected,
            "distill_weight": fin_spec["distill_weight"],
            "use_chen": fin_spec["use_chen"],
            "use_eterna": fin_spec["use_eterna"],
            "prefix_grid_134": list(GRID7),
            "tf32_enabled": tf32_enabled,
            "use_bf16_trunk": use_bf16_trunk,
            "train_population_size": 24576,
            "seed": 2026,
            "selected_arm": finalist_tag,
            "canonical_split_sha256": data["split_sha256"],
        },
        "model_state_dict": locked_pack["model_state_dict"],
        "observation_state": locked_pack["observation_state"],
    }
    torch.save(locked_ckpt_payload, CKPT_DIR / "locked_s2_prefix_ctmc.pt")
    del m_locked
    torch.cuda.empty_cache()

    # Equal-population 24,576 baseline refits for ALL reported baselines!
    full_tabular_packs = {}
    for m_tag in ("M0", "M1", "M2", "M3", "M3_Nested124"):
        _, full_tabular_packs[m_tag] = fit_tabular_logistic_per_condition(
            build_interim_features(data["x15_pm1"], m_tag), data, device, train_mask_key="train_dev_mask"
        )
    _, mlp15_full_pack = fit_mlp15_baseline(
        data, device, seed=2026, train_mask_key="train_dev_idx", fixed_epochs=mlp15_val_pack["best_epoch"]
    )

    # Rebuild 134-nt frozen features on the 24,576 dev rows to refit Rung0_Pure, Rung0_NTPShift, & FM_BlackBox on all 24,576 dev rows!
    bb_frozen2 = RibonanzaBackbone(MODEL_DIR, mode="frozen").to(device).eval()
    cache_134 = CompactDevPrefixCache(bb_frozen2, data["tokens"], (134,), CACHE_DIR, use_bf16_trunk=use_bf16_trunk)
    del bb_frozen2
    _, _, r0_pure_full_pack = train_full134_head_arm(
        Rung0EquilibriumHead(top_b=16, allow_ntp_shift=False).to(device),
        cache_134, data, epochs=head_best_epochs["Rung0_Equilibrium_Boltzmann_Pure"], train_mask_key="train_dev_idx"
    )
    _, _, r0_full_pack = train_full134_head_arm(
        Rung0EquilibriumHead(top_b=16, allow_ntp_shift=True).to(device),
        cache_134, data, epochs=head_best_epochs["Rung0_Equilibrium_Boltzmann_NTPShift"], train_mask_key="train_dev_idx"
    )
    _, _, fmbb_full_pack = train_full134_head_arm(
        FMBlackBoxHead().to(device),
        cache_134, data, epochs=head_best_epochs["FM_BlackBox_Frozen"], train_mask_key="train_dev_idx"
    )
    cache_134.cleanup()
    del cache_134
    torch.cuda.empty_cache()

    torch.save(
        {
            "train_population_size": int(data["n_dev"]),
            "canonical_split_sha256": data["split_sha256"],
            "tf32_enabled": tf32_enabled,
            "use_bf16_trunk": use_bf16_trunk,
            "M0_SingleSite": full_tabular_packs["M0"],
            "M1_BasePairs": full_tabular_packs["M1"],
            "M2_Interim_Structures": full_tabular_packs["M2"],
            "M3_Pairwise120": full_tabular_packs["M3"],
            "M3_Nested124": full_tabular_packs["M3_Nested124"],
            "MLP15_Tabular_BlackBox": mlp15_full_pack,
            "Rung0_Equilibrium_Boltzmann_Pure": {"top_b": 16, "allow_ntp_shift": False, **r0_pure_full_pack},
            "Rung0_Equilibrium_Boltzmann_NTPShift": {"top_b": 16, "allow_ntp_shift": True, **r0_full_pack},
            "FM_BlackBox_Frozen": fmbb_full_pack,
        },
        CKPT_DIR / "locked_s2_baselines.pt",
    )

    np.savez_compressed(
        RES_DIR / "stage2_val_predictions.npz",
        dev_bg_id=bg_id,
        inner_val_mask=val_mask,
        obs_dev7=obs_np,
        val_squares_cross=val_squares["cross"],
        val_squares_within_a=val_squares["within_A"],
        val_squares_within_b=val_squares["within_B"],
        p_m0_inner=saved_preds["M0"],
        p_m1_inner=saved_preds["M1"],
        p_m2_inner=saved_preds["M2"],
        p_m3_inner=saved_preds["M3"],
        p_m3_nested124_inner=saved_preds["M3_Nested124"],
        p_mlp15_inner=saved_preds["MLP15_BlackBox"],
        p_rung0_pure_inner=saved_preds["Rung0_Equilibrium_Boltzmann_Pure"],
        p_rung0_inner=saved_preds["Rung0_Equilibrium_Boltzmann_NTPShift"],
        p_fm_blackbox_inner=saved_preds["FM_BlackBox_Frozen"],
        p_fixed_landmarks_inner=saved_preds["PrefixCTMC_FixedLandmarks_62_105_122"],
        p_h1_prefix_ctmc=p_h1_kin,
        p_h1_rung0=p_h1_rung0,
        p_h1_fmbb=p_h1_fmbb,
        p_h1_mlp15=p_h1_mlp15,
        p_h1_linlogit=p_h1_lin,
        p_h1_mlp15_linlogit=p_h1_mlp15_lin,
        p_h2_uncal=p_h2_uncal,
        p_h2_prefix_ctmc_32anc=p_h2_cal,
        p_h2_rung0_32anc=p_r0_h2_cal,
        p_causality_g1_static=saved_preds["Causality_G1_StaticFullWithLigandExposure"],
        p_causality_g7_reversed=saved_preds["Causality_G7_TimeReversed"],
        p_k2_irr_inner=saved_preds["Frozen_K2_CaptureEscape"],
        p_k2_rev_inner=saved_preds["Frozen_K2_Reversible"],
        p_k3_rev_inner=saved_preds["Frozen_K3_TrapReversible"],
        p_k4_gen_inner=saved_preds["Frozen_K4_General"],
        p_b0_inner=saved_preds["Frozen_B0_DecoderPairFree"],
        p_b8_inner=saved_preds["Frozen_B8"],
        p_b16_inner=saved_preds["Frozen_B16"],
        p_b32_inner=saved_preds["Frozen_B32"],
        p_fixedop_k3_reversed=saved_preds["FixedOperatorReversed_K3_TrapReversible"],
        p_fixedop_k3_integrated=saved_preds["FixedOperatorIntegrated_K3_TrapReversible"],
        p_random_scratch_inner=saved_preds["F_RandomInit_Scratch"],
        p_finalist_single_inner=saved_preds[finalist_tag],
        p_finalist_5seed_ens_inner=p_ens5,
        p_locked_fulldev_on_dev=p_locked_dev,
    )

    s2_results["locked_checkpoints"] = {
        "locked_s2_prefix_ctmc_sha256": hashlib.sha256((CKPT_DIR / "locked_s2_prefix_ctmc.pt").read_bytes()).hexdigest(),
        "locked_s2_baselines_sha256": hashlib.sha256((CKPT_DIR / "locked_s2_baselines.pt").read_bytes()).hexdigest(),
    }
    s2_results["status"] = "STAGE2_DEV_COMPLETE"
    s2_results["elapsed_wall_sec"] = round(time.time() - t0, 2)
    out_json = RES_DIR / "stage2_dev_results.json"
    out_json.write_text(json.dumps(s2_results, indent=2, allow_nan=False))
    print(f"[DONE] Stage S2 completed in {s2_results['elapsed_wall_sec']}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
