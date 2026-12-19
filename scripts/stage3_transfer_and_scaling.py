"""Out-of-library zero-shot generalization, PDB 9BZC contact ranking, SHAPE-Seq comparison, and 524k LoRA scaling (Section 3.3)."""
from __future__ import annotations

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
from collections import defaultdict
import hashlib
from itertools import combinations
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
import torch.nn as nn

PROJ_ROOT = Path(__file__).resolve().parents[1]
if str(PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJ_ROOT))

from src.prefix_ctmc import (  # noqa: E402
    LoRALinear,
    RibonanzaBackbone,
    PrefixCTMCModel,
    beta_binomial_nll_fp64,
    safe_logit,
)

MODEL_DIR = PROJ_ROOT / "models/ribonanzanet_pretrained"
PROC_DIR = PROJ_ROOT / "data/processed"
PDB_CIF = PROJ_ROOT / "data/pdb/pdb_00009bzc.cif"
RES_DIR = PROJ_ROOT / "results"
CKPT_DIR = PROJ_ROOT / "checkpoints"

GRID_134 = (20, 40, 60, 80, 100, 120, 134)
GRID_132 = (20, 40, 60, 80, 100, 120, 132)
TOK_MAP = {"A": 0, "C": 1, "G": 2, "U": 3}
WT_RNA_134 = (
    "AUUAGAUAUUAGUCAUAUGACUGACGGAAGUGGAGUUACCACAUGAAGUAUGACUAGGCAUAUUAUCUUAUAU"
    "GCCACAAAAAGCCGACCGUCUGGGCAAAAAAAGCCUGGAUUGCGUCGGCUUUUUUAUAUGG"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_physical_and_lora_anatomy(model: PrefixCTMCModel) -> dict:
    """Zero-cost extraction of learned CTMC physical parameters & layerwise 1D-vs-2D LoRA update anatomy."""
    import torch.nn.functional as F_nn
    dec = model.decoder
    with torch.no_grad():
        gamma_100 = float(torch.exp(dec.log_gamma_100.detach().double().clamp(-10.0, 10.0)).item())
        gate_thr = [float(x) for x in dec.gate_thresholds.detach().double().cpu().tolist()]
        tr_bounds = [float(x) for x in F_nn.softplus(dec.raw_max_bound_transient.detach().double()).cpu().tolist()]
        tm_bounds = [float(x) for x in F_nn.softplus(dec.raw_max_bound_terminal.detach().double()).cpu().tolist()]

        lora_layers = []
        for l_idx, layer in enumerate(model.backbone.net.transformer_encoder):
            groups = {"self_attn_1d": [], "ffn_1d": [], "triangle_pair_2d": []}
            for nm in ("w_qs", "w_ks", "w_vs", "fc"):
                mod = getattr(layer.self_attn, nm, None)
                if isinstance(mod, LoRALinear):
                    dw = float((mod.scale * (mod.lora_B.double() @ mod.lora_A.double())).norm().item())
                    w0 = float(mod.base.weight.double().norm().item())
                    groups["self_attn_1d"].append((dw, w0))
            for nm in ("linear1", "linear2"):
                mod = getattr(layer, nm, None)
                if isinstance(mod, LoRALinear):
                    dw = float((mod.scale * (mod.lora_B.double() @ mod.lora_A.double())).norm().item())
                    w0 = float(mod.base.weight.double().norm().item())
                    groups["ffn_1d"].append((dw, w0))
            if l_idx < len(model.backbone.net.transformer_encoder) - 1:
                for tri_nm in ("triangle_update_out", "triangle_update_in"):
                    tri_m = getattr(layer, tri_nm, None)
                    if tri_m is not None:
                        for p_nm in ("left_proj", "right_proj", "to_out"):
                            mod = getattr(tri_m, p_nm, None)
                            if isinstance(mod, LoRALinear):
                                dw = float((mod.scale * (mod.lora_B.double() @ mod.lora_A.double())).norm().item())
                                w0 = float(mod.base.weight.double().norm().item())
                                groups["triangle_pair_2d"].append((dw, w0))
            if any(groups.values()):
                rec_l = {"layer": l_idx}
                for g_nm, pairs in groups.items():
                    if pairs:
                        dw_tot = math.sqrt(sum(d * d for d, _ in pairs))
                        w0_tot = math.sqrt(sum(w * w for _, w in pairs))
                        rec_l[f"{g_nm}_frob_norm"] = dw_tot
                        rec_l[f"{g_nm}_rel_update"] = (dw_tot / w0_tot) if w0_tot > 0 else 0.0
                    else:
                        rec_l[f"{g_nm}_frob_norm"] = 0.0
                        rec_l[f"{g_nm}_rel_update"] = 0.0
                lora_layers.append(rec_l)

    return {
        "effective_slow_clock_gamma_100": gamma_100,
        "topB_gate_thresholds_stage_and_terminal": gate_thr,
        "transient_contact_max_lograte_bounds": tr_bounds,
        "terminal_contact_max_logratio_bounds": tm_bounds,
        "lora_layerwise_1d_vs_2d_update_anatomy": lora_layers,
    }


def make_adaptive_prefix_grid(seq_len: int) -> tuple[int, ...]:
    cuts = [ell for ell in range(20, seq_len, 20)]
    if not cuts or cuts[-1] != seq_len:
        cuts.append(seq_len)
    if len(cuts) == 1:
        cuts = [max(4, seq_len // 2), seq_len]
    return tuple(cuts)


def predict_batched_tokens(
    model: PrefixCTMCModel,
    tokens_np: np.ndarray,
    z_mM: torch.Tensor,
    is_slow: torch.Tensor,
    device: torch.device,
    batch_size: int = 256,
    use_bf16_trunk: bool = True,
    return_kinetics: bool = False,
) -> np.ndarray | dict[str, np.ndarray]:
    """Global per-prefix-length exact deduplicated inference (`< 2.5 GiB` VRAM, ~3x faster on combinatorial libraries)."""
    from src.prefix_ctmc import stochastic_matrix_exp_fp64
    model.eval()
    tokens_np = np.ascontiguousarray(tokens_np)
    seq_len = int(tokens_np.shape[1])
    grid = make_adaptive_prefix_grid(seq_len)
    g_total = len(grid)
    n_tot = int(tokens_np.shape[0])
    vram_lt_32g = bool(
        device.type == "cuda" and torch.cuda.get_device_properties(device).total_memory < 32 * (1024 ** 3)
    )
    auto_cap = (64 if seq_len > 140 else 128) if vram_lt_32g else 256
    step_bs = min(int(batch_size), auto_cap)
    amp_on = bool(use_bf16_trunk and device.type == "cuda")

    tr_full = []
    vel_full = []
    dwells = []
    term_lr_full = None

    with torch.no_grad():
        for g, ell in enumerate(grid):
            is_term = g == (g_total - 1)
            sub = np.ascontiguousarray(tokens_np[:, :ell])
            v = sub.view(np.dtype((np.void, sub.shape[1] * sub.dtype.itemsize))).ravel()
            _, fi, inv = np.unique(v, return_index=True, return_inverse=True)
            u_toks = sub[fi]
            u_cnt = len(u_toks)

            if not is_term:
                u_vel_l, u_tr_l = [], []
                for s in range(0, u_cnt, step_bs):
                    bt = torch.tensor(u_toks[s : min(s + step_bs, u_cnt)], dtype=torch.long, device=device)
                    with torch.autocast(device_type="cuda" if device.type == "cuda" else "cpu", dtype=torch.bfloat16, enabled=amp_on):
                        hg, pg, _ = model.backbone(bt)
                    sc = model.decoder.score_unique_prefix_bucket(hg, pg, is_terminal=False)
                    u_vel_l.append(sc["clock_vel"].detach().cpu())
                    u_tr_l.append(sc["transient_log_rates"].detach().cpu())
                inv_t = torch.from_numpy(inv.astype(np.int64))
                vel_full.append(torch.cat(u_vel_l, dim=0)[inv_t])
                tr_full.append(torch.cat(u_tr_l, dim=0)[inv_t])
                dwells.append(float(grid[g + 1] - ell) / 20.0)
            else:
                u_tm_l = []
                for s in range(0, u_cnt, step_bs):
                    bt = torch.tensor(u_toks[s : min(s + step_bs, u_cnt)], dtype=torch.long, device=device)
                    with torch.autocast(device_type="cuda" if device.type == "cuda" else "cpu", dtype=torch.bfloat16, enabled=amp_on):
                        hg, pg, _ = model.backbone(bt)
                    sc = model.decoder.score_unique_prefix_bucket(hg, pg, is_terminal=True)
                    u_tm_l.append(sc["terminal_log_ratios"].detach().cpu())
                inv_t = torch.from_numpy(inv.astype(np.int64))
                term_lr_full = torch.cat(u_tm_l, dim=0)[inv_t]

        assert term_lr_full is not None
        n_c = len(z_mM)
        k_st = int(model.decoder.k_states)
        out_arr = np.empty((n_tot, n_c), dtype=np.float64)
        if return_kinetics:
            rho_arr = np.empty((n_tot, n_c, k_st), dtype=np.float64)
            pi_arr = np.empty((n_tot, n_c, k_st), dtype=np.float64)
            s_arr = np.empty((n_tot, n_c, k_st), dtype=np.float64)
            h_arr = np.empty((n_tot, n_c, k_st), dtype=np.float64)

        for s in range(0, n_tot, 4096):
            e = min(s + 4096, n_tot)
            tr_c = [t[s:e].to(device) for t in tr_full]
            vl_c = [v_t[s:e].to(device) for v_t in vel_full]
            tm_c = term_lr_full[s:e].to(device)
            kin = model.decoder.propagate_kinetics_fp64(tr_c, vl_c, dwells, tm_c, z_mM, is_slow)
            p_chunk = kin["p_rt"]
            out_arr[s:e] = p_chunk.detach().cpu().numpy()

            if return_kinetics:
                rho_c = kin["p_traj"][:, :, -2, :]
                pi_c = kin["p_pre"]
                st_c = kin["s_term"]
                W_c = kin["stage_weights"]
                n_sub = e - s
                z64 = z_mM.to(dtype=torch.float64, device=device).unsqueeze(0).expand(n_sub, n_c)
                slow_b = (is_slow.to(device=device) > 0).unsqueeze(0).expand(n_sub, n_c)
                g100 = torch.exp(model.decoder.log_gamma_100.to(torch.float64).clamp(-10.0, 10.0))
                g_tr = torch.where(slow_b, g100, torch.ones_like(z64))
                d_last_f = float(dwells[-1])
                rates_last = torch.exp(tr_c[-1].to(torch.float64).clamp(min=-25.0, max=model.decoder.max_general_log_rate))
                h_vec = st_c.unsqueeze(-1)  # [n_sub, n_c, K, 1]
                d_idx = torch.arange(k_st, device=device)
                for s_rev in range(model.decoder.n_stages - 1, -1, -1):
                    tau_last = g_tr * (d_last_f * W_c[:, -1, s_rev]).unsqueeze(1)
                    Q_l = torch.zeros((n_sub, n_c, k_st, k_st), dtype=torch.float64, device=device)
                    for ch_i, (sa, db, is_l) in enumerate(model.decoder.transitions):
                        kv = rates_last[:, s_rev, ch_i].unsqueeze(1)
                        Q_l[:, :, sa, db] = Q_l[:, :, sa, db] + ((z64 * kv) if is_l else kv.expand(-1, n_c))
                    Q_l[:, :, d_idx, d_idx] = -Q_l.sum(dim=-1)
                    P_l = stochastic_matrix_exp_fp64(tau_last.unsqueeze(-1).unsqueeze(-1) * Q_l)
                    h_vec = torch.matmul(P_l, h_vec)
                h_c = h_vec.squeeze(-1)
                recon_err = float(torch.max(torch.abs((rho_c * h_c).sum(dim=-1) - p_chunk)).item())
                assert recon_err < 1e-11, f"Continuation factorization error {recon_err}"
                rho_arr[s:e] = rho_c.detach().cpu().numpy()
                pi_arr[s:e] = pi_c.detach().cpu().numpy()
                s_arr[s:e] = st_c.detach().cpu().numpy()
                h_arr[s:e] = h_c.detach().cpu().numpy()

    if return_kinetics:
        return {
            "p_rt": out_arr,
            "rho_enter120": rho_arr,
            "pi_pre": pi_arr,
            "s_term": s_arr,
            "h_cont": h_arr,
        }
    return out_arr


def predict_paired_u015_u016_tokens(
    model: PrefixCTMCModel,
    tok15_np: np.ndarray,
    tok16_np: np.ndarray,
    z_mM: torch.Tensor,
    is_slow: torch.Tensor,
    device: torch.device,
    use_bf16_trunk: bool = True,
    return_kinetics: bool = False,
) -> tuple[np.ndarray | dict[str, np.ndarray], np.ndarray | dict[str, np.ndarray]]:
    """Exact paired U015 (134 nt) + U016 (132 nt) inference sharing identical 20..100 nt nascent prefixes once."""
    from src.prefix_ctmc import stochastic_matrix_exp_fp64
    model.eval()
    tok15_np = np.ascontiguousarray(tok15_np)
    tok16_np = np.ascontiguousarray(tok16_np)
    assert tok15_np.shape[0] == tok16_np.shape[0] and tok15_np.shape[1] == 134 and tok16_np.shape[1] == 132
    if not np.array_equal(tok15_np[:, :100], tok16_np[:, :100]):
        raise RuntimeError("Paired U015/U016 rows do not share identical 1..100 nt prefixes!")

    n_tot = int(tok15_np.shape[0])
    amp_on = bool(use_bf16_trunk and device.type == "cuda")

    def _encode_unique_prefix(arr_np: np.ndarray, ell: int, is_term: bool, bs_cap: int):
        sub = np.ascontiguousarray(arr_np[:, :ell])
        v = sub.view(np.dtype((np.void, sub.shape[1] * sub.dtype.itemsize))).ravel()
        _, fi, inv = np.unique(v, return_index=True, return_inverse=True)
        u_toks = sub[fi]
        u_cnt = len(u_toks)
        inv_t = torch.from_numpy(inv.astype(np.int64))
        if not is_term:
            u_vel_l, u_tr_l = [], []
            for s in range(0, u_cnt, bs_cap):
                bt = torch.tensor(u_toks[s : min(s + bs_cap, u_cnt)], dtype=torch.long, device=device)
                with torch.autocast(device_type="cuda" if device.type == "cuda" else "cpu", dtype=torch.bfloat16, enabled=amp_on):
                    hg, pg, _ = model.backbone(bt)
                sc = model.decoder.score_unique_prefix_bucket(hg, pg, is_terminal=False)
                u_vel_l.append(sc["clock_vel"].detach().cpu())
                u_tr_l.append(sc["transient_log_rates"].detach().cpu())
                del bt, hg, pg, sc
            if device.type == "cuda":
                torch.cuda.empty_cache()
            return torch.cat(u_vel_l, dim=0)[inv_t], torch.cat(u_tr_l, dim=0)[inv_t]
        u_tm_l = []
        for s in range(0, u_cnt, bs_cap):
            bt = torch.tensor(u_toks[s : min(s + bs_cap, u_cnt)], dtype=torch.long, device=device)
            with torch.autocast(device_type="cuda" if device.type == "cuda" else "cpu", dtype=torch.bfloat16, enabled=amp_on):
                hg, pg, _ = model.backbone(bt)
            sc = model.decoder.score_unique_prefix_bucket(hg, pg, is_terminal=True)
            u_tm_l.append(sc["terminal_log_ratios"].detach().cpu())
            del bt, hg, pg, sc
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return torch.cat(u_tm_l, dim=0)[inv_t]

    vram_lt_32g = bool(
        device.type == "cuda" and torch.cuda.get_device_properties(device).total_memory < 32 * (1024 ** 3)
    )
    bs_short = 256 if vram_lt_32g else 1024
    bs_long = 128 if vram_lt_32g else 512

    with torch.no_grad():
        vel_shared, tr_shared = [], []
        for ell in (20, 40, 60, 80, 100):
            vl_e, tr_e = _encode_unique_prefix(tok15_np, ell, is_term=False, bs_cap=(bs_short if ell <= 80 else bs_long))
            vel_shared.append(vl_e)
            tr_shared.append(tr_e)

        vel15_120, tr15_120 = _encode_unique_prefix(tok15_np, 120, is_term=False, bs_cap=bs_long)
        vel16_120, tr16_120 = _encode_unique_prefix(tok16_np, 120, is_term=False, bs_cap=bs_long)
        tm15 = _encode_unique_prefix(tok15_np, 134, is_term=True, bs_cap=bs_long)
        tm16 = _encode_unique_prefix(tok16_np, 132, is_term=True, bs_cap=bs_long)

        def _propagate_lib(vel_l, tr_l, tm_full, last_dwell: float):
            dwells_lib = [1.0, 1.0, 1.0, 1.0, 1.0, last_dwell]
            n_c = len(z_mM)
            k_st = int(model.decoder.k_states)
            out_a = np.empty((n_tot, n_c), dtype=np.float64)
            if return_kinetics:
                rho_a = np.empty((n_tot, n_c, k_st), dtype=np.float64)
                pi_a = np.empty((n_tot, n_c, k_st), dtype=np.float64)
                s_a = np.empty((n_tot, n_c, k_st), dtype=np.float64)
                h_a = np.empty((n_tot, n_c, k_st), dtype=np.float64)
            for s in range(0, n_tot, 4096):
                e = min(s + 4096, n_tot)
                tr_c = [t[s:e].to(device) for t in tr_l]
                vl_c = [v_t[s:e].to(device) for v_t in vel_l]
                tm_c = tm_full[s:e].to(device)
                kin = model.decoder.propagate_kinetics_fp64(tr_c, vl_c, dwells_lib, tm_c, z_mM, is_slow)
                p_chunk = kin["p_rt"]
                out_a[s:e] = p_chunk.detach().cpu().numpy()
                if return_kinetics:
                    rho_c = kin["p_traj"][:, :, -2, :]
                    pi_c = kin["p_pre"]
                    st_c = kin["s_term"]
                    W_c = kin["stage_weights"]
                    n_sub = e - s
                    z64 = z_mM.to(dtype=torch.float64, device=device).unsqueeze(0).expand(n_sub, n_c)
                    slow_b = (is_slow.to(device=device) > 0).unsqueeze(0).expand(n_sub, n_c)
                    g100 = torch.exp(model.decoder.log_gamma_100.to(torch.float64).clamp(-10.0, 10.0))
                    g_tr = torch.where(slow_b, g100, torch.ones_like(z64))
                    rates_last = torch.exp(tr_c[-1].to(torch.float64).clamp(min=-25.0, max=model.decoder.max_general_log_rate))
                    h_vec = st_c.unsqueeze(-1)
                    d_idx = torch.arange(k_st, device=device)
                    for s_rev in range(model.decoder.n_stages - 1, -1, -1):
                        tau_last = g_tr * (last_dwell * W_c[:, -1, s_rev]).unsqueeze(1)
                        Q_l = torch.zeros((n_sub, n_c, k_st, k_st), dtype=torch.float64, device=device)
                        for ch_i, (sa, db, is_l) in enumerate(model.decoder.transitions):
                            kv = rates_last[:, s_rev, ch_i].unsqueeze(1)
                            Q_l[:, :, sa, db] = Q_l[:, :, sa, db] + ((z64 * kv) if is_l else kv.expand(-1, n_c))
                        Q_l[:, :, d_idx, d_idx] = -Q_l.sum(dim=-1)
                        P_l = stochastic_matrix_exp_fp64(tau_last.unsqueeze(-1).unsqueeze(-1) * Q_l)
                        h_vec = torch.matmul(P_l, h_vec)
                    h_c = h_vec.squeeze(-1)
                    recon_err = float(torch.max(torch.abs((rho_c * h_c).sum(dim=-1) - p_chunk)).item())
                    assert recon_err < 1e-11, f"Continuation factorization error {recon_err}"
                    rho_a[s:e] = rho_c.detach().cpu().numpy()
                    pi_a[s:e] = pi_c.detach().cpu().numpy()
                    s_a[s:e] = st_c.detach().cpu().numpy()
                    h_a[s:e] = h_c.detach().cpu().numpy()
            if return_kinetics:
                return {"p_rt": out_a, "rho_enter120": rho_a, "pi_pre": pi_a, "s_term": s_a, "h_cont": h_a}
            return out_a

        res15 = _propagate_lib(vel_shared + [vel15_120], tr_shared + [tr15_120], tm15, 0.70)
        res16 = _propagate_lib(vel_shared + [vel16_120], tr_shared + [tr16_120], tm16, 0.60)
    return res15, res16


def analyze_occupancy_gated_epistasis(
    kin15: dict[str, np.ndarray],
    kin16: dict[str, np.ndarray],
    obs15: np.ndarray,
    obs16: np.ndarray,
    native_idx: int = 11,
    n_boot: int = 10000,
) -> dict:
    """Exact Kitagawa 2x2 decomposition & falsifiable occupancy-only epistasis prediction G_j(1) - G_j(0) (Codex Science Review)."""
    n_tot = obs15.shape[0]
    assert n_tot % 16 == 0
    n_bg = n_tot // 16
    non_nat = [j for j in range(16) if j != native_idx]

    p15 = kin15["p_rt"].reshape(n_bg, 16, 2)
    p16 = kin16["p_rt"].reshape(n_bg, 16, 2)
    rho15 = kin15["rho_enter120"].reshape(n_bg, 16, 2, -1)
    rho16 = kin16["rho_enter120"].reshape(n_bg, 16, 2, -1)
    pi15 = kin15["pi_pre"].reshape(n_bg, 16, 2, -1)
    pi16 = kin16["pi_pre"].reshape(n_bg, 16, 2, -1)
    s15 = kin15["s_term"].reshape(n_bg, 16, 2, -1)[:, :, 0, :]
    s16 = kin16["s_term"].reshape(n_bg, 16, 2, -1)[:, :, 0, :]
    h15 = kin15["h_cont"].reshape(n_bg, 16, 2, -1)
    h16 = kin16["h_cont"].reshape(n_bg, 16, 2, -1)

    # 1. Verify exact prefix causality up to entering 120 nt (U015 and U016 share identical 20..100 nt prefixes!)
    max_rho_diff_pp = float(100.0 * np.max(np.abs(rho16 - rho15)))

    # 2. Main deletion effect Kitagawa decomposition: Delta p = (Delta pi) * s_bar + pi_bar * (Delta s)
    dp_preterm = ((pi16 - pi15) * (0.5 * (s16 + s15))[:, :, None, :]).sum(axis=-1)
    dp_term = ((0.5 * (pi16 + pi15)) * (s16 - s15)[:, :, None, :]).sum(axis=-1)
    assert float(np.max(np.abs((dp_preterm + dp_term) - (p16 - p15)))) < 1e-11

    # 3. Exact 2x2 switching-epistasis decomposition of I_j(x)
    q15 = pi15[:, :, 1, :] - pi15[:, :, 0, :]
    q16 = pi16[:, :, 1, :] - pi16[:, :, 0, :]
    dq = q16 - q15
    qbar = 0.5 * (q16 + q15)
    ds = s16 - s15
    sbar = 0.5 * (s16 + s15)

    dq_j, dq_n = dq[:, non_nat, :], dq[:, [native_idx], :]
    qb_j, qb_n = qbar[:, non_nat, :], qbar[:, [native_idx], :]
    ds_j, ds_n = ds[:, non_nat, :], ds[:, [native_idx], :]
    sb_j, sb_n = sbar[:, non_nat, :], sbar[:, [native_idx], :]

    t_occ_int = ((dq_j - dq_n) * (0.5 * (sb_j + sb_n))).sum(axis=-1)
    t_delocc_loopsurv = ((0.5 * (dq_j + dq_n)) * (sb_j - sb_n)).sum(axis=-1)
    t_loopocc_delsurv = ((qb_j - qb_n) * (0.5 * (ds_j + ds_n))).sum(axis=-1)
    t_surv_int = ((0.5 * (qb_j + qb_n)) * (ds_j - ds_n)).sum(axis=-1)
    ij_full = native_centered_interaction(kin15["p_rt"], kin16["p_rt"])
    assert float(np.max(np.abs((t_occ_int + t_delocc_loopsurv + t_loopocc_delsurv + t_surv_int) - ij_full))) < 1e-11

    # 4. Falsifiable Occupancy-Only Epistasis Prediction: G_j(1) - G_j(0) with native continuation frozen!
    dh_nat = h16[:, [native_idx], :, :] - h15[:, [native_idx], :, :]  # [n_bg, 1, 2, K]
    drho = rho15[:, non_nat, :, :] - rho15[:, [native_idx], :, :]      # [n_bg, 15, 2, K]
    G_z = (drho * dh_nat).sum(axis=-1)                                 # [n_bg, 15, 2]
    ij_occ_only = G_z[:, :, 1] - G_z[:, :, 0]
    ij_obs = native_centered_interaction(obs15, obs16)
    ij_zero = np.zeros_like(ij_obs)

    ok_ij = np.isfinite(ij_obs)
    cnt_bg = ok_ij.sum(axis=1)
    sse_zero = np.where(ok_ij, ij_obs ** 2, 0.0).sum(axis=1)
    sse_occ = np.where(ok_ij, (ij_occ_only - ij_obs) ** 2, 0.0).sum(axis=1)
    sse_full = np.where(ok_ij, (ij_full - ij_obs) ** 2, 0.0).sum(axis=1)
    tot_ok = max(1.0, float(cnt_bg.sum()))

    rng_b = np.random.default_rng(202609)
    draws = rng_b.integers(0, n_bg, size=(n_boot, n_bg), dtype=np.int32)
    c_d = np.maximum(1, cnt_bg[draws].sum(axis=1))
    r0_d = 100.0 * np.sqrt(sse_zero[draws].sum(axis=1) / c_d)
    ro_d = 100.0 * np.sqrt(sse_occ[draws].sum(axis=1) / c_d)
    rf_d = 100.0 * np.sqrt(sse_full[draws].sum(axis=1) / c_d)
    gain_occ_vs_zero = r0_d - ro_d

    return {
        "n_contrasts_valid": int(ok_ij.sum()),
        "prefix_causality_entering120_max_diff_pp": max_rho_diff_pp,
        "deletion_effect_rms_pp": {
            "total_delta_p_rms_pp": float(100.0 * np.sqrt(np.mean((p16 - p15) ** 2))),
            "preterminal_occupancy_term_rms_pp": float(100.0 * np.sqrt(np.mean(dp_preterm ** 2))),
            "terminal_competing_risk_term_rms_pp": float(100.0 * np.sqrt(np.mean(dp_term ** 2))),
        },
        "epistasis_2x2_component_rms_pp": {
            "total_predicted_Ij_rms_pp": float(100.0 * np.sqrt(np.mean(ij_full ** 2))),
            "loop_occupancy_x_deletion_survival_rms_pp": float(100.0 * np.sqrt(np.mean(t_loopocc_delsurv ** 2))),
            "survival_interaction_rms_pp": float(100.0 * np.sqrt(np.mean(t_surv_int ** 2))),
            "occupancy_interaction_rms_pp": float(100.0 * np.sqrt(np.mean(t_occ_int ** 2))),
            "deletion_occupancy_x_loop_survival_rms_pp": float(100.0 * np.sqrt(np.mean(t_delocc_loopsurv ** 2))),
        },
        "falsifiable_occupancy_only_prediction_vs_observed_Ij": {
            "zero_epistasis_null": rmse_and_r2(ij_zero.ravel(), ij_obs.ravel()),
            "occupancy_only_G1_minus_G0": rmse_and_r2(ij_occ_only.ravel(), ij_obs.ravel()),
            "full_model_Ij": rmse_and_r2(ij_full.ravel(), ij_obs.ravel()),
            "occupancy_only_rmse_gain_over_null_pp": float(
                100.0 * (math.sqrt(float(sse_zero.sum()) / tot_ok) - math.sqrt(float(sse_occ.sum()) / tot_ok))
            ),
            "occupancy_only_gain_ci95_pp": [float(np.percentile(gain_occ_vs_zero, 2.5)), float(np.percentile(gain_occ_vs_zero, 97.5))],
        },
    }


def empirical_frac_from_2reps_compact(b1: np.ndarray, u1: np.ndarray, b2: np.ndarray, u2: np.ndarray) -> np.ndarray:
    if np.any(b1 < 0) or np.any(u1 < 0) or np.any(b2 < 0) or np.any(u2 < 0):
        raise RuntimeError("Negative count encountered in development cohort (seal violation or malformed channel)")
    bt = b1.astype(np.float64) + b2.astype(np.float64)
    ut = u1.astype(np.float64) + u2.astype(np.float64)
    nt = bt + ut
    return np.where(nt >= 1.0, bt / np.maximum(nt, 1.0), np.nan)


def rmse_and_r2(pred: np.ndarray, obs: np.ndarray, scale_100: bool = True) -> dict:
    """Finite-support-aware metric primitive (Codex P1-18 verified; fails on nonfinite model predictions)."""
    pred = np.asarray(pred, dtype=np.float64)
    obs = np.asarray(obs, dtype=np.float64)
    if pred.shape != obs.shape:
        raise ValueError(f"Prediction/observation shape mismatch: {pred.shape} vs {obs.shape}")
    valid = np.isfinite(obs)
    key_err = "rmse_pp" if scale_100 else "rmse"
    if not valid.any():
        return {"n": 0, key_err: None, "r2": None, "spearman_rho": None}
    if not np.isfinite(pred[valid]).all():
        raise FloatingPointError("Invalid (nonfinite) model prediction at evaluable location")
    p = pred[valid]
    y = obs[valid]
    sse = float(np.square(p - y).sum())
    sst = float(np.square(y - y.mean()).sum())
    has_var = bool(np.ptp(y) > 1e-12 and sst > 1e-12 * len(y))
    rho = float(spearmanr(p, y).statistic) if (len(y) > 2 and has_var and np.ptp(p) > 1e-12) else None
    mult = 100.0 if scale_100 else 1.0
    return {
        "n": int(valid.sum()),
        key_err: float(mult * math.sqrt(sse / len(y))),
        "r2": float(1.0 - sse / sst) if has_var else None,
        "spearman_rho": rho,
    }


def load_9bzc_distances(cif_path: Path, wt_rna: str = WT_RNA_134) -> dict[tuple[int, int], float]:
    """Direct `_atom_site` PDB 9BZC parser verified against 87 resolved residues & 2,871 long-range pairs (P0-02)."""
    xyz = defaultdict(list)
    with cif_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.startswith("ATOM "):
                continue
            fields = line.split()
            if fields[18] != "A" or fields[20] != "1":
                continue
            if fields[2] in {"H", "D"} or fields[17] not in {"A", "C", "G", "U"}:
                continue
            k = int(fields[16]) + 9
            if wt_rna[k - 1] != fields[17]:
                raise ValueError(f"9BZC sequence mismatch at Kelly pos {k}: {fields[17]} vs {wt_rna[k - 1]}")
            xyz[k].append([float(v) for v in fields[10:13]])

    expected = set(range(10, 99)) - {78, 79}
    if set(xyz) != expected:
        raise ValueError(f"Unexpected 9BZC resolved coordinates: count={len(xyz)}")
    return {(i, j): float(cdist(xyz[i], xyz[j]).min()) for i, j in combinations(sorted(xyz), 2)}


def aligned_shape(stz, accession: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact Strobel-0-based to Kelly-1-based coordinate alignment (Codex P1-14 verified)."""
    prefix = f"ZTPRSW_BZCN_{accession:04d}_"
    lengths = stz[prefix + "lengths"]
    valid = stz[prefix + "valid_length_mask"].astype(bool)
    rho = stz[prefix + "rho_matrix"]
    mapping = stz[prefix + "strobel0_to_kelly1"]

    cols = np.flatnonzero((mapping >= 1) & (mapping <= 134))
    aligned = np.full((len(lengths), 134), np.nan, dtype=np.float64)
    aligned[:, mapping[cols] - 1] = rho[:, cols]

    extent = lengths - 2
    positions = np.arange(1, 135)
    aligned[positions[None, :] > extent[:, None]] = np.nan
    return extent[valid], aligned[valid]


def fit_facs_hill(z: np.ndarray, p: np.ndarray, h: float = 1.12) -> dict | None:
    """Source-faithful constrained FACS Hill fit (`FC = Fmax/Fmin` with fixed `h = 1.12`, Codex P1-15)."""
    z = np.asarray(z, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    if not np.isfinite(p).all():
        return None
    if float(p[-1] - p[0]) <= 1e-5:
        return None

    def residual(theta):
        low, high, log_ec50 = theta
        ec50 = np.exp(log_ec50)
        occ = np.where(z > 0.0, (z ** h) / (ec50 ** h + z ** h), 0.0)
        return low + (high - low) * occ - p

    p0_init = float(np.clip(p[0], 1e-4, 0.99))
    p1_init = float(np.clip(max(p[-1], p0_init + 1e-3), 1e-3, 0.999))
    fit = least_squares(
        residual,
        [p0_init, p1_init, math.log(0.1)],
        bounds=([1e-5, 1e-5, math.log(1e-5)], [1.0, 1.0, math.log(1e2)]),
    )
    low, high, log_ec50 = [float(v) for v in fit.x]
    if (not fit.success) or low <= 0.0 or high <= low * 1.001:
        return None
    on_boundary = bool(abs(log_ec50 - math.log(1e-5)) < 1e-3 or abs(log_ec50 - math.log(1e2)) < 1e-3)
    return {
        "log_ec50": log_ec50,
        "log_fc": float(math.log(high / low)),
        "fit_rmse": float(math.sqrt(float(np.mean(fit.fun ** 2)))),
        "on_boundary": on_boundary,
    }


def native_centered_interaction(u015_p: np.ndarray, u016_p: np.ndarray) -> np.ndarray:
    """Native-centered deletion-by-loop interaction `I_j(x) = [S_{j,1} - S_{nat,1}] - [S_{j,0} - S_{nat,0}]` (P1-11)."""
    s15 = (u015_p[:, 1] - u015_p[:, 0]).reshape(-1, 16)
    s16 = (u016_p[:, 1] - u016_p[:, 0]).reshape(-1, 16)
    native = 2 * 4 + 3  # 35G (2), 37U (3)
    interaction = (s16 - s16[:, [native]]) - (s15 - s15[:, [native]])
    return np.delete(interaction, native, axis=1)  # [N_bg, 15]


def evaluate_zero_label_9bzc_for_model(
    model: PrefixCTMCModel,
    dist_9bzc: dict[tuple[int, int], float],
    device: torch.device,
    n_perm: int = 10000,
    use_bf16_trunk: bool = True,
) -> dict:
    """Comprehensive zero-label PDB 9BZC audit: prefix-by-prefix Top-B, partial Jacobian, and separation-matched permutation test."""
    model.eval()
    wt_toks = torch.tensor([[TOK_MAP[c] for c in WT_RNA_134]], dtype=torch.long, device=device)
    amp_on = bool(use_bf16_trunk and device.type == "cuda")

    pair_coords = [(i, j) for (i, j) in sorted(dist_9bzc.keys()) if j - i >= 12]
    y35 = np.array([dist_9bzc[p] < 3.5 for p in pair_coords], dtype=np.int32)
    y50 = np.array([dist_9bzc[p] < 5.0 for p in pair_coords], dtype=np.int32)
    assert (len(pair_coords), int(y35.sum()), int(y50.sum())) == (2871, 69, 112)
    resolved_set = {i for i, _ in dist_9bzc} | {j for _, j in dist_9bzc}
    assert len(resolved_set) == 87

    # 1. Terminal partial Jacobian attribution via torch.autograd.grad (supports B=0 pair-free configuration!)
    with torch.no_grad():
        with torch.autocast(device_type="cuda" if device.type == "cuda" else "cpu", dtype=torch.bfloat16, enabled=amp_on):
            h134, p134, _ = model.backbone(wt_toks)
            bb_pure_frozen = RibonanzaBackbone(MODEL_DIR, mode="frozen").to(device).eval()
            _, p134_pure_frozen, _ = bb_pure_frozen(wt_toks)
        p_sym_frozen = 0.5 * (p134_pure_frozen.float() + p134_pure_frozen.float().transpose(1, 2))
        raw_pnorm_mat = p_sym_frozen[0].norm(dim=-1).detach().cpu().numpy()
        del bb_pure_frozen

    top_k_sel = int(model.decoder.top_b)
    if top_k_sel > 0:
        p_leaf = p134.detach().float().requires_grad_(True)
        sc_tm = model.decoder.score_unique_prefix_bucket(h134.detach().float(), p_leaf, is_terminal=True)
        grad_norms = []
        for k_i in range(model.decoder.k_states):
            (g_k,) = torch.autograd.grad(
                sc_tm["terminal_log_ratios"][0, k_i],
                p_leaf,
                retain_graph=(k_i + 1 < model.decoder.k_states),
                allow_unused=True,
            )
            if g_k is None:
                grad_norms.append(torch.zeros((134, 134), dtype=torch.float32, device=device))
            else:
                grad_norms.append(g_k[0].square().sum(dim=-1))
        attr_t = torch.stack(grad_norms).sum(dim=0).sqrt()
        attr_mat = (0.5 * (attr_t + attr_t.T)).detach().cpu().numpy()
    else:
        attr_mat = np.zeros((134, 134), dtype=np.float64)

    # 2. Separate terminal dense salience vs transient stage salience & prefix-by-prefix real selected Top-B contacts!
    prefix_emergence = []
    with torch.no_grad():
        p_sym134 = 0.5 * (p134.float() + p134.float().transpose(1, 2))
        ii, jj = torch.triu_indices(134, 134, offset=4, device=device)
        hp = model.decoder.single_proj(h134.float())
        rel_f = model.decoder._relsep_features(ii, jj, torch.float32).unsqueeze(0)
        zp = model.decoder.pair_trunk(torch.cat([p_sym134[:, ii, jj, :], 0.5 * (hp[:, ii] + hp[:, jj]), (hp[:, ii] - hp[:, jj]).abs(), rel_f], dim=-1))
        sal_all = model.decoder.salience_head(zp)[0].detach().cpu().numpy()  # [C_134, S+1]
        ii_np, jj_np = ii.cpu().numpy(), jj.cpu().numpy()

        sal_term_mat = np.full((134, 134), -1e9, dtype=np.float64)
        sal_term_mat[ii_np, jj_np] = sal_all[:, -1]
        sal_term_mat[jj_np, ii_np] = sal_all[:, -1]

        # Prefix-by-prefix actual selected Top-B contacts on growing nascent chain 20..134 nt
        clamp_set = {(43, 88), (44, 88), (46, 87)}
        clamp_rib_zip = {(i, j) for i in range(42, 47) for j in range(86, 90)}
        for g_idx, ell in enumerate(GRID_134):
            is_term = ell == GRID_134[-1]
            with torch.autocast(device_type="cuda" if device.type == "cuda" else "cpu", dtype=torch.bfloat16, enabled=amp_on):
                hg, pg, _ = model.backbone(wt_toks[:, :ell])
            scg = model.decoder.score_unique_prefix_bucket(hg.float(), pg.float(), is_terminal=is_term)
            if is_term:
                pairs_0 = scg["terminal_top_pairs_ij"][0].detach().cpu().numpy()
                gates_0 = scg["terminal_top_gates"][0].detach().cpu().numpy()
                stage_records = [("terminal", pairs_0, gates_0)]
            else:
                pairs_s = scg["top_pairs_ij"][0].detach().cpu().numpy()  # [S, B, 2]
                gates_s = scg["top_gates"][0].detach().cpu().numpy()  # [S, B]
                stage_records = [(f"stage_{s_i}", pairs_s[s_i], gates_s[s_i]) for s_i in range(pairs_s.shape[0])]

            for st_lbl, p_arr, g_arr in stage_records:
                kelly_pairs = [(int(a) + 1, int(b) + 1) for (a, b), gv in zip(p_arr, g_arr) if gv > 0.0]
                evaluable_lr = [(a, b) for (a, b) in kelly_pairs if (a in resolved_set and b in resolved_set and (b - a) >= 12)]
                hits_35 = [p for p in evaluable_lr if dist_9bzc[p] < 3.5]
                hits_50 = [p for p in evaluable_lr if dist_9bzc[p] < 5.0]
                exact_clamp = [p for p in evaluable_lr if p in clamp_set]
                neigh_clamp = [p for p in evaluable_lr if p in clamp_rib_zip]
                prefix_emergence.append({
                    "prefix_nt": ell,
                    "head": st_lbl,
                    "n_evaluable_resolved_lr": len(evaluable_lr),
                    "hits_lt_3p5A": len(hits_35),
                    "hits_lt_5p0A": len(hits_50),
                    "precision_lt_3p5A": (len(hits_35) / len(evaluable_lr)) if evaluable_lr else None,
                    "exact_clamp_43_44_46_87_88_hits": len(exact_clamp),
                    "clamp_zipper_neighborhood_hits": len(neigh_clamp),
                    "selected_kelly_pairs": [[a, b] for a, b in kelly_pairs],
                    "selected_gate_weights": [float(gv) for gv in g_arr if gv > 0.0],
                })

        wt_movie = model.forward_prefix_grid(
            wt_toks, GRID_134, torch.tensor([0.0, 1.0], dtype=torch.float64, device=device),
            torch.tensor([False, False], device=device), use_bf16_trunk=use_bf16_trunk,
        )

    s_sal = np.array([sal_term_mat[i - 1, j - 1] for i, j in pair_coords], dtype=np.float64)
    s_att = np.array([attr_mat[i - 1, j - 1] for i, j in pair_coords], dtype=np.float64)
    s_raw = np.array([raw_pnorm_mat[i - 1, j - 1] for i, j in pair_coords], dtype=np.float64)
    cur_pnorm_mat = p_sym134[0].norm(dim=-1).detach().cpu().numpy()
    s_cur_raw = np.array([cur_pnorm_mat[i - 1, j - 1] for i, j in pair_coords], dtype=np.float64)

    # Linear Centered Kernel Alignment (CKA; Kornblith et al., ICML 2019) on the 2,871 x 64 resolved 9BZC pair representations!
    p_frz_np = p_sym_frozen[0].detach().cpu().numpy()
    p_cur_np = p_sym134[0].detach().cpu().numpy()
    X_9bzc = np.array([p_frz_np[i - 1, j - 1, :] for i, j in pair_coords], dtype=np.float64)
    Y_9bzc = np.array([p_cur_np[i - 1, j - 1, :] for i, j in pair_coords], dtype=np.float64)
    Xc = X_9bzc - X_9bzc.mean(axis=0, keepdims=True)
    Yc = Y_9bzc - Y_9bzc.mean(axis=0, keepdims=True)
    cka_denom = float(np.linalg.norm(Xc.T @ Xc, ord="fro") * np.linalg.norm(Yc.T @ Yc, ord="fro"))
    linear_cka_9bzc = float((np.linalg.norm(Xc.T @ Yc, ord="fro") ** 2) / cka_denom) if cka_denom > 0.0 else 1.0

    # Separation-stratified (`|i-j|` bins: [12-20, 21-35, 36-55, 56+]) permutation enrichment test on ACTUAL nonzero-gate selected Top-B contacts!
    seps = np.array([j - i for i, j in pair_coords], dtype=np.int32)
    bins = np.digitize(seps, [21, 36, 56])  # 4 distance strata
    coord_to_idx = {p: idx_p for idx_p, p in enumerate(pair_coords)}
    if top_k_sel > 0:
        actual_term_kelly = [(int(a) + 1, int(b) + 1) for (a, b), gv in zip(pairs_0, gates_0) if gv > 0.0]
        actual_eval_idx = np.array([coord_to_idx[p] for p in actual_term_kelly if p in coord_to_idx], dtype=np.int32)
        obs_hits35_actual = int(y35[actual_eval_idx].sum()) if len(actual_eval_idx) > 0 else 0
        obs_hits50_actual = int(y50[actual_eval_idx].sum()) if len(actual_eval_idx) > 0 else 0

        rng = np.random.default_rng(20261213)
        bin_Counts = [int(np.sum(bins[actual_eval_idx] == b_id)) for b_id in range(4)] if len(actual_eval_idx) > 0 else [0, 0, 0, 0]
        bin_pools = [np.flatnonzero(bins == b_id) for b_id in range(4)]
        null_hits35 = np.zeros(n_perm, dtype=np.int32)
        null_hits50 = np.zeros(n_perm, dtype=np.int32)
        for p_i in range(n_perm):
            h35, h50 = 0, 0
            for b_id, cnt in enumerate(bin_Counts):
                if cnt > 0:
                    draw = rng.choice(bin_pools[b_id], size=cnt, replace=False)
                    h35 += int(y35[draw].sum())
                    h50 += int(y50[draw].sum())
            null_hits35[p_i] = h35
            null_hits50[p_i] = h50

        exp_null35 = float(null_hits35.mean())
        exp_null50 = float(null_hits50.mean())
        pval_35 = float((1 + np.sum(null_hits35 >= obs_hits35_actual)) / (n_perm + 1)) if len(actual_eval_idx) > 0 else 1.0
        pval_50 = float((1 + np.sum(null_hits50 >= obs_hits50_actual)) / (n_perm + 1)) if len(actual_eval_idx) > 0 else 1.0
        top_idx_reranked = np.argsort(-s_sal)[:top_k_sel]
        ranks_sal = {pair_coords[idx]: int(r_pos + 1) for r_pos, idx in enumerate(np.argsort(-s_sal))}
        key_ranks = {f"{a}-{b}": ranks_sal[(a, b)] for (a, b) in [(44, 88), (43, 88), (46, 87), (24, 92), (27, 89)]}
        term_sal_metrics = {
            "top_b_budget": top_k_sel,
            "n_actual_selected_topB_in_evaluable_9bzc_lr": int(len(actual_eval_idx)),
            "auroc_3p5A": float(roc_auc_score(y35, s_sal)),
            "auprc_3p5A": float(average_precision_score(y35, s_sal)),
            "auroc_5p0A": float(roc_auc_score(y50, s_sal)),
            "auprc_5p0A": float(average_precision_score(y50, s_sal)),
            "topB_hits_3p5A": obs_hits35_actual,
            "topB_evaluable_reranked_hits_3p5A": int(y35[top_idx_reranked].sum()),
            "topB_sep_matched_null_expected_3p5A": exp_null35,
            "topB_enrichment_fold_3p5A": (obs_hits35_actual / exp_null35) if exp_null35 > 0 else None,
            "topB_sep_matched_perm_pvalue_3p5A": pval_35,
            "topB_hits_5p0A": obs_hits50_actual,
            "topB_evaluable_reranked_hits_5p0A": int(y50[top_idx_reranked].sum()),
            "topB_enrichment_fold_5p0A": (obs_hits50_actual / exp_null50) if exp_null50 > 0 else None,
            "topB_sep_matched_perm_pvalue_5p0A": pval_50,
        }
        term_jac_metrics = {
            "auroc_3p5A": float(roc_auc_score(y35, s_att)),
            "auprc_3p5A": float(average_precision_score(y35, s_att)),
            "auroc_5p0A": float(roc_auc_score(y50, s_att)),
            "auprc_5p0A": float(average_precision_score(y50, s_att)),
        }
    else:
        key_ranks = None
        term_sal_metrics = None
        term_jac_metrics = None
        null_hits35 = np.zeros(0, dtype=np.int32)
        null_hits50 = np.zeros(0, dtype=np.int32)
        bin_Counts = [0, 0, 0, 0]

    ref_dist_mat = np.full((134, 134), np.nan, dtype=np.float32)
    for (ri, rj), dv in dist_9bzc.items():
        ref_dist_mat[ri - 1, rj - 1] = float(dv)
        ref_dist_mat[rj - 1, ri - 1] = float(dv)
    stratum_totals = [int(np.sum(bins == b_id)) for b_id in range(4)]
    stratum_pos35 = [int(np.sum(y35[bins == b_id])) for b_id in range(4)]
    stratum_pos50 = [int(np.sum(y50[bins == b_id])) for b_id in range(4)]

    metrics = {
        "n_resolved_residues": 87,
        "n_long_range_pairs_ge12": 2871,
        "n_true_3p5A_contacts": 69,
        "n_true_5p0A_contacts": 112,
        "prevalence_3p5A": float(y35.mean()),
        "prevalence_5p0A": float(y50.mean()),
        "terminal_salience_metrics": term_sal_metrics,
        "terminal_partial_jacobian_metrics": term_jac_metrics,
        "pretrained_frozen_pairnorm_baseline": {
            "auroc_3p5A": float(roc_auc_score(y35, s_raw)),
            "auprc_3p5A": float(average_precision_score(y35, s_raw)),
            "auroc_5p0A": float(roc_auc_score(y50, s_raw)),
            "auprc_5p0A": float(average_precision_score(y50, s_raw)),
        },
        "current_backbone_pairnorm_retention": {
            "auroc_3p5A": float(roc_auc_score(y35, s_cur_raw)),
            "auprc_3p5A": float(average_precision_score(y35, s_cur_raw)),
            "auroc_5p0A": float(roc_auc_score(y50, s_cur_raw)),
            "auprc_5p0A": float(average_precision_score(y50, s_cur_raw)),
            "linear_cka_vs_pretrained_2871x64": linear_cka_9bzc,
        },
        "key_tertiary_clamp_and_pk_salience_ranks_of_2871": key_ranks,
        "prefix_by_prefix_topB_emergence": prefix_emergence,
    }
    arrays = {
        "reference_9bzc_min_dist_134x134": ref_dist_mat,
        "evaluable_lr_pair_coords": np.array(pair_coords, dtype=np.int32),
        "evaluable_lr_sep_bins": bins.astype(np.int32),
        "stratum_N_K35_K50_m": np.array([stratum_totals, stratum_pos35, stratum_pos50, bin_Counts], dtype=np.int32),
        "perm_null_hits35_10000": null_hits35,
        "perm_null_hits50_10000": null_hits50,
        "wt_salience_134x134": sal_term_mat,
        "wt_partial_jacobian_134x134": attr_mat,
        "wt_pretrained_pairnorm_134x134": raw_pnorm_mat,
        "wt_u_traj": wt_movie["u_traj"].detach().cpu().numpy(),
        "wt_stage_weights": wt_movie["stage_weights"].detach().cpu().numpy(),
        "wt_p_traj_0mM_1mM": wt_movie["p_traj"].detach().cpu().numpy(),
    }
    return {"metrics": metrics, "arrays": arrays}


def commit_s3a_manifest(paths: list[Path], manifest_path: Path) -> str:
    manifest = {
        "phase": "S3A_FROZEN_PRE_SCALING",
        "committed_unix": time.time(),
        "files": {str(p.relative_to(PROJ_ROOT)): sha256_file(p) for p in paths},
    }
    payload = json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    with manifest_path.open("xb") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    return hashlib.sha256(payload).hexdigest()


REQUIRED_S3A_MANIFEST_FILES = {
    "checkpoints/locked_s2_prefix_ctmc.pt",
    "checkpoints/locked_s2_baselines.pt",
    "results/stage2_dev_results.json",
    "results/stage3a_tec_zeroshot_predictions.npz",
    "results/stage3a_bushhouse_predictions.npz",
    "results/stage3a_3d_contact_and_shape_movie.npz",
    "results/stage3a_zeroshot_and_3d_audit.json",
}


def verify_s3a_manifest(manifest_path: Path) -> str:
    if not manifest_path.exists():
        raise RuntimeError(f"Missing {manifest_path}: S3A must be frozen and committed before S3B scaling!")
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw.decode("utf-8"))
    if manifest.get("phase") != "S3A_FROZEN_PRE_SCALING":
        raise RuntimeError(f"Invalid S3A manifest phase: {manifest.get('phase')}")
    files = manifest.get("files", {})
    if set(files.keys()) != REQUIRED_S3A_MANIFEST_FILES:
        raise RuntimeError(f"S3A manifest file set mismatch: {set(files.keys())} vs {REQUIRED_S3A_MANIFEST_FILES}")
    for rel_p, exp_sha in files.items():
        cur_sha = sha256_file(PROJ_ROOT / rel_p)
        if cur_sha != exp_sha:
            raise RuntimeError(f"S3A immutability violation on {rel_p}: {cur_sha} != {exp_sha}")
    return hashlib.sha256(raw).hexdigest()


def run_s3a_zero_shot_and_audit(locked_model: PrefixCTMCModel, ckpt_payload: dict, device: torch.device) -> tuple[dict, str]:
    manifest_path = RES_DIR / "stage3a_manifest.json"
    if manifest_path.exists():
        raise RuntimeError(f"{manifest_path} already exists! Refusing to overwrite frozen S3A results.")

    s3a = {}
    use_bf16 = bool(ckpt_payload.get("config", {}).get("use_bf16_trunk", True))
    fixed_log_phi = torch.tensor(
        float(ckpt_payload.get("observation_state", {}).get("log_phi", 4.5)), dtype=torch.float64, device=device
    )

    # ------------------------------------------------------------------
    # S3A-1: Multi-Library TECdisplay Zero-Shot & Non-Anchor 32-Anchor Transfer (Zero Outer-Test Touch!)
    # ------------------------------------------------------------------
    print("[S3A-1] Evaluating U019 (24,544 non-anchor), U017 (+3.16mM), U018 (1,025 sealed), U020, and U015/U016...", flush=True)
    with np.load(PROC_DIR / "tec_u004_u019_dev_sealed.npz") as z:
        dev_mask = z["train_dev_mask"].astype(bool)
        outer_mask = z["outer_test_mask"].astype(bool)
        val_mask_full = z["inner_val_mask"].astype(bool)
        anc32_bg = z["anchor32_inner_train_idx"].astype(np.int64)
        assert not np.any(dev_mask & outer_mask) and int(dev_mask.sum()) == 24576

        dev_bg_id = np.flatnonzero(dev_mask).astype(np.int32)
        bg_to_local = np.full(32768, -1, dtype=np.int32)
        bg_to_local[dev_bg_id] = np.arange(len(dev_bg_id), dtype=np.int32)
        anc32_local = bg_to_local[anc32_bg]
        assert np.all(anc32_local >= 0)

        # Slice ONLY dev sequences BEFORE inference (P0-05)!
        u004_toks_dev = z["u004_tokens"][dev_mask]
        u019_toks_dev = z["u019_tokens"][dev_mask]
        val_local = val_mask_full[dev_mask]

        u4_0 = empirical_frac_from_2reps_compact(
            z["u004_500_0_rep1_bound"][dev_mask], z["u004_500_0_rep1_unbound"][dev_mask],
            z["u004_500_0_rep2_bound"][dev_mask], z["u004_500_0_rep2_unbound"][dev_mask],
        )
        u4_1 = empirical_frac_from_2reps_compact(
            z["u004_500_1_rep1_bound"][dev_mask], z["u004_500_1_rep1_unbound"][dev_mask],
            z["u004_500_1_rep2_bound"][dev_mask], z["u004_500_1_rep2_unbound"][dev_mask],
        )
        u19_b = np.stack([
            z["u019_500_0_rep1_bound"][dev_mask], z["u019_500_0_rep2_bound"][dev_mask],
            z["u019_500_1_rep1_bound"][dev_mask], z["u019_500_1_rep2_bound"][dev_mask],
        ], axis=1)
        u19_u = np.stack([
            z["u019_500_0_rep1_unbound"][dev_mask], z["u019_500_0_rep2_unbound"][dev_mask],
            z["u019_500_1_rep1_unbound"][dev_mask], z["u019_500_1_rep2_unbound"][dev_mask],
        ], axis=1)
        u19_0 = empirical_frac_from_2reps_compact(u19_b[:, 0], u19_u[:, 0], u19_b[:, 1], u19_u[:, 1])
        u19_1 = empirical_frac_from_2reps_compact(u19_b[:, 2], u19_u[:, 2], u19_b[:, 3], u19_u[:, 3])

    z3_u4_fast = torch.tensor([0.0, 1.0, 3.16], dtype=torch.float64, device=device)
    s3_u4_fast = torch.tensor([False, False, False], dtype=torch.bool, device=device)
    p_u4_all3 = predict_batched_tokens(locked_model, u004_toks_dev, z3_u4_fast, s3_u4_fast, device, use_bf16_trunk=use_bf16)
    assert isinstance(p_u4_all3, np.ndarray)
    p_u4_dev = p_u4_all3[:, :2]
    p_316_dev_precomp = p_u4_all3[:, 2]

    z2_fast = torch.tensor([0.0, 1.0], dtype=torch.float64, device=device)
    s2_fast = torch.tensor([False, False], dtype=torch.bool, device=device)
    p_u19_raw = predict_batched_tokens(locked_model, u019_toks_dev, z2_fast, s2_fast, device, use_bf16_trunk=use_bf16)

    # P1-10 fix: Fit 1 scalar logit offset on 32 anchors via Beta-Binomial likelihood with frozen S2 dispersion,
    # and evaluate strictly on the 24,544 non-anchor dev rows!
    delta_param = nn.Parameter(torch.tensor(0.0, dtype=torch.float64, device=device))
    anc_raw_t = torch.tensor(p_u19_raw[anc32_local], dtype=torch.float64, device=device).repeat_interleave(2, dim=1)
    anc_b_t = torch.tensor(u19_b[anc32_local], dtype=torch.int32, device=device)
    anc_u_t = torch.tensor(u19_u[anc32_local], dtype=torch.int32, device=device)
    opt_u19 = torch.optim.LBFGS([delta_param], lr=0.5, max_iter=60, line_search_fn="strong_wolfe")

    def _u19_closure():
        opt_u19.zero_grad()
        p_shifted = torch.sigmoid(safe_logit(anc_raw_t) + delta_param)
        loss, _ = beta_binomial_nll_fp64(anc_b_t, anc_u_t, p_shifted, fixed_log_phi)
        loss.backward()
        return loss

    opt_u19.step(_u19_closure)
    delta_u19_32 = float(delta_param.detach().cpu().item())  # Full precision persisted!
    p_u19_c = np.clip(p_u19_raw, 1e-12, 1.0 - 1e-12)
    p_u19_cal = 1.0 / (1.0 + np.exp(-(np.log(p_u19_c / (1.0 - p_u19_c)) + delta_u19_32)))

    non_anchor = np.ones(len(dev_bg_id), dtype=bool)
    non_anchor[anc32_local] = False
    assert int(non_anchor.sum()) == 24544

    s3a["U019_132nt_dBulge_transfer"] = {
        "calibrated_32anchor_offset": delta_u19_32,
        "zero_shot_all_dev_24576_0mM": rmse_and_r2(p_u19_raw[:, 0], u19_0),
        "zero_shot_all_dev_24576_1mM": rmse_and_r2(p_u19_raw[:, 1], u19_1),
        "zero_shot_non_anchor_24544_0mM": rmse_and_r2(p_u19_raw[non_anchor, 0], u19_0[non_anchor]),
        "zero_shot_non_anchor_24544_1mM": rmse_and_r2(p_u19_raw[non_anchor, 1], u19_1[non_anchor]),
        "calibrated_32anchor_non_anchor_24544_0mM": rmse_and_r2(p_u19_cal[non_anchor, 0], u19_0[non_anchor]),
        "calibrated_32anchor_non_anchor_24544_1mM": rmse_and_r2(p_u19_cal[non_anchor, 1], u19_1[non_anchor]),
        "calibrated_32anchor_inner_val_8192_pooled": rmse_and_r2(
            np.concatenate([p_u19_cal[val_local, 0], p_u19_cal[val_local, 1]]),
            np.concatenate([u19_0[val_local], u19_1[val_local]]),
        ),
        "deletion_shift_0mM_zero_shot": rmse_and_r2(p_u19_raw[:, 0] - p_u4_dev[:, 0], u19_0 - u4_0),
        "deletion_shift_1mM_zero_shot": rmse_and_r2(p_u19_raw[:, 1] - p_u4_dev[:, 1], u19_1 - u4_1),
    }

    with np.load(PROC_DIR / "tec_aux_sublibraries_dev_sealed.npz") as az:
        # U004 3.16 mM (6.32% DMSO confounded dose+vehicle stress) on dev rows ONLY
        b316 = az["u004_500_3p16_stress_bound"][dev_mask]
        u316 = az["u004_500_3p16_stress_unbound"][dev_mask]
        if np.any(b316 < 0) or np.any(u316 < 0):
            raise RuntimeError("Negative count in U004 3.16 mM dev cohort")
        n316 = b316.astype(np.float64) + u316.astype(np.float64)
        obs316 = np.where(n316 >= 1.0, b316.astype(np.float64) / np.maximum(n316, 1.0), np.nan)
        p_316_dev = p_316_dev_precomp
        s3a["U004_3p16mM_DMSO6p32_confounded_dose_vehicle_stress"] = {
            "zero_shot_extrapolation_dev_24576": rmse_and_r2(p_316_dev, obs316),
            "mean_residual_obs_minus_pred_pp": float(100.0 * np.nanmean(obs316 - p_316_dev)),
        }

        # U017: 48 unmasked Block-B curves (5 matched doses + 3.16 mM stress; 16 B_group==0 sealed rows never encoded!)
        u17_sealed = az["u017_sealed_mask"].astype(bool)
        u17_dev = ~u17_sealed
        assert int(u17_dev.sum()) == 48 and int(u17_sealed.sum()) == 16
        u17_toks_dev = az["u017_tokens"][u17_dev]
        z6_u17 = torch.tensor([0.0, 0.0316, 0.10, 0.316, 1.0, 3.16], dtype=torch.float64, device=device)
        s6_u17 = torch.zeros(6, dtype=torch.bool, device=device)
        p_u17_dev = predict_batched_tokens(locked_model, u17_toks_dev, z6_u17, s6_u17, device, use_bf16_trunk=use_bf16)
        u17_obs5 = np.stack([
            empirical_frac_from_2reps_compact(
                az[f"u017_{dl}_rep1_bound"][u17_dev], az[f"u017_{dl}_rep1_unbound"][u17_dev],
                az[f"u017_{dl}_rep2_bound"][u17_dev], az[f"u017_{dl}_rep2_unbound"][u17_dev],
            )
            for dl in ("0p00", "0p03", "0p10", "0p31", "1p00")
        ], axis=1)
        u17_obs_stress = empirical_frac_from_2reps_compact(
            az["u017_3p16_stress_rep1_bound"][u17_dev], az["u017_3p16_stress_rep1_unbound"][u17_dev],
            az["u017_3p16_stress_rep2_bound"][u17_dev], az["u017_3p16_stress_rep2_unbound"][u17_dev],
        )
        s3a["U017_BlockB_WT_U44_dev48_zero_shot"] = {
            "matched_5dose_pooled": rmse_and_r2(p_u17_dev[:, :5].ravel(), u17_obs5.ravel()),
            "isolated_3p16mM_stress": rmse_and_r2(p_u17_dev[:, 5], u17_obs_stress),
            "stress_mean_residual_obs_minus_pred_pp": float(100.0 * np.nanmean(u17_obs_stress - p_u17_dev[:, 5])),
        }

        # P0-06 fix: Enforce cross-library sequence-identity isolation between U017 sealed (16) and U018!
        sealed_u17_bytes = {row.tobytes() for row in az["u017_tokens"][u17_sealed]}
        u18_shared_sealed_u17 = np.array([row.tobytes() in sealed_u17_bytes for row in az["u018_tokens"]], dtype=bool)
        u18_sealed_strict = az["u018_sealed_mask"].astype(bool) | u18_shared_sealed_u17
        u18_dev_strict = ~u18_sealed_strict
        assert int(u18_sealed_strict.sum()) == 1025 and int(u18_dev_strict.sum()) == 15359

        u18_toks_dev = az["u018_tokens"][u18_dev_strict]
        u18_bg_dev = az["u018_u004_bg"][u18_dev_strict]
        u18_novel_local = u18_bg_dev < 0
        assert int(u18_novel_local.sum()) == 12287
        u18_u44_local = u18_novel_local & (u18_toks_dev[:, 43] == 3)

        p_u18_dev = predict_batched_tokens(
            locked_model, u18_toks_dev, torch.tensor([0.0], dtype=torch.float64, device=device), torch.tensor([False], device=device), device, use_bf16_trunk=use_bf16
        )[:, 0]
        obs_u18_dev = empirical_frac_from_2reps_compact(
            az["u018_0_rep1_bound"][u18_dev_strict], az["u018_0_rep1_unbound"][u18_dev_strict],
            az["u018_0_rep2_bound"][u18_dev_strict], az["u018_0_rep2_unbound"][u18_dev_strict],
        )
        s3a["U018_7site_4base_strict_identity_isolated_zero_shot"] = {
            "n_sealed_including_u017_overlap": int(u18_sealed_strict.sum()),
            "all_unmasked_15359": rmse_and_r2(p_u18_dev, obs_u18_dev),
            "novel_out_of_allele_12287": rmse_and_r2(p_u18_dev[u18_novel_local], obs_u18_dev[u18_novel_local]),
            "native_U44_variants": rmse_and_r2(p_u18_dev[u18_u44_local], obs_u18_dev[u18_u44_local]),
        }

        # U020: 6,144 unmasked dev rows ONLY
        u20_dev = ~az["u020_sealed_mask"].astype(bool)
        assert int(u20_dev.sum()) == 6144
        u20_toks_dev = az["u020_tokens"][u20_dev]
        p_u20_dev = predict_batched_tokens(
            locked_model, u20_toks_dev, torch.tensor([0.0], dtype=torch.float64, device=device), torch.tensor([False], device=device), device, use_bf16_trunk=use_bf16
        )[:, 0]
        obs_u20_dev = empirical_frac_from_2reps_compact(
            az["u020_0_rep1_bound"][u20_dev], az["u020_0_rep1_unbound"][u20_dev],
            az["u020_0_rep2_bound"][u20_dev], az["u020_0_rep2_unbound"][u20_dev],
        )
        s3a["U020_P1_P2loop_dev6144_zero_shot"] = rmse_and_r2(p_u20_dev, obs_u20_dev)

    # U015 & U016 Zero-Shot Evaluation + Native-Centered Deletion-by-Loop Interaction I_j(x) (P1-11)
    u1516_path = PROC_DIR / "tec_u015_u016_dev_sealed.npz"
    if not u1516_path.exists():
        raise FileNotFoundError(f"Mandatory archive missing: {u1516_path}")

    with np.load(u1516_path) as sz:
        it15 = sz["inner_train_mask"].astype(bool)
        iv15 = sz["inner_val_mask"].astype(bool)
        outer15 = sz["outer_test_mask"].astype(bool)
        dev15 = it15 | iv15
        assert int(it15.sum()) == 262144 and int(iv15.sum()) == 131072 and int(outer15.sum()) == 131072
        assert not np.any(dev15 & outer15) and int(dev15.sum()) == 393216
        for lk in ("u015", "u016"):
            for d_s in ("0", "1"):
                for rp in ("1", "2"):
                    for ch in ("bound", "unbound"):
                        arr = sz[f"{lk}_100_{d_s}_rep{rp}_{ch}"]
                        if not np.all(arr[outer15] == -1):
                            raise RuntimeError(f"Outer seal violated on {lk}_100_{d_s}_rep{rp}_{ch}")

        z2_slow = torch.tensor([0.0, 1.0], dtype=torch.float64, device=device)
        s2_slow = torch.tensor([True, True], dtype=torch.bool, device=device)

        u1516_preds_dev = {}
        u1516_obs_dev = {}
        iv_local_in_dev = iv15[dev15]
        s3a_kins_cache = RES_DIR / f"s3a_partial_u1516_kins_{sha256_file(CKPT_DIR / 'locked_s2_prefix_ctmc.pt')[:12]}.npz"
        if s3a_kins_cache.exists():
            print(f"  [S3A Resume] Loading cached paired U015+U016 dev kinetics from {s3a_kins_cache.name}...", flush=True)
            with np.load(s3a_kins_cache) as kc:
                kin15_dev_shared = {k[5:]: kc[k] for k in kc.files if k.startswith("u015_")}
                kin16_dev_shared = {k[5:]: kc[k] for k in kc.files if k.startswith("u016_")}
        else:
            kin15_dev_shared, kin16_dev_shared = predict_paired_u015_u016_tokens(
                locked_model,
                sz["u015_tokens"][dev15],
                sz["u016_tokens"][dev15],
                z2_slow,
                s2_slow,
                device,
                use_bf16_trunk=use_bf16,
                return_kinetics=True,
            )
            assert isinstance(kin15_dev_shared, dict) and isinstance(kin16_dev_shared, dict)
            tmp_kc = s3a_kins_cache.with_suffix(".tmp.npz")
            np.savez_compressed(
                tmp_kc,
                **{f"u015_{k}": v for k, v in kin15_dev_shared.items()},
                **{f"u016_{k}": v for k, v in kin16_dev_shared.items()},
            )
            tmp_kc.replace(s3a_kins_cache)
        assert isinstance(kin15_dev_shared, dict) and isinstance(kin16_dev_shared, dict)
        u1516_kins_dev = {"u015": kin15_dev_shared, "u016": kin16_dev_shared}
        for lib_k in ("u015", "u016"):
            toks_dev_lib = sz[f"{lib_k}_tokens"][dev15]
            p_dev_lib = u1516_kins_dev[lib_k]["p_rt"]
            obs_0 = empirical_frac_from_2reps_compact(
                sz[f"{lib_k}_100_0_rep1_bound"][dev15], sz[f"{lib_k}_100_0_rep1_unbound"][dev15],
                sz[f"{lib_k}_100_0_rep2_bound"][dev15], sz[f"{lib_k}_100_0_rep2_unbound"][dev15],
            )
            obs_1 = empirical_frac_from_2reps_compact(
                sz[f"{lib_k}_100_1_rep1_bound"][dev15], sz[f"{lib_k}_100_1_rep1_unbound"][dev15],
                sz[f"{lib_k}_100_1_rep2_bound"][dev15], sz[f"{lib_k}_100_1_rep2_unbound"][dev15],
            )
            u1516_preds_dev[lib_k] = p_dev_lib
            u1516_obs_dev[lib_k] = np.stack([obs_0, obs_1], axis=1)

            native_loop_dev = (toks_dev_lib[:, 34] == 2) & (toks_dev_lib[:, 36] == 3)
            novel_loop_dev = ~native_loop_dev
            p_iv = p_dev_lib[iv_local_in_dev]
            obs_iv = u1516_obs_dev[lib_k][iv_local_in_dev]
            native_iv = native_loop_dev[iv_local_in_dev]
            novel_iv = novel_loop_dev[iv_local_in_dev]

            s3a[f"{lib_k.upper()}_full_dev_393216_and_inner_val_131072_zeroshot"] = {
                "note": (
                    "Native 35G,37U in U015 overlaps full-dev-trained U004 backgrounds; novel_15_P2loops_368640 is 100% novel sequence space."
                    if lib_k == "u015"
                    else "All 393,216 U016 132-nt dBulge dev sequences are unseen during S2 training."
                ),
                "full_dev_393216_all_pooled": rmse_and_r2(p_dev_lib.ravel(), u1516_obs_dev[lib_k].ravel()),
                "full_dev_novel_15_P2loops_368640_pooled": rmse_and_r2(
                    p_dev_lib[novel_loop_dev].ravel(), u1516_obs_dev[lib_k][novel_loop_dev].ravel()
                ),
                "inner_val_131072_all_pooled": rmse_and_r2(p_iv.ravel(), obs_iv.ravel()),
                "inner_val_native_35G37U_8192_pooled": rmse_and_r2(p_iv[native_iv].ravel(), obs_iv[native_iv].ravel()),
                "inner_val_novel_15_P2loops_122880_pooled": rmse_and_r2(p_iv[novel_iv].ravel(), obs_iv[novel_iv].ravel()),
            }

        # Verify identical (bg15_id, 35, 37) ordering across U015 and U016 before computing I_j(x) on full 393,216 dev & 131,072 val!
        assert np.array_equal(sz["bg15_id"][dev15].reshape(-1, 16)[:, 0], sz["bg15_id"][dev15][::16])
        assert np.array_equal(sz["u015_tokens"][dev15][:, [34, 36]], sz["u016_tokens"][dev15][:, [34, 36]])
        i_pred_dev = native_centered_interaction(u1516_preds_dev["u015"], u1516_preds_dev["u016"])
        i_obs_dev = native_centered_interaction(u1516_obs_dev["u015"], u1516_obs_dev["u016"])
        iv_bg_mask_in_dev = iv_local_in_dev[::16]
        bases = ["A", "C", "G", "U"]
        loop_names_15 = [f"35{bases[a]}_37{bases[b]}" for a in range(4) for b in range(4) if not (a == 2 and b == 3)]
        per_loop_ij = {
            lnm: rmse_and_r2(i_pred_dev[:, j_col], i_obs_dev[:, j_col]) for j_col, lnm in enumerate(loop_names_15)
        }
        # Cross-replicate noise-unbiased Zero-Dose Hidden-State Rank-1 Test (Codex Observable 2; Allman & Rhodes Markov flattening):
        # Fix the first 100 nt of the native-loop background on inner_val; group across available late 112/117 contexts t.
        iv_tok15 = sz["u015_tokens"][dev15][iv_local_in_dev].reshape(-1, 16, 134)
        nat_100 = np.ascontiguousarray(iv_tok15[:, 11, :100])
        v_n100 = nat_100.view(np.dtype((np.void, nat_100.shape[1] * nat_100.dtype.itemsize))).ravel()
        _, early_inv, early_cnts = np.unique(v_n100, return_inverse=True, return_counts=True)

        def _single_rep_frac(b_arr: np.ndarray, u_arr: np.ndarray) -> np.ndarray:
            bf = b_arr.astype(np.float64)
            uf = u_arr.astype(np.float64)
            nf = bf + uf
            return np.where(nf >= 1.0, bf / np.maximum(nf, 1.0), np.nan)

        def _dose_j_rep(d_str: str, rp_str: str) -> np.ndarray:
            p15_r = _single_rep_frac(sz[f"u015_100_{d_str}_rep{rp_str}_bound"][dev15][iv_local_in_dev], sz[f"u015_100_{d_str}_rep{rp_str}_unbound"][dev15][iv_local_in_dev]).reshape(-1, 16)
            p16_r = _single_rep_frac(sz[f"u016_100_{d_str}_rep{rp_str}_bound"][dev15][iv_local_in_dev], sz[f"u016_100_{d_str}_rep{rp_str}_unbound"][dev15][iv_local_in_dev]).reshape(-1, 16)
            non_n = [j for j in range(16) if j != 11]
            dp = p16_r - p15_r
            return dp[:, non_n] - dp[:, [11]]  # [8192, 15]

        J0_r1, J0_r2 = _dose_j_rep("0", "1"), _dose_j_rep("0", "2")
        k_st_iv = int(u1516_kins_dev["u015"]["rho_enter120"].shape[-1])
        rho_iv_0 = u1516_kins_dev["u015"]["rho_enter120"][iv_local_in_dev].reshape(-1, 16, 2, k_st_iv)[:, :, 0, :]
        non_n15 = [j for j in range(16) if j != 11]
        # In K=3 star (states: 0=U, 1=B, 2=M), at z=0 state B has zero occupancy so delta_rho lies strictly along state M (or last state)!
        m_col = rho_iv_0.shape[-1] - 1
        a_dir = rho_iv_0[:, non_n15, m_col] - rho_iv_0[:, [11], m_col]  # [8192, 15]

        multi_early_ids = np.flatnonzero(early_cnts >= 2)
        triple_early_ids = np.flatnonzero(early_cnts >= 3)
        tot_cross_sig = 0.0
        proj_cross_sig = 0.0
        orth_cross_sig = 0.0
        n_eval_late_cols = 0
        for eid in multi_early_ids:
            bg_rows = np.flatnonzero(early_inv == eid)
            for br in bg_rows:
                v1, v2, ad = J0_r1[br], J0_r2[br], a_dir[br]
                ok_v = np.isfinite(v1) & np.isfinite(v2)
                if int(ok_v.sum()) < 4:
                    continue
                v1m, v2m, adm = v1[ok_v], v2[ok_v], ad[ok_v]
                anorm2 = float(np.dot(adm, adm))
                tot_ip = float(np.dot(v1m, v2m))
                if anorm2 > 1e-18:
                    u_hat = adm / math.sqrt(anorm2)
                    p_ip = float(np.dot(v1m, u_hat) * np.dot(v2m, u_hat))
                else:
                    p_ip = 0.0
                tot_cross_sig += tot_ip
                proj_cross_sig += p_ip
                orth_cross_sig += (tot_ip - p_ip)
                n_eval_late_cols += 1

        s3a["U015_U016_native_centered_deletion_by_loop_interaction_Ij"] = {
            "full_dev_368640_contrasts_pooled": rmse_and_r2(i_pred_dev.ravel(), i_obs_dev.ravel()),
            "inner_val_122880_contrasts_pooled": rmse_and_r2(i_pred_dev[iv_bg_mask_in_dev].ravel(), i_obs_dev[iv_bg_mask_in_dev].ravel()),
            "per_loop_15_full_dev_contrasts": per_loop_ij,
            "inner_val_occupancy_gated_epistasis_decomposition": analyze_occupancy_gated_epistasis(
                {k: v[iv_local_in_dev] for k, v in u1516_kins_dev["u015"].items()},
                {k: v[iv_local_in_dev] for k, v in u1516_kins_dev["u016"].items()},
                u1516_obs_dev["u015"][iv_local_in_dev],
                u1516_obs_dev["u016"][iv_local_in_dev],
            ),
            "zero_dose_markov_flattening_rank1_cross_replicate_test": {
                "n_early_100nt_backgrounds_ge2_late_contexts": int(len(multi_early_ids)),
                "n_early_100nt_backgrounds_ge3_late_contexts": int(len(triple_early_ids)),
                "n_evaluated_late_context_vectors": n_eval_late_cols,
                "cross_rep_total_signal_inner_product": tot_cross_sig,
                "cross_rep_1d_model_direction_signal": proj_cross_sig,
                "cross_rep_orthogonal_residual_signal": orth_cross_sig,
                "fraction_systematic_z0_epistasis_along_1d_entering_occupancy": (
                    float(proj_cross_sig / tot_cross_sig) if abs(tot_cross_sig) > 1e-12 else None
                ),
            },
        }

    # Save complete TEC zero-shot sequence-level prediction arrays for immutable S3A freeze (P0-08)!
    tec_pred_npz = RES_DIR / "stage3a_tec_zeroshot_predictions.npz"
    np.savez_compressed(
        tec_pred_npz,
        dev_bg_id=dev_bg_id,
        p_u004_dev_0_1=p_u4_dev.astype(np.float32),
        p_u019_dev_raw=p_u19_raw.astype(np.float32),
        p_u019_dev_cal32=p_u19_cal.astype(np.float32),
        p_u004_3p16mM_dev=p_316_dev.astype(np.float32),
        p_u017_dev48_6dose=p_u17_dev.astype(np.float32),
        p_u018_dev15359=p_u18_dev.astype(np.float32),
        p_u020_dev6144=p_u20_dev.astype(np.float32),
        p_u015_dev393k=u1516_preds_dev["u015"].astype(np.float32),
        p_u016_dev393k=u1516_preds_dev["u016"].astype(np.float32),
    )

    # ------------------------------------------------------------------
    # S3A-2: 100% Sealed External Discovery — Bushhouse, Fu & Lucks 2025
    # ------------------------------------------------------------------
    print("[S3A-2] Evaluating sealed Bushhouse 2025 FACS-seq (h=1.12 Hill) & 276 7-family bulk constructs...", flush=True)
    bulk_meta = json.loads((PROC_DIR / "bushhouse2025_bulk_metadata.json").read_text())["records"]

    with np.load(PROC_DIR / "bushhouse2025_sealed.npz") as bz:
        facs_seqs = [str(s) for s in bz["facs_sequences"]]
        facs_in_bulk = bz["facs_in_bulk_mask"].astype(bool)
        obs_log_ec50 = bz["facs_log_ec50"].astype(np.float64)
        obs_log_fc = bz["facs_log_fc"].astype(np.float64)
        cv_ec50 = bz["facs_cv_ec50"].astype(np.float64)
        cv_fc = bz["facs_cv_fc"].astype(np.float64)

        facs_toks = np.array([[TOK_MAP[ch] for ch in s] for s in facs_seqs], dtype=np.uint8)
        # Actual FACSseq Info dose grid: 0, 0.01, 0.1, 0.32, 1.0 mM (plus 3.16, 10 mM for saturation diagnostic)
        z_facs_assay = np.array([0.0, 0.01, 0.10, 0.32, 1.0], dtype=np.float64)
        p_facs = predict_batched_tokens(
            locked_model,
            facs_toks,
            torch.tensor(z_facs_assay, dtype=torch.float64, device=device),
            torch.zeros(len(z_facs_assay), dtype=torch.bool, device=device),
            device,
            batch_size=256,
            use_bf16_trunk=use_bf16,
        )

        pred_log_ec50 = np.full(len(facs_seqs), np.nan, dtype=np.float64)
        pred_log_fc = np.full(len(facs_seqs), np.nan, dtype=np.float64)
        on_bound = np.zeros(len(facs_seqs), dtype=bool)
        for i in range(len(facs_seqs)):
            fit_i = fit_facs_hill(z_facs_assay, p_facs[i], h=1.12)
            if fit_i is not None:
                pred_log_ec50[i] = fit_i["log_ec50"]
                pred_log_fc[i] = fit_i["log_fc"]
                on_bound[i] = fit_i["on_boundary"]

        id_mask = np.isfinite(pred_log_ec50) & np.isfinite(pred_log_fc)
        hi_conf = (cv_ec50 < 0.15) & (cv_fc < 0.15)
        hi_id = hi_conf & id_mask
        hi_nobulk = hi_id & (~facs_in_bulk)

        # Two-regime Sensitivity (EC50) vs Dynamic Range (FC) manifold comparison (obs vs pred)
        med_ec50_obs = float(np.median(obs_log_ec50[hi_id]))
        tight_m = hi_id & (obs_log_ec50 <= med_ec50_obs)
        weak_m = hi_id & (obs_log_ec50 > med_ec50_obs)

        # Bulk 276 constructs evaluated on their ACTUAL assay dose grids (raw M * 1000 -> mM)!
        bulk_seqs = [str(s) for s in bz["bulk_sequences"]]
        bulk_group_id = bz["bulk_seq_group_id"].astype(np.int64)
        dose_cid = bz["dose_construct_id"].astype(np.int64)
        dose_mM = bz["dose_raw_value"].astype(np.float64) * 1000.0
        dose_mean = np.nanmean(bz["dose_reps_9"].astype(np.float64), axis=1)

        uniq_doses_mM = np.unique(np.concatenate([[0.0], np.round(dose_mM, 9)]))
        dose_to_col = {float(d): idx for idx, d in enumerate(uniq_doses_mM)}

        by_len = defaultdict(list)
        for cid, s in enumerate(bulk_seqs):
            by_len[len(s)].append(cid)

        bulk_pred_grid = np.zeros((len(bulk_seqs), len(uniq_doses_mM)), dtype=np.float64)
        z_grid_t = torch.tensor(uniq_doses_mM, dtype=torch.float64, device=device)
        s_grid_t = torch.zeros(len(uniq_doses_mM), dtype=torch.bool, device=device)
        for _, cids in by_len.items():
            t_arr = np.array([[TOK_MAP[ch] for ch in bulk_seqs[c]] for c in cids], dtype=np.uint8)
            bulk_pred_grid[cids] = predict_batched_tokens(locked_model, t_arr, z_grid_t, s_grid_t, device, batch_size=64, use_bf16_trunk=use_bf16)

        bulk_records = []
        for cid in range(len(bulk_seqs)):
            m_c = dose_cid == cid
            d_c = np.round(dose_mM[m_c], 9)
            if np.unique(d_c).size < 2:
                continue
            fl_c = dose_mean[m_c]
            i_lo = int(np.argmin(d_c))
            i_hi = int(np.argmax(d_c))
            d_lo, d_hi = float(d_c[i_lo]), float(d_c[i_hi])
            o_lo, o_hi = float(fl_c[i_lo]), float(fl_c[i_hi])

            meta_c = bulk_meta[cid]
            # Observed signed response & polarity from authoritative Hill n + Fmax/Fmin when present, else endpoint ratio
            if meta_c["fold_change"] is not None and meta_c["hill_n"] is not None and meta_c["fold_change"] > 0:
                obs_pol = 1 if meta_c["hill_n"] > 0 else -1
                obs_mag = float(math.log(max(meta_c["fold_change"], 1.0)))
                obs_signed = float(obs_pol * obs_mag)
            else:
                obs_signed = float(math.log(max(o_hi, 1e-6) / max(o_lo, 1e-6)))
                obs_pol = 1 if obs_signed >= 0.0 else -1
                obs_mag = abs(obs_signed)

            p_lo = float(np.clip(bulk_pred_grid[cid, dose_to_col[d_lo]], 1e-6, 1.0 - 1e-6))
            p_hi = float(np.clip(bulk_pred_grid[cid, dose_to_col[d_hi]], 1e-6, 1.0 - 1e-6))
            prd_signed = float(math.log(p_hi / p_lo))
            prd_pol = 1 if prd_signed >= 0.0 else -1
            prd_mag = abs(prd_signed)

            bulk_records.append({
                "cid": cid,
                "index": meta_c["index"],
                "ref_num": meta_c["ref_num"],
                "alias": meta_c["alias"],
                "family": meta_c["family"],
                "seq_group_id": int(bulk_group_id[cid]),
                "min_dose_mM": d_lo,
                "max_dose_mM": d_hi,
                "obs_F_low": o_lo,
                "obs_signed_log_response": obs_signed,
                "obs_log_dynamic_range": obs_mag,
                "obs_polarity": obs_pol,
                "obs_ec50_mM": (meta_c["ec50_uM"] / 1000.0) if meta_c["ec50_uM"] is not None else None,
                "pred_p_low": p_lo,
                "pred_p_high": p_hi,
                "pred_signed_log_response": prd_signed,
                "pred_log_dynamic_range": prd_mag,
                "pred_polarity": prd_pol,
            })

    obs_sgn = np.array([r["obs_signed_log_response"] for r in bulk_records])
    prd_sgn = np.array([r["pred_signed_log_response"] for r in bulk_records])
    obs_mag_arr = np.array([r["obs_log_dynamic_range"] for r in bulk_records])
    prd_mag_arr = np.array([r["pred_log_dynamic_range"] for r in bulk_records])
    obs_pol_arr = np.array([r["obs_polarity"] for r in bulk_records])
    prd_pol_arr = np.array([r["pred_polarity"] for r in bulk_records])
    obs_flo_arr = np.array([r["obs_F_low"] for r in bulk_records])
    prd_plo_arr = np.array([r["pred_p_low"] for r in bulk_records])

    on_mask = obs_pol_arr > 0
    off_mask = obs_pol_arr < 0
    tpr_on = float(np.mean(prd_pol_arr[on_mask] > 0)) if np.any(on_mask) else None
    tnr_off = float(np.mean(prd_pol_arr[off_mask] < 0)) if np.any(off_mask) else None
    bal_acc = (0.5 * (tpr_on + tnr_off)) if (tpr_on is not None and tnr_off is not None) else None

    per_family_bulk = {}
    for fam in sorted({r["family"] for r in bulk_records}):
        sub = [r for r in bulk_records if r["family"] == fam]
        os_f = np.array([r["obs_signed_log_response"] for r in sub])
        ps_f = np.array([r["pred_signed_log_response"] for r in sub])
        op_f = np.array([r["obs_polarity"] for r in sub])
        pp_f = np.array([r["pred_polarity"] for r in sub])
        per_family_bulk[fam] = {
            "n_titrated": len(sub),
            "n_distinct_seq_groups": len({r["seq_group_id"] for r in sub}),
            "n_obs_ON": int(np.sum(op_f > 0)),
            "n_obs_OFF": int(np.sum(op_f < 0)),
            "polarity_accuracy": float(np.mean(op_f == pp_f)),
            "signed_response_spearman": float(spearmanr(ps_f, os_f).statistic) if (len(sub) > 2 and np.ptp(ps_f) > 0 and np.ptp(os_f) > 0) else None,
            "mean_obs_signed_log_response": float(np.mean(os_f)),
            "mean_pred_signed_log_response": float(np.mean(ps_f)),
            "sample_records": sub[:8],
        }

    s3a["Bushhouse2025_sealed_external"] = {
        "FACSseq_3289_loops_constrained_Hill1p12": {
            "n_total": len(facs_seqs),
            "n_identifiable_hill_fits": int(id_mask.sum()),
            "n_boundary_ec50": int((id_mask & on_bound).sum()),
            "n_facs_overlapping_bulk": int(facs_in_bulk.sum()),
            "identifiable_log_FC_spearman": float(spearmanr(pred_log_fc[id_mask], obs_log_fc[id_mask]).statistic) if id_mask.sum() > 2 else None,
            "identifiable_log_EC50_spearman": float(spearmanr(pred_log_ec50[id_mask], obs_log_ec50[id_mask]).statistic) if id_mask.sum() > 2 else None,
            "hiconf_identifiable_n": int(hi_id.sum()),
            "hiconf_log_FC_spearman": float(spearmanr(pred_log_fc[hi_id], obs_log_fc[hi_id]).statistic) if hi_id.sum() > 2 else None,
            "hiconf_log_EC50_spearman": float(spearmanr(pred_log_ec50[hi_id], obs_log_ec50[hi_id]).statistic) if hi_id.sum() > 2 else None,
            "hiconf_strictly_excluding_bulk_overlap_n": int(hi_nobulk.sum()),
            "hiconf_excluding_bulk_log_FC_spearman": float(spearmanr(pred_log_fc[hi_nobulk], obs_log_fc[hi_nobulk]).statistic) if hi_nobulk.sum() > 2 else None,
            "hiconf_excluding_bulk_log_EC50_spearman": float(spearmanr(pred_log_ec50[hi_nobulk], obs_log_ec50[hi_nobulk]).statistic) if hi_nobulk.sum() > 2 else None,
            "sensitivity_range_manifold": {
                "obs_ec50_vs_fc_spearman_tight_half": float(spearmanr(obs_log_ec50[tight_m], obs_log_fc[tight_m]).statistic) if tight_m.sum() > 2 else None,
                "obs_ec50_vs_fc_spearman_weak_half": float(spearmanr(obs_log_ec50[weak_m], obs_log_fc[weak_m]).statistic) if weak_m.sum() > 2 else None,
                "pred_ec50_vs_fc_spearman_tight_half": float(spearmanr(pred_log_ec50[tight_m], pred_log_fc[tight_m]).statistic) if tight_m.sum() > 2 else None,
                "pred_ec50_vs_fc_spearman_weak_half": float(spearmanr(pred_log_ec50[weak_m], pred_log_fc[weak_m]).statistic) if weak_m.sum() > 2 else None,
            },
        },
        "Bulk_263_titrated_constructs_7families": {
            "n_titrated": len(bulk_records),
            "n_distinct_seq_groups": len({r["seq_group_id"] for r in bulk_records}),
            "basal_p_low_vs_F_low_spearman": float(spearmanr(prd_plo_arr, obs_flo_arr).statistic),
            "signed_log_response_spearman": float(spearmanr(prd_sgn, obs_sgn).statistic),
            "dynamic_range_magnitude_spearman": float(spearmanr(prd_mag_arr, obs_mag_arr).statistic),
            "polarity_overall_accuracy": float(np.mean(obs_pol_arr == prd_pol_arr)),
            "polarity_ON_sensitivity": tpr_on,
            "polarity_OFF_specificity": tnr_off,
            "polarity_balanced_accuracy": bal_acc,
            "per_family_summary": per_family_bulk,
            "all_titrated_records": bulk_records,
        },
    }

    bh_npz = RES_DIR / "stage3a_bushhouse_predictions.npz"
    np.savez_compressed(
        bh_npz,
        z_facs_assay_mM=z_facs_assay,
        facs_pred_p=p_facs,
        facs_pred_log_fc=pred_log_fc,
        facs_pred_log_ec50=pred_log_ec50,
        facs_identifiable_mask=id_mask,
        facs_obs_log_fc=obs_log_fc,
        facs_obs_log_ec50=obs_log_ec50,
        bulk_dose_grid_mM=uniq_doses_mM,
        bulk_pred_grid=bulk_pred_grid,
    )
    s3a["Locked_Model_Physical_and_LoRA_Anatomy"] = extract_physical_and_lora_anatomy(locked_model)

    # ------------------------------------------------------------------
    # S3A-3: Zero-Label Direct CIF PDB 9BZC & Coordinate-Aligned Strobel 2019 SHAPE-Seq Audit
    # ------------------------------------------------------------------
    print("[S3A-3] Auditing zero-label emergent 3D contacts vs direct CIF PDB 9BZC & 16-accession Strobel 2019 SHAPE-Seq...", flush=True)
    dist_9bzc = load_9bzc_distances(PDB_CIF, WT_RNA_134)
    pdb_eval = evaluate_zero_label_9bzc_for_model(locked_model, dist_9bzc, device, n_perm=10000, use_bf16_trunk=use_bf16)

    with np.load(PROC_DIR / "strobel2019_shapeseq.npz") as stz:
        ext_wt0, rho_wt0_list = None, []
        for acc in (1, 2, 3):
            ex, rh = aligned_shape(stz, acc)
            ext_wt0 = ex
            rho_wt0_list.append(rh)
        rho_wt0 = np.nanmean(np.stack(rho_wt0_list, axis=0), axis=0)

        rho_wt1_list = [aligned_shape(stz, acc)[1] for acc in (4, 5, 6)]
        rho_wt1 = np.nanmean(np.stack(rho_wt1_list, axis=0), axis=0)

        ext_ssiv0, rho_ssiv0_list = None, []
        for acc in (7, 8):
            ex, rh = aligned_shape(stz, acc)
            ext_ssiv0 = ex
            rho_ssiv0_list.append(rh)
        rho_ssiv0 = np.nanmean(np.stack(rho_ssiv0_list, axis=0), axis=0)
        rho_ssiv1 = np.nanmean(np.stack([aligned_shape(stz, acc)[1] for acc in (9, 10)], axis=0), axis=0)

        ext_eq, rho_eq0 = aligned_shape(stz, 11)
        _, rho_eq1 = aligned_shape(stz, 12)
        ext_pk4, rho_pk4_0 = aligned_shape(stz, 13)
        _, rho_pk4_1 = aligned_shape(stz, 14)
        ext_pk5, rho_pk5_0 = aligned_shape(stz, 15)
        _, rho_pk5_1 = aligned_shape(stz, 16)

    def _mean_abs_diff_curve(ext_arr: np.ndarray, r0: np.ndarray, r1: np.ndarray) -> dict[int, float]:
        out_d = {}
        for idx_l, L_k in enumerate(ext_arr.tolist()):
            diff = np.abs(r1[idx_l] - r0[idx_l])
            if np.isfinite(diff).any():
                out_d[int(L_k)] = float(np.nanmean(diff))
        return out_d

    cotrans_wt_diff = _mean_abs_diff_curve(ext_wt0, rho_wt0, rho_wt1)
    ssiv_wt_diff = _mean_abs_diff_curve(ext_ssiv0, rho_ssiv0, rho_ssiv1)
    equil_wt_diff = _mean_abs_diff_curve(ext_eq, rho_eq0, rho_eq1)
    pk4_diff = _mean_abs_diff_curve(ext_pk4, rho_pk4_0, rho_pk4_1)
    pk5_diff = _mean_abs_diff_curve(ext_pk5, rho_pk5_0, rho_pk5_1)

    # Compare model's ligand-dependent state-distribution divergence ||p_traj(1mM) - p_traj(0mM)||_1 across prefix grid!
    p_traj = pdb_eval["arrays"]["wt_p_traj_0mM_1mM"]  # [1, 2, 7, K]
    model_state_l1_div = np.sum(np.abs(p_traj[0, 1] - p_traj[0, 0]), axis=-1)  # [7] at cuts (20,40,60,80,100,120,134)

    matched_cuts, matched_model_div, matched_shape_cotrans, matched_shape_eq = [], [], [], []
    for g_i, ell in enumerate(GRID_134):
        if ell > 130:
            continue
        near = [Lk for Lk in cotrans_wt_diff if abs(Lk - ell) <= 3]
        if near:
            best_L = min(near, key=lambda x: abs(x - ell))
            matched_cuts.append(int(best_L))
            matched_model_div.append(float(model_state_l1_div[g_i]))
            matched_shape_cotrans.append(cotrans_wt_diff[best_L])
            matched_shape_eq.append(equil_wt_diff.get(best_L, float("nan")))

    rho_align_cotrans = (
        float(spearmanr(matched_model_div, matched_shape_cotrans).statistic)
        if len(matched_cuts) >= 4 and np.ptp(matched_model_div) > 1e-12
        else None
    )

    s3a["ZeroLabel_3D_9BZC_and_Strobel_SHAPE_Audit"] = {
        "PDB_9BZC_direct_cif_audit": pdb_eval["metrics"],
        "Strobel2019_16accession_cotrans_vs_equil_audit": {
            "accessions_evaluated": 16,
            "wt_causal_clock_u_trajectory": [float(x) for x in pdb_eval["arrays"]["wt_u_traj"][0].tolist()],
            "wt_model_state_L1_divergence_1mM_vs_0mM": [float(x) for x in model_state_l1_div.tolist()],
            "matched_kelly_extents_le130": matched_cuts,
            "matched_cotrans_WT_mean_abs_delta_rho": matched_shape_cotrans,
            "matched_equil_WT_mean_abs_delta_rho": matched_shape_eq,
            "model_divergence_vs_cotrans_SHAPE_spearman": rho_align_cotrans,
            "ssiv_extended_9length_control_mean_delta_rho": ssiv_wt_diff,
            "terminal_window_125_130_mean_delta_rho": {
                "cotrans_WT_0001_0006": float(np.mean([v for k, v in cotrans_wt_diff.items() if k >= 125])),
                "ssiv_WT_0007_0010": float(np.mean(list(ssiv_wt_diff.values()))),
                "equil_WT_0011_0012": float(np.mean([v for k, v in equil_wt_diff.items() if k >= 125])),
                "cotrans_PK4_mutant_0013_0014": float(np.mean([v for k, v in pk4_diff.items() if k >= 125])),
                "cotrans_PK5_mutant_0015_0016": float(np.mean([v for k, v in pk5_diff.items() if k >= 125])),
            },
        },
    }

    shape_npz = RES_DIR / "stage3a_3d_contact_and_shape_movie.npz"
    np.savez_compressed(
        shape_npz,
        **pdb_eval["arrays"],
        strobel_wt_kelly_extents=ext_wt0,
        strobel_wt_cotrans_0mM=rho_wt0,
        strobel_wt_cotrans_1mM=rho_wt1,
        strobel_wt_equil_0mM=rho_eq0,
        strobel_wt_equil_1mM=rho_eq1,
        strobel_pk4_cotrans_0mM=rho_pk4_0,
        strobel_pk4_cotrans_1mM=rho_pk4_1,
        strobel_pk5_cotrans_0mM=rho_pk5_0,
        strobel_pk5_cotrans_1mM=rho_pk5_1,
    )

    s3a_json_path = RES_DIR / "stage3a_zeroshot_and_3d_audit.json"
    s3a_bytes = json.dumps(s3a, indent=2, allow_nan=False).encode("utf-8")
    with s3a_json_path.open("wb") as f:
        f.write(s3a_bytes)
        f.flush()
        os.fsync(f.fileno())

    committed_paths = [
        CKPT_DIR / "locked_s2_prefix_ctmc.pt",
        CKPT_DIR / "locked_s2_baselines.pt",
        RES_DIR / "stage2_dev_results.json",
        tec_pred_npz,
        bh_npz,
        shape_npz,
        s3a_json_path,
    ]
    manifest_sha = commit_s3a_manifest(committed_paths, manifest_path)
    print(f"[S3A IMMUTABLY COMMITTED] Manifest {manifest_path} SHA-256 = {manifest_sha}", flush=True)
    return s3a, manifest_sha


def run_s3b_supervised_scaling_curve(
    locked_ckpt_cfg: dict,
    device: torch.device,
    shard_only: bool = False,
    shard_budgets: set[int] | None = None,
    shard_arms: set[str] | None = None,
) -> list[dict]:
    """Phase S3B: Genuine Two-Library `U015 + U016` Nested Scaling Law across all 6 budgets up to 524,288 (`P0-07`)."""
    if shard_only:
        manifest_p = RES_DIR / "stage3a_manifest.json"
        manifest_sha = verify_s3a_manifest(manifest_p) if manifest_p.exists() else "SHARD_PRECOMPUTE"
        print(
            f"[S3B-SHARD] Running parallel S3B shard (manifest={manifest_sha[:12]}, budgets={sorted(shard_budgets or [])}, arms={sorted(shard_arms or [])})",
            flush=True,
        )
    else:
        manifest_sha = verify_s3a_manifest(RES_DIR / "stage3a_manifest.json")
        print(f"[S3B] Verified pre-scaling S3A manifest SHA-256 = {manifest_sha}", flush=True)

    u1516_path = PROC_DIR / "tec_u015_u016_dev_sealed.npz"
    if not u1516_path.exists():
        raise FileNotFoundError(f"Mandatory scaling archive missing: {u1516_path}")

    dist_9bzc = load_9bzc_distances(PDB_CIF, WT_RNA_134)

    with np.load(u1516_path) as sz:
        bg_id = sz["bg15_id"].astype(np.int32)
        it_mask = sz["inner_train_mask"].astype(bool)
        iv_mask = sz["inner_val_mask"].astype(bool)
        outer_m = sz["outer_test_mask"].astype(bool)

        # Verify ALL 16 scaling count channels are sealed (-1) on outer_test (Codex 4.4 fix)!
        lib_data = {}
        for lk in ("u015", "u016"):
            b_cols, u_cols = [], []
            for d_s in ("0", "1"):
                for rp in ("1", "2"):
                    b_a = sz[f"{lk}_100_{d_s}_rep{rp}_bound"]
                    u_a = sz[f"{lk}_100_{d_s}_rep{rp}_unbound"]
                    if not (np.all(b_a[outer_m] == -1) and np.all(u_a[outer_m] == -1)):
                        raise RuntimeError(f"Outer seal violated on {lk}")
                    b_cols.append(b_a)
                    u_cols.append(u_a)
            lib_data[lk] = {
                "tokens": sz[f"{lk}_tokens"],
                "bound4": np.stack(b_cols, axis=1).astype(np.int32),
                "unbound4": np.stack(u_cols, axis=1).astype(np.int32),
                "grid": GRID_134 if lk == "u015" else GRID_132,
            }

    # Verify canonical 16-loop contiguous grouping per background ID
    assert np.all(bg_id == np.repeat(np.arange(32768, dtype=np.int32), 16))
    it_bg = np.unique(bg_id[it_mask])
    iv_bg = np.unique(bg_id[iv_mask])
    assert len(it_bg) == 16384 and len(iv_bg) == 8192 and np.intersect1d(it_bg, iv_bg).size == 0

    # Stratified evaluation across ALL 262,144 inner_val sequences (131,072 U015 + 131,072 U016) at final points,
    # and deterministic 1,024-background x 16-loop x 2-lib = 32,768 stratified validation panel across all 6 budgets
    rng_ev = np.random.default_rng(202612)
    eval_bgs_1024 = np.sort(rng_ev.choice(iv_bg, size=1024, replace=False))
    eval_rows_16k = (eval_bgs_1024[:, None] * 16 + np.arange(16)).reshape(-1)  # 16,384 per lib = 32,768 stratified across all 16 loops & both libs!

    val_panel = {}
    for lk in ("u015", "u016"):
        b4 = lib_data[lk]["bound4"][eval_rows_16k]
        u4 = lib_data[lk]["unbound4"][eval_rows_16k]
        val_panel[lk] = {
            "tokens": lib_data[lk]["tokens"][eval_rows_16k],
            "obs": np.stack([
                empirical_frac_from_2reps_compact(b4[:, 0], u4[:, 0], b4[:, 1], u4[:, 1]),
                empirical_frac_from_2reps_compact(b4[:, 2], u4[:, 2], b4[:, 3], u4[:, 3]),
            ], axis=1),
        }

    use_bf16_sc = bool(locked_ckpt_cfg.get("use_bf16_trunk", False))
    lora_rank_sc = max(4, int(locked_ckpt_cfg.get("lora_rank", 4)))
    lora_alpha_sc = float(locked_ckpt_cfg.get("lora_alpha", 8.0))
    k_sc = int(locked_ckpt_cfg["k_states"])
    nst_sc = int(locked_ckpt_cfg.get("n_stages", 2))
    topb_sc = int(locked_ckpt_cfg["top_b"])
    irr_sc = bool(locked_ckpt_cfg.get("irreversible_k2", False))

    z2_s = torch.tensor([0.0, 1.0], dtype=torch.float64, device=device)
    s2_s = torch.tensor([True, True], dtype=torch.bool, device=device)
    rxn_map4 = torch.tensor([0, 0, 1, 1], dtype=torch.long, device=device)

    bg_order = np.random.default_rng(777).permutation(it_bg)
    budgets = [2048, 8192, 24576, 98304, 262144, 524288]
    curve_records = []
    partial_dir = RES_DIR / "s3b_partial"
    partial_dir.mkdir(parents=True, exist_ok=True)

    S3B_RECIPE_VER = "uniform_paired_frozen_lora_v4"
    arch_sig_all = f"K{k_sc}_S{nst_sc}_B{topb_sc}_irr{int(irr_sc)}_r{lora_rank_sc}_bf{int(use_bf16_sc)}_{manifest_sha[:12]}"

    # Build exact FP32 early-prefix cache (`ell in {20, 40, 60, 80}`) strictly from `it_mask` when host RAM permits!
    # Zero outer-test or inner-val tokens touched; zero FP16 quantization; zero persistent GPU VRAM footprint!
    def _avail_host_ram_gib() -> float:
        meminfo = Path("/proc/meminfo")
        if meminfo.exists():
            for line in meminfo.read_text().splitlines():
                if line.startswith("MemAvailable:"):
                    return float(line.split()[1]) / (1024.0 * 1024.0)
        return 0.0

    frozen_early_cache: dict[int, tuple[np.ndarray, torch.Tensor, torch.Tensor]] = {}
    target_budgets = [nb for nb in budgets if (shard_budgets is None or nb in shard_budgets)]
    any_uncached_frozen = (shard_arms is None or ("frozen" in shard_arms)) and any(
        not (partial_dir / f"arm_frozen_budget_{nb}_{S3B_RECIPE_VER}_{arch_sig_all}.json").exists()
        for nb in target_budgets
    )
    avail_ram_gib = _avail_host_ram_gib()
    cached_ells: tuple[int, ...] = ()
    if any_uncached_frozen:
        if avail_ram_gib >= 52.0:
            cached_ells = (20, 40, 60, 80)
        elif avail_ram_gib >= 24.0:
            cached_ells = (20, 40, 60)
        elif avail_ram_gib >= 4.0:
            cached_ells = (20, 40)

    if cached_ells:
        t_fc0 = time.time()
        it_rows_all = np.flatnonzero(it_mask)
        assert np.array_equal(lib_data["u015"]["tokens"][it_rows_all, :80], lib_data["u016"]["tokens"][it_rows_all, :80])
        bb_fc = RibonanzaBackbone(MODEL_DIR, mode="frozen").to(device).eval()
        amp_fc = use_bf16_sc and device.type == "cuda"
        with torch.no_grad():
            for ell_c in cached_ells:
                sub_it = np.ascontiguousarray(lib_data["u015"]["tokens"][it_rows_all, :ell_c])
                v_it = sub_it.view(np.dtype((np.void, sub_it.shape[1] * sub_it.dtype.itemsize))).ravel()
                _, fi_it, inv_it = np.unique(v_it, return_index=True, return_inverse=True)
                u_toks_c = sub_it[fi_it]
                row_to_uid = np.full(len(it_mask), -1, dtype=np.int32)
                row_to_uid[it_rows_all] = inv_it.astype(np.int32)
                ii_c, jj_c = torch.triu_indices(ell_c, ell_c, offset=4, device=device)
                h_chunks, pc_chunks = [], []
                for s_c in range(0, len(u_toks_c), 256):
                    bt_c = torch.tensor(u_toks_c[s_c : min(s_c + 256, len(u_toks_c))], dtype=torch.long, device=device)
                    with torch.autocast(device_type="cuda" if device.type == "cuda" else "cpu", dtype=torch.bfloat16, enabled=amp_fc):
                        h_g, p_g, _ = bb_fc(bt_c)
                    p_sym_g = 0.5 * (p_g.float() + p_g.float().transpose(1, 2))
                    h_chunks.append(h_g.float().cpu())
                    pc_chunks.append(p_sym_g[:, ii_c, jj_c, :].cpu())
                frozen_early_cache[ell_c] = (row_to_uid, torch.cat(h_chunks, dim=0), torch.cat(pc_chunks, dim=0))
        del bb_fc
        torch.cuda.empty_cache()
        print(
            f"  [S3B Frozen Cache] Cached exact FP32 features for prefixes {cached_ells}"
            f" (avail_ram={avail_ram_gib:.1f} GiB) in {time.time()-t_fc0:.1f}s",
            flush=True,
        )

    def _paired_bg_bootstrap_rmse_diff(
        p_f_u15: np.ndarray, p_f_u16: np.ndarray,
        p_l_u15: np.ndarray, p_l_u16: np.ndarray,
        obs_u15: np.ndarray, obs_u16: np.ndarray,
        n_boot: int = 10000,
    ) -> dict:
        n_bgs_ev = obs_u15.shape[0] // 16
        f15 = p_f_u15.reshape(n_bgs_ev, 16, 2)
        f16 = p_f_u16.reshape(n_bgs_ev, 16, 2)
        l15 = p_l_u15.reshape(n_bgs_ev, 16, 2)
        l16 = p_l_u16.reshape(n_bgs_ev, 16, 2)
        y15 = obs_u15.reshape(n_bgs_ev, 16, 2)
        y16 = obs_u16.reshape(n_bgs_ev, 16, 2)

        ok15 = np.isfinite(y15)
        ok16 = np.isfinite(y16)
        cnt_bg = ok15.sum(axis=(1, 2)) + ok16.sum(axis=(1, 2))
        sse_f_bg = np.where(ok15, (f15 - y15) ** 2, 0.0).sum(axis=(1, 2)) + np.where(ok16, (f16 - y16) ** 2, 0.0).sum(axis=(1, 2))
        sse_l_bg = np.where(ok15, (l15 - y15) ** 2, 0.0).sum(axis=(1, 2)) + np.where(ok16, (l16 - y16) ** 2, 0.0).sum(axis=(1, 2))

        tot_c = float(cnt_bg.sum())
        pt_f = 100.0 * math.sqrt(float(sse_f_bg.sum()) / tot_c)
        pt_l = 100.0 * math.sqrt(float(sse_l_bg.sum()) / tot_c)

        rng_b = np.random.default_rng(202605)
        draws = rng_b.integers(0, n_bgs_ev, size=(n_boot, n_bgs_ev), dtype=np.int32)
        c_d = cnt_bg[draws].sum(axis=1)
        rf_d = 100.0 * np.sqrt(sse_f_bg[draws].sum(axis=1) / c_d)
        rl_d = 100.0 * np.sqrt(sse_l_bg[draws].sum(axis=1) / c_d)
        diff_d = rf_d - rl_d
        return {
            "delta_peft_rmse_pp": float(pt_f - pt_l),
            "ci95_lo_pp": float(np.percentile(diff_d, 2.5)),
            "ci95_hi_pp": float(np.percentile(diff_d, 97.5)),
        }

    def _forward_pooled_mixed_batch(m_cur: PrefixCTMCModel, lib_np: np.ndarray, arch_np: np.ndarray, is_frozen_trunk: bool) -> dict[str, torch.Tensor]:
        bsz = len(lib_np)
        tok120_np = np.empty((bsz, 120), dtype=np.int64)
        m0 = lib_np == 0
        m1 = ~m0
        if np.any(m0):
            tok120_np[m0] = lib_data["u015"]["tokens"][arch_np[m0], :120]
        if np.any(m1):
            tok120_np[m1] = lib_data["u016"]["tokens"][arch_np[m1], :120]
        tok120_gpu = torch.tensor(tok120_np, dtype=torch.long, device=device)

        amp_on = use_bf16_sc and device.type == "cuda"
        transient_rates = []
        clock_vels = []

        for ell in (20, 40, 60, 80, 100, 120):
            if is_frozen_trunk and ell in frozen_early_cache:
                row_to_uid_c, h_cpu_c, pc_cpu_c = frozen_early_cache[ell]
                uids_b = row_to_uid_c[arch_np]
                assert np.all(uids_b >= 0), f"Unindexed row in frozen_early_cache at ell={ell}"
                u_uids, inv_u = np.unique(uids_b, return_inverse=True)
                u_uids_t = torch.from_numpy(u_uids.astype(np.int64))
                inv_t = torch.tensor(inv_u, dtype=torch.long, device=device)
                hg = h_cpu_c[u_uids_t].to(device, non_blocking=True)
                pg = pc_cpu_c[u_uids_t].to(device, non_blocking=True)
            else:
                if ell < 120:
                    sub = np.ascontiguousarray(tok120_np[:, :ell])
                    v = sub.view(np.dtype((np.void, sub.shape[1] * sub.dtype.itemsize))).ravel()
                    _, fi, inv = np.unique(v, return_index=True, return_inverse=True)
                    fi_t = torch.tensor(fi, dtype=torch.long, device=device)
                    inv_t = torch.tensor(inv, dtype=torch.long, device=device)
                    sub_toks = tok120_gpu[fi_t, :ell]
                else:
                    inv_t = None
                    sub_toks = tok120_gpu

                if is_frozen_trunk:
                    with torch.no_grad():
                        with torch.autocast(device_type="cuda" if device.type == "cuda" else "cpu", dtype=torch.bfloat16, enabled=amp_on):
                            hg, pg, _ = m_cur.backbone(sub_toks)
                else:
                    with torch.autocast(device_type="cuda" if device.type == "cuda" else "cpu", dtype=torch.bfloat16, enabled=amp_on):
                        hg, pg, _ = m_cur.backbone(sub_toks)

            scg = m_cur.decoder.score_unique_prefix_bucket(hg, pg, is_terminal=False)
            vel = scg["clock_vel"][inv_t] if inv_t is not None else scg["clock_vel"]
            tr = scg["transient_log_rates"][inv_t] if inv_t is not None else scg["transient_log_rates"]
            clock_vels.append(vel)
            transient_rates.append(tr)

        term_parts = []
        row_parts = []
        for lk_id, lk_nm in ((0, "u015"), (1, "u016")):
            ix_np = np.flatnonzero(lib_np == lk_id)
            if ix_np.size == 0:
                continue
            sub_term_toks = torch.tensor(
                np.ascontiguousarray(lib_data[lk_nm]["tokens"][arch_np[ix_np]]),
                dtype=torch.long,
                device=device,
            )
            if is_frozen_trunk:
                with torch.no_grad():
                    with torch.autocast(device_type="cuda" if device.type == "cuda" else "cpu", dtype=torch.bfloat16, enabled=amp_on):
                        ht, pt, _ = m_cur.backbone(sub_term_toks)
            else:
                with torch.autocast(device_type="cuda" if device.type == "cuda" else "cpu", dtype=torch.bfloat16, enabled=amp_on):
                    ht, pt, _ = m_cur.backbone(sub_term_toks)
            sct = m_cur.decoder.score_unique_prefix_bucket(ht, pt, is_terminal=True)
            term_parts.append(sct["terminal_log_ratios"])
            row_parts.append(torch.tensor(ix_np, dtype=torch.long, device=device))

        restore = torch.argsort(torch.cat(row_parts, dim=0))
        terminal_lr = torch.cat(term_parts, dim=0)[restore]

        d_last = torch.tensor(np.where(m0, 0.70, 0.60), dtype=torch.float64, device=device)
        assert d_last.shape == (bsz,)
        dwells: list[torch.Tensor | float] = [1.0, 1.0, 1.0, 1.0, 1.0, d_last]
        return m_cur.decoder.propagate_kinetics_fp64(
            transient_log_rates=transient_rates,
            clock_vels=clock_vels,
            dwells=dwells,
            terminal_log_ratios=terminal_lr,
            z_ligand_mM=z2_s,
            is_slow_ntp=s2_s,
        )

    def _valid_s3b_cache_rec(rc: dict, expected_nb: int) -> bool:
        if rc.get("recipe_version") != S3B_RECIPE_VER or rc.get("s3a_manifest_sha256") != manifest_sha:
            return False
        if rc.get("n_train_sequences_u015_plus_u016") != expected_nb or rc.get("actual_distinct_sequences_exposed") != expected_nb:
            return False
        if "zero_label_9bzc_topB_evaluable_denominator" not in rc or "frozen_matched_control" not in rc:
            return False
        if not (partial_dir / f"budget_{expected_nb}_{S3B_RECIPE_VER}_lora_{arch_sig_all}_panel32k_preds.npz").exists():
            return False
        if not (partial_dir / f"budget_{expected_nb}_{S3B_RECIPE_VER}_frozen_{arch_sig_all}_panel32k_preds.npz").exists():
            return False
        v_rmse = rc.get("combined_u015_u016_val_32kpanel_rmse_pp")
        if v_rmse is None or not math.isfinite(float(v_rmse)):
            return False
        if expected_nb == budgets[-1]:
            f262 = rc.get("full_262144_inner_val_evaluation")
            f262_frz = rc.get("frozen_matched_control", {}).get("full_262144_inner_val_evaluation")
            if not isinstance(f262, dict) or not isinstance(f262_frz, dict):
                return False
            for d_chk in (f262, f262_frz):
                for rk in ("u015_all131072", "u016_all131072", "combined_all262144", "deletion_by_loop_Ij_122880"):
                    sm = d_chk.get(rk)
                    if not isinstance(sm, dict) or int(sm.get("n", 0)) <= 0 or sm.get("rmse_pp") is None or not math.isfinite(float(sm["rmse_pp"])):
                        return False
        return True

    for n_b in budgets:
        if shard_budgets is not None and n_b not in shard_budgets:
            continue
        part_json = partial_dir / f"budget_{n_b}_{S3B_RECIPE_VER}_{manifest_sha}.json"
        if not shard_only and part_json.exists():
            rec_cached = json.loads(part_json.read_text())
            if _valid_s3b_cache_rec(rec_cached, n_b):
                curve_records.append(rec_cached)
                print(f"  [S3B Resume] Verified & loaded cached paired scaling record for budget={n_b}", flush=True)
                continue
            print(f"  [S3B Resume] Incompatible cached scaling record for budget={n_b}; recomputing...", flush=True)

        assert n_b % 32 == 0
        selected_bg = np.asarray(bg_order[: n_b // 32], dtype=np.int64)
        assert len(selected_bg) % 64 == 0
        steps_per_epoch = n_b // 64
        if n_b == 2048:
            n_epochs = 16
        elif n_b == 8192:
            n_epochs = 5
        elif n_b == 24576:
            n_epochs = 3
        else:
            n_epochs = 1
        total_steps = n_epochs * steps_per_epoch

        # Shared canonical uniform random permutations without replacement across pooled U015 U U016!
        epoch_perms = [
            np.random.default_rng([2026, n_b, ep]).permutation(n_b)
            for ep in range(n_epochs)
        ]

        # Explicit reference initial decoder weights cloned identically into BOTH Frozen and LoRA arms!
        torch.manual_seed(2026)
        ref_dec = PrefixCTMCModel(
            MODEL_DIR, backbone_mode="frozen", lora_rank=lora_rank_sc, lora_alpha=lora_alpha_sc,
            k_states=k_sc, n_stages=nst_sc, top_b=topb_sc, irreversible_k2=irr_sc, load_pretrained=False,
        ).decoder
        ref_dec_sd = {k: v.detach().cpu().clone() for k, v in ref_dec.state_dict().items()}
        del ref_dec

        arm_results = {}
        arm_panel_preds = {}
        arm_full262_preds = {}

        for arm_mode in ("frozen", "lora"):
            if shard_arms is not None and arm_mode not in shard_arms:
                continue
            arch_sig = arch_sig_all
            arm_json_p = partial_dir / f"arm_{arm_mode}_budget_{n_b}_{S3B_RECIPE_VER}_{arch_sig}.json"
            arm_npz_p = partial_dir / f"budget_{n_b}_{S3B_RECIPE_VER}_{arm_mode}_{arch_sig}_panel32k_preds.npz"
            arm_full_npz_p = partial_dir / f"budget_{n_b}_{S3B_RECIPE_VER}_{arm_mode}_{arch_sig}_full262k_preds.npz"
            step_ckpt_p = partial_dir / f"inprog_{arm_mode}_budget_{n_b}_{S3B_RECIPE_VER}_{arch_sig}.pt"

            if arm_json_p.exists() and arm_npz_p.exists() and (n_b != budgets[-1] or arm_full_npz_p.exists()):
                arm_results[arm_mode] = json.loads(arm_json_p.read_text())
                z_p = np.load(arm_npz_p)
                arm_panel_preds[arm_mode] = (z_p["u015_pred_panel"].astype(np.float64), z_p["u016_pred_panel"].astype(np.float64))
                if n_b == budgets[-1]:
                    zf_p = np.load(arm_full_npz_p)
                    arm_full262_preds[arm_mode] = (zf_p["u015_pred_full"].astype(np.float64), zf_p["u016_pred_full"].astype(np.float64))
                print(f"    [S3B Arm Resume] Loaded cached arm={arm_mode} for budget={n_b}", flush=True)
                continue

            t_arm0 = time.time()
            torch.manual_seed(2026)
            np.random.seed(2026)
            m_sc = PrefixCTMCModel(
                MODEL_DIR,
                backbone_mode=arm_mode,
                lora_rank=lora_rank_sc,
                lora_alpha=lora_alpha_sc,
                k_states=k_sc,
                n_stages=nst_sc,
                top_b=topb_sc,
                irreversible_k2=irr_sc,
            ).to(device)
            m_sc.decoder.load_state_dict({k: v.to(device) for k, v in ref_dec_sd.items()}, strict=True)
            # Fix single-clock scale gauge on slow-only S3B data (gamma_100 = 2.5 fixed; Codex R2 Sec 8.1)!
            m_sc.decoder.log_gamma_100.requires_grad_(False)
            m_sc.train()

            # Library-specific dispersions [2] and symmetric replicate offsets [2, 2] (Codex R2 Sec 3.2)!
            lphi = nn.Parameter(torch.full((2,), 4.5, dtype=torch.float64, device=device))
            roff = nn.Parameter(torch.zeros((2, 2), dtype=torch.float64, device=device))

            w_d = max(1, math.ceil(0.05 * total_steps))
            w_l = max(1, math.ceil(0.10 * total_steps))

            def _c_tail(t_1b: int) -> float:
                prog = min(1.0, max(0, t_1b - w_l) / float(max(1, total_steps - w_l)))
                return 0.1 + 0.45 * (1.0 + math.cos(math.pi * prog))

            def _dec_lam(k_z: int) -> float:
                t = min(k_z + 1, total_steps)
                return min(1.0, t / float(w_d)) * _c_tail(t)

            def _lora_lam(k_z: int) -> float:
                t = min(k_z + 1, total_steps)
                return min(1.0, t / float(w_l)) * _c_tail(t)

            dc_core = [p for p in m_sc.decoder.parameters() if p.requires_grad]
            obs_ps = [lphi, roff]
            p_groups = [
                {"params": dc_core, "lr": 1.2e-3, "weight_decay": 1.0e-4},
                {"params": obs_ps, "lr": 1.2e-3, "weight_decay": 0.0},
            ]
            l_lams = [_dec_lam, _dec_lam]
            all_p: list[nn.Parameter] = dc_core + obs_ps

            if arm_mode == "lora":
                lb_p = [p for n, p in m_sc.backbone.named_parameters() if p.requires_grad and n.endswith("lora_B")]
                la_p = [p for n, p in m_sc.backbone.named_parameters() if p.requires_grad and n.endswith("lora_A")]
                assert len(lb_p) == 102 and len(la_p) == 102
                p_groups.insert(0, {"params": la_p, "lr": 5.0e-5, "weight_decay": 0.0})
                l_lams.insert(0, _lora_lam)
                p_groups.insert(0, {"params": lb_p, "lr": 2.0e-4, "weight_decay": 0.0})
                l_lams.insert(0, _lora_lam)
                all_p = lb_p + la_p + all_p

            opt = torch.optim.AdamW(p_groups)
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=l_lams)

            exposed_u15: set[int] = set()
            exposed_u16: set[int] = set()
            step_loss_trace: list[list[float]] = []
            step_done = 0
            resume_target_step = 0
            is_frz = arm_mode == "frozen"

            if step_ckpt_p.exists():
                st_ck = torch.load(step_ckpt_p, map_location="cpu", weights_only=False)
                m_sc.load_state_dict({k: v.to(device) for k, v in st_ck["model_state"].items()}, strict=True)
                m_sc.decoder.log_gamma_100.requires_grad_(False)
                m_sc.train()
                with torch.no_grad():
                    lphi.copy_(st_ck["lphi"].to(device=device, dtype=torch.float64))
                    roff.copy_(st_ck["roff"].to(device=device, dtype=torch.float64))
                opt.load_state_dict(st_ck["opt_state"])
                sched.load_state_dict(st_ck["sched_state"])
                resume_target_step = int(st_ck["step_done"])
                step_loss_trace = list(st_ck.get("step_loss_trace", []))
                print(
                    f"    [S3B Step Resume] Resuming arm={arm_mode} budget={n_b} from step {resume_target_step}/{total_steps}",
                    flush=True,
                )

            for ep in range(n_epochs):
                perm_q = epoch_perms[ep]
                for s_q in range(0, n_b, 64):
                    q_b = perm_q[s_q : s_q + 64]
                    ibg_b = q_b // 32
                    lib_b = (q_b // 16) % 2
                    loop_b = q_b % 16
                    arch_b = selected_bg[ibg_b] * 16 + loop_b

                    m0_b = lib_b == 0
                    if np.any(m0_b):
                        exposed_u15.update(arch_b[m0_b].tolist())
                    if np.any(~m0_b):
                        exposed_u16.update(arch_b[~m0_b].tolist())

                    if step_done < resume_target_step:
                        step_done += 1
                        continue

                    b4_np = np.empty((len(q_b), 4), dtype=np.int32)
                    u4_np = np.empty((len(q_b), 4), dtype=np.int32)
                    if np.any(m0_b):
                        b4_np[m0_b] = lib_data["u015"]["bound4"][arch_b[m0_b]]
                        u4_np[m0_b] = lib_data["u015"]["unbound4"][arch_b[m0_b]]
                    if np.any(~m0_b):
                        b4_np[~m0_b] = lib_data["u016"]["bound4"][arch_b[~m0_b]]
                        u4_np[~m0_b] = lib_data["u016"]["unbound4"][arch_b[~m0_b]]

                    bb_t = torch.tensor(b4_np, dtype=torch.int32, device=device)
                    bu_t = torch.tensor(u4_np, dtype=torch.int32, device=device)
                    lib_t = torch.tensor(lib_b, dtype=torch.long, device=device)

                    opt.zero_grad(set_to_none=True)
                    kin_out = _forward_pooled_mixed_batch(m_sc, lib_b, arch_b, is_frozen_trunk=is_frz)
                    r_b = roff[lib_t]
                    off4 = torch.stack([r_b[:, 0], -r_b[:, 0], r_b[:, 1], -r_b[:, 1]], dim=1)
                    lphi_b = lphi[lib_t, None]
                    loss, _ = beta_binomial_nll_fp64(bb_t, bu_t, kin_out["p_rt"][:, rxn_map4], lphi_b, off4)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(all_p, 2.0, error_if_nonfinite=True)
                    opt.step()
                    sched.step()
                    step_done += 1
                    if step_done == 1 or step_done % 64 == 0 or step_done == total_steps:
                        step_loss_trace.append([int(step_done), round(float(loss.item()), 6)])
                    if step_done % 512 == 0 or step_done == total_steps:
                        print(
                            f"    [S3B arm={arm_mode} budget={n_b}] step {step_done}/{total_steps}"
                            f" | loss={float(loss.item()):.4f} | elapsed={time.time()-t_arm0:.1f}s",
                            flush=True,
                        )
                    if step_done % 1024 == 0 and step_done < total_steps:
                        tmp_st = step_ckpt_p.with_suffix(".tmp.pt")
                        torch.save(
                            {
                                "step_done": step_done,
                                "step_loss_trace": step_loss_trace,
                                "model_state": {k: v.detach().cpu() for k, v in m_sc.state_dict().items()},
                                "lphi": lphi.detach().cpu(),
                                "roff": roff.detach().cpu(),
                                "opt_state": opt.state_dict(),
                                "sched_state": sched.state_dict(),
                            },
                            tmp_st,
                        )
                        tmp_st.replace(step_ckpt_p)

            actual_exposed = len(exposed_u15) + len(exposed_u16)
            assert actual_exposed == n_b, f"Distinct sequence exposure {actual_exposed} != budget {n_b}"

            full_262k_eval = None
            if n_b == budgets[-1]:
                iv_rows = np.flatnonzero(iv_mask)
                kin15_full, kin16_full = predict_paired_u015_u016_tokens(
                    m_sc,
                    lib_data["u015"]["tokens"][iv_rows],
                    lib_data["u016"]["tokens"][iv_rows],
                    z2_s,
                    s2_s,
                    device,
                    use_bf16_trunk=use_bf16_sc,
                    return_kinetics=True,
                )
                assert isinstance(kin15_full, dict) and isinstance(kin16_full, dict)
                p15_full = kin15_full["p_rt"]
                p16_full = kin16_full["p_rt"]
                # Extract 32k panel directly from full 262,144 inner_val predictions (eliminates 65,536 redundant rows!)
                iv_row_to_pos = np.full(len(iv_mask), -1, dtype=np.int32)
                iv_row_to_pos[iv_rows] = np.arange(len(iv_rows), dtype=np.int32)
                panel_pos = iv_row_to_pos[eval_rows_16k]
                assert np.all(panel_pos >= 0)
                kin15_pan = {k: v[panel_pos] for k, v in kin15_full.items()}
                kin16_pan = {k: v[panel_pos] for k, v in kin16_full.items()}
                p15 = kin15_pan["p_rt"]
                p16 = kin16_pan["p_rt"]
                obs15_full = np.stack([
                    empirical_frac_from_2reps_compact(
                        lib_data["u015"]["bound4"][iv_rows, 0], lib_data["u015"]["unbound4"][iv_rows, 0],
                        lib_data["u015"]["bound4"][iv_rows, 1], lib_data["u015"]["unbound4"][iv_rows, 1],
                    ),
                    empirical_frac_from_2reps_compact(
                        lib_data["u015"]["bound4"][iv_rows, 2], lib_data["u015"]["unbound4"][iv_rows, 2],
                        lib_data["u015"]["bound4"][iv_rows, 3], lib_data["u015"]["unbound4"][iv_rows, 3],
                    ),
                ], axis=1)
                obs16_full = np.stack([
                    empirical_frac_from_2reps_compact(
                        lib_data["u016"]["bound4"][iv_rows, 0], lib_data["u016"]["unbound4"][iv_rows, 0],
                        lib_data["u016"]["bound4"][iv_rows, 1], lib_data["u016"]["unbound4"][iv_rows, 1],
                    ),
                    empirical_frac_from_2reps_compact(
                        lib_data["u016"]["bound4"][iv_rows, 2], lib_data["u016"]["unbound4"][iv_rows, 2],
                        lib_data["u016"]["bound4"][iv_rows, 3], lib_data["u016"]["unbound4"][iv_rows, 3],
                    ),
                ], axis=1)
                full_262k_eval = {
                    "u015_all131072": rmse_and_r2(p15_full.ravel(), obs15_full.ravel()),
                    "u016_all131072": rmse_and_r2(p16_full.ravel(), obs16_full.ravel()),
                    "combined_all262144": rmse_and_r2(
                        np.concatenate([p15_full.ravel(), p16_full.ravel()]),
                        np.concatenate([obs15_full.ravel(), obs16_full.ravel()]),
                    ),
                    "deletion_by_loop_Ij_122880": rmse_and_r2(
                        native_centered_interaction(p15_full, p16_full).ravel(),
                        native_centered_interaction(obs15_full, obs16_full).ravel(),
                    ),
                    "occupancy_gated_epistasis_122880": analyze_occupancy_gated_epistasis(
                        kin15_full, kin16_full, obs15_full, obs16_full
                    ),
                }
                np.savez_compressed(
                    arm_full_npz_p,
                    u015_pred_full=p15_full.astype(np.float64),
                    u016_pred_full=p16_full.astype(np.float64),
                )
                arm_full262_preds[arm_mode] = (p15_full, p16_full)
            else:
                kin15_pan, kin16_pan = predict_paired_u015_u016_tokens(
                    m_sc,
                    val_panel["u015"]["tokens"],
                    val_panel["u016"]["tokens"],
                    z2_s,
                    s2_s,
                    device,
                    use_bf16_trunk=use_bf16_sc,
                    return_kinetics=True,
                )
                assert isinstance(kin15_pan, dict) and isinstance(kin16_pan, dict)
                p15 = kin15_pan["p_rt"]
                p16 = kin16_pan["p_rt"]

            occ_ep_32k = analyze_occupancy_gated_epistasis(
                kin15_pan, kin16_pan, val_panel["u015"]["obs"], val_panel["u016"]["obs"]
            )

            ev15 = rmse_and_r2(p15.ravel(), val_panel["u015"]["obs"].ravel())
            ev16 = rmse_and_r2(p16.ravel(), val_panel["u016"]["obs"].ravel())
            ev_both = rmse_and_r2(
                np.concatenate([p15.ravel(), p16.ravel()]),
                np.concatenate([val_panel["u015"]["obs"].ravel(), val_panel["u016"]["obs"].ravel()]),
            )
            ij_sc = rmse_and_r2(
                native_centered_interaction(p15, p16).ravel(),
                native_centered_interaction(val_panel["u015"]["obs"], val_panel["u016"]["obs"]).ravel(),
            )
            pdb_b = evaluate_zero_label_9bzc_for_model(m_sc, dist_9bzc, device, n_perm=10000, use_bf16_trunk=use_bf16_sc)["metrics"]
            tsal_b = pdb_b["terminal_salience_metrics"]
            cur_ret_b = pdb_b["current_backbone_pairnorm_retention"]

            arm_rec = {
                "backbone_mode": arm_mode,
                "fixed_gamma_100_convention": 2.5,
                "actual_distinct_sequences_exposed": actual_exposed,
                "u015_val_32kpanel_rmse_pp": ev15["rmse_pp"],
                "u016_val_32kpanel_rmse_pp": ev16["rmse_pp"],
                "combined_u015_u016_val_32kpanel_rmse_pp": ev_both["rmse_pp"],
                "combined_u015_u016_val_32kpanel_r2": ev_both["r2"],
                "deletion_by_loop_interaction_Ij_32kpanel_rmse_pp": ij_sc["rmse_pp"],
                "deletion_by_loop_interaction_Ij_32kpanel_r2": ij_sc["r2"],
                "full_262144_inner_val_evaluation": full_262k_eval,
                "zero_label_9bzc_3p5A_auroc": tsal_b["auroc_3p5A"] if tsal_b is not None else None,
                "zero_label_9bzc_3p5A_auprc": tsal_b["auprc_3p5A"] if tsal_b is not None else None,
                "encoder_pairnorm_9bzc_3p5A_auroc": cur_ret_b["auroc_3p5A"],
                "encoder_pairnorm_9bzc_3p5A_auprc": cur_ret_b["auprc_3p5A"],
                "encoder_9bzc_linear_cka_vs_pretrained": cur_ret_b["linear_cka_vs_pretrained_2871x64"],
                "occupancy_gated_epistasis_32kpanel": occ_ep_32k,
                "zero_label_9bzc_topB_hits_3p5A": tsal_b["topB_hits_3p5A"] if tsal_b is not None else None,
                "zero_label_9bzc_topB_evaluable_denominator": tsal_b["n_actual_selected_topB_in_evaluable_9bzc_lr"] if tsal_b is not None else None,
                "zero_label_9bzc_topB_null_expected_3p5A": tsal_b["topB_sep_matched_null_expected_3p5A"] if tsal_b is not None else None,
                "zero_label_9bzc_topB_enrichment_fold_3p5A": tsal_b["topB_enrichment_fold_3p5A"] if tsal_b is not None else None,
                "zero_label_9bzc_clamp_ranks": pdb_b["key_tertiary_clamp_and_pk_salience_ranks_of_2871"],
                "fitted_betabinom_phi_u015_u016": [
                    float(math.exp(max(min(float(x), math.log(1e6)), 0.0))) for x in lphi.detach().cpu().tolist()
                ],
                "step_loss_trace": step_loss_trace,
                "learned_physical_and_lora_anatomy": extract_physical_and_lora_anatomy(m_sc),
                "wall_sec": round(time.time() - t_arm0, 1),
            }
            np.savez_compressed(
                arm_npz_p,
                eval_bgs_1024=eval_bgs_1024.astype(np.int32),
                u015_obs_panel=val_panel["u015"]["obs"].astype(np.float64),
                u016_obs_panel=val_panel["u016"]["obs"].astype(np.float64),
                u015_pred_panel=p15.astype(np.float64),
                u016_pred_panel=p16.astype(np.float64),
            )
            tmp_arm_j = arm_json_p.with_suffix(".tmp.json")
            tmp_arm_j.write_text(json.dumps(arm_rec, indent=2, allow_nan=False))
            tmp_arm_j.replace(arm_json_p)
            if step_ckpt_p.exists():
                step_ckpt_p.unlink()
            arm_results[arm_mode] = arm_rec
            arm_panel_preds[arm_mode] = (p15, p16)
            del m_sc, opt
            torch.cuda.empty_cache()

        if shard_only:
            print(f"  [S3B-SHARD DONE] Completed requested arms for budget={n_b}", flush=True)
            continue

        frz_r = arm_results["frozen"]
        lor_r = arm_results["lora"]
        pf15, pf16 = arm_panel_preds["frozen"]
        pl15, pl16 = arm_panel_preds["lora"]
        paired_ci_32k = _paired_bg_bootstrap_rmse_diff(
            pf15, pf16, pl15, pl16, val_panel["u015"]["obs"], val_panel["u016"]["obs"]
        )
        ij_f_32k = native_centered_interaction(pf15, pf16)
        ij_l_32k = native_centered_interaction(pl15, pl16)
        ij_y_32k = native_centered_interaction(val_panel["u015"]["obs"], val_panel["u016"]["obs"])
        ok_ij32 = np.isfinite(ij_y_32k)
        c_ij_bg = np.maximum(1, ok_ij32.sum(axis=1))
        sse_ij_f = np.where(ok_ij32, (ij_f_32k - ij_y_32k) ** 2, 0.0).sum(axis=1)
        sse_ij_l = np.where(ok_ij32, (ij_l_32k - ij_y_32k) ** 2, 0.0).sum(axis=1)
        rng_ij = np.random.default_rng(202607)
        dr_ij = rng_ij.integers(0, ij_y_32k.shape[0], size=(10000, ij_y_32k.shape[0]), dtype=np.int32)
        cd_ij = c_ij_bg[dr_ij].sum(axis=1)
        diff_ij_d = 100.0 * (np.sqrt(sse_ij_f[dr_ij].sum(axis=1) / cd_ij) - np.sqrt(sse_ij_l[dr_ij].sum(axis=1) / cd_ij))
        paired_ci_ij_32k = {
            "delta_peft_Ij_rmse_pp": float(frz_r["deletion_by_loop_interaction_Ij_32kpanel_rmse_pp"] - lor_r["deletion_by_loop_interaction_Ij_32kpanel_rmse_pp"]),
            "delta_peft_Ij_ci95_lo_pp": float(np.percentile(diff_ij_d, 2.5)),
            "delta_peft_Ij_ci95_hi_pp": float(np.percentile(diff_ij_d, 97.5)),
        }

        rec = {
            "recipe_version": S3B_RECIPE_VER,
            "s3a_manifest_sha256": manifest_sha,
            "n_train_sequences_u015_plus_u016": n_b,
            "actual_distinct_sequences_exposed": lor_r["actual_distinct_sequences_exposed"],
            "n_epochs": n_epochs,
            "optimizer_steps": total_steps,
            "seed": 2026,
            "fixed_gamma_100_convention": 2.5,
            **{k: v for k, v in lor_r.items() if k not in ("backbone_mode", "fixed_gamma_100_convention", "actual_distinct_sequences_exposed", "wall_sec")},
            "lora_wall_sec": lor_r["wall_sec"],
            "frozen_wall_sec": frz_r["wall_sec"],
            "wall_sec": round(lor_r["wall_sec"] + frz_r["wall_sec"], 1),
            "frozen_matched_control": frz_r,
            "paired_peft_crossover_32kpanel": {**paired_ci_32k, **paired_ci_ij_32k},
        }
        curve_records.append(rec)
        tmp_part = part_json.with_suffix(".tmp.json")
        tmp_part.write_text(json.dumps(rec, indent=2, allow_nan=False))
        tmp_part.replace(part_json)
        print("  [S3B paired scaling]", json.dumps(rec, allow_nan=False), flush=True)

    frozen_early_cache.clear()
    return curve_records


def run_matched_16k_scratch_vs_lora_diagnostic(device: torch.device, use_bf16_trunk: bool = False) -> None:
    """Zero-training-cost matched 16,384-trained Scratch vs Pretrained LoRA transfer & 3D structural falsification audit.

    Writes strictly to `results/stage3a_matched_16k_scratch_vs_lora_diagnostic.json` AFTER `stage3a_manifest.json`
    is immutably committed, leaving all official manifest-hashed artifacts untouched.
    """
    out_diag_p = RES_DIR / "stage3a_matched_16k_scratch_vs_lora_diagnostic.json"
    arm_dir = CKPT_DIR / "s2_arm_cache"
    arm_specs = [
        (
            "F_RandomInit_Scratch_16k",
            arm_dir / "F_RandomInit_Scratch_v4nat_iid_mrandom_init_r4_a8.0_ep6_sh6_bf0_lp0_dw0.00_c0_e0_K3_irr0_B8_sd2026_inner_train_idx.pt",
            "random_init",
            4,
        ),
        (
            "F1_LoRA4_NoDistill_16k",
            arm_dir / "F1_LoRA4_NoDistill_v4nat_iid_mlora_r4_a8.0_ep4_sh4_bf0_lp1_dw0.00_c0_e0_K3_irr0_B8_sd2026_inner_train_idx.pt",
            "lora",
            4,
        ),
        (
            "F3_LoRA8_Distill_16k",
            arm_dir / "F3_LoRA8_Distill_v4nat_iid_mlora_r8_a8.0_ep4_sh4_bf0_lp1_dw0.10_c0_e0_K3_irr0_B8_sd2026_inner_train_idx.pt",
            "lora",
            8,
        ),
        (
            "A1_LoRA4_Distill_Plus_Chen466_16k",
            arm_dir / "A1_LoRA_Distill_Plus_Chen466_v4nat_iid_mlora_r4_a8.0_ep4_sh4_bf0_lp1_dw0.10_c1_e0_K3_irr0_B8_sd2026_inner_train_idx.pt",
            "lora",
            4,
        ),
    ]
    available = [sp for sp in arm_specs if sp[1].exists()]
    if len(available) < 2:
        print("[S3A-Diag] Matched 16k S2.5 checkpoints not present on this VM; skipping side-by-side diagnostic.", flush=True)
        return

    print(f"[S3A-Diag] Running matched 16,384-trained Scratch vs Pretrained LoRA transfer falsification across {[a[0] for a in available]}...", flush=True)
    t_d0 = time.time()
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
        iv15 = sz["inner_val_mask"].astype(bool)
        u15_iv_toks = sz["u015_tokens"][iv15]
        u16_iv_toks = sz["u016_tokens"][iv15]
        nonnat15_iv = ~((u15_iv_toks[:, 34] == 2) & (u15_iv_toks[:, 36] == 3))
        assert int(nonnat15_iv.sum()) == 122880
        obs15_iv = np.stack([
            empirical_frac_from_2reps_compact(sz["u015_100_0_rep1_bound"][iv15], sz["u015_100_0_rep1_unbound"][iv15], sz["u015_100_0_rep2_bound"][iv15], sz["u015_100_0_rep2_unbound"][iv15]),
            empirical_frac_from_2reps_compact(sz["u015_100_1_rep1_bound"][iv15], sz["u015_100_1_rep1_unbound"][iv15], sz["u015_100_1_rep2_bound"][iv15], sz["u015_100_1_rep2_unbound"][iv15]),
        ], axis=1)
        obs16_iv = np.stack([
            empirical_frac_from_2reps_compact(sz["u016_100_0_rep1_bound"][iv15], sz["u016_100_0_rep1_unbound"][iv15], sz["u016_100_0_rep2_bound"][iv15], sz["u016_100_0_rep2_unbound"][iv15]),
            empirical_frac_from_2reps_compact(sz["u016_100_1_rep1_bound"][iv15], sz["u016_100_1_rep1_unbound"][iv15], sz["u016_100_1_rep2_bound"][iv15], sz["u016_100_1_rep2_unbound"][iv15]),
        ], axis=1)
        ij_obs_iv = native_centered_interaction(obs15_iv, obs16_iv)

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

    diag_arms = {}
    facs_fits_by_arm = {}

    for arm_lbl, pt_path, bb_mode, rk_val in available:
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
        ).to(device)
        m_d.load_state_dict({k: v.to(device) for k, v in saved_c["best_pack"]["model_state_dict"].items()}, strict=True)
        m_d.eval()

        # 1. PDB 9BZC 3D structure (including 2,068 zero-mutable pairs!)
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

        # 2. U019 (-2 nt shift), U018 (fixed 24/44 novel-allele contrast), U020 (5,760 non-native loops), U015/U016 (122,880 novel loops + I_j)
        p_u4_v = predict_batched_tokens(m_d, u4_val_toks, z2_fast, s2_fast, device, use_bf16_trunk=use_bf16_trunk)
        p_u19_v = predict_batched_tokens(m_d, u19_val_toks, z2_fast, s2_fast, device, use_bf16_trunk=use_bf16_trunk)
        p_u18_v = predict_batched_tokens(m_d, u18_toks_d, z0_f, s0_f, device, use_bf16_trunk=use_bf16_trunk)[:, 0]
        p_u20_v = predict_batched_tokens(m_d, u20_toks_d, z0_f, s0_f, device, use_bf16_trunk=use_bf16_trunk)[:, 0]

        # Within-(pos24, pos44) centered contrast on U018 novel alleles: strict 15-site U004 lookup predicts 0!
        g24_44 = u18_toks_d[:, 23].astype(np.int32) * 4 + u18_toks_d[:, 43].astype(np.int32)
        p18_cent = np.full_like(p_u18_v, np.nan)
        y18_cent = np.full_like(obs_u18_d, np.nan)
        for gid in range(16):
            mg = (g24_44 == gid) & np.isfinite(obs_u18_d)
            if int(mg.sum()) >= 2:
                p18_cent[mg] = p_u18_v[mg] - float(np.mean(p_u18_v[mg]))
                y18_cent[mg] = obs_u18_d[mg] - float(np.mean(obs_u18_d[mg]))

        p15_iv, p16_iv = predict_paired_u015_u016_tokens(
            m_d, u15_iv_toks, u16_iv_toks, z2_slow, s2_slow, device, use_bf16_trunk=use_bf16_trunk, return_kinetics=False
        )
        assert isinstance(p15_iv, np.ndarray) and isinstance(p16_iv, np.ndarray)
        ij_prd_iv = native_centered_interaction(p15_iv, p16_iv)

        # 3. Bushhouse 2025 FACS-seq + 7-family bulk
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

        os_l, ps_l, op_l, pp_l, fam_l = [], [], [], [], []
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
            fam_l.append(mtc["family"])

        os_a, ps_a, op_a, pp_a = np.array(os_l), np.array(ps_l), np.array(op_l), np.array(pp_l)
        tpr = float(np.mean(pp_a[op_a > 0] > 0))
        tnr = float(np.mean(pp_a[op_a < 0] < 0))

        diag_arms[arm_lbl] = {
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
            "U015_U016_inner_val_non_native_loops_122880": {
                "u015_novel_loops_pooled": rmse_and_r2(p15_iv[nonnat15_iv].ravel(), obs15_iv[nonnat15_iv].ravel()),
                "u016_novel_loops_pooled": rmse_and_r2(p16_iv[nonnat15_iv].ravel(), obs16_iv[nonnat15_iv].ravel()),
                "native_centered_loop_x_deletion_Ij_122880": rmse_and_r2(ij_prd_iv.ravel(), ij_obs_iv.ravel()),
                "zero_interaction_coordinate_null_Ij_122880": rmse_and_r2(np.zeros_like(ij_obs_iv).ravel(), ij_obs_iv.ravel()),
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
        torch.cuda.empty_cache()

    # Common identifiable FACS-seq intersection across all evaluated 16k checkpoints (eliminates coverage selection bias!)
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

    payload = {
        "diagnostic": "MATCHED_16384_TRAINED_SCRATCH_VS_PRETRAINED_LORA_ZERO_SHOT_FALSIFICATION",
        "elapsed_sec": round(time.time() - t_d0, 2),
        "common_identifiable_facs_comparison": common_facs,
        "arms": diag_arms,
    }
    out_diag_p.write_text(json.dumps(payload, indent=2, allow_nan=False))
    print(f"[S3A-Diag DONE] Wrote matched 16k Scratch-vs-LoRA diagnostic -> {out_diag_p} ({payload['elapsed_sec']}s)", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["s3a", "s3a-diag", "s3b", "s3b-shard", "full"], default="full")
    parser.add_argument("--s3b-budgets", type=str, default="", help="Optional comma-separated budgets for s3b-shard")
    parser.add_argument("--s3b-arms", type=str, default="", help="Optional comma-separated arms (frozen,lora) for s3b-shard")
    args = parser.parse_args()

    t0 = time.time()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.phase == "s3a-diag":
        ckpt_path = CKPT_DIR / "locked_s2_prefix_ctmc.pt"
        cfg_d = torch.load(ckpt_path, map_location="cpu", weights_only=True)["config"] if ckpt_path.exists() else {"tf32_enabled": True, "use_bf16_trunk": False}
        torch.backends.cuda.matmul.allow_tf32 = bool(cfg_d.get("tf32_enabled", True))
        torch.backends.cudnn.allow_tf32 = bool(cfg_d.get("tf32_enabled", True))
        run_matched_16k_scratch_vs_lora_diagnostic(device, use_bf16_trunk=bool(cfg_d.get("use_bf16_trunk", False)))
        print(f"[DONE] Phase s3a-diag completed in {time.time()-t0:.1f}s", flush=True)
        return

    if args.phase == "s3b-shard":
        # Standalone parallel worker shard using S1+S2.4 locked kinetic architecture (K*=3, S=2, B*=8, irr*=False, TF32, r=4)!
        # Architecture signature `arch_sig` is cryptographically embedded in `arm_json_p` so final `--phase s3b` only accepts exact matches!
        cfg_shard = {
            "k_states": 3,
            "n_stages": 2,
            "top_b": 8,
            "irreversible_k2": False,
            "lora_rank": 4,
            "lora_alpha": 8.0,
            "tf32_enabled": True,
            "use_bf16_trunk": False,
        }
        ckpt_path = CKPT_DIR / "locked_s2_prefix_ctmc.pt"
        if ckpt_path.exists():
            cfg_shard = torch.load(ckpt_path, map_location="cpu", weights_only=True)["config"]
        torch.backends.cuda.matmul.allow_tf32 = bool(cfg_shard.get("tf32_enabled", True))
        torch.backends.cudnn.allow_tf32 = bool(cfg_shard.get("tf32_enabled", True))
        b_set = {int(x.strip()) for x in args.s3b_budgets.split(",") if x.strip()} or None
        a_set = {x.strip() for x in args.s3b_arms.split(",") if x.strip()} or None
        run_s3b_supervised_scaling_curve(cfg_shard, device, shard_only=True, shard_budgets=b_set, shard_arms=a_set)
        print(f"[DONE] Phase s3b-shard completed in {time.time()-t0:.1f}s", flush=True)
        return

    ckpt_path = CKPT_DIR / "locked_s2_prefix_ctmc.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    tf32_on = bool(cfg.get("tf32_enabled", True))
    torch.backends.cuda.matmul.allow_tf32 = tf32_on
    torch.backends.cudnn.allow_tf32 = tf32_on

    if args.phase in ("s3a", "full"):
        locked_model = PrefixCTMCModel(
            MODEL_DIR,
            backbone_mode=cfg.get("backbone_mode", "lora"),
            lora_rank=int(cfg["lora_rank"]),
            lora_alpha=float(cfg.get("lora_alpha", 8.0)),
            k_states=int(cfg["k_states"]),
            n_stages=int(cfg.get("n_stages", 2)),
            top_b=int(cfg["top_b"]),
            irreversible_k2=bool(cfg.get("irreversible_k2", False)),
        ).to(device)
        locked_model.load_state_dict({k: v.to(device) for k, v in ckpt["model_state_dict"].items()})
        locked_model.eval()
        s3a_res, manifest_sha = run_s3a_zero_shot_and_audit(locked_model, ckpt, device)
        del locked_model
        torch.cuda.empty_cache()
        if args.phase == "s3a":
            print(f"[DONE] Phase S3A completed & frozen (manifest SHA-256 = {manifest_sha}) in {time.time()-t0:.1f}s", flush=True)
            return
        run_matched_16k_scratch_vs_lora_diagnostic(device, use_bf16_trunk=bool(cfg.get("use_bf16_trunk", False)))
    else:
        manifest_sha = verify_s3a_manifest(RES_DIR / "stage3a_manifest.json")
        s3a_res = json.loads((RES_DIR / "stage3a_zeroshot_and_3d_audit.json").read_text())

    s3b_curve = run_s3b_supervised_scaling_curve(cfg, device)
    # Re-verify S3A manifest was untouched during S3B!
    post_sha = verify_s3a_manifest(RES_DIR / "stage3a_manifest.json")
    assert post_sha == manifest_sha

    full_s3 = {
        "status": "STAGE3_COMPLETE",
        "elapsed_wall_sec": round(time.time() - t0, 2),
        "s3a_manifest_sha256": manifest_sha,
        "s3a_zeroshot_and_physical_audit": s3a_res,
        "s3b_scaling_curve": s3b_curve,
    }
    out_p = RES_DIR / "stage3_full_results.json"
    out_p.write_text(json.dumps(full_s3, indent=2, allow_nan=False))
    print(f"[DONE] Stage S3 completed in {full_s3['elapsed_wall_sec']}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
