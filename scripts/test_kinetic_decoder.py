"""Unit and autograd verification suite for the prefix encoder, top-J pair module, and FP64 CTMC decoder."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.stats import spearmanr
import torch
import torch.nn as nn
import yaml

PROJ = Path("/content/cotrans_run")
if not PROJ.exists():
    PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ))

from src.prefix_ctmc import (  # noqa: E402
    RibonanzaBackbone,
    PrefixCTMCModel,
    UniversalKineticDecoder,
    beta_binomial_nll_fp64,
    chen_student_t_nll_fp64,
    safe_phi1,
    stochastic_matrix_exp_fp64,
)

MODEL_DIR = PROJ / "models/ribonanzanet_pretrained"
PROC_DIR = PROJ / "data/processed"
RES_DIR = PROJ / "results"


def build_dedup_groups_from_tokens(tokens: torch.Tensor, grid: tuple[int, ...], pad_extra: int = 0):
    arr = tokens.detach().cpu().numpy()
    groups = []
    for ell in grid:
        sub = np.ascontiguousarray(arr[:, :ell])
        view = sub.view(np.dtype((np.void, sub.shape[1] * sub.dtype.itemsize))).ravel()
        _, first_idx, inv_idx = np.unique(view, return_index=True, return_inverse=True)
        order = np.argsort(first_idx)
        first_sorted = first_idx[order]
        remap = np.empty_like(order)
        remap[order] = np.arange(len(order))
        inv_remapped = remap[inv_idx]
        if pad_extra > 0:
            padded = np.zeros(len(first_sorted) + pad_extra, dtype=np.int64)
            padded[: len(first_sorted)] = first_sorted
            first_sorted = padded
        groups.append((
            torch.tensor(first_sorted, dtype=torch.long, device=tokens.device),
            torch.tensor(inv_remapped, dtype=torch.long, device=tokens.device),
        ))
    return groups


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(20261212)
    np.random.seed(20261212)
    results = {"device": str(device)}

    # ------------------------------------------------------------------
    # T1: Algebraic FP64 OPM test, FP32 (H, P, R) hook check, LoRA init, & frozen .train() determinism
    # ------------------------------------------------------------------
    print("[T1] Testing factorized OPM in FP64, end-to-end (H,P,R), LoRA step-0, & frozen .train() determinism...")
    sys.path.insert(0, str(MODEL_DIR))
    from Network import MultiHeadAttention, Outer_Product_Mean, RibonanzaNet as RawRibonanzaNet, TriangleMultiplicativeModule  # type: ignore

    opm64 = Outer_Product_Mean(in_dim=256, dim_msa=32, pairwise_dim=64).to(device).double()
    x_opm = torch.randn(3, 29, 256, dtype=torch.float64, device=device, requires_grad=True)
    ref_opm = opm64(x_opm)
    fast_opm = RibonanzaBackbone._fast_outer_product_mean(opm64, x_opm)
    opm_fwd_err = float((ref_opm - fast_opm).abs().max().item())
    probe = torch.randn_like(ref_opm)
    g_ref = torch.autograd.grad((ref_opm * probe).sum(), (x_opm, *opm64.parameters()))
    g_fast = torch.autograd.grad((fast_opm * probe).sum(), (x_opm, *opm64.parameters()))
    opm_grad_err = max(float((u - v).abs().max().item()) for u, v in zip(g_ref, g_fast))
    assert opm_fwd_err < 1e-12 and opm_grad_err < 1e-11

    # Also verify exact FP64 forward + backward equivalence of _fast_triangle_update (outgoing & ingoing, masked & unmasked) and _fast_self_attn!
    for mix_mode in ("outgoing", "ingoing"):
        tri64 = TriangleMultiplicativeModule(dim=64, mix=mix_mode).to(device).double().eval()
        x_tri = torch.randn(2, 17, 17, 64, dtype=torch.float64, device=device, requires_grad=True)
        m_1d = torch.ones(2, 17, dtype=torch.float64, device=device)
        m_1d[1, 13:] = 0.0
        pm_3d = (m_1d[:, :, None] * m_1d[:, None, :]).unsqueeze(-1)
        ref_tri = tri64(x_tri, m_1d.clone())
        fast_tri = RibonanzaBackbone._fast_triangle_update(tri64, x_tri, pm_3d)
        tri_fwd_err = float((ref_tri - fast_tri).abs().max().item())
        pr_t = torch.randn_like(ref_tri)
        gt_r = torch.autograd.grad((ref_tri * pr_t).sum(), (x_tri, *tri64.parameters()))
        gt_f = torch.autograd.grad((fast_tri * pr_t).sum(), (x_tri, *tri64.parameters()))
        tri_grad_err = max(float((u - v).abs().max().item()) for u, v in zip(gt_r, gt_f))
        assert tri_fwd_err < 1e-12 and tri_grad_err < 1e-11, f"{mix_mode}: {tri_fwd_err}, {tri_grad_err}"

    mha64 = MultiHeadAttention(256, 8, 32, 32, dropout=0.0).to(device).double().eval()
    x_mha = torch.randn(2, 19, 256, dtype=torch.float64, device=device, requires_grad=True)
    pb_mha = torch.randn(2, 8, 19, 19, dtype=torch.float64, device=device, requires_grad=True)
    ref_mha, _ = mha64(x_mha, x_mha, x_mha, mask=pb_mha, src_mask=None)
    fast_mha = RibonanzaBackbone._fast_self_attn(mha64, x_mha, pb_mha)
    mha_fwd_err = float((ref_mha - fast_mha).abs().max().item())
    pr_m = torch.randn_like(ref_mha)
    gm_r = torch.autograd.grad((ref_mha * pr_m).sum(), (x_mha, pb_mha, *mha64.parameters()))
    gm_f = torch.autograd.grad((fast_mha * pr_m).sum(), (x_mha, pb_mha, *mha64.parameters()))
    mha_grad_err = max(float((u - v).abs().max().item()) for u, v in zip(gm_r, gm_f))
    assert mha_fwd_err < 1e-12 and mha_grad_err < 1e-11, f"MHA: {mha_fwd_err}, {mha_grad_err}"

    cfg_d = yaml.safe_load((MODEL_DIR / "pairwise.yaml").read_text())
    cfg_d["dropout"] = 0.0

    class _C:
        def __init__(self, d):
            self.__dict__.update(d)

    raw_net = RawRibonanzaNet(_C(cfg_d)).to(device)
    raw_net.load_state_dict(torch.load(MODEL_DIR / "RibonanzaNet.pt", map_location=device, weights_only=True))
    raw_net.eval()
    captured_raw = {}

    def _pre_hook(_mod, args):
        captured_raw["H_in8"] = args[0]
        captured_raw["P_in8"] = args[1]

    hk = raw_net.transformer_encoder[-1].register_forward_pre_hook(_pre_hook)

    bb_frozen = RibonanzaBackbone(MODEL_DIR, mode="frozen").to(device)
    bb_lora = RibonanzaBackbone(MODEL_DIR, mode="lora", lora_rank=4).to(device).eval()

    with np.load(PROC_DIR / "tec_u004_u019_dev_sealed.npz") as z:
        sample_toks = torch.tensor(z["u004_tokens"][z["pilot256_inner_train_idx"][:8]], dtype=torch.long, device=device)

    with torch.no_grad():
        raw_r = raw_net(sample_toks, src_mask=torch.ones_like(sample_toks))
        h_f, p_f, r_f = bb_frozen(sample_toks)
        h_l, p_l, r_l = bb_lora(sample_toks)
        # Put bb_frozen into .train() and verify ZERO stochastic dropout!
        bb_frozen.train()
        _, _, r_f_train1 = bb_frozen(sample_toks)
        _, _, r_f_train2 = bb_frozen(sample_toks)
    hk.remove()

    diff_r = float((raw_r - r_f).abs().max().item())
    diff_p = float((captured_raw["P_in8"] - p_f).abs().max().item())
    diff_lora0 = float((r_f - r_l).abs().max().item()) + float((p_f - p_l).abs().max().item()) + float((h_f - h_l).abs().max().item())
    diff_frozen_train = float((r_f_train1 - r_f_train2).abs().max().item())
    assert diff_r < 2e-5 and diff_p < 1e-3 and diff_lora0 == 0.0 and diff_frozen_train == 0.0
    results["T1_backbone_opm_lora_and_determinism"] = {
        "opm_fp64_fwd_max_err": opm_fwd_err,
        "opm_fp64_grad_max_err": opm_grad_err,
        "fp32_raw_vs_wrapper_R_diff": diff_r,
        "fp32_raw_vs_wrapper_P_diff": diff_p,
        "lora_step0_vs_frozen_diff": diff_lora0,
        "frozen_in_train_mode_stochastic_diff": diff_frozen_train,
    }
    del raw_net, bb_lora

    # ------------------------------------------------------------------
    # T2: Zero-shot RibonanzaNet 2A3 reactivity vs Strobel 2019 SHAPE-Seq
    # ------------------------------------------------------------------
    print("[T2] Auditing zero-shot pretrained RibonanzaNet 2A3 reactivity vs Strobel 2019 SHAPE-Seq...")
    with np.load(PROC_DIR / "strobel2019_shapeseq.npz") as sz:
        seq_str = str(sz["ZTPRSW_BZCN_0001_sequence"])
        mats = np.stack([sz[f"ZTPRSW_BZCN_000{k}_rho_matrix"][-1] for k in (1, 2, 3)], axis=0)
        valid_any = np.isfinite(mats).any(axis=0)
        rho_cotrans = np.full(mats.shape[1], np.nan)
        rho_cotrans[valid_any] = np.nanmean(mats[:, valid_any], axis=0)
        rho_eq = sz["ZTPRSW_BZCN_0011_rho_matrix"][-1]

    tok_map = {"A": 0, "C": 1, "G": 2, "U": 3}
    st_toks = torch.tensor([[tok_map[c] for c in seq_str]], dtype=torch.long, device=device)
    with torch.no_grad():
        _, _, r_st = bb_frozen(st_toks)
    pred_2a3 = r_st[0, :, 0].detach().cpu().numpy()
    v_eq = np.isfinite(rho_eq)
    v_co = np.isfinite(rho_cotrans)
    rho_sp_eq = float(spearmanr(pred_2a3[v_eq], rho_eq[v_eq]).statistic)
    rho_sp_co = float(spearmanr(pred_2a3[v_co], rho_cotrans[v_co]).statistic)
    assert rho_sp_eq > 0.35 and rho_sp_co > 0.35
    results["T2_zeroshot_ribonanza_vs_strobel2019_shape"] = {
        "spearman_2a3_vs_equilibrium_shape": round(rho_sp_eq, 4),
        "spearman_2a3_vs_cotrans_full_shape": round(rho_sp_co, 4),
    }

    # ------------------------------------------------------------------
    # T3: safe_phi1 at x = 0 and extreme |x| = 1e200 without Taylor overflow
    # ------------------------------------------------------------------
    print("[T3] Testing safe_phi1 at x = 0 and extreme |x| = 1e200...")
    x_test = torch.tensor([0.0, 1e-12, -1e-12, 1e-4, -1e-4, 1.0, -1e200], dtype=torch.float64, requires_grad=True)
    y_phi = safe_phi1(x_test)
    assert torch.isfinite(y_phi).all() and abs(float(y_phi[0].item()) - 1.0) < 1e-15
    y_phi.sum().backward()
    assert torch.isfinite(x_test.grad).all() and abs(float(x_test.grad[0].item()) - 0.5) < 1e-14
    x_gc = torch.tensor([0.0, 1e-9, -1e-9, 0.5, -3.0], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(safe_phi1, (x_gc,), eps=1e-6, atol=1e-8, rtol=1e-6)
    results["T3_safe_phi1"] = {"passed_including_neg_1e200": True}

    # ------------------------------------------------------------------
    # T4 & T5: Extreme delta_u=1e-17 partition of unity & exact K=2 vs true Q_10===0 matrix_exp
    # ------------------------------------------------------------------
    print("[T4-T5] Testing cancellation-free stage weights & exact K=2 nesting vs Q_10===0 matrix_exp...")
    dec_k2 = UniversalKineticDecoder(k_states=2, n_stages=3, irreversible_k2=True)
    vels_ext = [
        torch.full((8,), 1.0, dtype=torch.float64),
        torch.full((8,), 1e-17, dtype=torch.float64),
        torch.full((8,), 0.0, dtype=torch.float64),
        torch.full((8,), 2.5, dtype=torch.float64),
    ]
    dwells_ext = [1.0, 1.0, 0.0, 1.0]
    W_ext, _ = dec_k2.compute_stage_weights_fp64(vels_ext, dwells_ext)
    pos_err = float((W_ext[:, [0, 1, 3], :].sum(dim=-1) - 1.0).abs().max().item())
    zero_err = float(W_ext[:, 2, :].abs().max().item())
    assert pos_err < 1e-14 and zero_err == 0.0 and float(W_ext.min().item()) >= 0.0

    n_syn = 32
    vels = [torch.rand(n_syn, dtype=torch.float64) * 2.0 + 0.1 for _ in range(4)]
    dwells = [1.0, 0.0, 1.2, 0.8]
    tr_k2 = [torch.randn(n_syn, 3, 1, dtype=torch.float64) for _ in range(4)]
    term_lr = torch.randn(n_syn, 2, dtype=torch.float64)
    z_grid = torch.tensor([0.0, 1e-6, 0.0316, 0.1, 1.0, 50.0], dtype=torch.float64)
    slow_grid = torch.tensor([0, 0, 0, 0, 1, 1], dtype=torch.bool)
    gam_val = torch.tensor(2.5, dtype=torch.float64)

    out_k2 = dec_k2.propagate_kinetics_fp64(tr_k2, vels, dwells, term_lr, z_grid, slow_grid, gamma_override=gam_val)
    # Exact 2x2 matrix_exp reference with Q_10 === 0.0
    gam_vec = torch.where(slow_grid, gam_val, torch.tensor(1.0, dtype=torch.float64)).unsqueeze(0)
    exposure = gam_vec * z_grid.unsqueeze(0) * out_k2["a_integrated"].unsqueeze(1)
    Q2 = torch.zeros((*exposure.shape, 2, 2), dtype=torch.float64)
    Q2[..., 0, 0] = -exposure
    Q2[..., 0, 1] = exposure
    p_ref2 = torch.linalg.matrix_exp(Q2)[..., 0, :]
    y_ref2 = (p_ref2 * out_k2["s_term"]).sum(dim=-1)
    diff_true_mexp = float((out_k2["p_rt"] - y_ref2).abs().max().item())
    assert diff_true_mexp < 1e-13
    results["T4_T5_stage_weights_and_k2_exact_mexp"] = {
        "partition_err_incl_1e_neg17": pos_err,
        "k2_vs_exact_Q10_zero_matrix_exp_diff": diff_true_mexp,
    }

    # ------------------------------------------------------------------
    # T6 & T7: Pure generator noncommutativity, stiff conservation, & block-structured polarity
    # ------------------------------------------------------------------
    print("[T6-T7] Testing isolated generator noncommutativity, stiff conservation, & polarity...")
    Q_a = torch.tensor([[-2.0, 1.5, 0.5], [0.3, -0.3, 0.0], [0.2, 0.0, -0.2]], dtype=torch.float64)
    Q_b = torch.tensor([[-1.0, 0.1, 0.9], [1.2, -1.2, 0.0], [0.05, 0.0, -0.05]], dtype=torch.float64)
    e0 = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
    p_ab = e0 @ torch.linalg.matrix_exp(0.7 * Q_a) @ torch.linalg.matrix_exp(1.1 * Q_b)
    p_ba = e0 @ torch.linalg.matrix_exp(1.1 * Q_b) @ torch.linalg.matrix_exp(0.7 * Q_a)
    p_comm1 = e0 @ torch.linalg.matrix_exp(0.7 * Q_a) @ torch.linalg.matrix_exp(1.4 * Q_a)
    p_comm2 = e0 @ torch.linalg.matrix_exp(1.4 * Q_a) @ torch.linalg.matrix_exp(0.7 * Q_a)
    noncomm_gap = float((p_ab - p_ba).abs().max().item())
    comm_gap = float((p_comm1 - p_comm2).abs().max().item())
    assert noncomm_gap > 1e-2 and comm_gap < 1e-14

    # Stiff generator conservation check up to max_general_log_rate = 8.0 (and extreme 16.0 via scaling-and-squaring!)
    Q_stiff = torch.tensor([[[-2e6, 1e6, 1e6], [5e5, -5e5, 0.0], [2e5, 0.0, -2e5]]], dtype=torch.float64)
    P_stiff = stochastic_matrix_exp_fp64(Q_stiff)
    stiff_row_err = float((P_stiff.sum(dim=-1) - 1.0).abs().max().item())
    assert stiff_row_err < 1e-12 and float(P_stiff.min().item()) >= -1e-12

    for k_st in (3, 4):
        dec_k = UniversalKineticDecoder(k_states=k_st, n_stages=2)
        # Construct explicit block-structured rates (zero basal 0->1 / 2->3 in K=4) for clean ON/OFF check
        tr_k = [torch.full((8, 2, dec_k.n_trans), -4.0, dtype=torch.float64) for _ in range(2)]
        for g_i in range(2):
            for ch_i, (_, _, is_lig) in enumerate(dec_k.transitions):
                if is_lig:
                    tr_k[g_i][:, :, ch_i] = 1.5
        vels_k = [torch.ones(8, dtype=torch.float64) for _ in range(2)]
        term_k = torch.zeros(8, k_st, dtype=torch.float64)
        b_cols = [1] if k_st == 3 else [1, 3]
        u_cols = [0, 2]
        term_k[:4, u_cols], term_k[:4, b_cols] = 2.0, -2.0
        term_k[4:, u_cols], term_k[4:, b_cols] = -2.0, 2.0
        rk = dec_k.propagate_kinetics_fp64(tr_k, vels_k, [1.0, 1.0], term_k, torch.tensor([0.0, 1.0], dtype=torch.float64), torch.tensor([False, False]))
        r_err = float((rk["p_pre"].sum(dim=-1) - 1.0).abs().max().item())
        assert r_err < 1e-12 and torch.all(rk["p_rt"][:4, 1] > rk["p_rt"][:4, 0]) and torch.all(rk["p_rt"][4:, 1] < rk["p_rt"][4:, 0])
    results["T6_T7_noncomm_stiff_and_polarity"] = {
        "noncommuting_gap": round(noncomm_gap, 5),
        "commuting_control_gap": comm_gap,
        "stiff_2e6_row_sum_err": stiff_row_err,
    }

    # ------------------------------------------------------------------
    # T8: FP64 gradcheck across K=2,3,4 & clamped Likelihoods
    # ------------------------------------------------------------------
    print("[T8] Running FP64 gradcheck on K=2,3,4 CTMCs and Beta-Binomial / normalized Chen Student-t...")
    for k_st in (2, 3, 4):
        dec_g = UniversalKineticDecoder(k_states=k_st, n_stages=2).double()
        tr0 = torch.zeros((3, 2, dec_g.n_trans), dtype=torch.float64, requires_grad=True)
        tr1 = (torch.randn((3, 2, dec_g.n_trans), dtype=torch.float64) * 0.3).detach().requires_grad_(True)
        v0 = torch.tensor([0.4, 0.7, 1.3], dtype=torch.float64, requires_grad=True)
        v1 = torch.tensor([0.5, 0.8, 0.9], dtype=torch.float64, requires_grad=True)
        tlr = (torch.randn((3, k_st), dtype=torch.float64) * 0.4).detach().requires_grad_(True)
        zg = torch.tensor([0.0, 0.25, 1.0], dtype=torch.float64)
        sg = torch.tensor([False, False, True])
        assert torch.autograd.gradcheck(
            lambda a0, a1, u0, u1, t_r: dec_g.propagate_kinetics_fp64([a0, a1], [u0, u1], [0.8, 0.6], t_r, zg, sg)["p_rt"],
            (tr0, tr1, v0, v1, tlr), eps=1e-6, atol=1e-7, rtol=1e-5,
        )

    b_obs = torch.tensor([[0, 1, 50000, -1], [1, 0, 48409, 0]], dtype=torch.int64)
    u_obs = torch.tensor([[1, 0, 48409, -1], [19, 15, 50000, 0]], dtype=torch.int64)
    p_in = torch.tensor([[0.2, 0.8, 0.51, 0.4], [0.1, 0.3, 0.49, 0.7]], dtype=torch.float64, requires_grad=True)
    lphi = torch.tensor(4.5, dtype=torch.float64, requires_grad=True)
    roff = torch.tensor([0.05, -0.05, 0.0, 0.0], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda pp, lp, ro: beta_binomial_nll_fp64(b_obs, u_obs, pp, lp, ro)[0],
        (p_in, lphi, roff), eps=1e-4, atol=1e-7, rtol=1e-5,
    )
    # Overflow clamp test at log_phi = 1000.0
    lp_huge = torch.tensor(1000.0, dtype=torch.float64, requires_grad=True)
    nll_h, _ = beta_binomial_nll_fp64(b_obs, u_obs, p_in.detach(), lp_huge)
    nll_h.backward()
    assert torch.isfinite(lp_huge.grad)

    y_chen = torch.tensor([np.log(0.32635), np.log(0.85), np.log(45.0), np.log(380.0)], dtype=torch.float64)
    p_c0 = torch.tensor([0.85, 0.60, 0.04, 0.005], dtype=torch.float64, requires_grad=True)
    d_c = torch.tensor(-0.2, dtype=torch.float64, requires_grad=True)
    ls_c = torch.tensor(-0.5, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda pc, dc, ls: chen_student_t_nll_fp64(y_chen, pc, dc, ls),
        (p_c0, d_c, ls_c), eps=1e-6, atol=1e-7, rtol=1e-5,
    )
    results["T8_gradchecks"] = {"passed_all_incl_overflow_clamp": True}

    # ------------------------------------------------------------------
    # T9: Full 100-suffix causality through `forward_prefix_grid` + 9-layer transformer embedding grad
    # ------------------------------------------------------------------
    print("[T9] Verifying 100-suffix causality through forward_prefix_grid & 9-layer transformer grad...")
    model_k2 = PrefixCTMCModel(MODEL_DIR, backbone_mode="frozen", k_states=2, top_b=16).to(device).eval()
    base_seq = sample_toks[0:1].repeat(101, 1)
    cut_test = 60
    base_seq[1:, cut_test:] = torch.randint(0, 4, (100, 134 - cut_test), dtype=torch.long, device=device)

    with torch.no_grad():
        full_101 = model_k2.forward_prefix_grid(
            base_seq, (20, 40, 60, 134), torch.tensor([0.0, 1.0], device=device), torch.tensor([False, True], device=device)
        )
        max_100_rate_leak = max(
            float((full_101["prefix_diagnostics"][g_i]["transient_log_rates"][1:] - full_101["prefix_diagnostics"][g_i]["transient_log_rates"][0:1]).abs().max().item())
            for g_i in (0, 1, 2)
        )
        max_100_u_leak = float((full_101["u_traj"][1:, 3] - full_101["u_traj"][0:1, 3]).abs().max().item())
    assert max_100_rate_leak < 1e-6 and max_100_u_leak < 1e-6

    # Full 9-layer transformer continuous-embedding causality check
    emb_full = model_k2.backbone.net.encoder(sample_toks[0:1]).detach().clone().requires_grad_(True)
    src = emb_full[:, :cut_test, :]
    pair = model_k2.backbone._fast_outer_product_mean(model_k2.backbone.net.outer_product_mean, src) + model_k2.backbone._compute_relpos(
        cut_test, device, src.dtype
    )
    mask_b = torch.ones((1, cut_test), dtype=torch.bool, device=device)
    mask_f = mask_b.to(src.dtype)
    for idx_l in range(len(model_k2.backbone.net.transformer_encoder)):
        src, pair = model_k2.backbone._run_single_layer(idx_l, 9, src, pair, mask_b, mask_f, True)
    sc_e = model_k2.decoder.score_unique_prefix_bucket(src, pair, is_terminal=False)
    (sc_e["transient_log_rates"].sum() + sc_e["clock_vel"].sum()).backward()
    fut_grad = float(emb_full.grad[:, cut_test:, :].abs().max().item())
    pst_grad = float(emb_full.grad[:, :cut_test, :].abs().max().item())
    assert fut_grad == 0.0 and pst_grad > 0.0
    results["T9_prefix_causality"] = {
        "all100_suffix_rate_max_diff": max_100_rate_leak,
        "all100_suffix_u_traj_max_diff": max_100_u_leak,
        "full_9layer_future_grad_max": fut_grad,
        "full_9layer_past_grad_max": pst_grad,
    }
    del model_k2

    # ------------------------------------------------------------------
    # T10 & T11: FP64 dedup + padded static dummy-slot invariance, L1 contact bound, hard gate, & B=0
    # ------------------------------------------------------------------
    print("[T10-T11] Verifying FP64 dedup + padded dummy-slot invariance, L1 bound, hard gate, & B=0...")
    model_fp64 = PrefixCTMCModel(MODEL_DIR, backbone_mode="lora", lora_rank=4, k_states=3, top_b=16).to(device).double().eval()
    batch4 = sample_toks[:2].repeat(2, 1)
    grid7 = (20, 40, 60, 80, 100, 120, 134)
    dedup_exact = build_dedup_groups_from_tokens(batch4, grid7, pad_extra=0)
    dedup_padded = build_dedup_groups_from_tokens(batch4, grid7, pad_extra=3)  # 3 unused dummy slots per cut!
    z_c = torch.tensor([0.0, 0.1, 1.0], dtype=torch.float64, device=device)
    s_c = torch.tensor([False, False, True], device=device)

    def _eval_and_grads(d_grps):
        model_fp64.zero_grad()
        o = model_fp64.forward_prefix_grid(batch4, grid7, z_c, s_c, prefix_dedup_groups=d_grps)
        o["p_rt"].mean().backward()
        return o["p_rt"].detach().clone(), {n: p.grad.detach().clone() for n, p in model_fp64.named_parameters() if p.grad is not None}

    p_exp, g_exp = _eval_and_grads(None)
    p_ded, g_ded = _eval_and_grads(dedup_exact)
    p_pad, g_pad = _eval_and_grads(dedup_padded)

    err_p_ded = float((p_exp - p_ded).abs().max().item())
    err_g_ded = max(float((g_exp[n] - g_ded[n]).abs().max().item()) for n in g_exp)
    err_p_pad = float((p_ded - p_pad).abs().max().item())
    err_g_pad = max(float((g_ded[n] - g_pad[n]).abs().max().item()) for n in g_ded)
    assert err_p_ded < 1e-11 and err_g_ded < 1e-9 and err_p_pad < 1e-14 and err_g_pad < 1e-14

    # Stronger L1 per-channel bound check across L in {24, 60, 134, 180} on both transient & terminal
    dec32 = UniversalKineticDecoder(k_states=3, n_stages=2, top_b=16).to(device)
    m_term = torch.nn.functional.softplus(dec32.raw_max_bound_terminal).detach()
    m_tran = torch.nn.functional.softplus(dec32.raw_max_bound_transient).view(2, dec32.n_trans).detach()
    for L_t in (24, 60, 134, 180):
        Hr = torch.randn(4, L_t, 256, device=device) * 5.0
        Pr = torch.randn(4, L_t, L_t, 64, device=device) * 5.0
        st_m = dec32.score_unique_prefix_bucket(Hr, Pr, is_terminal=True)
        st_r = dec32.score_unique_prefix_bucket(Hr, Pr, is_terminal=False)
        assert torch.all(st_m["terminal_top_contrib"].abs().sum(dim=1).max(dim=0).values <= m_term + 1e-5)
        assert torch.all(st_r["transient_top_contrib"].abs().sum(dim=2).max(dim=0).values <= m_tran + 1e-5)
        # Compact 3D P_cand equivalence check
        ii_t, jj_t = torch.triu_indices(L_t, L_t, offset=dec32.min_seq_sep, device=device)
        P_cand_3d = (0.5 * (Pr + Pr.transpose(1, 2)))[:, ii_t, jj_t, :]
        st_m_3d = dec32.score_unique_prefix_bucket(Hr, P_cand_3d, is_terminal=True)
        assert float((st_m["terminal_log_ratios"] - st_m_3d["terminal_log_ratios"]).abs().max().item()) == 0.0

    # Hard null-contact threshold check + top_b = 0 zero-NaN & strict zero-pair-sensitivity check
    dec_hard = UniversalKineticDecoder(k_states=2, top_b=8, hard_null_threshold=True).to(device)
    nn.init.constant_(dec_hard.gate_thresholds, 1e3)
    sh_out = dec_hard.score_unique_prefix_bucket(torch.randn(2, 20, 256, device=device), torch.randn(2, 20, 20, 64, device=device), is_terminal=True)
    assert float(sh_out["terminal_top_gates"].abs().max().item()) == 0.0

    dec_b0 = UniversalKineticDecoder(k_states=3, top_b=0).to(device)
    hb0 = torch.randn(2, 12, 256, device=device)
    pb0_a = torch.randn(2, 12, 12, 64, device=device)
    pb0_b = torch.randn(2, 12, 12, 64, device=device) * 100.0
    for ist in (False, True):
        o0 = dec_b0.score_unique_prefix_bucket(hb0, pb0_a, is_terminal=ist)
        o0_alt = dec_b0.score_unique_prefix_bucket(hb0, pb0_b, is_terminal=ist)
        assert float((o0["clock_vel"] - o0_alt["clock_vel"]).abs().max().item()) == 0.0
        (o0["terminal_log_ratios" if ist else "transient_log_rates"].sum()).backward()
    bad_b0 = [n for n, p in dec_b0.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    assert len(bad_b0) == 0
    results["T10_T11_dedup_dummy_l1_hard_and_b0"] = {
        "fp64_dedup_pred_err": err_p_ded,
        "fp64_dedup_grad_err": err_g_ded,
        "fp64_padded_dummy_slot_grad_err": err_g_pad,
        "b0_zero_nan_grads": True,
    }
    del model_fp64

    # ------------------------------------------------------------------
    # T12: Real 11-reaction smoke test + matched-family K=3 -> K=3 N=256 convergence (>=90% drop)
    # ------------------------------------------------------------------
    print("[T12] Running 11-reaction real gradient-flow smoke test & matched K=3 N=256 convergence gate...")
    with np.load(PROC_DIR / "tec_u004_u019_dev_sealed.npz") as z:
        idx256 = z["pilot256_inner_train_idx"]
        toks16 = torch.tensor(z["u004_tokens"][idx256[:16]], dtype=torch.long, device=device)
        toks_all256 = torch.tensor(z["u004_tokens"][idx256], dtype=torch.long, device=device)
        rxn_names = [
            "u004_500_0_rep1", "u004_500_0_rep2", "u004_500_0p031_rep1", "u004_500_0p100_rep1",
            "u004_500_0p316_rep1", "u004_500_1_rep1", "u004_500_1_rep2",
            "u004_100_0_rep1", "u004_100_0_rep2", "u004_100_1_rep1", "u004_100_1_rep2",
        ]
        b11 = torch.stack([torch.tensor(z[f"{rn}_bound"][idx256[:16]], device=device) for rn in rxn_names], dim=1)
        u11 = torch.stack([torch.tensor(z[f"{rn}_unbound"][idx256[:16]], device=device) for rn in rxn_names], dim=1)

    rxn_to_c = torch.tensor([0, 0, 1, 2, 3, 4, 4, 5, 5, 6, 6], dtype=torch.long, device=device)
    z7 = torch.tensor([0.0, 0.0316, 0.1, 0.316, 1.0, 0.0, 1.0], dtype=torch.float64, device=device)
    s7 = torch.tensor([False, False, False, False, False, True, True], device=device)

    smoke_m = PrefixCTMCModel(MODEL_DIR, backbone_mode="lora", lora_rank=4, k_states=3, top_b=16).to(device).train()
    with torch.no_grad():
        _, _, teacher_r16 = bb_frozen(toks16)
    lphi_s = nn.Parameter(torch.tensor(4.0, dtype=torch.float64, device=device))
    out_sm = smoke_m.forward_prefix_grid(toks16, grid7, z7, s7, prefix_dedup_groups=build_dedup_groups_from_tokens(toks16, grid7))
    nll_sm, n_val_obs = beta_binomial_nll_fp64(b11, u11, out_sm["p_rt"][:, rxn_to_c], lphi_s)
    dist_sm = torch.mean((out_sm["terminal_reactivity"] - teacher_r16) ** 2)
    (nll_sm + 0.1 * dist_sm.to(torch.float64)).backward()
    active_p = [(n, p) for n, p in smoke_m.named_parameters() if p.requires_grad and n != "decoder.log_gamma_100_esc"]
    bad_g = [n for n, p in active_p if p.grad is None or not torch.isfinite(p.grad).all()]
    assert len(bad_g) == 0 and int(n_val_obs.item()) == 16 * 11

    # Matched K=3 -> K=3 realizable 256-sequence convergence test
    h60_l, p60_l, h134_l, p134_l = [], [], [], []
    with torch.no_grad():
        for s_i in range(0, 256, 64):
            ch = toks_all256[s_i : s_i + 64]
            h6, p6, _ = bb_frozen(ch[:, :60])
            hf, pf, _ = bb_frozen(ch)
            h60_l.append(h6)
            p60_l.append(p6)
            h134_l.append(hf)
            p134_l.append(pf)
    H60, P60 = torch.cat(h60_l, dim=0), torch.cat(p60_l, dim=0)
    H134, P134 = torch.cat(h134_l, dim=0), torch.cat(p134_l, dim=0)

    torch.manual_seed(101)
    teacher_dec = UniversalKineticDecoder(k_states=3, n_stages=2, top_b=16).to(device).eval()
    for p in teacher_dec.parameters():
        p.data.mul_(1.5)
    with torch.no_grad():
        t60 = teacher_dec.score_unique_prefix_bucket(H60, P60, is_terminal=False)
        t134 = teacher_dec.score_unique_prefix_bucket(H134, P134, is_terminal=True)
        y_target = teacher_dec.propagate_kinetics_fp64([t60["transient_log_rates"]], [t60["clock_vel"]], [1.0], t134["terminal_log_ratios"], z7, s7)["p_rt"].detach()

    torch.manual_seed(202)
    student_dec = UniversalKineticDecoder(k_states=3, n_stages=2, top_b=16).to(device).train()
    opt = torch.optim.AdamW(student_dec.parameters(), lr=6e-3, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=600, eta_min=5e-5)

    def _eval_mse():
        s60 = student_dec.score_unique_prefix_bucket(H60, P60, is_terminal=False)
        s134 = student_dec.score_unique_prefix_bucket(H134, P134, is_terminal=True)
        py = student_dec.propagate_kinetics_fp64([s60["transient_log_rates"]], [s60["clock_vel"]], [1.0], s134["terminal_log_ratios"], z7, s7)["p_rt"]
        return torch.mean((py - y_target) ** 2)

    init_mse = float(_eval_mse().item())
    best_mse = init_mse
    for _ in range(600):
        opt.zero_grad()
        loss_m = _eval_mse()
        loss_m.backward()
        opt.step()
        sched.step()
        best_mse = min(best_mse, float(loss_m.detach().item()))
    with torch.no_grad():
        final_mse = min(best_mse, float(_eval_mse().item()))

    drop_frac = 1.0 - (final_mse / max(init_mse, 1e-12))
    assert drop_frac >= 0.90, f"Expected >=90% drop, got {drop_frac:.4f}"
    results["T12_11rxn_smoke_and_matched_k3_n256_convergence"] = {
        "valid_11rxn_obs": int(n_val_obs.item()),
        "active_param_tensors": len(active_p),
        "init_mse": init_mse,
        "post_update_final_mse": final_mse,
        "loss_reduction_pct": round(100.0 * drop_frac, 2),
    }

    RES_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "status": "ALL_12_AUDITED_STAGE0_TESTS_PASSED",
        "elapsed_sec": round(time.time() - t0, 2),
        "tests": results,
    }
    out_p = RES_DIR / "stage0_decoder_unit_tests.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"[DONE] All 12 audited Stage S0 tests passed in {report['elapsed_sec']}s -> {out_p}")


if __name__ == "__main__":
    main()
