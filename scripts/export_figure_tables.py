#!/usr/bin/env python3
"""
Lightweight TSV data exporter for pure LaTeX TikZ/PGFPlots vector figures.
Does ZERO plotting — only writes clean tab-separated numerical tables from saved JSON/NPZ results.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
RES_DIR = ROOT / "results"
OUT_DIR = ROOT / "paper" / "figures_tikz" / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)

POS_15_SET = {16, 17, 18, 19, 24, 27, 43, 44, 46, 49, 50, 89, 92, 112, 117}


def crossed_block_mean_ci95(values: np.ndarray, bg_ids: np.ndarray) -> tuple[float, float, float]:
    valid = np.isfinite(values)
    y = values[valid].astype(np.float64)
    bg = bg_ids[valid].astype(np.int64)
    n = len(y)
    mu = float(np.mean(y))
    r = y - mu
    a_sums = np.bincount(bg // 64, weights=r, minlength=512)
    b_sums = np.bincount(bg % 64, weights=r, minlength=64)
    var_mu = max(float(np.sum(a_sums ** 2) + np.sum(b_sums ** 2) - np.sum(r ** 2)), float(np.sum(r ** 2))) / (n ** 2)
    se = math.sqrt(var_mu)
    return mu, mu - 1.959964 * se, mu + 1.959964 * se


def export_fig1() -> dict:
    with np.load(PROC_DIR / "tec_u004_u019_dev_sealed.npz") as z:
        dev_m = z["train_dev_mask"].astype(bool)
        dev_bg = np.flatnonzero(dev_m)

        def _frac2(k1: str, k2: str) -> np.ndarray:
            bt = z[f"{k1}_bound"][dev_m].astype(np.float64) + z[f"{k2}_bound"][dev_m].astype(np.float64)
            ut = z[f"{k1}_unbound"][dev_m].astype(np.float64) + z[f"{k2}_unbound"][dev_m].astype(np.float64)
            nt = bt + ut
            return np.where(nt >= 1.0, bt / np.maximum(nt, 1.0), np.nan)

        p500_0 = _frac2("u004_500_0_rep1", "u004_500_0_rep2")
        p500_1 = _frac2("u004_500_1_rep1", "u004_500_1_rep2")
        p100_0 = _frac2("u004_100_0_rep1", "u004_100_0_rep2")
        p100_1 = _frac2("u004_100_1_rep1", "u004_100_1_rep2")

    comp4 = np.isfinite(p500_0) & np.isfinite(p500_1) & np.isfinite(p100_0) & np.isfinite(p100_1)
    d0 = (p100_0[comp4] - p500_0[comp4]) * 100.0
    d1 = (p100_1[comp4] - p500_1[comp4]) * 100.0
    e_n_floor = float(np.mean(((d0 + d1) / 4.0) ** 2))
    e_zn_floor = float(np.mean(((d1 - d0) / 4.0) ** 2))
    l_blind_pp2 = e_n_floor + e_zn_floor
    r_blind_pp = math.sqrt(l_blind_pp2)

    d_sw_all = ((p100_1 - p100_0) - (p500_1 - p500_0)) * 100.0
    mu_ds, ci_lo, ci_hi = crossed_block_mean_ci95(d_sw_all, dev_bg)
    d_sw = d_sw_all[np.isfinite(d_sw_all)]
    n_finite = len(d_sw)
    bw = 1.25
    full_edges = np.arange(math.floor(float(d_sw.min()) / bw) * bw, math.ceil(float(d_sw.max()) / bw) * bw + bw, bw)
    counts_raw, edges = np.histogram(d_sw, bins=full_edges, density=False)
    density = counts_raw.astype(np.float64) / (n_finite * bw)
    centers = 0.5 * (edges[:-1] + edges[1:])

    vis = (centers >= -22.5) & (centers <= 42.5)
    lines = ["x\tdens\tdens_pos\tdens_neg"]
    for xv, dv in zip(centers[vis], density[vis]):
        dp = dv if xv >= -0.625 else 0.0
        dn = dv if xv <= 0.625 else 0.0
        lines.append(f"{xv:.4f}\t{dv:.6f}\t{dp:.6f}\t{dn:.6f}")
    (OUT_DIR / "fig1_delta_s_hist.tsv").write_text("\n".join(lines) + "\n")

    return {
        "e_n_floor": round(e_n_floor, 2),
        "e_zn_floor": round(e_zn_floor, 2),
        "l_blind_pp2": round(l_blind_pp2, 1),
        "r_blind_pp": round(r_blind_pp, 2),
        "mu_ds": round(mu_ds, 1),
        "ci_lo": round(ci_lo, 1),
        "ci_hi": round(ci_hi, 1),
        "n_finite": n_finite,
    }


def export_fig3() -> dict:
    s2 = json.loads((RES_DIR / "stage2_dev_results.json").read_text())
    z = np.load(RES_DIR / "stage2_val_predictions.npz")
    val_m = z["inner_val_mask"].astype(bool)
    obs = z["obs_dev7"][val_m]

    ep_cols = [0, 4, 5, 6]
    y4 = obs[:, ep_cols]
    comp = np.all(np.isfinite(y4), axis=1)
    y4_c = y4[comp]
    H_mat = np.array([[1, 1, 1, 1], [-1, 1, -1, 1], [-1, -1, 1, 1], [1, -1, -1, 1]], dtype=np.float64) / 4.0

    fin_arm = s2["finalist_5seed_inner_val_variability"]["selected_arm"]
    decomp_models = [
        ("MLP15*", z["p_mlp15_inner"][val_m]),
        ("Finalist", z["p_finalist_single_inner"][val_m]),
        ("Frz_K3", z["p_k3_rev_inner"][val_m]),
        ("Frz_K2i", z["p_k2_irr_inner"][val_m]),
        ("Rung0", z["p_rung0_pure_inner"][val_m]),
    ]
    h_lines = ["idx\tlabel\te_mean\te_z\te_n\te_zn\te_tot"]
    for idx_m, (lbl, pm_arr) in enumerate(decomp_models):
        err4 = (pm_arr[comp][:, ep_cols] - y4_c) * 100.0
        c4 = err4 @ H_mat.T
        ep = np.mean(c4 ** 2, axis=0)
        h_lines.append(f"{idx_m}\t{lbl}\t{ep[0]:.3f}\t{ep[1]:.3f}\t{ep[2]:.3f}\t{ep[3]:.3f}\t{ep.sum():.3f}")
    (OUT_DIR / "fig3_hadamard_mse.tsv").write_text("\n".join(h_lines) + "\n")

    y_f0, y_s0 = obs[:, 0], obs[:, 5]
    p2i = z["p_k2_irr_inner"][val_m]
    p2r = z["p_k2_rev_inner"][val_m]
    p3r = z["p_k3_rev_inner"][val_m]
    int_m = (
        np.isfinite(y_f0) & np.isfinite(y_s0)
        & (y_f0 > 1e-4) & (y_f0 < 1 - 1e-4) & (y_s0 > 1e-4) & (y_s0 < 1 - 1e-4)
        & (p3r[:, 0] > 1e-9) & (p3r[:, 0] < 1 - 1e-9) & (p3r[:, 5] > 1e-9) & (p3r[:, 5] < 1 - 1e-9)
    )

    def _logit_shift(a0: np.ndarray, a5: np.ndarray) -> np.ndarray:
        return np.log((a5 * (1.0 - a0)) / (a0 * (1.0 - a5)))

    d_y = _logit_shift(y_f0[int_m], y_s0[int_m])
    d_2i = _logit_shift(p2i[int_m, 0], p2i[int_m, 5])
    d_2r = _logit_shift(p2r[int_m, 0], p2r[int_m, 5])
    d_3 = _logit_shift(p3r[int_m, 0], p3r[int_m, 5])
    v_2i = float(np.mean((d_2i - d_2i.mean()) ** 2))
    v_3 = float(np.mean((d_3 - d_3.mean()) ** 2))
    cov_3y = float(np.mean((d_3 - d_3.mean()) * (d_y - d_y.mean())))
    g_3 = 2.0 * cov_3y - v_3

    bins_d = np.linspace(float(np.percentile(d_3, 0.5)) - 0.12, float(np.percentile(d_3, 99.5)) + 0.12, 34)
    hist_v, edges_d = np.histogram(d_3, bins=bins_d, density=True)
    ctrs_d = 0.5 * (edges_d[:-1] + edges_d[1:])
    z0_lines = ["x\tdensity"]
    for xv, hv in zip(ctrs_d, hist_v):
        z0_lines.append(f"{xv:.5f}\t{hv:.5f}")
    (OUT_DIR / "fig3_z0_shift_hist.tsv").write_text("\n".join(z0_lines) + "\n")

    return {
        "fin_arm": fin_arm,
        "d_2i_mean": round(float(d_2i.mean()), 4),
        "d_2r_mean": round(float(d_2r.mean()), 4),
        "v_2i": v_2i,
        "v_3": round(v_3, 3),
        "g_3": round(g_3, 3),
    }


def export_fig4() -> dict:
    s3a = json.loads((RES_DIR / "stage3a_zeroshot_and_3d_audit.json").read_text())
    mv = np.load(RES_DIR / "stage3a_3d_contact_and_shape_movie.npz")
    pdb_m = s3a["ZeroLabel_3D_9BZC_and_Strobel_SHAPE_Audit"]["PDB_9BZC_direct_cif_audit"]
    st_m = s3a["ZeroLabel_3D_9BZC_and_Strobel_SHAPE_Audit"]["Strobel2019_16accession_cotrans_vs_equil_audit"]

    dist_mat = mv["reference_9bzc_min_dist_134x134"]
    sal_mat = mv["wt_salience_134x134"].copy()
    raw_mat = mv["wt_pretrained_pairnorm_134x134"]
    pair_coords = [tuple(int(v) for v in row) for row in mv["evaluable_lr_pair_coords"]]

    # Export strictly over resolved PDB 9BZC evaluable long-range pairs (2,871 pairs, excluding unresolved 78-79)
    eval_vals = np.array([sal_mat[i - 1, j - 1] for i, j in pair_coords], dtype=np.float64)
    lo_q, hi_q = np.percentile(eval_vals, [5, 99.5])

    c35_lines = ["x\ty"]
    c50_lines = ["x\ty"]
    sal_hi_lines = ["x\ty\tval"]
    for i_k, j_k in pair_coords:
        dv = dist_mat[i_k - 1, j_k - 1]
        if np.isfinite(dv):
            if dv < 3.5:
                c35_lines.append(f"{i_k}\t{j_k}")
            elif dv < 5.0:
                c50_lines.append(f"{i_k}\t{j_k}")
        sv = float(np.clip((sal_mat[i_k - 1, j_k - 1] - lo_q) / max(hi_q - lo_q, 1e-6), 0.0, 1.0))
        if sv >= 0.08:
            # Lower-right triangle: x = j_k > y = i_k
            sal_hi_lines.append(f"{j_k}\t{i_k}\t{sv:.4f}")
    (OUT_DIR / "fig4a_9bzc_lt35.tsv").write_text("\n".join(c35_lines) + "\n")
    (OUT_DIR / "fig4a_9bzc_35to50.tsv").write_text("\n".join(c50_lines) + "\n")
    (OUT_DIR / "fig4a_pair_weights.tsv").write_text("\n".join(sal_hi_lines) + "\n")

    # Export active prefix-by-prefix B=8 arcs
    track_specs = [
        (6, 20, "stage_0"),
        (5, 40, "stage_0"),
        (4, 60, "stage_0"),
        (3, 80, "stage_0"),
        (2, 100, "stage_0"),
        (1, 120, "stage_0"),
        (0, 134, "terminal"),
    ]
    arc_lines = ["y_idx\tprefix\ti\tj\tweight\tis_term"]
    for y_idx, ell_p, head_name in track_specs:
        recs = [r for r in pdb_m["prefix_by_prefix_topB_emergence"] if r["prefix_nt"] == ell_p and r["head"] == head_name]
        if recs:
            for (pi, pj), gw in zip(recs[0]["selected_kelly_pairs"], recs[0]["selected_gate_weights"]):
                if gw >= 0.02:
                    arc_lines.append(f"{y_idx}\t{ell_p}\t{pi}\t{pj}\t{gw:.4f}\t{1 if head_name=='terminal' else 0}")
    (OUT_DIR / "fig4b_active_arcs.tsv").write_text("\n".join(arc_lines) + "\n")

    # Export mutability-stratified AUROC
    y35 = np.array([dist_mat[i - 1, j - 1] < 3.5 for i, j in pair_coords], dtype=np.int32)
    s_sal = np.array([sal_mat[i - 1, j - 1] for i, j in pair_coords], dtype=np.float64)
    s_frz = np.array([raw_mat[i - 1, j - 1] for i, j in pair_coords], dtype=np.float64)
    mut_cnt = np.array([int(i in POS_15_SET) + int(j in POS_15_SET) for i, j in pair_coords], dtype=np.int32)
    no_clamp3 = np.array([(i not in {43, 44, 46}) and (j not in {43, 44, 46}) for i, j in pair_coords], dtype=bool)
    strata_defs = [
        (0, "All", np.ones(len(pair_coords), dtype=bool)),
        (1, "0_mut", mut_cnt == 0),
        (2, "ge1_mut", mut_cnt >= 1),
        (3, "no_43_46", no_clamp3),
    ]
    st_lines = ["idx\tstratum\tn\tfrz_auroc\tkin_auroc"]
    strata_summary = []
    for idx_s, nm_s, m_s in strata_defs:
        fa = float(roc_auc_score(y35[m_s], s_frz[m_s]))
        ka = float(roc_auc_score(y35[m_s], s_sal[m_s]))
        st_lines.append(f"{idx_s}\t{nm_s}\t{int(m_s.sum())}\t{fa:.4f}\t{ka:.4f}")
        strata_summary.append((nm_s, int(m_s.sum()), round(fa, 3), round(ka, 3)))
    (OUT_DIR / "fig4b_strata_auroc.tsv").write_text("\n".join(st_lines) + "\n")

    # Export Strobel 2019 WT cotranscriptional curve (inserting blank jump lines at missing positions 86 & 108)
    ext_wt = mv["strobel_wt_kelly_extents"]
    cotrans_diff = np.nanmean(np.abs(mv["strobel_wt_cotrans_1mM"] - mv["strobel_wt_cotrans_0mM"]), axis=1)
    str_lines = ["ell\tdelta_rho"]
    prev_el = None
    for el, dr in zip(ext_wt, cotrans_diff):
        if np.isfinite(dr):
            el_i = int(el)
            if prev_el is not None and el_i - prev_el > 1:
                str_lines.append("nan\tnan")
            str_lines.append(f"{el_i}\t{float(dr):.5f}")
            prev_el = el_i
    (OUT_DIR / "fig4c_strobel_wt.tsv").write_text("\n".join(str_lines) + "\n")

    m_div = st_m["wt_model_state_L1_divergence_1mM_vs_0mM"]
    md_lines = ["ell\tl1_div"]
    for el, dv in zip([20, 40, 60, 80, 100, 120, 134], m_div):
        md_lines.append(f"{el}\t{float(dv):.5f}")
    (OUT_DIR / "fig4c_model_div.tsv").write_text("\n".join(md_lines) + "\n")

    return {
        "n_c35": len(c35_lines) - 1,
        "n_c50": len(c50_lines) - 1,
        "n_sal_pts": len(sal_hi_lines) - 1,
        "strata": strata_summary,
        "eq_term": round(st_m["terminal_window_125_130_mean_delta_rho"]["equil_WT_0011_0012"], 3),
        "pk4_term": round(st_m["terminal_window_125_130_mean_delta_rho"]["cotrans_PK4_mutant_0013_0014"], 3),
        "cotrans_term": round(st_m["terminal_window_125_130_mean_delta_rho"]["cotrans_WT_0001_0006"], 3),
    }


def export_fig5() -> dict:
    s3a = json.loads((RES_DIR / "stage3a_zeroshot_and_3d_audit.json").read_text())
    part_dir = RES_DIR / "s3b_partial"
    full_s3_path = RES_DIR / "stage3_full_results.json"

    budgets = [2048, 8192, 24576, 98304, 262144, 524288]
    frz_rows = ["x_log2\tbudget\trmse\tij_rmse\tocc_rmse\tauroc\tcka"]
    lora_rows = ["x_log2\tbudget\trmse\tij_rmse\tocc_rmse\tauroc\tcka"]

    full_map = {}
    if full_s3_path.exists():
        s3_full = json.loads(full_s3_path.read_text())
        for rec in s3_full.get("s3b_scaling_curve", []):
            full_map[int(rec["n_train_sequences_u015_plus_u016"])] = rec

    n_frz, n_lora = 0, 0
    for b in budgets:
        x_l2 = math.log2(b / 2048.0)
        b_rec = full_map.get(b)
        if b_rec is None:
            b_files = sorted(part_dir.glob(f"budget_{b}_*.json"))
            if b_files:
                b_rec = json.loads(b_files[0].read_text())

        # Frozen arm
        frz_d = None
        if b_rec is not None and "frozen_matched_control" in b_rec:
            frz_d = b_rec["frozen_matched_control"]
        else:
            af = sorted(part_dir.glob(f"arm_frozen_budget_{b}_*.json"))
            if af:
                frz_d = json.loads(af[0].read_text())
        if frz_d is not None:
            occ_f = frz_d["occupancy_gated_epistasis_32kpanel"]["falsifiable_occupancy_only_prediction_vs_observed_Ij"]["occupancy_only_G1_minus_G0"]["rmse_pp"]
            frz_rows.append(
                f"{x_l2:.4f}\t{b}\t{frz_d['combined_u015_u016_val_32kpanel_rmse_pp']:.4f}\t"
                f"{frz_d['deletion_by_loop_interaction_Ij_32kpanel_rmse_pp']:.4f}\t{occ_f:.4f}\t"
                f"{frz_d['zero_label_9bzc_3p5A_auroc']:.4f}\t{frz_d['encoder_9bzc_linear_cka_vs_pretrained']:.4f}"
            )
            n_frz += 1

        # LoRA arm
        lora_d = None
        if b_rec is not None and "combined_u015_u016_val_32kpanel_rmse_pp" in b_rec:
            lora_d = b_rec
        else:
            al = sorted(part_dir.glob(f"arm_lora_budget_{b}_*.json"))
            if al:
                lora_d = json.loads(al[0].read_text())
        if lora_d is not None:
            occ_l = lora_d["occupancy_gated_epistasis_32kpanel"]["falsifiable_occupancy_only_prediction_vs_observed_Ij"]["occupancy_only_G1_minus_G0"]["rmse_pp"]
            lora_rows.append(
                f"{x_l2:.4f}\t{b}\t{lora_d['combined_u015_u016_val_32kpanel_rmse_pp']:.4f}\t"
                f"{lora_d['deletion_by_loop_interaction_Ij_32kpanel_rmse_pp']:.4f}\t{occ_l:.4f}\t"
                f"{lora_d['zero_label_9bzc_3p5A_auroc']:.4f}\t{lora_d['encoder_9bzc_linear_cka_vs_pretrained']:.4f}"
            )
            n_lora += 1

    (OUT_DIR / "fig5_scaling_frozen.tsv").write_text("\n".join(frz_rows) + "\n")
    (OUT_DIR / "fig5_scaling_lora.tsv").write_text("\n".join(lora_rows) + "\n")

    # Export Bushhouse 2025 7-family summary
    pf = s3a["Bushhouse2025_sealed_external"]["Bulk_263_titrated_constructs_7families"]["per_family_summary"]
    fam_order = [
        ("Cbe_ZTP_Loop_Toehold", "Cbe ZTP (182)"),
        ("Pca_rhtB_ZTP", "Pca ZTP (30)"),
        ("Natural_ZTP_Chimera", "ZTP chimera (8)"),
        ("Bce_crcB_Fluoride_ON", "Bce F- ON (6)"),
        ("pbuE_Adenine_ON", "pbuE* Ade ON (8)"),
        ("Cbe_Synthetic_Flip_OFF", "Cbe flip OFF (13)"),
        ("yxjA_Purine_OFF", "yxjA Pur OFF (16)"),
    ]
    bh_lines = ["idx\tkey\tlabel\tn\tobs_dlf\tpred_dlf\tpol_acc"]
    for idx_f, (fk, flbl) in enumerate(fam_order):
        fv = pf[fk]
        bh_lines.append(
            f"{idx_f}\t{fk}\t{flbl}\t{fv['n_titrated']}\t"
            f"{fv['mean_obs_signed_log_response']:.4f}\t{fv['mean_pred_signed_log_response']:.4f}\t{fv['polarity_accuracy']:.3f}"
        )
    (OUT_DIR / "fig5d_bushhouse_7fam.tsv").write_text("\n".join(bh_lines) + "\n")

    return {
        "n_frozen_budgets": n_frz,
        "n_lora_budgets": n_lora,
        "first_order_2rep_noise_pp": 3.287,
        "ij_32k_null_pp": 6.750,
        "ij_32k_2rep_noise_pp": 6.199,
    }


def export_fig6() -> dict | None:
    v_path = RES_DIR / "stage4_final_outer_test_vault.json"
    npz_path = RES_DIR / "stage4_outer_test_predictions.npz"
    if not (v_path.exists() and npz_path.exists()):
        return None

    vault = json.loads(v_path.read_text())
    u4 = vault["U004_outer_test_8192_equal_24576_train_population"]

    # Panel 6a: Equal-population outer-test ep4 & all7 RMSE bars
    model_specs = [
        ("MLP15_Tabular_BlackBox", "MLP15"),
        ("Prefix_CTMC_Locked", "Prefix_CTMC"),
        ("M3_Nested124", "M3_124"),
        ("M2_Interim_Structures", "M2_Subdomain"),
        ("Rung0_Equilibrium_Boltzmann_NTPShift", "NTP_shift"),
        ("Rung0_Equilibrium_Boltzmann_Pure", "Equilibrium"),
        ("FM_BlackBox_Frozen", "Static_FM"),
        ("M0_SingleSite", "M0_Additive"),
    ]
    a_lines = ["idx\tkey\tlabel\tep4_rmse\tall7_rmse\tmid3_rmse\tds_rmse\tmarg_nll"]
    for idx_m, (mk, mlbl) in enumerate(model_specs):
        md = u4[mk]
        nll_d = md.get("heldout_betabinom_likelihood") or {}
        mnll = nll_d.get("marginal_zero_offset_nll")
        mnll_str = f"{mnll:.4f}" if isinstance(mnll, (int, float)) and math.isfinite(float(mnll)) else "nan"
        a_lines.append(
            f"{idx_m}\t{mk}\t{mlbl}\t{md['endpoint4']['rmse_pp']:.4f}\t{md['all7']['rmse_pp']:.4f}\t"
            f"{md['intermediate3']['rmse_pp']:.4f}\t{md['slow_ntp_delta_switch']['rmse_pp']:.4f}\t{mnll_str}"
        )
    (OUT_DIR / "fig6a_outer_u004_models.tsv").write_text("\n".join(a_lines) + "\n")

    # Panel 6b: 28x28 vector density lattice of predicted vs observed readthrough across 8,192 x 7 outer-test endpoints
    with np.load(npz_path) as z4:
        obs_f = z4["obs7_outer"].ravel() * 100.0
        prd_f = z4["p_kin_outer"].ravel() * 100.0
    ok = np.isfinite(obs_f) & np.isfinite(prd_f)
    H2d, _, _ = np.histogram2d(prd_f[ok], obs_f[ok], bins=28, range=[[0.0, 100.0], [0.0, 100.0]])
    log_h = np.log1p(H2d)
    max_lh = max(float(log_h.max()), 1e-6)
    b_lines = ["ix iy val"]
    for ix in range(28):
        for iy in range(28):
            if H2d[ix, iy] >= 1:
                b_lines.append(f"{ix} {iy} {float(log_h[ix, iy] / max_lh):.4f}")
    (OUT_DIR / "fig6b_outer_density.tsv").write_text("\n".join(b_lines) + "\n")

    # Panel 6c: Depth-stratified outer-test RMSE across models
    kin_ds = u4["Prefix_CTMC_Locked"]["depth_stratified_all7"]
    r0_ds = u4["Rung0_Equilibrium_Boltzmann_NTPShift"]["depth_stratified_all7"]
    fm_ds = u4["FM_BlackBox_Frozen"]["depth_stratified_all7"]
    mlp_ds = u4["MLP15_Tabular_BlackBox"]["depth_stratified_all7"]
    bin_labels = {
        "low_1_to_499": "1--499",
        "mid_500_to_1999": "500--1,999",
        "high_ge_2000": ">=2,000",
    }
    c_lines = ["idx\tbin\tlabel\tn\tkin_rmse\tr0_rmse\tfm_rmse\tmlp_rmse"]
    for idx_b, bk in enumerate(["low_1_to_499", "mid_500_to_1999", "high_ge_2000"]):
        if bk in kin_ds and isinstance(kin_ds[bk], dict) and kin_ds[bk].get("rmse_pp") is not None:
            c_lines.append(
                f"{idx_b}\t{bk}\t{bin_labels[bk]}\t{kin_ds[bk]['n']}\t{kin_ds[bk]['rmse_pp']:.4f}\t"
                f"{r0_ds[bk]['rmse_pp']:.4f}\t{fm_ds[bk]['rmse_pp']:.4f}\t{mlp_ds[bk]['rmse_pp']:.4f}"
            )
    (OUT_DIR / "fig6c_depth_strata.tsv").write_text("\n".join(c_lines) + "\n")

    # Panel 6d: Prospective auxiliary sealed cohorts (U019, U017, U020, U018)
    u19 = vault["U019_132nt_dBulge_prospective_outer_test_8192"]
    u17 = vault["U017_BlockB_WT_U44_prospective_outer_test_16curves"]
    u18 = vault["U018_7site_4base_prospective_outer_test"]
    u20 = vault["U020_P1_P2loop_prospective_outer_test_2048"]
    d_lines = [
        "idx\tcohort\tn\trmse\trho",
        f"0\tU004_all7\t{u4['Prefix_CTMC_Locked']['all7']['n']}\t{u4['Prefix_CTMC_Locked']['all7']['rmse_pp']:.4f}\t{u4['Prefix_CTMC_Locked']['all7']['spearman_rho']:.4f}",
        f"1\tU020_P1xP2\t{u20['n']}\t{u20['rmse_pp']:.4f}\t{u20['spearman_rho']:.4f}",
        f"2\tU017_3p16mM\t{u17['isolated_3p16mM_stress']['n']}\t{u17['isolated_3p16mM_stress']['rmse_pp']:.4f}\t{u17['isolated_3p16mM_stress']['spearman_rho']:.4f}",
        f"3\tU017_5dose\t{u17['matched_5dose_pooled']['n']}\t{u17['matched_5dose_pooled']['rmse_pp']:.4f}\t{u17['matched_5dose_pooled']['spearman_rho']:.4f}",
        f"4\tU019_32anc\t{u19['calibrated_32anchor_pooled']['n']}\t{u19['calibrated_32anchor_pooled']['rmse_pp']:.4f}\t{u19['calibrated_32anchor_pooled']['spearman_rho']:.4f}",
        f"5\tU018_4base\t{u18['all_sealed_1025']['n']}\t{u18['all_sealed_1025']['rmse_pp']:.4f}\t{u18['all_sealed_1025']['spearman_rho']:.4f}",
    ]
    (OUT_DIR / "fig6d_aux_cohorts.tsv").write_text("\n".join(d_lines) + "\n")

    kin_all7 = u4["Prefix_CTMC_Locked"]["all7"]
    kin_ep4 = u4["Prefix_CTMC_Locked"]["endpoint4"]
    kin_nll = u4["Prefix_CTMC_Locked"]["heldout_betabinom_likelihood"]["marginal_zero_offset_nll"]
    n_fmt = f"{int(kin_all7['n']):,}".replace(",", "{,}")
    macros_tex = "\n".join([
        f"\\def\\FigSixKinAllRMSE{{{kin_all7['rmse_pp']:.2f}}}",
        f"\\def\\FigSixKinEpRMSE{{{kin_ep4['rmse_pp']:.2f}}}",
        f"\\def\\FigSixKinRTwo{{{kin_all7['r2']:.4f}}}",
        f"\\def\\FigSixKinN{{{n_fmt}}}",
        f"\\def\\FigSixKinNLL{{{kin_nll:.3f}}}",
        f"\\def\\FigSixRhoUFour{{{kin_all7['spearman_rho']:.3f}}}",
        f"\\def\\FigSixRhoUTwenty{{{u20['spearman_rho']:.3f}}}",
        f"\\def\\FigSixRhoUSeventeenHi{{{u17['isolated_3p16mM_stress']['spearman_rho']:.3f}}}",
        f"\\def\\FigSixRhoUSeventeenFive{{{u17['matched_5dose_pooled']['spearman_rho']:.3f}}}",
        f"\\def\\FigSixRhoUNineteen{{{u19['calibrated_32anchor_pooled']['spearman_rho']:.3f}}}",
        f"\\def\\FigSixRhoUEighteen{{{u18['all_sealed_1025']['spearman_rho']:.3f}}}",
    ]) + "\n"
    (OUT_DIR / "fig6_summary_macros.tex").write_text(macros_tex)

    return {
        "u004_kin_ep4": round(kin_ep4["rmse_pp"], 3),
        "u004_kin_all7": round(kin_all7["rmse_pp"], 3),
        "u004_kin_r2": round(kin_all7["r2"], 4),
    }


def main() -> None:
    summary = {
        "fig1": export_fig1(),
        "fig3": export_fig3(),
        "fig4": export_fig4(),
        "fig5": export_fig5(),
        "fig6": export_fig6(),
    }
    (OUT_DIR / "summary_constants.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
