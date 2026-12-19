"""Held-out test evaluation across 8,192 primary variants and out-of-library test splits (Section 3.1 & Appendix Tables 1-2)."""
from __future__ import annotations

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import zipfile

import numpy as np
import torch
import torch.nn as nn

PROJ_ROOT = Path(__file__).resolve().parents[1]
if str(PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJ_ROOT))

from scripts.stage2_primary_and_ablations import (  # noqa: E402
    FMBlackBoxHead,
    FROZEN_SPLIT_SHA256,
    POS_15,
    Rung0EquilibriumHead,
    build_epistasis_squares_compact,
    build_interim_features,
    make_rxn_offset_vec,
    paired_crossed_block_bootstrap_ci,
    paired_square_delta_i_bootstrap_ci,
)
from scripts.stage3_transfer_and_scaling import (  # noqa: E402
    empirical_frac_from_2reps_compact,
    predict_batched_tokens,
    rmse_and_r2,
    verify_s3a_manifest,
)
from scripts.stage0_clean_manifest_and_external import (  # noqa: E402
    U004_RAW_RXN_FILES,
    U017_DOSE_SPECS,
    U018_RAW_RXN_FILES,
    U019_RAW_RXN_FILES,
    U020_RAW_RXN_FILES,
    build_library_maps,
    get_all_s4_required_zip_members,
    load_canonical_15site_split,
    parse_strict_count_table,
)
from src.prefix_ctmc import (  # noqa: E402
    RibonanzaBackbone,
    PrefixCTMCModel,
    beta_binomial_nll_fp64,
)

MODEL_DIR = PROJ_ROOT / "models/ribonanzanet_pretrained"
SPLIT_DIR = PROJ_ROOT / "data/canonical_split"
RES_DIR = PROJ_ROOT / "results"
CKPT_DIR = PROJ_ROOT / "checkpoints"
ZIP_PATH = PROJ_ROOT / "data/zenodo/pfl_ZTP_TECdisplay_data.zip"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def claim_vault_once(lock_path: Path, preflight_sha256: str) -> None:
    payload = json.dumps(
        {
            "state": "OPENED",
            "preflight_manifest_sha256": preflight_sha256,
            "opened_unix": time.time(),
        },
        sort_keys=True,
        allow_nan=False,
    ).encode("utf-8")
    try:
        fd = os.open(lock_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as exc:
        raise RuntimeError(f"GOVERNANCE BLOCK: Outer-test vault lock {lock_path} already exists!") from exc
    with os.fdopen(fd, "wb") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())


def square_values(values: np.ndarray, sq: np.ndarray) -> np.ndarray:
    return values[sq[:, 3]] - values[sq[:, 1]] - values[sq[:, 2]] + values[sq[:, 0]]


def score_all_square_types(pred7: np.ndarray, obs7: np.ndarray, squares: dict[str, np.ndarray]) -> dict:
    out = {}
    for kind, sq in squares.items():
        ip = square_values(pred7, sq)
        iy = square_values(obs7, sq)
        out[kind] = {
            "n_squares": int(len(sq)),
            "endpoint4_I": rmse_and_r2(ip[:, [0, 4, 5, 6]].ravel(), iy[:, [0, 4, 5, 6]].ravel()),
            "delta_I_316uM": rmse_and_r2(ip[:, 3] - ip[:, 0], iy[:, 3] - iy[:, 0]),
            "delta_I_1mM_500uM": rmse_and_r2(ip[:, 4] - ip[:, 0], iy[:, 4] - iy[:, 0]),
            "delta_I_1mM_100uM": rmse_and_r2(ip[:, 6] - ip[:, 5], iy[:, 6] - iy[:, 5]),
        }
    return out


def depth_stratified_rmse(pred7: np.ndarray, obs7: np.ndarray, depth7: np.ndarray) -> dict:
    strata = {}
    for lbl, lo, hi in [("low_1_to_499", 1, 500), ("mid_500_to_1999", 500, 2000), ("high_ge_2000", 2000, 10**12)]:
        m = (depth7 >= lo) & (depth7 < hi) & np.isfinite(obs7)
        strata[lbl] = rmse_and_r2(pred7[m], obs7[m]) if np.any(m) else {"n": 0, "rmse_pp": None, "r2": None, "spearman_rho": None}
    return strata


def main():
    t0 = time.time()
    out_vault_json = RES_DIR / "stage4_final_outer_test_vault.json"
    lock_path = RES_DIR / "STAGE4_VAULT_CLAIM.lock"
    pre_hashes_path = RES_DIR / "pre_vault_locked_hashes.json"

    if out_vault_json.exists() or lock_path.exists():
        raise RuntimeError("Outer-test vault has already been claimed or executed!")
    if not pre_hashes_path.exists():
        raise RuntimeError(f"Missing {pre_hashes_path}: commit pre-vault locked input hashes before running S4!")
    if not ZIP_PATH.exists():
        raise FileNotFoundError(f"Missing raw Zenodo archive for S4 vault: {ZIP_PATH}")

    # 1. Strict Comprehensive Preflight Verification BEFORE claiming vault or opening raw outcomes!
    committed = json.loads(pre_hashes_path.read_text())
    required_files = {
        "locked_s2_prefix_ctmc": CKPT_DIR / "locked_s2_prefix_ctmc.pt",
        "locked_s2_baselines": CKPT_DIR / "locked_s2_baselines.pt",
        "stage2_dev_results": RES_DIR / "stage2_dev_results.json",
        "stage3a_manifest": RES_DIR / "stage3a_manifest.json",
        "stage3_full_results": RES_DIR / "stage3_full_results.json",
        "canonical_split_metadata": SPLIT_DIR / "metadata.json",
        "canonical_split_training_only": SPLIT_DIR / "training_only.npz",
        "ribonanzanet_pretrained_weights": MODEL_DIR / "RibonanzaNet.pt",
            }
    verified_shas = {}
    for k_nm, p_req in required_files.items():
        if not p_req.exists():
            raise FileNotFoundError(f"Preflight failed: missing {p_req}")
        cur_h = sha256_file(p_req)
        if k_nm not in committed or committed[k_nm] != cur_h:
            raise RuntimeError(f"Preflight hash mismatch on {k_nm}: expected {committed.get(k_nm)}, got {cur_h}")
        verified_shas[k_nm] = cur_h

    meta_json = json.loads((SPLIT_DIR / "metadata.json").read_text())
    if meta_json.get("frozen_split_sha256") != FROZEN_SPLIT_SHA256:
        raise RuntimeError("Canonical split frozen_split_sha256 mismatch!")

    s3a_manifest_sha = verify_s3a_manifest(RES_DIR / "stage3a_manifest.json")
    s3_saved = json.loads((RES_DIR / "stage3_full_results.json").read_text())
    if s3_saved.get("status") != "STAGE3_COMPLETE" or s3_saved.get("s3a_manifest_sha256") != s3a_manifest_sha:
        raise RuntimeError("Preflight failed: Stage S3 status or internal S3A manifest SHA-256 mismatch")

    curve = s3_saved.get("s3b_scaling_curve", [])
    expected_budgets = [2048, 8192, 24576, 98304, 262144, 524288]
    if [r.get("n_train_sequences_u015_plus_u016") for r in curve] != expected_budgets:
        raise RuntimeError("Preflight failed: S3B scaling curve budgets incomplete or out of order")
    for r in curve:
        if r.get("actual_distinct_sequences_exposed") != r.get("n_train_sequences_u015_plus_u016"):
            raise RuntimeError(f"Preflight failed: S3B distinct exposure mismatch in {r}")
        if r.get("combined_u015_u016_val_32kpanel_rmse_pp") is None:
            raise RuntimeError(f"Preflight failed: S3B missing validation metric in {r}")
    fin_262k = curve[-1].get("full_262144_inner_val_evaluation")
    if not isinstance(fin_262k, dict):
        raise RuntimeError("Preflight failed: final 524,288 S3B point missing full_262144_inner_val_evaluation dict")
    for req_k in ("u015_all131072", "u016_all131072", "combined_all262144", "deletion_by_loop_Ij_122880"):
        sub_m = fin_262k.get(req_k)
        if not isinstance(sub_m, dict) or int(sub_m.get("n", 0)) <= 0 or sub_m.get("rmse_pp") is None or not math.isfinite(float(sub_m["rmse_pp"])):
            raise RuntimeError(f"Preflight failed: incomplete or nonfinite final S3B metric record {req_k}: {sub_m}")

    # Bind U019 32-anchor offset directly to the SHA-256-verified frozen S3A summary AND cross-check S3 full summary!
    s3a_frozen = json.loads((RES_DIR / "stage3a_zeroshot_and_3d_audit.json").read_text())
    delta_u19_32 = float(s3a_frozen["U019_132nt_dBulge_transfer"]["calibrated_32anchor_offset"])
    delta_u19_s3 = float(s3_saved["s3a_zeroshot_and_physical_audit"]["U019_132nt_dBulge_transfer"]["calibrated_32anchor_offset"])
    if not math.isfinite(delta_u19_32) or delta_u19_32 != delta_u19_s3:
        raise RuntimeError(f"Preflight failed: U019 32-anchor offset mismatch or nonfinite ({delta_u19_32} vs {delta_u19_s3})")

    # Directory-only ZIP member existence check (reads ONLY ZIP central directory, zero file contents opened!)
    req_members = get_all_s4_required_zip_members()
    assert len(req_members) == 31
    with zipfile.ZipFile(ZIP_PATH) as zf_check:
        names_set = set(zf_check.namelist())
    missing_members = [m for m in req_members if m not in names_set]
    if missing_members:
        raise FileNotFoundError(f"Preflight failed: missing {len(missing_members)} raw ZIP members: {missing_members[:3]}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(CKPT_DIR / "locked_s2_prefix_ctmc.pt", map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    tf32_on = bool(cfg.get("tf32_enabled", True))
    torch.backends.cuda.matmul.allow_tf32 = tf32_on
    torch.backends.cudnn.allow_tf32 = tf32_on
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
    kin_log_phi = torch.tensor(float(ckpt["observation_state"]["log_phi"]), dtype=torch.float64, device=device)
    kin_roff = torch.tensor(ckpt["observation_state"]["roff"], dtype=torch.float64, device=device)

    base_ckpt = torch.load(CKPT_DIR / "locked_s2_baselines.pt", map_location="cpu", weights_only=False)
    if int(base_ckpt.get("train_population_size", 0)) != 24576 or int(cfg.get("train_population_size", 0)) != 24576:
        raise RuntimeError("Preflight failed: locked models do not share equal 24,576 train_dev population")

    def _load_r0_head(key_nm: str):
        rc = base_ckpt[key_nm]
        hm = Rung0EquilibriumHead(top_b=int(rc["top_b"]), allow_ntp_shift=bool(rc["allow_ntp_shift"])).to(device)
        hm.load_state_dict({k: v.to(device) for k, v in rc["head_state"].items()})
        hm.eval()
        return hm, rc["log_phi"].to(device=device, dtype=torch.float64), rc["roff"].to(device=device, dtype=torch.float64)

    r0_pure_head, r0_pure_lphi, r0_pure_roff = _load_r0_head("Rung0_Equilibrium_Boltzmann_Pure")
    r0_head, r0_log_phi, r0_roff = _load_r0_head("Rung0_Equilibrium_Boltzmann_NTPShift")

    fmbb_cfg = base_ckpt["FM_BlackBox_Frozen"]
    fmbb_head = FMBlackBoxHead().to(device)
    fmbb_head.load_state_dict({k: v.to(device) for k, v in fmbb_cfg["head_state"].items()})
    fmbb_head.eval()
    fmbb_log_phi = fmbb_cfg["log_phi"].to(device=device, dtype=torch.float64)
    fmbb_roff = fmbb_cfg["roff"].to(device=device, dtype=torch.float64)

    mlp_cfg = base_ckpt["MLP15_Tabular_BlackBox"]
    mlp15_net = nn.Sequential(nn.Linear(18, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 1)).to(device)
    mlp15_net.load_state_dict({k: v.to(device) for k, v in mlp_cfg["net_state"].items()})
    mlp15_net.eval()
    mlp15_log_phi = mlp_cfg["log_phi"].to(device=device, dtype=torch.float64)
    mlp15_roff = mlp_cfg["roff"].to(device=device, dtype=torch.float64)

    split_info = load_canonical_15site_split()
    lib_maps = build_library_maps(split_info)
    outer_mask = split_info["outer_test"].astype(bool)
    outer_bg_id = np.flatnonzero(outer_mask).astype(np.int32)
    if len(outer_bg_id) != 8192:
        raise RuntimeError("Outer-test cardinality != 8192")

    preflight_sha = hashlib.sha256(json.dumps(verified_shas, sort_keys=True).encode("utf-8")).hexdigest()

    # 2. ATOMIC NON-RESETTABLE VAULT CLAIM BEFORE READING ANY RAW TEST OUTCOMES!
    claim_vault_once(lock_path, preflight_sha)
    print(f"[VAULT OPENED] Claimed atomic one-shot lock {lock_path} (preflight={preflight_sha})", flush=True)

    # 3. Score ONLY the 8,192 outer_test genotypes across locked models
    u004_outer_toks = split_info["u004_toks"][outer_bg_id]
    u019_outer_toks = split_info["u019_toks"][outer_bg_id]
    x15_outer = np.where(np.isin(u004_outer_toks[:, [p - 1 for p in POS_15]], [2, 3]), 1.0, -1.0).astype(np.float64)

    z7 = torch.tensor([0.0, 0.0316, 0.100, 0.316, 1.0, 0.0, 1.0], dtype=torch.float64, device=device)
    s7 = torch.tensor([False, False, False, False, False, True, True], dtype=torch.bool, device=device)
    rxn_to_cond = np.array([0, 0, 1, 2, 3, 4, 4, 5, 5, 6, 6], dtype=np.int64)

    p_kin = predict_batched_tokens(
        locked_model, u004_outer_toks, z7, s7, device, batch_size=256, use_bf16_trunk=bool(cfg.get("use_bf16_trunk", True))
    )

    def _predict_tabular(pack_key: str, mode: str) -> np.ndarray:
        f_mat = torch.tensor(build_interim_features(x15_outer, mode), dtype=torch.float64, device=device)
        W = base_ckpt[pack_key]["W"].to(device=device, dtype=torch.float64)
        b = base_ckpt[pack_key]["b"].to(device=device, dtype=torch.float64)
        with torch.no_grad():
            return torch.sigmoid(b.unsqueeze(0) + f_mat @ W.T).detach().cpu().numpy()

    p_m0 = _predict_tabular("M0_SingleSite", "M0")
    p_m1 = _predict_tabular("M1_BasePairs", "M1")
    p_m2 = _predict_tabular("M2_Interim_Structures", "M2")
    p_m3 = _predict_tabular("M3_Pairwise120", "M3")
    p_m3n = _predict_tabular("M3_Nested124", "M3_Nested124")

    with torch.no_grad():
        X_t = torch.tensor(x15_outer, dtype=torch.float32, device=device).unsqueeze(1).expand(-1, 7, -1)
        c_f = torch.stack([torch.log10(z7.float() + 1e-3), (z7.float() > 0).float(), s7.float()], dim=-1).unsqueeze(0).expand(len(outer_bg_id), -1, -1)
        p_mlp15 = torch.sigmoid(mlp15_net(torch.cat([X_t, c_f], dim=-1)).squeeze(-1)).to(torch.float64).detach().cpu().numpy()

    # Precision-matched frozen-backbone inference (P1-25 fix: autocast ONLY around backbone, then float16 compact P_cand -> FP32 head!)
    bb_frozen = RibonanzaBackbone(MODEL_DIR, mode="frozen").to(device).eval()
    p_rung0_pure = np.empty((len(outer_bg_id), 7), dtype=np.float64)
    p_rung0 = np.empty((len(outer_bg_id), 7), dtype=np.float64)
    p_fm_bb = np.empty((len(outer_bg_id), 7), dtype=np.float64)
    ii134, jj134 = torch.triu_indices(134, 134, offset=4, device=device)
    frz_bf16 = bool(base_ckpt.get("use_bf16_trunk", cfg.get("use_bf16_trunk", True)))
    with torch.no_grad():
        for s in range(0, len(outer_bg_id), 256):
            e = min(s + 256, len(outer_bg_id))
            bt = torch.tensor(u004_outer_toks[s:e], dtype=torch.long, device=device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(frz_bf16 and device.type == "cuda")):
                h_b, p_b, _ = bb_frozen(bt)
            p_sym = 0.5 * (p_b + p_b.transpose(1, 2))
            h_f16 = h_b.float().to(torch.float16)
            pc_f16 = p_sym[:, ii134, jj134, :].float().to(torch.float16)
            p_rung0_pure[s:e] = r0_pure_head.forward_from_full(h_f16, pc_f16, z7, s7).detach().cpu().numpy()
            p_rung0[s:e] = r0_head.forward_from_full(h_f16, pc_f16, z7, s7).detach().cpu().numpy()
            p_fm_bb[s:e] = fmbb_head.forward_from_full(h_f16, pc_f16, z7, s7).detach().cpu().numpy()
    del bb_frozen
    torch.cuda.empty_cache()

    # 4. Read Raw Sealed Outer-Test Reaction Counts Once Inside Context Manager
    k15 = split_info["key15_to_bg"]
    with zipfile.ZipFile(ZIP_PATH) as zf:
        b11_outer_list, u11_outer_list = [], []
        for rf in U004_RAW_RXN_FILES:
            b_a, u_a, _ = parse_strict_count_table(zf, rf, k15, 32768)
            b11_outer_list.append(b_a[outer_bg_id])
            u11_outer_list.append(u_a[outer_bg_id])
        b11_outer = np.stack(b11_outer_list, axis=1).astype(np.int32)
        u11_outer = np.stack(u11_outer_list, axis=1).astype(np.int32)

        b4_u19_list, u4_u19_list = [], []
        for rf in U019_RAW_RXN_FILES:
            b_a, u_a, _ = parse_strict_count_table(zf, rf, k15, 32768, "_d113T_d116C")
            b4_u19_list.append(b_a[outer_bg_id])
            u4_u19_list.append(u_a[outer_bg_id])
        b4_u19_outer = np.stack(b4_u19_list, axis=1).astype(np.int32)
        u4_u19_outer = np.stack(u4_u19_list, axis=1).astype(np.int32)

        u17_sealed = lib_maps["u17_sealed"]
        assert int(u17_sealed.sum()) == 16
        u17_obs6_cols = []
        for _, folder_d, file_d, _ in U017_DOSE_SPECS:
            p1 = f"pfl_ZTP_TECdisplay_data/U017/individual_replicates/U17_{folder_d}_p5_rep1_rn1/U17_{file_d}_p5_rep1_rn1_out.txt"
            p2 = f"pfl_ZTP_TECdisplay_data/U017/individual_replicates/U17_{folder_d}_p5_rep2_rn1/U17_{file_d}_p5_rep2_rn1_out.txt"
            b1, u1, _ = parse_strict_count_table(zf, p1, lib_maps["u17_map"], 64)
            b2, u2, _ = parse_strict_count_table(zf, p2, lib_maps["u17_map"], 64)
            u17_obs6_cols.append(empirical_frac_from_2reps_compact(b1[u17_sealed], u1[u17_sealed], b2[u17_sealed], u2[u17_sealed]))
        u17_obs6 = np.stack(u17_obs6_cols, axis=1)

        u18_sealed_strict = lib_maps["u18_sealed"]
        u18_proj_sealed = lib_maps["u18_proj_sealed"]
        assert int(u18_proj_sealed.sum()) == 1024 and int(u18_sealed_strict.sum()) == 1025
        b1_18, u1_18, _ = parse_strict_count_table(zf, U018_RAW_RXN_FILES[0], lib_maps["u18_map"], 16384)
        b2_18, u2_18, _ = parse_strict_count_table(zf, U018_RAW_RXN_FILES[1], lib_maps["u18_map"], 16384)
        u18_obs_all1025 = empirical_frac_from_2reps_compact(
            b1_18[u18_sealed_strict], u1_18[u18_sealed_strict], b2_18[u18_sealed_strict], u2_18[u18_sealed_strict]
        )
        u18_is_proj1024 = u18_proj_sealed[u18_sealed_strict]

        u20_sealed = lib_maps["u20_sealed"]
        assert int(u20_sealed.sum()) == 2048
        b1_20, u1_20, _ = parse_strict_count_table(zf, U020_RAW_RXN_FILES[0], lib_maps["u20_map"], 8192)
        b2_20, u2_20, _ = parse_strict_count_table(zf, U020_RAW_RXN_FILES[1], lib_maps["u20_map"], 8192)
        u20_obs_2048 = empirical_frac_from_2reps_compact(
            b1_20[u20_sealed], u1_20[u20_sealed], b2_20[u20_sealed], u2_20[u20_sealed]
        )

    cond_rxns = {0: (0, 1), 1: (2,), 2: (3,), 3: (4,), 4: (5, 6), 5: (7, 8), 6: (9, 10)}
    obs7_outer = np.full((8192, 7), np.nan, dtype=np.float64)
    depth7_outer = np.zeros((8192, 7), dtype=np.int64)
    for c_i, r_tup in cond_rxns.items():
        bt = sum(b11_outer[:, r].astype(np.float64) for r in r_tup)
        ut = sum(u11_outer[:, r].astype(np.float64) for r in r_tup)
        nt = bt + ut
        depth7_outer[:, c_i] = nt.astype(np.int64)
        obs7_outer[:, c_i] = np.where(nt >= 1.0, bt / np.maximum(nt, 1.0), np.nan)

    test_squares = build_epistasis_squares_compact(x15_outer, np.ones(8192, dtype=bool))
    assert (len(test_squares["within_A"]), len(test_squares["cross"]), len(test_squares["within_B"])) == (1008, 6396, 128)

    b11_t = torch.tensor(b11_outer, dtype=torch.int32, device=device)
    u11_t = torch.tensor(u11_outer, dtype=torch.int32, device=device)

    def _reaction_nlls_11(pred7_np: np.ndarray, lphi_t: torch.Tensor | None, roff_t: torch.Tensor | None) -> dict:
        if lphi_t is None:
            return {
                "reaction_conditional_nll": None,
                "marginal_zero_offset_nll": None,
                "note": "Least-squares tabular baseline has no fitted Beta-Binomial dispersion parameter.",
            }
        with torch.no_grad():
            p11_t = torch.tensor(pred7_np[:, rxn_to_cond], dtype=torch.float64, device=device)
            nll_marg, _ = beta_binomial_nll_fp64(b11_t, u11_t, p11_t, lphi_t)
            off_vec = make_rxn_offset_vec(roff_t, device) if roff_t is not None else None
            nll_cond, _ = beta_binomial_nll_fp64(b11_t, u11_t, p11_t, lphi_t, off_vec)
            return {
                "reaction_conditional_nll": float(nll_cond.item()),
                "marginal_zero_offset_nll": float(nll_marg.item()),
            }

    def score_u004_outer(pred7: np.ndarray, lphi_t: torch.Tensor | None = None, roff_t: torch.Tensor | None = None) -> dict:
        ds_obs = (obs7_outer[:, 6] - obs7_outer[:, 5]) - (obs7_outer[:, 4] - obs7_outer[:, 0])
        ds_prd = (pred7[:, 6] - pred7[:, 5]) - (pred7[:, 4] - pred7[:, 0])
        return {
            "endpoint4": rmse_and_r2(pred7[:, [0, 4, 5, 6]].ravel(), obs7_outer[:, [0, 4, 5, 6]].ravel()),
            "intermediate3": rmse_and_r2(pred7[:, [1, 2, 3]].ravel(), obs7_outer[:, [1, 2, 3]].ravel()),
            "all7": rmse_and_r2(pred7.ravel(), obs7_outer.ravel()),
            "slow_ntp_delta_switch": rmse_and_r2(ds_prd, ds_obs),
            "heldout_betabinom_likelihood": _reaction_nlls_11(pred7, lphi_t, roff_t),
            "depth_stratified_all7": depth_stratified_rmse(pred7, obs7_outer, depth7_outer),
            "epistasis_squares": score_all_square_types(pred7, obs7_outer, test_squares),
        }

    all_true_8192 = np.ones(8192, dtype=bool)
    ds_obs_1d = ((obs7_outer[:, 6] - obs7_outer[:, 5]) - (obs7_outer[:, 4] - obs7_outer[:, 0]))[:, None]
    ds_kin_1d = ((p_kin[:, 6] - p_kin[:, 5]) - (p_kin[:, 4] - p_kin[:, 0]))[:, None]

    def _paired_outer_suite(p_base: np.ndarray) -> dict:
        ds_b_1d = ((p_base[:, 6] - p_base[:, 5]) - (p_base[:, 4] - p_base[:, 0]))[:, None]
        return {
            "endpoint4": paired_crossed_block_bootstrap_ci(p_base, p_kin, obs7_outer, all_true_8192, cols=(0, 4, 5, 6), bg_id=outer_bg_id),
            "all7": paired_crossed_block_bootstrap_ci(p_base, p_kin, obs7_outer, all_true_8192, cols=tuple(range(7)), bg_id=outer_bg_id),
            "intermediate3": paired_crossed_block_bootstrap_ci(p_base, p_kin, obs7_outer, all_true_8192, cols=(1, 2, 3), bg_id=outer_bg_id),
            "slow_ntp_delta_switch": paired_crossed_block_bootstrap_ci(ds_b_1d, ds_kin_1d, ds_obs_1d, all_true_8192, cols=(0,), bg_id=outer_bg_id),
            "cross_DeltaI_316uM": paired_square_delta_i_bootstrap_ci(p_base, p_kin, obs7_outer, test_squares["cross"], outer_bg_id, n_boot=10000),
        }

    # Prospective U019 outer-test evaluation (8,192 held-out deletion genotypes!)
    z2_f = torch.tensor([0.0, 1.0], dtype=torch.float64, device=device)
    s2_f = torch.tensor([False, False], dtype=torch.bool, device=device)
    kin_bf16 = bool(cfg.get("use_bf16_trunk", True))
    p_u19_raw = predict_batched_tokens(locked_model, u019_outer_toks, z2_f, s2_f, device, batch_size=256, use_bf16_trunk=kin_bf16)
    p_u19_c = np.clip(p_u19_raw, 1e-12, 1.0 - 1e-12)
    p_u19_cal = 1.0 / (1.0 + np.exp(-(np.log(p_u19_c / (1.0 - p_u19_c)) + delta_u19_32)))
    u19_obs0 = empirical_frac_from_2reps_compact(b4_u19_outer[:, 0], u4_u19_outer[:, 0], b4_u19_outer[:, 1], u4_u19_outer[:, 1])
    u19_obs1 = empirical_frac_from_2reps_compact(b4_u19_outer[:, 2], u4_u19_outer[:, 2], b4_u19_outer[:, 3], u4_u19_outer[:, 3])

    with torch.no_grad():
        b4_u19_t = torch.tensor(b4_u19_outer, dtype=torch.int32, device=device)
        u4_u19_t = torch.tensor(u4_u19_outer, dtype=torch.int32, device=device)
        nll_u19_raw = float(
            beta_binomial_nll_fp64(
                b4_u19_t, u4_u19_t, torch.tensor(p_u19_raw, dtype=torch.float64, device=device).repeat_interleave(2, dim=1), kin_log_phi
            )[0].item()
        )
        nll_u19_cal = float(
            beta_binomial_nll_fp64(
                b4_u19_t, u4_u19_t, torch.tensor(p_u19_cal, dtype=torch.float64, device=device).repeat_interleave(2, dim=1), kin_log_phi
            )[0].item()
        )

    # Prospective U017 (16 B_group==0 curves), U018 (1,025 sealed rows), U020 (2,048 sealed rows)
    z6_u17 = torch.tensor([0.0, 0.0316, 0.10, 0.316, 1.0, 3.16], dtype=torch.float64, device=device)
    p_u17_16 = predict_batched_tokens(locked_model, lib_maps["u17_toks"][u17_sealed], z6_u17, torch.zeros(6, dtype=torch.bool, device=device), device, use_bf16_trunk=kin_bf16)
    p_u18_1025 = predict_batched_tokens(
        locked_model, lib_maps["u18_toks"][u18_sealed_strict], torch.tensor([0.0], dtype=torch.float64, device=device), torch.tensor([False], device=device), device, use_bf16_trunk=kin_bf16
    )[:, 0]
    p_u20_2048 = predict_batched_tokens(
        locked_model, lib_maps["u20_toks"][u20_sealed], torch.tensor([0.0], dtype=torch.float64, device=device), torch.tensor([False], device=device), device, use_bf16_trunk=kin_bf16
    )[:, 0]

    vault = {
        "status": "ONE_SHOT_OUTER_TEST_VAULT_COMPLETED",
        "elapsed_sec": round(time.time() - t0, 2),
        "provenance_disclosure": (
            "All outer-test models (Prefix CTMC and all 9 matched baselines) were refitted on the identical 24,576 train_dev "
            "backgrounds and frozen with pre-committed SHA-256 digests prior to opening the vault. U004 4-endpoint M0-M3/MLP15 "
            "comparisons are retrospective relative to the course proposal/midterm design; Prefix CTMC, Rung0_Equilibrium, "
            "FM_BlackBox, intermediate doses, reaction NLLs, U019, U017, U018, and U020 outer-test evaluations are strictly prospective."
        ),
        "verified_preflight_sha256": verified_shas,
        "U004_outer_test_8192_equal_24576_train_population": {
            "M0_SingleSite": score_u004_outer(p_m0),
            "M1_BasePairs": score_u004_outer(p_m1),
            "M2_Interim_Structures": score_u004_outer(p_m2),
            "M3_Pairwise120": score_u004_outer(p_m3),
            "M3_Nested124": score_u004_outer(p_m3n),
            "Rung0_Equilibrium_Boltzmann_Pure": score_u004_outer(p_rung0_pure, r0_pure_lphi, r0_pure_roff),
            "Rung0_Equilibrium_Boltzmann_NTPShift": score_u004_outer(p_rung0, r0_log_phi, r0_roff),
            "FM_BlackBox_Frozen": score_u004_outer(p_fm_bb, fmbb_log_phi, fmbb_roff),
            "MLP15_Tabular_BlackBox": score_u004_outer(p_mlp15, mlp15_log_phi, mlp15_roff),
            "Prefix_CTMC_Locked": score_u004_outer(p_kin, kin_log_phi, kin_roff),
        },
        "paired_crossed_block_95ci_outer_test_10000draws": {
            "PrefixCTMC_vs_M2": _paired_outer_suite(p_m2),
            "PrefixCTMC_vs_M3_Nested124": _paired_outer_suite(p_m3n),
            "PrefixCTMC_vs_Rung0_Equilibrium_Pure": _paired_outer_suite(p_rung0_pure),
            "PrefixCTMC_vs_Rung0_Equilibrium_NTPShift": _paired_outer_suite(p_rung0),
            "PrefixCTMC_vs_FM_BlackBox": _paired_outer_suite(p_fm_bb),
            "PrefixCTMC_vs_MLP15": _paired_outer_suite(p_mlp15),
        },
        "U019_132nt_dBulge_prospective_outer_test_8192": {
            "zero_shot_pooled": rmse_and_r2(np.concatenate([p_u19_raw[:, 0], p_u19_raw[:, 1]]), np.concatenate([u19_obs0, u19_obs1])),
            "calibrated_32anchor_pooled": rmse_and_r2(np.concatenate([p_u19_cal[:, 0], p_u19_cal[:, 1]]), np.concatenate([u19_obs0, u19_obs1])),
            "deletion_shift_0mM": rmse_and_r2(p_u19_raw[:, 0] - p_kin[:, 0], u19_obs0 - obs7_outer[:, 0]),
            "deletion_shift_1mM": rmse_and_r2(p_u19_raw[:, 1] - p_kin[:, 4], u19_obs1 - obs7_outer[:, 4]),
            "marginal_zero_offset_betabinom_nll_zeroshot": nll_u19_raw,
            "marginal_zero_offset_betabinom_nll_32anchor": nll_u19_cal,
        },
        "U017_BlockB_WT_U44_prospective_outer_test_16curves": {
            "matched_5dose_pooled": rmse_and_r2(p_u17_16[:, :5].ravel(), u17_obs6[:, :5].ravel()),
            "isolated_3p16mM_stress": rmse_and_r2(p_u17_16[:, 5], u17_obs6[:, 5]),
        },
        "U018_7site_4base_prospective_outer_test": {
            "all_sealed_1025": rmse_and_r2(p_u18_1025, u18_obs_all1025),
            "projected_u004_outer_1024": rmse_and_r2(p_u18_1025[u18_is_proj1024], u18_obs_all1025[u18_is_proj1024]),
        },
        "U020_P1_P2loop_prospective_outer_test_2048": rmse_and_r2(p_u20_2048, u20_obs_2048),
    }

    # Write complete plotting & reaction-calibration NPZ BEFORE committing final vault JSON!
    tmp_npz = RES_DIR / "stage4_outer_test_predictions.tmp.npz"
    with tmp_npz.open("wb") as f_npz:
        np.savez_compressed(
            f_npz,
            outer_bg_id=outer_bg_id.astype(np.int32),
            bound11_outer=b11_outer.astype(np.int32),
            unbound11_outer=u11_outer.astype(np.int32),
            depth7_outer=depth7_outer.astype(np.int64),
            rxn_to_cond=np.array(rxn_to_cond, dtype=np.int32),
            kin_log_phi=float(kin_log_phi.detach().cpu().item()),
            kin_roff=kin_roff.detach().cpu().numpy().astype(np.float64),
            test_squares_cross=test_squares["cross"].astype(np.int32),
            test_squares_within_a=test_squares["within_A"].astype(np.int32),
            test_squares_within_b=test_squares["within_B"].astype(np.int32),
            obs7_outer=obs7_outer.astype(np.float64),
            p_kin_outer=p_kin.astype(np.float64),
            p_m0_outer=p_m0.astype(np.float64),
            p_m1_outer=p_m1.astype(np.float64),
            p_m2_outer=p_m2.astype(np.float64),
            p_m3_outer=p_m3.astype(np.float64),
            p_m3_nested124_outer=p_m3n.astype(np.float64),
            p_mlp15_outer=p_mlp15.astype(np.float64),
            p_rung0_pure_outer=p_rung0_pure.astype(np.float64),
            p_rung0_ntpshift_outer=p_rung0.astype(np.float64),
            p_fm_blackbox_outer=p_fm_bb.astype(np.float64),
            b4_u19_outer=b4_u19_outer.astype(np.int32),
            u4_u19_outer=u4_u19_outer.astype(np.int32),
            u19_obs0_outer=u19_obs0.astype(np.float64),
            u19_obs1_outer=u19_obs1.astype(np.float64),
            p_u19_raw_outer=p_u19_raw.astype(np.float64),
            p_u19_cal32_outer=p_u19_cal.astype(np.float64),
            u17_obs6_outer=u17_obs6.astype(np.float64),
            p_u17_16_outer=p_u17_16.astype(np.float64),
            u18_is_proj1024=u18_is_proj1024.astype(bool),
            u18_obs_1025_outer=u18_obs_all1025.astype(np.float64),
            p_u18_1025_outer=p_u18_1025.astype(np.float64),
            u20_obs_2048_outer=u20_obs_2048.astype(np.float64),
            p_u20_2048_outer=p_u20_2048.astype(np.float64),
        )
        f_npz.flush()
        os.fsync(f_npz.fileno())
    os.replace(tmp_npz, RES_DIR / "stage4_outer_test_predictions.npz")

    vault_bytes = json.dumps(vault, indent=2, allow_nan=False).encode("utf-8")
    tmp_out = RES_DIR / "stage4_final_outer_test_vault.json.tmp"
    with tmp_out.open("wb") as f:
        f.write(vault_bytes)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_out, out_vault_json)
    print(f"[VAULT COMPLETED IMMUTABLY] {out_vault_json}", flush=True)


if __name__ == "__main__":
    main()
