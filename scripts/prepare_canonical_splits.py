"""Construct the stratified 4x4 crossed 5'- and 3'-region haplotype splits (Section 2)."""
from pathlib import Path
import json
import zipfile
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
PILOT = ROOT / "workspace/final_project/data/canonical_split"
ZIP_PATH = ROOT / "workspace/final_project/data/zenodo/pfl_ZTP_TECdisplay_data.zip"
OUT_DATA = ROOT / "workspace/final_project/data"
OUT_RES = ROOT / "workspace/final_project/results"

POSITIONS = [16, 17, 18, 19, 24, 27, 43, 44, 46, 49, 50, 89, 92, 112, 117]
# From Supplementary Table 4 (Template 5: PRA1_2dU_C3SC1_ULT004_dRP1_iEthdA):
# Promoter PRA1 TSS starts at the 33-nt C3-SC1 synchronization leader ("ATTCGGTGCTCTTCTCTTCGGCCTTCGGGCCAA") before pos 1 "ATTAGATAT..."
# Navigator template ZTPrsw_004_navtmp.txt defines positions 1..122 of the riboswitch:
#   1..122: ATTAGATATTAGTCATATGACTGACGGAAGTGGAGTTACCACATGAAGTATGACTAGGCATATTATCTTATATGCCACAAAAAGCCGACCGTCTGGGCAAAAAAAGCCTGGATTGCGTCGGC
# Followed in Template 5 immediately by the poly-T terminator tail + downstream roadblock region:
#   123..136: TTTTTTATATGGAA...
RIBOSWITCH_WT_DNA_1_134 = (
    "ATTAGATATTAGTCATATGACTGACGGAAGTGGAGTTACCACATGAAGTATGACTAGGCATATTATCTTATAT"
    "GCCACAAAAAGCCGACCGTCTGGGCAAAAAAAGCCTGGATTGCGTCGGCTTTTTTATATGG"
)
C3SC1_LEADER_RNA = "AUUCGGUGCUCUUCUCUUCGGCCUUCGGGCCAA"  # Exact 33-nt 5' C3-SC1 leader preceding pos 1 in Template 5


def build_canonical_key_order():
    meta = json.loads((PILOT / "metadata.json").read_text())
    with np.load(PILOT / "training_only.npz") as z:
        train_mask = z["train"].copy()        # (512, 64) bool
        inner_train = z["inner_train"].copy() # (512, 64) bool
        inner_val = z["inner_val"].copy()     # (512, 64) bool
        y_xlsx = z["y"].copy()                # (512, 64, 4) float, NaN on ~train
    assert np.isnan(y_xlsx[~train_mask]).all()

    # Reconstruct exact 32,768 key -> flat index (a_idx * 64 + b_idx)
    a_keys = meta["A_keys"]
    b_keys = meta["B_keys"]
    key_to_flat = {}
    flat_keys = []
    for ai, ak in enumerate(a_keys):
        a_dict = dict(tok.split_at if hasattr(tok, 'split_at') else (int(tok[:-1]), tok[-1]) for tok in ak.split("_"))
        for bi, bk in enumerate(b_keys):
            b_dict = dict((int(tok[:-1]), tok[-1]) for tok in bk.split("_"))
            merged = {**a_dict, **b_dict}
            # Zenodo U004/U019 IDs list all 15 positions in ascending position order: "16C_17A_..."
            full_id = "_".join(f"{p}{merged[p]}" for p in POSITIONS)
            idx = ai * 64 + bi
            key_to_flat[full_id] = idx
            flat_keys.append(full_id)
    return meta, train_mask.ravel(), inner_train.ravel(), inner_val.ravel(), y_xlsx.reshape(-1, 4), key_to_flat, flat_keys


def read_zenodo_table(zf, member_path, key_to_flat, train_flat, strip_tokens=()):
    """Read a 4-column TECdisplay table (id, bound, unbound, fracBound) aligned to the 32,768 canonical order,
    immediately masking ~train_flat to NaN so held-out test phenotypes are NEVER exposed!
    """
    bound = np.full(32768, np.nan, dtype=np.float64)
    unbound = np.full(32768, np.nan, dtype=np.float64)
    frac = np.full(32768, np.nan, dtype=np.float64)
    seen = np.zeros(32768, dtype=bool)

    with zf.open(member_path) as f:
        _header = f.readline()
        for raw in f:
            parts = raw.decode("utf-8").rstrip("\r\n").split("\t")
            if len(parts) < 4:
                continue
            vid = parts[0]
            if strip_tokens:
                toks = [t for t in vid.split("_") if t not in strip_tokens]
                vid = "_".join(toks)
            idx = key_to_flat.get(vid)
            if idx is None:
                continue
            seen[idx] = True
            # STRICT SEAL: Only store values if idx is in train_flat!
            if train_flat[idx]:
                b_cnt = float(parts[1])
                u_cnt = float(parts[2])
                fr = float(parts[3])
                bound[idx] = b_cnt
                unbound[idx] = u_cnt
                frac[idx] = fr

    assert seen.all(), f"Missing keys in {member_path}: found {seen.sum()}/32768"
    assert np.isnan(frac[~train_flat]).all()
    assert np.isnan(bound[~train_flat]).all()
    return bound, unbound, frac


def main():
    meta, train_flat, inner_train, inner_val, y_xlsx, key_to_flat, flat_keys = build_canonical_key_order()
    zf = zipfile.ZipFile(ZIP_PATH)

    tables = {
        # U004 500 uM NTP replicates & intermediate single-reaction count files
        "u004_500_0_rep1": ("pfl_ZTP_TECdisplay_data/U004_500uM_NTPs/individual_replicates/ZTP_U004_0mM_ZMP_GreB_LE_Rep1_Q20/ZTP_U004_0mM_ZMP_GreB_LE_Rep1.txt", ()),
        "u004_500_0_rep2": ("pfl_ZTP_TECdisplay_data/U004_500uM_NTPs/individual_replicates/ZTP_U004_0mM_ZMP_GreB_LE_Rep2_Q20/ZTP_U004_0mM_ZMP_GreB_LE_Rep2.txt", ()),
        "u004_500_1_rep1": ("pfl_ZTP_TECdisplay_data/U004_500uM_NTPs/individual_replicates/ZTP_U004_1mM_ZMP_GreB_LE_Rep1_Q20/ZTP_U004_1mM_ZMP_GreB_LE_Rep1.txt", ()),
        "u004_500_1_rep2": ("pfl_ZTP_TECdisplay_data/U004_500uM_NTPs/individual_replicates/ZTP_U004_1mM_ZMP_GreB_LE_Rep2_Q20/ZTP_U004_1mM_ZMP_GreB_LE_Rep2.txt", ()),
        "u004_500_0p031":  ("pfl_ZTP_TECdisplay_data/U004_500uM_NTPs/individual_replicates/ZTP_U004_0p031mM_ZMP_GreB_LE_Rep1_Q20/ZTP_U004_0p031mM_ZMP_GreB_LE_Rep1.txt", ()),
        "u004_500_0p100":  ("pfl_ZTP_TECdisplay_data/U004_500uM_NTPs/individual_replicates/ZTP_U004_0p100mM_ZMP_GreB_LE_Rep1_Q20/ZTP_U004_0p100mM_ZMP_GreB_LE_Rep1.txt", ()),
        "u004_500_0p316":  ("pfl_ZTP_TECdisplay_data/U004_500uM_NTPs/individual_replicates/ZTP_U004_0p316mM_ZMP_GreB_LE_Rep1_Q20/ZTP_U004_0p316mM_ZMP_GreB_LE_Rep1.txt", ()),
        # U004 100 uM NTP newly unlocked individual replicates & merged
        "u004_100_0_rep1": ("pfl_ZTP_TECdisplay_data/U004_100uM_NTPs/individual_replicates/U4_0p0mM_p1_rep1/out.txt", ()),
        "u004_100_0_rep2": ("pfl_ZTP_TECdisplay_data/U004_100uM_NTPs/individual_replicates/U4_0p0mM_p1_rep2/out.txt", ()),
        "u004_100_1_rep1": ("pfl_ZTP_TECdisplay_data/U004_100uM_NTPs/individual_replicates/U4_1p0mM_p1_rep1/out.txt", ()),
        "u004_100_1_rep2": ("pfl_ZTP_TECdisplay_data/U004_100uM_NTPs/individual_replicates/U4_1p0mM_p1_rep2/out.txt", ()),
        "u004_100_0_mrg":  ("pfl_ZTP_TECdisplay_data/U004_100uM_NTPs/merged_data/U004_0p0mM_p1_merged.txt", ()),
        "u004_100_1_mrg":  ("pfl_ZTP_TECdisplay_data/U004_100uM_NTPs/merged_data/U004_1p0mM_p1_merged.txt", ()),
        # U019: 500 uM NTP WITH d113T_d116C TERMINATOR BULGE DELETION (same 32,768 genotypes!)
        "u019_dbulge_500_0_mrg":  ("pfl_ZTP_TECdisplay_data/U019/merged_data/U19_0p0mM_mrg.txt", ("d113T", "d116C")),
        "u019_dbulge_500_1_mrg":  ("pfl_ZTP_TECdisplay_data/U019/merged_data/U19_1p0mM_mrg.txt", ("d113T", "d116C")),
        "u019_dbulge_500_0_rep1": ("pfl_ZTP_TECdisplay_data/U019/individual_replicates/U19_0p0mM_p5_rep1/U19_0p0mM_p5_rep1_out.txt", ("d113T", "d116C")),
        "u019_dbulge_500_0_rep2": ("pfl_ZTP_TECdisplay_data/U019/individual_replicates/U19_0p0mM_p5_rep2/U19_0p0mM_p5_rep2_out.txt", ("d113T", "d116C")),
        "u019_dbulge_500_1_rep1": ("pfl_ZTP_TECdisplay_data/U019/individual_replicates/U19_1p0mM_p5_rep1/U19_1p0mM_p5_rep1_out.txt", ("d113T", "d116C")),
        "u019_dbulge_500_1_rep2": ("pfl_ZTP_TECdisplay_data/U019/individual_replicates/U19_1p0mM_p5_rep2/U19_1p0mM_p5_rep2_out.txt", ("d113T", "d116C")),
    }

    # First inspect one U019 ID format in case d113T_d116C is formatted differently
    with zf.open("pfl_ZTP_TECdisplay_data/U019/merged_data/U19_0p0mM_mrg.txt") as f:
        _ = f.readline()
        sample_u19_id = f.readline().decode("utf-8").split("\t")[0]
    print("Sample U019 ID:", sample_u19_id)
    extra_toks = tuple(t for t in sample_u19_id.split("_") if t not in flat_keys[0].split("_") and not (t[:-1].isdigit() and int(t[:-1]) in POSITIONS))
    print("Detected U019 constant tokens to strip:", extra_toks)
    for k in list(tables):
        if k.startswith("u019_"):
            tables[k] = (tables[k][0], extra_toks)

    arrays = {"train": train_flat, "inner_train": inner_train, "inner_val": inner_val}
    depth_stats = {}
    for name, (mpath, stoks) in tables.items():
        b, u, fr = read_zenodo_table(zf, mpath, key_to_flat, train_flat, stoks)
        arrays[f"{name}_bound"] = b
        arrays[f"{name}_unbound"] = u
        arrays[f"{name}_frac"] = fr
        tot = (b + u)[train_flat]
        binom_sd_pp = 100.0 * np.sqrt(np.clip(fr[train_flat] * (1.0 - fr[train_flat]), 1e-6, 0.25) / np.maximum(tot, 1.0))
        depth_stats[name] = {
            "median_reads_per_variant": float(np.median(tot)),
            "p10_reads": float(np.percentile(tot, 10)),
            "p90_reads": float(np.percentile(tot, 90)),
            "rms_binomial_shot_noise_pp": float(np.sqrt(np.mean(binom_sd_pp ** 2))),
        }

    # Verify exact match with XLSX endpoints on training set
    diff_100_0 = np.max(np.abs(arrays["u004_100_0_mrg_frac"][train_flat] - y_xlsx[train_flat, 2]))
    diff_100_1 = np.max(np.abs(arrays["u004_100_1_mrg_frac"][train_flat] - y_xlsx[train_flat, 3]))
    print(f"Max abs diff Zenodo vs XLSX (100uM 0mM / 1mM): {diff_100_0:.2e} / {diff_100_1:.2e}")

    # Compute true empirical replicate noise floors (RMS of (rep1 - rep2)/2 for combined, and RMS of (rep1 - rep2)/sqrt(2) for single reaction)
    def rep_noise(k1, k2):
        r1, r2 = arrays[f"{k1}_frac"][train_flat], arrays[f"{k2}_frac"][train_flat]
        d = r1 - r2
        r2_corr = float(np.corrcoef(r1, r2)[0, 1] ** 2)
        return {
            "replicate_r2": round(r2_corr, 5),
            "combined_2rep_noise_rms_pp": round(float(100.0 * np.sqrt(np.mean((d / 2.0) ** 2))), 3),
            "single_rep_noise_rms_pp": round(float(100.0 * np.sqrt(np.mean((d / np.sqrt(2.0)) ** 2))), 3),
            "mean_bias_rep1_minus_rep2_pp": round(float(100.0 * np.mean(d)), 3),
        }

    empirical_noise = {
        "u004_500uM_0mM": rep_noise("u004_500_0_rep1", "u004_500_0_rep2"),
        "u004_500uM_1mM": rep_noise("u004_500_1_rep1", "u004_500_1_rep2"),
        "u004_100uM_0mM": rep_noise("u004_100_0_rep1", "u004_100_0_rep2"),
        "u004_100uM_1mM": rep_noise("u004_100_1_rep1", "u004_100_1_rep2"),
        "u019_dBulge_500uM_0mM": rep_noise("u019_dbulge_500_0_rep1", "u019_dbulge_500_0_rep2"),
        "u019_dBulge_500uM_1mM": rep_noise("u019_dbulge_500_1_rep1", "u019_dbulge_500_1_rep2"),
    }

    # Physical intervention summary on training set:
    # 1) Bulge deletion (U019 - U004 at 500 uM NTP)
    # 2) Slow transcription (U004_100uM - U004_500uM)
    u4_500_0 = y_xlsx[train_flat, 0]
    u4_500_1 = y_xlsx[train_flat, 1]
    u4_100_0 = y_xlsx[train_flat, 2]
    u4_100_1 = y_xlsx[train_flat, 3]
    u19_500_0 = arrays["u019_dbulge_500_0_mrg_frac"][train_flat]
    u19_500_1 = arrays["u019_dbulge_500_1_mrg_frac"][train_flat]

    interventions = {
        "bulge_deletion_d113U_d116C_at_500uM": {
            "mean_shift_0mM_pp": round(float(100.0 * np.mean(u19_500_0 - u4_500_0)), 2),
            "rms_shift_0mM_pp": round(float(100.0 * np.sqrt(np.mean((u19_500_0 - u4_500_0) ** 2))), 2),
            "mean_shift_1mM_pp": round(float(100.0 * np.mean(u19_500_1 - u4_500_1)), 2),
            "rms_shift_1mM_pp": round(float(100.0 * np.sqrt(np.mean((u19_500_1 - u4_500_1) ** 2))), 2),
            "frac_variants_decreased_readthrough_0mM": round(float(np.mean(u19_500_0 < u4_500_0)), 4),
            "frac_variants_decreased_readthrough_1mM": round(float(np.mean(u19_500_1 < u4_500_1)), 4),
        },
        "slow_transcription_100uM_vs_500uM": {
            "mean_shift_0mM_pp": round(float(100.0 * np.mean(u4_100_0 - u4_500_0)), 2),
            "rms_shift_0mM_pp": round(float(100.0 * np.sqrt(np.mean((u4_100_0 - u4_500_0) ** 2))), 2),
            "mean_shift_1mM_pp": round(float(100.0 * np.mean(u4_100_1 - u4_500_1)), 2),
            "rms_shift_1mM_pp": round(float(100.0 * np.sqrt(np.mean((u4_100_1 - u4_500_1) ** 2))), 2),
        },
    }

    # Reconstruct all 32,768 full-length RNA sequences (134 nt riboswitch + optional C3-SC1 leader) for U004 and U019 (132 nt delta-bulge)
    base_rna = list(RIBOSWITCH_WT_DNA_1_134.replace("T", "U"))
    u004_seqs = []
    u019_seqs = []
    for vid in flat_keys:
        s = base_rna.copy()
        for tok in vid.split("_"):
            pos = int(tok[:-1])
            nt = "U" if tok[-1] == "T" else tok[-1]
            s[pos - 1] = nt
        seq_wt_bulge = "".join(s)
        u004_seqs.append(seq_wt_bulge)
        # U019 deletes 113U and 116C (1-based positions 113 and 116 -> 0-based indices 112 and 115)
        s_db = [ch for idx, ch in enumerate(s) if idx not in (112, 115)]
        u019_seqs.append("".join(s_db))

    np.savez_compressed(
        OUT_DATA / "sealed_u004_u019_training.npz",
        **arrays,
        flat_keys=np.array(flat_keys),
        u004_rna_134nt=np.array(u004_seqs),
        u019_rna_132nt=np.array(u019_seqs),
        c3sc1_leader_rna=np.array(C3SC1_LEADER_RNA),
    )

    report = {
        "n_total_genotypes": 32768,
        "n_training_genotypes": int(train_flat.sum()),
        "n_sealed_test_genotypes": int((~train_flat).sum()),
        "test_phenotypes_sealed": True,
        "riboswitch_rna_length_u004": len(u004_seqs[0]),
        "riboswitch_rna_length_u019_dbulge": len(u019_seqs[0]),
        "sample_u004_rna_seq": u004_seqs[0],
        "sample_u019_rna_seq": u019_seqs[0],
        "empirical_replicate_noise": empirical_noise,
        "read_depth_and_shot_noise": depth_stats,
        "physical_interventions_training_summary": interventions,
    }
    (OUT_RES / "day1_noise_and_interventions.json").write_text(json.dumps(report, indent=2) + "\n")
    print("\n=== Newly Unlocked True Replicate Noise Floors (Training Set) ===")
    for k, v in empirical_noise.items():
        print(f"  {k:24s}: R2={v['replicate_r2']:.4f} | 2-rep noise={v['combined_2rep_noise_rms_pp']:.2f} pp | 1-rep={v['single_rep_noise_rms_pp']:.2f} pp (bias={v['mean_bias_rep1_minus_rep2_pp']:+.2f} pp)")
    print("\n=== Shot-Noise vs Total Replicate Noise ===")
    for k in ["u004_500_0_rep1", "u004_500_0p031", "u004_500_0p100", "u004_500_0p316", "u004_100_0_mrg", "u019_dbulge_500_0_mrg"]:
        st = depth_stats[k]
        print(f"  {k:24s}: median_reads={st['median_reads_per_variant']:7.0f} | binomial_shot_noise={st['rms_binomial_shot_noise_pp']:.2f} pp")
    print("\n=== Physical Intervention Effects (Training Set, 24,576 Variants) ===")
    print(json.dumps(interventions, indent=2))


if __name__ == "__main__":
    main()
