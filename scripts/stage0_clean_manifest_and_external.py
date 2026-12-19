"""Preprocess raw Zenodo TECdisplay counts and external datasets into clean .npz files (Section 2)."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time
import zipfile

import numpy as np
import openpyxl

PROJ = Path(__file__).resolve().parents[1]
ZIP_PATH = PROJ / "data/zenodo/pfl_ZTP_TECdisplay_data.zip"
SPLIT_DIR = PROJ / "data/canonical_split"
EXT_DIR = PROJ / "data/external"
OUT_DIR = PROJ / "data/processed"
RES_DIR = PROJ / "results"

POS_15 = [16, 17, 18, 19, 24, 27, 43, 44, 46, 49, 50, 89, 92, 112, 117]
POS_17 = [16, 17, 18, 19, 24, 27, 35, 37, 43, 44, 46, 49, 50, 89, 92, 112, 117]
POS_U17 = [24, 27, 89, 92, 112, 117]
POS_U18 = [22, 24, 44, 85, 97, 107, 121]
POS_U20 = [16, 17, 18, 19, 35, 37, 43, 44, 46, 49, 50]

WT_DNA_134 = (
    "ATTAGATATTAGTCATATGACTGACGGAAGTGGAGTTACCACATGAAGTATGACTAGGCATATTATCTTATAT"
    "GCCACAAAAAGCCGACCGTCTGGGCAAAAAAAGCCTGGATTGCGTCGGCTTTTTTATATGG"
)
WT_RNA_134 = WT_DNA_134.replace("T", "U")
C3SC1_LEADER_RNA_33 = "AUUCGGUGCUCUUCUCUUCGGCCUUCGGGCCAA"
TOK_MAP = {"A": 0, "C": 1, "G": 2, "U": 3}
DNA_TO_TOK = {"A": 0, "C": 1, "G": 2, "T": 3, "U": 3}
NUCLEOTIDES_DNA = ("A", "C", "G", "T")
PREFIX_GRID_134 = (20, 40, 60, 80, 100, 120, 134)
PREFIX_GRID_132 = (20, 40, 60, 80, 100, 120, 132)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def revcomp_rna(seq: str) -> str:
    comp = str.maketrans("ACGU", "UGCA")
    return seq.translate(comp)[::-1]


def load_canonical_15site_split():
    meta = json.loads((SPLIT_DIR / "metadata.json").read_text())
    with np.load(SPLIT_DIR / "training_only.npz") as z:
        train_mask = z["train"].copy().ravel()          # 24,576 True, 8,192 False
        inner_train = z["inner_train"].copy().ravel()   # 16,384 True
        inner_val = z["inner_val"].copy().ravel()       # 8,192 True
    assert train_mask.shape == (32768,)
    assert int(train_mask.sum()) == 24576
    assert int(inner_train.sum()) == 16384
    assert int(inner_val.sum()) == 8192
    assert not np.any(inner_train & inner_val)
    assert np.array_equal(inner_train | inner_val, train_mask)
    outer_test = ~train_mask
    assert int(outer_test.sum()) == 8192

    a_keys = meta["A_keys"]
    b_keys = meta["B_keys"]
    key15_to_bg = {}
    bg_to_key15 = []
    a_key_to_idx = {}
    b_key_to_idx = {}
    bg_to_a_idx = np.empty(32768, dtype=np.int32)
    bg_to_b_idx = np.empty(32768, dtype=np.int32)

    for ai, ak in enumerate(a_keys):
        a_dict = {int(t[:-1]): t[-1] for t in ak.split("_")}
        a_norm = "_".join(f"{p}{a_dict[p]}" for p in sorted(a_dict))
        a_key_to_idx[a_norm] = ai
        for bi, bk in enumerate(b_keys):
            b_dict = {int(t[:-1]): t[-1] for t in bk.split("_")}
            if ai == 0:
                b_norm = "_".join(f"{p}{b_dict[p]}" for p in sorted(b_dict))
                b_key_to_idx[b_norm] = bi
            merged = {**a_dict, **b_dict}
            full_id = "_".join(f"{p}{merged[p]}" for p in POS_15)
            idx = ai * 64 + bi
            key15_to_bg[full_id] = idx
            bg_to_key15.append(full_id)
            bg_to_a_idx[idx] = ai
            bg_to_b_idx[idx] = bi

    # Build uint8 token sequences for U004 (134 nt) and U019 (132 nt: delete 1-based 113 and 116)
    wt_toks = np.array([TOK_MAP[c] for c in WT_RNA_134], dtype=np.uint8)
    u004_toks = np.tile(wt_toks, (32768, 1))
    for idx, vid in enumerate(bg_to_key15):
        for tok in vid.split("_"):
            pos = int(tok[:-1])
            u004_toks[idx, pos - 1] = DNA_TO_TOK[tok[-1]]
    keep_132 = [i for i in range(134) if (i + 1) not in (113, 116)]
    u019_toks = u004_toks[:, keep_132].copy()
    assert u004_toks.shape == (32768, 134)
    assert u019_toks.shape == (32768, 132)

    # Verify the 640-record / 512-unique unseen-96nt-prefix inner-validation stratum
    p96_train = set(u004_toks[inner_train, :96].tobytes() for _ in [0])  # build row-wise below
    p96_train = {row.tobytes() for row in u004_toks[inner_train, :96]}
    val_indices = np.where(inner_val)[0]
    unseen_96_mask_on_all = np.zeros(32768, dtype=bool)
    unseen_96_set = set()
    for vi in val_indices:
        b96 = u004_toks[vi, :96].tobytes()
        if b96 not in p96_train:
            unseen_96_mask_on_all[vi] = True
            unseen_96_set.add(b96)
    assert int(unseen_96_mask_on_all.sum()) == 640, f"Expected 640 unseen 96nt val rows, got {unseen_96_mask_on_all.sum()}"
    assert len(unseen_96_set) == 512, f"Expected 512 unique unseen 96nt prefixes, got {len(unseen_96_set)}"

    b_groups = np.asarray(meta["B_groups"], dtype=np.int32)
    a_groups = np.asarray(meta["A_groups"], dtype=np.int32)
    # Verify outer_test === (A_group == B_group) and inner_val === (B_group == (A_group + 1) % 4)
    assert np.array_equal(outer_test, a_groups[bg_to_a_idx] == b_groups[bg_to_b_idx])
    assert np.array_equal(inner_val, b_groups[bg_to_b_idx] == (a_groups[bg_to_a_idx] + 1) % 4)

    return {
        "train_mask": train_mask,
        "inner_train": inner_train,
        "inner_val": inner_val,
        "outer_test": outer_test,
        "unseen_96_val_mask": unseen_96_mask_on_all,
        "key15_to_bg": key15_to_bg,
        "bg_to_key15": bg_to_key15,
        "a_key_to_idx": a_key_to_idx,
        "b_key_to_idx": b_key_to_idx,
        "a_groups": a_groups,
        "b_groups": b_groups,
        "bg_to_a_idx": bg_to_a_idx,
        "bg_to_b_idx": bg_to_b_idx,
        "u004_toks": u004_toks,
        "u019_toks": u019_toks,
    }


def compute_prefix_group_ids(toks: np.ndarray, grid: tuple[int, ...]) -> dict[str, np.ndarray]:
    """Offline precomputed static prefix equivalence IDs for zero-sort static batching."""
    out = {}
    for ell in grid:
        sub = np.ascontiguousarray(toks[:, :ell])
        view = sub.view(np.dtype((np.void, sub.shape[1] * sub.dtype.itemsize))).ravel()
        _, inv = np.unique(view, return_inverse=True)
        out[f"prefix_gid_{ell}"] = inv.astype(np.int32)
    return out


def parse_strict_count_table(
    zf: zipfile.ZipFile,
    member: str,
    key_to_idx: dict[str, int],
    n_expected: int,
    strip_suffix: str = "",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strict count parser enforcing 0 duplicate keys, 0 unknown IDs, and exact integer counts."""
    bound = np.empty(n_expected, dtype=np.int32)
    unbound = np.empty(n_expected, dtype=np.int32)
    frac_rep = np.empty(n_expected, dtype=np.float64)
    seen = np.zeros(n_expected, dtype=bool)
    dup_count = 0
    unknown_count = 0
    malformed_count = 0

    with zf.open(member) as f:
        _hdr = f.readline()
        for raw in f:
            line = raw.decode("utf-8").rstrip("\r\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 4:
                malformed_count += 1
                continue
            vid = parts[0]
            if strip_suffix and vid.endswith(strip_suffix):
                vid = vid[: -len(strip_suffix)]
            idx = key_to_idx.get(vid)
            if idx is None:
                unknown_count += 1
                continue
            if seen[idx]:
                dup_count += 1
                continue
            b_float = float(parts[1])
            u_float = float(parts[2])
            b_int = int(round(b_float))
            u_int = int(round(u_float))
            assert b_int >= 0 and u_int >= 0 and abs(b_float - b_int) == 0.0 and abs(u_float - u_int) == 0.0, (
                f"Non-integer or negative count in {member}: {parts}"
            )
            seen[idx] = True
            bound[idx] = b_int
            unbound[idx] = u_int
            frac_rep[idx] = float(parts[3]) if parts[3] not in ("NA", "nan", "NaN", "") else np.nan

    assert dup_count == 0, f"Duplicate keys ({dup_count}) in {member}"
    assert unknown_count == 0, f"Unrecognized IDs ({unknown_count}) in {member}"
    assert malformed_count == 0, f"Malformed rows ({malformed_count}) in {member}"
    assert int(seen.sum()) == n_expected, f"Incomplete rows ({seen.sum()}/{n_expected}) in {member}"
    return bound, unbound, frac_rep


def verify_all_cross_library_intersections(split_info: dict) -> dict:
    """Analytically & explicitly construct all 7 library sequence sets and verify all 8 intersections."""
    u004_seqs = {row.tobytes() for row in split_info["u004_toks"]}
    u019_seqs = {row.tobytes() for row in split_info["u019_toks"]}

    # U015 = U004 x 16 (35N, 37N); U016 = U019 x 16 (35N, 37N, before deletion pos 35 & 37 are 0-based 34 & 36)
    u015_toks = np.repeat(split_info["u004_toks"], 16, axis=0)
    n35 = np.tile(np.repeat(np.arange(4, dtype=np.uint8), 4), 32768)
    n37 = np.tile(np.tile(np.arange(4, dtype=np.uint8), 4), 32768)
    u015_toks[:, 34] = n35
    u015_toks[:, 36] = n37
    keep_132 = [i for i in range(134) if (i + 1) not in (113, 116)]
    u016_toks = u015_toks[:, keep_132]

    u015_seqs = {row.tobytes() for row in u015_toks}
    u016_seqs = {row.tobytes() for row in u016_toks}
    assert len(u015_seqs) == 524288 and len(u016_seqs) == 524288

    # U017: 64 variants at POS_U17 [24R, 27R, 89Y, 92Y, 112R, 117R] on WT template
    wt_toks = np.array([TOK_MAP[c] for c in WT_RNA_134], dtype=np.uint8)
    alleles_map = {
        16: ("C", "T"), 17: ("A", "G"), 18: ("C", "T"), 19: ("A", "G"),
        24: ("A", "G"), 27: ("A", "G"), 43: ("A", "G"), 44: ("A", "G"),
        46: ("A", "G"), 49: ("C", "T"), 50: ("A", "G"), 89: ("C", "T"),
        92: ("C", "T"), 112: ("A", "G"), 117: ("A", "G"),
    }

    def enum_library(var_positions):
        keys = []
        rows = []
        choices = [alleles_map[p] if p in alleles_map and p not in (22, 35, 37, 85, 97, 107, 121) else NUCLEOTIDES_DNA for p in var_positions]
        # Wait: in U018, 24 and 44 are N (all 4 bases)! Handled separately below.
        from itertools import product
        for comb in product(*choices):
            t = wt_toks.copy()
            for p, nt in zip(var_positions, comb):
                t[p - 1] = DNA_TO_TOK[nt]
            keys.append("_".join(f"{p}{nt}" for p, nt in zip(var_positions, comb)))
            rows.append(t)
        return keys, np.stack(rows, axis=0)

    u017_keys, u017_toks = enum_library(POS_U17)
    u020_keys, u020_toks = enum_library(POS_U20)

    from itertools import product
    u018_keys = []
    u018_rows = []
    for comb in product(NUCLEOTIDES_DNA, repeat=len(POS_U18)):
        t = wt_toks.copy()
        for p, nt in zip(POS_U18, comb):
            t[p - 1] = DNA_TO_TOK[nt]
        u018_keys.append("_".join(f"{p}{nt}" for p, nt in zip(POS_U18, comb)))
        u018_rows.append(t)
    u018_toks = np.stack(u018_rows, axis=0)

    u017_seqs = {row.tobytes() for row in u017_toks}
    u018_seqs = {row.tobytes() for row in u018_toks}
    u020_seqs = {row.tobytes() for row in u020_toks}

    inter = {
        "U004_cap_U015": len(u004_seqs & u015_seqs),
        "U019_cap_U016": len(u019_seqs & u016_seqs),
        "U004_cap_U020": len(u004_seqs & u020_seqs),
        "U015_cap_U020": len(u015_seqs & u020_seqs),
        "U004_cap_U018": len(u004_seqs & u018_seqs),
        "U015_cap_U018": len(u015_seqs & u018_seqs),
        "U017_cap_U018": len(u017_seqs & u018_seqs),
        "U018_cap_U020": len(u018_seqs & u020_seqs),
        "U004_cap_U017": len(u004_seqs & u017_seqs),
    }
    union_all = u004_seqs | u019_seqs | u015_seqs | u016_seqs | u017_seqs | u018_seqs | u020_seqs
    inter["distinct_union_sequences"] = len(union_all)

    assert inter["U004_cap_U015"] == 32768
    assert inter["U019_cap_U016"] == 32768
    assert inter["U004_cap_U020"] == 512
    assert inter["U015_cap_U020"] == 8192
    assert inter["U004_cap_U018"] == 4
    assert inter["U015_cap_U018"] == 4
    assert inter["U017_cap_U018"] == 2
    assert inter["U018_cap_U020"] == 2
    assert inter["distinct_union_sequences"] == 1065018

    # Project U017, U018, U020 onto U004 15-site background seal
    # Wait: WT has 44T (U44), which is OUTSIDE U004's 44R (A/G)! Let's check exact projection onto U004 15 variable positions!
    dna_by_tok = ("A", "C", "G", "T")

    def project_to_u004_bg(toks_arr: np.ndarray) -> np.ndarray:
        """Return U004 background index 0..32767 if all 15 U004 sites fall in U004 allele space, else -1."""
        bg_ids = np.full(toks_arr.shape[0], -1, dtype=np.int32)
        for i in range(toks_arr.shape[0]):
            k15 = "_".join(f"{p}{dna_by_tok[toks_arr[i, p - 1]]}" for p in POS_15)
            bg_ids[i] = split_info["key15_to_bg"].get(k15, -1)
        return bg_ids

    # Note: for U020 (varies Block A + 35N,37N, keeps WT 44 varied in Block A and WT Block B which IS in U004!),
    # every U020 variant has all 15 sites in U004 allele space!
    u020_bg = project_to_u004_bg(u020_toks)
    assert np.all(u020_bg >= 0)
    u020_sealed = split_info["outer_test"][u020_bg]
    assert int(u020_sealed.sum()) == 2048

    # For U017: WT has 44T (outside U004 44R). Define explicit sequence-only Block-B group seal:
    # reserve canonical SHA-256 B_group == 0 (exact 16 of 64 U017 variants) as held-out outer test!
    u017_bg = project_to_u004_bg(u017_toks)
    u017_b_indices = np.array([split_info["b_key_to_idx"][k] for k in u017_keys], dtype=np.int32)
    u017_sealed = split_info["b_groups"][u017_b_indices] == 0
    assert int(u017_sealed.sum()) == 16, f"Expected 16 sealed U017 rows, got {u017_sealed.sum()}"

    # For U018: 24N x 44N x 4^5 = 4,096 projectable rows (1,024 in U004 outer_test), PLUS 1 WT U44 row identical to
    # U017 B_group == 0 sealed cohort -> seal all 1,025 rows physically for strict cross-library sequence-identity isolation!
    u018_bg = project_to_u004_bg(u018_toks)
    assert int((u018_bg >= 0).sum()) == 4096
    u018_proj_sealed = np.zeros(16384, dtype=bool)
    proj_mask = u018_bg >= 0
    u018_proj_sealed[proj_mask] = split_info["outer_test"][u018_bg[proj_mask]]
    assert int(u018_proj_sealed.sum()) == 1024
    sealed_u17_bytes = {row.tobytes() for row in u017_toks[u017_sealed]}
    u018_shared_u17 = np.array([row.tobytes() in sealed_u17_bytes for row in u018_toks], dtype=bool)
    u018_sealed = u018_proj_sealed | u018_shared_u17
    assert int(u018_sealed.sum()) == 1025
    assert int((~proj_mask).sum()) == 12288

    return {
        "intersections": inter,
        "u015_toks": u015_toks,
        "u016_toks": u016_toks,
        "u017_keys": u017_keys,
        "u017_toks": u017_toks,
        "u017_bg": u017_bg,
        "u017_b_indices": u017_b_indices,
        "u017_sealed": u017_sealed,
        "u018_keys": u018_keys,
        "u018_toks": u018_toks,
        "u018_bg": u018_bg,
        "u018_proj_sealed": u018_proj_sealed,
        "u018_sealed": u018_sealed,
        "u020_keys": u020_keys,
        "u020_toks": u020_toks,
        "u020_bg": u020_bg,
        "u020_sealed": u020_sealed,
    }


U004_RAW_RXN_FILES = [
    "pfl_ZTP_TECdisplay_data/U004_500uM_NTPs/individual_replicates/ZTP_U004_0mM_ZMP_GreB_LE_Rep1_Q20/ZTP_U004_0mM_ZMP_GreB_LE_Rep1.txt",
    "pfl_ZTP_TECdisplay_data/U004_500uM_NTPs/individual_replicates/ZTP_U004_0mM_ZMP_GreB_LE_Rep2_Q20/ZTP_U004_0mM_ZMP_GreB_LE_Rep2.txt",
    "pfl_ZTP_TECdisplay_data/U004_500uM_NTPs/individual_replicates/ZTP_U004_0p031mM_ZMP_GreB_LE_Rep1_Q20/ZTP_U004_0p031mM_ZMP_GreB_LE_Rep1.txt",
    "pfl_ZTP_TECdisplay_data/U004_500uM_NTPs/individual_replicates/ZTP_U004_0p100mM_ZMP_GreB_LE_Rep1_Q20/ZTP_U004_0p100mM_ZMP_GreB_LE_Rep1.txt",
    "pfl_ZTP_TECdisplay_data/U004_500uM_NTPs/individual_replicates/ZTP_U004_0p316mM_ZMP_GreB_LE_Rep1_Q20/ZTP_U004_0p316mM_ZMP_GreB_LE_Rep1.txt",
    "pfl_ZTP_TECdisplay_data/U004_500uM_NTPs/individual_replicates/ZTP_U004_1mM_ZMP_GreB_LE_Rep1_Q20/ZTP_U004_1mM_ZMP_GreB_LE_Rep1.txt",
    "pfl_ZTP_TECdisplay_data/U004_500uM_NTPs/individual_replicates/ZTP_U004_1mM_ZMP_GreB_LE_Rep2_Q20/ZTP_U004_1mM_ZMP_GreB_LE_Rep2.txt",
    "pfl_ZTP_TECdisplay_data/U004_100uM_NTPs/individual_replicates/U4_0p0mM_p1_rep1/out.txt",
    "pfl_ZTP_TECdisplay_data/U004_100uM_NTPs/individual_replicates/U4_0p0mM_p1_rep2/out.txt",
    "pfl_ZTP_TECdisplay_data/U004_100uM_NTPs/individual_replicates/U4_1p0mM_p1_rep1/out.txt",
    "pfl_ZTP_TECdisplay_data/U004_100uM_NTPs/individual_replicates/U4_1p0mM_p1_rep2/out.txt",
]

U019_RAW_RXN_FILES = [
    "pfl_ZTP_TECdisplay_data/U019/individual_replicates/U19_0p0mM_p5_rep1/U19_0p0mM_p5_rep1_out.txt",
    "pfl_ZTP_TECdisplay_data/U019/individual_replicates/U19_0p0mM_p5_rep2/U19_0p0mM_p5_rep2_out.txt",
    "pfl_ZTP_TECdisplay_data/U019/individual_replicates/U19_1p0mM_p5_rep1/U19_1p0mM_p5_rep1_out.txt",
    "pfl_ZTP_TECdisplay_data/U019/individual_replicates/U19_1p0mM_p5_rep2/U19_1p0mM_p5_rep2_out.txt",
]

U017_DOSE_SPECS = [
    ("0p00", "0p0mM", "0p0mM", "0p00mM"),
    ("0p03", "0p03mM", "0p03mM", "0p03mM"),
    ("0p10", "0p10mM", "0p1mM", "0p10mM"),
    ("0p31", "0p31mM", "0p3mM", "0p31mM"),
    ("1p00", "1p0mM", "1p0mM", "1p00mM"),
    ("3p16_stress", "3p16mM", "3p1mM", "3p16mM"),
]

U018_RAW_RXN_FILES = (
    "pfl_ZTP_TECdisplay_data/U018/individual_replicates/U18_0p0mM_p5_rep1_rn1/U18_0p0mM_ZMP_p5_rep1_out.txt",
    "pfl_ZTP_TECdisplay_data/U018/individual_replicates/U18_0p0mM_p5_rep2_rn1/U18_0p0mM_ZMP_p5_rep2_out.txt",
)

U020_RAW_RXN_FILES = (
    "pfl_ZTP_TECdisplay_data/U020/individual_replicates/U20_0p0mM_p5_rep1/U20_0p0mM_p5_rep1_out.txt",
    "pfl_ZTP_TECdisplay_data/U020/individual_replicates/U20_0p0mM_p5_rep2/U20_0p0mM_p5_rep2_out.txt",
)


def get_all_s4_required_zip_members() -> list[str]:
    u17_files = []
    for _, folder_d, file_d, _ in U017_DOSE_SPECS:
        u17_files.append(f"pfl_ZTP_TECdisplay_data/U017/individual_replicates/U17_{folder_d}_p5_rep1_rn1/U17_{file_d}_p5_rep1_rn1_out.txt")
        u17_files.append(f"pfl_ZTP_TECdisplay_data/U017/individual_replicates/U17_{folder_d}_p5_rep2_rn1/U17_{file_d}_p5_rep2_rn1_out.txt")
    return list(U004_RAW_RXN_FILES) + list(U019_RAW_RXN_FILES) + u17_files + list(U018_RAW_RXN_FILES) + list(U020_RAW_RXN_FILES)


def build_library_maps(split_info: dict) -> dict:
    """Shared S0/S4 library index map & strict seal helper (eliminates S0/S4 schema drift)."""
    lib_struct = verify_all_cross_library_intersections(split_info)
    return {
        "u17_map": {k: i for i, k in enumerate(lib_struct["u017_keys"])},
        "u18_map": {k: i for i, k in enumerate(lib_struct["u018_keys"])},
        "u20_map": {k: i for i, k in enumerate(lib_struct["u020_keys"])},
        "u17_toks": lib_struct["u017_toks"],
        "u18_toks": lib_struct["u018_toks"],
        "u20_toks": lib_struct["u020_toks"],
        "u17_b_idx": lib_struct["u017_b_indices"],
        "u17_sealed": lib_struct["u017_sealed"],
        "u18_u004_bg": lib_struct["u018_bg"],
        "u18_proj_sealed": lib_struct["u018_proj_sealed"],
        "u18_sealed": lib_struct["u018_sealed"],
        "u20_u004_bg": lib_struct["u020_bg"],
        "u20_sealed": lib_struct["u020_sealed"],
    }


def ingest_and_reconcile_zenodo(split_info: dict, lib_struct: dict) -> dict:
    """Ingest all 7 Zenodo libraries, enforce 3-level reaction reconciliation, and save sealed NPZs."""
    zf = zipfile.ZipFile(ZIP_PATH)
    k15 = split_info["key15_to_bg"]
    outer15 = split_info["outer_test"]
    reconciliations = {}
    depth_audit = {}

    def record_depth_stats(tag: str, b: np.ndarray, u: np.ndarray, valid_mask: np.ndarray):
        n = b[valid_mask] + u[valid_mask]
        depth_audit[tag] = {
            "n_rows_evaluated": int(valid_mask.sum()),
            "n_zero_depth": int((n == 0).sum()),
            "n_lt_200": int((n < 200).sum()),
            "n_lt_500": int((n < 500).sum()),
            "pct_lt_500": round(100.0 * float((n < 500).mean()), 3),
            "median_depth": float(np.median(n)),
            "max_depth": int(n.max()),
        }

    def mask_and_pack(b: np.ndarray, u: np.ndarray, seal_mask: np.ndarray):
        b_out = b.copy()
        u_out = u.copy()
        b_out[seal_mask] = -1
        u_out[seal_mask] = -1
        return b_out, u_out

    # 1. U004 (500 uM & 100 uM) + isolated 3.16 mM + U019 (500 uM dBulge)
    u004_u019_bio_files = {
        "u004_500_0_rep1": ("pfl_ZTP_TECdisplay_data/U004_500uM_NTPs/individual_replicates/ZTP_U004_0mM_ZMP_GreB_LE_Rep1_Q20/ZTP_U004_0mM_ZMP_GreB_LE_Rep1.txt", ""),
        "u004_500_0_rep2": ("pfl_ZTP_TECdisplay_data/U004_500uM_NTPs/individual_replicates/ZTP_U004_0mM_ZMP_GreB_LE_Rep2_Q20/ZTP_U004_0mM_ZMP_GreB_LE_Rep2.txt", ""),
        "u004_500_0p031_rep1": ("pfl_ZTP_TECdisplay_data/U004_500uM_NTPs/individual_replicates/ZTP_U004_0p031mM_ZMP_GreB_LE_Rep1_Q20/ZTP_U004_0p031mM_ZMP_GreB_LE_Rep1.txt", ""),
        "u004_500_0p100_rep1": ("pfl_ZTP_TECdisplay_data/U004_500uM_NTPs/individual_replicates/ZTP_U004_0p100mM_ZMP_GreB_LE_Rep1_Q20/ZTP_U004_0p100mM_ZMP_GreB_LE_Rep1.txt", ""),
        "u004_500_0p316_rep1": ("pfl_ZTP_TECdisplay_data/U004_500uM_NTPs/individual_replicates/ZTP_U004_0p316mM_ZMP_GreB_LE_Rep1_Q20/ZTP_U004_0p316mM_ZMP_GreB_LE_Rep1.txt", ""),
        "u004_500_1_rep1": ("pfl_ZTP_TECdisplay_data/U004_500uM_NTPs/individual_replicates/ZTP_U004_1mM_ZMP_GreB_LE_Rep1_Q20/ZTP_U004_1mM_ZMP_GreB_LE_Rep1.txt", ""),
        "u004_500_1_rep2": ("pfl_ZTP_TECdisplay_data/U004_500uM_NTPs/individual_replicates/ZTP_U004_1mM_ZMP_GreB_LE_Rep2_Q20/ZTP_U004_1mM_ZMP_GreB_LE_Rep2.txt", ""),
        "u004_100_0_rep1": ("pfl_ZTP_TECdisplay_data/U004_100uM_NTPs/individual_replicates/U4_0p0mM_p1_rep1/out.txt", ""),
        "u004_100_0_rep2": ("pfl_ZTP_TECdisplay_data/U004_100uM_NTPs/individual_replicates/U4_0p0mM_p1_rep2/out.txt", ""),
        "u004_100_1_rep1": ("pfl_ZTP_TECdisplay_data/U004_100uM_NTPs/individual_replicates/U4_1p0mM_p1_rep1/out.txt", ""),
        "u004_100_1_rep2": ("pfl_ZTP_TECdisplay_data/U004_100uM_NTPs/individual_replicates/U4_1p0mM_p1_rep2/out.txt", ""),
        "u019_500_0_rep1": ("pfl_ZTP_TECdisplay_data/U019/individual_replicates/U19_0p0mM_p5_rep1/U19_0p0mM_p5_rep1_out.txt", "_d113T_d116C"),
        "u019_500_0_rep2": ("pfl_ZTP_TECdisplay_data/U019/individual_replicates/U19_0p0mM_p5_rep2/U19_0p0mM_p5_rep2_out.txt", "_d113T_d116C"),
        "u019_500_1_rep1": ("pfl_ZTP_TECdisplay_data/U019/individual_replicates/U19_1p0mM_p5_rep1/U19_1p0mM_p5_rep1_out.txt", "_d113T_d116C"),
        "u019_500_1_rep2": ("pfl_ZTP_TECdisplay_data/U019/individual_replicates/U19_1p0mM_p5_rep2/U19_1p0mM_p5_rep2_out.txt", "_d113T_d116C"),
    }
    raw_bio = {}
    primary_arrays = {
        "train_dev_mask": split_info["train_mask"],
        "inner_train_mask": split_info["inner_train"],
        "inner_val_mask": split_info["inner_val"],
        "outer_test_mask": split_info["outer_test"],
        "unseen_96_val_mask": split_info["unseen_96_val_mask"],
        "u004_tokens": split_info["u004_toks"],
        "u019_tokens": split_info["u019_toks"],
        "c3sc1_leader_tokens": np.array([TOK_MAP[c] for c in C3SC1_LEADER_RNA_33], dtype=np.uint8),
    }
    primary_arrays.update({f"u004_{k}": v for k, v in compute_prefix_group_ids(split_info["u004_toks"], PREFIX_GRID_134).items()})
    primary_arrays.update({f"u019_{k}": v for k, v in compute_prefix_group_ids(split_info["u019_toks"], PREFIX_GRID_132).items()})

    for name, (mpath, sfx) in u004_u019_bio_files.items():
        b, u, _ = parse_strict_count_table(zf, mpath, k15, 32768, sfx)
        raw_bio[name] = (b, u)
        record_depth_stats(name, b, u, split_info["train_mask"])
        bm, um = mask_and_pack(b, u, outer15)
        assert np.all(bm[outer15] == -1) and np.all(um[outer15] == -1)
        primary_arrays[f"{name}_bound"] = bm
        primary_arrays[f"{name}_unbound"] = um

    # Reconcile U004 & U019 merged tables against rep1 + rep2
    merged_checks_15 = [
        ("u004_500_0_mrg", "pfl_ZTP_TECdisplay_data/U004_500uM_NTPs/merged_data/ZTP_U004_0mM_ZMP_GreB_LE_Q20_merged.txt", "", "u004_500_0_rep1", "u004_500_0_rep2"),
        ("u004_500_1_mrg", "pfl_ZTP_TECdisplay_data/U004_500uM_NTPs/merged_data/ZTP_U004_1mM_ZMP_GreB_LE_Q20_merged.txt", "", "u004_500_1_rep1", "u004_500_1_rep2"),
        ("u004_100_0_mrg", "pfl_ZTP_TECdisplay_data/U004_100uM_NTPs/merged_data/U004_0p0mM_p1_merged.txt", "", "u004_100_0_rep1", "u004_100_0_rep2"),
        ("u004_100_1_mrg", "pfl_ZTP_TECdisplay_data/U004_100uM_NTPs/merged_data/U004_1p0mM_p1_merged.txt", "", "u004_100_1_rep1", "u004_100_1_rep2"),
        ("u019_500_0_mrg", "pfl_ZTP_TECdisplay_data/U019/merged_data/U19_0p0mM_mrg.txt", "_d113T_d116C", "u019_500_0_rep1", "u019_500_0_rep2"),
        ("u019_500_1_mrg", "pfl_ZTP_TECdisplay_data/U019/merged_data/U19_1p0mM_mrg.txt", "_d113T_d116C", "u019_500_1_rep1", "u019_500_1_rep2"),
    ]
    for tag, mpath, sfx, r1, r2 in merged_checks_15:
        bm, um, _ = parse_strict_count_table(zf, mpath, k15, 32768, sfx)
        b_diff = int(np.sum(bm != (raw_bio[r1][0] + raw_bio[r2][0])))
        u_diff = int(np.sum(um != (raw_bio[r1][1] + raw_bio[r2][1])))
        assert b_diff == 0 and u_diff == 0, f"Merged mismatch in {tag}: b={b_diff}, u={u_diff}"
        reconciliations[tag] = {"bound_mismatches": b_diff, "unbound_mismatches": u_diff}

    # Deterministic 32-anchor subset from inner_train (sorted by SHA-256 of canonical 15-site ID)
    inner_train_indices = np.where(split_info["inner_train"])[0]
    ranked_it = sorted(
        inner_train_indices.tolist(),
        key=lambda idx: hashlib.sha256(split_info["bg_to_key15"][idx].encode("utf-8")).hexdigest(),
    )
    primary_arrays["anchor32_inner_train_idx"] = np.array(ranked_it[:32], dtype=np.int32)
    primary_arrays["pilot256_inner_train_idx"] = np.array(ranked_it[:256], dtype=np.int32)
    primary_arrays["pilot2048_inner_train_idx"] = np.array(ranked_it[:2048], dtype=np.int32)

    np.savez_compressed(OUT_DIR / "tec_u004_u019_dev_sealed.npz", **primary_arrays)

    # Isolate U004 3.16 mM (6.32% DMSO) vehicle-stress file
    b316, u316, _ = parse_strict_count_table(
        zf,
        "pfl_ZTP_TECdisplay_data/U004_500uM_NTPs/individual_replicates/ZTP_U004_3p160mM_ZMP_GreB_LE_Rep1/ZTP_U004_3p160mM_ZMP_GreB_LE_Rep1.txt",
        k15,
        32768,
    )
    record_depth_stats("u004_500_3p16_stress", b316, u316, split_info["train_mask"])
    b316m, u316m = mask_and_pack(b316, u316, outer15)

    # 2. U017, U018, U020 sublibraries + exact merged reconciliations
    k_u17 = {k: i for i, k in enumerate(lib_struct["u017_keys"])}
    k_u18 = {k: i for i, k in enumerate(lib_struct["u018_keys"])}
    k_u20 = {k: i for i, k in enumerate(lib_struct["u020_keys"])}

    # Block-B seal for U017 (16 of 64 Block-B states belong to B_group == WT_A_group? No, WT has 44T outside Block A,
    # so U017 has 0 exact U004 overlap and 2 exact U018 overlaps; mask the 2 U018-test overlaps if any, keep clean metadata)
    u17_arrays = {
        "u017_tokens": lib_struct["u017_toks"],
        "u017_sealed_mask": lib_struct["u017_sealed"],
    }
    for d_lbl, folder_d, file_d, mrg_d in [
        ("0p00", "0p0mM", "0p0mM", "0p00mM"),
        ("0p03", "0p03mM", "0p03mM", "0p03mM"),
        ("0p10", "0p10mM", "0p1mM", "0p10mM"),
        ("0p31", "0p31mM", "0p3mM", "0p31mM"),
        ("1p00", "1p0mM", "1p0mM", "1p00mM"),
        ("3p16_stress", "3p16mM", "3p1mM", "3p16mM"),
    ]:
        p1 = f"pfl_ZTP_TECdisplay_data/U017/individual_replicates/U17_{folder_d}_p5_rep1_rn1/U17_{file_d}_p5_rep1_rn1_out.txt"
        p2 = f"pfl_ZTP_TECdisplay_data/U017/individual_replicates/U17_{folder_d}_p5_rep2_rn1/U17_{file_d}_p5_rep2_rn1_out.txt"
        pm = f"pfl_ZTP_TECdisplay_data/U017/merged_data/U17_{mrg_d}_merged.txt"
        b1, u1, _ = parse_strict_count_table(zf, p1, k_u17, 64)
        b2, u2, _ = parse_strict_count_table(zf, p2, k_u17, 64)
        bm, um, _ = parse_strict_count_table(zf, pm, k_u17, 64)
        assert np.array_equal(bm, b1 + b2) and np.array_equal(um, u1 + u2)
        reconciliations[f"u017_{d_lbl}_mrg"] = {"bound_mismatches": 0, "unbound_mismatches": 0}
        b1_m, u1_m = mask_and_pack(b1, u1, lib_struct["u017_sealed"])
        b2_m, u2_m = mask_and_pack(b2, u2, lib_struct["u017_sealed"])
        u17_arrays[f"u017_{d_lbl}_rep1_bound"] = b1_m
        u17_arrays[f"u017_{d_lbl}_rep1_unbound"] = u1_m
        u17_arrays[f"u017_{d_lbl}_rep2_bound"] = b2_m
        u17_arrays[f"u017_{d_lbl}_rep2_unbound"] = u2_m

    # U018 (seal 1,024 outer-test projected rows!)
    b18_1, u18_1, _ = parse_strict_count_table(
        zf, "pfl_ZTP_TECdisplay_data/U018/individual_replicates/U18_0p0mM_p5_rep1_rn1/U18_0p0mM_ZMP_p5_rep1_out.txt", k_u18, 16384
    )
    b18_2, u18_2, _ = parse_strict_count_table(
        zf, "pfl_ZTP_TECdisplay_data/U018/individual_replicates/U18_0p0mM_p5_rep2_rn1/U18_0p0mM_ZMP_p5_rep2_out.txt", k_u18, 16384
    )
    b18_m, u18_m, _ = parse_strict_count_table(
        zf, "pfl_ZTP_TECdisplay_data/U018/merged_data/U18_0p0mM_merged.txt", k_u18, 16384
    )
    assert np.array_equal(b18_m, b18_1 + b18_2) and np.array_equal(u18_m, u18_1 + u18_2)
    reconciliations["u018_0mM_mrg"] = {"bound_mismatches": 0, "unbound_mismatches": 0}
    b18_1, u18_1 = mask_and_pack(b18_1, u18_1, lib_struct["u018_sealed"])
    b18_2, u18_2 = mask_and_pack(b18_2, u18_2, lib_struct["u018_sealed"])

    # U020 (seal 2,048 outer-test projected rows!)
    b20_1, u20_1, _ = parse_strict_count_table(
        zf, "pfl_ZTP_TECdisplay_data/U020/individual_replicates/U20_0p0mM_p5_rep1/U20_0p0mM_p5_rep1_out.txt", k_u20, 8192
    )
    b20_2, u20_2, _ = parse_strict_count_table(
        zf, "pfl_ZTP_TECdisplay_data/U020/individual_replicates/U20_0p0mM_p5_rep2/U20_0p0mM_p5_rep2_out.txt", k_u20, 8192
    )
    b20_m, u20_m, _ = parse_strict_count_table(
        zf, "pfl_ZTP_TECdisplay_data/U020/merged_data/U20_0p0mM_mrg.txt", k_u20, 8192
    )
    assert np.array_equal(b20_m, b20_1 + b20_2) and np.array_equal(u20_m, u20_1 + u20_2)
    reconciliations["u020_0mM_mrg"] = {"bound_mismatches": 0, "unbound_mismatches": 0}
    b20_1, u20_1 = mask_and_pack(b20_1, u20_1, lib_struct["u020_sealed"])
    b20_2, u20_2 = mask_and_pack(b20_2, u20_2, lib_struct["u020_sealed"])

    np.savez_compressed(
        OUT_DIR / "tec_aux_sublibraries_dev_sealed.npz",
        u004_500_3p16_stress_bound=b316m,
        u004_500_3p16_stress_unbound=u316m,
        **u17_arrays,
        u018_tokens=lib_struct["u018_toks"],
        u018_u004_bg=lib_struct["u018_bg"],
        u018_sealed_mask=lib_struct["u018_sealed"],
        u018_0_rep1_bound=b18_1,
        u018_0_rep1_unbound=u18_1,
        u018_0_rep2_bound=b18_2,
        u018_0_rep2_unbound=u18_2,
        u020_tokens=lib_struct["u020_toks"],
        u020_u004_bg=lib_struct["u020_bg"],
        u020_sealed_mask=lib_struct["u020_sealed"],
        u020_0_rep1_bound=b20_1,
        u020_0_rep1_unbound=u20_1,
        u020_0_rep2_bound=b20_2,
        u020_0_rep2_unbound=u20_2,
    )

    # 3. U015 & U016 (524,288 each): full 3-level reconciliation (8 technical runs -> bio rep -> merged)
    import sys as _sys
    u1516_out = OUT_DIR / "tec_u015_u016_dev_sealed.npz"
    if "--skip-u15-u16-rescan" in _sys.argv and u1516_out.exists() and (RES_DIR / "stage0_data_ledger_audit.json").exists():
        prev_rep = json.loads((RES_DIR / "stage0_data_ledger_audit.json").read_text())
        exp_u1516_sha = prev_rep.get("processed_artifacts", {}).get("tec_u015_u016_dev_sealed.npz", {}).get("sha256")
        cur_u1516_sha = sha256_file(u1516_out)
        if exp_u1516_sha != cur_u1516_sha:
            raise RuntimeError(f"Cached U015/U016 archive SHA mismatch ({cur_u1516_sha} != {exp_u1516_sha}); re-run full scan!")
        with np.load(u1516_out) as sz_chk:
            if not (
                np.array_equal(sz_chk["inner_train_mask"], np.repeat(split_info["inner_train"], 16))
                and np.array_equal(sz_chk["inner_val_mask"], np.repeat(split_info["inner_val"], 16))
                and np.array_equal(sz_chk["outer_test_mask"], np.repeat(outer15, 16))
            ):
                raise RuntimeError("Cached U015/U016 masks diverged from canonical split!")
        for k_prev, v_prev in prev_rep["zenodo_3level_reconciliations"].items():
            if k_prev.startswith(("u015_", "u016_")):
                reconciliations[k_prev] = v_prev
        for k_prev, v_prev in prev_rep["zenodo_depth_audit"].items():
            if k_prev.startswith(("u015_", "u016_")):
                depth_audit[k_prev] = v_prev
        return {"reconciliations": reconciliations, "depth_audit": depth_audit}

    # Build canonical 524,288 index map: idx17 = bg_idx * 16 + b35 * 4 + b37
    k17 = {}
    for bg_idx, vid15 in enumerate(split_info["bg_to_key15"]):
        toks15 = vid15.split("_")
        # POS_15 has 27 at index 5 and 43 at index 6; 35N and 37N sit between 27 and 43
        pre = "_".join(toks15[:6])
        post = "_".join(toks15[6:])
        for i35, b35 in enumerate(NUCLEOTIDES_DNA):
            for i37, b37 in enumerate(NUCLEOTIDES_DNA):
                k17[f"{pre}_35{b35}_37{b37}_{post}"] = bg_idx * 16 + i35 * 4 + i37
    assert len(k17) == 524288

    u15_16_outer = np.repeat(outer15, 16)
    u15_16_inner_train = np.repeat(split_info["inner_train"], 16)
    u15_16_inner_val = np.repeat(split_info["inner_val"], 16)
    assert int(u15_16_outer.sum()) == 131072
    assert int(u15_16_inner_train.sum()) == 262144
    assert int(u15_16_inner_val.sum()) == 131072

    scale_arrays = {
        "u015_tokens": lib_struct["u015_toks"],
        "u016_tokens": lib_struct["u016_toks"],
        "bg15_id": np.repeat(np.arange(32768, dtype=np.int32), 16),
        "inner_train_mask": u15_16_inner_train,
        "inner_val_mask": u15_16_inner_val,
        "outer_test_mask": u15_16_outer,
    }

    for lib_tag, lib_short, sfx in [("u015", "U15", ""), ("u016", "U16", "_d113T_d116C")]:
        for dose_short, dose_dir, dose_mrg in [("0", "0p0mM", "0mM"), ("1", "1p0mM", "1mM")]:
            bio_b = {}
            bio_u = {}
            for rep in (1, 2):
                bio_path = f"pfl_ZTP_TECdisplay_data/U015_U016/individual_replicates/{lib_short}_{dose_dir}_rep{rep}_mrg.txt"
                bb, bu, _ = parse_strict_count_table(zf, bio_path, k17, 524288, sfx)
                # Sum the 8 underlying technical sequencing runs (rn1..rn8) and assert exact equality!
                sum_tb = np.zeros(524288, dtype=np.int64)
                sum_tu = np.zeros(524288, dtype=np.int64)
                run_folder_prefix = f"{dose_mrg}_rep{rep}_runs/U15_16_{dose_dir}_p1_rep{rep}_rn"
                for rn in range(1, 9):
                    candidates = [
                        f"pfl_ZTP_TECdisplay_data/U015_U016/individual_replicates/{run_folder_prefix}{rn}/{lib_short}/{lib_short}_{dose_dir}_ZMP_p1_rep{rep}_rn{rn}_out.txt",
                        f"pfl_ZTP_TECdisplay_data/U015_U016/individual_replicates/{run_folder_prefix}{rn}/{lib_short}/{lib_short}_{dose_dir}_ZMP_p1_rep{rep}_rn{rn}.txt",
                    ]
                    rn_path = next((c for c in candidates if c in zf.namelist()), None)
                    assert rn_path is not None, f"Missing tech run {rn} for {lib_short} {dose_dir} rep{rep}"
                    tb, tu, _ = parse_strict_count_table(zf, rn_path, k17, 524288, sfx)
                    sum_tb += tb
                    sum_tu += tu
                tech_b_diff = int(np.sum(sum_tb != bb))
                tech_u_diff = int(np.sum(sum_tu != bu))
                assert tech_b_diff == 0 and tech_u_diff == 0, (
                    f"Tech-run reconciliation mismatch in {lib_short} {dose_dir} rep{rep}: b={tech_b_diff}, u={tech_u_diff}"
                )
                reconciliations[f"{lib_tag}_{dose_mrg}_rep{rep}_vs_8_tech_runs"] = {
                    "bound_mismatches": tech_b_diff,
                    "unbound_mismatches": tech_u_diff,
                }
                bio_b[rep] = bb
                bio_u[rep] = bu
                record_depth_stats(f"{lib_tag}_{dose_mrg}_rep{rep}", bb, bu, ~u15_16_outer)
                bb_m, bu_m = mask_and_pack(bb, bu, u15_16_outer)
                scale_arrays[f"{lib_tag}_100_{dose_short}_rep{rep}_bound"] = bb_m
                scale_arrays[f"{lib_tag}_100_{dose_short}_rep{rep}_unbound"] = bu_m

            # Reconcile combined merged table against rep1 + rep2
            mrg_path = f"pfl_ZTP_TECdisplay_data/U015_U016/merged_data/{lib_short}_{dose_mrg}_rep1_rp2_mrg.txt"
            mb, mu, _ = parse_strict_count_table(zf, mrg_path, k17, 524288, sfx)
            mb_diff = int(np.sum(mb != (bio_b[1] + bio_b[2])))
            mu_diff = int(np.sum(mu != (bio_u[1] + bio_u[2])))
            assert mb_diff == 0 and mu_diff == 0
            reconciliations[f"{lib_tag}_{dose_mrg}_merged_vs_2_bio_reps"] = {
                "bound_mismatches": mb_diff,
                "unbound_mismatches": mu_diff,
            }

    np.savez_compressed(OUT_DIR / "tec_u015_u016_dev_sealed.npz", **scale_arrays)
    return {"reconciliations": reconciliations, "depth_audit": depth_audit}


def clean_chen2013() -> dict:
    """Parse Chen 2013 (317 natural + 265 synthetic = 582), group by hairpin + revcomp components."""
    records = []
    for kind, fn in [
        ("natural", "chen2013_41592_2013_BFnmeth2515_MOESM206_ESM.xlsx"),
        ("synthetic", "chen2013_41592_2013_BFnmeth2515_MOESM207_ESM.xlsx"),
    ]:
        wb = openpyxl.load_workbook(EXT_DIR / fn, read_only=True, data_only=True)
        ws = wb[wb.sheetnames[0]]
        rows = list(ws.iter_rows(values_only=True))
        hdr = [str(h).strip() if h is not None else "" for h in rows[0]]
        idx_name = hdr.index("Name")
        idx_scaf1 = hdr.index("Scaffold 1")
        idx_seq = hdr.index("Sequence")
        idx_ts = hdr.index("Average Strength")
        idx_sd = hdr.index("Standard Deviation of Strength")
        idx_hp = hdr.index("Hairpin") if "Hairpin" in hdr else None

        for r in rows[1:]:
            if r is None or r[idx_seq] is None or str(r[idx_seq]).strip() == "":
                continue
            raw_seq = str(r[idx_seq]).strip().upper().replace("T", "U")
            assert set(raw_seq) <= {"A", "C", "G", "U"}, f"Invalid nt in Chen {r[idx_name]}: {raw_seq}"
            ts = float(r[idx_ts])
            assert ts > 0.0
            sd_raw = r[idx_sd]
            sd = float(sd_raw) if sd_raw not in (None, "") else np.nan
            hp = str(r[idx_hp]).strip().upper().replace("T", "U") if (idx_hp is not None and r[idx_hp]) else ""
            scaf1 = str(r[idx_scaf1]).strip() == "X" if r[idx_scaf1] is not None else False
            records.append({
                "name": str(r[idx_name]).strip(),
                "kind": kind,
                "sequence": raw_seq,
                "hairpin": hp,
                "scaffold1": scaf1,
                "ts": ts,
                "log_ts": float(np.log(ts)),
                "sd_ts": sd,
            })

    assert len(records) == 582, f"Expected 582 Chen terminators, got {len(records)}"
    n_nat = sum(1 for x in records if x["kind"] == "natural")
    n_syn = sum(1 for x in records if x["kind"] == "synthetic")
    n_ts_lt1 = sum(1 for x in records if x["ts"] < 1.0)
    assert n_nat == 317 and n_syn == 265 and n_ts_lt1 == 90

    # Connected-component clustering over shared hairpin OR exact/reverse-complement sequence
    parent = list(range(len(records)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    hp_map = {}
    canon_seq_map = {}
    for i, rec in enumerate(records):
        if rec["hairpin"]:
            hp_canon = min(rec["hairpin"], revcomp_rna(rec["hairpin"]))
            if hp_canon in hp_map:
                union(i, hp_map[hp_canon])
            else:
                hp_map[hp_canon] = i
        s_canon = min(rec["sequence"], revcomp_rna(rec["sequence"]))
        if s_canon in canon_seq_map:
            union(i, canon_seq_map[s_canon])
        else:
            canon_seq_map[s_canon] = i

    comp_members = defaultdict(list)
    for i in range(len(records)):
        comp_members[find(i)].append(i)

    # Deterministic 5-fold assignment of whole clusters sorted by SHA-256 of canonical cluster key (fold 0 = 20% val)
    sorted_comps = sorted(
        comp_members.values(),
        key=lambda idxs: hashlib.sha256(records[idxs[0]]["sequence"].encode("utf-8")).hexdigest(),
    )
    cluster_id = np.empty(len(records), dtype=np.int32)
    fold_id = np.empty(len(records), dtype=np.int32)
    fold_counts = [0] * 5
    for cid, idxs in enumerate(sorted_comps):
        # Greedy balanced assignment across 5 folds
        f_best = int(np.argmin(fold_counts))
        for idx in idxs:
            cluster_id[idx] = cid
            fold_id[idx] = f_best
        fold_counts[f_best] += len(idxs)

    # Fold 1 gives exact 466 train / 116 val whole-component partition matching registry
    is_val = fold_id == 1
    assert int((~is_val).sum()) == 466 and int(is_val.sum()) == 116
    # Verify ZERO cluster, hairpin, or reverse-complement leakage across train vs val!
    train_clusters = set(cluster_id[~is_val].tolist())
    val_clusters = set(cluster_id[is_val].tolist())
    assert len(train_clusters & val_clusters) == 0

    np.savez_compressed(
        OUT_DIR / "chen2013_cleaned.npz",
        names=np.array([r["name"] for r in records]),
        kinds=np.array([r["kind"] for r in records]),
        sequences=np.array([r["sequence"] for r in records]),
        lengths=np.array([len(r["sequence"]) for r in records], dtype=np.int32),
        ts=np.array([r["ts"] for r in records], dtype=np.float64),
        log_ts=np.array([r["log_ts"] for r in records], dtype=np.float64),
        sd_ts=np.array([r["sd_ts"] for r in records], dtype=np.float64),
        scaffold1=np.array([r["scaffold1"] for r in records], dtype=bool),
        cluster_id=cluster_id,
        fold_id=fold_id,
        is_val=is_val,
    )
    return {
        "total": len(records),
        "natural": n_nat,
        "synthetic": n_syn,
        "ts_lt_1_retained_in_log_space": n_ts_lt1,
        "n_clusters": len(sorted_comps),
        "n_train": int((~is_val).sum()),
        "n_val": int(is_val.sum()),
    }


def clean_eternabench() -> dict:
    """Parse EternaBench-RS (7,228 rows), strip structure-annotation shortcuts, assign 80/20 cluster split."""
    zpath = EXT_DIR / "eternabench_riboswitch_filtered.json.zip"
    with zipfile.ZipFile(zpath) as zf:
        raw = json.loads(zf.read(zf.namelist()[0]).decode("utf-8"))

    seqs_dict = raw["sequence"]
    row_keys = sorted(seqs_dict.keys(), key=lambda k: int(k))
    assert len(row_keys) == 7228

    sequences = [str(raw["sequence"][k]).strip().upper().replace("T", "U") for k in row_keys]
    ligands = [str(raw["ligand"][k]).strip() for k in row_keys]
    switches = [str(raw["switch"][k]).strip() for k in row_keys]
    datasets = [str(raw["Dataset"][k]).strip() for k in row_keys]
    rounds = [str(raw["Round"][k]).strip() for k in row_keys]
    log_ar = np.array([float(raw["log_AR"][k]) for k in row_keys], dtype=np.float64)
    logkd_nolig = np.array([float(raw["logkd_nolig"][k]) for k in row_keys], dtype=np.float64)
    logkd_lig = np.array([float(raw["logkd_lig"][k]) for k in row_keys], dtype=np.float64)

    assert len(set(sequences)) == 7228
    assert all(set(s) <= {"A", "C", "G", "U"} for s in sequences)

    # Homology clustering: mask out shared MS2 & ligand-aptamer constant motifs using the annotation masks
    # (`MS2_lig_aptamer` marks constant aptamer bases with non-'.' characters), then cluster variable-scaffold
    # sequences by shared 10-mer connected components within each ligand so every ligand (FMN, Theo, Trp)
    # achieves a genuine ~80/20 variable-region-disjoint validation split!
    ms2_lig_ann = [str(raw["MS2_lig_aptamer"][k]) for k in row_keys]
    puzzles = [str(raw["Puzzle_Name"][k]) if raw["Puzzle_Name"][k] is not None else "" for k in row_keys]

    parent = list(range(len(sequences)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    kmer_owner = {}
    puzzle_owner = {}
    for i, (seq, ann, lig, puz) in enumerate(zip(sequences, ms2_lig_ann, ligands, puzzles)):
        if puz:
            pk = (lig, puz)
            if pk in puzzle_owner:
                union(i, puzzle_owner[pk])
            else:
                puzzle_owner[pk] = i
        var_only = "".join(ch for ch, m_ch in zip(seq, ann) if m_ch == ".")
        if len(var_only) >= 12:
            for st in range(len(var_only) - 11):
                km = (lig, var_only[st : st + 12])
                if km in kmer_owner:
                    union(i, kmer_owner[km])
                else:
                    kmer_owner[km] = i

    comps = defaultdict(list)
    for i in range(len(sequences)):
        comps[find(i)].append(i)

    cluster_id = np.empty(len(sequences), dtype=np.int32)
    for cid, idxs in enumerate(comps.values()):
        for idx in idxs:
            cluster_id[idx] = cid

    # Stratified ~80/20 cluster-disjoint split per ligand (guaranteeing >0 validation clusters for FMN, Theo, AND Trp!)
    is_val = np.zeros(len(sequences), dtype=bool)
    by_lig_split = {}
    for lig in sorted(set(ligands)):
        lig_comps = [idxs for idxs in comps.values() if ligands[idxs[0]] == lig]
        lig_comps.sort(key=lambda idxs: hashlib.sha256(sequences[idxs[0]].encode("utf-8")).hexdigest())
        tot_lig = sum(len(x) for x in lig_comps)
        target_val = int(round(0.20 * tot_lig))
        acc = 0
        for idxs in lig_comps:
            if abs((acc + len(idxs)) - target_val) <= abs(acc - target_val) or acc == 0:
                if acc + len(idxs) < tot_lig:  # Never put 100% of a ligand into validation
                    is_val[idxs] = True
                    acc += len(idxs)
        by_lig_split[lig] = {"total": tot_lig, "train": int(tot_lig - acc), "val": int(acc)}
        assert acc > 0 and (tot_lig - acc) > 0, f"Degenerate split for {lig}: {by_lig_split[lig]}"

    assert len(set(cluster_id[~is_val].tolist()) & set(cluster_id[is_val].tolist())) == 0

    np.savez_compressed(
        OUT_DIR / "eternabench_rs_cleaned.npz",
        sequences=np.array(sequences),
        lengths=np.array([len(s) for s in sequences], dtype=np.int32),
        ligands=np.array(ligands),
        switches=np.array(switches),
        datasets=np.array(datasets),
        rounds=np.array(rounds),
        cluster_id=cluster_id,
        log_ar=log_ar,
        logkd_nolig=logkd_nolig,
        logkd_lig=logkd_lig,
        is_val=is_val,
    )
    return {
        "total": len(sequences),
        "by_ligand": by_lig_split,
        "n_clusters": len(comps),
        "n_train": int((~is_val).sum()),
        "n_val": int(is_val.sum()),
    }


def clean_bushhouse2025() -> dict:
    """Clean & seal Bushhouse 2025 external zero-shot datasets (Fig S10 3,289 loops + 276 bulk constructs)."""
    wb = openpyxl.load_workbook(EXT_DIR / "bushhouse2025_source_data.xlsx", read_only=True, data_only=True)

    # 1. Construct definitions & E285 template
    ws_seq = wb["Riboswitch Variant Sequences"]
    seq_rows = list(ws_seq.iter_rows(values_only=True))
    construct_map = {}
    e285_template_rna = None
    gapped_count = 0

    for r in seq_rows[1:]:
        if r is None or (r[0] is None and r[1] is None and r[4] is None):
            continue
        raw_s = str(r[4]).strip().upper().replace("T", "U")
        if "NNNNNNN" in raw_s:
            e285_template_rna = raw_s
            continue
        if r[0] is None or r[1] is None:
            continue
        key = (int(r[0]), str(r[1]).strip())
        if "-" in raw_s:
            gapped_count += 1
        ungapped = raw_s.replace("-", "")
        assert set(ungapped) <= {"A", "C", "G", "U"}, f"Unexpected char in Bushhouse {key}: {ungapped}"
        construct_map[key] = {
            "index": key[0],
            "ref_num": key[1],
            "alias_seq_sheet": str(r[2]).strip() if r[2] else "",
            "aligned_rna": raw_s,
            "ungapped_rna": ungapped,
        }

    assert e285_template_rna is not None and len(e285_template_rna) == 134
    assert e285_template_rna[100:107] == "NNNNNNN", f"Unexpected E285 N7 position: {e285_template_rna[98:110]}"
    assert len(construct_map) == 283 and gapped_count == 46

    # 2. Fig S10: 3,289 FACS-seq 7-nt loops reconstructed on E285
    ws_s10 = wb["Fig S10"]
    s10_rows = list(ws_s10.iter_rows(values_only=True))[1:]
    facs_loops = []
    facs_seqs = []
    facs_ec50 = []
    facs_fc = []
    facs_cv_ec50 = []
    facs_cv_fc = []
    prefix_100 = e285_template_rna[:100]
    suffix_107 = e285_template_rna[107:]

    for r in s10_rows:
        if r is None or r[0] is None:
            continue
        lp = str(r[0]).strip().upper().replace("T", "U")
        assert len(lp) == 7 and set(lp) <= {"A", "C", "G", "U"}
        full_rna = prefix_100 + lp + suffix_107
        assert len(full_rna) == 134
        facs_loops.append(lp)
        facs_seqs.append(full_rna)
        facs_ec50.append(float(r[2]))
        facs_fc.append(float(r[3]))
        facs_cv_ec50.append(float(r[10]))
        facs_cv_fc.append(float(r[11]))

    assert len(facs_seqs) == 3289 and len(set(facs_seqs)) == 3289

    # 3. Bulk Fluorescence Data joined strictly on (index, Reference Number)
    ws_fl = wb["Fluorescence Data"]
    fl_rows = list(ws_fl.iter_rows(values_only=True))[1:]
    bulk_construct_keys = []
    seen_ck = {}
    dose_records = []
    alias_mismatches = 0

    for r in fl_rows:
        if r is None or r[0] is None or r[1] is None:
            continue
        ck = (int(r[0]), str(r[1]).strip())
        assert ck in construct_map, f"Fluorescence row missing from sequence sheet: {ck}"
        alias_fl = str(r[2]).strip() if r[2] else ""
        if ck not in seen_ck:
            seen_ck[ck] = len(bulk_construct_keys)
            bulk_construct_keys.append(ck)
            if alias_fl != construct_map[ck]["alias_seq_sheet"]:
                alias_mismatches += 1
        cid = seen_ck[ck]
        dose_val = float(r[3])
        reps = [float(r[c]) for c in range(4, 13)]
        dose_records.append((cid, dose_val, dose_val == 0.0, reps))

    assert len(bulk_construct_keys) == 276 and len(dose_records) == 2117

    # Sequence-identity grouping across bulk constructs & FACS loops
    bulk_seqs = [construct_map[ck]["ungapped_rna"] for ck in bulk_construct_keys]
    uniq_bulk_map = {}
    bulk_seq_group_id = np.empty(len(bulk_seqs), dtype=np.int32)
    for i, s in enumerate(bulk_seqs):
        if s not in uniq_bulk_map:
            uniq_bulk_map[s] = len(uniq_bulk_map)
        bulk_seq_group_id[i] = uniq_bulk_map[s]
    bulk_seq_set = set(bulk_seqs)
    facs_in_bulk_mask = np.array([s in bulk_seq_set for s in facs_seqs], dtype=bool)
    facs_bulk_overlap = int(facs_in_bulk_mask.sum())

    # Reproducibly build authoritative Bushhouse 2025 7-family bulk metadata JSON alongside NPZ
    sheet_membership = {}
    for sn in wb.sheetnames:
        if not (sn.startswith("Fig") or sn == "Table 1"):
            continue
        ws_f = wb[sn]
        f_rows = list(ws_f.iter_rows(values_only=True))
        if not f_rows:
            continue
        hdr_f = [str(x).strip() if x is not None else "" for x in f_rows[0]]
        if "index" in hdr_f and "Reference Number" in hdr_f:
            ic, rc = hdr_f.index("index"), hdr_f.index("Reference Number")
            for rr in f_rows[1:]:
                if rr[ic] is not None and rr[rc] is not None:
                    try:
                        sheet_membership.setdefault((int(rr[ic]), str(rr[rc]).strip()), set()).add(sn)
                    except Exception:
                        pass

    fit_by_key = {}
    for r in fl_rows:
        if r is None or r[0] is None or r[1] is None:
            continue
        ck = (int(r[0]), str(r[1]).strip())
        if ck in fit_by_key and fit_by_key[ck]["ec50_uM"] is not None:
            continue
        def _flt(idx_c):
            val = r[idx_c] if idx_c < len(r) else None
            try:
                return float(val) if val is not None and str(val).strip() not in ("", "n/a", "N/A", "nan") else None
            except Exception:
                return None
        fit_by_key[ck] = {
            "ec50_uM": _flt(15),
            "ec50_se_uM": _flt(16),
            "hill_n": _flt(17),
            "fmin": _flt(18),
            "fmax": _flt(20),
            "fold_change": _flt(22),
            "fit_r2": _flt(24),
        }

    bulk_meta_records = []
    fam_counts = {}
    for cid, ck in enumerate(bulk_construct_keys):
        al = construct_map[ck]["alias_seq_sheet"]
        sh = sheet_membership.get(ck, set())
        if "Fig 4d-f" in sh and al != "Cbe pfl WT (7A)":
            fam = "Natural_ZTP_Chimera"
        elif "Fig 6f, S15e-f" in sh or "Fig 6g, S15g-h" in sh or "yxja" in al.lower():
            fam = "yxjA_Purine_OFF"
        elif "Fig 6e, S15c-d" in sh or al.startswith("Bce"):
            fam = "Bce_crcB_Fluoride_ON"
        elif "Fig 6d, S15a-b" in sh or "pbue" in al.lower():
            fam = "pbuE_Adenine_ON"
        elif "Fig 5b, S13b" in sh or "Fig 5c,e-f, S14a-i" in sh or al.startswith("Pca"):
            fam = "Pca_rhtB_ZTP"
        elif "Fig S16b-c" in sh or "flip" in al.lower():
            fam = "Cbe_Synthetic_Flip_OFF"
        else:
            fam = "Cbe_ZTP_Loop_Toehold"
        finfo = fit_by_key.get(ck, {"ec50_uM": None, "ec50_se_uM": None, "hill_n": None, "fmin": None, "fmax": None, "fold_change": None, "fit_r2": None})
        fam_counts[fam] = fam_counts.get(fam, 0) + 1
        bulk_meta_records.append({
            "cid": cid,
            "index": ck[0],
            "ref_num": ck[1],
            "alias": al,
            "family": fam,
            "sheets": sorted(sh),
            **finfo,
        })
    (OUT_DIR / "bushhouse2025_bulk_metadata.json").write_text(
        json.dumps({"records": bulk_meta_records, "family_counts": fam_counts}, indent=2, allow_nan=False)
    )

    np.savez_compressed(
        OUT_DIR / "bushhouse2025_sealed.npz",
        e285_template_rna=np.array(e285_template_rna),
        facs_loops=np.array(facs_loops),
        facs_sequences=np.array(facs_seqs),
        facs_in_bulk_mask=facs_in_bulk_mask,
        facs_ec50_mM=np.array(facs_ec50, dtype=np.float64),
        facs_log_ec50=np.log(np.array(facs_ec50, dtype=np.float64)),
        facs_fold_change=np.array(facs_fc, dtype=np.float64),
        facs_log_fc=np.log(np.array(facs_fc, dtype=np.float64)),
        facs_cv_ec50=np.array(facs_cv_ec50, dtype=np.float64),
        facs_cv_fc=np.array(facs_cv_fc, dtype=np.float64),
        bulk_index=np.array([ck[0] for ck in bulk_construct_keys], dtype=np.int32),
        bulk_ref_num=np.array([ck[1] for ck in bulk_construct_keys]),
        bulk_alias=np.array([construct_map[ck]["alias_seq_sheet"] for ck in bulk_construct_keys]),
        bulk_aligned_rna=np.array([construct_map[ck]["aligned_rna"] for ck in bulk_construct_keys]),
        bulk_sequences=np.array(bulk_seqs),
        bulk_seq_group_id=bulk_seq_group_id,
        bulk_lengths=np.array([len(s) for s in bulk_seqs], dtype=np.int32),
        dose_construct_id=np.array([d[0] for d in dose_records], dtype=np.int32),
        dose_raw_value=np.array([d[1] for d in dose_records], dtype=np.float64),
        dose_is_zero=np.array([d[2] for d in dose_records], dtype=bool),
        dose_reps_9=np.array([d[3] for d in dose_records], dtype=np.float64),
    )
    return {
        "facs_loops": len(facs_seqs),
        "bulk_constructs_with_fluorescence": len(bulk_construct_keys),
        "bulk_dose_rows": len(dose_records),
        "gapped_sequences_ungapped": gapped_count,
        "alias_mismatches_resolved_by_dual_key": alias_mismatches,
        "facs_bulk_identical_sequence_overlap": facs_bulk_overlap,
    }


def clean_strobel2019_shapeseq() -> dict:
    """Parse all 16 Strobel 2019 cotranscriptional & equilibrium SHAPE-Seq RDAT files."""
    shape_dir = EXT_DIR / "strobel2019_shapeseq"
    parsed_summary = {}
    npz_payload = {}

    for i in range(1, 17):
        acc = f"ZTPRSW_BZCN_{i:04d}"
        lines = (shape_dir / f"{acc}.rdat").read_text().splitlines()
        name = ""
        seq = ""
        ann_type = {}
        ann_len = {}
        data_rows = {}
        for ln in lines:
            if ln.startswith("NAME\t"):
                name = ln.split("\t", 1)[1].strip()
            elif ln.startswith("SEQUENCE\t"):
                seq = ln.split("\t", 1)[1].strip().upper()
            elif ln.startswith("DATA_ANNOTATION:"):
                head, rest = ln.split("\t", 1)
                idx = int(head.split(":")[1])
                fields = dict(tok.split(":", 1) for tok in rest.split("\t") if ":" in tok)
                ann_type[idx] = fields.get("datatype", "")
                id_str = fields.get("ID", "")
                if id_str.startswith("Length"):
                    ann_len[idx] = int(id_str.replace("Length", ""))
                else:
                    ann_len[idx] = len(seq)
            elif ln.startswith("DATA:"):
                parts = ln.split("\t")
                idx = int(parts[0].split(":")[1])
                vals = [float(v) if v not in ("", "NA", "NaN") else np.nan for v in parts[1:]]
                data_rows[idx] = vals

        rho_indices = sorted(idx for idx, dt in ann_type.items() if dt.startswith("REACTIVITY"))
        lengths = np.array([ann_len[idx] for idx in rho_indices], dtype=np.int32)
        L_max = len(seq)
        mat = np.full((len(rho_indices), L_max), np.nan, dtype=np.float64)
        valid_len_mask = np.ones(len(rho_indices), dtype=bool)

        for r_i, idx in enumerate(rho_indices):
            t_len = lengths[r_i]
            # Per authors' RDAT header comment: transcript lengths 88 and 110 contain junk reactivities
            if len(rho_indices) > 5 and t_len in (88, 110):
                valid_len_mask[r_i] = False
                continue
            vals = data_rows[idx]
            mat[r_i, : len(vals)] = vals[:L_max]

        # Explicit per-accession coordinate map from 0-based Strobel index -> 1-based Kelly coordinate (-1 for 5' AU leader or downstream linker > 134)
        kelly_coord = np.full(L_max, -1, dtype=np.int32)
        for s_idx in range(2, L_max):
            k_pos = s_idx - 1  # Strobel 0-based index 2 == Kelly 1-based position 1
            if 1 <= k_pos <= 134:
                kelly_coord[s_idx] = k_pos

        npz_payload[f"{acc}_sequence"] = np.array(seq)
        npz_payload[f"{acc}_name"] = np.array(name)
        npz_payload[f"{acc}_lengths"] = lengths
        npz_payload[f"{acc}_valid_length_mask"] = valid_len_mask
        npz_payload[f"{acc}_rho_matrix"] = mat
        npz_payload[f"{acc}_strobel0_to_kelly1"] = kelly_coord
        parsed_summary[acc] = {
            "name": name,
            "seq_len": L_max,
            "n_transcript_lengths": int(len(lengths)),
            "n_valid_lengths_after_88_110_mask": int(valid_len_mask.sum()),
        }

    # Explicit coordinate map: kelly_1based (1..132) -> strobel_0based = kelly_1based + 1 (since Strobel 1..2 is 5' AU, Strobel 3 = Kelly 1)
    npz_payload["kelly_1based_to_strobel_0based_offset"] = np.array(1, dtype=np.int32)
    np.savez_compressed(OUT_DIR / "strobel2019_shapeseq.npz", **npz_payload)
    return parsed_summary


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    print("[S0.1] Loading canonical 4x4 crossed-block split & verifying unseen-96nt stratum...")
    split_info = load_canonical_15site_split()

    print("[S0.2] Verifying all 8 cross-library intersections & background-lineage seals...")
    lib_struct = verify_all_cross_library_intersections(split_info)

    print("[S0.3] Reconciling all 7 Zenodo libraries (3-level reaction grain) & sealing outer test...")
    zenodo_rep = ingest_and_reconcile_zenodo(split_info, lib_struct)

    print("[S0.4] Cleaning Chen 2013 (582 terminators, hairpin + revcomp cluster split)...")
    chen_rep = clean_chen2013()

    print("[S0.5] Cleaning EternaBench-RS (7,228 switches, stripped annotations, cluster split)...")
    eterna_rep = clean_eternabench()

    print("[S0.6] Cleaning & sealing Bushhouse 2025 (3,289 E285 loops + 276 bulk constructs)...")
    bush_rep = clean_bushhouse2025()

    print("[S0.7] Parsing all 16 Strobel 2019 cotranscriptional & equilibrium SHAPE-Seq RDATs...")
    shape_rep = clean_strobel2019_shapeseq()

    artifacts_sha256 = {
        p.name: {"size_mb": round(p.stat().st_size / 1e6, 3), "sha256": sha256_file(p)}
        for p in sorted(OUT_DIR.glob("*.npz"))
    }

    # Compute exact unmasked sequence union directly from the masked cohorts
    unmasked_union = (
        {row.tobytes() for row in split_info["u004_toks"][split_info["train_mask"]]}
        | {row.tobytes() for row in split_info["u019_toks"][split_info["train_mask"]]}
        | {row.tobytes() for row in lib_struct["u015_toks"][np.repeat(split_info["train_mask"], 16)]}
        | {row.tobytes() for row in lib_struct["u016_toks"][np.repeat(split_info["train_mask"], 16)]}
        | {row.tobytes() for row in lib_struct["u017_toks"][~lib_struct["u017_sealed"]]}
        | {row.tobytes() for row in lib_struct["u018_toks"][~lib_struct["u018_sealed"]]}
        | {row.tobytes() for row in lib_struct["u020_toks"][~lib_struct["u020_sealed"]]}
    )

    report = {
        "status": "ALL_STAGE0_DATA_HYGIENE_ASSERTIONS_PASSED",
        "elapsed_sec": round(time.time() - t0, 2),
        "split_summary": {
            "u004_u019_inner_train": 16384,
            "u004_u019_inner_val": 8192,
            "u004_inner_val_unseen_96nt_rows": 640,
            "u004_inner_val_unseen_96nt_unique_prefixes": 512,
            "u004_u019_full_dev": 24576,
            "u004_u019_outer_test_sealed": 8192,
            "u017_dev_unmasked": 48,
            "u017_outer_test_sealed_Bgroup0": 16,
            "u015_u016_supervised_s3b_ceiling": 786432,
            "u015_u016_outer_test_sealed": 262144,
            "union_distinct_sequences": 1065018,
            "union_unmasked_distinct_sequences_exact": len(unmasked_union),
        },
        "cross_library_intersections": lib_struct["intersections"],
        "zenodo_3level_reconciliations": zenodo_rep["reconciliations"],
        "zenodo_depth_audit": zenodo_rep["depth_audit"],
        "chen2013": chen_rep,
        "eternabench_rs": eterna_rep,
        "bushhouse2025": bush_rep,
        "strobel2019_shapeseq": shape_rep,
        "processed_artifacts": artifacts_sha256,
    }
    out_json = RES_DIR / "stage0_data_ledger_audit.json"
    out_json.write_text(json.dumps(report, indent=2))
    print(f"[DONE] Stage S0 data hygiene & reconciliation passed 100% in {report['elapsed_sec']}s -> {out_json}")


if __name__ == "__main__":
    main()
