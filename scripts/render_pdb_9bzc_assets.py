#!/usr/bin/env python3
"""
Render clean, publication-grade 3D depth-shaded molecular ribbon/tube + CPK sphere
illustrations directly from experimental PDB 9BZC coordinates (Nature News & Views
aesthetic, matching ProDit Fig. 1: soft silver-grey backbone, highlighted coral
3D clamp & teal P3 pseudoknot helix, and depth-shaded CPK spheres with specular
highlights for bound ZMP).
"""
from pathlib import Path
import numpy as np
from scipy.interpolate import splprep, splev
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

ROOT = Path(__file__).resolve().parents[1]
ASSET_DIR = ROOT / "paper" / "figures" / "assets"
ASSET_DIR.mkdir(parents=True, exist_ok=True)


def load_9bzc_atoms():
    cif_path = ROOT / "data" / "pdb" / "pdb_00009bzc.cif"
    c4 = {}
    base_n = {}
    zmp_atoms = []
    with open(cif_path) as f:
        for line in f:
            if not line.startswith(("ATOM", "HETATM")):
                continue
            parts = line.split()
            rec = parts[0]
            atom = parts[3].strip('"')
            elem = parts[2]
            res = parts[5]
            chain = parts[6]
            xyz = np.array([float(parts[10]), float(parts[11]), float(parts[12])])
            auth_seq = int(parts[16])
            if rec == "ATOM" and chain == "A":
                kpos = auth_seq + 9
                if atom == "C4'":
                    c4[kpos] = xyz
                elif atom in ("N9", "N1"):
                    base_n[kpos] = xyz
            elif rec == "HETATM" and res == "AMZ" and auth_seq == 105 and parts[18] in ("A", "."):
                zmp_atoms.append((elem, atom, xyz))
    return c4, base_n, zmp_atoms


def orient_coords(c4, base_n, zmp_atoms):
    keys = sorted(c4.keys())
    pts = np.array([c4[k] for k in keys])
    center = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - center, full_matrices=False)
    # Ensure consistent right-handed orientation with ZMP facing front (+z)
    R = vt.copy()
    if np.linalg.det(R) < 0:
        R[2] *= -1
    zmp_xyz = np.array([a[2] for a in zmp_atoms])
    if ((zmp_xyz - center) @ R.T)[:, 2].mean() < 0:
        R[1] *= -1
        R[2] *= -1

    c4_rot = {k: (c4[k] - center) @ R.T for k in keys}
    bn_rot = {k: (base_n[k] - center) @ R.T for k in base_n}
    zmp_rot = [(e, a, (xyz - center) @ R.T) for e, a, xyz in zmp_atoms]
    return c4_rot, bn_rot, zmp_rot


def hex_to_rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i+2], 16) / 255.0 for i in (0, 2, 4)])


def shade_color(base_hex, z_norm, light_bias=0.0):
    rgb = hex_to_rgb(base_hex)
    # Depth cueing: front (+z) is brighter/richer, back (-z) blends softly toward warm paper
    paper = np.array([0.965, 0.961, 0.933])
    depth_mix = np.clip(0.22 + 0.78 * z_norm + light_bias, 0.15, 1.0)
    out = paper * (1.0 - depth_mix) + rgb * depth_mix
    return np.clip(out, 0, 1)


def render_molecule(out_path: Path, mode: str = "holo_clamp"):
    """
    mode:
      - 'holo_clamp': Silver-grey scaffold + teal P3 (84-98) + coral J1-2 clamp (41-48) + CPK ZMP spheres
      - 'attribution': Highlight exact 3D clamp contacts & ZMP pocket with glowing halos
    """
    c4, bn, zmp = load_9bzc_atoms()
    c4, bn, zmp = orient_coords(c4, bn, zmp)

    # Split into contiguous segments (breaks cleanly at unresolved 78-79)
    keys = sorted(c4.keys())
    segments = []
    cur = [keys[0]]
    for k in keys[1:]:
        if k == cur[-1] + 1:
            cur.append(k)
        else:
            segments.append(cur)
            cur = [k]
    segments.append(cur)

    all_xyz = np.array([c4[k] for k in keys])
    z_min, z_max = all_xyz[:, 2].min(), all_xyz[:, 2].max()

    draw_items = []  # (z_depth, kind, payload)

    # 1. Smooth 3D spline backbone tube beads/segments
    for seg in segments:
        pts = np.array([c4[k] for k in seg])
        pos_arr = np.array(seg, dtype=float)
        if len(seg) >= 4:
            tck, u = splprep([pts[:, 0], pts[:, 1], pts[:, 2]], s=1.2, k=3)
            u_fine = np.linspace(0, 1, len(seg) * 10)
            xf, yf, zf = splev(u_fine, tck)
            pos_fine = np.interp(u_fine, u, pos_arr)
        else:
            xf, yf, zf, pos_fine = pts[:, 0], pts[:, 1], pts[:, 2], pos_arr

        for i in range(len(xf) - 1):
            pm = 0.5 * (pos_fine[i] + pos_fine[i + 1])
            zm = 0.5 * (zf[i] + zf[i + 1])
            zn = (zm - z_min) / (z_max - z_min + 1e-6)

            if 41.0 <= pm <= 48.5:
                bcol = "#E04F3E"   # Coral-red 3D clamp loop (like ProDit red motif!)
                rad = 1.18
            elif 83.5 <= pm <= 98.5:
                bcol = "#1F8A70"   # Rich Nature teal P3 pseudoknot stem
                rad = 1.15
            else:
                bcol = "#9AA5B1"   # Soft silver-grey scaffold
                rad = 0.98

            draw_items.append((
                zm, "tube",
                (xf[i], yf[i], xf[i + 1], yf[i + 1], zn, bcol, rad)
            ))

    # 2. Base-rung sticks for helical character
    for k in keys:
        if k in bn:
            p0, p1 = c4[k], bn[k]
            zm = 0.5 * (p0[2] + p1[2])
            zn = (zm - z_min) / (z_max - z_min + 1e-6)
            if 42 <= k <= 47:
                bcol = "#E04F3E"
            elif 84 <= k <= 98:
                bcol = "#1F8A70"
            else:
                bcol = "#B0BAC5"
            draw_items.append((zm - 0.3, "rung", (p0[0], p0[1], p1[0], p1[1], zn, bcol)))

    # 3. CPK space-filling spheres for ZMP ligand (just like ProDit Fig. 1a!)
    if mode != "apo_open":
        cpk_colors = {
            "C": "#475569",
            "N": "#2563EB",
            "O": "#DC2626",
            "P": "#D97706",
        }
        cpk_radii = {"C": 1.48, "N": 1.42, "O": 1.36, "P": 1.72}
        for elem, aname, xyz in zmp:
            zn = np.clip((xyz[2] - z_min) / (z_max - z_min + 1e-6), 0, 1)
            col = cpk_colors.get(elem, "#64748B")
            rad = cpk_radii.get(elem, 1.4)
            draw_items.append((xyz[2] + 0.6, "cpk", (xyz[0], xyz[1], zn, col, rad)))

    # 4. Dashed 3D clamp hydrogen-bond connectors (44-88, 43-88, 46-87)
    if mode in ("holo_clamp", "attribution"):
        for a, b in [(44, 88), (43, 88), (46, 87)]:
            pa = bn.get(a, c4[a])
            pb = bn.get(b, c4[b])
            zm = max(pa[2], pb[2]) + 1.2
            draw_items.append((zm, "clamp_bond", (pa[0], pa[1], pb[0], pb[1])))

    # Depth-sort back-to-front (Painter's algorithm)
    draw_items.sort(key=lambda x: x[0])

    fig, ax = plt.subplots(figsize=(3.4, 3.2), dpi=450)
    fig.patch.set_alpha(0.0)
    ax.patch.set_alpha(0.0)

    for _, kind, pay in draw_items:
        if kind == "tube":
            x0, y0, x1, y1, zn, bcol, rad = pay
            col_dark = shade_color(bcol, zn * 0.72)
            col_main = shade_color(bcol, zn, light_bias=0.06)
            col_hi = np.clip(col_main * 0.65 + 0.35, 0, 1)
            # Outer shadow contour -> main tube -> specular highlight core
            ax.plot([x0, x1], [y0, y1], color=col_dark, lw=rad * 5.2, solid_capstyle="round", zorder=2)
            ax.plot([x0, x1], [y0, y1], color=col_main, lw=rad * 3.9, solid_capstyle="round", zorder=2)
            ax.plot([x0 - 0.15, x1 - 0.15], [y0 + 0.18, y1 + 0.18], color=col_hi, lw=rad * 1.2, solid_capstyle="round", zorder=2)
        elif kind == "rung":
            x0, y0, x1, y1, zn, bcol = pay
            col_r = shade_color(bcol, zn * 0.9)
            ax.plot([x0, x1], [y0, y1], color=col_r, lw=1.6, solid_capstyle="round", alpha=0.85, zorder=2)
        elif kind == "cpk":
            x, y, zn, bcol, rad = pay
            base_rgb = hex_to_rgb(bcol)
            dark_rgb = base_rgb * 0.65
            hi_rgb = np.clip(base_rgb * 0.4 + 0.6, 0, 1)
            ax.add_patch(Circle((x, y), rad * 1.05, facecolor=dark_rgb, edgecolor="white", lw=0.25, zorder=4))
            ax.add_patch(Circle((x - 0.15 * rad, y + 0.15 * rad), rad * 0.82, facecolor=base_rgb, edgecolor="none", zorder=4))
            ax.add_patch(Circle((x - 0.36 * rad, y + 0.36 * rad), rad * 0.30, facecolor=hi_rgb, edgecolor="none", zorder=4))
        elif kind == "clamp_bond":
            x0, y0, x1, y1 = pay
            ax.plot([x0, x1], [y0, y1], ls=(0, (2.2, 1.8)), lw=1.5, color="#D97706", zorder=5)

    pad = 4.0
    ax.set_xlim(all_xyz[:, 0].min() - pad, all_xyz[:, 0].max() + pad)
    ax.set_ylim(all_xyz[:, 1].min() - pad, all_xyz[:, 1].max() + pad)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.04, transparent=True, dpi=450)
    plt.close(fig)


if __name__ == "__main__":
    render_molecule(ASSET_DIR / "pdb_9bzc_3d_holo.png", mode="holo_clamp")
    render_molecule(ASSET_DIR / "pdb_9bzc_3d_apo.png", mode="apo_open")
    print("Rendered 3D molecular assets in:", ASSET_DIR)
