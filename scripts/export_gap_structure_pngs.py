"""Export transparent 300 DPI PNGs of the three real GaP polymorph unit cells from MP snapshot."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import yaml
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import make_figures as mf
from provmat_verify.pipeline.calibrate import load_calibrated_envelopes


def render_structure_png(
    struct: Structure,
    out_png: Path,
    elev: float,
    azim: float,
    muted: bool = False,
    bond_cutoff: float = 2.68,
) -> None:
    """Render clean transparent-background 3D conventional unit cell PNG at 300 DPI."""
    conv = SpacegroupAnalyzer(struct).get_conventional_standard_structure()
    lat = conv.lattice
    mat = lat.matrix

    tol = 0.06
    coords_cart: list[np.ndarray] = []
    species_list: list[str] = []
    for site in conv:
        fc = np.mod(site.frac_coords, 1.0)
        el = site.specie.symbol
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    cand = fc + np.array([dx, dy, dz], dtype=float)
                    if np.all(cand >= -tol) and np.all(cand <= 1.0 + tol):
                        cart = lat.get_cartesian_coords(cand)
                        if not any(np.linalg.norm(cart - prev) < 0.1 for prev in coords_cart):
                            coords_cart.append(cart)
                            species_list.append(el)

    pts = np.asarray(coords_cart)
    fig = plt.figure(figsize=(3.6, 3.6), dpi=300)
    ax = fig.add_subplot(111, projection="3d")
    ax.patch.set_alpha(0.0)
    fig.patch.set_alpha(0.0)

    corners = np.array(
        [[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=float
    ) @ mat
    edge_idx = [
        (0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3),
        (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7),
    ]
    edge_col = "#64748B" if muted else "#334155"
    edge_ls = "--" if muted else "-"
    edge_lw = 1.4 if muted else 1.5
    edge_alpha = 0.78 if muted else 0.90
    for i, j in edge_idx:
        ax.plot(
            [corners[i, 0], corners[j, 0]],
            [corners[i, 1], corners[j, 1]],
            [corners[i, 2], corners[j, 2]],
            color=edge_col,
            linewidth=edge_lw,
            linestyle=edge_ls,
            alpha=edge_alpha,
        )

    base = [[corners[0], corners[2], corners[6], corners[4]]]
    ax.add_collection3d(
        Poly3DCollection(base, alpha=0.06 if not muted else 0.04, facecolor="#64748B", edgecolor="none")
    )

    bond_col = "#CBD5E1" if muted else "#94A3B8"
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            if species_list[i] != species_list[j]:
                d = float(np.linalg.norm(pts[i] - pts[j]))
                if 1.5 <= d <= bond_cutoff:
                    ax.plot(
                        [pts[i, 0], pts[j, 0]],
                        [pts[i, 1], pts[j, 1]],
                        [pts[i, 2], pts[j, 2]],
                        color=bond_col,
                        linewidth=2.2,
                        alpha=0.88 if not muted else 0.70,
                        zorder=1,
                    )

    if muted:
        style_map = {
            "Ga": {"color": "#94A3B8", "edge": "#475569", "size": 340},
            "P": {"color": "#CBD5E1", "edge": "#64748B", "size": 220},
        }
    else:
        style_map = {
            "Ga": {"color": "#009E73", "edge": "#0F172A", "size": 360},
            "P": {"color": "#E69F00", "edge": "#0F172A", "size": 230},
        }

    for el in ("Ga", "P"):
        mask = np.array([s == el for s in species_list])
        if mask.any():
            st = style_map[el]
            ax.scatter(
                pts[mask, 0],
                pts[mask, 1],
                pts[mask, 2],
                c=st["color"],
                s=st["size"],
                edgecolors=st["edge"],
                linewidths=1.2,
                depthshade=False,
                alpha=0.85 if muted else 1.0,
                zorder=3,
            )

    all_pts = np.vstack([corners, pts])
    mins = all_pts.min(axis=0)
    maxs = all_pts.max(axis=0)
    center = 0.5 * (mins + maxs)
    span = float(max(maxs - mins)) * 0.54
    ax.set_xlim(center[0] - span, center[0] + span)
    ax.set_ylim(center[1] - span, center[1] + span)
    ax.set_zlim(center[2] - span, center[2] + span)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.04, transparent=True)
    plt.close(fig)


def main() -> None:
    cfg = yaml.safe_load((REPO_ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    env = load_calibrated_envelopes(REPO_ROOT / "outputs" / "final" / "calibrated_envelopes.json")
    mult = float(json.loads((REPO_ROOT / "outputs" / "final" / "frozen_params.json").read_text(encoding="utf-8"))["chosen_multiplier"])
    _, structs = mf._select_fig2_compound(REPO_ROOT / "data", env, cfg, mult)

    out_dir = REPO_ROOT / "outputs" / "figures_final_300dpi" / "gap_structures"
    render_structure_png(structs["shape1"], out_dir / "GaP_1_ZincBlende_mp-aaaaadru_SG216.png", elev=18.0, azim=-55.0, muted=False)
    render_structure_png(structs["shape2"], out_dir / "GaP_2_Wurtzite_mp-aaaaandq_SG186.png", elev=17.0, azim=-62.0, muted=False)
    render_structure_png(structs["unstable"], out_dir / "GaP_3_Tetragonal_mp-aaacdhil_SG123_excluded.png", elev=18.0, azim=-52.0, muted=True)
    render_structure_png(structs["unstable"], out_dir / "GaP_3_Tetragonal_mp-aaacdhil_SG123_colored.png", elev=18.0, azim=-52.0, muted=False)
    for p in sorted(out_dir.glob("*.png")):
        print("Wrote:", p, f"({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
