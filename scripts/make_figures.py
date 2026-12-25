"""Generate all publication figures (Fig 1-2 Draw.io + 3D assets, Fig 3-10 plots) and figures_bundle.zip."""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import pandas as pd
import yaml
from pymatgen.core import Composition, Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from provmat_verify.data_prep.align_polymorphs import load_polymorph_index
from provmat_verify.pipeline.calibrate import _exclude_semilocal_metal_pairs, load_calibrated_envelopes
from provmat_verify.pipeline.extract import build_claim_record
from provmat_verify.pipeline.verifier import verify_claim
from scripts.drawio_builder import build_fig1_flowchart_xml, build_fig2_polymorph_xml

NAVY = "#1B365D"
BLUE = "#0072B2"
SKY = "#56B4E9"
GREEN = "#009E73"
ORANGE = "#E69F00"
VERMILION = "#D55E00"
PURPLE = "#CC79A7"
SLATE = "#64748B"
LIGHT_GRAY = "#94A3B8"

METHOD_LABELS = {
    "provmat_verify": "ProvMat-Verify (Ours)",
    "b1_mp_only": "B1: MP-only",
    "b1_jarvis_only": "B1: JARVIS-only",
    "b2_naive_multidb": "B2: Naive Multi-DB",
    "b3_numeric_sc": "B3: Numeric SC",
    "b3_selfcheck_nli": "B3: SelfCheck-NLI",
    "b4_retrieval_semantic": "B4: Retrieval Sim.",
    "b5_hallumat_style": "B5: HalluMat-style",
    "a1_no_provenance": "A1: Metadata-gate only",
    "a1_metadata_gate_only": "A1: Metadata-gate only",
    "a1b_functional_guard": "Functional-guard ablation",
    "a2_phase_agnostic": "A2: Phase-agnostic (with hull)",
    "a2b_phase_agnostic_no_hull": "A2b: Phase-agnostic (no hull)",
    "a3_fixed_tol": "A3: Fixed Tol.",
    "a4_binary_forced": "A4: Binary Forced",
    "a5_one_db_mp": "A5: Single-DB (MP)",
    "mp_pbe_fixed": "B1: MP-only",
    "jarvis_only": "B1: JARVIS-only",
    "naive_multidb": "B2: Naive Multi-DB",
    "ablation_no_provenance": "A1: Metadata-gate only",
    "ablation_metadata_gate_only": "A1: Metadata-gate only",
    "ablation_functional_guard": "Functional-guard ablation",
    "ablation_phase_agnostic": "A2: Phase-agnostic (with hull)",
    "ablation_phase_agnostic_no_hull": "A2b: Phase-agnostic (no hull)",
    "ablation_fixed_tol": "A3: Fixed Tol.",
    "ablation_binary_forced": "A4: Binary Forced",
    "ablation_one_db_mp": "A5: Single-DB (MP)",
}


def _configure_elsevier_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _save_both(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


def _select_fig2_compound(
    data_dir: Path,
    envelopes: dict[str, Any],
    cfg: dict[str, Any],
    decision_multiplier: float,
) -> tuple[dict[str, Any], dict[str, Structure]]:
    """Select clean real 2-polymorph exact-match compound (GaP) and verify all 3 claim states."""
    idx = load_polymorph_index(data_dir / "aligned_polymorphs.parquet")
    mp_df = pd.read_parquet(data_dir / "mp_snapshot.parquet")
    recs = idx["GaP"]

    acc = [
        r for r in recs
        if r.mp_id and r.jid and min(h for h in (r.e_hull_mp, r.e_hull_jarvis) if h is not None) <= 0.10
    ]
    unacc = [r for r in recs if r not in acc]
    acc.sort(key=lambda r: float(r.e_hull_mp or 0.0))
    r1, r2 = acc[0], acc[1]
    ru = unacc[0]

    # Run actual verify_claim for the 3 illustrative band-gap values on GaP.
    c_sup = build_claim_record("fig2_sup", "GaP", "band_gap", 1.45, "eV")
    res_sup = verify_claim(c_sup, idx, envelopes=envelopes, config=cfg, decision_multiplier=decision_multiplier)
    c_amb = build_claim_record("fig2_amb", "GaP", "band_gap", 1.10, "eV")
    res_amb = verify_claim(c_amb, idx, envelopes=envelopes, config=cfg, decision_multiplier=decision_multiplier)
    c_bad = build_claim_record("fig2_bad", "GaP", "band_gap", 0.50, "eV")
    res_bad = verify_claim(c_bad, idx, envelopes=envelopes, config=cfg, decision_multiplier=decision_multiplier)

    assert res_sup.verdict == "Supported" and res_sup.reason_code == "CONSENSUS_SUPPORTED"
    assert res_amb.verdict == "Unverifiable" and res_amb.reason_code == "POLYMORPH_CONFLICT"
    assert res_bad.verdict == "Contradicted" and res_bad.reason_code == "CONSENSUS_CONTRADICTED"

    b1 = res_sup.envelope_bounds[r1.polymorph_key]
    b2 = res_sup.envelope_bounds[r2.polymorph_key]
    tol_eff = float(envelopes["band_gap_semilocal"]["calibrated_tol"]) * float(decision_multiplier)

    struct_map: dict[str, Structure] = {}
    for label, mid in [("shape1", r1.mp_id), ("shape2", r2.mp_id), ("unstable", ru.mp_id)]:
        raw_s = mp_df[mp_df["mp_id"] == mid].iloc[0]["structure_mp_json"]
        struct_map[label] = Structure.from_dict(json.loads(raw_s))

    meta: dict[str, Any] = {
        "formula": "GaP",
        "property": "band_gap",
        "tol_eff_ev": tol_eff,
        "decision_multiplier": float(decision_multiplier),
        "shape1": {
            "name": "Zinc-blende",
            "polymorph_key": r1.polymorph_key,
            "mp_id": r1.mp_id,
            "jid": r1.jid,
            "space_group": int(r1.space_group_mp or 216),
            "symbol": "F-43m",
            "struct_match_class": r1.struct_match_class,
            "e_hull_mp": float(r1.e_hull_mp),
            "mp_bandgap_pbe": float(r1.mp_bandgap_pbe),
            "jarvis_bandgap_optb88": float(r1.jarvis_bandgap_optb88),
            "env_low": float(b1[0]),
            "env_high": float(b1[1]),
        },
        "shape2": {
            "name": "Wurtzite",
            "polymorph_key": r2.polymorph_key,
            "mp_id": r2.mp_id,
            "jid": r2.jid,
            "space_group": int(r2.space_group_mp or 186),
            "symbol": "P6₃mc",
            "struct_match_class": r2.struct_match_class,
            "e_hull_mp": float(r2.e_hull_mp),
            "mp_bandgap_pbe": float(r2.mp_bandgap_pbe),
            "jarvis_bandgap_optb88": float(r2.jarvis_bandgap_optb88),
            "env_low": float(b2[0]),
            "env_high": float(b2[1]),
        },
        "unstable": {
            "name": "High-Energy Tetragonal",
            "polymorph_key": ru.polymorph_key,
            "mp_id": ru.mp_id,
            "space_group": int(ru.space_group_mp or 123),
            "symbol": "P4/mmm",
            "e_hull_mp": float(ru.e_hull_mp),
            "filtered_out_reason": f"E_hull ({float(ru.e_hull_mp):.3f} eV/atom) > tau_hull (0.10 eV/atom)",
        },
        "example_claims": {
            "supported": {
                "value_ev": 1.45,
                "verdict": res_sup.verdict,
                "reason_code": res_sup.reason_code,
            },
            "polymorph_conflict": {
                "value_ev": 1.10,
                "verdict": res_amb.verdict,
                "reason_code": res_amb.reason_code,
            },
            "contradicted": {
                "value_ev": 0.50,
                "verdict": res_bad.verdict,
                "reason_code": res_bad.reason_code,
            },
        },
    }
    return meta, struct_map


def _render_crystal_cell(
    struct: Structure,
    title: str,
    subtitle: str,
    out_png: Path,
    elev: float = 20.0,
    azim: float = -58.0,
) -> None:
    """Render clean white-background 3D conventional unit cell with bonds and atom legend."""
    conv = SpacegroupAnalyzer(struct).get_conventional_standard_structure()
    lat = conv.lattice
    mat = lat.matrix  # rows a, b, c

    # Include periodic boundary images near [0, 1]^3 cell faces so unit cell looks complete.
    tol = 0.06
    coords_cart: list[np.ndarray] = []
    species_list: list[str] = []
    for site in conv:
        fc = np.mod(site.frac_coords, 1.0)
        el = site.specie.symbol
        shifts = []
        for s in (0, 1):
            shifts.append(s)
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
    fig = plt.figure(figsize=(4.4, 4.2), dpi=300)
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("#FFFFFF")
    fig.patch.set_facecolor("#FFFFFF")

    # Unit cell parallelepiped edges
    corners = np.array(
        [[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=float
    ) @ mat
    edge_idx = [
        (0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3),
        (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7),
    ]
    for i, j in edge_idx:
        ax.plot(
            [corners[i, 0], corners[j, 0]],
            [corners[i, 1], corners[j, 1]],
            [corners[i, 2], corners[j, 2]],
            color="#475569", linewidth=1.2, linestyle="-", alpha=0.85,
        )

    # Subtle shaded bottom base for 3D depth cue
    base = [[corners[0], corners[2], corners[6], corners[4]]]
    ax.add_collection3d(Poly3DCollection(base, alpha=0.05, facecolor="#94A3B8", edgecolor="none"))

    # Bonds (nearest Ga-P pairs <= 2.65 A)
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            if species_list[i] != species_list[j]:
                d = float(np.linalg.norm(pts[i] - pts[j]))
                if 1.5 <= d <= 2.65:
                    ax.plot(
                        [pts[i, 0], pts[j, 0]],
                        [pts[i, 1], pts[j, 1]],
                        [pts[i, 2], pts[j, 2]],
                        color="#94A3B8", linewidth=2.0, alpha=0.85, zorder=1,
                    )

    style_map = {
        "Ga": {"color": GREEN, "size": 340, "label": "Ga (Gallium)"},
        "P": {"color": ORANGE, "size": 210, "label": "P (Phosphorus)"},
    }
    for el in ("Ga", "P"):
        mask = np.array([s == el for s in species_list])
        if mask.any():
            st = style_map[el]
            ax.scatter(
                pts[mask, 0], pts[mask, 1], pts[mask, 2],
                c=st["color"], s=st["size"], edgecolors="#0F172A", linewidths=1.1,
                depthshade=False, label=st["label"], zorder=3,
            )

    # Equal aspect box
    all_pts = np.vstack([corners, pts])
    mins = all_pts.min(axis=0)
    maxs = all_pts.max(axis=0)
    center = 0.5 * (mins + maxs)
    span = float(max(maxs - mins)) * 0.56
    ax.set_xlim(center[0] - span, center[0] + span)
    ax.set_ylim(center[1] - span, center[1] + span)
    ax.set_zlim(center[2] - span, center[2] + span)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()

    ax.set_title(f"{title}\n{subtitle}", fontsize=10.5, fontweight="bold", color=NAVY, pad=4)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.05), ncol=2, frameon=False, fontsize=9)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _render_fig2_numberline(meta: dict[str, Any], out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.6, 3.8))
    _draw_numberline_on_ax(ax, meta, show_title=True)
    _save_both(fig, out_dir, "fig2_numberline")


def _build_fig3_calibration(data_dir: Path, envelopes: dict[str, Any], out_dir: Path) -> None:
    df = pd.read_parquet(data_dir / "aligned_polymorphs.parquet")
    test_chemsys = set(str(c) for c in json.loads((data_dir / "test_chemsys.json").read_text(encoding="utf-8")))
    unique_f = df["reduced_formula"].dropna().astype(str).unique()
    f_to_cs = {f: Composition(f).chemical_system for f in unique_f}
    df["chemsys"] = df["reduced_formula"].astype(str).map(f_to_cs)
    calib_df = df[(df["structure_matched"] == True) & (~df["chemsys"].isin(test_chemsys))].copy()  # noqa: E712

    fe_df = calib_df.dropna(subset=["mp_formation_e", "jarvis_formation_e"]).copy()
    fe_df["abs_diff"] = np.abs(fe_df["mp_formation_e"] - fe_df["jarvis_formation_e"])

    sl_all = calib_df.dropna(subset=["mp_bandgap_pbe", "jarvis_bandgap_optb88"]).copy()
    sl_nonmetal, n_sl_total, n_sl_nonmetal = _exclude_semilocal_metal_pairs(
        sl_all, float(envelopes.get("metal_gap_threshold", 0.05))
    )
    sl_nonmetal = sl_nonmetal.copy()
    sl_nonmetal["abs_diff"] = np.abs(sl_nonmetal["mp_bandgap_pbe"] - sl_nonmetal["jarvis_bandgap_optb88"])
    n_metal_excl = n_sl_total - n_sl_nonmetal

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.15), constrained_layout=True)

    # Panel (a): Formation Energy
    bins_fe = np.linspace(0.0, 0.55, 28)
    fe_exact = np.clip(fe_df[fe_df["struct_match_class"] == "exact"]["abs_diff"], 0, 0.549)
    fe_equiv = np.clip(fe_df[fe_df["struct_match_class"] == "equivalent"]["abs_diff"], 0, 0.549)
    ax1.hist([fe_exact, fe_equiv], bins=bins_fe, stacked=True,
             color=[BLUE, SKY], edgecolor="white", linewidth=0.5,
             label=[f"Exact match (n={len(fe_exact):,})", f"Equivalent match (n={len(fe_equiv):,})"])
    q90_fe = float(envelopes["formation_energy"]["calibrated_tol"])
    clip_fe = float(envelopes["formation_energy"]["clip_max"])
    ax1.axvline(q90_fe, color=NAVY, linestyle="-", linewidth=2.2, label=f"Calibrated q90 = {q90_fe:.4f} eV/atom")
    ax1.axvline(clip_fe, color=VERMILION, linestyle="--", linewidth=1.8, label=f"Clip cap = {clip_fe:.2f} eV/atom")
    ax1.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.54])
    ax1.set_xticklabels(["0.0", "0.1", "0.2", "0.3", "0.4", "≥0.55"])
    ax1.text(0.98, 0.55, "rightmost bin = overflow", transform=ax1.transAxes,
             ha="right", va="center", fontsize=8.0, style="italic", color="#475569")
    ax1.set_title(f"(a) Formation Energy |MP − JARVIS| (n={len(fe_df):,})")
    ax1.set_xlabel(r"$|\Delta H_f(\mathrm{MP}) - \Delta H_f(\mathrm{JARVIS})|$ (eV/atom)")
    ax1.set_ylabel("Pair Count")
    ax1.legend(frameon=False, loc="upper right", fontsize=8.5)

    # Panel (b): Band Gap Semilocal Non-metals
    bins_bg = np.linspace(0.0, 1.0, 26)
    bg_exact = np.clip(sl_nonmetal[sl_nonmetal["struct_match_class"] == "exact"]["abs_diff"], 0, 0.999)
    bg_equiv = np.clip(sl_nonmetal[sl_nonmetal["struct_match_class"] == "equivalent"]["abs_diff"], 0, 0.999)
    ax2.hist([bg_exact, bg_equiv], bins=bins_bg, stacked=True,
             color=[GREEN, "#80CBC4"], edgecolor="white", linewidth=0.5,
             label=[f"Exact match (n={len(bg_exact):,})", f"Equivalent match (n={len(bg_equiv):,})"])
    q80_bg = float(envelopes["band_gap_semilocal"]["calibrated_tol"])
    clip_bg = float(envelopes["band_gap_semilocal"]["clip_max"])
    ax2.axvline(q80_bg, color=NAVY, linestyle="-", linewidth=2.2, label=f"Calibrated q80 = {q80_bg:.4f} eV")
    ax2.axvline(clip_bg, color=VERMILION, linestyle="--", linewidth=1.8, label=f"Clip cap = {clip_bg:.2f} eV")
    ax2.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 0.98])
    ax2.set_xticklabels(["0.0", "0.2", "0.4", "0.6", "0.8", "≥1.0"])
    ax2.text(
        0.97, 0.56, f"Excluded {n_metal_excl:,} zero-gap\nmetal pairs (≤0.05 eV)",
        transform=ax2.transAxes, ha="right", va="center", fontsize=8.8, color="#334155",
        bbox=dict(boxstyle="round,pad=0.3", fc="#F8FAFC", ec="#CBD5E1"),
    )
    ax2.text(0.97, 0.41, "rightmost bin = overflow", transform=ax2.transAxes,
             ha="right", va="center", fontsize=8.0, style="italic", color="#475569")
    ax2.set_title(f"(b) Semilocal Band Gap Non-Metals (n={n_sl_nonmetal:,})")
    ax2.set_xlabel(r"$|E_g(\mathrm{PBE}) - E_g(\mathrm{OptB88})|$ (eV)")
    ax2.set_ylabel("Pair Count")
    ax2.legend(frameon=False, loc="upper right", fontsize=8.5)

    _save_both(fig, out_dir, "fig3_calibration_envelopes")


def _build_fig4_headline_far(t1: pd.DataFrame, out_dir: Path) -> None:
    cand_order = [
        "b4_retrieval_semantic",
        "b1_mp_only",
        "b1_jarvis_only",
        "b2_naive_multidb",
        "b5_hallumat_style",
        "b3_selfcheck_nli",
        "b3_numeric_sc",
        "provmat_verify",
    ]
    avail = set(t1["method"])
    order = [m for m in cand_order if m in avail]
    sub = t1.set_index("method").loc[order].reset_index()

    fig, ax = plt.subplots(figsize=(8.2, 4.5), constrained_layout=True)
    y = np.arange(len(sub))
    colors = [NAVY if m == "provmat_verify" else LIGHT_GRAY for m in sub["method"]]
    vals = sub["far"].to_numpy() * 100.0
    err_lo = (sub["far"] - sub["far_ci_low"]).to_numpy() * 100.0
    err_hi = (sub["far_ci_high"] - sub["far"]).to_numpy() * 100.0

    ax.barh(y, vals, xerr=[err_lo, err_hi], height=0.62, color=colors,
            edgecolor="#1E293B", linewidth=0.7, error_kw={"elinewidth": 1.3, "capsize": 3.5, "ecolor": "#1E293B"})
    ax.set_yticks(y)
    ax.set_yticklabels([METHOD_LABELS.get(m, m) for m in sub["method"]], fontsize=9.8)
    for ticklabel, m in zip(ax.get_yticklabels(), sub["method"]):
        if m == "provmat_verify":
            ticklabel.set_fontweight("bold")
            ticklabel.set_color(NAVY)

    max_right = max(float(np.max(vals + err_hi)) if len(vals) else 10.0, 20.0)
    for yi, v, ehi, m in zip(y, vals, err_hi, sub["method"]):
        weight = "bold" if m == "provmat_verify" else "normal"
        col = NAVY if m == "provmat_verify" else "#334155"
        ax.text(v + ehi + max_right * 0.018, yi, f"{v:.2f}%", va="center", ha="left", fontsize=9.5, fontweight=weight, color=col)

    n_eval = int(sub["n_evaluated"].iloc[0]) if "n_evaluated" in sub.columns else int(sub["n_total"].iloc[0])
    ax.set_xlim(0, max_right * 1.18)
    ax.set_xlabel("False-Accusation Rate (FAR %, lower is better)")
    ax.set_title(f"False Accusations on True Claims (n={n_eval:,} Evaluated Claims, 95% Chemsys Bootstrap CI)")
    _save_both(fig, out_dir, "fig4_headline_far_bars")


def _build_fig5_risk_coverage(rc: pd.DataFrame, t1: pd.DataFrame, out_dir: Path) -> None:
    cand_methods = [
        ("provmat_verify", NAVY, "-", 2.6, (-0.11, 0.11), "center"),
        ("b1_mp_only", BLUE, "--", 1.7, (-0.01, -0.09), "center"),
        ("b1_jarvis_only", GREEN, "-.", 1.7, (-0.03, -0.095), "center"),
        ("b2_naive_multidb", ORANGE, ":", 1.9, (0.04, 0.06), "center"),
        ("b3_numeric_sc", PURPLE, "--", 1.6, (-0.02, 0.08), "center"),
        ("b3_selfcheck_nli", "#8C564B", "-", 1.5, (-0.06, 0.12), "center"),
        ("b4_retrieval_semantic", SLATE, ":", 1.5, (-0.05, 0.09), "center"),
        ("b5_hallumat_style", VERMILION, "-.", 1.6, (-0.06, -0.10), "center"),
    ]
    short_names = {
        "provmat_verify": "ProvMat-Verify",
        "b1_mp_only": "B1-MP",
        "b1_jarvis_only": "B1-JARVIS",
        "b2_naive_multidb": "B2",
        "b3_numeric_sc": "B3-Num",
        "b3_selfcheck_nli": "B3-NLI",
        "b4_retrieval_semantic": "B4-Emb",
        "b5_hallumat_style": "B5",
    }
    t1_idx = t1.set_index("method")
    avail = set(t1_idx.index) & set(rc["method"].unique())
    methods = [row for row in cand_methods if row[0] in avail]
    fig, ax = plt.subplots(figsize=(8.6, 5.4), constrained_layout=True)

    max_risk = 0.55
    for m, col, ls, lw, (dx, dy), ha in methods:
        sub = rc[rc["method"] == m].sort_values("coverage")
        if sub.empty:
            continue
        aurc = float(t1_idx.loc[m, "aurc"])
        ax.plot(sub["coverage"], sub["risk"], color=col, linestyle=ls, linewidth=lw,
                label=f"{METHOD_LABELS.get(m, m)} (AURC={aurc:.3f})")
        op_cov = float(t1_idx.loc[m, "coverage"])
        op_risk = float(t1_idx.loc[m, "risk"])
        max_risk = max(max_risk, float(sub["risk"].max()), op_risk)
        ms = 90 if m == "provmat_verify" else 55
        ax.scatter([op_cov], [op_risk], color=col, s=ms, edgecolors="#FFFFFF", linewidths=1.1, zorder=5)
        tx = min(max(op_cov + dx, 0.08), 0.96)
        ty = min(max(op_risk + dy, 0.02), max_risk + 0.08)
        ax.annotate(
            f"{short_names[m]}\n({op_cov:.2f}, {op_risk:.2f})",
            xy=(op_cov, op_risk),
            xytext=(tx, ty),
            ha=ha,
            fontsize=8.0,
            fontweight="bold" if m == "provmat_verify" else "normal",
            color=col,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="none", alpha=0.85),
            arrowprops={"arrowstyle": "-", "color": col, "lw": 0.9, "alpha": 0.8},
            zorder=6,
        )

    n_eval = int(t1["n_evaluated"].iloc[0]) if "n_evaluated" in t1.columns else int(t1["n_total"].iloc[0])
    ax.set_xlim(0.0, 1.05)
    ax.set_ylim(-0.02, max(0.88, max_risk + 0.12))
    ax.set_xlabel("Coverage (Fraction of Claims Verified/Contradicted)")
    ax.set_ylabel("Risk (1 − Selective Accuracy, lower is better)")
    ax.set_title(f"Risk–Coverage Curves with Actual Method Operating Points (n={n_eval:,})", pad=48)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=7.8)
    _save_both(fig, out_dir, "fig5_risk_coverage_curves")


def _build_fig6_per_model(by_model: pd.DataFrame, out_dir: Path) -> None:
    model_order = [
        ("nvidia/nemotron-3.5-lightning-30b-a3b", "Nemotron-3.5\n(30B-A3B)"),
        ("poolside/laguna-xs-2.1", "Poolside\nLaguna-xs-2.1"),
        ("gemma-4-26b-a4b-it", "Gemma-4\n(26B-A4B)"),
    ]
    comp_methods = [
        ("provmat_verify", "ProvMat-Verify", NAVY),
        ("b1_mp_only", "B1: MP-only", SKY),
        ("b2_naive_multidb", "B2: Naive Multi-DB", ORANGE),
    ]
    metrics = [
        ("far", "far_ci_low", "far_ci_high", "(a) False-Accusation Rate (FAR %)", 44.0),
        ("precision_contradicted", "precision_contradicted_ci_low", "precision_contradicted_ci_high", "(b) Precision (Contradicted %)", 114.0),
        ("coverage", "coverage_ci_low", "coverage_ci_high", "(c) Decision Coverage (%)", 112.0),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), constrained_layout=True)
    x = np.arange(len(model_order))
    width = 0.25

    for ax, (col_name, lo_col, hi_col, title, ymax) in zip(axes, metrics):
        for idx, (m_id, m_lbl, color) in enumerate(comp_methods):
            vals, elo, ehi = [], [], []
            for mod_key, _ in model_order:
                row = by_model[(by_model["model"] == mod_key) & (by_model["method"] == m_id)].iloc[0]
                v = float(row[col_name]) * 100.0
                vals.append(v)
                elo.append(max(0.0, v - float(row[lo_col]) * 100.0))
                ehi.append(max(0.0, float(row[hi_col]) * 100.0 - v))
            xpos = x + (idx - 1) * width
            ax.bar(xpos, vals, width=width, color=color, yerr=[elo, ehi],
                   edgecolor="#1E293B", linewidth=0.6, error_kw={"elinewidth": 1.1, "capsize": 2.5},
                   label=m_lbl)
            for xp, v, eh in zip(xpos, vals, ehi):
                ax.text(xp, v + eh + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8,
                        fontweight="bold" if m_id == "provmat_verify" else "normal", color=color)

        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in model_order], fontsize=9.2)
        ax.set_ylim(0, ymax)
        ax.set_title(title)
        ax.set_ylabel("Percentage (%)")
        if col_name == "far":
            ax.legend(frameon=False, loc="upper right", fontsize=8.4)

    fig.suptitle("Cross-Model Generalization Across Three Independent LLM Families (386 Claims Each)", fontweight="bold", color=NAVY)
    _save_both(fig, out_dir, "fig6_per_model_generalization")


def _build_fig7_reason_codes(readable_df: pd.DataFrame, out_dir: Path) -> None:
    codes = [
        "CONSENSUS_CONTRADICTED",
        "CONSENSUS_SUPPORTED",
        "SPREAD_ABSTAIN",
        "DB_MISS",
        "POLYMORPH_CONFLICT",
        "OUT_OF_SCOPE",
        "PROVENANCE_INCOMPATIBLE",
        "EXTRACTION_FAILED",
    ]
    pretty = {
        "CONSENSUS_CONTRADICTED": "Consensus Contradicted",
        "CONSENSUS_SUPPORTED": "Consensus Supported",
        "SPREAD_ABSTAIN": "Spread / Semilocal Abstain",
        "DB_MISS": "Database Missing (DB_MISS)",
        "POLYMORPH_CONFLICT": "Polymorph Conflict",
        "OUT_OF_SCOPE": "Out of Scope",
        "PROVENANCE_INCOMPATIBLE": "Provenance Incompatible",
        "EXTRACTION_FAILED": "Extraction Failed",
    }
    fe_all = int((readable_df["property"] == "formation_energy").sum()) or 1
    bg_all = int((readable_df["property"] == "band_gap").sum()) or 1
    active_codes = [c for c in codes if int((readable_df["reason_code"] == c).sum()) > 0 or c != "EXTRACTION_FAILED"]
    fe = [int(((readable_df["property"] == "formation_energy") & (readable_df["reason_code"] == c)).sum()) for c in active_codes]
    bg = [int(((readable_df["property"] == "band_gap") & (readable_df["reason_code"] == c)).sum()) for c in active_codes]

    y = np.arange(len(active_codes))[::-1]
    fig, ax = plt.subplots(figsize=(9.0, 4.7), constrained_layout=True)
    ax.barh(y + 0.18, fe, height=0.34, color=NAVY, label=f"Formation Energy (n={fe_all})", edgecolor="#1E293B", linewidth=0.6)
    ax.barh(y - 0.18, bg, height=0.34, color=ORANGE, label=f"Band Gap (n={bg_all})", edgecolor="#1E293B", linewidth=0.6)

    for yi, f_cnt, b_cnt in zip(y, fe, bg):
        ax.text(f_cnt + 4, yi + 0.18, f"{f_cnt} ({100*f_cnt/fe_all:.1f}%)", va="center", ha="left", fontsize=8.6, color=NAVY, fontweight="bold")
        ax.text(b_cnt + 4, yi - 0.18, f"{b_cnt} ({100*b_cnt/bg_all:.1f}%)", va="center", ha="left", fontsize=8.6, color="#92400E", fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels([pretty.get(c, c) for c in active_codes], fontsize=9.5)
    ax.set_xlim(0, max(fe + bg + [300]) * 1.18)
    ax.set_xlabel(f"Number of Items Queried ({fe_all} FE / {bg_all} BG)")
    ax.set_title(f"ProvMat-Verify Decision Reason Breakdown Across All {len(readable_df):,} Queried Items")
    ax.legend(frameon=False, loc="lower right")
    _save_both(fig, out_dir, "fig7_reason_code_breakdown")


def _build_fig8_ablations(t1: pd.DataFrame, t9: pd.DataFrame, out_dir: Path) -> None:
    cand_order = [
        "provmat_verify",
        "a1_metadata_gate_only",
        "a1_no_provenance",
        "a1b_functional_guard",
        "a2_phase_agnostic",
        "a2b_phase_agnostic_no_hull",
        "a3_fixed_tol",
        "a4_binary_forced",
        "a5_one_db_mp",
    ]
    avail = set(t1["method"])
    abl_order = [m for m in cand_order if m in avail]
    sub = t1.set_index("method").loc[abl_order].reset_index()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), constrained_layout=True)

    # Panel (a): FAR with 95% CIs vs Coverage
    x = np.arange(len(sub))
    w = 0.36
    far_v = sub["far"].to_numpy() * 100.0
    far_lo = (sub["far"] - sub["far_ci_low"]).to_numpy() * 100.0
    far_hi = (sub["far_ci_high"] - sub["far"]).to_numpy() * 100.0
    cov_v = sub["coverage"].to_numpy() * 100.0

    ax1.bar(x - w / 2, far_v, width=w, yerr=[far_lo, far_hi], color=VERMILION, edgecolor="#1E293B", linewidth=0.6,
            error_kw={"elinewidth": 1.1, "capsize": 2.5}, label="FAR (%) ↓")
    ax1.bar(x + w / 2, cov_v, width=w, color=BLUE, edgecolor="#1E293B", linewidth=0.6, alpha=0.85, label="Coverage (%)")
    for xi, fv, eh, cv in zip(x, far_v, far_hi, cov_v):
        ax1.text(xi - w / 2, fv + eh + 1.5, f"{fv:.1f}", ha="center", va="bottom", fontsize=8.0, color=VERMILION, fontweight="bold")
        ax1.text(xi + w / 2, cv + 1.5, f"{cv:.1f}", ha="center", va="bottom", fontsize=8.0, color=BLUE)

    n_eval_abl = int(sub["n_evaluated"].iloc[0]) if "n_evaluated" in sub.columns else int(sub["n_total"].iloc[0])
    ax1.set_xticks(x)
    ax1.set_xticklabels([METHOD_LABELS[m].replace(" (Ours)", "") for m in abl_order], rotation=22, ha="right", fontsize=8.8)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title(f"(a) Ablation Study: FAR vs. Coverage (n={n_eval_abl:,})")
    ax1.legend(frameon=False, loc="upper left", ncol=2)

    # Panel (b): Formation Energy vs Band Gap (from table9_by_property.csv)
    pv_fe = t9[(t9["property"] == "formation_energy") & (t9["method"] == "provmat_verify")].iloc[0]
    pv_bg = t9[(t9["property"] == "band_gap") & (t9["method"] == "provmat_verify")].iloc[0]
    b2_fe = t9[(t9["property"] == "formation_energy") & (t9["method"] == "b2_naive_multidb")].iloc[0]
    b2_bg = t9[(t9["property"] == "band_gap") & (t9["method"] == "b2_naive_multidb")].iloc[0]

    cats = ["FAR ↓", "Recall ↑", "Precision ↑", "Coverage", "Sel. Acc. ↑"]
    fe_vals = [pv_fe["far"] * 100, pv_fe["recall"] * 100, pv_fe["precision_contradicted"] * 100, pv_fe["coverage"] * 100, pv_fe["selective_accuracy"] * 100]
    bg_vals = [pv_bg["far"] * 100, pv_bg["recall"] * 100, pv_bg["precision_contradicted"] * 100, pv_bg["coverage"] * 100, pv_bg["selective_accuracy"] * 100]

    n_fe_ev = int(pv_fe["n_claims"])
    n_bg_ev = int(pv_bg["n_claims"])
    xp = np.arange(len(cats))
    ax2.bar(xp - w / 2, fe_vals, width=w, color=NAVY, edgecolor="#1E293B", linewidth=0.6, label=f"Formation Energy (n={n_fe_ev:,})")
    ax2.bar(xp + w / 2, bg_vals, width=w, color=GREEN, edgecolor="#1E293B", linewidth=0.6, label=f"Band Gap (n={n_bg_ev:,})")
    for xi, fv, bv in zip(xp, fe_vals, bg_vals):
        ax2.text(xi - w / 2, fv + 1.5, f"{fv:.1f}", ha="center", va="bottom", fontsize=8.0, color=NAVY, fontweight="bold")
        ax2.text(xi + w / 2, bv + 1.5, f"{bv:.1f}", ha="center", va="bottom", fontsize=8.0, color=GREEN, fontweight="bold")

    ax2.text(
        0.015, 0.48,
        f"B2 Naive FAR:\nFE: {b2_fe['far']*100:.1f}% vs {pv_fe['far']*100:.1f}%\nBG: {b2_bg['far']*100:.1f}% vs {pv_bg['far']*100:.1f}%",
        transform=ax2.transAxes, ha="left", va="center", fontsize=7.9, color="#334155",
        bbox=dict(boxstyle="round,pad=0.28", fc="#F8FAFC", ec="#CBD5E1"),
    )
    ax2.set_xticks(xp)
    ax2.set_xticklabels(cats, fontsize=9.0)
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_title("(b) Property-Split Performance (Table 9)")
    ax2.legend(frameon=False, loc="upper left", fontsize=8.5)

    _save_both(fig, out_dir, "fig8_ablations_a1_to_a5")


def _build_fig9_controlled(controlled: dict[str, Any], out_dir: Path) -> None:
    main = controlled["main"]
    ood = controlled["masked_ood_gate_test"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.3), constrained_layout=True)

    # Panel (a): Graded perturbation recall
    mags = ["0.1", "0.25", "0.5", "1"]
    x_mag = [0.1, 0.25, 0.5, 1.0]
    line_methods = [
        ("provmat_verify", NAVY, "o", "-", 2.5),
        ("mp_pbe_fixed", BLUE, "s", "--", 1.8),
        ("jarvis_only", GREEN, "^", "-.", 1.8),
        ("naive_multidb", ORANGE, "D", ":", 1.9),
        ("ablation_binary_forced", VERMILION, "x", "--", 1.6),
    ]
    for m, col, mk, ls, lw in line_methods:
        yvals = [float(main[m]["recall_by_perturbation"][k]) * 100.0 for k in mags]
        ax1.plot(x_mag, yvals, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=6, label=METHOD_LABELS[m])
    ax1.set_xscale("log")
    ax1.set_xticks(x_mag)
    ax1.set_xticklabels(["0.10", "0.25", "0.50", "1.00"])
    ax1.set_ylim(0, 105)
    ax1.set_xlabel("Numeric Perturbation Magnitude |Δ| (eV or eV/atom)")
    ax1.set_ylabel("Recall (%)")
    ax1.set_title("(a) Controlled Numeric Error Sensitivity (n=9,387)")
    ax1.legend(frameon=False, loc="upper left", fontsize=8.3)

    # Panel (b): Structural perturbations + Masked-OOD gate abstention
    cats = ["Unit Error", "Formula Sub.", "Property Swap", "SG Invariant", "Masked-OOD\nAbstention"]
    bar_methods = [
        ("provmat_verify", NAVY),
        ("mp_pbe_fixed", SKY),
        ("jarvis_only", GREEN),
        ("naive_multidb", ORANGE),
    ]
    x = np.arange(len(cats))
    w = 0.20
    for idx, (m, col) in enumerate(bar_methods):
        rt = main[m]["recall_by_perturbation_type"]
        vals = [
            float(rt["unit"]) * 100.0,
            float(rt["formula"]) * 100.0,
            float(rt["property"]) * 100.0,
            float(rt["sg_invariant"]) * 100.0,
            float(ood[m]["unverifiable_rate"]) * 100.0,
        ]
        xpos = x + (idx - 1.5) * w
        ax2.bar(xpos, vals, width=w, color=col, edgecolor="#1E293B", linewidth=0.5, label=METHOD_LABELS[m])
        if m == "provmat_verify":
            for xp, v in zip(xpos, vals):
                ax2.text(xp, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=NAVY)

    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=8.8)
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Detection / Safe Abstention Rate (%)")
    ax2.set_title("(b) Structural Errors & Masked-OOD Gate (n=1,043)")
    ax2.legend(frameon=False, loc="upper left", fontsize=8.2, ncol=2)

    _save_both(fig, out_dir, "fig9_controlled_perturbations")


def _build_fig10_robustness(
    a6: dict[str, Any],
    frozen: dict[str, Any],
    t4: pd.DataFrame,
    out_dir: Path,
) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.6, 4.1), constrained_layout=True)

    # Panel (a): A6 Split leakage
    labels = ["Random Split", "Chemsys Group Split"]
    leak_pct = [
        float(a6["random_split"]["leaked_chemsys_frac_of_test"]) * 100.0,
        float(a6["chemsys_group_split"]["leaked_chemsys_frac_of_test"]) * 100.0,
    ]
    bars = ax1.bar(labels, leak_pct, width=0.5, color=[VERMILION, GREEN], edgecolor="#1E293B", linewidth=0.7)
    ax1.text(0, leak_pct[0] + 1.2, f"{leak_pct[0]:.1f}%\n({a6['random_split']['leaked_chemsys_count']} sys)", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=VERMILION)
    ax1.text(1, 1.2, "0.0%\n(Zero leakage)", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=GREEN)
    ax1.set_ylim(0, 40)
    ax1.set_ylabel("Test Chemsys Leaked to Dev (%)")
    ax1.set_title("(a) A6 Chemical-System Leakage")

    # Panel (b): Dev multiplier sweep
    sweep = pd.DataFrame(frozen["sweep"])
    mults = sweep["multiplier"].to_numpy()
    ax2.plot(mults, sweep["dev_far"] * 100.0, marker="o", color=VERMILION, linewidth=2.0, label="Dev FAR (%) ↓")
    ax2.plot(mults, sweep["dev_coverage"] * 100.0, marker="s", color=NAVY, linewidth=2.0, label="Dev Coverage (%) ↑")
    ax2.axhline(float(frozen["target_far"]) * 100.0, color=VERMILION, linestyle="--", linewidth=1.2, alpha=0.75, label="Target FAR (10%)")
    ax2.axhline(float(frozen["min_dev_coverage"]) * 100.0, color=BLUE, linestyle=":", linewidth=1.2, alpha=0.8, label="Min Cov. (30%)")
    chosen = float(frozen["chosen_multiplier"])
    ax2.axvline(chosen, color=GREEN, linestyle="-.", linewidth=2.0)
    dev_n = int(frozen.get("dev_n_claims", len(sweep)))
    max_y2 = max(68.0, float(sweep["dev_coverage"].max() * 100.0) + 18.0, float(sweep["dev_far"].max() * 100.0) + 18.0)
    ax2.text(chosen + 0.10, 39.5, f"Frozen m*={chosen:.2f}\n(FAR={frozen['dev_far_achieved']*100:.1f}%,\nCov={frozen['dev_coverage_achieved']*100:.0f}%)",
             va="center", color=GREEN, fontweight="bold", fontsize=8.5, bbox=dict(boxstyle="round,pad=0.25", fc="#F0FDF4", ec=GREEN))
    ax2.set_xlabel("Decision Multiplier (m)")
    ax2.set_ylabel("Dev Percentage (%)")
    ax2.set_ylim(0, max_y2)
    ax2.set_title(f"(b) Dev Freeze Sweep (n={dev_n})")
    ax2.legend(
        frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.95,
        loc="upper right", fontsize=7.8,
    )

    # Panel (c): Label tolerance sensitivity
    cand_sens = [
        ("provmat_verify", NAVY, "o", "-", 2.4),
        ("b1_mp_only", BLUE, "s", "--", 1.7),
        ("b1_jarvis_only", GREEN, "^", "-.", 1.7),
        ("b2_naive_multidb", ORANGE, "D", ":", 1.8),
        ("b3_numeric_sc", PURPLE, "v", "--", 1.5),
        ("b3_selfcheck_nli", "#8C564B", "X", "-", 1.5),
        ("b5_hallumat_style", VERMILION, "P", "-.", 1.5),
    ]
    avail_sens = set(t4["method"])
    sens_methods = [row for row in cand_sens if row[0] in avail_sens]
    t4_mults = sorted(t4["label_tol_multiplier"].unique())
    max_far_s = 96.0
    for m, col, mk, ls, lw in sens_methods:
        sub = t4[t4["method"] == m].sort_values("label_tol_multiplier")
        max_far_s = max(max_far_s, float(sub["far"].max() * 100.0) + 24.0)
        ax3.plot(sub["label_tol_multiplier"], sub["far"] * 100.0, color=col, marker=mk, linestyle=ls, linewidth=lw, label=METHOD_LABELS.get(m, m))
    ax3.set_xticks(t4_mults)
    ax3.set_xticklabels([f"{x:.1f}×" for x in t4_mults])
    ax3.set_xlabel("Experimental Label Tolerance Scale")
    ax3.set_ylabel("FAR (%)")
    ax3.set_ylim(0, max_far_s)
    ax3.set_title("(c) Label Sensitivity (0.5×, 1×, 2×)")
    ax3.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.95, loc="upper left", ncol=2, fontsize=6.8)

    _save_both(fig, out_dir, "fig10_leakage_and_robustness")


def _draw_crystal_on_ax(ax: Any, struct: Structure, show_legend: bool = False) -> None:
    """Render clean 3D conventional unit cell on an existing Axes3D instance."""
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
    corners = np.array(
        [[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=float
    ) @ mat
    edge_idx = [
        (0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3),
        (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7),
    ]
    for i, j in edge_idx:
        ax.plot(
            [corners[i, 0], corners[j, 0]],
            [corners[i, 1], corners[j, 1]],
            [corners[i, 2], corners[j, 2]],
            color="#475569", linewidth=1.1, alpha=0.85,
        )

    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            if species_list[i] != species_list[j]:
                d = float(np.linalg.norm(pts[i] - pts[j]))
                if 1.5 <= d <= 2.65:
                    ax.plot(
                        [pts[i, 0], pts[j, 0]],
                        [pts[i, 1], pts[j, 1]],
                        [pts[i, 2], pts[j, 2]],
                        color="#94A3B8", linewidth=1.7, alpha=0.85, zorder=1,
                    )

    style_map = {
        "Ga": {"color": GREEN, "size": 240, "label": "Ga"},
        "P": {"color": ORANGE, "size": 150, "label": "P"},
    }
    for el in ("Ga", "P"):
        mask = np.array([s == el for s in species_list])
        if mask.any():
            st = style_map[el]
            ax.scatter(
                pts[mask, 0], pts[mask, 1], pts[mask, 2],
                c=st["color"], s=st["size"], edgecolors="#0F172A", linewidths=1.0,
                depthshade=False, label=st["label"], zorder=3,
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
    ax.set_axis_off()
    if show_legend:
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=2, frameon=False, fontsize=8.5)


def _draw_numberline_on_ax(ax: Any, meta: dict[str, Any], show_title: bool = True) -> None:
    s1 = meta["shape1"]
    s2 = meta["shape2"]
    claims = meta["example_claims"]

    y1, y2 = 1.25, 0.48
    ax.barh(y1, s1["env_high"] - s1["env_low"], left=s1["env_low"], height=0.28,
            color="#BFDBFE", edgecolor=BLUE, linewidth=1.6, zorder=2)
    ax.barh(y2, s2["env_high"] - s2["env_low"], left=s2["env_low"], height=0.28,
            color="#DBEAFE", edgecolor=NAVY, linewidth=1.6, zorder=2)

    # DB point markers inside bars (labeled once for clean legend)
    ax.scatter([s1["mp_bandgap_pbe"]], [y1], c=NAVY, s=55, zorder=4, edgecolors="white", linewidths=0.8, label="MP PBE")
    ax.scatter([s1["jarvis_bandgap_optb88"]], [y1], c=SKY, s=55, zorder=4, edgecolors="white", linewidths=0.8, label="JARVIS OptB88")
    ax.scatter([s2["mp_bandgap_pbe"], s2["jarvis_bandgap_optb88"]], [y2, y2],
               c=[NAVY, SKY], s=55, zorder=4, edgecolors="white", linewidths=0.8)

    examples = [
        (claims["contradicted"]["value_ev"], VERMILION, "0.50 eV: Hallucination\n(Outside both)", (0.50, 1.72)),
        (claims["polymorph_conflict"]["value_ev"], ORANGE, "1.10 eV: Shape Ambiguity\n(Fits Shape 2 only)", (1.03, 1.72)),
        (claims["supported"]["value_ev"], GREEN, "1.45 eV: Verified\n(Inside both)", (1.60, 1.72)),
    ]
    for xval, col, label, (xtext, ytext) in examples:
        ax.axvline(xval, color=col, linestyle="--", linewidth=1.5, alpha=0.85, zorder=3)
        ax.scatter([xval, xval], [y1, y2], c=col, s=70, marker="D", edgecolors="#0F172A", linewidths=0.8, zorder=5)
        ax.annotate(
            label,
            xy=(xval, y1 + 0.16),
            xytext=(xtext, ytext),
            ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=col,
            bbox=dict(boxstyle="round,pad=0.25", fc="#FFFFFF", ec=col, lw=1.0, alpha=0.98),
            arrowprops={"arrowstyle": "->", "color": col, "lw": 1.0, "shrinkA": 2, "shrinkB": 2},
            zorder=6,
        )

    ax.set_xlim(0.28, 2.04)
    ax.set_ylim(-0.08, 2.44)
    ax.set_yticks([y2, y1])
    ax.set_yticklabels([
        f"Shape 2: {s2['name']}\n[{s2['env_low']:.2f}, {s2['env_high']:.2f}] eV",
        f"Shape 1: {s1['name']}\n[{s1['env_low']:.2f}, {s1['env_high']:.2f}] eV",
    ], fontsize=8.8, fontweight="bold", color=NAVY)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Band Gap Claim Value (eV)", fontweight="bold", color=NAVY, fontsize=9.5)
    ax.legend(
        loc="lower right", bbox_to_anchor=(0.99, 0.02), ncol=2, frameon=True,
        facecolor="white", edgecolor="#CBD5E1", framealpha=0.95, fontsize=8.0,
        handletextpad=0.35, columnspacing=0.9,
    )
    if show_title:
        ax.set_title("GaP Separate Polymorph Safe Envelopes (±0.28 eV Calibrated Tolerance)", pad=10, color=NAVY)


def _build_fig1_diagram_image(out_dir: Path) -> None:
    """Render VERTICAL top-to-bottom quantitative ProvMat-Verify architecture PNG/PDF."""
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(12.8, 15.2), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 134)
    ax.axis("off")

    def _draw_card(x: float, y: float, w: float, h: float, title: str, lines: list[str],
                   fc: str, ec: str, tc: str = "#0F172A", title_sz: float = 9.6, body_sz: float = 7.9,
                   align: str = "left", ls: str = "-") -> None:
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=0.8",
                               facecolor=fc, edgecolor=ec, linewidth=1.6, linestyle=ls, zorder=2)
        ax.add_patch(patch)
        if align == "center":
            ax.text(x + w / 2, y + h - 1.3, title, ha="center", va="top",
                    fontsize=title_sz, fontweight="bold", color=tc, zorder=3)
            ax.text(x + w / 2, y + h - 3.6, "\n".join(lines), ha="center", va="top",
                    fontsize=body_sz, color="#1E293B", linespacing=1.35, zorder=3)
        else:
            ax.text(x + 1.3, y + h - 1.3, title, ha="left", va="top",
                    fontsize=title_sz, fontweight="bold", color=tc, zorder=3)
            ax.text(x + 1.3, y + h - 3.6, "\n".join(lines), ha="left", va="top",
                    fontsize=body_sz, color="#1E293B", linespacing=1.35, zorder=3)

    def _arrow(x1: float, y1: float, x2: float, y2: float, lbl: str = "", col: str = "#334155",
               dx_lbl: float = 1.6, dy_lbl: float = 0.0, ls: str = "-") -> None:
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops={"arrowstyle": "-|>,head_width=0.45,head_length=0.7", "color": col, "lw": 1.6, "linestyle": ls},
            zorder=4,
        )
        if lbl:
            ax.text((x1 + x2) / 2 + dx_lbl, (y1 + y2) / 2 + dy_lbl, lbl, ha="center", va="center",
                    fontsize=7.5, fontweight="bold", color=col,
                    bbox=dict(boxstyle="round,pad=0.15", fc="#FFFFFF", ec="none", alpha=0.92), zorder=5)

    # Header
    hdr = FancyBboxPatch((1.5, 126.2), 97.0, 6.4, boxstyle="round,pad=0.25,rounding_size=0.7",
                         facecolor=NAVY, edgecolor="#0F172A", linewidth=1.5, zorder=2)
    ax.add_patch(hdr)
    ax.text(50.0, 130.5, "ProvMat-Verify: Quantitative Polymorph-Aware Verification Pipeline",
            ha="center", va="center", fontsize=12.6, fontweight="bold", color="#FFFFFF")
    ax.text(50.0, 127.8, "Vertical gate-ordered workflow evaluated on 1,158 held-out LLM claims (288 chemsys) and 9,387 controlled + 1,043 OOD claims",
            ha="center", va="center", fontsize=8.5, color="#E2E8F0")

    # Main vertical spine: x=2..63 (w=61), Side exits: x=69..98 (w=29)
    _draw_card(2.0, 115.0, 61.0, 8.8, "Input: Raw LLM Answer (3 Models × 386 Balanced Materials)", [
        "Nemotron-3.5 (30B), Poolside Laguna-xs-2.1, Gemma-4 (26B)  |  193 ΔH_f + 193 E_g each",
        "Ex.: \"ΔH_f(Ti₂O₄) = −1888 kJ/mol per f.u.\" or LaTeX \"$\\text{Hf}_5\\text{Sn}_3$ is $-0.145\\text{ eV/atom}$\"",
    ], fc="#F8FAFC", ec="#475569")

    _draw_card(2.0, 100.8, 61.0, 11.4, "Stage 1: Parsing, Formula Ordering & Unit Conversion", [
        "• Strip <think>, <thought>, <channel|>; fix U+2212 (−), subscripts (₂→2), & LaTeX (\\text{...})",
        "• Composition.reduced_formula (electronegativity-ordered, N_atoms = 6 for Ti₂O₄)",
        "• −1888 kJ/mol ÷ (96.485 × 6) = −3.261 eV/atom   |   Yield: 1,158 / 1,158 (100% extracted)",
    ], fc="#EFF6FF", ec="#1D4ED8", tc="#1E3A8A")

    _draw_card(2.0, 88.8, 61.0, 9.2, "Gate 1: Physical Invariant Bounds Check", [
        "Checks E_g ∈ [0, 20] eV, elemental |ΔH_f| ≤ 0.02 eV/atom, bulk ΔH_f ∈ [−10, 5] eV/atom,",
        "and crystal space-group equivalence against claimed polymorph phase.",
    ], fc="#E0E7FF", ec="#4338CA", tc="#1E1B4B")
    _draw_card(69.0, 88.8, 29.0, 9.2, "Hallucination (Contradicted)", [
        "Reason: HARD_INVARIANT",
        "100% recall on SG-mismatch errors",
    ], fc="#FEE2E2", ec="#B91C1C", tc="#7F1D1D", align="center")

    _draw_card(2.0, 75.8, 61.0, 10.2, "Gates 2 & 3: Ambient-Bulk Scope & Unit-Basis Check", [
        "• Gate 2 (Scope): Blocks HP/HT, 2D layers, surfaces, doped/fractional alloys (585 excl.)",
        "• Gate 3 (Unit Basis): Requires /atom or /f.u. for ΔH_f (bare eV never silently guessed)",
    ], fc="#E0E7FF", ec="#4338CA", tc="#1E1B4B")
    _draw_card(69.0, 75.8, 29.0, 10.2, "Unverifiable (Play It Safe)", [
        "OUT_OF_SCOPE / AMBIGUOUS_UNIT",
        "100% safe abstention on 1,043 OOD",
    ], fc="#FEF3C7", ec="#B45309", tc="#78350F", align="center")

    _draw_card(2.0, 59.5, 61.0, 13.5, "Stage 2 & Gate 4: Dual-DB Lookup & 3D Alignment", [
        "• MP 2026.09.28 (7,820) + JARVIS dft_3d (6,465), test-disjoint (2,125 calib chemsys, 0% leak)",
        "• 3D StructureMatcher (9,532 pairs): 3,561 exact | 1,192 equiv | 9,749 diff | 528 unres.",
        "• Keeps accessible shapes: min(E_hull) ≤ 0.10 eV/atom (or exact pinned SG/polymorph)",
    ], fc="#EFF6FF", ec="#1D4ED8", tc="#1E3A8A")
    _draw_card(69.0, 61.3, 29.0, 9.8, "Unverifiable (Missing Data)", [
        "DB_MISS: n = 193 / 1,158 (16.7%)",
        "No matching accessible 3D record",
    ], fc="#FEF3C7", ec="#B45309", tc="#78350F", align="center")

    _draw_card(2.0, 41.0, 61.0, 15.6, "Stage 3 & Gate 5: Provenance & Disjoint Envelopes", [
        "• Rejects unresolved match (STRUCT_UNRESOLVED) & low/unknown provenance",
        "• Test-disjoint envelopes × dev multiplier m* = 0.75 (dev FAR = 5.7%, Cov = 51%):",
        "   – ΔH_f: q90 = 0.2484 × 0.75 = ±0.186 eV/at (n=3,730, spread τ_FE = 0.25 eV/at)",
        "   – E_g:  q80 = 0.3758 × 0.75 = ±0.282 eV (n=1,028 non-metals, 2,702 metals excl.)",
        "• Semilocal E_g lower-bound & false-metal guard stop false DFT gap-error blame",
    ], fc="#EFF6FF", ec="#1D4ED8", tc="#1E3A8A")
    _draw_card(69.0, 43.8, 29.0, 10.0, "No Interval Merging", [
        "Shapes kept strictly separate:",
        "GaP ZB [1.20, 1.87] vs WZ [0.98, 1.58] eV",
    ], fc="#F8FAFC", ec="#64748B", tc="#334155", align="center", ls="--")

    # Stage 4 / Gate 6 banner
    _draw_card(2.0, 31.2, 96.0, 6.8, "Stage 4 & Gate 6: Universal Multi-Polymorph Consensus Aggregation", [
        "Evaluates every accessible 3D shape independently without merging bounds and combines into one conservative three-state verdict.",
    ], fc="#E0E7FF", ec="#4338CA", tc="#1E1B4B", align="center")

    # 3 Verdict Cards
    _draw_card(2.0, 17.5, 30.0, 10.6, "Verified (Supported)", [
        "All realistic 3D shapes agree",
        "n = 301 / 1,158 (26.0%)",
        "(FE: 167  |  BG: 134)",
    ], fc="#DCFCE7", ec="#15803D", tc="#14532D", align="center")

    _draw_card(35.0, 17.5, 30.0, 10.6, "Unverifiable (Abstain)", [
        "Spread, gap guard, or conflict",
        "SPREAD_ABSTAIN = 256 (22.1%)",
        "POLYMORPH_CONFLICT = 25 (2.2%)",
    ], fc="#FEF3C7", ec="#B45309", tc="#78350F", align="center")

    _draw_card(68.0, 17.5, 30.0, 10.6, "Hallucination (Contradicted)", [
        "Every measured shape rejects",
        "n = 382 / 1,158 (33.0%)",
        "Precision = 97.12% [95.1–98.8%]",
    ], fc="#FEE2E2", ec="#B91C1C", tc="#7F1D1D", align="center")

    # Bottom Audit & Summary Banner
    foot = FancyBboxPatch((2.0, 1.5), 96.0, 12.2, boxstyle="round,pad=0.3,rounding_size=0.7",
                          facecolor=NAVY, edgecolor="#0F172A", linewidth=1.5, zorder=2)
    ax.add_patch(foot)
    ax.text(3.8, 11.4, "Audit Proof Log (evidence_report.jsonl) & Empirical Benchmark (n = 1,158 Claims, 288 Chemsys)",
            ha="left", va="center", fontsize=9.8, fontweight="bold", color="#FFFFFF")
    ax.text(3.8, 8.2,
            "• Audit Record: claim_id, formula, MP & JARVIS IDs, struct_match_class, provenance_compat, per-shape intervals, & reason_code.",
            ha="left", va="center", fontsize=8.0, color="#E2E8F0")
    ax.text(3.8, 5.4,
            "• Headline Comparison: ProvMat-Verify FAR = 2.96% [1.25–4.97%] vs. MP-only 24.19% (8.2× lower) | JARVIS 22.31% | Naive 18.82%.",
            ha="left", va="center", fontsize=8.0, color="#E2E8F0", fontweight="bold")
    ax.text(3.8, 2.9,
            "• Selective Accuracy = 85.94%  |  Precision (Contradicted) = 97.12%  |  Decision Coverage = 58.98%  |  100% Masked-OOD Abstention.",
            ha="left", va="center", fontsize=8.0, color="#CBD5E1")

    # Vertical center arrows
    _arrow(32.5, 114.6, 32.5, 112.6)
    _arrow(32.5, 100.4, 32.5, 98.4)
    _arrow(32.5, 88.4, 32.5, 86.4, "Pass", dx_lbl=2.6)
    _arrow(32.5, 75.4, 32.5, 73.4, "Pass", dx_lbl=2.6)
    _arrow(32.5, 59.1, 32.5, 57.0, "Found", dx_lbl=3.0)
    _arrow(32.5, 40.6, 32.5, 38.4)

    # Right branch arrows
    _arrow(63.4, 93.4, 68.6, 93.4, "Fail", col="#B91C1C", dx_lbl=0.0, dy_lbl=1.2)
    _arrow(63.4, 80.9, 68.6, 80.9, "Reject", col="#B45309", dx_lbl=0.0, dy_lbl=1.2)
    _arrow(63.4, 66.2, 68.6, 66.2, "Miss", col="#B45309", dx_lbl=0.0, dy_lbl=1.2)
    _arrow(63.4, 48.8, 68.6, 48.8, "", col="#64748B", ls="--")

    # Verdict fan-out arrows -> Audit Log
    _arrow(17.0, 30.8, 17.0, 28.5, "All Agree", col="#15803D", dx_lbl=4.5)
    _arrow(50.0, 30.8, 50.0, 28.5, "Mixed/Guard", col="#B45309", dx_lbl=5.2)
    _arrow(83.0, 30.8, 83.0, 28.5, "All Reject", col="#B91C1C", dx_lbl=4.5)

    _arrow(17.0, 17.1, 17.0, 14.1, col="#334155")
    _arrow(50.0, 17.1, 50.0, 14.1, col="#334155")
    _arrow(83.0, 17.1, 83.0, 14.1, col="#334155")

    _save_both(fig, out_dir, "fig1_pipeline_flowchart")


def _build_fig2_diagram_image(meta: dict[str, Any], structs: dict[str, Structure], out_dir: Path) -> None:
    """Render composite publication Fig 2 using native vector subplots (zero overlapping assets)."""
    from matplotlib.patches import FancyBboxPatch

    s1, s2, u1 = meta["shape1"], meta["shape2"], meta["unstable"]
    claims = meta["example_claims"]

    fig = plt.figure(figsize=(13.5, 10.6), dpi=300)
    bg_ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    bg_ax.set_xlim(0, 100)
    bg_ax.set_ylim(0, 100)
    bg_ax.axis("off")

    # Header
    hdr = FancyBboxPatch((1.5, 92.5), 97.0, 6.2, boxstyle="round,pad=0.25,rounding_size=0.6",
                         facecolor=NAVY, edgecolor="#0F172A", linewidth=1.5)
    bg_ax.add_patch(hdr)
    bg_ax.text(50.0, 96.4, "Why Separate 3D Polymorph Envelopes Prevent False Accusations: Real GaP Case Study",
               ha="center", va="center", fontsize=12.5, fontweight="bold", color="#FFFFFF")
    bg_ax.text(50.0, 93.8, "MP 2026.09.28 + JARVIS-DFT matched by 3D StructureMatcher · Unstable phases (>0.10 eV/atom) dropped · Never merges intervals across shapes",
               ha="center", va="center", fontsize=8.8, color="#E2E8F0")

    # Row 1 cards (y = 55..90)
    c1 = FancyBboxPatch((1.5, 55.0), 30.8, 35.2, boxstyle="round,pad=0.25,rounding_size=0.7",
                        facecolor="#EFF6FF", edgecolor="#1D4ED8", linewidth=1.6)
    bg_ax.add_patch(c1)
    bg_ax.text(16.9, 88.6, f"Shape 1: {s1['name']} GaP (SG {s1['space_group']})", ha="center", va="top",
               fontsize=10.0, fontweight="bold", color="#1E3A8A")
    bg_ax.text(16.9, 85.8, f"Exact 3D Match | E_hull = {s1['e_hull_mp']:.3f} eV/at\nMP PBE: {s1['mp_bandgap_pbe']:.2f} eV | OptB88: {s1['jarvis_bandgap_optb88']:.2f} eV\nSafe: [{s1['env_low']:.2f}, {s1['env_high']:.2f}] eV",
               ha="center", va="top", fontsize=8.2, color="#1E293B", linespacing=1.28)

    c2 = FancyBboxPatch((34.6, 55.0), 30.8, 35.2, boxstyle="round,pad=0.25,rounding_size=0.7",
                        facecolor="#EFF6FF", edgecolor=NAVY, linewidth=1.6)
    bg_ax.add_patch(c2)
    bg_ax.text(50.0, 88.6, f"Shape 2: {s2['name']} GaP (SG {s2['space_group']})", ha="center", va="top",
               fontsize=10.0, fontweight="bold", color=NAVY)
    bg_ax.text(50.0, 85.8, f"Exact 3D Match | E_hull = {s2['e_hull_mp']:.3f} eV/at\nMP PBE: {s2['mp_bandgap_pbe']:.2f} eV | OptB88: {s2['jarvis_bandgap_optb88']:.2f} eV\nSafe: [{s2['env_low']:.2f}, {s2['env_high']:.2f}] eV",
               ha="center", va="top", fontsize=8.2, color="#1E293B", linespacing=1.28)

    c3 = FancyBboxPatch((67.7, 55.0), 30.8, 35.2, boxstyle="round,pad=0.25,rounding_size=0.7",
                        facecolor="#F8FAFC", edgecolor="#94A3B8", linewidth=1.5, linestyle="--")
    bg_ax.add_patch(c3)
    bg_ax.text(83.1, 88.6, "Shape 3: Tetragonal GaP (IGNORED)", ha="center", va="top",
               fontsize=10.0, fontweight="bold", color="#475569")
    bg_ax.text(83.1, 82.8,
               f"ID: {u1['mp_id']} (SG {u1['space_group']}, P4/mmm)\n\n"
               f"Energy above hull: {u1['e_hull_mp']:.3f} eV/atom\n"
               "(Exceeds τ_hull = 0.10 eV/atom cutoff)\n\n"
               "Gate 4 drops unstable high-energy\n"
               "phases so non-physical structures never\n"
               "distort intervals or cause false alerts.\n\n"
               "Across n=1,158 claims, phase & hull\n"
               "gating cuts FAR from 18.8% → 2.96%.",
               ha="center", va="top", fontsize=8.4, color="#334155", linespacing=1.35)

    # Row 2 box: Wide numberline (y = 20..52)
    nl_box = FancyBboxPatch((1.5, 20.0), 97.0, 32.0, boxstyle="round,pad=0.25,rounding_size=0.7",
                            facecolor="#FFFFFF", edgecolor=NAVY, linewidth=1.6)
    bg_ax.add_patch(nl_box)

    # Row 3 verdict cards (y = 2..17)
    verdicts = [
        (1.5, "#DCFCE7", "#15803D", "#14532D", f"Claim {claims['supported']['value_ev']:.2f} eV → Supported",
         f"Inside Shape 1 [{s1['env_low']:.2f}, {s1['env_high']:.2f}] & Shape 2 [{s2['env_low']:.2f}, {s2['env_high']:.2f}] eV.\nUniversal consensus ({claims['supported']['reason_code']})."),
        (34.6, "#FEF3C7", "#B45309", "#78350F", f"Claim {claims['polymorph_conflict']['value_ev']:.2f} eV → Unverifiable",
         f"Rejected by Shape 1 (< {s1['env_low']:.2f} eV), fits Shape 2.\n{claims['polymorph_conflict']['reason_code']} stops false blame!"),
        (67.7, "#FEE2E2", "#B91C1C", "#7F1D1D", f"Claim {claims['contradicted']['value_ev']:.2f} eV → Contradicted",
         f"Below BOTH bounds (< {s2['env_low']:.2f} & < {s1['env_low']:.2f} eV).\n{claims['contradicted']['reason_code']} (97.1% precision)."),
    ]
    for vx, fc, ec, tc, vt, vb in verdicts:
        vb_patch = FancyBboxPatch((vx, 2.0), 30.8, 14.8, boxstyle="round,pad=0.25,rounding_size=0.7",
                                  facecolor=fc, edgecolor=ec, linewidth=1.6)
        bg_ax.add_patch(vb_patch)
        bg_ax.text(vx + 15.4, 14.4, vt, ha="center", va="top", fontsize=9.8, fontweight="bold", color=tc)
        bg_ax.text(vx + 15.4, 8.2, vb, ha="center", va="center", fontsize=8.3, color="#1E293B", linespacing=1.35)

    # Native crisp sub-axes strictly inside each frame!
    ax3d_1 = fig.add_axes([0.04, 0.56, 0.25, 0.22], projection="3d")
    ax3d_1.patch.set_alpha(0.0)
    _draw_crystal_on_ax(ax3d_1, structs["shape1"], show_legend=True)
    ax3d_1.view_init(elev=18, azim=-55)

    ax3d_2 = fig.add_axes([0.37, 0.56, 0.25, 0.22], projection="3d")
    ax3d_2.patch.set_alpha(0.0)
    _draw_crystal_on_ax(ax3d_2, structs["shape2"], show_legend=True)
    ax3d_2.view_init(elev=20, azim=-48)

    ax_nl = fig.add_axes([0.165, 0.245, 0.79, 0.23])
    _draw_numberline_on_ax(ax_nl, meta, show_title=True)

    _save_both(fig, out_dir, "fig2_3d_polymorph_example")


def _package_figures_zip(fig_dir: Path, zip_path: Path) -> list[str]:
    files = sorted(list(fig_dir.glob("*.drawio")) + list(fig_dir.glob("*.png")) + [fig_dir / "fig2_polymorph_metadata.json"])
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in files:
            if not p.exists():
                raise FileNotFoundError(f"Missing expected figure asset: {p}")
            zi = zipfile.ZipInfo(filename=p.name, date_time=(2026, 12, 23, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(zi, p.read_bytes())
    return [p.name for p in files]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate publication figures and bundle zip.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--outputs-dir", default="outputs")
    parser.add_argument("--bundle-name", default="figures_bundle.zip")
    args = parser.parse_args()

    _configure_elsevier_style()
    data_dir = Path(args.data_dir)
    outputs_dir = Path(args.outputs_dir)
    fig_dir = outputs_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    cfg = yaml.safe_load(Path("configs/default.yaml").read_text(encoding="utf-8"))
    envelopes = load_calibrated_envelopes(outputs_dir / "calibrated_envelopes.json")
    frozen = json.loads((outputs_dir / "frozen_params.json").read_text(encoding="utf-8"))
    decision_multiplier = float(frozen["chosen_multiplier"])

    # 1 & 2: Select real GaP polymorphs, render 3D structures + number line + Draw.io XMLs
    meta, structs = _select_fig2_compound(data_dir, envelopes, cfg, decision_multiplier)
    (fig_dir / "fig2_polymorph_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    s1 = meta["shape1"]
    s2 = meta["shape2"]
    _render_crystal_cell(
        structs["shape1"],
        title=f"GaP — {s1['name']} ({s1['symbol']}, SG {s1['space_group']})",
        subtitle=f"{s1['mp_id']} | E_hull = {s1['e_hull_mp']:.3f} eV/atom",
        out_png=fig_dir / "fig2_polymorph_1.png",
        elev=18, azim=-55,
    )
    _render_crystal_cell(
        structs["shape2"],
        title=f"GaP — {s2['name']} ({s2['symbol']}, SG {s2['space_group']})",
        subtitle=f"{s2['mp_id']} | E_hull = {s2['e_hull_mp']:.3f} eV/atom",
        out_png=fig_dir / "fig2_polymorph_2.png",
        elev=20, azim=-48,
    )
    _render_fig2_numberline(meta, fig_dir)

    build_fig1_flowchart_xml(fig_dir / "fig1_pipeline_flowchart.drawio")
    build_fig2_polymorph_xml(
        fig_dir / "fig2_3d_polymorph_example.drawio",
        meta,
        fig_dir / "fig2_polymorph_1.png",
        fig_dir / "fig2_polymorph_2.png",
        fig_dir / "fig2_numberline.png",
    )
    _build_fig1_diagram_image(fig_dir)
    _build_fig2_diagram_image(meta, structs, fig_dir)

    # 3-10: Publication data figures
    t1 = pd.read_csv(outputs_dir / "tables" / "table1_natural_llm_metrics.csv")
    rc = pd.read_csv(outputs_dir / "risk_coverage_curves.csv")
    by_model = pd.read_csv(outputs_dir / "llm_eval_metrics_by_model.csv")
    readable = pd.read_csv(outputs_dir / "llm_claims_full_readable.csv")
    t9 = pd.read_csv(outputs_dir / "tables" / "table9_by_property.csv")
    controlled = json.loads((outputs_dir / "controlled_results.json").read_text(encoding="utf-8"))
    a6_path = outputs_dir / "ablation_a6_split_comparison.json"
    if not a6_path.exists():
        a6_path = Path("outputs/ablation_a6_split_comparison.json")
    a6 = json.loads(a6_path.read_text(encoding="utf-8"))
    t4 = pd.read_csv(outputs_dir / "tables" / "table4_label_sensitivity.csv")

    _build_fig3_calibration(data_dir, envelopes, fig_dir)
    _build_fig4_headline_far(t1, fig_dir)
    _build_fig5_risk_coverage(rc, t1, fig_dir)
    _build_fig6_per_model(by_model, fig_dir)
    _build_fig7_reason_codes(readable, fig_dir)
    _build_fig8_ablations(t1, t9, fig_dir)
    _build_fig9_controlled(controlled, fig_dir)
    _build_fig10_robustness(a6, frozen, t4, fig_dir)

    bundled = _package_figures_zip(fig_dir, outputs_dir / args.bundle_name)
    print(f"Generated {len(bundled)} PNG/Draw.io/metadata assets + PDFs in {fig_dir}")
    print(f"Bundled into {outputs_dir / args.bundle_name}:", bundled)


if __name__ == "__main__":
    main()
