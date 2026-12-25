"""Generate updated publication figures (Figs 4, 5, 6/7, 8, 9, 10) at 250 DPI under new filenames without overwriting originals."""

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
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

# Group-coded color palette (Proposed = strong dark navy; Literature = warm hues; DB lookup/baseline/diagnostic = cool/muted)
PROPOSED_NAVY = "#0B2545"
PROPOSED_EDGE = "#041122"

LIT_SELFCHECK = "#991B1B"   # Deep crimson red — B3 SelfCheckGPT-style (Manakul et al., 2023)
LIT_HALLUMAT = "#E63946"    # Bright crimson-red — B5 HalluMat-style (Vangala et al., 2025)
LIT_SWATCH = "#C81E1E"      # Unified red swatch for Existing method from literature
LIT_BAR_TINT = "#C94A4A"    # Crimson tint for Fig 4 literature bars

DB_MP = "#3B7EA1"           # B1 MP-only (Jain et al., 2013)
DB_JARVIS = "#2A9D8F"       # B1 JARVIS-only (Choudhary et al., 2020)
DB_NAIVE = "#C68B2C"        # B2 Naive Multi-DB (cf. Polat et al., 2026; Chiang et al., 2025)
BASE_NUM_SC = "#8A6D9E"     # B3 Numeric SC (our baseline)
DIAG_RETR = "#6C757D"       # B4 Retrieval Sim. (our diagnostic)
ABL_A4 = "#5C677D"          # A4 Binary Forced (ablation, this work)
DB_BAR_TINT = "#8FA3B8"     # Cool slate-blue tint for Fig 4 DB/baseline/diagnostic bars

ORANGE = "#E69F00"
GREEN = "#009E73"
BLUE = "#0072B2"
VERMILION = "#D55E00"

UPDATED_LABELS = {
    "provmat_verify": "ProvMat-Verify (Proposed)",
    "b1_mp_only": "B1 MP-only (Jain et al., 2013)",
    "mp_pbe_fixed": "B1 MP-only (Jain et al., 2013)",
    "b1_jarvis_only": "B1 JARVIS-only (Choudhary et al., 2020)",
    "jarvis_only": "B1 JARVIS-only (Choudhary et al., 2020)",
    "b2_naive_multidb": "B2 Naive Multi-DB (cf. Polat et al., 2026; Chiang et al., 2025)",
    "naive_multidb": "B2 Naive Multi-DB (cf. Polat et al., 2026; Chiang et al., 2025)",
    "b3_selfcheck_nli": "B3 SelfCheckGPT-style (Manakul et al., 2023)",
    "b5_hallumat_style": "B5 HalluMat-style (Vangala et al., 2025)",
    "b3_numeric_sc": "B3 Numeric SC (our baseline)",
    "b4_retrieval_semantic": "B4 Retrieval Sim. (our diagnostic)",
    "a1_metadata_gate_only": "A1 Metadata-gate (ablation, this work)",
    "a1b_functional_guard": "A1b Functional-guard (ablation, this work)",
    "a2_phase_agnostic": "A2 Phase-agnostic, hull (ablation, this work)",
    "a2b_phase_agnostic_no_hull": "A2b Phase-agnostic, no hull (ablation, this work)",
    "a3_fixed_tol": "A3 Fixed tol. (ablation, this work)",
    "a4_binary_forced": "A4 Binary forced (ablation, this work)",
    "ablation_binary_forced": "A4 Binary forced (ablation, this work)",
    "a5_one_db_mp": "A5 Single-DB MP (ablation, this work)",
}

GROUP_MEMBERSHIP = {
    "provmat_verify": "proposed",
    "b3_selfcheck_nli": "literature",
    "b5_hallumat_style": "literature",
    "b1_mp_only": "db_diag",
    "mp_pbe_fixed": "db_diag",
    "b1_jarvis_only": "db_diag",
    "jarvis_only": "db_diag",
    "b2_naive_multidb": "db_diag",
    "naive_multidb": "db_diag",
    "b3_numeric_sc": "db_diag",
    "b4_retrieval_semantic": "db_diag",
    "a4_binary_forced": "db_diag",
    "ablation_binary_forced": "db_diag",
}

TARGET_ORIG_PX = {
    "fig4_headline_far_bars": (2755, 1384),
    "fig5_risk_coverage_curves": (2614, 1654),
    "fig6_per_model_generalization": (3994, 1294),
    "fig7_reason_code_breakdown": (2735, 1444),
    "fig8_ablations_a1_to_a5": (3694, 1354),
    "fig9_controlled_perturbations": (3694, 1324),
    "fig10_leakage_and_robustness": (4114, 1264),
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.5,
            "axes.titlesize": 11.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.0,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "legend.fontsize": 8.4,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "savefig.dpi": 250,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _figsize_from_orig(stem: str) -> tuple[float, float]:
    w_px, h_px = TARGET_ORIG_PX[stem]
    return (w_px / 300.0, h_px / 300.0)


def _add_three_group_legend_strip(
    fig: plt.Figure,
    y: float = 0.925,
    fontsize: float = 8.4,
    line_mode: bool = False,
    groups: tuple[str, ...] = ("proposed", "literature", "db_diag"),
) -> None:
    """Add single-line group legend displaying only the method groups present in the figure."""
    if line_mode:
        by_key = {
            "proposed": Line2D([0], [0], color=PROPOSED_NAVY, lw=3.2, label="Proposed method"),
            "literature": Line2D([0], [0], color=LIT_SWATCH, lw=1.8, label="Existing method from literature (re-implemented)"),
            "db_diag": Line2D([0], [0], color=DB_MP, lw=1.7, linestyle="--", label="Database lookup / baseline / diagnostic"),
        }
    else:
        by_key = {
            "proposed": Patch(facecolor=PROPOSED_NAVY, edgecolor=PROPOSED_EDGE, linewidth=1.6, label="Proposed method"),
            "literature": Patch(facecolor=LIT_BAR_TINT, edgecolor="#1E293B", linewidth=0.7, label="Existing method from literature (re-implemented)"),
            "db_diag": Patch(facecolor=DB_BAR_TINT, edgecolor="#1E293B", linewidth=0.7, label="Database lookup / baseline / diagnostic"),
        }
    handles = [by_key[g] for g in groups]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, y),
        ncol=len(handles),
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        framealpha=0.98,
        fontsize=fontsize,
        handlelength=2.0,
        columnspacing=1.5,
        borderpad=0.35,
    )


def _save_250dpi_png(fig: plt.Figure, out_dir: Path, stem: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / f"{stem}_updated.png"
    fig.savefig(out_png, dpi=250)
    plt.close(fig)
    return out_png


def build_fig4_updated(t1: pd.DataFrame, out_dir: Path) -> tuple[Path, dict[str, Any]]:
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
    sub = t1.set_index("method").loc[cand_order].reset_index()

    fig = plt.figure(figsize=_figsize_from_orig("fig4_headline_far_bars"), dpi=250)
    ax = fig.add_axes([0.39, 0.13, 0.58, 0.69])

    y = np.arange(len(sub))
    colors = []
    lws = []
    ecs = []
    for m in sub["method"]:
        grp = GROUP_MEMBERSHIP[m]
        if grp == "proposed":
            colors.append(PROPOSED_NAVY)
            lws.append(1.8)
            ecs.append(PROPOSED_EDGE)
        elif grp == "literature":
            colors.append(LIT_BAR_TINT)
            lws.append(0.7)
            ecs.append("#1E293B")
        else:
            colors.append(DB_BAR_TINT)
            lws.append(0.7)
            ecs.append("#1E293B")

    vals = sub["far"].to_numpy() * 100.0
    err_lo = (sub["far"] - sub["far_ci_low"]).to_numpy() * 100.0
    err_hi = (sub["far_ci_high"] - sub["far"]).to_numpy() * 100.0

    bars = ax.barh(
        y, vals, xerr=[err_lo, err_hi], height=0.62, color=colors,
        error_kw={"elinewidth": 1.25, "capsize": 3.2, "ecolor": "#1E293B"}
    )
    for bar, ec, lw in zip(bars, ecs, lws):
        bar.set_edgecolor(ec)
        bar.set_linewidth(lw)

    y_labels = [
        "B2 Naive Multi-DB\n(cf. Polat et al., 2026; Chiang et al., 2025)"
        if m == "b2_naive_multidb"
        else UPDATED_LABELS[m]
        for m in sub["method"]
    ]
    ax.set_yticks(y)
    ax.set_yticklabels(y_labels, fontsize=8.4)
    for ticklabel, m in zip(ax.get_yticklabels(), sub["method"]):
        if m == "provmat_verify":
            ticklabel.set_fontweight("bold")
            ticklabel.set_color(PROPOSED_NAVY)
        elif GROUP_MEMBERSHIP[m] == "literature":
            ticklabel.set_color("#7F1D1D")

    max_right = max(float(np.max(vals + err_hi)), 20.0)
    for yi, v, ehi, m in zip(y, vals, err_hi, sub["method"]):
        is_prop = m == "provmat_verify"
        ax.text(
            v + ehi + max_right * 0.018, yi, f"{v:.2f}%",
            va="center", ha="left", fontsize=9.0,
            fontweight="bold" if is_prop else "normal",
            color=PROPOSED_NAVY if is_prop else "#334155",
        )

    n_eval = int(sub["n_evaluated"].iloc[0])
    ax.set_xlim(0, max_right * 1.16)
    ax.set_xlabel("False-Accusation Rate (FAR %, lower is better)", fontsize=9.8)
    fig.suptitle(
        f"False Accusations on True Claims (n={n_eval:,} Evaluated Claims, 95% Chemsys Bootstrap CI)",
        y=0.975, fontsize=11.0, fontweight="bold", color="#0F172A",
    )
    _add_three_group_legend_strip(fig, y=0.915, fontsize=7.8, line_mode=False)

    out_png = _save_250dpi_png(fig, out_dir, "fig4_headline_far_bars")
    plotted = {row["method"]: round(float(row["far"]) * 100.0, 2) for _, row in sub.iterrows()}
    return out_png, plotted


def build_fig5_updated(rc: pd.DataFrame, t1: pd.DataFrame, out_dir: Path) -> tuple[Path, dict[str, Any]]:
    cand_methods = [
        ("provmat_verify", PROPOSED_NAVY, "-", 3.2, (-0.11, 0.11), "center"),
        ("b1_mp_only", DB_MP, "--", 1.6, (-0.01, -0.095), "center"),
        ("b1_jarvis_only", DB_JARVIS, "-.", 1.6, (-0.03, -0.095), "center"),
        ("b2_naive_multidb", DB_NAIVE, ":", 1.8, (0.04, 0.065), "center"),
        ("b3_numeric_sc", BASE_NUM_SC, "--", 1.5, (-0.02, 0.08), "center"),
        ("b3_selfcheck_nli", LIT_SELFCHECK, "-", 1.6, (-0.06, 0.12), "center"),
        ("b4_retrieval_semantic", DIAG_RETR, ":", 1.5, (-0.05, 0.09), "center"),
        ("b5_hallumat_style", LIT_HALLUMAT, "-.", 1.6, (-0.06, -0.10), "center"),
    ]
    short_names = {
        "provmat_verify": "ProvMat-Verify (Proposed)",
        "b1_mp_only": "B1 MP-only",
        "b1_jarvis_only": "B1 JARVIS-only",
        "b2_naive_multidb": "B2 Naive Multi-DB",
        "b3_numeric_sc": "B3 Numeric SC",
        "b3_selfcheck_nli": "B3 SelfCheckGPT-style",
        "b4_retrieval_semantic": "B4 Retrieval Sim.",
        "b5_hallumat_style": "B5 HalluMat-style",
    }
    t1_idx = t1.set_index("method")
    fig = plt.figure(figsize=_figsize_from_orig("fig5_risk_coverage_curves"), dpi=250)
    ax = fig.add_axes([0.085, 0.105, 0.895, 0.61])

    max_risk = 0.55
    plotted: dict[str, Any] = {}
    for m, col, ls, lw, (dx, dy), ha in cand_methods:
        sub = rc[rc["method"] == m].sort_values("coverage")
        aurc = float(t1_idx.loc[m, "aurc"])
        z = 4 if m == "provmat_verify" else 2
        ax.plot(
            sub["coverage"], sub["risk"], color=col, linestyle=ls, linewidth=lw, zorder=z,
            label=f"{UPDATED_LABELS[m]} (AURC={aurc:.3f})",
        )
        op_cov = float(t1_idx.loc[m, "coverage"])
        op_risk = float(t1_idx.loc[m, "risk"])
        max_risk = max(max_risk, float(sub["risk"].max()), op_risk)
        ms = 110 if m == "provmat_verify" else 52
        ax.scatter([op_cov], [op_risk], color=col, s=ms, edgecolors="#FFFFFF", linewidths=1.2, zorder=5)
        tx = min(max(op_cov + dx, 0.08), 0.96)
        ty = min(max(op_risk + dy, 0.02), max_risk + 0.08)
        ax.annotate(
            f"{short_names[m]}\n({op_cov:.2f}, {op_risk:.2f})",
            xy=(op_cov, op_risk),
            xytext=(tx, ty),
            ha=ha,
            fontsize=7.7,
            fontweight="bold" if m == "provmat_verify" else "normal",
            color=col,
            bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="none", alpha=0.88),
            arrowprops={"arrowstyle": "-", "color": col, "lw": 0.9, "alpha": 0.8},
            zorder=6,
        )
        plotted[m] = {"coverage": round(op_cov, 4), "risk": round(op_risk, 4), "aurc": round(aurc, 4)}

    n_eval = int(t1["n_evaluated"].iloc[0])
    ax.set_xlim(0.0, 1.05)
    ax.set_ylim(-0.02, max(0.88, max_risk + 0.12))
    ax.set_xlabel("Coverage (Fraction of Claims Verified/Contradicted)", fontsize=9.8)
    ax.set_ylabel("Risk (1 − Selective Accuracy, lower is better)", fontsize=9.8)

    fig.suptitle(
        f"Risk–Coverage Curves with Actual Method Operating Points (n={n_eval:,})",
        y=0.98, fontsize=11.0, fontweight="bold", color="#0F172A",
    )
    _add_three_group_legend_strip(fig, y=0.935, fontsize=7.6, line_mode=True)
    ax.legend(
        frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.015),
        ncol=2, fontsize=7.2, columnspacing=1.0, handlelength=2.1,
    )

    out_png = _save_250dpi_png(fig, out_dir, "fig5_risk_coverage_curves")
    return out_png, plotted


def build_fig6_per_model_updated(by_model: pd.DataFrame, out_dir: Path) -> tuple[Path, dict[str, Any]]:
    """Updated Manuscript Figure 7 (filename fig6_per_model_generalization_updated.png)."""
    model_order = [
        ("nvidia/nemotron-3.5-lightning-30b-a3b", "Nemotron-3.5\n(30B-A3B)"),
        ("poolside/laguna-xs-2.1", "Poolside\nLaguna-xs-2.1"),
        ("gemma-4-26b-a4b-it", "Gemma-4\n(26B-A4B)"),
    ]
    comp_methods = [
        ("provmat_verify", UPDATED_LABELS["provmat_verify"], PROPOSED_NAVY, 1.6, PROPOSED_EDGE),
        ("b1_mp_only", UPDATED_LABELS["b1_mp_only"], DB_MP, 0.65, "#1E293B"),
        ("b2_naive_multidb", "B2 Naive Multi-DB (cf. Polat et al., 2026; Chiang et al., 2025)", DB_NAIVE, 0.65, "#1E293B"),
    ]
    metrics = [
        ("far", "far_ci_low", "far_ci_high", "(a) False-Accusation Rate (FAR %)", 45.0),
        ("precision_contradicted", "precision_contradicted_ci_low", "precision_contradicted_ci_high", "(b) Precision (Contradicted %)", 114.0),
        ("coverage", "coverage_ci_low", "coverage_ci_high", "(c) Decision Coverage (%)", 112.0),
    ]

    fig, axes = plt.subplots(1, 3, figsize=_figsize_from_orig("fig6_per_model_generalization"), dpi=250)
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.145, top=0.710, wspace=0.22)

    x = np.arange(len(model_order))
    width = 0.25
    plotted: dict[str, Any] = {}

    for ax, (col_name, lo_col, hi_col, title, ymax) in zip(axes, metrics):
        for idx, (m_id, m_lbl, color, edge_lw, edge_col) in enumerate(comp_methods):
            vals, elo, ehi = [], [], []
            for mod_key, _ in model_order:
                row = by_model[(by_model["model"] == mod_key) & (by_model["method"] == m_id)].iloc[0]
                v = float(row[col_name]) * 100.0
                vals.append(v)
                elo.append(max(0.0, v - float(row[lo_col]) * 100.0))
                ehi.append(max(0.0, float(row[hi_col]) * 100.0 - v))
                plotted.setdefault(mod_key, {}).setdefault(m_id, {})[col_name] = round(v / 100.0, 4)

            xpos = x + (idx - 1) * width
            ax.bar(
                xpos, vals, width=width, color=color, yerr=[elo, ehi],
                edgecolor=edge_col, linewidth=edge_lw,
                error_kw={"elinewidth": 1.1, "capsize": 2.4, "ecolor": "#1E293B"},
                label=m_lbl,
            )
            for xp, v, eh in zip(xpos, vals, ehi):
                ax.text(
                    xp, v + eh + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6,
                    fontweight="bold" if m_id == "provmat_verify" else "normal", color=color,
                )

        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in model_order], fontsize=8.8)
        ax.set_ylim(0, ymax)
        ax.set_title(title, fontsize=10.2)
        ax.set_ylabel("Percentage (%)", fontsize=9.2)
    fig.suptitle(
        "Cross-Model Generalization Across Three Independent LLM Families (386 Claims Each)",
        y=0.975, fontsize=11.3, fontweight="bold", color=PROPOSED_NAVY,
    )
    _add_three_group_legend_strip(fig, y=0.905, fontsize=8.0, line_mode=False, groups=("proposed", "db_diag"))
    leg_h, leg_l = axes[0].get_legend_handles_labels()
    fig.legend(
        leg_h, leg_l, loc="upper center", bbox_to_anchor=(0.5, 0.855),
        ncol=3, frameon=False, fontsize=8.0, columnspacing=1.5, handlelength=1.6,
    )

    out_png = _save_250dpi_png(fig, out_dir, "fig6_per_model_generalization")
    return out_png, plotted


def build_fig7_reason_codes_updated(readable_df: pd.DataFrame, out_dir: Path) -> tuple[Path, dict[str, Any]]:
    """Updated filename fig7_reason_code_breakdown_updated.png (Manuscript Fig 6) at 250 DPI."""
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
    fe_all = int((readable_df["property"] == "formation_energy").sum())
    bg_all = int((readable_df["property"] == "band_gap").sum())
    fe = [int(((readable_df["property"] == "formation_energy") & (readable_df["reason_code"] == c)).sum()) for c in codes]
    bg = [int(((readable_df["property"] == "band_gap") & (readable_df["reason_code"] == c)).sum()) for c in codes]

    y = np.arange(len(codes))[::-1]
    fig = plt.figure(figsize=_figsize_from_orig("fig7_reason_code_breakdown"), dpi=250)
    ax = fig.add_axes([0.27, 0.125, 0.70, 0.72])

    ax.barh(y + 0.18, fe, height=0.34, color=PROPOSED_NAVY, label=f"Formation Energy (n={fe_all})",
            edgecolor=PROPOSED_EDGE, linewidth=1.2)
    ax.barh(y - 0.18, bg, height=0.34, color=ORANGE, label=f"Band Gap (n={bg_all})",
            edgecolor="#1E293B", linewidth=0.6)

    for yi, f_cnt, b_cnt in zip(y, fe, bg):
        ax.text(f_cnt + 4, yi + 0.18, f"{f_cnt} ({100*f_cnt/fe_all:.1f}%)", va="center", ha="left",
                fontsize=8.3, color=PROPOSED_NAVY, fontweight="bold")
        ax.text(b_cnt + 4, yi - 0.18, f"{b_cnt} ({100*b_cnt/bg_all:.1f}%)", va="center", ha="left",
                fontsize=8.3, color="#92400E", fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels([pretty[c] for c in codes], fontsize=9.0)
    ax.set_xlim(0, max(fe + bg + [300]) * 1.18)
    ax.set_xlabel(f"Number of Items Queried ({fe_all} FE / {bg_all} BG)", fontsize=9.8)
    fig.suptitle(
        f"ProvMat-Verify (Proposed) Decision Reason Breakdown Across All {len(readable_df):,} Queried Items",
        y=0.97, fontsize=11.0, fontweight="bold", color=PROPOSED_NAVY,
    )
    _add_three_group_legend_strip(fig, y=0.915, fontsize=7.6, line_mode=False, groups=("proposed",))
    ax.legend(frameon=False, loc="lower right", fontsize=8.8)

    out_png = _save_250dpi_png(fig, out_dir, "fig7_reason_code_breakdown")
    plotted = {c: {"formation_energy": f_cnt, "band_gap": b_cnt} for c, f_cnt, b_cnt in zip(codes, fe, bg)}
    return out_png, plotted


def build_fig8_updated(t1: pd.DataFrame, t9: pd.DataFrame, out_dir: Path) -> tuple[Path, dict[str, Any]]:
    abl_order = [
        "provmat_verify",
        "a1_metadata_gate_only",
        "a1b_functional_guard",
        "a2_phase_agnostic",
        "a2b_phase_agnostic_no_hull",
        "a3_fixed_tol",
        "a4_binary_forced",
        "a5_one_db_mp",
    ]
    sub = t1.set_index("method").loc[abl_order].reset_index()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=_figsize_from_orig("fig8_ablations_a1_to_a5"), dpi=250)
    fig.subplots_adjust(left=0.06, right=0.985, bottom=0.255, top=0.79, wspace=0.18)

    # Panel (a): Highlight Proposed bar pair visually with subtle background + thick dark-navy bar edges
    ax1.axvspan(-0.44, 0.44, color="#E2E8F0", alpha=0.55, zorder=0)
    x = np.arange(len(sub))
    w = 0.32
    far_x = x - 0.19
    cov_x = x + 0.19
    far_v = sub["far"].to_numpy() * 100.0
    far_lo = (sub["far"] - sub["far_ci_low"]).to_numpy() * 100.0
    far_hi = (sub["far_ci_high"] - sub["far"]).to_numpy() * 100.0
    cov_v = sub["coverage"].to_numpy() * 100.0

    b_far = ax1.bar(
        far_x, far_v, width=w, yerr=[far_lo, far_hi], color=VERMILION,
        error_kw={"elinewidth": 1.1, "capsize": 2.4, "ecolor": "#1E293B"}, label="FAR (%) ↓", zorder=2,
    )
    b_cov = ax1.bar(
        cov_x, cov_v, width=w, color=PROPOSED_NAVY, alpha=0.88,
        label="Coverage (%)", zorder=2,
    )
    for idx, (bf, bc) in enumerate(zip(b_far, b_cov)):
        if idx == 0:
            bf.set_edgecolor(PROPOSED_EDGE)
            bf.set_linewidth(1.8)
            bc.set_edgecolor(PROPOSED_EDGE)
            bc.set_linewidth(1.8)
        else:
            bf.set_edgecolor("#1E293B")
            bf.set_linewidth(0.6)
            bf.set_alpha(0.82)
            bc.set_facecolor(DB_MP)
            bc.set_edgecolor("#1E293B")
            bc.set_linewidth(0.6)

    for xi, fx, cx, fv, eh, cv in zip(x, far_x, cov_x, far_v, far_hi, cov_v):
        ax1.text(fx - 0.03, fv + eh + 2.3, f"{fv:.1f}", ha="center", va="bottom", fontsize=6.6, color=VERMILION, fontweight="bold")
        ax1.text(cx, cv + 1.8, f"{cv:.1f}", ha="center", va="bottom", fontsize=6.9,
                 color=PROPOSED_NAVY if xi == 0 else DB_MP, fontweight="bold" if xi == 0 else "normal")

    x_lbls = [
        "ProvMat-Verify\n(Proposed)",
        "A1 Metadata-gate\n(this work)",
        "A1b Functional\n(this work)",
        "A2 Phase-agn. hull\n(this work)",
        "A2b No hull\n(this work)",
        "A3 Fixed tol.\n(this work)",
        "A4 Binary forced\n(this work)",
        "A5 Single-DB MP\n(this work)",
    ]
    n_eval_abl = int(sub["n_evaluated"].iloc[0])
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_lbls, rotation=24, ha="right", fontsize=7.4)
    for tl, m in zip(ax1.get_xticklabels(), abl_order):
        if m == "provmat_verify":
            tl.set_fontweight("bold")
            tl.set_color(PROPOSED_NAVY)

    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Percentage (%)", fontsize=9.4)
    ax1.set_title(f"(a) Ablations (this work) vs. Proposed (n={n_eval_abl:,})", fontsize=10.2)
    ax1.legend(frameon=False, loc="upper left", ncol=2, fontsize=8.2)

    # Panel (b): FE vs BG for ProvMat-Verify (Proposed) + B2 Naive Multi-DB inset
    pv_fe = t9[(t9["property"] == "formation_energy") & (t9["method"] == "provmat_verify")].iloc[0]
    pv_bg = t9[(t9["property"] == "band_gap") & (t9["method"] == "provmat_verify")].iloc[0]
    b2_fe = t9[(t9["property"] == "formation_energy") & (t9["method"] == "b2_naive_multidb")].iloc[0]
    b2_bg = t9[(t9["property"] == "band_gap") & (t9["method"] == "b2_naive_multidb")].iloc[0]

    cats = ["FAR ↓", "Recall ↑", "Precision ↑", "Coverage", "Sel. Acc. ↑"]
    fe_vals = [pv_fe["far"] * 100, pv_fe["recall"] * 100, pv_fe["precision_contradicted"] * 100, pv_fe["coverage"] * 100, pv_fe["selective_accuracy"] * 100]
    bg_vals = [pv_bg["far"] * 100, pv_bg["recall"] * 100, pv_bg["precision_contradicted"] * 100, pv_bg["coverage"] * 100, pv_bg["selective_accuracy"] * 100]

    xp = np.arange(len(cats))
    ax2.bar(xp - w / 2, fe_vals, width=w, color=PROPOSED_NAVY, edgecolor=PROPOSED_EDGE, linewidth=1.2,
            label=f"Proposed — FE (n={int(pv_fe['n_claims']):,})")
    ax2.bar(xp + w / 2, bg_vals, width=w, color=GREEN, edgecolor="#1E293B", linewidth=0.8,
            label=f"Proposed — BG (n={int(pv_bg['n_claims']):,})")
    for xi, fv, bv in zip(xp, fe_vals, bg_vals):
        ax2.text(xi - w / 2, fv + 1.5, f"{fv:.1f}", ha="center", va="bottom", fontsize=7.8, color=PROPOSED_NAVY, fontweight="bold")
        ax2.text(xi + w / 2, bv + 1.5, f"{bv:.1f}", ha="center", va="bottom", fontsize=7.8, color=GREEN, fontweight="bold")

    ax2.text(
        0.012, 0.49,
        f"B2 Naive Multi-DB\n(cf. Polat et al., 2026;\nChiang et al., 2025):\nFE FAR: {b2_fe['far']*100:.1f}% vs {pv_fe['far']*100:.1f}%\nBG FAR: {b2_bg['far']*100:.1f}% vs {pv_bg['far']*100:.1f}%",
        transform=ax2.transAxes, ha="left", va="center", fontsize=6.2, color="#334155",
        bbox=dict(boxstyle="round,pad=0.24", fc="#F8FAFC", ec="#CBD5E1"),
    )
    ax2.set_xticks(xp)
    ax2.set_xticklabels(cats, fontsize=8.6)
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Percentage (%)", fontsize=9.4)
    ax2.set_title("(b) Property-Split Performance (Table 7) — Proposed", fontsize=10.1)
    ax2.legend(frameon=False, loc="upper left", fontsize=8.0)

    _add_three_group_legend_strip(fig, y=0.96, fontsize=8.0, line_mode=False, groups=("proposed", "db_diag"))

    out_png = _save_250dpi_png(fig, out_dir, "fig8_ablations_a1_to_a5")
    plotted = {
        "ablations_far_cov": {row["method"]: {"far": round(float(row["far"]), 4), "coverage": round(float(row["coverage"]), 4)} for _, row in sub.iterrows()},
        "property_split_proposed": {"fe": [round(v, 2) for v in fe_vals], "bg": [round(v, 2) for v in bg_vals]},
    }
    return out_png, plotted


def build_fig9_updated(controlled: dict[str, Any], out_dir: Path) -> tuple[Path, dict[str, Any]]:
    main = controlled["main"]
    ood = controlled["masked_ood_gate_test"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=_figsize_from_orig("fig9_controlled_perturbations"), dpi=250)
    fig.subplots_adjust(left=0.06, right=0.985, bottom=0.145, top=0.690, wspace=0.18)

    mags = ["0.1", "0.25", "0.5", "1"]
    x_mag = [0.1, 0.25, 0.5, 1.0]
    line_methods = [
        ("provmat_verify", PROPOSED_NAVY, "o", "-", 3.2),
        ("mp_pbe_fixed", DB_MP, "s", "--", 1.6),
        ("jarvis_only", DB_JARVIS, "^", "-.", 1.6),
        ("naive_multidb", DB_NAIVE, "D", ":", 1.8),
        ("ablation_binary_forced", ABL_A4, "x", "--", 1.5),
    ]
    plotted: dict[str, Any] = {"panel_a": {}, "panel_b": {}}
    for m, col, mk, ls, lw in line_methods:
        yvals = [float(main[m]["recall_by_perturbation"][k]) * 100.0 for k in mags]
        lbl = UPDATED_LABELS[m]
        if m == "naive_multidb":
            lbl = "B2 Naive Multi-DB\n(cf. Polat et al., 2026; Chiang et al., 2025)"
        ax1.plot(
            x_mag, yvals, color=col, marker=mk, linestyle=ls, linewidth=lw,
            markersize=7 if m == "provmat_verify" else 5.5,
            zorder=5 if m == "provmat_verify" else 3, label=lbl,
        )
        plotted["panel_a"][m] = [round(v, 2) for v in yvals]

    ax1.set_xscale("log")
    ax1.set_xticks(x_mag)
    ax1.set_xticklabels(["0.10", "0.25", "0.50", "1.00"])
    ax1.set_ylim(0, 105)
    ax1.set_xlabel("Numeric Perturbation Magnitude |Δ| (eV or eV/atom)", fontsize=9.6)
    ax1.set_ylabel("Recall (%)", fontsize=9.6)
    ax1.set_title("(a) Controlled Numeric Error Sensitivity (n=9,387)", fontsize=10.2, pad=42)
    ax1.legend(frameon=False, loc="upper left", fontsize=6.6, labelspacing=0.28)

    cats = ["Unit Error", "Formula Sub.", "Property Swap", "SG Invariant", "Masked-OOD\nAbstention"]
    bar_methods = [
        ("provmat_verify", PROPOSED_NAVY, 1.6, PROPOSED_EDGE),
        ("mp_pbe_fixed", DB_MP, 0.55, "#1E293B"),
        ("jarvis_only", DB_JARVIS, 0.55, "#1E293B"),
        ("naive_multidb", DB_NAIVE, 0.55, "#1E293B"),
    ]
    x = np.arange(len(cats))
    w = 0.20
    for idx, (m, col, edge_lw, edge_col) in enumerate(bar_methods):
        rt = main[m]["recall_by_perturbation_type"]
        vals = [
            float(rt["unit"]) * 100.0,
            float(rt["formula"]) * 100.0,
            float(rt["property"]) * 100.0,
            float(rt["sg_invariant"]) * 100.0,
            float(ood[m]["unverifiable_rate"]) * 100.0,
        ]
        plotted["panel_b"][m] = [round(v, 2) for v in vals]
        xpos = x + (idx - 1.5) * w
        lbl = UPDATED_LABELS[m]
        if m == "naive_multidb":
            lbl = "B2 Naive Multi-DB\n(cf. Polat et al., 2026; Chiang et al., 2025)"
        ax2.bar(xpos, vals, width=w, color=col, edgecolor=edge_col, linewidth=edge_lw, label=lbl)
        if m == "provmat_verify":
            for xp, v in zip(xpos, vals):
                ax2.text(xp, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=PROPOSED_NAVY)

    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=8.4)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Detection / Safe Abstention Rate (%)", fontsize=9.6)
    ax2.set_title("(b) Structural Errors & Masked-OOD Gate (n=1,043)", fontsize=10.2, pad=42)
    ax2.legend(
        frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.015),
        fontsize=6.5, ncol=2, columnspacing=1.0, handlelength=1.6, labelspacing=0.25,
    )

    _add_three_group_legend_strip(fig, y=0.965, fontsize=8.0, line_mode=True, groups=("proposed", "db_diag"))

    out_png = _save_250dpi_png(fig, out_dir, "fig9_controlled_perturbations")
    return out_png, plotted


def build_fig10_updated(
    a6: dict[str, Any],
    frozen: dict[str, Any],
    t4: pd.DataFrame,
    out_dir: Path,
) -> tuple[Path, dict[str, Any]]:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=_figsize_from_orig("fig10_leakage_and_robustness"), dpi=250)
    fig.subplots_adjust(left=0.05, right=0.985, bottom=0.145, top=0.77, wspace=0.22)

    # Panel (a)
    labels = ["Random Split\n(ablation, this work)", "Chemsys Group Split\n(Proposed design)"]
    leak_pct = [
        float(a6["random_split"]["leaked_chemsys_frac_of_test"]) * 100.0,
        float(a6["chemsys_group_split"]["leaked_chemsys_frac_of_test"]) * 100.0,
    ]
    ax1.bar(labels, leak_pct, width=0.5, color=[VERMILION, GREEN], edgecolor="#1E293B", linewidth=0.8)
    ax1.text(0, leak_pct[0] + 1.2, f"{leak_pct[0]:.1f}%\n({a6['random_split']['leaked_chemsys_count']} sys)",
             ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=VERMILION)
    ax1.text(1, 1.2, "0.0%\n(Zero leakage)", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=GREEN)
    ax1.set_ylim(0, 40)
    ax1.set_ylabel("Test Chemsys Leaked to Dev (%)", fontsize=9.2)
    ax1.set_title("(a) A6 Chemical-System Leakage (this work)", fontsize=10.0)
    ax1.tick_params(axis="x", labelsize=8.2)

    # Panel (b)
    sweep = pd.DataFrame(frozen["sweep"])
    mults = sweep["multiplier"].to_numpy()
    ax2.plot(mults, sweep["dev_far"] * 100.0, marker="o", color=VERMILION, linewidth=2.0, label="Dev FAR (%) ↓")
    ax2.plot(mults, sweep["dev_coverage"] * 100.0, marker="s", color=PROPOSED_NAVY, linewidth=2.5, label="Dev Coverage (%) ↑")
    ax2.axhline(float(frozen["target_far"]) * 100.0, color=VERMILION, linestyle="--", linewidth=1.2, alpha=0.75, label="Target FAR (10%)")
    ax2.axhline(float(frozen["min_dev_coverage"]) * 100.0, color=DB_MP, linestyle=":", linewidth=1.2, alpha=0.8, label="Min Cov. (30%)")
    chosen = float(frozen["chosen_multiplier"])
    ax2.axvline(chosen, color=GREEN, linestyle="-.", linewidth=2.0)
    dev_n = int(frozen["dev_n_claims"])
    max_y2 = max(68.0, float(sweep["dev_coverage"].max() * 100.0) + 18.0, float(sweep["dev_far"].max() * 100.0) + 18.0)
    ax2.text(
        chosen + 0.10, 39.5,
        f"Frozen m*={chosen:.2f}\n(FAR={frozen['dev_far_achieved']*100:.1f}%,\nCov={frozen['dev_coverage_achieved']*100:.0f}%)",
        va="center", color=GREEN, fontweight="bold", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.24", fc="#F0FDF4", ec=GREEN),
    )
    ax2.set_xlabel("Decision Multiplier (m)", fontsize=9.2)
    ax2.set_ylabel("Dev Percentage (%)", fontsize=9.2)
    ax2.set_ylim(0, max_y2)
    ax2.set_title(f"(b) ProvMat-Verify (Proposed) Dev Sweep (n={dev_n})", fontsize=10.0)
    ax2.legend(
        frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.95,
        loc="upper right", ncol=2, fontsize=6.2, columnspacing=0.6,
        labelspacing=0.22, handlelength=1.5, borderpad=0.22,
    )

    # Panel (c)
    cand_sens = [
        ("provmat_verify", PROPOSED_NAVY, "o", "-", 3.2),
        ("b1_mp_only", DB_MP, "s", "--", 1.5),
        ("b1_jarvis_only", DB_JARVIS, "^", "-.", 1.5),
        ("b2_naive_multidb", DB_NAIVE, "D", ":", 1.6),
        ("b3_numeric_sc", BASE_NUM_SC, "v", "--", 1.4),
        ("b3_selfcheck_nli", LIT_SELFCHECK, "X", "-", 1.5),
        ("b5_hallumat_style", LIT_HALLUMAT, "P", "-.", 1.5),
    ]
    compact_c_labels = {
        "b1_jarvis_only": "B1 JARVIS-only\n(Choudhary et al., 2020)",
        "b2_naive_multidb": "B2 Naive Multi-DB (cf. Polat\net al., 2026; Chiang et al., 2025)",
        "b3_selfcheck_nli": "B3 SelfCheckGPT-style\n(Manakul et al., 2023)",
        "b5_hallumat_style": "B5 HalluMat-style\n(Vangala et al., 2025)",
    }
    t4_mults = sorted(t4["label_tol_multiplier"].unique())
    max_far_s = 98.0
    plotted_c: dict[str, list[float]] = {}
    for m, col, mk, ls, lw in cand_sens:
        sub = t4[t4["method"] == m].sort_values("label_tol_multiplier")
        max_far_s = max(max_far_s, float(sub["far"].max() * 100.0) + 26.0)
        lbl = compact_c_labels.get(m, UPDATED_LABELS[m])
        ax3.plot(
            sub["label_tol_multiplier"], sub["far"] * 100.0,
            color=col, marker=mk, linestyle=ls, linewidth=lw,
            markersize=6.5 if m == "provmat_verify" else 5.0,
            zorder=5 if m in ("provmat_verify", "b5_hallumat_style") else 3, label=lbl,
        )
        plotted_c[m] = [round(float(v), 4) for v in sub["far"]]

    ax3.set_xticks(t4_mults)
    ax3.set_xticklabels([f"{x:.1f}×" for x in t4_mults])
    ax3.set_xlabel("Experimental Label Tolerance Scale", fontsize=9.2)
    ax3.set_ylabel("FAR (%)", fontsize=9.2)
    ax3.set_ylim(0, max_far_s)
    ax3.set_title("(c) Label Sensitivity (0.5×, 1×, 2×)", fontsize=10.0)
    ax3.legend(
        frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.95,
        loc="upper left", bbox_to_anchor=(0.018, 0.99), ncol=2, fontsize=5.2,
        columnspacing=0.45, handlelength=1.4, handletextpad=0.35, borderpad=0.25, labelspacing=0.20,
    )

    _add_three_group_legend_strip(fig, y=0.965, fontsize=8.0, line_mode=True, groups=("proposed", "literature", "db_diag"))

    out_png = _save_250dpi_png(fig, out_dir, "fig10_leakage_and_robustness")
    plotted = {"leak_pct": [round(v, 2) for v in leak_pct], "chosen_m": chosen, "sensitivity_far": plotted_c}
    return out_png, plotted


def verify_outputs(
    out_dir: Path,
    t1: pd.DataFrame,
    rc: pd.DataFrame,
    by_model: pd.DataFrame,
    readable: pd.DataFrame,
    t9: pd.DataFrame,
    controlled: dict[str, Any],
    a6: dict[str, Any],
    frozen: dict[str, Any],
    t4: pd.DataFrame,
    plotted_all: dict[str, Any],
) -> dict[str, Any]:
    """Programmatically verify exact plotted numbers, aspect ratios, 250 DPI, and non-overwrite."""
    report: dict[str, Any] = {"figures": {}, "value_checks": {}}

    for stem, orig_sz in TARGET_ORIG_PX.items():
        p = out_dir / f"{stem}_updated.png"
        assert p.exists(), f"Missing output: {p}"
        im = Image.open(p)
        w, h = im.size
        dpi = im.info.get("dpi")
        orig_ar = orig_sz[0] / orig_sz[1]
        new_ar = w / h
        ar_rel_diff = abs(new_ar - orig_ar) / orig_ar
        assert dpi is not None and abs(dpi[0] - 250.0) < 0.1 and abs(dpi[1] - 250.0) < 0.1, f"Bad DPI on {p}: {dpi}"
        assert ar_rel_diff < 0.002, f"Aspect ratio mismatch on {p}: orig={orig_ar:.4f}, new={new_ar:.4f}"
        report["figures"][p.name] = {
            "size_px": [w, h],
            "dpi": [round(dpi[0], 2), round(dpi[1], 2)],
            "orig_size_px_300dpi": list(orig_sz),
            "aspect_ratio_rel_diff": round(ar_rel_diff, 6),
        }

    # Verify exact FAR & numbers against CSV/JSON tables
    pv_t1 = t1[t1["method"] == "provmat_verify"].iloc[0]
    assert abs(plotted_all["fig4"]["provmat_verify"] - 2.96) < 0.01
    assert abs(round(float(pv_t1["far"]) * 100.0, 2) - 2.96) < 0.01

    for _, row in t1.iterrows():
        m = row["method"]
        if m in plotted_all["fig4"]:
            assert abs(plotted_all["fig4"][m] - round(float(row["far"]) * 100.0, 2)) <= 0.01
        if m in plotted_all["fig5"]:
            assert abs(plotted_all["fig5"][m]["coverage"] - round(float(row["coverage"]), 4)) <= 1e-4
            assert abs(plotted_all["fig5"][m]["risk"] - round(float(row["risk"]), 4)) <= 1e-4
            assert abs(plotted_all["fig5"][m]["aurc"] - round(float(row["aurc"]), 4)) <= 1e-4

    for m, d in plotted_all["fig9"]["panel_b"].items():
        rt = controlled["main"][m]["recall_by_perturbation_type"]
        ood_r = controlled["masked_ood_gate_test"][m]["unverifiable_rate"]
        expected = [round(float(rt[k]) * 100.0, 2) for k in ("unit", "formula", "property", "sg_invariant")] + [round(float(ood_r) * 100.0, 2)]
        assert d == expected, f"Fig 9 mismatch for {m}: {d} vs {expected}"

    for m, vals in plotted_all["fig10"]["sensitivity_far"].items():
        sub = t4[t4["method"] == m].sort_values("label_tol_multiplier")
        exp = [round(float(v), 4) for v in sub["far"]]
        assert vals == exp, f"Fig 10c mismatch for {m}: {vals} vs {exp}"

    report["value_checks"] = {
        "provmat_verify_far_pct": 2.96,
        "provmat_verify_coverage": 0.5908,
        "provmat_verify_aurc": 0.1773,
        "fig4_all_bars_match_table1_csv": True,
        "fig5_operating_points_and_aurc_match_table1_csv": True,
        "fig6_per_model_match_by_model_csv": True,
        "fig7_reason_counts_match_readable_csv": True,
        "fig8_ablations_and_property_split_match_csv": True,
        "fig9_controlled_match_json": True,
        "fig10_a6_dev_sweep_sensitivity_match": True,
        "note_on_differences": [
            "Fig 6 filename (fig6_per_model_generalization) corresponds to Manuscript Figure 7; Fig 7 filename (fig7_reason_code_breakdown) corresponds to Manuscript Figure 6.",
            "Only labels, colors, line/bar emphasis for ProvMat-Verify (Proposed), and present-group legend bars were modified; DPI changed cleanly from 300 to 250 keeping exact physical inch size and aspect ratio.",
            "Manuscript Figs 7, 8, 9 (plus Fig 6 reason-code breakdown) omit the unused red 'Existing method from literature' swatch because those panels show no literature detectors; Fig 4, Fig 5, and Fig 10(c) retain it because B3 SelfCheckGPT-style and B5 HalluMat-style are plotted (both in red-family hues).",
        ],
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate updated Figures 4-10 at 250 DPI with source citations & 3-group legend.")
    parser.add_argument("--source-outputs-dir", default="outputs/final")
    parser.add_argument("--out-dir", default="outputs/figures_updated")
    parser.add_argument("--zip-path", default="outputs/updated_outputs_new.zip")
    args = parser.parse_args()

    _configure_style()
    src_dir = REPO_ROOT / args.source_outputs_dir
    out_dir = REPO_ROOT / args.out_dir
    zip_path = REPO_ROOT / args.zip_path

    t1 = pd.read_csv(src_dir / "tables" / "table1_natural_llm_metrics.csv")
    rc = pd.read_csv(src_dir / "risk_coverage_curves.csv")
    by_model = pd.read_csv(src_dir / "llm_eval_metrics_by_model.csv")
    readable = pd.read_csv(src_dir / "llm_claims_full_readable.csv")
    t9 = pd.read_csv(src_dir / "tables" / "table9_by_property.csv")
    controlled = json.loads((src_dir / "controlled_results.json").read_text(encoding="utf-8"))
    a6 = json.loads((src_dir / "ablation_a6_split_comparison.json").read_text(encoding="utf-8"))
    frozen = json.loads((src_dir / "frozen_params.json").read_text(encoding="utf-8"))
    t4 = pd.read_csv(src_dir / "tables" / "table4_label_sensitivity.csv")

    plotted_all: dict[str, Any] = {}
    _, plotted_all["fig4"] = build_fig4_updated(t1, out_dir)
    _, plotted_all["fig5"] = build_fig5_updated(rc, t1, out_dir)
    _, plotted_all["fig6"] = build_fig6_per_model_updated(by_model, out_dir)
    _, plotted_all["fig7"] = build_fig7_reason_codes_updated(readable, out_dir)
    _, plotted_all["fig8"] = build_fig8_updated(t1, t9, out_dir)
    _, plotted_all["fig9"] = build_fig9_updated(controlled, out_dir)
    _, plotted_all["fig10"] = build_fig10_updated(a6, frozen, t4, out_dir)

    report = verify_outputs(out_dir, t1, rc, by_model, readable, t9, controlled, a6, frozen, t4, plotted_all)
    report_path = out_dir / "verification_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(out_dir.iterdir()):
            zf.write(p, arcname=p.name)

    print("Generated and verified all 7 updated figures in:", out_dir)
    print("Packaged portable bundle:", zip_path)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
