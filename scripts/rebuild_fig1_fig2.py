"""Generate clean, non-AI programmatic Fig 1 & Fig 2 at 300 DPI (PNG + PDF) with exact verified numbers."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import make_figures as mf
from provmat_verify.pipeline.calibrate import load_calibrated_envelopes


def build_clean_fig1(out_dir: Path) -> Path:
    mf._configure_elsevier_style()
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

    # Header matching exact manuscript title (no Q95, no F1, no OpenAI/Meta/Mistral logos)
    hdr = FancyBboxPatch((1.5, 126.2), 97.0, 6.4, boxstyle="round,pad=0.25,rounding_size=0.7",
                         facecolor=mf.NAVY, edgecolor="#0F172A", linewidth=1.5, zorder=2)
    ax.add_patch(hdr)
    ax.text(50.0, 130.5, "ProvMat-Verify: Functional-Aware and Polymorph-Resolved Verification Pipeline",
            ha="center", va="center", fontsize=12.2, fontweight="bold", color="#FFFFFF")
    ax.text(50.0, 127.8, "Deterministic gate-ordered workflow evaluated on 1,158 queried (1,156 evaluated) LLM claims, 9,387 perturbations, and 1,043 OOD claims",
            ha="center", va="center", fontsize=8.3, color="#E2E8F0")

    _draw_card(2.0, 115.0, 61.0, 8.8, "Input: Raw LLM Answer (3 Open-Weight Models × 386 Balanced Queries)", [
        "Nemotron-3.5 (30B-A3B), Poolside Laguna (xs-2.1), Gemma-4 (26B-A4B)  |  193 Ef + 193 Eg each",
        "Ex.: \"ΔH_f(Ti₂O₄) = −1888 kJ/mol per f.u.\" or LaTeX \"$\\text{Hf}_5\\text{Sn}_3$ is $-0.145\\text{ eV/atom}$\"",
    ], fc="#F8FAFC", ec="#475569")

    _draw_card(2.0, 100.8, 61.0, 11.4, "Stage 1: Parsing, Formula Ordering & Unit Conversion", [
        "• Strip thinking tags; normalize U+2212 (−), subscripts (₂→2), and LaTeX (\\text{...}, \\ce{...})",
        "• Canonicalize reduced formula via pymatgen; strict formula check rejects NdRh₃ / NdBr₃ mismatches",
        "• −1888 kJ/mol ÷ (96.485 × 6) = −3.261 eV/atom   |   Evaluated yield: 1,156 / 1,158 claims",
    ], fc="#EFF6FF", ec="#1D4ED8", tc="#1E3A8A")

    _draw_card(2.0, 88.8, 61.0, 9.2, "Gate 1: Physical Invariant Bounds Check", [
        "Checks Eg ∈ [0, 20] eV, elemental |Ef| ≤ 0.02 eV/atom, bulk Ef ∈ [−10, 5] eV/atom,",
        "and crystal space-group compatibility against the specified crystal system.",
    ], fc="#E0E7FF", ec="#4338CA", tc="#1E1B4B")
    _draw_card(69.0, 88.8, 29.0, 9.2, "Hallucination (Contradicted)", [
        "Reason: HARD_INVARIANT",
        "100% recall on SG-invariant errors",
    ], fc="#FEE2E2", ec="#B91C1C", tc="#7F1D1D", align="center")

    _draw_card(2.0, 75.8, 61.0, 10.2, "Gates 2 & 3: Ambient-Bulk Scope & Unit-Basis Check", [
        "• Gate 2 (Scope): Blocks HP/HT, 2D layers, surfaces, defects, doping, & fractional alloys",
        "• Gate 3 (Unit Basis): Requires /atom or /f.u. for Ef (bare eV is never guessed by assumption)",
    ], fc="#E0E7FF", ec="#4338CA", tc="#1E1B4B")
    _draw_card(69.0, 75.8, 29.0, 10.2, "Unverifiable (Play It Safe)", [
        "OUT_OF_SCOPE / AMBIGUOUS_UNIT",
        "100.0% safe abstention on 1,043 OOD",
    ], fc="#FEF3C7", ec="#B45309", tc="#78350F", align="center")

    _draw_card(2.0, 59.5, 61.0, 13.5, "Stage 3 & Gate 4: Dual-DB Lookup & 3D Polymorph Alignment", [
        "• MP 2026.09.28 (7,820) + JARVIS dft_3d (6,465), test-disjoint (2,125 calib chemsys, 0% leak)",
        "• 3D StructureMatcher (15,030 candidate pairs, 9,532 records): 3,561 exact | 1,192 equiv",
        "• Gate 4 keeps accessible phases: min(e_hull) ≤ 0.10 eV/atom (or explicit matching phase)",
    ], fc="#EFF6FF", ec="#1D4ED8", tc="#1E3A8A")
    _draw_card(69.0, 61.3, 29.0, 9.8, "Unverifiable (Missing Data)", [
        "DB_MISS: n = 192 / 1,158 (16.6%)",
        "No matching accessible 3D record",
    ], fc="#FEF3C7", ec="#B45309", tc="#78350F", align="center")

    _draw_card(2.0, 41.0, 61.0, 15.6, "Stage 4 & Gate 5: Provenance & Disjoint Calibrated Envelopes", [
        "• Metadata provenance gating evaluated on 2,844 method-tagged claims (HSE06/GW: 100% abstain)",
        "• Test-disjoint envelopes × dev multiplier m* = 0.75 (dev FAR = 5.88%, Cov = 51.55%):",
        "   – Ef: q90 = 0.2484 × 0.75 = ±0.1863 eV/at (n=3,730, spread τ_FE = 0.25 eV/at)",
        "   – Eg: q80 = 0.3758 × 0.75 = ±0.2819 eV (n=1,028 non-metals; 2,702 metals excl.)",
        "• Semilocal Eg lower-bound & false-metal guard protect valid large experimental gaps",
    ], fc="#EFF6FF", ec="#1D4ED8", tc="#1E3A8A")
    _draw_card(69.0, 43.8, 29.0, 10.0, "No Interval Merging", [
        "Shapes kept strictly separate:",
        "GaP ZB [1.20, 1.87] vs WZ [0.98, 1.58] eV",
    ], fc="#F8FAFC", ec="#64748B", tc="#334155", align="center", ls="--")

    _draw_card(2.0, 31.2, 96.0, 6.8, "Stage 5 & Gate 6: Universal Multi-Polymorph Consensus Aggregation", [
        "Evaluates every accessible 3D shape independently without merging bounds and combines into one conservative three-state verdict.",
    ], fc="#E0E7FF", ec="#4338CA", tc="#1E1B4B", align="center")

    _draw_card(2.0, 17.5, 30.0, 10.6, "Verified (Supported)", [
        "All accessible 3D shapes agree",
        "n = 301 / 1,156 evaluated",
        "(FE: 167  |  BG: 134; Prec. 71.76%)",
    ], fc="#DCFCE7", ec="#15803D", tc="#14532D", align="center")

    _draw_card(35.0, 17.5, 30.0, 10.6, "Unverifiable (Abstain)", [
        "Spread, gap guard, or conflict",
        "SPREAD_ABSTAIN = 255",
        "POLYMORPH_CONFLICT = 25  |  OOS = 1",
    ], fc="#FEF3C7", ec="#B45309", tc="#78350F", align="center")

    _draw_card(68.0, 17.5, 30.0, 10.6, "Hallucination (Contradicted)", [
        "All accessible shapes reject",
        "n = 382 / 1,156 evaluated",
        "(FE: 343  |  BG: 39; Prec. 97.12%)",
    ], fc="#FEE2E2", ec="#B91C1C", tc="#7F1D1D", align="center")

    foot = FancyBboxPatch((2.0, 1.5), 96.0, 12.2, boxstyle="round,pad=0.3,rounding_size=0.7",
                          facecolor=mf.NAVY, edgecolor="#0F172A", linewidth=1.5, zorder=2)
    ax.add_patch(foot)
    ax.text(3.8, 11.4, "Audit Proof Log (evidence_report.jsonl) & Empirical Benchmark (n = 1,156 Evaluated Claims, 288 Chemsys)",
            ha="left", va="center", fontsize=9.8, fontweight="bold", color="#FFFFFF")
    ax.text(3.8, 8.2,
            "• Audit Record: claim_id, formula, MP & JARVIS IDs, struct_match_class, provenance_compat, per-shape intervals, & reason_code.",
            ha="left", va="center", fontsize=8.0, color="#E2E8F0")
    ax.text(3.8, 5.4,
            "• Held-Out FAR Comparison: ProvMat-Verify 2.96% [1.25%–4.97%] vs. B1 MP-only 24.26% | B1 JARVIS 22.37% | B2 Naive Multi-DB 18.87%.",
            ha="left", va="center", fontsize=8.0, color="#E2E8F0", fontweight="bold")
    ax.text(3.8, 2.9,
            "• Contradicted Precision = 97.12%  |  Selective Accuracy = 85.94%  |  Coverage = 59.08% (683/1,156)  |  100.00% Masked-OOD Abstention.",
            ha="left", va="center", fontsize=8.0, color="#CBD5E1")

    _arrow(32.5, 114.6, 32.5, 112.6)
    _arrow(32.5, 100.4, 32.5, 98.4)
    _arrow(32.5, 88.4, 32.5, 86.4, "Pass", dx_lbl=2.6)
    _arrow(32.5, 75.4, 32.5, 73.4, "Pass", dx_lbl=2.6)
    _arrow(32.5, 59.1, 32.5, 57.0, "Found", dx_lbl=3.0)
    _arrow(32.5, 40.6, 32.5, 38.4)

    _arrow(63.4, 93.4, 68.6, 93.4, "Fail", col="#B91C1C", dx_lbl=0.0, dy_lbl=1.2)
    _arrow(63.4, 80.9, 68.6, 80.9, "Reject", col="#B45309", dx_lbl=0.0, dy_lbl=1.2)
    _arrow(63.4, 66.2, 68.6, 66.2, "Miss", col="#B45309", dx_lbl=0.0, dy_lbl=1.2)
    _arrow(63.4, 48.8, 68.6, 48.8, "", col="#64748B", ls="--")

    _arrow(17.0, 30.8, 17.0, 28.5, "All Agree", col="#15803D", dx_lbl=4.5)
    _arrow(50.0, 30.8, 50.0, 28.5, "Mixed/Guard", col="#B45309", dx_lbl=5.2)
    _arrow(83.0, 30.8, 83.0, 28.5, "All Reject", col="#B91C1C", dx_lbl=4.5)

    _arrow(17.0, 17.1, 17.0, 14.1, col="#334155")
    _arrow(50.0, 17.1, 50.0, 14.1, col="#334155")
    _arrow(83.0, 17.1, 83.0, 14.1, col="#334155")

    out_png = out_dir / "fig1_pipeline_flowchart_300dpi.png"
    out_pdf = out_dir / "fig1_pipeline_flowchart_300dpi.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    return out_png


def build_clean_fig2(out_dir: Path) -> Path:
    mf._configure_elsevier_style()
    cfg = yaml.safe_load((REPO_ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    envelopes = load_calibrated_envelopes(REPO_ROOT / "outputs" / "final" / "calibrated_envelopes.json")
    frozen = json.loads((REPO_ROOT / "outputs" / "final" / "frozen_params.json").read_text(encoding="utf-8"))
    decision_multiplier = float(frozen["chosen_multiplier"])
    meta, structs = mf._select_fig2_compound(REPO_ROOT / "data", envelopes, cfg, decision_multiplier)

    s1, s2, u1 = meta["shape1"], meta["shape2"], meta["unstable"]
    claims = meta["example_claims"]

    fig = plt.figure(figsize=(13.5, 10.6), dpi=300)
    bg_ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    bg_ax.set_xlim(0, 100)
    bg_ax.set_ylim(0, 100)
    bg_ax.axis("off")

    # Header WITHOUT "Prevent False Accusations"
    hdr = FancyBboxPatch((1.5, 92.5), 97.0, 6.2, boxstyle="round,pad=0.25,rounding_size=0.6",
                         facecolor=mf.NAVY, edgecolor="#0F172A", linewidth=1.5)
    bg_ax.add_patch(hdr)
    bg_ax.text(50.0, 96.4, "Polymorph-Resolved Band-Gap Verification Across Distinct Crystal Shapes (GaP)",
               ha="center", va="center", fontsize=12.4, fontweight="bold", color="#FFFFFF")
    bg_ax.text(50.0, 93.8, "MP 2026.09.28 + JARVIS-DFT matched by 3D StructureMatcher · Unstable phases (>0.10 eV/atom) excluded · Separate per-shape envelopes",
               ha="center", va="center", fontsize=8.7, color="#E2E8F0")

    c1 = FancyBboxPatch((1.5, 55.0), 30.8, 35.2, boxstyle="round,pad=0.25,rounding_size=0.7",
                        facecolor="#EFF6FF", edgecolor="#1D4ED8", linewidth=1.6)
    bg_ax.add_patch(c1)
    bg_ax.text(16.9, 88.6, f"Shape 1: {s1['name']} GaP (SG {s1['space_group']})", ha="center", va="top",
               fontsize=10.0, fontweight="bold", color="#1E3A8A")
    bg_ax.text(16.9, 85.8, f"Exact 3D Match | E_hull = {s1['e_hull_mp']:.3f} eV/at\nMP PBE: {s1['mp_bandgap_pbe']:.2f} eV | OptB88: {s1['jarvis_bandgap_optb88']:.2f} eV\nSafe: [{s1['env_low']:.2f}, {s1['env_high']:.2f}] eV",
               ha="center", va="top", fontsize=8.2, color="#1E293B", linespacing=1.28)

    c2 = FancyBboxPatch((34.6, 55.0), 30.8, 35.2, boxstyle="round,pad=0.25,rounding_size=0.7",
                        facecolor="#EFF6FF", edgecolor=mf.NAVY, linewidth=1.6)
    bg_ax.add_patch(c2)
    bg_ax.text(50.0, 88.6, f"Shape 2: {s2['name']} GaP (SG {s2['space_group']})", ha="center", va="top",
               fontsize=10.0, fontweight="bold", color=mf.NAVY)
    bg_ax.text(50.0, 85.8, f"Exact 3D Match | E_hull = {s2['e_hull_mp']:.3f} eV/at\nMP PBE: {s2['mp_bandgap_pbe']:.2f} eV | OptB88: {s2['jarvis_bandgap_optb88']:.2f} eV\nSafe: [{s2['env_low']:.2f}, {s2['env_high']:.2f}] eV",
               ha="center", va="top", fontsize=8.2, color="#1E293B", linespacing=1.28)

    # Shape 3 WITHOUT the false "cuts FAR from 18.8% -> 2.96%" claim
    c3 = FancyBboxPatch((67.7, 55.0), 30.8, 35.2, boxstyle="round,pad=0.25,rounding_size=0.7",
                        facecolor="#F8FAFC", edgecolor="#94A3B8", linewidth=1.5, linestyle="--")
    bg_ax.add_patch(c3)
    bg_ax.text(83.1, 88.6, "Shape 3: Tetragonal GaP (EXCLUDED)", ha="center", va="top",
               fontsize=10.0, fontweight="bold", color="#475569")
    bg_ax.text(83.1, 82.0,
               f"ID: {u1['mp_id']} (SG {u1['space_group']}, P4/mmm)\n\n"
               f"Energy above hull: {u1['e_hull_mp']:.3f} eV/atom\n"
               "(Exceeds τ_hull = 0.10 eV/atom cutoff)\n\n"
               "Gate 4 excludes thermodynamically\n"
               "unstable phases so high-energy\n"
               "structures do not widen or distort\n"
               "accessible acceptance envelopes.",
               ha="center", va="top", fontsize=8.6, color="#334155", linespacing=1.38)

    nl_box = FancyBboxPatch((1.5, 20.0), 97.0, 32.0, boxstyle="round,pad=0.25,rounding_size=0.7",
                            facecolor="#FFFFFF", edgecolor=mf.NAVY, linewidth=1.6)
    bg_ax.add_patch(nl_box)

    # Middle verdict card WITHOUT "stops false blame!"
    verdicts = [
        (1.5, "#DCFCE7", "#15803D", "#14532D", f"Claim {claims['supported']['value_ev']:.2f} eV → Supported",
         f"Inside Shape 1 [{s1['env_low']:.2f}, {s1['env_high']:.2f}] & Shape 2 [{s2['env_low']:.2f}, {s2['env_high']:.2f}] eV.\nUniversal consensus ({claims['supported']['reason_code']})."),
        (34.6, "#FEF3C7", "#B45309", "#78350F", f"Claim {claims['polymorph_conflict']['value_ev']:.2f} eV → Unverifiable",
         f"Below Shape 1 (< {s1['env_low']:.2f} eV), fits Shape 2.\n{claims['polymorph_conflict']['reason_code']} abstains safely."),
        (67.7, "#FEE2E2", "#B91C1C", "#7F1D1D", f"Claim {claims['contradicted']['value_ev']:.2f} eV → Contradicted",
         f"Below BOTH bounds (< {s2['env_low']:.2f} & < {s1['env_low']:.2f} eV).\n{claims['contradicted']['reason_code']} (97.1% precision)."),
    ]
    for vx, fc, ec, tc, vt, vb in verdicts:
        vb_patch = FancyBboxPatch((vx, 2.0), 30.8, 14.8, boxstyle="round,pad=0.25,rounding_size=0.7",
                                  facecolor=fc, edgecolor=ec, linewidth=1.6)
        bg_ax.add_patch(vb_patch)
        bg_ax.text(vx + 15.4, 14.4, vt, ha="center", va="top", fontsize=9.8, fontweight="bold", color=tc)
        bg_ax.text(vx + 15.4, 8.2, vb, ha="center", va="center", fontsize=8.3, color="#1E293B", linespacing=1.35)

    ax3d_1 = fig.add_axes([0.04, 0.56, 0.25, 0.22], projection="3d")
    ax3d_1.patch.set_alpha(0.0)
    mf._draw_crystal_on_ax(ax3d_1, structs["shape1"], show_legend=True)
    ax3d_1.view_init(elev=18, azim=-55)

    ax3d_2 = fig.add_axes([0.37, 0.56, 0.25, 0.22], projection="3d")
    ax3d_2.patch.set_alpha(0.0)
    mf._draw_crystal_on_ax(ax3d_2, structs["shape2"], show_legend=True)
    ax3d_2.view_init(elev=20, azim=-48)

    ax_nl = fig.add_axes([0.165, 0.245, 0.79, 0.23])
    mf._draw_numberline_on_ax(ax_nl, meta, show_title=True)

    out_png = out_dir / "fig2_3d_polymorph_example_300dpi.png"
    out_pdf = out_dir / "fig2_3d_polymorph_example_300dpi.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    return out_png


def main() -> None:
    out_dir = REPO_ROOT / "outputs" / "figures_final_300dpi"
    out_dir.mkdir(parents=True, exist_ok=True)
    p1 = build_clean_fig1(out_dir)
    p2 = build_clean_fig2(out_dir)
    print("Generated clean programmatic Fig 1 & Fig 2:", p1, p2)


if __name__ == "__main__":
    main()
