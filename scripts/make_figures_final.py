"""Regenerate final publication figures (Figs 4-10) at 300 DPI (PNG + PDF) with uniform citations."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import make_figures_updated as base

# Override ONLY the two "our ..." labels cleanly without modifying make_figures_updated.py
base.UPDATED_LABELS["b3_numeric_sc"] = "B3 Numeric SC (cf. Manakul et al., 2023)"
base.UPDATED_LABELS["b4_retrieval_semantic"] = "B4 Retrieval Sim. (Diagnostic)"


def save_300dpi_png_and_pdf(fig: plt.Figure, out_dir: Path, stem: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / f"{stem}_300dpi.png"
    out_pdf = out_dir / f"{stem}_300dpi.pdf"
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_pdf)
    plt.close(fig)
    return out_png


def patched_fig4(t1: pd.DataFrame, out_dir: Path) -> tuple[Path, dict[str, Any]]:
    orig_save = base._save_250dpi_png
    base._save_250dpi_png = save_300dpi_png_and_pdf
    # Wrap B3 Numeric SC label cleanly for left bar axis
    old_lbl = base.UPDATED_LABELS["b3_numeric_sc"]
    base.UPDATED_LABELS["b3_numeric_sc"] = "B3 Numeric SC\n(cf. Manakul et al., 2023)"
    try:
        return base.build_fig4_updated(t1, out_dir)
    finally:
        base.UPDATED_LABELS["b3_numeric_sc"] = old_lbl
        base._save_250dpi_png = orig_save


def patched_fig10(a6: dict[str, Any], frozen: dict[str, Any], t4: pd.DataFrame, out_dir: Path) -> tuple[Path, dict[str, Any]]:
    orig_save = base._save_250dpi_png
    base._save_250dpi_png = save_300dpi_png_and_pdf
    old_lbl = base.UPDATED_LABELS["b3_numeric_sc"]
    base.UPDATED_LABELS["b3_numeric_sc"] = "B3 Numeric SC\n(cf. Manakul et al., 2023)"
    try:
        return base.build_fig10_updated(a6, frozen, t4, out_dir)
    finally:
        base.UPDATED_LABELS["b3_numeric_sc"] = old_lbl
        base._save_250dpi_png = orig_save


def main() -> None:
    base._configure_style()
    plt.rcParams["savefig.dpi"] = 300

    src_dir = REPO_ROOT / "outputs" / "final"
    out_dir = REPO_ROOT / "outputs" / "figures_final_300dpi"

    t1 = pd.read_csv(src_dir / "tables" / "table1_natural_llm_metrics.csv")
    rc = pd.read_csv(src_dir / "risk_coverage_curves.csv")
    by_model = pd.read_csv(src_dir / "llm_eval_metrics_by_model.csv")
    readable = pd.read_csv(src_dir / "llm_claims_full_readable.csv")
    t9 = pd.read_csv(src_dir / "tables" / "table9_by_property.csv")
    controlled = json.loads((src_dir / "controlled_results.json").read_text(encoding="utf-8"))
    a6 = json.loads((src_dir / "ablation_a6_split_comparison.json").read_text(encoding="utf-8"))
    frozen = json.loads((src_dir / "frozen_params.json").read_text(encoding="utf-8"))
    t4 = pd.read_csv(src_dir / "tables" / "table4_label_sensitivity.csv")

    base._save_250dpi_png = save_300dpi_png_and_pdf

    plotted_all: dict[str, Any] = {}
    _, plotted_all["fig4"] = patched_fig4(t1, out_dir)
    _, plotted_all["fig5"] = base.build_fig5_updated(rc, t1, out_dir)
    _, plotted_all["fig6"] = base.build_fig6_per_model_updated(by_model, out_dir)
    _, plotted_all["fig7"] = base.build_fig7_reason_codes_updated(readable, out_dir)
    _, plotted_all["fig8"] = base.build_fig8_updated(t1, t9, out_dir)
    _, plotted_all["fig9"] = base.build_fig9_updated(controlled, out_dir)
    _, plotted_all["fig10"] = patched_fig10(a6, frozen, t4, out_dir)

    report: dict[str, Any] = {"figures": {}, "value_checks": {}}
    for stem, orig_sz in base.TARGET_ORIG_PX.items():
        p = out_dir / f"{stem}_300dpi.png"
        im = Image.open(p)
        w, h = im.size
        dpi = im.info.get("dpi")
        assert abs(dpi[0] - 300.0) < 0.1 and abs(dpi[1] - 300.0) < 0.1, f"Bad DPI on {p}: {dpi}"
        orig_ar = orig_sz[0] / orig_sz[1]
        new_ar = w / h
        ar_rel_diff = abs(new_ar - orig_ar) / orig_ar
        assert ar_rel_diff < 0.002, f"Aspect mismatch on {p}"
        report["figures"][p.name] = {
            "size_px": [w, h],
            "dpi": [round(dpi[0], 2), round(dpi[1], 2)],
            "aspect_ratio_rel_diff": round(ar_rel_diff, 6),
        }

    # Exact CSV/JSON checks
    assert abs(plotted_all["fig4"]["provmat_verify"] - 2.96) < 0.01
    for _, row in t1.iterrows():
        m = row["method"]
        if m in plotted_all["fig4"]:
            assert abs(plotted_all["fig4"][m] - round(float(row["far"]) * 100.0, 2)) <= 0.01
        if m in plotted_all["fig5"]:
            assert abs(plotted_all["fig5"][m]["coverage"] - round(float(row["coverage"]), 4)) <= 1e-4
            assert abs(plotted_all["fig5"][m]["risk"] - round(float(row["risk"]), 4)) <= 1e-4
            assert abs(plotted_all["fig5"][m]["aurc"] - round(float(row["aurc"]), 4)) <= 1e-4

    (out_dir / "verification_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Done regenerating 300 DPI figures in:", out_dir)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
