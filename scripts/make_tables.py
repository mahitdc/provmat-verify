"""Build every paper table (CSV + Markdown) from real pipeline output files in outputs/."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from provmat_verify.pipeline.calibrate import update_data_limitations


def _save_table(df: pd.DataFrame, out_dir: Path, name: str) -> None:
    df.to_csv(out_dir / f"{name}.csv", index=False)
    headers = list(df.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        cells = []
        for col in headers:
            val = row[col]
            if isinstance(val, float) and pd.notna(val):
                cells.append(f"{val:.4f}")
            elif pd.isna(val):
                cells.append("")
            else:
                cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    (out_dir / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_all_tables(outputs_dir: str | Path = "outputs") -> dict[str, str]:
    """Assemble all reproducible tables from output artifacts; log NOT_AVAILABLE for missing artifacts."""
    base = Path(outputs_dir)
    tables_dir = base / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    status: dict[str, str] = {}

    # Table 1: Natural LLM claims evaluation (B1-B5, A1-A5, ProvMat-Verify).
    llm_metrics = base / "llm_eval_metrics.csv"
    if llm_metrics.exists():
        _save_table(pd.read_csv(llm_metrics), tables_dir, "table1_natural_llm_metrics")
        status["table1_natural_llm_metrics"] = "BUILT"
    else:
        msg = f"NOT_AVAILABLE: missing {llm_metrics}"
        update_data_limitations(base, "table1_natural_llm_metrics", msg)
        status["table1_natural_llm_metrics"] = msg

    # Table 2: Synthetic controlled evaluation (separate from natural claims).
    ctrl_csv = base / "controlled_metrics.csv"
    if ctrl_csv.exists():
        _save_table(pd.read_csv(ctrl_csv), tables_dir, "table2_synthetic_controlled_metrics")
        status["table2_synthetic_controlled_metrics"] = "BUILT"
    else:
        msg = f"NOT_AVAILABLE: missing {ctrl_csv}"
        update_data_limitations(base, "table2_synthetic_controlled_metrics", msg)
        status["table2_synthetic_controlled_metrics"] = msg

    # Table 3: Masked OOD gate test.
    ctrl_json = base / "controlled_results.json"
    if ctrl_json.exists():
        ctrl_data = json.loads(ctrl_json.read_text(encoding="utf-8"))
        ood_rows = [{"method": m, **vals} for m, vals in ctrl_data.get("masked_ood_gate_test", {}).items()]
        if ood_rows:
            _save_table(pd.DataFrame(ood_rows), tables_dir, "table3_masked_ood_gate")
            status["table3_masked_ood_gate"] = "BUILT"
    else:
        msg = f"NOT_AVAILABLE: missing {ctrl_json}"
        update_data_limitations(base, "table3_masked_ood_gate", msg)
        status["table3_masked_ood_gate"] = msg

    # Table 4: Label-tolerance sensitivity sweep (0.5x, 1x, 2x).
    sens_csv = base / "llm_eval_sensitivity.csv"
    if sens_csv.exists():
        _save_table(pd.read_csv(sens_csv), tables_dir, "table4_label_sensitivity")
        status["table4_label_sensitivity"] = "BUILT"
    else:
        msg = f"NOT_AVAILABLE: missing {sens_csv}"
        update_data_limitations(base, "table4_label_sensitivity", msg)
        status["table4_label_sensitivity"] = msg

    # Table 5: Stratified error slices with chemsys bootstrap CIs.
    slices_csv = base / "llm_eval_slices.csv"
    if slices_csv.exists():
        _save_table(pd.read_csv(slices_csv), tables_dir, "table5_error_slices")
        status["table5_error_slices"] = "BUILT"
    else:
        msg = f"NOT_AVAILABLE: missing {slices_csv}"
        update_data_limitations(base, "table5_error_slices", msg)
        status["table5_error_slices"] = msg

    # Table 6: Calibration summary (rungs & structure classes) + frozen dev params.
    cal_json = base / "calibrated_envelopes.json"
    if cal_json.exists():
        cal: dict[str, Any] = json.loads(cal_json.read_text(encoding="utf-8"))
        cal_rows = []
        for stratum, vals in cal.get("stratified_by_functional_rung", {}).items():
            if isinstance(vals, dict):
                cal_rows.append({"group": "functional_rung", "stratum": stratum, **vals})
        for prop_k, sub in cal.get("stratified_by_structure_class", {}).items():
            if isinstance(sub, dict):
                for cls_k, vals in sub.items():
                    if isinstance(vals, dict):
                        cal_rows.append({"group": f"structure_{prop_k}", "stratum": cls_k, **vals})
        if cal_rows:
            _save_table(pd.DataFrame(cal_rows), tables_dir, "table6_calibration_stratified")
            status["table6_calibration_stratified"] = "BUILT"
    else:
        msg = f"NOT_AVAILABLE: missing {cal_json}"
        update_data_limitations(base, "table6_calibration_stratified", msg)
        status["table6_calibration_stratified"] = msg

    # Table 7: Experimental validation (separate from DB agreement) & A6 split leakage.
    expt_csv = base / "experimental_validation.csv"
    if expt_csv.exists():
        expt_df = pd.read_csv(expt_csv)
        if not expt_df.empty:
            summary_df = (
                expt_df.groupby(["property", "evidence_strength"], as_index=False)
                .agg(
                    n=("claim_id", "count"),
                    expt_mae=("expt_abs_error", "mean"),
                    expt_median_err=("expt_abs_error", "median"),
                )
            )
            _save_table(summary_df, tables_dir, "table7_experimental_validation")
            status["table7_experimental_validation"] = "BUILT"
        else:
            msg = f"NOT_AVAILABLE: {expt_csv} is empty"
            update_data_limitations(base, "table7_experimental_validation", msg)
            status["table7_experimental_validation"] = msg
    else:
        msg = f"NOT_AVAILABLE: missing {expt_csv}"
        update_data_limitations(base, "table7_experimental_validation", msg)
        status["table7_experimental_validation"] = msg

    a6_json = base / "ablation_a6_split_comparison.json"
    if a6_json.exists():
        a6 = json.loads(a6_json.read_text(encoding="utf-8"))
        a6_rows = [
            {"split_type": "random_split", **a6["random_split"]},
            {"split_type": "chemsys_group_split", **a6["chemsys_group_split"]},
        ]
        _save_table(pd.DataFrame(a6_rows), tables_dir, "table8_a6_split_leakage")
        status["table8_a6_split_leakage"] = "BUILT"

    fnm_csv = base / "functional_mismatch_metrics.csv"
    if fnm_csv.exists():
        _save_table(pd.read_csv(fnm_csv), tables_dir, "table11_functional_mismatch")
        status["table11_functional_mismatch"] = "BUILT"

    mc_csv = base / "matched_coverage_metrics.csv"
    if mc_csv.exists():
        _save_table(pd.read_csv(mc_csv), tables_dir, "table12_matched_coverage")
        status["table12_matched_coverage"] = "BUILT"

    t_sens_csv = base / "test_multiplier_sensitivity.csv"
    if t_sens_csv.exists():
        _save_table(pd.read_csv(t_sens_csv), tables_dir, "table14_test_multiplier_sensitivity")
        status["table14_test_multiplier_sensitivity"] = "BUILT"

    pdiff_csv = base / "paired_bootstrap_diffs.csv"
    if pdiff_csv.exists():
        _save_table(pd.read_csv(pdiff_csv), tables_dir, "table15_paired_bootstrap_diffs")
        status["table15_paired_bootstrap_diffs"] = "BUILT"

    return status


def main() -> None:
    parser = argparse.ArgumentParser(description="Build paper tables from outputs/.")
    parser.add_argument("--outputs-dir", default="outputs")
    args = parser.parse_args()
    status = build_all_tables(outputs_dir=args.outputs_dir)
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
