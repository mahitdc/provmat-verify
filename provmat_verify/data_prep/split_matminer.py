"""Zero-leakage material-disjoint Dev/Test splitting, A6 split ablation, and Step 12 experimental inspection."""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pymatgen.core import Composition
from sklearn.model_selection import GroupShuffleSplit, ShuffleSplit

from provmat_verify.pipeline.calibrate import update_data_limitations

logger = logging.getLogger(__name__)


def _is_fractional_formula(formula: str) -> bool:
    if re.search(r"\d+\.\d+", formula):
        return True
    try:
        comp = Composition(formula)
        return any(abs(float(v) - round(float(v))) > 1e-6 for v in comp.values())
    except Exception:
        return False


def _normalize_formula_columns(formulas: pd.Series) -> tuple[pd.Series, pd.Series]:
    unique_formulas = formulas.dropna().astype(str).unique()
    reduced_map: dict[str, Optional[str]] = {}
    chemsys_map: dict[str, Optional[str]] = {}
    for formula in unique_formulas:
        try:
            comp = Composition(formula)
            reduced_map[formula] = comp.reduced_formula
            chemsys_map[formula] = comp.chemical_system
        except Exception:
            reduced_map[formula] = None
            chemsys_map[formula] = None
    return formulas.astype(str).map(reduced_map), formulas.astype(str).map(chemsys_map)


def _dedupe_by_reduced_formula(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse duplicate entries per reduced_formula using the median experimental value."""
    if df.empty:
        return df
    agg_spec: dict[str, tuple[str, str]] = {
        "original_formula": ("original_formula", "first"),
        "chemsys": ("chemsys", "first"),
        "property": ("property", "first"),
        "expt_value_ev": ("expt_value_ev", "median"),
        "source_dataset": ("source_dataset", "first"),
    }
    if "phase" in df.columns:
        agg_spec["phase"] = ("phase", "first")
    return df.groupby("reduced_formula", as_index=False).agg(**agg_spec)


def inspect_experimental_datasets(
    datasets: dict[str, pd.DataFrame],
    outputs_dir: str | Path = "outputs",
) -> dict[str, Any]:
    """Inspect matminer datasets for phase/method/conditions columns and log limitations."""
    report: dict[str, Any] = {}
    polymorph_frames: list[pd.DataFrame] = []

    for ds_name, df in datasets.items():
        cols = [str(c) for c in df.columns]
        lower_map = {c.lower(): c for c in cols}

        phase_col = next(
            (
                lower_map[k]
                for k in ("phase", "phaseinfo", "space group", "space_group", "spacegroup", "structure", "polymorph")
                if k in lower_map
            ),
            None,
        )
        method_col = next(
            (lower_map[k] for k in ("method", "expt_method", "measurement_method") if k in lower_map),
            None,
        )
        cond_col = next(
            (lower_map[k] for k in ("conditions", "temperature", "pressure", "temp") if k in lower_map),
            None,
        )

        entry: dict[str, Any] = {
            "n_rows": int(len(df)),
            "available_columns": cols,
            "phase_column": phase_col or f"NOT_AVAILABLE: no phase/spacegroup/polymorph column in {ds_name}",
            "method_column": method_col or f"NOT_AVAILABLE: no method column in {ds_name}",
            "conditions_column": cond_col or f"NOT_AVAILABLE: no temperature/pressure/conditions column in {ds_name}",
        }
        if phase_col is not None:
            non_null_phase = df[df[phase_col].notna()].copy()
            entry["n_polymorph_rows"] = int(len(non_null_phase))
            if not non_null_phase.empty:
                polymorph_frames.append(non_null_phase)
        else:
            entry["n_polymorph_rows"] = 0
            entry["polymorph_subset_status"] = f"NOT_AVAILABLE: {ds_name} lacks phase labels"

        report[ds_name] = entry

    out_dir = Path(outputs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    update_data_limitations(out_dir, "experimental_datasets", report)

    if polymorph_frames:
        poly_df = pd.concat(polymorph_frames, ignore_index=True)
        pq.write_table(
            pa.Table.from_pandas(poly_df, preserve_index=False),
            out_dir / "expt_polymorph_subset.parquet",
        )
    return report


def load_matminer_benchmarks(
    fe_dataset: str = "expt_formation_enthalpy",
    bg_dataset: str = "matbench_expt_gap",
    outputs_dir: str | Path = "outputs",
) -> pd.DataFrame:
    """Load experimental formation enthalpy and deduplicated band-gap benchmarks from matminer."""
    from matminer.datasets import get_all_dataset_info, load_dataset  # type: ignore

    try:
        fe_info = get_all_dataset_info(fe_dataset)
        print(f"[matminer:{fe_dataset}] metadata:\n{fe_info}")
    except Exception as exc:
        print(f"[matminer:{fe_dataset}] could not fetch dataset info: {exc}")

    fe_df = load_dataset(fe_dataset)
    fe_formula_col = "formula" if "formula" in fe_df.columns else "composition"
    fe_lower_map = {str(c).lower(): str(c) for c in fe_df.columns}
    fe_val_col = next(
        (
            fe_lower_map[k]
            for k in ("e_form expt", "e_form_expt", "e_form", "formation_enthalpy")
            if k in fe_lower_map
        ),
        None,
    )
    if fe_val_col is None:
        raise ValueError(
            f"Could not locate experimental formation enthalpy column in {fe_dataset}: {list(fe_df.columns)}"
        )
    fe_vals = pd.to_numeric(fe_df[fe_val_col], errors="coerce")
    if int(fe_vals.notna().sum()) == 0:
        raise ValueError(f"Column {fe_val_col!r} in {fe_dataset} has 0 numeric values.")
    print(
        f"[matminer:{fe_dataset}] column='{fe_val_col}', "
        f"n_valid={int(fe_vals.notna().sum())}, "
        f"min={fe_vals.min():.4f}, median={fe_vals.median():.4f}, max={fe_vals.max():.4f} "
        "(expected units: eV/atom)"
    )
    if float(fe_vals.abs().median()) > 20.0:
        raise ValueError(
            f"Unexpected magnitude in {fe_dataset}.{fe_val_col} (median |val|={fe_vals.abs().median():.2f}); "
            "expected eV/atom, not kJ/mol."
        )

    chosen_bg_name = bg_dataset
    try:
        bg_df = load_dataset(chosen_bg_name)
    except Exception as exc:
        logger.warning("Could not load %s (%s); falling back to deduplicated expt_gap.", chosen_bg_name, exc)
        chosen_bg_name = "expt_gap"
        bg_df = load_dataset(chosen_bg_name)

    inspect_experimental_datasets(
        {fe_dataset: fe_df, chosen_bg_name: bg_df},
        outputs_dir=outputs_dir,
    )

    fe_frame = pd.DataFrame(
        {
            "original_formula": fe_df[fe_formula_col].astype(str),
            "property": "formation_energy",
            "expt_value_ev": fe_vals,
            "source_dataset": fe_dataset,
        }
    ).dropna(subset=["expt_value_ev"])
    fe_red, fe_sys = _normalize_formula_columns(fe_frame["original_formula"])
    fe_frame["reduced_formula"] = fe_red
    fe_frame["chemsys"] = fe_sys
    fe_frame = _dedupe_by_reduced_formula(fe_frame.dropna(subset=["reduced_formula", "chemsys"]))

    bg_formula_col = (
        "composition"
        if "composition" in bg_df.columns
        else ("formula" if "formula" in bg_df.columns else bg_df.columns[0])
    )
    bg_lower_map = {str(c).lower(): str(c) for c in bg_df.columns}
    bg_val_col = next(
        (
            bg_lower_map[k]
            for k in ("gap expt", "gap_expt", "band_gap")
            if k in bg_lower_map
        ),
        [c for c in bg_df.columns if c != bg_formula_col][0],
    )
    bg_frame = pd.DataFrame(
        {
            "original_formula": bg_df[bg_formula_col].astype(str),
            "property": "band_gap",
            "expt_value_ev": pd.to_numeric(bg_df[bg_val_col], errors="coerce"),
            "source_dataset": chosen_bg_name,
        }
    ).dropna(subset=["expt_value_ev"])
    bg_red, bg_sys = _normalize_formula_columns(bg_frame["original_formula"])
    bg_frame["reduced_formula"] = bg_red
    bg_frame["chemsys"] = bg_sys
    bg_frame = _dedupe_by_reduced_formula(bg_frame.dropna(subset=["reduced_formula", "chemsys"]))

    return pd.concat([fe_frame, bg_frame], ignore_index=True)


def split_random_vs_chemsys(
    df: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = 42,
    outputs_dir: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Ablation A6: Compare naive random row split (leaking chemsys) vs GroupShuffleSplit."""
    if "chemsys" not in df.columns:
        formula_col = "original_formula" if "original_formula" in df.columns else "formula"
        _, chemsys_s = _normalize_formula_columns(df[formula_col])
        df = df.copy()
        df["chemsys"] = chemsys_s

    rand_splitter = ShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    r_dev_idx, r_test_idx = next(rand_splitter.split(df))
    r_dev_sys = set(df.iloc[r_dev_idx]["chemsys"].astype(str))
    r_test_sys = set(df.iloc[r_test_idx]["chemsys"].astype(str))
    r_overlap = r_dev_sys & r_test_sys

    grp_splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    g_dev_idx, g_test_idx = next(grp_splitter.split(df, groups=df["chemsys"]))
    g_dev_sys = set(df.iloc[g_dev_idx]["chemsys"].astype(str))
    g_test_sys = set(df.iloc[g_test_idx]["chemsys"].astype(str))
    g_overlap = g_dev_sys & g_test_sys

    comparison = {
        "n_total_rows": int(len(df)),
        "random_split": {
            "n_dev_rows": int(len(r_dev_idx)),
            "n_test_rows": int(len(r_test_idx)),
            "leaked_chemsys_count": int(len(r_overlap)),
            "leaked_chemsys_frac_of_test": float(len(r_overlap) / len(r_test_sys)) if r_test_sys else 0.0,
        },
        "chemsys_group_split": {
            "n_dev_rows": int(len(g_dev_idx)),
            "n_test_rows": int(len(g_test_idx)),
            "leaked_chemsys_count": int(len(g_overlap)),
            "leaked_chemsys_frac_of_test": 0.0,
        },
    }
    if outputs_dir is not None:
        out_dir = Path(outputs_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "ablation_a6_split_comparison.json").write_text(
            json.dumps(comparison, indent=2),
            encoding="utf-8",
        )
    return comparison


def split_matminer_datasets(
    data_dir: str | Path = "data",
    test_size: float = 0.20,
    random_state: int = 42,
    benchmark_df: Optional[pd.DataFrame] = None,
    outputs_dir: str | Path = "outputs",
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Split experimental benchmarks by Composition.chemical_system with zero overlap."""
    out_dir = Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = (
        benchmark_df.copy()
        if benchmark_df is not None
        else load_matminer_benchmarks(outputs_dir=outputs_dir)
    )
    if benchmark_df is not None:
        inspect_experimental_datasets({"provided_benchmark": df}, outputs_dir=outputs_dir)

    if "chemsys" not in df.columns or "reduced_formula" not in df.columns:
        formula_col = "original_formula" if "original_formula" in df.columns else "formula"
        reduced_s, chemsys_s = _normalize_formula_columns(df[formula_col])
        df["reduced_formula"] = reduced_s
        df["chemsys"] = chemsys_s
        df = df.dropna(subset=["reduced_formula", "chemsys"]).reset_index(drop=True)

    formula_col = "original_formula" if "original_formula" in df.columns else "formula"
    df["is_fractional"] = df[formula_col].astype(str).map(_is_fractional_formula)
    frac_df = df[df["is_fractional"]].reset_index(drop=True)
    pq.write_table(
        pa.Table.from_pandas(frac_df, preserve_index=False),
        out_dir / "expt_fractional_ood.parquet",
    )
    update_data_limitations(
        outputs_dir,
        "fractional_ood_formulas",
        {
            "n_fractional_ood": int(len(frac_df)),
            "note": "Fractional-stoichiometry formulas excluded from ambient-bulk dev/test and saved to expt_fractional_ood.parquet.",
        },
    )
    df = df[~df["is_fractional"]].reset_index(drop=True)

    unique_groups = df["chemsys"].nunique()
    if unique_groups < 2:
        raise ValueError(f"Need at least 2 unique chemsys groups to split, found {unique_groups}.")

    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    dev_idx, test_idx = next(splitter.split(df, groups=df["chemsys"]))

    dev_df = df.iloc[dev_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    dev_chemsys = set(dev_df["chemsys"].astype(str))
    test_chemsys = set(test_df["chemsys"].astype(str))
    overlap = dev_chemsys & test_chemsys
    if overlap:
        raise AssertionError(
            f"Zero-leakage violation: {len(overlap)} chemsys overlap between Dev and Test: {sorted(overlap)[:10]}"
        )

    split_random_vs_chemsys(df, test_size=test_size, random_state=random_state, outputs_dir=outputs_dir)

    sorted_test_chemsys = sorted(test_chemsys)
    pq.write_table(pa.Table.from_pandas(dev_df, preserve_index=False), out_dir / "dev_expt.parquet")
    pq.write_table(pa.Table.from_pandas(test_df, preserve_index=False), out_dir / "test_expt.parquet")
    (out_dir / "test_chemsys.json").write_text(
        json.dumps(sorted_test_chemsys, indent=2),
        encoding="utf-8",
    )
    return dev_df, test_df, sorted_test_chemsys


def main() -> None:
    parser = argparse.ArgumentParser(description="Create material-disjoint Dev/Test matminer splits.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--outputs-dir", default="outputs")
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    dev_df, test_df, test_chemsys = split_matminer_datasets(
        data_dir=args.data_dir,
        test_size=args.test_size,
        random_state=args.random_state,
        outputs_dir=args.outputs_dir,
    )
    print(
        f"Saved dev_expt.parquet ({len(dev_df)} rows), "
        f"test_expt.parquet ({len(test_df)} rows), "
        f"test_chemsys.json ({len(test_chemsys)} chemsys)."
    )


if __name__ == "__main__":
    main()
