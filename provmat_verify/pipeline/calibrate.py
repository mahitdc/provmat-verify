"""Stage 4 calibration: Test-disjoint empirical MP-JARVIS disagreement envelopes and dev decision calibration."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pymatgen.core import Composition

logger = logging.getLogger(__name__)


def _formula_to_chemsys(formulas: pd.Series) -> pd.Series:
    unique_vals = formulas.dropna().astype(str).unique()
    mapping = {f: Composition(f).chemical_system for f in unique_vals}
    return formulas.astype(str).map(mapping)


def update_data_limitations(
    outputs_dir: str | Path,
    key: str,
    entry: Any,
) -> Path:
    """Record explicit NOT_AVAILABLE / limitation metadata in outputs/data_limitations.json."""
    out_dir = Path(outputs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lim_path = out_dir / "data_limitations.json"
    existing: dict[str, Any] = {}
    if lim_path.exists():
        try:
            existing = json.loads(lim_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = {}
    existing[key] = entry
    lim_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    return lim_path


def _compute_robust_disagreement_stats(
    diffs: np.ndarray,
    quantile: float,
    clip_max: float,
    min_pairs: int = 30,
) -> dict[str, Any]:
    n_pairs = int(len(diffs))
    if n_pairs < min_pairs:
        return {
            "n_pairs": n_pairs,
            "min_pairs_required": int(min_pairs),
            "sufficient_calibration": False,
            "status": "INSUFFICIENT_CALIBRATION",
            "calibrated_tol": None,
        }

    abs_diffs = np.abs(diffs)
    raw_q = float(np.quantile(abs_diffs, quantile))
    clipped_tol = float(min(raw_q, clip_max))
    return {
        "n_pairs": n_pairs,
        "min_pairs_required": int(min_pairs),
        "sufficient_calibration": True,
        "status": "CALIBRATED",
        "mae": float(np.mean(abs_diffs)),
        "median": float(np.median(abs_diffs)),
        "q80": float(np.quantile(abs_diffs, 0.80)),
        "q90": float(np.quantile(abs_diffs, 0.90)),
        "q95": float(np.quantile(abs_diffs, 0.95)),
        "quantile_used": float(quantile),
        "raw_quantile_tol": raw_q,
        "clip_max": float(clip_max),
        "calibrated_tol": clipped_tol,
    }


def _exclude_semilocal_metal_pairs(
    sl_df: pd.DataFrame,
    metal_gap_threshold: float,
) -> tuple[pd.DataFrame, int, int]:
    """Exclude 0.0-vs-0.0 metal pairs where both PBE and OptB88vdW gaps <= metal_gap_threshold."""
    n_total = int(len(sl_df))
    if sl_df.empty:
        return sl_df, 0, 0
    nonmetal_mask = ~(
        (sl_df["mp_bandgap_pbe"] <= metal_gap_threshold)
        & (sl_df["jarvis_bandgap_optb88"] <= metal_gap_threshold)
    )
    filtered = sl_df[nonmetal_mask]
    return filtered, n_total, int(len(filtered))


def _stratify_by_structure_class(
    pairs_df: pd.DataFrame,
    col_mp: str,
    col_jv: str,
    quantile: float,
    clip_max: float,
    min_pairs: int,
    exclude_metals_thresh: Optional[float] = None,
) -> dict[str, Any]:
    if "struct_match_class" not in pairs_df.columns:
        return {}
    out: dict[str, Any] = {}
    for cls_name in ("exact", "equivalent"):
        sub = pairs_df[pairs_df["struct_match_class"] == cls_name]
        n_total = int(len(sub))
        if exclude_metals_thresh is not None and not sub.empty:
            sub, n_total, n_nonmetal = _exclude_semilocal_metal_pairs(sub, exclude_metals_thresh)
        else:
            n_nonmetal = n_total

        if sub.empty:
            stats = {
                "n_pairs": 0,
                "min_pairs_required": int(min_pairs),
                "sufficient_calibration": False,
                "status": "INSUFFICIENT_CALIBRATION",
                "calibrated_tol": None,
            }
        else:
            diffs = (sub[col_mp] - sub[col_jv]).to_numpy(dtype=float)
            stats = _compute_robust_disagreement_stats(diffs, quantile, clip_max, min_pairs=min_pairs)

        if exclude_metals_thresh is not None:
            stats["n_total_pairs"] = n_total
            stats["n_nonmetal_pairs"] = n_nonmetal
        out[cls_name] = stats
    return out


def calibrate_envelopes(
    data_dir: str | Path = "data",
    outputs_dir: str | Path = "outputs",
    min_pairs: int = 30,
    fe_quantile: float = 0.90,
    fe_clip_max: float = 0.40,
    bg_semilocal_quantile: float = 0.80,
    bg_semilocal_clip_max: float = 0.60,
    bg_higher_quantile: float = 0.90,
    bg_higher_clip_max: float = 0.60,
    metal_gap_threshold: float = 0.05,
    calibration_version: str = "v4.0",
    aligned_df: Optional[pd.DataFrame] = None,
    test_chemsys_list: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Estimate robust clipped per-property MP-JARVIS envelopes without Test leakage or silent fallbacks."""
    base_data = Path(data_dir)
    out_dir = Path(outputs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if test_chemsys_list is None:
        chemsys_path = base_data / "test_chemsys.json"
        if not chemsys_path.exists():
            raise FileNotFoundError(
                f"Missing {chemsys_path}. Run split_matminer.py before calibrate.py to guarantee zero leakage."
            )
        test_chemsys_list = json.loads(chemsys_path.read_text(encoding="utf-8"))

    test_chemsys = set(str(c) for c in test_chemsys_list)

    df = (
        aligned_df.copy()
        if aligned_df is not None
        else pq.read_table(base_data / "aligned_polymorphs.parquet").to_pandas()
    )
    if "chemsys" not in df.columns:
        df["chemsys"] = _formula_to_chemsys(df["reduced_formula"])

    # Strictly exclude all chemical systems present in Held-Out Test.
    calib_df = df[
        (df["structure_matched"] == True) & (~df["chemsys"].isin(test_chemsys))  # noqa: E712
    ].copy()

    calib_chemsys = set(calib_df["chemsys"].astype(str))
    overlap = calib_chemsys & test_chemsys
    if overlap:
        raise AssertionError(
            f"Zero-leakage violation: {len(overlap)} chemsys overlap between Calibration Pool and Test: {sorted(overlap)[:10]}"
        )

    fe_pairs = calib_df.dropna(subset=["mp_formation_e", "jarvis_formation_e"])
    fe_diffs = (fe_pairs["mp_formation_e"] - fe_pairs["jarvis_formation_e"]).to_numpy(dtype=float)
    fe_stats = _compute_robust_disagreement_stats(fe_diffs, fe_quantile, fe_clip_max, min_pairs=min_pairs)
    fe_by_struct = _stratify_by_structure_class(
        fe_pairs, "mp_formation_e", "jarvis_formation_e", fe_quantile, fe_clip_max, min_pairs
    )

    sl_all = calib_df.dropna(subset=["mp_bandgap_pbe", "jarvis_bandgap_optb88"])
    sl_nonmetal, sl_n_total, sl_n_nonmetal = _exclude_semilocal_metal_pairs(sl_all, metal_gap_threshold)
    sl_diffs = (sl_nonmetal["mp_bandgap_pbe"] - sl_nonmetal["jarvis_bandgap_optb88"]).to_numpy(dtype=float)
    sl_stats = _compute_robust_disagreement_stats(
        sl_diffs, bg_semilocal_quantile, bg_semilocal_clip_max, min_pairs=min_pairs
    )
    sl_stats["n_total_pairs"] = sl_n_total
    sl_stats["n_nonmetal_pairs"] = sl_n_nonmetal
    sl_by_struct = _stratify_by_structure_class(
        sl_all,
        "mp_bandgap_pbe",
        "jarvis_bandgap_optb88",
        bg_semilocal_quantile,
        bg_semilocal_clip_max,
        min_pairs,
        exclude_metals_thresh=metal_gap_threshold,
    )

    # Higher-rung band gap: requires >= min_pairs comparable pairs across higher-rung sources.
    if "mp_bandgap_r2scan" in calib_df.columns:
        hr_pairs = calib_df.dropna(subset=["mp_bandgap_r2scan", "jarvis_bandgap_mbj"])
    else:
        hr_pairs = calib_df.iloc[0:0]

    if len(hr_pairs) > 0:
        hr_diffs = (hr_pairs["mp_bandgap_r2scan"] - hr_pairs["jarvis_bandgap_mbj"]).to_numpy(dtype=float)
        hr_stats = _compute_robust_disagreement_stats(
            hr_diffs, bg_higher_quantile, bg_higher_clip_max, min_pairs=min_pairs
        )
    else:
        hr_stats = {
            "n_pairs": 0,
            "min_pairs_required": int(min_pairs),
            "sufficient_calibration": False,
            "status": "INSUFFICIENT_CALIBRATION",
            "calibrated_tol": None,
        }
        update_data_limitations(
            out_dir,
            "band_gap_higher_rung_calibration",
            "NOT_AVAILABLE: mp_bandgap_r2scan absent in MP summary API, leaving 0 comparable higher-rung pairs against JARVIS TB-mBJ (< min_pairs); TB-mBJ is recorded as supplementary evidence while semilocal envelopes gate band-gap checks.",
        )

    envelopes = {
        "calibration_version": calibration_version,
        "min_pairs": int(min_pairs),
        "metal_gap_threshold": float(metal_gap_threshold),
        "n_calibration_chemsys": len(calib_chemsys),
        "n_test_chemsys_excluded": len(test_chemsys),
        "formation_energy": fe_stats,
        "band_gap_semilocal": sl_stats,
        "band_gap_higher_rung": hr_stats,
        "stratified_by_structure_class": {
            "formation_energy": fe_by_struct,
            "band_gap_semilocal": sl_by_struct,
        },
        "stratified_by_functional_rung": {
            "formation_energy_mp2020_vs_optb88": fe_stats,
            "band_gap_semilocal_pbe_vs_optb88": sl_stats,
            "band_gap_higher_rung_tbmbj": hr_stats,
        },
    }

    logger.info("Calibrated envelopes (test-disjoint): %s", json.dumps(envelopes))
    print(
        "[calibrate] formation_energy:",
        f"n={fe_stats['n_pairs']}, status={fe_stats['status']}, calibrated_tol={fe_stats['calibrated_tol']}",
    )
    print(
        "[calibrate] band_gap_semilocal:",
        f"n_total_pairs={sl_n_total}, n_nonmetal_pairs={sl_n_nonmetal}, "
        f"status={sl_stats['status']}, calibrated_tol={sl_stats['calibrated_tol']}",
    )
    print(
        "[calibrate] band_gap_higher_rung:",
        f"n={hr_stats['n_pairs']}, status={hr_stats['status']}, calibrated_tol={hr_stats['calibrated_tol']}",
    )

    (out_dir / "calibrated_envelopes.json").write_text(
        json.dumps(envelopes, indent=2),
        encoding="utf-8",
    )
    return envelopes


def calibrate_dev_decision_multiplier(
    dev_claims: list[Any],
    dev_gt: list[str],
    verify_fn: Callable[[Any, float], str],
    test_chemsys_list: Optional[list[str]] = None,
    data_dir: str | Path = "data",
    outputs_dir: str | Path = "outputs",
    candidate_multipliers: Sequence[float] = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0),
    target_far: float = 0.10,
    min_dev_coverage: float = 0.30,
    envelopes: Optional[dict[str, Any]] = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Select the smallest multiplier keeping dev FAR <= target_far AND dev_coverage >= min_dev_coverage."""
    base_data = Path(data_dir)
    out_dir = Path(outputs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if test_chemsys_list is None and (base_data / "test_chemsys.json").exists():
        test_chemsys_list = json.loads((base_data / "test_chemsys.json").read_text(encoding="utf-8"))

    if test_chemsys_list is not None:
        dev_chemsys = {str(c.chemsys) for c in dev_claims}
        overlap = dev_chemsys & set(str(x) for x in test_chemsys_list)
        if overlap:
            raise AssertionError(
                f"Zero-leakage violation in dev decision calibration: {sorted(overlap)[:10]}"
            )

    if len(dev_claims) != len(dev_gt):
        raise ValueError("dev_claims and dev_gt must have equal length.")

    sweep_rows: list[dict[str, Any]] = []
    n_true = sum(1 for y in dev_gt if y == "Supported")

    for mult in candidate_multipliers:
        preds = [verify_fn(claim, float(mult)) for claim in dev_claims]
        false_acc = sum(
            1 for p, y in zip(preds, dev_gt) if y == "Supported" and p == "Contradicted"
        )
        far = (false_acc / n_true) if n_true > 0 else 0.0
        n_answered = sum(1 for p in preds if p != "Unverifiable")
        cov = (n_answered / len(preds)) if preds else 0.0
        sweep_rows.append(
            {
                "multiplier": float(mult),
                "dev_far": float(far),
                "dev_coverage": float(cov),
                "meets_target_far": bool(far <= target_far),
                "meets_min_coverage": bool(cov >= min_dev_coverage),
                "meets_constraints": bool(far <= target_far and cov >= min_dev_coverage),
            }
        )

    qualifying = [r for r in sweep_rows if r["meets_constraints"]]
    if not qualifying:
        raise RuntimeError(
            f"Dev decision calibration failed: no candidate multiplier achieved "
            f"dev_far <= {target_far:.3f} AND dev_coverage >= {min_dev_coverage:.3f}. "
            f"Sweep results: {json.dumps(sweep_rows)}"
        )

    chosen = min(qualifying, key=lambda r: r["multiplier"])
    frozen = {
        "seed": int(seed),
        "calibration_version": (envelopes or {}).get("calibration_version", "v4.0"),
        "target_far": float(target_far),
        "min_dev_coverage": float(min_dev_coverage),
        "chosen_multiplier": float(chosen["multiplier"]),
        "dev_far_achieved": float(chosen["dev_far"]),
        "dev_coverage_achieved": float(chosen["dev_coverage"]),
        "meets_constraints": True,
        "dev_n_claims": len(dev_claims),
        "dev_n_true": n_true,
        "sweep": sweep_rows,
    }
    (out_dir / "frozen_params.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")
    return frozen


def load_calibrated_envelopes(path: str | Path = "outputs/calibrated_envelopes.json") -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_frozen_params(path: str | Path = "outputs/frozen_params.json") -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate test-disjoint MP-JARVIS envelopes.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--outputs-dir", default="outputs")
    parser.add_argument("--min-pairs", type=int, default=30)
    parser.add_argument("--fe-quantile", type=float, default=0.90)
    parser.add_argument("--fe-clip-max", type=float, default=0.40)
    parser.add_argument("--bg-semilocal-quantile", type=float, default=0.80)
    parser.add_argument("--bg-semilocal-clip-max", type=float, default=0.60)
    parser.add_argument("--bg-higher-quantile", type=float, default=0.90)
    parser.add_argument("--bg-higher-clip-max", type=float, default=0.60)
    parser.add_argument("--metal-gap-threshold", type=float, default=0.05)
    args = parser.parse_args()

    result = calibrate_envelopes(
        data_dir=args.data_dir,
        outputs_dir=args.outputs_dir,
        min_pairs=args.min_pairs,
        fe_quantile=args.fe_quantile,
        fe_clip_max=args.fe_clip_max,
        bg_semilocal_quantile=args.bg_semilocal_quantile,
        bg_semilocal_clip_max=args.bg_semilocal_clip_max,
        bg_higher_quantile=args.bg_higher_quantile,
        bg_higher_clip_max=args.bg_higher_clip_max,
        metal_gap_threshold=args.metal_gap_threshold,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
