"""Step 11: Stratified error-slice evaluation with chemical-system bootstrap CIs."""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

import pandas as pd

from provmat_verify.eval.metrics import bootstrap_metrics_by_chemsys, compute_verification_metrics
from provmat_verify.schemas import ClaimRecord, PolymorphRecord, VerificationResult, Verdict


def evaluate_error_slices(
    claims: Sequence[ClaimRecord],
    results: Sequence[VerificationResult],
    ground_truth: Sequence[Verdict],
    polymorph_index: Mapping[str, list[PolymorphRecord]],
    calib_chemsys: Optional[set[str]] = None,
    n_boot: int = 500,
    seed: int = 42,
) -> pd.DataFrame:
    """Evaluate 6 required diagnostic slices with counts and chemsys-clustered bootstrap CIs."""
    if not (len(claims) == len(results) == len(ground_truth)):
        raise ValueError("claims, results, and ground_truth must have equal length.")

    slice_indices: dict[str, list[int]] = {
        "unseen_chemsys": [],
        "unseen_polymorphs": [],
        "missing_records": [],
        "conflicting_methods": [],
        "incorrect_units": [],
        "incomplete_provenance": [],
    }

    for idx, (claim, res) in enumerate(zip(claims, results)):
        records = polymorph_index.get(claim.reduced_formula, [])

        if calib_chemsys is not None and claim.chemsys not in calib_chemsys:
            slice_indices["unseen_chemsys"].append(idx)

        has_matched_poly = any(r.structure_matched for r in records)
        if not records or not has_matched_poly or res.reason_code == "PHASE_NOT_FOUND":
            slice_indices["unseen_polymorphs"].append(idx)

        if res.reason_code == "DB_MISS":
            slice_indices["missing_records"].append(idx)

        if claim.claimed_method == "expt" or res.reason_code in {"POLYMORPH_CONFLICT", "HIGH_SPREAD"}:
            slice_indices["conflicting_methods"].append(idx)

        if (claim.property == "formation_energy" and claim.unit_basis == "unspecified") or "unit" in claim.claim_id:
            slice_indices["incorrect_units"].append(idx)

        if (
            res.reason_code == "PROVENANCE_INCOMPATIBLE"
            or any(v in {"low", "unknown", "conditional"} for v in res.provenance_compat.values())
        ):
            slice_indices["incomplete_provenance"].append(idx)

    rows: list[dict[str, Any]] = []
    for slice_name, idxs in slice_indices.items():
        if not idxs:
            rows.append(
                {
                    "slice": slice_name,
                    "n": 0,
                    "far": 0.0,
                    "recall": 0.0,
                    "precision_contradicted": 0.0,
                    "coverage": 0.0,
                    "risk": 0.0,
                }
            )
            continue
        s_preds = [results[i].verdict for i in idxs]
        s_gt = [ground_truth[i] for i in idxs]
        s_sys = [claims[i].chemsys for i in idxs]
        m = compute_verification_metrics(s_preds, s_gt)
        cis = bootstrap_metrics_by_chemsys(s_preds, s_gt, s_sys, n_boot=n_boot, seed=seed)
        rows.append(
            {
                "slice": slice_name,
                "n": len(idxs),
                **m,
                **cis,
            }
        )

    return pd.DataFrame(rows)
