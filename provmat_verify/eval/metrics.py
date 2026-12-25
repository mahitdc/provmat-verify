"""Evaluation metrics: FAR, Recall, Precision(Contradicted), Risk-Coverage, AURC, Bootstrap CIs, Oracle."""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from provmat_verify.pipeline.verifier import verify_claim
from provmat_verify.schemas import ClaimRecord, PolymorphRecord, VerificationResult, Verdict


def compute_verification_metrics(
    predictions: Sequence[Verdict],
    ground_truth: Sequence[Verdict],
) -> dict[str, float]:
    """Compute FAR, Recall, Precision(Contradicted/Supported), False-Support, Coverage, Selective Acc."""
    if len(predictions) != len(ground_truth):
        raise ValueError(f"Length mismatch: {len(predictions)} predictions vs {len(ground_truth)} labels.")
    n_total = len(predictions)
    if n_total == 0:
        return {
            "n_total": 0.0,
            "far": 0.0,
            "recall": 0.0,
            "precision_contradicted": 0.0,
            "precision_supported": 0.0,
            "false_support_rate": 0.0,
            "coverage": 0.0,
            "selective_accuracy": 0.0,
            "risk": 0.0,
            "abstain_rate": 0.0,
        }

    n_true = sum(1 for y in ground_truth if y == "Supported")
    n_false_gt = sum(1 for y in ground_truth if y == "Contradicted")
    n_pred_contra = sum(1 for p in predictions if p == "Contradicted")
    n_pred_sup = sum(1 for p in predictions if p == "Supported")

    false_accusations = sum(
        1 for pred, y in zip(predictions, ground_truth) if y == "Supported" and pred == "Contradicted"
    )
    detected_hallucinations = sum(
        1 for pred, y in zip(predictions, ground_truth) if y == "Contradicted" and pred == "Contradicted"
    )
    correct_supports = sum(
        1 for pred, y in zip(predictions, ground_truth) if y == "Supported" and pred == "Supported"
    )
    false_supports = sum(
        1 for pred, y in zip(predictions, ground_truth) if y == "Contradicted" and pred == "Supported"
    )

    answered_indices = [i for i, pred in enumerate(predictions) if pred != "Unverifiable"]
    n_answered = len(answered_indices)
    correct_answered = sum(1 for i in answered_indices if predictions[i] == ground_truth[i])

    far = false_accusations / n_true if n_true > 0 else 0.0
    recall = detected_hallucinations / n_false_gt if n_false_gt > 0 else 0.0
    precision_contra = detected_hallucinations / n_pred_contra if n_pred_contra > 0 else 0.0
    precision_sup = correct_supports / n_pred_sup if n_pred_sup > 0 else 0.0
    false_support_rate = false_supports / n_false_gt if n_false_gt > 0 else 0.0
    coverage = n_answered / n_total
    selective_acc = correct_answered / n_answered if n_answered > 0 else 1.0

    return {
        "n_total": float(n_total),
        "far": float(far),
        "recall": float(recall),
        "precision_contradicted": float(precision_contra),
        "precision_supported": float(precision_sup),
        "false_support_rate": float(false_support_rate),
        "coverage": float(coverage),
        "selective_accuracy": float(selective_acc),
        "risk": float(1.0 - selective_acc),
        "abstain_rate": float(1.0 - coverage),
    }


def bootstrap_metrics_by_chemsys(
    predictions: Sequence[Verdict],
    ground_truth: Sequence[Verdict],
    chemsys: Sequence[str],
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Compute cluster-bootstrap confidence intervals resampled by chemical system."""
    if not (len(predictions) == len(ground_truth) == len(chemsys)):
        raise ValueError("predictions, ground_truth, and chemsys must have equal length.")

    point = compute_verification_metrics(predictions, ground_truth)
    metric_keys = (
        "far",
        "recall",
        "precision_contradicted",
        "precision_supported",
        "false_support_rate",
        "coverage",
        "selective_accuracy",
        "risk",
    )

    if len(predictions) == 0 or n_boot <= 0:
        out: dict[str, float] = {}
        for k in metric_keys:
            out[f"{k}_ci_low"] = point[k]
            out[f"{k}_ci_high"] = point[k]
        return out

    groups_map: dict[str, list[int]] = {}
    for idx, sys_name in enumerate(chemsys):
        groups_map.setdefault(str(sys_name), []).append(idx)
    group_lists = list(groups_map.values())
    n_groups = len(group_lists)

    if n_groups < 2:
        out = {}
        for k in metric_keys:
            out[f"{k}_ci_low"] = point[k]
            out[f"{k}_ci_high"] = point[k]
        return out

    rng = np.random.default_rng(seed)
    boot_vals: dict[str, list[float]] = {k: [] for k in metric_keys}

    for _ in range(n_boot):
        sampled_group_ids = rng.integers(0, n_groups, size=n_groups)
        sampled_indices: list[int] = []
        for g_idx in sampled_group_ids:
            sampled_indices.extend(group_lists[int(g_idx)])

        b_preds = [predictions[i] for i in sampled_indices]
        b_gt = [ground_truth[i] for i in sampled_indices]
        b_m = compute_verification_metrics(b_preds, b_gt)

        n_true = sum(1 for y in b_gt if y == "Supported")
        n_false = sum(1 for y in b_gt if y == "Contradicted")
        n_pred_contra = sum(1 for p in b_preds if p == "Contradicted")
        n_pred_sup = sum(1 for p in b_preds if p == "Supported")
        n_answered = sum(1 for p in b_preds if p != "Unverifiable")

        if n_true > 0:
            boot_vals["far"].append(b_m["far"])
        if n_false > 0:
            boot_vals["recall"].append(b_m["recall"])
            boot_vals["false_support_rate"].append(b_m["false_support_rate"])
        if n_pred_contra > 0:
            boot_vals["precision_contradicted"].append(b_m["precision_contradicted"])
        if n_pred_sup > 0:
            boot_vals["precision_supported"].append(b_m["precision_supported"])
        boot_vals["coverage"].append(b_m["coverage"])
        if n_answered > 0:
            boot_vals["selective_accuracy"].append(b_m["selective_accuracy"])
            boot_vals["risk"].append(b_m["risk"])

    alpha = (1.0 - ci) / 2.0
    out = {"n_chemsys_clusters": float(n_groups)}
    for k in metric_keys:
        vals = boot_vals[k]
        if vals:
            out[f"{k}_ci_low"] = float(np.quantile(vals, alpha))
            out[f"{k}_ci_high"] = float(np.quantile(vals, 1.0 - alpha))
        else:
            out[f"{k}_ci_low"] = point[k]
            out[f"{k}_ci_high"] = point[k]
    return out


def compute_risk_coverage_curve(
    confidence_scores: Sequence[float],
    is_correct: Sequence[bool],
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute Risk-Coverage curve and Area Under Risk-Coverage Curve (AURC)."""
    if len(confidence_scores) != len(is_correct):
        raise ValueError("confidence_scores and is_correct must have equal length.")
    n = len(confidence_scores)
    if n == 0:
        return np.array([]), np.array([]), 0.0

    order = np.argsort(-np.asarray(confidence_scores, dtype=float))
    sorted_correct = np.asarray(is_correct, dtype=float)[order]
    cum_correct = np.cumsum(sorted_correct)
    ranks = np.arange(1, n + 1, dtype=float)
    coverages = ranks / float(n)
    risks = 1.0 - (cum_correct / ranks)
    trapezoid_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    aurc = float(trapezoid_fn(risks, coverages))
    return coverages, risks, aurc


def score_verification_confidence(
    claim: ClaimRecord,
    result: VerificationResult,
) -> float:
    """Derive a deterministic, experiment-free confidence score in [0, 1] for Risk-Coverage & matched coverage."""
    if result.verdict == "Unverifiable":
        return 0.0
    if result.confidence is not None:
        return float(max(0.0, min(1.0, result.confidence)))
    if result.reason_code == "HARD_INVARIANT":
        return 1.0
    if claim.norm_value_ev is None or not result.envelope_bounds:
        return 0.5

    distances: list[float] = []
    for low, high in result.envelope_bounds.values():
        if low is None or high is None:
            continue
        width = max(high - low, 1e-6)
        if result.verdict == "Supported":
            margin = min(claim.norm_value_ev - low, high - claim.norm_value_ev)
            distances.append(max(0.0, min(1.0, 0.5 + margin / width)))
        else:
            excess = max(low - claim.norm_value_ev, claim.norm_value_ev - high, 0.0)
            distances.append(max(0.5, min(1.0, 0.5 + excess / width)))
    if not distances:
        return 0.6
    return float(min(distances) if result.verdict == "Supported" else max(distances))


def compute_method_aurc(
    claims: Sequence[ClaimRecord],
    results: Sequence[VerificationResult],
    ground_truth: Sequence[Verdict],
) -> tuple[float, list[dict[str, float]]]:
    """Compute AURC and risk-coverage curve points from VerificationResult objects."""
    if not results:
        return 0.0, []
    scores = [score_verification_confidence(c, r) for c, r in zip(claims, results)]
    is_correct = [r.verdict == gt for r, gt in zip(results, ground_truth)]
    covs, risks, aurc = compute_risk_coverage_curve(scores, is_correct)
    curve = [
        {"coverage": float(c), "risk": float(rk)}
        for c, rk in zip(covs.tolist(), risks.tolist())
    ]
    return aurc, curve


def accept_either_frame_oracle(
    claim: ClaimRecord,
    expt_value_ev: Optional[float],
    polymorph_index: Mapping[str, list[PolymorphRecord]],
    expt_tol_ev: float = 0.05,
    envelopes: Optional[dict[str, Any]] = None,
    config: Optional[dict[str, Any]] = None,
) -> VerificationResult:
    """Diagnostic upper-bound ceiling only: accepts if claim matches held-out expt OR DFT envelope."""
    dft_res = verify_claim(claim, polymorph_index, envelopes=envelopes, config=config)
    if claim.norm_value_ev is None or expt_value_ev is None:
        return dft_res

    expt_match = abs(claim.norm_value_ev - expt_value_ev) <= expt_tol_ev
    if expt_match or dft_res.verdict == "Supported":
        return VerificationResult(
            claim_id=claim.claim_id,
            verdict="Supported",
            reason_code="ORACLE_ACCEPT_EITHER_FRAME",
            candidate_polymorphs=dft_res.candidate_polymorphs,
            per_polymorph_verdicts=dft_res.per_polymorph_verdicts,
            envelope_bounds={**dft_res.envelope_bounds, "expt_oracle": (expt_value_ev - expt_tol_ev, expt_value_ev + expt_tol_ev)},
        )

    if dft_res.verdict == "Contradicted":
        return dft_res

    return VerificationResult(
        claim_id=claim.claim_id,
        verdict="Contradicted",
        reason_code="ORACLE_EXPT_CONTRADICTED",
        candidate_polymorphs=dft_res.candidate_polymorphs,
        per_polymorph_verdicts=dft_res.per_polymorph_verdicts,
        envelope_bounds={"expt_oracle": (expt_value_ev - expt_tol_ev, expt_value_ev + expt_tol_ev)},
    )


def compute_matched_coverage_metrics(
    claims: Sequence[ClaimRecord],
    results_by_method: Mapping[str, Sequence[VerificationResult]],
    ground_truth: Sequence[Verdict],
    chemsys: Sequence[str],
    target_method: str = "provmat_verify",
    n_boot: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """Compare all methods at target_method's exact coverage budget via confidence ranking + common-answered slice."""
    target_results = results_by_method[target_method]
    n_total = len(claims)
    target_answered = [i for i, r in enumerate(target_results) if r.verdict != "Unverifiable"]
    target_k = len(target_answered)
    target_cov = (target_k / n_total) if n_total else 0.0

    rows: list[dict[str, Any]] = []
    for method_name, res_list in results_by_method.items():
        if method_name == target_method:
            matched_preds = [r.verdict for r in res_list]
        else:
            answered_scored = [
                (score_verification_confidence(claims[i], res_list[i]), -i, i)
                for i in range(n_total)
                if res_list[i].verdict != "Unverifiable"
            ]
            answered_scored.sort(reverse=True)
            keep_idxs = {item[2] for item in answered_scored[:target_k]}
            matched_preds = [
                res_list[i].verdict if i in keep_idxs else "Unverifiable"
                for i in range(n_total)
            ]

        m_matched = compute_verification_metrics(matched_preds, ground_truth)
        cis_matched = bootstrap_metrics_by_chemsys(matched_preds, ground_truth, chemsys, n_boot=n_boot, seed=seed)

        # Also evaluate directly on ProvMat-Verify's exact answered subset (n = target_k).
        sub_preds = [res_list[i].verdict for i in target_answered]
        sub_gt = [ground_truth[i] for i in target_answered]
        sub_sys = [chemsys[i] for i in target_answered]
        m_sub = compute_verification_metrics(sub_preds, sub_gt)
        cis_sub = bootstrap_metrics_by_chemsys(sub_preds, sub_gt, sub_sys, n_boot=n_boot, seed=seed)

        rows.append(
            {
                "method": method_name,
                "target_coverage": float(target_cov),
                "matched_n_answered": int(sum(1 for p in matched_preds if p != "Unverifiable")),
                **m_matched,
                **cis_matched,
                "common_subset_n": int(len(target_answered)),
                "common_subset_far": float(m_sub["far"]),
                "common_subset_far_ci_low": float(cis_sub["far_ci_low"]),
                "common_subset_far_ci_high": float(cis_sub["far_ci_high"]),
                "common_subset_recall": float(m_sub["recall"]),
                "common_subset_precision_contradicted": float(m_sub["precision_contradicted"]),
                "common_subset_precision_supported": float(m_sub["precision_supported"]),
                "common_subset_selective_accuracy": float(m_sub["selective_accuracy"]),
            }
        )
    return pd.DataFrame(rows)


def get_confidence_scoring_spec() -> list[dict[str, Any]]:
    """Return exact per-method confidence score definitions and confirm zero use of expt_value_ev."""
    return [
        {
            "method_group": "Interval methods (ProvMat-Verify, A1, A1b, A2, A2b, A3, A4, A5, B1-MP, B1-JARVIS, B2)",
            "formula": "Unverifiable->0.0; HARD_INVARIANT->1.0; Supported->min(1,0.5+min(v-low,high-v)/width); Contradicted->min(1,0.5+max(low-v,v-high)/width)",
            "uses_expt_value": False,
        },
        {
            "method_group": "B3: Numeric SC (b3_numeric_sc)",
            "formula": "Unverifiable->0.0; Supported->0.5+0.5*(agreement-th_high)/(1-th_high); Contradicted->0.5+0.5*(th_low-agreement)/th_low (from greedy vs sample numerics only)",
            "uses_expt_value": False,
        },
        {
            "method_group": "B3: SelfCheck-NLI (b3_selfcheck_nli)",
            "formula": "Unverifiable->0.0; Contradicted->0.5+0.5*(p_contra-th_high)/(1-th_high); Supported->0.5+0.5*(th_low-p_contra)/th_low (from DeBERTa NLI over samples only)",
            "uses_expt_value": False,
        },
        {
            "method_group": "B4: Retrieval Sim. (b4_retrieval_semantic)",
            "formula": "Unverifiable->0.0; Supported->0.5+0.5*(max_sim-sim_high)/(1-sim_high); Contradicted->0.5+0.5*(sim_low-max_sim)/sim_low (from MiniLM cosine vs DB text only)",
            "uses_expt_value": False,
        },
        {
            "method_group": "B5: HalluMat-style (b5_hallumat_style)",
            "formula": "Unverifiable->0.0; Supported->0.5+0.5*(combined_support-sup_high)/(1-sup_high); Contradicted->0.5+0.5*max((db_contra-contra_high)/(1-contra_high),(sup_low-combined_support)/sup_low) (from SC+MiniLM+DeBERTa only)",
            "uses_expt_value": False,
        },
    ]
