"""Evaluation suite: controlled benchmarks, slices, natural LLM prose audit, and metrics."""

from provmat_verify.eval.controlled_suite import (
    ControlledExample,
    build_controlled_suite,
    run_controlled_evaluation,
)
from provmat_verify.eval.metrics import (
    accept_either_frame_oracle,
    bootstrap_metrics_by_chemsys,
    compute_method_aurc,
    compute_risk_coverage_curve,
    compute_verification_metrics,
)
from provmat_verify.eval.natural_llm_audit import (
    compute_adjudication_agreement,
    export_manual_audit_sheet,
    generate_natural_llm_claims,
)
from provmat_verify.eval.slices import evaluate_error_slices

__all__ = [
    "ControlledExample",
    "accept_either_frame_oracle",
    "bootstrap_metrics_by_chemsys",
    "build_controlled_suite",
    "compute_adjudication_agreement",
    "compute_method_aurc",
    "compute_risk_coverage_curve",
    "compute_verification_metrics",
    "evaluate_error_slices",
    "export_manual_audit_sheet",
    "generate_natural_llm_claims",
    "run_controlled_evaluation",
]
