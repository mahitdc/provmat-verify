"""5-stage verification pipeline for ProvMat-Verify."""

from provmat_verify.pipeline.calibrate import (
    calibrate_dev_decision_multiplier,
    calibrate_envelopes,
    load_calibrated_envelopes,
    load_frozen_params,
)
from provmat_verify.pipeline.evidence import build_evidence_record, write_evidence_report
from provmat_verify.pipeline.extract import (
    build_claim_record,
    convert_to_ev,
    extract_claims,
    normalize_formula,
)
from provmat_verify.pipeline.invariants import check_hard_invariants, check_scope_gate
from provmat_verify.pipeline.provenance import assess_provenance_compatibility
from provmat_verify.pipeline.verifier import verify_claim

__all__ = [
    "assess_provenance_compatibility",
    "build_claim_record",
    "build_evidence_record",
    "calibrate_dev_decision_multiplier",
    "calibrate_envelopes",
    "check_hard_invariants",
    "check_scope_gate",
    "convert_to_ev",
    "extract_claims",
    "load_calibrated_envelopes",
    "load_frozen_params",
    "normalize_formula",
    "verify_claim",
    "write_evidence_report",
]
