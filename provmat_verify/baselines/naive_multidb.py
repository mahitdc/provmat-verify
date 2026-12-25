"""Naive multi-DB baseline (B2) and ProvMat-Verify ablations (A1-A5)."""

from __future__ import annotations

from typing import Any, Literal, Mapping, Optional

from provmat_verify.pipeline.invariants import check_hard_invariants, check_scope_gate
from provmat_verify.pipeline.verifier import _is_accessible, _match_pinned_phase, verify_claim
from provmat_verify.schemas import ClaimRecord, PolymorphRecord, VerificationResult, Verdict


def _collect_all_values(records: list[PolymorphRecord], prop: str) -> list[float]:
    vals: list[float] = []
    for rec in records:
        if prop == "formation_energy":
            for v in (rec.mp_formation_e, rec.jarvis_formation_e):
                if v is not None:
                    vals.append(float(v))
        else:
            for v in (
                rec.jarvis_bandgap_mbj,
                rec.mp_bandgap_pbe,
                rec.jarvis_bandgap_optb88,
            ):
                if v is not None:
                    vals.append(float(v))
    return vals


def verify_naive_multidb(
    claim: ClaimRecord,
    polymorph_index: Mapping[str, list[PolymorphRecord]],
    tol_fe: float = 0.10,
    tol_bg: float = 0.30,
) -> VerificationResult:
    """Baseline B2: Combined MP + JARVIS with fixed tolerance, no polymorph separation, no abstention."""
    if claim.norm_value_ev is None:
        return VerificationResult(
            claim_id=claim.claim_id,
            verdict="Unverifiable",
            reason_code="AMBIGUOUS_UNIT_BASIS",
            candidate_polymorphs=[],
            per_polymorph_verdicts={},
            envelope_bounds={},
        )

    records = polymorph_index.get(claim.reduced_formula, [])
    vals = _collect_all_values(records, claim.property)
    if not vals:
        return VerificationResult(
            claim_id=claim.claim_id,
            verdict="Unverifiable",
            reason_code="DB_MISS",
            candidate_polymorphs=[],
            per_polymorph_verdicts={},
            envelope_bounds={},
        )

    tol = tol_fe if claim.property == "formation_energy" else tol_bg
    low = min(vals) - tol
    high = max(vals) + tol
    if claim.property == "band_gap":
        low = max(0.0, low)

    supported = low <= claim.norm_value_ev <= high
    verdict: Verdict = "Supported" if supported else "Contradicted"
    keys = [r.polymorph_key for r in records]
    return VerificationResult(
        claim_id=claim.claim_id,
        verdict=verdict,
        reason_code="NAIVE_MULTIDB_PASS" if supported else "NAIVE_MULTIDB_FAIL",
        candidate_polymorphs=keys,
        per_polymorph_verdicts={"merged_all": verdict},
        envelope_bounds={"merged_all": (low, high)},
    )


def verify_ablation_no_provenance(
    claim: ClaimRecord,
    polymorph_index: Mapping[str, list[PolymorphRecord]],
    envelopes: Optional[dict[str, Any]] = None,
    config: Optional[dict[str, Any]] = None,
    decision_multiplier: float = 1.0,
) -> VerificationResult:
    """Ablation A1: ProvMat-Verify without provenance compatibility gating."""
    return verify_claim(
        claim,
        polymorph_index,
        envelopes=envelopes,
        config=config,
        decision_multiplier=decision_multiplier,
        enforce_provenance=False,
    )


def verify_ablation_functional_guard(
    claim: ClaimRecord,
    polymorph_index: Mapping[str, list[PolymorphRecord]],
    envelopes: Optional[dict[str, Any]] = None,
    config: Optional[dict[str, Any]] = None,
    decision_multiplier: float = 1.0,
) -> VerificationResult:
    """Functional-guard ablation: drops functional-rung gap guards, spread checks, and provenance tags."""
    cfg = config or {}
    align_cfg = cfg.get("alignment", {})
    cal_cfg = cfg.get("calibration", {})

    inv_hit = check_hard_invariants(claim)
    if inv_hit is not None:
        return VerificationResult(claim.claim_id, inv_hit[0], inv_hit[1], [], {}, {})
    scope_hit = check_scope_gate(claim)
    if scope_hit is not None:
        return VerificationResult(claim.claim_id, scope_hit[0], scope_hit[1], [], {}, {})
    if claim.norm_value_ev is None:
        return VerificationResult(claim.claim_id, "Unverifiable", "AMBIGUOUS_UNIT_BASIS", [], {}, {})

    records = polymorph_index.get(claim.reduced_formula, [])
    if not records:
        return VerificationResult(claim.claim_id, "Unverifiable", "DB_MISS", [], {}, {})

    tau_hull = float(align_cfg.get("tau_hull", 0.10))
    if claim.phase is not None:
        candidates = [r for r in records if _match_pinned_phase(claim.phase, r)]
        if not candidates:
            return VerificationResult(claim.claim_id, "Unverifiable", "PHASE_NOT_FOUND", [], {}, {})
    else:
        candidates = [r for r in records if _is_accessible(r, tau_hull=tau_hull)]
        if not candidates:
            return VerificationResult(claim.claim_id, "Unverifiable", "DB_MISS", [], {}, {})

    env = envelopes or {}
    if claim.property == "formation_energy":
        sec = env.get("formation_energy", {})
    else:
        sec = env.get("band_gap_semilocal", {})
    raw_tol = sec.get("calibrated_tol") if isinstance(sec, dict) and sec.get("sufficient_calibration") is not False else None
    if raw_tol is None:
        return VerificationResult(claim.claim_id, "Unverifiable", "INSUFFICIENT_CALIBRATION", [], {}, {})
    tol = float(raw_tol) * float(decision_multiplier)

    per_verdicts: dict[str, Verdict] = {}
    bounds: dict[str, tuple[Optional[float], Optional[float]]] = {}
    per_reasons: dict[str, str] = {}
    for rec in candidates:
        vals = _collect_all_values([rec], claim.property)
        if not vals:
            per_verdicts[rec.polymorph_key] = "Unverifiable"
            per_reasons[rec.polymorph_key] = "MISSING_PROPERTY"
            bounds[rec.polymorph_key] = (None, None)
            continue
        low = min(vals) - tol
        high = max(vals) + tol
        if claim.property == "band_gap":
            low = max(0.0, low)
        bounds[rec.polymorph_key] = (low, high)
        if low <= claim.norm_value_ev <= high:
            per_verdicts[rec.polymorph_key] = "Supported"
            per_reasons[rec.polymorph_key] = "IN_ENVELOPE"
        else:
            per_verdicts[rec.polymorph_key] = "Contradicted"
            per_reasons[rec.polymorph_key] = "OUT_OF_ENVELOPE"

    verdict_vals = list(per_verdicts.values())
    keys = [r.polymorph_key for r in candidates]
    if all(v == "Supported" for v in verdict_vals):
        return VerificationResult(claim.claim_id, "Supported", "CONSENSUS_SUPPORTED", keys, per_verdicts, bounds)
    complete = all(r != "MISSING_PROPERTY" for r in per_reasons.values())
    if all(v == "Contradicted" for v in verdict_vals) and complete:
        return VerificationResult(claim.claim_id, "Contradicted", "CONSENSUS_CONTRADICTED", keys, per_verdicts, bounds)
    code = "POLYMORPH_CONFLICT" if len(set(verdict_vals)) > 1 else "MISSING_PROPERTY"
    return VerificationResult(claim.claim_id, "Unverifiable", code, keys, per_verdicts, bounds)


def verify_multidb_phase_agnostic(
    claim: ClaimRecord,
    polymorph_index: Mapping[str, list[PolymorphRecord]],
    envelopes: Optional[dict[str, Any]] = None,
    config: Optional[dict[str, Any]] = None,
    decision_multiplier: float = 1.0,
    enforce_tau_hull: bool = True,
) -> VerificationResult:
    """Ablation A2: keeps calibrated envelopes, invariants, and semilocal gap guard; merges polymorph bounds."""
    cfg = config or {}
    cal_cfg = cfg.get("calibration", {})
    align_cfg = cfg.get("alignment", {})

    inv_hit = check_hard_invariants(claim)
    if inv_hit is not None:
        return VerificationResult(claim.claim_id, inv_hit[0], inv_hit[1], [], {}, {})
    scope_hit = check_scope_gate(claim)
    if scope_hit is not None:
        return VerificationResult(claim.claim_id, scope_hit[0], scope_hit[1], [], {}, {})
    if claim.norm_value_ev is None:
        return VerificationResult(claim.claim_id, "Unverifiable", "AMBIGUOUS_UNIT_BASIS", [], {}, {})

    records = polymorph_index.get(claim.reduced_formula, [])
    tau_hull = float(align_cfg.get("tau_hull", 0.10))
    candidates = [r for r in records if _is_accessible(r, tau_hull=tau_hull)] if enforce_tau_hull else list(records)
    if claim.property == "formation_energy":
        vals = [v for r in candidates for v in (r.mp_formation_e, r.jarvis_formation_e) if v is not None]
    else:
        vals = [v for r in candidates for v in (r.mp_bandgap_pbe, r.jarvis_bandgap_optb88) if v is not None]
    if not vals:
        return VerificationResult(claim.claim_id, "Unverifiable", "DB_MISS", [], {}, {})

    env = envelopes or {}
    if claim.property == "formation_energy":
        fe_sec = env.get("formation_energy", {})
        tol = fe_sec.get("calibrated_tol") if fe_sec.get("sufficient_calibration") is not False else None
        if tol is None:
            return VerificationResult(claim.claim_id, "Unverifiable", "INSUFFICIENT_CALIBRATION", [], {}, {})
        tau_spread = float(cal_cfg.get("tau_spread_formation_energy", 0.25))
    else:
        sl_sec = env.get("band_gap_semilocal", {})
        tol = sl_sec.get("calibrated_tol") if sl_sec.get("sufficient_calibration") is not False else None
        if tol is None:
            return VerificationResult(claim.claim_id, "Unverifiable", "INSUFFICIENT_CALIBRATION", [], {}, {})
        tau_spread = float(cal_cfg.get("tau_spread_band_gap", 1.00))

    scaled_tol = float(tol) * float(decision_multiplier)
    low = min(vals) - scaled_tol
    high = max(vals) + scaled_tol
    if claim.property == "band_gap":
        low = max(0.0, low)

    keys = [r.polymorph_key for r in candidates]
    label_key = "merged_accessible" if enforce_tau_hull else "merged_all"
    if (max(vals) - min(vals)) > tau_spread:
        return VerificationResult(
            claim.claim_id,
            "Unverifiable",
            "HIGH_SPREAD",
            keys,
            {label_key: "Unverifiable"},
            {label_key: (low, high)},
        )

    if claim.property == "formation_energy":
        verdict: Verdict = "Supported" if low <= claim.norm_value_ev <= high else "Contradicted"
        code = "PHASE_AGNOSTIC_SUPPORTED" if verdict == "Supported" else "PHASE_AGNOSTIC_CONTRADICTED"
    else:
        metal_thresh = float(cal_cfg.get("metal_gap_threshold", 0.05))
        if claim.norm_value_ev < low:
            verdict, code = "Contradicted", "PHASE_AGNOSTIC_CONTRADICTED"
        elif max(vals) <= metal_thresh:
            if claim.norm_value_ev <= metal_thresh:
                verdict, code = "Supported", "PHASE_AGNOSTIC_SUPPORTED"
            else:
                verdict, code = "Unverifiable", "FALSE_METAL_GUARD"
        elif claim.norm_value_ev <= high:
            verdict, code = "Supported", "PHASE_AGNOSTIC_SUPPORTED"
        else:
            verdict, code = "Unverifiable", "SEMILOCAL_UNDEREST"

    return VerificationResult(
        claim.claim_id,
        verdict,
        code,
        keys,
        {label_key: verdict},
        {label_key: (low, high)},
    )


def verify_multidb_fixed_tol(
    claim: ClaimRecord,
    polymorph_index: Mapping[str, list[PolymorphRecord]],
    tol_fe: float = 0.10,
    tol_bg: float = 0.30,
    config: Optional[dict[str, Any]] = None,
) -> VerificationResult:
    """Ablation A3: keeps polymorph separation & consensus, replaces calibrated envelopes with fixed tolerances."""
    cfg = config or {}
    align_cfg = cfg.get("alignment", {})

    inv_hit = check_hard_invariants(claim)
    if inv_hit is not None:
        return VerificationResult(claim.claim_id, inv_hit[0], inv_hit[1], [], {}, {})
    scope_hit = check_scope_gate(claim)
    if scope_hit is not None:
        return VerificationResult(claim.claim_id, scope_hit[0], scope_hit[1], [], {}, {})
    if claim.norm_value_ev is None:
        return VerificationResult(claim.claim_id, "Unverifiable", "AMBIGUOUS_UNIT_BASIS", [], {}, {})

    records = polymorph_index.get(claim.reduced_formula, [])
    if not records:
        return VerificationResult(claim.claim_id, "Unverifiable", "DB_MISS", [], {}, {})

    tau_hull = float(align_cfg.get("tau_hull", 0.10))
    if claim.phase is not None:
        candidates = [r for r in records if _match_pinned_phase(claim.phase, r)]
        if not candidates:
            return VerificationResult(claim.claim_id, "Unverifiable", "PHASE_NOT_FOUND", [], {}, {})
    else:
        candidates = [r for r in records if _is_accessible(r, tau_hull=tau_hull)]
        if not candidates:
            return VerificationResult(claim.claim_id, "Unverifiable", "DB_MISS", [], {}, {})

    per_verdicts: dict[str, Verdict] = {}
    bounds: dict[str, tuple[Optional[float], Optional[float]]] = {}
    for rec in candidates:
        vals = _collect_all_values([rec], claim.property)
        if not vals:
            per_verdicts[rec.polymorph_key] = "Unverifiable"
            bounds[rec.polymorph_key] = (None, None)
            continue
        tol = tol_fe if claim.property == "formation_energy" else tol_bg
        low = min(vals) - tol
        high = max(vals) + tol
        if claim.property == "band_gap":
            low = max(0.0, low)
        bounds[rec.polymorph_key] = (low, high)
        per_verdicts[rec.polymorph_key] = "Supported" if low <= claim.norm_value_ev <= high else "Contradicted"

    verdict_vals = list(per_verdicts.values())
    keys = [r.polymorph_key for r in candidates]
    if all(v == "Supported" for v in verdict_vals):
        return VerificationResult(claim.claim_id, "Supported", "CONSENSUS_SUPPORTED", keys, per_verdicts, bounds)
    if all(v == "Contradicted" for v in verdict_vals):
        return VerificationResult(claim.claim_id, "Contradicted", "CONSENSUS_CONTRADICTED", keys, per_verdicts, bounds)
    code = "POLYMORPH_CONFLICT" if len(set(verdict_vals)) > 1 else "SPREAD_ABSTAIN"
    return VerificationResult(claim.claim_id, "Unverifiable", code, keys, per_verdicts, bounds)


def verify_ablation_binary_forced(
    claim: ClaimRecord,
    polymorph_index: Mapping[str, list[PolymorphRecord]],
    envelopes: Optional[dict[str, Any]] = None,
    config: Optional[dict[str, Any]] = None,
    decision_multiplier: float = 1.0,
) -> VerificationResult:
    """Ablation A4: No Unverifiable verdicts; forces any abstention into Supported or Contradicted."""
    res = verify_claim(
        claim,
        polymorph_index,
        envelopes=envelopes,
        config=config,
        decision_multiplier=decision_multiplier,
    )
    if res.verdict != "Unverifiable":
        return res

    # Force binary verdict: if any envelope bound exists and claim falls inside, mark Supported; else Contradicted.
    forced_verdict: Verdict = "Contradicted"
    if claim.norm_value_ev is not None:
        for low, high in res.envelope_bounds.values():
            if low is not None and high is not None and low <= claim.norm_value_ev <= high:
                forced_verdict = "Supported"
                break

    return VerificationResult(
        claim_id=res.claim_id,
        verdict=forced_verdict,
        reason_code=f"A4_FORCED_{res.reason_code}",
        candidate_polymorphs=res.candidate_polymorphs,
        per_polymorph_verdicts=res.per_polymorph_verdicts,
        envelope_bounds=res.envelope_bounds,
        provenance_compat=res.provenance_compat,
        evidence_strength=res.evidence_strength,
        struct_match_classes=res.struct_match_classes,
    )


def verify_ablation_one_db(
    claim: ClaimRecord,
    polymorph_index: Mapping[str, list[PolymorphRecord]],
    db: Literal["mp", "jarvis"] = "mp",
    envelopes: Optional[dict[str, Any]] = None,
    config: Optional[dict[str, Any]] = None,
    decision_multiplier: float = 1.0,
) -> VerificationResult:
    """Ablation A5: ProvMat-Verify restricted to a single database (MP-only or JARVIS-only)."""
    records = polymorph_index.get(claim.reduced_formula, [])
    projected: list[PolymorphRecord] = []
    for rec in records:
        if db == "mp" and rec.mp_id is not None:
            projected.append(
                PolymorphRecord(
                    polymorph_key=rec.polymorph_key,
                    reduced_formula=rec.reduced_formula,
                    mp_id=rec.mp_id,
                    jid=None,
                    space_group_mp=rec.space_group_mp,
                    space_group_jarvis=None,
                    structure_matched=False,
                    e_hull_mp=rec.e_hull_mp,
                    e_hull_jarvis=None,
                    mp_formation_e=rec.mp_formation_e,
                    jarvis_formation_e=None,
                    mp_bandgap_pbe=rec.mp_bandgap_pbe,
                    mp_bandgap_r2scan=None,
                    jarvis_bandgap_optb88=None,
                    jarvis_bandgap_mbj=None,
                    is_hubbard_mp=rec.is_hubbard_mp,
                    is_hubbard_source=rec.is_hubbard_source,
                    db_versions=rec.db_versions,
                    struct_match_class=None,
                )
            )
        elif db == "jarvis" and rec.jid is not None:
            projected.append(
                PolymorphRecord(
                    polymorph_key=rec.polymorph_key,
                    reduced_formula=rec.reduced_formula,
                    mp_id=None,
                    jid=rec.jid,
                    space_group_mp=None,
                    space_group_jarvis=rec.space_group_jarvis,
                    structure_matched=False,
                    e_hull_mp=None,
                    e_hull_jarvis=rec.e_hull_jarvis,
                    mp_formation_e=None,
                    jarvis_formation_e=rec.jarvis_formation_e,
                    mp_bandgap_pbe=None,
                    mp_bandgap_r2scan=None,
                    jarvis_bandgap_optb88=rec.jarvis_bandgap_optb88,
                    jarvis_bandgap_mbj=rec.jarvis_bandgap_mbj,
                    is_hubbard_mp=None,
                    db_versions=rec.db_versions,
                    struct_match_class=None,
                )
            )

    return verify_claim(
        claim,
        {claim.reduced_formula: projected} if projected else {},
        envelopes=envelopes,
        config=config,
        decision_multiplier=decision_multiplier,
    )
