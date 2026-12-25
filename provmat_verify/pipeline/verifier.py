"""Stages 3-5: Polymorph retrieval, provenance & calibration checks, per-polymorph envelope, and consensus."""

from __future__ import annotations

import re
from typing import Any, Mapping, Optional

from pymatgen.symmetry.groups import SpaceGroup

from provmat_verify.pipeline.invariants import (
    check_hard_invariants,
    check_scope_gate,
    space_group_number_to_crystal_system,
)
from provmat_verify.pipeline.provenance import assess_provenance_compatibility
from provmat_verify.schemas import (
    ClaimRecord,
    EvidenceStrength,
    PolymorphRecord,
    ProvenanceCompat,
    StructMatchClass,
    VerificationResult,
    Verdict,
)

_PROTOTYPE_SPACE_GROUPS: dict[str, set[int]] = {
    "rutile": {136},
    "anatase": {141},
    "brookite": {61},
    "wurtzite": {186},
    "zincblende": {216},
    "zinc-blende": {216},
    "rocksalt": {225},
    "rock-salt": {225},
    "halite": {225},
    "fluorite": {225},
    "diamond": {227},
    "corundum": {167},
    "spinel": {227},
    "perovskite": {221, 62, 167},
    "graphite": {194, 166},
}

_SG_NUM_RE = re.compile(r"\b(?:space\s*group|SG)\s*#?\s*(\d{1,3})\b", re.IGNORECASE)
_SG_SYM_RE = re.compile(r"\b([PFICAR][nmbcdm0-9_/-]{1,10})\b")
_CSYS_RE = re.compile(
    r"\b(triclinic|monoclinic|orthorhombic|tetragonal|trigonal|rhombohedral|hexagonal|cubic)\b",
    re.IGNORECASE,
)


def _match_pinned_phase(phase: str, record: PolymorphRecord) -> bool:
    """Check whether a PolymorphRecord satisfies a pinned phase specification."""
    phase_lower = phase.lower()
    sgs = {sg for sg in (record.space_group_mp, record.space_group_jarvis) if sg is not None}

    if record.polymorph_key.lower() == phase_lower or phase_lower in record.polymorph_key.lower():
        return True
    if record.mp_id and record.mp_id.lower() == phase_lower:
        return True
    if record.jid and record.jid.lower() == phase_lower:
        return True

    sg_num_match = _SG_NUM_RE.search(phase)
    if sg_num_match:
        return int(sg_num_match.group(1)) in sgs

    for sym_match in _SG_SYM_RE.finditer(phase):
        sym = sym_match.group(1)
        if any(ch in sym for ch in ("-", "_", "/")):
            try:
                sg = SpaceGroup(sym)
                if sg.int_number in sgs:
                    return True
            except Exception:
                pass

    for proto, allowed_sgs in _PROTOTYPE_SPACE_GROUPS.items():
        if proto in phase_lower:
            if sgs & allowed_sgs:
                return True
            return False

    csys_match = _CSYS_RE.search(phase)
    if csys_match:
        target_sys = csys_match.group(1).lower()
        if target_sys == "rhombohedral":
            target_sys = "trigonal"
        return any(space_group_number_to_crystal_system(sg) == target_sys for sg in sgs)

    return False


def _is_accessible(record: PolymorphRecord, tau_hull: float) -> bool:
    hulls = [h for h in (record.e_hull_mp, record.e_hull_jarvis) if h is not None]
    if not hulls:
        return True
    return min(hulls) <= tau_hull


def _has_property_record(record: PolymorphRecord, prop: str) -> bool:
    if prop == "formation_energy":
        return record.mp_formation_e is not None or record.jarvis_formation_e is not None
    return any(
        v is not None
        for v in (
            record.jarvis_bandgap_mbj,
            record.mp_bandgap_pbe,
            record.jarvis_bandgap_optb88,
        )
    )


def _resolve_calibrated_tol(
    envelopes: Optional[dict[str, Any]],
    rung_key: str,
    multiplier: float = 1.0,
) -> Optional[float]:
    """Retrieve calibrated tolerance without silent fallback to hard-coded defaults."""
    if not envelopes:
        return None
    section = envelopes.get(rung_key)
    if not isinstance(section, dict):
        return None
    if section.get("sufficient_calibration") is False:
        return None
    raw_tol = section.get("calibrated_tol")
    if raw_tol is None:
        return None
    return float(raw_tol) * float(multiplier)


def _record_db_support_type(record: PolymorphRecord, prop: str) -> str:
    if prop == "formation_energy":
        has_mp = record.mp_formation_e is not None
        has_jv = record.jarvis_formation_e is not None
    else:
        has_mp = record.mp_bandgap_pbe is not None
        has_jv = record.jarvis_bandgap_optb88 is not None or record.jarvis_bandgap_mbj is not None
    if has_mp and has_jv:
        return "multi_db"
    if has_mp or has_jv:
        return "single_db"
    return "none"


def _evaluate_polymorph(
    claim: ClaimRecord,
    record: PolymorphRecord,
    envelopes: Optional[dict[str, Any]],
    decision_multiplier: float,
    tau_spread_fe: float,
    tau_spread_bg: float,
    metal_gap_threshold: float,
    enforce_provenance: bool = True,
) -> tuple[Verdict, str, tuple[Optional[float], Optional[float]], ProvenanceCompat]:
    """Gate 5: Evaluate structure-match, provenance, calibration sufficiency, and envelope."""
    val = claim.norm_value_ev
    assert val is not None

    # 1. Structure-match unresolved guard (for MP/JARVIS pairs).
    if record.mp_id and record.jid and record.struct_match_class == "unresolved":
        compat = assess_provenance_compatibility(claim, record)
        return ("Unverifiable", "STRUCT_UNRESOLVED", (None, None), compat)

    # 2. Provenance compatibility check (separate from numerical agreement).
    compat = assess_provenance_compatibility(claim, record)
    if enforce_provenance and compat in ("low", "unknown"):
        return ("Unverifiable", "PROVENANCE_INCOMPATIBLE", (None, None), compat)

    if claim.property == "formation_energy":
        vals = [v for v in (record.mp_formation_e, record.jarvis_formation_e) if v is not None]
        if not vals:
            return ("Unverifiable", "MISSING_PROPERTY", (None, None), compat)
        tol_fe = _resolve_calibrated_tol(envelopes, "formation_energy", decision_multiplier)
        if tol_fe is None:
            return ("Unverifiable", "INSUFFICIENT_CALIBRATION", (None, None), compat)
        low = min(vals) - tol_fe
        high = max(vals) + tol_fe
        if len(vals) >= 2 and (max(vals) - min(vals)) > tau_spread_fe:
            return ("Unverifiable", "HIGH_SPREAD", (low, high), compat)
        if low <= val <= high:
            return ("Supported", "IN_ENVELOPE", (low, high), compat)
        return ("Contradicted", "OUT_OF_ENVELOPE", (low, high), compat)

    # Band gap: use calibrated higher-rung (TB-mBJ) if available & calibrated; otherwise treat
    # uncalibrated TB-mBJ as supplementary evidence and fall through to calibrated semilocal rung.
    higher_vals = [v for v in (record.jarvis_bandgap_mbj,) if v is not None]
    tol_bg_higher = (
        _resolve_calibrated_tol(envelopes, "band_gap_higher_rung", decision_multiplier)
        if higher_vals
        else None
    )
    if higher_vals and tol_bg_higher is not None:
        low = max(0.0, min(higher_vals) - tol_bg_higher)
        high = max(higher_vals) + tol_bg_higher
        if low <= val <= high:
            return ("Supported", "IN_ENVELOPE", (low, high), compat)
        return ("Contradicted", "OUT_OF_ENVELOPE", (low, high), compat)

    sl_vals = [v for v in (record.mp_bandgap_pbe, record.jarvis_bandgap_optb88) if v is not None]
    if not sl_vals:
        if higher_vals:
            return ("Unverifiable", "INSUFFICIENT_CALIBRATION", (None, None), compat)
        return ("Unverifiable", "MISSING_PROPERTY", (None, None), compat)

    tol_bg_semilocal = _resolve_calibrated_tol(envelopes, "band_gap_semilocal", decision_multiplier)
    if tol_bg_semilocal is None:
        return ("Unverifiable", "INSUFFICIENT_CALIBRATION", (None, None), compat)

    low = max(0.0, min(sl_vals) - tol_bg_semilocal)
    high_sl = max(sl_vals) + tol_bg_semilocal
    if len(sl_vals) >= 2 and (max(sl_vals) - min(sl_vals)) > tau_spread_bg:
        return ("Unverifiable", "HIGH_SPREAD", (low, high_sl), compat)

    if val < low:
        return ("Contradicted", "OUT_OF_ENVELOPE", (low, high_sl), compat)

    if max(sl_vals) <= metal_gap_threshold:
        if val <= metal_gap_threshold:
            return ("Supported", "IN_ENVELOPE", (low, metal_gap_threshold), compat)
        return ("Unverifiable", "FALSE_METAL_GUARD", (low, high_sl), compat)

    if val <= high_sl:
        return ("Supported", "IN_ENVELOPE", (low, high_sl), compat)

    return ("Unverifiable", "SEMILOCAL_UNDEREST", (low, high_sl), compat)


def verify_claim(
    claim: ClaimRecord,
    polymorph_index: Mapping[str, list[PolymorphRecord]],
    envelopes: Optional[dict[str, Any]] = None,
    config: Optional[dict[str, Any]] = None,
    decision_multiplier: float = 1.0,
    enforce_provenance: bool = True,
) -> VerificationResult:
    """Execute the full 5-stage ProvMat-Verify Decision Precedence Matrix (Gates 1-6c)."""
    cfg = config or {}
    inv_cfg = cfg.get("invariants", {})
    align_cfg = cfg.get("alignment", {})
    cal_cfg = cfg.get("calibration", {})

    # Gate 1: Hard Invariants.
    inv_hit = check_hard_invariants(
        claim,
        elemental_tol_ev_atom=float(inv_cfg.get("elemental_tol_ev_atom", 0.02)),
        formation_energy_min_ev_atom=float(inv_cfg.get("formation_energy_min_ev_atom", -10.0)),
        formation_energy_max_ev_atom=float(inv_cfg.get("formation_energy_max_ev_atom", 5.0)),
        band_gap_ceiling_ev=float(inv_cfg.get("band_gap_ceiling_ev", 20.0)),
    )
    if inv_hit is not None:
        verdict, code = inv_hit
        return VerificationResult(
            claim_id=claim.claim_id,
            verdict=verdict,
            reason_code=code,
            candidate_polymorphs=[],
            per_polymorph_verdicts={},
            envelope_bounds={},
        )

    # Gate 2: Scope Gate.
    scope_hit = check_scope_gate(claim)
    if scope_hit is not None:
        verdict, code = scope_hit
        return VerificationResult(
            claim_id=claim.claim_id,
            verdict=verdict,
            reason_code=code,
            candidate_polymorphs=[],
            per_polymorph_verdicts={},
            envelope_bounds={},
        )

    # Gate 3: Unit Basis Check.
    if claim.property == "formation_energy" and (
        claim.unit_basis == "unspecified" or claim.norm_value_ev is None
    ):
        return VerificationResult(
            claim_id=claim.claim_id,
            verdict="Unverifiable",
            reason_code="AMBIGUOUS_UNIT_BASIS",
            candidate_polymorphs=[],
            per_polymorph_verdicts={},
            envelope_bounds={},
        )
    if claim.norm_value_ev is None:
        return VerificationResult(
            claim_id=claim.claim_id,
            verdict="Unverifiable",
            reason_code="AMBIGUOUS_UNIT_BASIS",
            candidate_polymorphs=[],
            per_polymorph_verdicts={},
            envelope_bounds={},
        )

    # Gate 4: Retrieval & Coverage Check.
    all_records = polymorph_index.get(claim.reduced_formula, [])
    if not all_records:
        return VerificationResult(
            claim_id=claim.claim_id,
            verdict="Unverifiable",
            reason_code="DB_MISS",
            candidate_polymorphs=[],
            per_polymorph_verdicts={},
            envelope_bounds={},
        )

    tau_hull = float(align_cfg.get("tau_hull", 0.10))
    if claim.phase is not None:
        candidates = [r for r in all_records if _match_pinned_phase(claim.phase, r)]
        if not candidates:
            return VerificationResult(
                claim_id=claim.claim_id,
                verdict="Unverifiable",
                reason_code="PHASE_NOT_FOUND",
                candidate_polymorphs=[],
                per_polymorph_verdicts={},
                envelope_bounds={},
            )
    else:
        candidates = [r for r in all_records if _is_accessible(r, tau_hull=tau_hull)]
        if not candidates:
            return VerificationResult(
                claim_id=claim.claim_id,
                verdict="Unverifiable",
                reason_code="DB_MISS",
                candidate_polymorphs=[],
                per_polymorph_verdicts={},
                envelope_bounds={},
            )

    if not any(_has_property_record(r, claim.property) for r in candidates):
        return VerificationResult(
            claim_id=claim.claim_id,
            verdict="Unverifiable",
            reason_code="DB_MISS",
            candidate_polymorphs=[r.polymorph_key for r in candidates],
            per_polymorph_verdicts={},
            envelope_bounds={},
        )

    tau_spread_fe = float(cal_cfg.get("tau_spread_formation_energy", 0.25))
    tau_spread_bg = float(cal_cfg.get("tau_spread_band_gap", 1.00))
    metal_gap_threshold = float(cal_cfg.get("metal_gap_threshold", 0.05))

    # Gate 5: Per-Polymorph Evaluation (without merging intervals across polymorphs).
    per_verdicts: dict[str, Verdict] = {}
    per_reasons: dict[str, str] = {}
    bounds: dict[str, tuple[Optional[float], Optional[float]]] = {}
    prov_compat_map: dict[str, ProvenanceCompat] = {}
    struct_classes_map: dict[str, Optional[StructMatchClass]] = {}
    support_types: list[str] = []
    candidate_keys: list[str] = []

    for rec in candidates:
        candidate_keys.append(rec.polymorph_key)
        struct_classes_map[rec.polymorph_key] = rec.struct_match_class
        support_types.append(_record_db_support_type(rec, claim.property))

        p_verdict, p_reason, p_bounds, p_compat = _evaluate_polymorph(
            claim=claim,
            record=rec,
            envelopes=envelopes,
            decision_multiplier=decision_multiplier,
            tau_spread_fe=tau_spread_fe,
            tau_spread_bg=tau_spread_bg,
            metal_gap_threshold=metal_gap_threshold,
            enforce_provenance=enforce_provenance,
        )
        per_verdicts[rec.polymorph_key] = p_verdict
        per_reasons[rec.polymorph_key] = p_reason
        bounds[rec.polymorph_key] = p_bounds
        prov_compat_map[rec.polymorph_key] = p_compat

    non_none_support = [s for s in support_types if s != "none"]
    if not non_none_support:
        evidence_strength: EvidenceStrength = "none"
    elif all(s == "multi_db" for s in non_none_support):
        evidence_strength = "multi_db"
    else:
        evidence_strength = "single_db"

    # Gate 6: Universal-Consensus Aggregation.
    verdict_values = list(per_verdicts.values())
    if all(v == "Supported" for v in verdict_values):
        return VerificationResult(
            claim_id=claim.claim_id,
            verdict="Supported",
            reason_code="CONSENSUS_SUPPORTED",
            candidate_polymorphs=candidate_keys,
            per_polymorph_verdicts=per_verdicts,
            envelope_bounds=bounds,
            provenance_compat=prov_compat_map,
            evidence_strength=evidence_strength,
            struct_match_classes=struct_classes_map,
        )

    complete_coverage = all(r != "MISSING_PROPERTY" for r in per_reasons.values())
    if all(v == "Contradicted" for v in verdict_values) and complete_coverage:
        return VerificationResult(
            claim_id=claim.claim_id,
            verdict="Contradicted",
            reason_code="CONSENSUS_CONTRADICTED",
            candidate_polymorphs=candidate_keys,
            per_polymorph_verdicts=per_verdicts,
            envelope_bounds=bounds,
            provenance_compat=prov_compat_map,
            evidence_strength=evidence_strength,
            struct_match_classes=struct_classes_map,
        )

    # Preserve specific structural / provenance / calibration abstention codes when present.
    reason_set = set(per_reasons.values())
    if len(set(verdict_values)) > 1:
        reason_code = "POLYMORPH_CONFLICT"
    elif "STRUCT_UNRESOLVED" in reason_set:
        reason_code = "STRUCT_UNRESOLVED"
    elif "PROVENANCE_INCOMPATIBLE" in reason_set:
        reason_code = "PROVENANCE_INCOMPATIBLE"
    elif "INSUFFICIENT_CALIBRATION" in reason_set:
        reason_code = "INSUFFICIENT_CALIBRATION"
    else:
        reason_code = "SPREAD_ABSTAIN"

    return VerificationResult(
        claim_id=claim.claim_id,
        verdict="Unverifiable",
        reason_code=reason_code,
        candidate_polymorphs=candidate_keys,
        per_polymorph_verdicts=per_verdicts,
        envelope_bounds=bounds,
        provenance_compat=prov_compat_map,
        evidence_strength=evidence_strength,
        struct_match_classes=struct_classes_map,
    )
