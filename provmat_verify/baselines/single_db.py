"""Single-database fixed-tolerance baselines: MP-PBE (RVO-style) and JARVIS-only."""

from __future__ import annotations

from typing import Mapping, Optional

from provmat_verify.schemas import ClaimRecord, PolymorphRecord, VerificationResult


def _sort_by_hull_mp(records: list[PolymorphRecord]) -> list[PolymorphRecord]:
    return sorted(
        records,
        key=lambda r: r.e_hull_mp if r.e_hull_mp is not None else float("inf"),
    )


def _sort_by_hull_jarvis(records: list[PolymorphRecord]) -> list[PolymorphRecord]:
    return sorted(
        records,
        key=lambda r: r.e_hull_jarvis if r.e_hull_jarvis is not None else float("inf"),
    )


def verify_mp_pbe_fixed(
    claim: ClaimRecord,
    polymorph_index: Mapping[str, list[PolymorphRecord]],
    tol_fe: float = 0.10,
    tol_bg: float = 0.30,
) -> VerificationResult:
    """MP-PBE fixed-tolerance baseline (RVO-style, no JARVIS, no spread abstention)."""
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
    if claim.property == "formation_energy":
        mp_recs = [r for r in _sort_by_hull_mp(records) if r.mp_formation_e is not None]
        tol = tol_fe
        vals = [float(r.mp_formation_e) for r in mp_recs if r.mp_formation_e is not None]
    else:
        mp_recs = [r for r in _sort_by_hull_mp(records) if r.mp_bandgap_pbe is not None]
        tol = tol_bg
        vals = [float(r.mp_bandgap_pbe) for r in mp_recs if r.mp_bandgap_pbe is not None]

    if not mp_recs:
        return VerificationResult(
            claim_id=claim.claim_id,
            verdict="Unverifiable",
            reason_code="DB_MISS",
            candidate_polymorphs=[],
            per_polymorph_verdicts={},
            envelope_bounds={},
        )

    ref_val = vals[0]
    low = ref_val - tol
    high = ref_val + tol
    if claim.property == "band_gap":
        low = max(0.0, low)

    supported = low <= claim.norm_value_ev <= high
    verdict = "Supported" if supported else "Contradicted"
    key = mp_recs[0].polymorph_key
    return VerificationResult(
        claim_id=claim.claim_id,
        verdict=verdict,
        reason_code="MP_PBE_FIXED_PASS" if supported else "MP_PBE_FIXED_FAIL",
        candidate_polymorphs=[key],
        per_polymorph_verdicts={key: verdict},
        envelope_bounds={key: (low, high)},
    )


def verify_jarvis_only(
    claim: ClaimRecord,
    polymorph_index: Mapping[str, list[PolymorphRecord]],
    tol_fe: float = 0.10,
    tol_bg: float = 0.30,
) -> VerificationResult:
    """JARVIS-only fixed-tolerance baseline (no MP, no spread abstention)."""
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
    jv_recs: list[tuple[PolymorphRecord, float]] = []
    for rec in _sort_by_hull_jarvis(records):
        val: Optional[float]
        if claim.property == "formation_energy":
            val = rec.jarvis_formation_e
        else:
            val = rec.jarvis_bandgap_mbj if rec.jarvis_bandgap_mbj is not None else rec.jarvis_bandgap_optb88
        if val is not None:
            jv_recs.append((rec, float(val)))

    if not jv_recs:
        return VerificationResult(
            claim_id=claim.claim_id,
            verdict="Unverifiable",
            reason_code="DB_MISS",
            candidate_polymorphs=[],
            per_polymorph_verdicts={},
            envelope_bounds={},
        )

    rec, ref_val = jv_recs[0]
    tol = tol_fe if claim.property == "formation_energy" else tol_bg
    low = ref_val - tol
    high = ref_val + tol
    if claim.property == "band_gap":
        low = max(0.0, low)

    supported = low <= claim.norm_value_ev <= high
    verdict = "Supported" if supported else "Contradicted"
    return VerificationResult(
        claim_id=claim.claim_id,
        verdict=verdict,
        reason_code="JARVIS_FIXED_PASS" if supported else "JARVIS_FIXED_FAIL",
        candidate_polymorphs=[rec.polymorph_key],
        per_polymorph_verdicts={rec.polymorph_key: verdict},
        envelope_bounds={rec.polymorph_key: (low, high)},
    )
