"""Stage 3/4 provenance compatibility assessment (separate from numerical agreement)."""

from __future__ import annotations

import re

from provmat_verify.schemas import ClaimRecord, PolymorphRecord, ProvenanceCompat

_INCOMPATIBLE_FUNCTIONAL_RE = re.compile(
    r"\b(hse06|hse|gw0?|g0w0|b3lyp|lda|scan|r2scan|pbe0|uncorrected)\b",
    re.IGNORECASE,
)
_PURE_PBE_RE = re.compile(r"\bpbe\b(?!\+u)", re.IGNORECASE)


def assess_provenance_compatibility(
    claim: ClaimRecord,
    record: PolymorphRecord,
) -> ProvenanceCompat:
    """Classify provenance compatibility from DB, functional, is_hubbard, and reference convention.

    Kept strictly separate from numerical agreement. 'low' and 'unknown' route to Unverifiable
    (PROVENANCE_INCOMPATIBLE). Missing is_hubbard_mp yields 'conditional' rather than 'unknown'.
    """
    db_versions = record.db_versions or {}
    ref_conv = str(db_versions.get("reference_convention", "")).lower()
    func_compat = str(db_versions.get("functional_compat", "")).lower()

    if ref_conv == "unknown" or func_compat == "unknown":
        return "unknown"
    if ref_conv == "incompatible" or func_compat == "incompatible":
        return "low"

    has_mp = record.mp_id is not None
    has_jv = record.jid is not None
    if not has_mp and not has_jv:
        return "unknown"

    if claim.property == "formation_energy":
        if record.mp_formation_e is None and record.jarvis_formation_e is None:
            return "unknown"
    else:
        if (
            record.mp_bandgap_pbe is None
            and record.jarvis_bandgap_optb88 is None
            and record.jarvis_bandgap_mbj is None
        ):
            return "unknown"

    # Explicit functional mismatch when claim states a specific DFT functional.
    if claim.claimed_method == "dft" and claim.quote_span:
        if _INCOMPATIBLE_FUNCTIONAL_RE.search(claim.quote_span):
            return "low"
        if record.is_hubbard_mp is True and _PURE_PBE_RE.search(claim.quote_span):
            return "low"

    # Cross-frame (experiment vs DFT) or missing is_hubbard_mp requires calibrated envelope ('conditional').
    if claim.claimed_method == "expt":
        return "conditional"

    if claim.property == "formation_energy":
        if record.is_hubbard_mp is None and record.mp_formation_e is not None:
            return "conditional"
        if record.is_hubbard_mp is True:
            return "conditional"
        if record.mp_formation_e is not None and record.jarvis_formation_e is not None:
            return "high"
        return "conditional"

    if record.jarvis_bandgap_mbj is not None:
        return "high"
    if record.mp_bandgap_pbe is not None and record.jarvis_bandgap_optb88 is not None and record.is_hubbard_mp is False:
        return "conditional"
    return "conditional"
