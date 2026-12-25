"""Step 9: Structured JSONL evidence report writer for every verified claim."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any, Mapping, Optional

from provmat_verify.schemas import ClaimRecord, PolymorphRecord, VerificationResult


def _compute_pair_disagreement(record: PolymorphRecord, prop: str) -> Optional[float]:
    if prop == "formation_energy":
        if record.mp_formation_e is not None and record.jarvis_formation_e is not None:
            return float(abs(record.mp_formation_e - record.jarvis_formation_e))
        return None
    if record.mp_bandgap_pbe is not None and record.jarvis_bandgap_optb88 is not None:
        return float(abs(record.mp_bandgap_pbe - record.jarvis_bandgap_optb88))
    return None


def build_evidence_record(
    claim: ClaimRecord,
    result: VerificationResult,
    polymorph_index: Mapping[str, list[PolymorphRecord]],
    envelopes: Optional[dict[str, Any]] = None,
    db_versions: Optional[dict[str, str]] = None,
    retrieval_date: Optional[str] = None,
    model_name: Optional[str] = None,
) -> dict[str, Any]:
    """Build a complete provenance & evidence dictionary for one claim."""
    records_by_key = {
        r.polymorph_key: r for r in polymorph_index.get(claim.reduced_formula, [])
    }

    db_entries: list[dict[str, Any]] = []
    struct_classes: dict[str, Any] = {}
    struct_details: dict[str, Any] = {}
    disagreements: dict[str, Optional[float]] = {}
    supplementary_mbj: dict[str, Optional[float]] = {}
    merged_db_versions: dict[str, str] = dict(db_versions or {})

    higher_rung_uncalibrated = bool(
        claim.property == "band_gap"
        and (
            not envelopes
            or not isinstance(envelopes.get("band_gap_higher_rung"), dict)
            or envelopes["band_gap_higher_rung"].get("sufficient_calibration") is False
            or envelopes["band_gap_higher_rung"].get("calibrated_tol") is None
        )
    )

    for key in result.candidate_polymorphs:
        rec = records_by_key.get(key)
        if rec is None:
            continue
        db_entries.append(
            {
                "polymorph_key": rec.polymorph_key,
                "mp_id": rec.mp_id,
                "jid": rec.jid,
                "space_group_mp": rec.space_group_mp,
                "space_group_jarvis": rec.space_group_jarvis,
                "e_hull_mp": rec.e_hull_mp,
                "e_hull_jarvis": rec.e_hull_jarvis,
                "mp_formation_e": rec.mp_formation_e,
                "jarvis_formation_e": rec.jarvis_formation_e,
                "mp_bandgap_pbe": rec.mp_bandgap_pbe,
                "jarvis_bandgap_optb88": rec.jarvis_bandgap_optb88,
                "jarvis_bandgap_mbj": rec.jarvis_bandgap_mbj,
                "is_hubbard_mp": rec.is_hubbard_mp,
                "is_hubbard_source": rec.is_hubbard_source,
            }
        )
        struct_classes[key] = rec.struct_match_class
        struct_details[key] = rec.struct_match_details
        disagreements[key] = _compute_pair_disagreement(rec, claim.property)
        if higher_rung_uncalibrated and rec.jarvis_bandgap_mbj is not None:
            supplementary_mbj[key] = rec.jarvis_bandgap_mbj
        for db_k, db_v in (rec.db_versions or {}).items():
            merged_db_versions.setdefault(db_k, db_v)

    norm_unit = "eV/atom" if claim.property == "formation_energy" else "eV"
    return {
        "claim_id": claim.claim_id,
        "model": model_name,
        "material": {
            "original_formula": claim.original_formula,
            "reduced_formula": claim.reduced_formula,
            "chemsys": claim.chemsys,
            "phase": claim.phase,
        },
        "property": claim.property,
        "llm_value": {
            "raw_value": claim.raw_value,
            "norm_value_ev": claim.norm_value_ev,
            "quote_span": claim.quote_span,
        },
        "database_values_and_ids": db_entries,
        "structural_match_class": struct_classes,
        "structural_match_details": struct_details,
        "provenance_compat": dict(result.provenance_compat),
        "disagreement": disagreements,
        "supplementary_evidence": {
            "tb_mbj_bandgap_ev": supplementary_mbj,
            "note": (
                "TB-mBJ recorded as supplementary evidence; higher-rung envelope uncalibrated, decision gated by calibrated semilocal rung."
                if supplementary_mbj
                else None
            ),
        },
        "decision": result.verdict,
        "reason_code": result.reason_code,
        "evidence_strength": result.evidence_strength,
        "original_unit": claim.raw_unit,
        "unit_basis": claim.unit_basis,
        "normalized_unit": norm_unit,
        "envelope_bounds": {
            k: list(v) for k, v in result.envelope_bounds.items()
        },
        "retrieval_date": retrieval_date or dt.datetime.now(dt.timezone.utc).isoformat(),
        "database_versions": merged_db_versions,
        "calibration_version": str((envelopes or {}).get("calibration_version", "unknown")),
    }


def write_evidence_report(
    records: list[dict[str, Any]],
    output_path: str | Path = "outputs/evidence_report.jsonl",
) -> Path:
    """Write claim-level evidence records as JSONL."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")
    return out
