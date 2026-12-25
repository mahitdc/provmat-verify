"""Core data contracts for ProvMat-Verify."""

from dataclasses import dataclass, field
from typing import Any, Literal, Optional

PropertyType = Literal["formation_energy", "band_gap"]
UnitBasis = Literal["per_atom", "per_fu", "unspecified"]
Verdict = Literal["Supported", "Contradicted", "Unverifiable"]
StructMatchClass = Literal["exact", "equivalent", "different_polymorph", "unresolved"]
ProvenanceCompat = Literal["high", "conditional", "low", "unknown"]
EvidenceStrength = Literal["single_db", "multi_db", "none"]


@dataclass
class ClaimRecord:
    claim_id: str
    original_formula: str            # e.g., "Ti2O4"
    reduced_formula: str             # Composition(f).reduced_formula -> "TiO2"
    chemsys: str                     # e.g., "O-Ti" (for GroupShuffleSplit)
    property: PropertyType
    raw_value: float
    raw_unit: str                    # e.g., "kJ/mol", "eV/atom"
    unit_basis: UnitBasis
    norm_value_ev: Optional[float]   # eV/atom (formation_energy) or eV (band_gap)
    phase: Optional[str]             # space group / prototype / name, else None
    claimed_method: Literal["expt", "dft", "unspecified"]
    conditions_scope: Literal["ambient_bulk", "out_of_scope"]
    quote_span: str                  # verbatim source text for manual audit


@dataclass
class PolymorphRecord:
    polymorph_key: str               # canonical aligned cluster ID
    reduced_formula: str
    mp_id: Optional[str]
    jid: Optional[str]
    space_group_mp: Optional[int]
    space_group_jarvis: Optional[int]
    structure_matched: bool
    e_hull_mp: Optional[float]
    e_hull_jarvis: Optional[float]
    mp_formation_e: Optional[float]          # eV/atom (MP2020Compatibility)
    jarvis_formation_e: Optional[float]      # eV/atom (OptB88vdW)
    mp_bandgap_pbe: Optional[float]          # eV
    mp_bandgap_r2scan: Optional[float]       # eV (disabled in v1)
    jarvis_bandgap_optb88: Optional[float]   # eV
    jarvis_bandgap_mbj: Optional[float]      # eV (None if 'na')
    is_hubbard_mp: Optional[bool]
    db_versions: dict[str, str]
    struct_match_class: Optional[StructMatchClass] = None
    struct_match_details: dict[str, Any] = field(default_factory=dict)
    is_hubbard_source: Optional[str] = None

    def __post_init__(self) -> None:
        if self.struct_match_class is None and self.mp_id and self.jid:
            if self.structure_matched:
                if (
                    self.space_group_mp is not None
                    and self.space_group_jarvis is not None
                    and self.space_group_mp == self.space_group_jarvis
                ):
                    self.struct_match_class = "exact"
                else:
                    self.struct_match_class = "equivalent"
            else:
                self.struct_match_class = "unresolved"


@dataclass
class VerificationResult:
    claim_id: str
    verdict: Verdict
    reason_code: str
    candidate_polymorphs: list[str]
    per_polymorph_verdicts: dict[str, Verdict]
    envelope_bounds: dict[str, tuple[Optional[float], Optional[float]]]
    provenance_compat: dict[str, ProvenanceCompat] = field(default_factory=dict)
    evidence_strength: EvidenceStrength = "none"
    struct_match_classes: dict[str, Optional[StructMatchClass]] = field(default_factory=dict)
    confidence: Optional[float] = None
