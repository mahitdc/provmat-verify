"""Stage 2: Hard claim-internal physical invariants and scope gate."""

from __future__ import annotations

import re
from typing import Optional

from pymatgen.core import Composition
from pymatgen.symmetry.groups import SpaceGroup

from provmat_verify.schemas import ClaimRecord, Verdict

_CRYSTAL_SYSTEM_RE = re.compile(
    r"\b(triclinic|monoclinic|orthorhombic|tetragonal|trigonal|rhombohedral|hexagonal|cubic)\b",
    re.IGNORECASE,
)
_SG_NUMBER_RE = re.compile(r"\b(?:space\s*group|SG)\s*#?\s*(\d{1,3})\b", re.IGNORECASE)
_SG_SYMBOL_RE = re.compile(r"\b([PFICAR][nmbcdm0-9_/-]{1,10})\b")

# Elements whose standard reference state allows nonzero allotrope check to distinguish diamond/ozone.
_KNOWN_REFERENCE_ALLOTROPES = {
    "C": {"graphite"},
    "Si": {"diamond", "cubic"},
    "Ge": {"diamond", "cubic"},
    "Fe": {"bcc", "alpha"},
    "Al": {"fcc"},
    "Cu": {"fcc"},
    "Ag": {"fcc"},
    "Au": {"fcc"},
}
_REFERENCE_KEYWORDS = {"reference", "standard", "ground state", "elemental"}


def space_group_number_to_crystal_system(sg_num: int) -> Optional[str]:
    if 1 <= sg_num <= 2:
        return "triclinic"
    if 3 <= sg_num <= 15:
        return "monoclinic"
    if 16 <= sg_num <= 74:
        return "orthorhombic"
    if 75 <= sg_num <= 142:
        return "tetragonal"
    if 143 <= sg_num <= 167:
        return "trigonal"
    if 168 <= sg_num <= 194:
        return "hexagonal"
    if 195 <= sg_num <= 230:
        return "cubic"
    return None


def _parse_sg_crystal_system(phase: str) -> Optional[str]:
    num_match = _SG_NUMBER_RE.search(phase)
    if num_match:
        sg_num = int(num_match.group(1))
        if not 1 <= sg_num <= 230:
            return "INVALID_SG_NUMBER"
        return space_group_number_to_crystal_system(sg_num)

    for match in _SG_SYMBOL_RE.finditer(phase):
        sym = match.group(1)
        if not any(ch in sym for ch in ("-", "_", "/")):
            continue
        try:
            sg = SpaceGroup(sym)
            return str(sg.crystal_system).lower()
        except Exception:
            continue
    return None


def _parse_claimed_crystal_system(phase: str) -> Optional[str]:
    match = _CRYSTAL_SYSTEM_RE.search(phase)
    if not match:
        return None
    sys_name = match.group(1).lower()
    if sys_name == "rhombohedral":
        return "trigonal"
    return sys_name


def _is_elemental_reference_claim(claim: ClaimRecord) -> bool:
    comp = Composition(claim.reduced_formula)
    if len(comp.elements) != 1:
        return False
    if claim.phase is None:
        return True
    phase_lower = claim.phase.lower()
    if any(kw in phase_lower for kw in _REFERENCE_KEYWORDS):
        return True
    symbol = str(comp.elements[0].symbol)
    ref_allotropes = _KNOWN_REFERENCE_ALLOTROPES.get(symbol, set())
    return any(allotrope in phase_lower for allotrope in ref_allotropes)


def check_hard_invariants(
    claim: ClaimRecord,
    elemental_tol_ev_atom: float = 0.02,
    formation_energy_min_ev_atom: float = -10.0,
    formation_energy_max_ev_atom: float = 5.0,
    band_gap_ceiling_ev: float = 20.0,
) -> Optional[tuple[Verdict, str]]:
    """Gate 1: Enforce deterministic claim-internal physical and crystallographic invariants."""
    # 1. Invalid claimed space-group vs. crystal-system pairing.
    if claim.phase:
        sg_sys = _parse_sg_crystal_system(claim.phase)
        if sg_sys == "INVALID_SG_NUMBER":
            return ("Contradicted", "HARD_INVARIANT")
        claimed_sys = _parse_claimed_crystal_system(claim.phase)
        if sg_sys is not None and claimed_sys is not None and sg_sys != claimed_sys:
            return ("Contradicted", "HARD_INVARIANT")

    val = claim.norm_value_ev
    if val is None:
        # Even if basis is unspecified, a negative band gap is caught when norm_value_ev is parsed,
        # or if band_gap raw_value < 0 directly.
        if claim.property == "band_gap" and claim.raw_value < 0.0:
            return ("Contradicted", "HARD_INVARIANT")
        return None

    # 2. Negative band gap.
    if claim.property == "band_gap":
        if val < 0.0 or val > band_gap_ceiling_ev:
            return ("Contradicted", "HARD_INVARIANT")
        return None

    # 3. Nonzero formation enthalpy for pure elemental reference state.
    if claim.property == "formation_energy":
        if _is_elemental_reference_claim(claim) and abs(val) > elemental_tol_ev_atom:
            return ("Contradicted", "HARD_INVARIANT")
        # 4. Extreme unphysical magnitude bounds.
        if val < formation_energy_min_ev_atom or val > formation_energy_max_ev_atom:
            return ("Contradicted", "HARD_INVARIANT")

    return None


def check_scope_gate(claim: ClaimRecord) -> Optional[tuple[Verdict, str]]:
    """Gate 2: Route non-ambient or out-of-distribution conditions to Unverifiable."""
    if claim.conditions_scope == "out_of_scope":
        return ("Unverifiable", "OUT_OF_SCOPE")
    return None
