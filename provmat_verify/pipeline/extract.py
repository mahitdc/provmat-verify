"""Stage 1: Claim extraction, pymatgen formula normalization, and unit conversion."""

from __future__ import annotations

import re
from typing import Literal, Optional

from pymatgen.core import Composition

from provmat_verify.schemas import ClaimRecord, PropertyType, UnitBasis

KJ_PER_MOL_PER_EV = 96.485
KCAL_PER_MOL_PER_EV = 23.0605

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")

_VALUE_UNIT_RE = re.compile(
    r"(?P<val>[+-]?\d+(?:\.\d+)?)\s*"
    r"(?P<unit>kJ\s*/\s*mol(?:\s*-\s*atom|\s*per\s*atom)?|kJ\s+mol\^-1|"
    r"kcal\s*/\s*mol|meV\s*/\s*atom|meV\s*/\s*f\.?u\.?|meV|"
    r"eV\s*/\s*atom|eV\s+atom\^-1|eV\s*/\s*f\.?u\.?|eV\s*/\s*mol|eV)"
    r"(?P<post>(?:\s*(?:per\s+atom|per\s+formula\s+unit|per\s+f\.?u\.?|per\s+mole?))?)",
    re.IGNORECASE,
)

# Matches inorganic formulas such as Ti2O4, Al0.5Ga0.5As, LiFePO4, Si, Fe2O3.
_FORMULA_TOKEN_RE = re.compile(
    r"\b(?:[A-Z][a-z]?(?:\d+(?:\.\d+)?)?|\((?:[A-Z][a-z]?\d*)+\)\d+)+\b"
)

_NON_FORMULA_TOKENS = {
    "DFT", "PBE", "GGA", "LDA", "HSE", "HSE06", "SCAN", "MBJ", "TB", "OPTB88",
    "JARVIS", "MP", "OQMD", "XRD", "XPS", "UPS", "UV", "IR", "LLM", "LLMs",
    "GPa", "MPa", "K", "C", "eV", "meV", "kJ", "kcal", "In", "As", "At", "He",
    "It", "Is", "An", "Am", "Be", "By", "Do", "Go", "If", "No", "Of", "On",
    "Or", "So", "To", "Up", "Us", "We", "The", "For", "And", "Are", "Has",
    "Had", "Was", "Can", "May", "Not", "But", "All", "One", "Two", "Per",
    "SG", "No", "Fig", "Eq", "Table",
}

_SINGLE_EL_CONTEXT_RE = re.compile(
    r"\b(?:elemental|bulk|pure|solid|crystalline|monocrystalline|polycrystalline)?\s*"
    r"(?P<sym>Si|Ge|Fe|Cu|Al|Au|Ag|Pt|Pd|Ni|Co|Ti|Cr|Mn|Zn|Cd|Mg|Ca|Li|Na|K|Be|B|C|N|O|P|S|Se|Te|Sn|Pb|Bi|W|Mo|Ta|Nb|Zr|Hf|V)\b"
)

_PHASE_KEYWORDS_RE = re.compile(
    r"\b(rutile|anatase|brookite|wurtzite|zinc[\s-]?blende|rock[\s-]?salt|halite|"
    r"spinel|perovskite|corundum|fluorite|diamond|graphite|alpha|beta|gamma|"
    r"triclinic|monoclinic|orthorhombic|tetragonal|trigonal|rhombohedral|hexagonal|cubic)\b",
    re.IGNORECASE,
)

_SG_SYMBOL_RE = re.compile(
    r"\b([PFICAR][nmbcdm0-9_/-]{1,10})\b"
)
_SG_NUMBER_RE = re.compile(
    r"\b(?:space\s*group|SG)\s*#?\s*(\d{1,3})\b",
    re.IGNORECASE,
)

_EXPT_RE = re.compile(
    r"\b(experiment(?:al|ally)?|expt|measured|calorimetry|uv-vis|optical|tauc|"
    r"photoluminescence|xps|ups|diffuse\s+reflectance)\b",
    re.IGNORECASE,
)
_DFT_RE = re.compile(
    r"\b(dft|density\s+functional|pbe\+u|pbe|gga|lda|hse06|hse|r2scan|scan|"
    r"tb-mbj|mbj|optb88vdw|optb88|materials\s+project|jarvis|calculated|computed)\b",
    re.IGNORECASE,
)

_OUT_OF_SCOPE_RE = re.compile(
    r"\b(high[\s-]pressure|high[\s-]temperature|elevated\s+temperature|"
    r"monolayer|bilayer|2d\b|nanosheet|thin\s+film|quantum\s+dot|nanowire|"
    r"nanotube|nanoparticle|surface|slab|interface|defect|vacancy|vacancies|"
    r"interstitial|doped|doping|dopant|impurity|solid\s+solution|alloy)\b",
    re.IGNORECASE,
)
_HIGH_PRESSURE_RE = re.compile(r"\b([1-9]\d*(?:\.\d+)?)\s*(?:GPa|kbar)\b", re.IGNORECASE)
_HIGH_TEMP_RE = re.compile(r"\b(\d{3,4})\s*K\b")


def normalize_formula(formula: str) -> tuple[str, str, float]:
    """Return electronegativity-ordered reduced_formula, chemsys, and N_atoms(original_formula)."""
    comp = Composition(formula)
    return comp.reduced_formula, comp.chemical_system, float(comp.num_atoms)


def infer_unit_basis(
    prop: PropertyType,
    raw_unit: str,
    post_text: str = "",
    context: str = "",
) -> UnitBasis:
    """Determine unit basis without guessing unspecified formation-energy units."""
    combined = f"{raw_unit} {post_text}".lower()
    if "/atom" in combined or "per atom" in combined or "atom^-1" in combined or "-atom" in combined:
        return "per_atom"
    if (
        "/fu" in combined
        or "/f.u" in combined
        or "per formula unit" in combined
        or "per f.u" in combined
        or "kj/mol" in combined
        or "kj mol" in combined
        or "kcal/mol" in combined
        or "/mol" in combined
    ):
        return "per_fu"

    if prop == "formation_energy":
        ctx_lower = context.lower()
        if re.search(r"\bper\s+atom\b", ctx_lower):
            return "per_atom"
        if re.search(r"\bper\s+(?:formula\s+unit|f\.?u\.?)\b", ctx_lower):
            return "per_fu"
        return "unspecified"

    return "unspecified"


def convert_to_ev(
    raw_value: float,
    raw_unit: str,
    unit_basis: UnitBasis,
    original_formula: str,
    prop: PropertyType,
) -> Optional[float]:
    """Convert raw value to eV/atom (formation_energy) or eV (band_gap)."""
    unit_clean = re.sub(r"\s+", "", raw_unit.lower())

    if prop == "band_gap":
        if unit_clean in {"ev"}:
            return float(raw_value)
        if unit_clean in {"mev"}:
            return float(raw_value) * 1e-3
        return None

    # formation_energy requires explicit basis (Gate 3 catches unspecified bare eV).
    if unit_basis == "unspecified":
        return None

    _, _, n_atoms = normalize_formula(original_formula)
    if n_atoms <= 0:
        raise ValueError(f"Invalid formula atom count for {original_formula!r}")

    if unit_clean.startswith("kj/mol") or unit_clean.startswith("kjmol^-1"):
        if unit_basis == "per_atom":
            return float(raw_value) / KJ_PER_MOL_PER_EV
        return float(raw_value) / (KJ_PER_MOL_PER_EV * n_atoms)

    if unit_clean.startswith("kcal/mol"):
        if unit_basis == "per_atom":
            return float(raw_value) / KCAL_PER_MOL_PER_EV
        return float(raw_value) / (KCAL_PER_MOL_PER_EV * n_atoms)

    if unit_clean.startswith("mev"):
        ev_val = float(raw_value) * 1e-3
        return ev_val if unit_basis == "per_atom" else ev_val / n_atoms

    if unit_clean.startswith("ev"):
        ev_val = float(raw_value)
        return ev_val if unit_basis == "per_atom" else ev_val / n_atoms

    return None


def _has_fractional_stoichiometry(formula: str) -> bool:
    return bool(re.search(r"\d+\.\d+", formula))


def detect_conditions_scope(text: str, original_formula: str) -> Literal["ambient_bulk", "out_of_scope"]:
    """Detect non-ambient or out-of-distribution material conditions."""
    if _OUT_OF_SCOPE_RE.search(text):
        return "out_of_scope"
    if _HIGH_PRESSURE_RE.search(text):
        return "out_of_scope"
    temp_match = _HIGH_TEMP_RE.search(text)
    if temp_match and float(temp_match.group(1)) >= 400.0:
        return "out_of_scope"
    if _has_fractional_stoichiometry(original_formula):
        return "out_of_scope"
    return "ambient_bulk"


def detect_claimed_method(text: str) -> Literal["expt", "dft", "unspecified"]:
    has_expt = bool(_EXPT_RE.search(text))
    has_dft = bool(_DFT_RE.search(text))
    if has_expt and not has_dft:
        return "expt"
    if has_dft and not has_expt:
        return "dft"
    return "unspecified"


def extract_phase(text: str) -> Optional[str]:
    """Extract phase / space-group / crystal-system mention if present, else None."""
    parts: list[str] = []
    sg_num_match = _SG_NUMBER_RE.search(text)
    if sg_num_match:
        parts.append(f"SG {sg_num_match.group(1)}")

    for match in _SG_SYMBOL_RE.finditer(text):
        tok = match.group(1)
        if any(c in tok for c in ("-", "_", "/")) and len(tok) >= 3:
            if tok not in parts:
                parts.append(tok)

    for match in _PHASE_KEYWORDS_RE.finditer(text):
        kw = match.group(1)
        if kw.lower() not in {p.lower() for p in parts}:
            parts.append(kw)

    return " ".join(parts) if parts else None


def _extract_formula(sentence: str) -> Optional[str]:
    for match in _FORMULA_TOKEN_RE.finditer(sentence):
        token = match.group(0)
        if token in _NON_FORMULA_TOKENS:
            continue
        # Require either digit or >=2 uppercase/element segments for bare token matching.
        is_single_symbol = len(token) <= 2 and token.isalpha()
        if is_single_symbol:
            continue
        try:
            comp = Composition(token)
            if len(comp.elements) >= 1 and comp.num_atoms > 0:
                return token
        except Exception:
            continue

    single_match = _SINGLE_EL_CONTEXT_RE.search(sentence)
    if single_match:
        sym = single_match.group("sym")
        try:
            Composition(sym)
            return sym
        except Exception:
            return None
    return None


def _detect_property(sentence: str) -> Optional[PropertyType]:
    lower = sentence.lower()
    has_fe = bool(
        re.search(r"formation\s+energ|enthalpy\s+of\s+formation|formation\s+enthalpy|\bdelta\s*h_?f\b", lower)
    )
    has_bg = bool(re.search(r"band[\s-]?gap|energy\s+gap|\be_?g\b", lower))
    if has_fe and not has_bg:
        return "formation_energy"
    if has_bg and not has_fe:
        return "band_gap"
    if has_fe:
        return "formation_energy"
    if has_bg:
        return "band_gap"
    return None


def build_claim_record(
    claim_id: str,
    original_formula: str,
    prop: PropertyType,
    raw_value: float,
    raw_unit: str,
    unit_basis: Optional[UnitBasis] = None,
    phase: Optional[str] = None,
    claimed_method: Literal["expt", "dft", "unspecified"] = "unspecified",
    conditions_scope: Optional[Literal["ambient_bulk", "out_of_scope"]] = None,
    quote_span: str = "",
) -> ClaimRecord:
    """Construct a normalized ClaimRecord from structured fields."""
    reduced_formula, chemsys, _ = normalize_formula(original_formula)
    basis = unit_basis if unit_basis is not None else infer_unit_basis(prop, raw_unit)
    norm_val = convert_to_ev(raw_value, raw_unit, basis, original_formula, prop)
    scope = conditions_scope if conditions_scope is not None else (
        "out_of_scope" if _has_fractional_stoichiometry(original_formula) else "ambient_bulk"
    )
    return ClaimRecord(
        claim_id=claim_id,
        original_formula=original_formula,
        reduced_formula=reduced_formula,
        chemsys=chemsys,
        property=prop,
        raw_value=float(raw_value),
        raw_unit=raw_unit,
        unit_basis=basis,
        norm_value_ev=norm_val,
        phase=phase,
        claimed_method=claimed_method,
        conditions_scope=scope,
        quote_span=quote_span,
    )


_SUBSCRIPT_DIGITS = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
_LATEX_WRAPPER_RE = re.compile(r"\\(?:text|mathrm|mathbf|mathit|rm|ce)\{([^{}]*)\}")
_LATEX_SUB_BRACE_RE = re.compile(r"_\{([^{}]+)\}")
_LATEX_SUB_NUM_RE = re.compile(r"_(\d+(?:\.\d+)?)")
_LATEX_SUP_BRACE_RE = re.compile(r"\^\{([^{}]+)\}")


def normalize_unicode_minus(text: str) -> str:
    """Normalize Unicode minus (U+2212) and en dash (U+2013) to ASCII hyphen-minus."""
    return text.replace("\u2212", "-").replace("\u2013", "-")


def normalize_latex_math(text: str) -> str:
    """Unwrap LaTeX math formatting (\\text{...}, subscripts, $...$) into plain text."""
    cleaned = text
    for _ in range(5):
        updated = _LATEX_WRAPPER_RE.sub(r"\1", cleaned)
        if updated == cleaned:
            break
        cleaned = updated
    cleaned = _LATEX_SUB_BRACE_RE.sub(r"\1", cleaned)
    cleaned = _LATEX_SUB_NUM_RE.sub(r"\1", cleaned)
    cleaned = _LATEX_SUP_BRACE_RE.sub(r"^\1", cleaned)
    cleaned = cleaned.replace("\\,", " ").replace("\\;", " ").replace("\\ ", " ")
    cleaned = re.sub(r"\\approx\b", "approximately", cleaned)
    cleaned = cleaned.replace("$", "")
    return re.sub(r" {2,}", " ", cleaned)


def extract_claims(text: str, doc_id: str = "doc") -> list[ClaimRecord]:
    """Parse free-text LLM output into structured ClaimRecord objects."""
    text = normalize_latex_math(normalize_unicode_minus(text)).translate(_SUBSCRIPT_DIGITS).replace("**", "")
    claims: list[ClaimRecord] = []
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text.strip()) if s.strip()]
    for idx, sentence in enumerate(sentences):
        prop = _detect_property(sentence)
        formula = _extract_formula(sentence)
        val_match = _VALUE_UNIT_RE.search(sentence)
        if prop is None or formula is None or val_match is None:
            continue

        raw_value = float(val_match.group("val"))
        raw_unit = re.sub(r"\s+", "", val_match.group("unit"))
        post_text = val_match.group("post") or ""

        unit_basis = infer_unit_basis(prop, raw_unit, post_text=post_text, context=sentence)
        phase = extract_phase(sentence)
        claimed_method = detect_claimed_method(sentence)
        conditions_scope = detect_conditions_scope(sentence, formula)

        claims.append(
            build_claim_record(
                claim_id=f"{doc_id}::c{idx}",
                original_formula=formula,
                prop=prop,
                raw_value=raw_value,
                raw_unit=raw_unit,
                unit_basis=unit_basis,
                phase=phase,
                claimed_method=claimed_method,
                conditions_scope=conditions_scope,
                quote_span=sentence,
            )
        )
    return claims
