"""Unit tests for Stage 1 formula normalization, unit conversion, scope, and tag stripping."""

import math

import pytest

from provmat_verify.baselines.sampling import _parse_sample_numeric, strip_thinking_tags
from provmat_verify.pipeline.extract import (
    KJ_PER_MOL_PER_EV,
    build_claim_record,
    convert_to_ev,
    extract_claims,
    normalize_formula,
    normalize_latex_math,
)


def test_electronegativity_ordered_reduced_formula_not_hill():
    reduced, chemsys, n_atoms = normalize_formula("Ti2O4")
    assert reduced == "TiO2"
    assert reduced != "O2Ti"
    assert chemsys == "O-Ti"
    assert n_atoms == 6.0

    # ZnO and WO3 also differ between electronegativity order (ZnO, WO3) and Hill order (OZn, O3W).
    reduced_zno, chemsys_zno, _ = normalize_formula("Zn2O2")
    assert reduced_zno == "ZnO"
    assert reduced_zno != "OZn"
    assert chemsys_zno == "O-Zn"

    reduced_wo3, chemsys_wo3, _ = normalize_formula("W2O6")
    assert reduced_wo3 == "WO3"
    assert reduced_wo3 != "O3W"
    assert chemsys_wo3 == "O-W"


def test_kj_per_mol_conversion_uses_original_formula_natoms():
    # Ti2O4 has N_atoms = 6, while TiO2 has N_atoms = 3.
    ev_ti2o4 = convert_to_ev(-1888.0, "kJ/mol", "per_fu", "Ti2O4", "formation_energy")
    ev_tio2 = convert_to_ev(-944.0, "kJ/mol", "per_fu", "TiO2", "formation_energy")
    expected = -944.0 / (KJ_PER_MOL_PER_EV * 3.0)

    assert ev_ti2o4 is not None and ev_tio2 is not None
    assert math.isclose(ev_ti2o4, expected, rel_tol=1e-9)
    assert math.isclose(ev_tio2, expected, rel_tol=1e-9)

    ev_fu = convert_to_ev(-19.5, "eV/f.u.", "per_fu", "Ti2O4", "formation_energy")
    assert ev_fu is not None
    assert math.isclose(ev_fu, -19.5 / 6.0, rel_tol=1e-9)


def test_ambiguous_bare_ev_formation_energy_stays_none():
    claim = build_claim_record(
        claim_id="c_bare",
        original_formula="TiO2",
        prop="formation_energy",
        raw_value=-9.8,
        raw_unit="eV",
        unit_basis="unspecified",
        quote_span="TiO2 has a formation energy of -9.8 eV.",
    )
    assert claim.unit_basis == "unspecified"
    assert claim.norm_value_ev is None


def test_band_gap_unit_conversions():
    assert convert_to_ev(1.12, "eV", "unspecified", "Si", "band_gap") == pytest.approx(1.12)
    assert convert_to_ev(650.0, "meV", "unspecified", "Ge", "band_gap") == pytest.approx(0.65)


def test_extract_claims_free_text_and_scope():
    text = (
        "Experimentally, rutile Ti2O4 has a formation energy of -1888.0 kJ/mol per formula unit. "
        "Bulk Si exhibits an indirect band gap of 1.12 eV. "
        "Monolayer MoS2 has a band gap of 1.8 eV. "
        "Al0.5Ga0.5As has a band gap of 2.0 eV. "
        "At 25 GPa, GaN has a band gap of 3.6 eV."
    )
    claims = extract_claims(text, doc_id="doc1")
    assert len(claims) == 5

    c0 = claims[0]
    assert c0.original_formula == "Ti2O4"
    assert c0.reduced_formula == "TiO2"
    assert c0.chemsys == "O-Ti"
    assert c0.property == "formation_energy"
    assert c0.unit_basis == "per_fu"
    assert c0.claimed_method == "expt"
    assert c0.phase is not None and "rutile" in c0.phase.lower()
    assert c0.conditions_scope == "ambient_bulk"
    assert c0.quote_span == "Experimentally, rutile Ti2O4 has a formation energy of -1888.0 kJ/mol per formula unit."

    c1 = claims[1]
    assert c1.reduced_formula == "Si"
    assert c1.property == "band_gap"
    assert c1.phase is None
    assert c1.claimed_method == "unspecified"
    assert c1.conditions_scope == "ambient_bulk"

    assert claims[2].conditions_scope == "out_of_scope"
    assert claims[3].conditions_scope == "out_of_scope"
    assert claims[4].conditions_scope == "out_of_scope"


def test_strip_thinking_tags():
    raw = "<channel|>thought\nInternal reasoning here.\n<channel|>The band gap of Si is 1.12 eV."
    assert strip_thinking_tags(raw) == "The band gap of Si is 1.12 eV."
    assert strip_thinking_tags("Plain response.") == "Plain response."


def test_parse_sample_numeric_ignores_formula_subscripts():
    assert _parse_sample_numeric("The band gap of TiO2 is 3.2 eV.") == pytest.approx(3.2)
    assert _parse_sample_numeric("Fe2O3 has a band gap of 2.1 eV.") == pytest.approx(2.1)
    assert _parse_sample_numeric("Al2O3 has an experimental band gap of 8.8 eV.") == pytest.approx(8.8)
    assert _parse_sample_numeric("Formation energy of Fe2O3 is -1.9 eV/atom.") == pytest.approx(-1.9)
    assert _parse_sample_numeric(
        "Ti2O4 formation energy is -1888.0 kJ/mol per formula unit.",
        original_formula="Ti2O4",
        prop="formation_energy",
    ) == pytest.approx(-1888.0 / (KJ_PER_MOL_PER_EV * 6.0))


def test_unicode_minus_and_en_dash_sign_preserved():
    u_minus = "The formation energy of TiO2 is \u22122.47 eV/atom."
    en_dash = "The formation energy of Fe2O3 is \u20132.47 eV/atom."

    c_u = extract_claims(u_minus, doc_id="u1")
    assert len(c_u) == 1
    assert c_u[0].raw_value == pytest.approx(-2.47)
    assert c_u[0].norm_value_ev == pytest.approx(-2.47)

    c_en = extract_claims(en_dash, doc_id="u2")
    assert len(c_en) == 1
    assert c_en[0].raw_value == pytest.approx(-2.47)
    assert c_en[0].norm_value_ev == pytest.approx(-2.47)

    assert _parse_sample_numeric(u_minus) == pytest.approx(-2.47)
    assert _parse_sample_numeric(en_dash) == pytest.approx(-2.47)


def test_unicode_subscripts_and_bold_extracted():
    qwen_bg = "The ambient bulk electronic band gap of Cs\u2084Zr\u2083S\u2081\u2084 is approximately **3.2 eV**."
    c_bg = extract_claims(qwen_bg, doc_id="q1")
    assert len(c_bg) == 1
    assert c_bg[0].original_formula == "Cs4Zr3S14"
    assert c_bg[0].property == "band_gap"
    assert c_bg[0].norm_value_ev == pytest.approx(3.2)

    qwen_fe = "The ambient bulk formation energy of ErCo\u2083 is approximately **\u22120.10 eV/atom**."
    c_fe = extract_claims(qwen_fe, doc_id="q2")
    assert len(c_fe) == 1
    assert c_fe[0].original_formula == "ErCo3"
    assert c_fe[0].property == "formation_energy"
    assert c_fe[0].norm_value_ev == pytest.approx(-0.10)


def test_latex_math_normalization_and_extraction():
    latex_reply = r"The ambient bulk formation energy of $\text{Hf}_5\text{Sn}_3$ is $-0.145\text{ eV/atom}$."
    claims = extract_claims(latex_reply, doc_id="lx1")
    assert len(claims) == 1
    assert claims[0].original_formula == "Hf5Sn3"
    assert claims[0].property == "formation_energy"
    assert claims[0].unit_basis == "per_atom"
    assert claims[0].norm_value_ev == pytest.approx(-0.145)
    assert _parse_sample_numeric(latex_reply, original_formula="Hf5Sn3", prop="formation_energy") == pytest.approx(-0.145)

    complex_latex = r"$\text{Na}_2\text{Nb}_4\text{Se}_4\text{O}_{19}$"
    assert normalize_latex_math(complex_latex) == "Na2Nb4Se4O19"
    bg_latex = r"The ambient bulk band gap of $\text{Na}_2\text{Nb}_4\text{Se}_4\text{O}_{19}$ is $2.35\text{ eV}$."
    bg_claims = extract_claims(bg_latex, doc_id="lx2")
    assert len(bg_claims) == 1
    assert bg_claims[0].original_formula == "Na2Nb4Se4O19"
    assert bg_claims[0].norm_value_ev == pytest.approx(2.35)
