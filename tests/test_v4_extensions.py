"""Tests covering all v4 extension items (Steps 4-12, B1-B5, A1-A6, metrics, reproducibility)."""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Lattice, Structure

from provmat_verify.baselines.naive_multidb import (
    verify_ablation_binary_forced,
    verify_ablation_functional_guard,
    verify_ablation_no_provenance,
    verify_ablation_one_db,
    verify_multidb_phase_agnostic,
)
from provmat_verify.baselines.retrieval_semantic import (
    HALLUMAT_DIFFERENCES,
    evaluate_b4_retrieval_semantic,
    evaluate_b5_hallumat_style,
)
from provmat_verify.data_prep.align_polymorphs import classify_structure_pair
from provmat_verify.data_prep.split_matminer import inspect_experimental_datasets, split_random_vs_chemsys
from provmat_verify.eval.controlled_suite import (
    build_controlled_suite,
    run_controlled_evaluation,
    run_functional_mismatch_evaluation,
)
from provmat_verify.eval.metrics import (
    bootstrap_metrics_by_chemsys,
    compute_matched_coverage_metrics,
    compute_verification_metrics,
)
from provmat_verify.eval.natural_llm_audit import compute_adjudication_agreement, export_manual_audit_sheet
from provmat_verify.eval.slices import evaluate_error_slices
from provmat_verify.pipeline.calibrate import calibrate_dev_decision_multiplier, calibrate_envelopes
from provmat_verify.pipeline.evidence import build_evidence_record, write_evidence_report
from provmat_verify.pipeline.extract import build_claim_record
from provmat_verify.pipeline.provenance import assess_provenance_compatibility
from provmat_verify.pipeline.verifier import verify_claim
from provmat_verify.schemas import PolymorphRecord


def _envelopes_ok() -> dict:
    return {
        "calibration_version": "v4.0",
        "formation_energy": {"calibrated_tol": 0.20, "sufficient_calibration": True},
        "band_gap_semilocal": {"calibrated_tol": 0.25, "sufficient_calibration": True},
        "band_gap_higher_rung": {"calibrated_tol": 0.35, "sufficient_calibration": True},
    }


def test_item1_structure_match_classes_and_unresolved_verdict():
    matcher = StructureMatcher()
    s1 = Structure(Lattice.cubic(4.20), ["Mg", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    s1_eq = Structure(Lattice.cubic(4.45), ["Mg", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    s_diff = Structure(Lattice.hexagonal(3.2, 5.2), ["Mg", "O"], [[0, 0, 0], [1 / 3, 2 / 3, 0.5]])

    c_exact, d_exact = classify_structure_pair(s1, s1, 225, 225, matcher)
    assert c_exact == "exact" and d_exact["sg_equal"] is True

    c_equiv, _ = classify_structure_pair(s1, s1_eq, 225, 221, matcher)
    assert c_equiv == "equivalent"

    c_diff, _ = classify_structure_pair(s1, s_diff, 225, 186, matcher)
    assert c_diff == "different_polymorph"

    c_unres, _ = classify_structure_pair(s1, None, 225, 225, matcher)
    assert c_unres == "unresolved"

    poly_unres = PolymorphRecord(
        polymorph_key="MgO::mp-1+JVASP-1",
        reduced_formula="MgO",
        mp_id="mp-1",
        jid="JVASP-1",
        space_group_mp=225,
        space_group_jarvis=225,
        structure_matched=False,
        e_hull_mp=0.0,
        e_hull_jarvis=0.0,
        mp_formation_e=-3.1,
        jarvis_formation_e=-3.05,
        mp_bandgap_pbe=4.5,
        mp_bandgap_r2scan=None,
        jarvis_bandgap_optb88=4.5,
        jarvis_bandgap_mbj=None,
        is_hubbard_mp=False,
        db_versions={"mp": "2024", "jarvis": "2024"},
        struct_match_class="unresolved",
    )
    claim = build_claim_record("c_unres", "MgO", "formation_energy", -3.08, "eV/atom", "per_atom")
    res = verify_claim(claim, {"MgO": [poly_unres]}, _envelopes_ok())
    assert res.verdict == "Unverifiable"
    assert res.reason_code == "STRUCT_UNRESOLVED"


def test_item2_provenance_compatibility_and_isolation_from_numerics():
    poly_base = PolymorphRecord(
        polymorph_key="FeO::mp-1+JVASP-1",
        reduced_formula="FeO",
        mp_id="mp-1",
        jid="JVASP-1",
        space_group_mp=225,
        space_group_jarvis=225,
        structure_matched=True,
        e_hull_mp=0.0,
        e_hull_jarvis=0.0,
        mp_formation_e=-1.80,
        jarvis_formation_e=-1.75,
        mp_bandgap_pbe=0.0,
        mp_bandgap_r2scan=None,
        jarvis_bandgap_optb88=0.0,
        jarvis_bandgap_mbj=None,
        is_hubbard_mp=True,
        db_versions={"mp": "2024", "jarvis": "2024"},
        struct_match_class="exact",
    )
    # Numerically identical (-1.80), yet claim states pure PBE (non-+U) against Hubbard MP -> low -> PROVENANCE_INCOMPATIBLE.
    c_low = build_claim_record(
        "c_low", "FeO", "formation_energy", -1.80, "eV/atom", "per_atom",
        claimed_method="dft", quote_span="PBE DFT formation energy of FeO is -1.80 eV/atom.",
    )
    assert assess_provenance_compatibility(c_low, poly_base) == "low"
    res_low = verify_claim(c_low, {"FeO": [poly_base]}, _envelopes_ok())
    assert res_low.verdict == "Unverifiable"
    assert res_low.reason_code == "PROVENANCE_INCOMPATIBLE"

    # Missing is_hubbard_mp -> conditional (NOT unknown), yielding non-zero coverage.
    poly_cond = PolymorphRecord(**{**poly_base.__dict__, "is_hubbard_mp": None})
    c_cond = build_claim_record("c_cond", "FeO", "formation_energy", -1.80, "eV/atom", "per_atom")
    assert assess_provenance_compatibility(c_cond, poly_cond) == "conditional"
    res_cond = verify_claim(c_cond, {"FeO": [poly_cond]}, _envelopes_ok())
    assert res_cond.verdict == "Supported"

    # Explicitly unknown reference convention -> unknown -> PROVENANCE_INCOMPATIBLE.
    poly_unk = PolymorphRecord(**{**poly_base.__dict__, "db_versions": {"reference_convention": "unknown"}})
    assert assess_provenance_compatibility(c_cond, poly_unk) == "unknown"
    assert verify_claim(c_cond, {"FeO": [poly_unk]}, _envelopes_ok()).reason_code == "PROVENANCE_INCOMPATIBLE"

    # Non-Hubbard matched pair -> high.
    poly_high = PolymorphRecord(**{**poly_base.__dict__, "is_hubbard_mp": False})
    assert assess_provenance_compatibility(c_cond, poly_high) == "high"


def test_item3_insufficient_calibration_and_dev_decision_freeze(tmp_path):
    # Fewer than min_pairs=30 -> INSUFFICIENT_CALIBRATION without silent fallback.
    small_aligned = pd.DataFrame(
        [
            {
                "reduced_formula": f"Mg{i + 1}O",
                "chemsys": f"Mg-O-{i + 1}",
                "structure_matched": True,
                "struct_match_class": "exact",
                "mp_formation_e": -3.0,
                "jarvis_formation_e": -2.95,
                "mp_bandgap_pbe": 2.0,
                "jarvis_bandgap_optb88": 2.1,
                "jarvis_bandgap_mbj": None,
            }
            for i in range(5)
        ]
    )
    env_small = calibrate_envelopes(
        data_dir=tmp_path,
        outputs_dir=tmp_path,
        min_pairs=30,
        aligned_df=small_aligned,
        test_chemsys_list=["Cu-O"],
    )
    assert env_small["formation_energy"]["status"] == "INSUFFICIENT_CALIBRATION"
    assert env_small["formation_energy"]["calibrated_tol"] is None
    assert (tmp_path / "data_limitations.json").exists()

    poly = PolymorphRecord(
        polymorph_key="MgO::mp-1+JVASP-1",
        reduced_formula="MgO",
        mp_id="mp-1",
        jid="JVASP-1",
        space_group_mp=225,
        space_group_jarvis=225,
        structure_matched=True,
        e_hull_mp=0.0,
        e_hull_jarvis=0.0,
        mp_formation_e=-3.0,
        jarvis_formation_e=-2.95,
        mp_bandgap_pbe=2.0,
        mp_bandgap_r2scan=None,
        jarvis_bandgap_optb88=2.1,
        jarvis_bandgap_mbj=None,
        is_hubbard_mp=False,
        db_versions={},
        struct_match_class="exact",
    )
    claim = build_claim_record("c_insuff", "MgO", "formation_energy", -2.98, "eV/atom", "per_atom")
    res_insuff = verify_claim(claim, {"MgO": [poly]}, env_small)
    assert res_insuff.verdict == "Unverifiable"
    assert res_insuff.reason_code == "INSUFFICIENT_CALIBRATION"

    # Dev decision calibration selects smallest multiplier meeting target_far and freezes to frozen_params.json.
    c_dev = build_claim_record("c_dev", "MgO", "formation_energy", -2.68, "eV/atom", "per_atom")
    frozen = calibrate_dev_decision_multiplier(
        dev_claims=[c_dev],
        dev_gt=["Supported"],
        verify_fn=lambda c, m: verify_claim(c, {"MgO": [poly]}, _envelopes_ok(), decision_multiplier=m).verdict,
        test_chemsys_list=["Cu-O"],
        data_dir=tmp_path,
        outputs_dir=tmp_path,
        candidate_multipliers=(0.5, 1.0, 1.5),
        target_far=0.10,
    )
    assert frozen["chosen_multiplier"] == 1.5
    assert (tmp_path / "frozen_params.json").exists()


def test_item4_structural_perturbations_and_adjudication_kappa(tmp_path):
    expt_df = pd.DataFrame(
        [
            {"original_formula": "TiO2", "property": "formation_energy", "expt_value_ev": -3.22},
            {"original_formula": "ZnO", "property": "band_gap", "expt_value_ev": 3.37},
        ]
    )
    suite = build_controlled_suite(expt_df, seed=42, include_structural_perturbations=True)
    ptypes = {ex.perturbation_type for ex in suite if ex.perturbation_type}
    assert ptypes == {"numeric", "unit", "formula", "sg_invariant", "property"}

    claims = [ex.claim for ex in suite[:4]]
    audit_csv = export_manual_audit_sheet(
        claims,
        output_csv=tmp_path / "audit.csv",
        tolerance_labels={c.claim_id: "Supported" for c in claims},
    )
    df_audit = pd.read_csv(audit_csv)
    assert "adjudicated_label" in df_audit.columns

    # Empty adjudicated_label -> NOT_AVAILABLE logged to data_limitations.json.
    res_empty = compute_adjudication_agreement(audit_csv, tmp_path / "agree_empty.json", tmp_path)
    assert "NOT_AVAILABLE" in res_empty["status"]

    # Fill adjudicated_label and compute Cohen's kappa.
    df_audit["adjudicated_label"] = ["Supported", "Supported", "Contradicted", "Supported"]
    df_audit["tolerance_label"] = ["Supported", "Supported", "Contradicted", "Contradicted"]
    df_audit.to_csv(audit_csv, index=False)
    res_filled = compute_adjudication_agreement(audit_csv, tmp_path / "agree.json", tmp_path)
    assert res_filled["status"] == "COMPUTED"
    assert res_filled["percent_agreement"] == pytest.approx(0.75)
    assert res_filled["cohens_kappa"] is not None


def test_item5_single_db_support_and_evidence_strength():
    poly_single = PolymorphRecord(
        polymorph_key="TiO2::mp-2657",
        reduced_formula="TiO2",
        mp_id="mp-2657",
        jid=None,
        space_group_mp=136,
        space_group_jarvis=None,
        structure_matched=False,
        e_hull_mp=0.0,
        e_hull_jarvis=None,
        mp_formation_e=-3.25,
        jarvis_formation_e=None,
        mp_bandgap_pbe=1.80,
        mp_bandgap_r2scan=None,
        jarvis_bandgap_optb88=None,
        jarvis_bandgap_mbj=None,
        is_hubbard_mp=False,
        db_versions={"mp": "2024"},
    )
    c = build_claim_record("c_single", "TiO2", "formation_energy", -3.20, "eV/atom", "per_atom")
    res = verify_claim(c, {"TiO2": [poly_single]}, _envelopes_ok())
    assert res.verdict == "Supported"
    assert res.evidence_strength == "single_db"


def test_item6_evidence_report_jsonl(tmp_path):
    poly = PolymorphRecord(
        polymorph_key="TiO2::mp-2657+JVASP-1002",
        reduced_formula="TiO2",
        mp_id="mp-2657",
        jid="JVASP-1002",
        space_group_mp=136,
        space_group_jarvis=136,
        structure_matched=True,
        e_hull_mp=0.0,
        e_hull_jarvis=0.0,
        mp_formation_e=-3.25,
        jarvis_formation_e=-3.20,
        mp_bandgap_pbe=1.80,
        mp_bandgap_r2scan=None,
        jarvis_bandgap_optb88=1.85,
        jarvis_bandgap_mbj=3.05,
        is_hubbard_mp=False,
        db_versions={"mp": "2024", "jarvis": "2024"},
        struct_match_class="exact",
        struct_match_details={"sg_equal": True},
    )
    c = build_claim_record("c_evid", "Ti2O4", "formation_energy", -3.22, "eV/atom", "per_atom")
    res = verify_claim(c, {"TiO2": [poly]}, _envelopes_ok())
    rec = build_evidence_record(c, res, {"TiO2": [poly]}, _envelopes_ok())
    out = write_evidence_report([rec], tmp_path / "evidence_report.jsonl")
    loaded = json.loads(out.read_text(encoding="utf-8").strip())
    for key in (
        "claim_id", "material", "property", "llm_value", "database_values_and_ids",
        "structural_match_class", "structural_match_details", "provenance_compat",
        "disagreement", "decision", "reason_code", "original_unit", "normalized_unit",
        "retrieval_date", "database_versions", "calibration_version",
    ):
        assert key in loaded


def test_item7_b4_and_b5_hallumat_baselines():
    poly = PolymorphRecord(
        polymorph_key="TiO2::mp-2657+JVASP-1002",
        reduced_formula="TiO2",
        mp_id="mp-2657",
        jid="JVASP-1002",
        space_group_mp=136,
        space_group_jarvis=136,
        structure_matched=True,
        e_hull_mp=0.0,
        e_hull_jarvis=0.0,
        mp_formation_e=-3.25,
        jarvis_formation_e=-3.20,
        mp_bandgap_pbe=1.80,
        mp_bandgap_r2scan=None,
        jarvis_bandgap_optb88=1.85,
        jarvis_bandgap_mbj=3.05,
        is_hubbard_mp=False,
        db_versions={},
    )
    c = build_claim_record(
        "c_b45", "TiO2", "formation_energy", -3.22, "eV/atom", "per_atom",
        quote_span="TiO2 formation energy is -3.22 eV/atom.",
    )
    b4_res, b4_scores = evaluate_b4_retrieval_semantic([c], {"TiO2": [poly]}, use_pytorch=False)
    assert "c_b45" in b4_res and 0.0 <= b4_scores["c_b45"] <= 1.0
    b5_res = evaluate_b5_hallumat_style(
        [c],
        {"TiO2": [poly]},
        samples_by_claim={"c_b45": ["TiO2 formation energy is -3.20 eV/atom."] * 4},
        b4_scores=b4_scores,
        use_pytorch=False,
    )
    assert "c_b45" in b5_res
    assert len(HALLUMAT_DIFFERENCES) >= 2


def test_item8_ablations_a1_to_a6_and_error_slices(tmp_path):
    poly = PolymorphRecord(
        polymorph_key="FeO::mp-1+JVASP-1",
        reduced_formula="FeO",
        mp_id="mp-1",
        jid="JVASP-1",
        space_group_mp=225,
        space_group_jarvis=225,
        structure_matched=True,
        e_hull_mp=0.0,
        e_hull_jarvis=0.0,
        mp_formation_e=-1.80,
        jarvis_formation_e=-1.75,
        mp_bandgap_pbe=0.0,
        mp_bandgap_r2scan=None,
        jarvis_bandgap_optb88=0.0,
        jarvis_bandgap_mbj=None,
        is_hubbard_mp=True,
        db_versions={},
        struct_match_class="exact",
    )
    c_pbe = build_claim_record(
        "c_a1", "FeO", "formation_energy", -1.78, "eV/atom", "per_atom",
        claimed_method="dft", quote_span="PBE DFT formation energy of FeO is -1.78 eV/atom.",
    )
    # A1 ignores provenance incompatibility; A4 forces non-Unverifiable binary verdict; A5 uses MP only.
    assert verify_claim(c_pbe, {"FeO": [poly]}, _envelopes_ok()).verdict == "Unverifiable"
    assert verify_ablation_no_provenance(c_pbe, {"FeO": [poly]}, _envelopes_ok()).verdict == "Supported"
    assert verify_ablation_binary_forced(c_pbe, {"FeO": [poly]}, _envelopes_ok()).verdict in {"Supported", "Contradicted"}
    assert verify_ablation_one_db(c_pbe, {"FeO": [poly]}, db="mp", envelopes=_envelopes_ok()).verdict == "Unverifiable"

    # A6 random split leaks chemsys while GroupShuffleSplit does not.
    df_a6 = pd.DataFrame(
        [
            {"original_formula": "TiO2", "chemsys": "O-Ti"},
            {"original_formula": "Ti2O4", "chemsys": "O-Ti"},
            {"original_formula": "Ti3O5", "chemsys": "O-Ti"},
            {"original_formula": "ZnO", "chemsys": "O-Zn"},
            {"original_formula": "FeO", "chemsys": "Fe-O"},
            {"original_formula": "Al2O3", "chemsys": "Al-O"},
        ]
    )
    a6_res = split_random_vs_chemsys(df_a6, test_size=0.33, random_state=42, outputs_dir=tmp_path)
    assert a6_res["chemsys_group_split"]["leaked_chemsys_count"] == 0

    # 6 Error slices output.
    c_miss = build_claim_record("c_miss", "ZrO2", "band_gap", 5.0, "eV")
    c_unit = build_claim_record("c_unit", "FeO", "formation_energy", -1.78, "eV", "unspecified")
    claims = [c_pbe, c_miss, c_unit]
    results = [verify_claim(c, {"FeO": [poly]}, _envelopes_ok()) for c in claims]
    slices_df = evaluate_error_slices(
        claims, results, ["Supported", "Contradicted", "Supported"], {"FeO": [poly]}, calib_chemsys={"O-Zn"}, n_boot=50
    )
    assert set(slices_df["slice"]) == {
        "unseen_chemsys", "unseen_polymorphs", "missing_records",
        "conflicting_methods", "incorrect_units", "incomplete_provenance",
    }


def test_item9_experimental_dataset_limitations(tmp_path):
    no_phase_df = pd.DataFrame([{"formula": "TiO2", "e_form": -3.26}])
    with_phase_df = pd.DataFrame([{"formula": "TiO2", "gap expt": 3.05, "phase": "rutile"}])
    rep = inspect_experimental_datasets({"fe_ds": no_phase_df, "bg_ds": with_phase_df}, outputs_dir=tmp_path)
    assert "NOT_AVAILABLE" in rep["fe_ds"]["phase_column"]
    assert rep["bg_ds"]["n_polymorph_rows"] == 1
    assert (tmp_path / "expt_polymorph_subset.parquet").exists()
    assert (tmp_path / "data_limitations.json").exists()


def test_item10_and_item11_make_tables_and_reproduce(tmp_path):
    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from scripts.make_tables import build_all_tables

    assert (repo_root / "reproduce.md").exists()
    # Missing outputs -> NOT_AVAILABLE logged to data_limitations.json cleanly without crashing.
    status = build_all_tables(outputs_dir=tmp_path)
    assert "NOT_AVAILABLE" in status["table1_natural_llm_metrics"]
    assert (tmp_path / "data_limitations.json").exists()


def test_v6_mbj_fallthrough_metal_exclusion_coverage_guard_and_slices(tmp_path):
    # (b) TB-mBJ polymorph falls through cleanly to calibrated semilocal guard when higher_rung is uncalibrated.
    env_uncal_hr = {
        "calibration_version": "v4.0",
        "formation_energy": {"calibrated_tol": 0.20, "sufficient_calibration": True},
        "band_gap_semilocal": {"calibrated_tol": 0.25, "sufficient_calibration": True},
        "band_gap_higher_rung": {"n_pairs": 0, "sufficient_calibration": False, "calibrated_tol": None},
    }
    poly_mbj = PolymorphRecord(
        polymorph_key="TiO2::mp-2657+JVASP-1002",
        reduced_formula="TiO2",
        mp_id="mp-2657",
        jid="JVASP-1002",
        space_group_mp=136,
        space_group_jarvis=136,
        structure_matched=True,
        e_hull_mp=0.0,
        e_hull_jarvis=0.0,
        mp_formation_e=-3.25,
        jarvis_formation_e=-3.20,
        mp_bandgap_pbe=1.80,
        mp_bandgap_r2scan=None,
        jarvis_bandgap_optb88=1.85,
        jarvis_bandgap_mbj=3.05,
        is_hubbard_mp=None,
        db_versions={"mp": "2026"},
        struct_match_class="exact",
    )
    c_bg_expt = build_claim_record("c_mbj_fall", "TiO2", "band_gap", 3.05, "eV")
    res_bg = verify_claim(c_bg_expt, {"TiO2": [poly_mbj]}, env_uncal_hr)
    assert res_bg.reason_code != "INSUFFICIENT_CALIBRATION"
    assert res_bg.verdict == "Unverifiable"
    ev_rec = build_evidence_record(c_bg_expt, res_bg, {"TiO2": [poly_mbj]}, env_uncal_hr)
    assert ev_rec["supplementary_evidence"]["tb_mbj_bandgap_ev"]["TiO2::mp-2657+JVASP-1002"] == pytest.approx(3.05)

    # (c) 0.0-vs-0.0 metal pairs are excluded from band_gap_semilocal calibration.
    cal_rows = [
        {
            "reduced_formula": f"Fe{i + 1}Al",
            "chemsys": f"Al-Fe-{i + 1}",
            "structure_matched": True,
            "struct_match_class": "exact",
            "mp_formation_e": -0.5,
            "jarvis_formation_e": -0.45,
            "mp_bandgap_pbe": 0.0,
            "jarvis_bandgap_optb88": 0.0,
        }
        for i in range(8)
    ] + [
        {
            "reduced_formula": f"Mg{i + 1}O",
            "chemsys": f"Mg-O-{i + 1}",
            "structure_matched": True,
            "struct_match_class": "exact",
            "mp_formation_e": -3.0,
            "jarvis_formation_e": -2.9,
            "mp_bandgap_pbe": 2.0,
            "jarvis_bandgap_optb88": 2.5,
        }
        for i in range(4)
    ]
    env_metals = calibrate_envelopes(
        data_dir=tmp_path,
        outputs_dir=tmp_path,
        min_pairs=4,
        bg_semilocal_quantile=0.80,
        bg_semilocal_clip_max=0.60,
        aligned_df=pd.DataFrame(cal_rows),
        test_chemsys_list=["Cu-O"],
    )
    assert env_metals["band_gap_semilocal"]["n_total_pairs"] == 12
    assert env_metals["band_gap_semilocal"]["n_nonmetal_pairs"] == 4
    assert env_metals["band_gap_semilocal"]["calibrated_tol"] == pytest.approx(0.50)

    # (d) calibrate_dev_decision_multiplier raises RuntimeError when dev_coverage < min_dev_coverage.
    c_ood_dev = build_claim_record(
        "c_ood_dev", "TiO2", "band_gap", 3.0, "eV", conditions_scope="out_of_scope"
    )
    with pytest.raises(RuntimeError):
        calibrate_dev_decision_multiplier(
            dev_claims=[c_ood_dev],
            dev_gt=["Supported"],
            verify_fn=lambda c, m: verify_claim(c, {"TiO2": [poly_mbj]}, env_uncal_hr, decision_multiplier=m).verdict,
            test_chemsys_list=["Cu-O"],
            data_dir=tmp_path,
            outputs_dir=tmp_path,
            candidate_multipliers=(1.0, 2.0),
            target_far=0.10,
            min_dev_coverage=0.30,
        )

    # (f) slices.py must NOT place valid band_gap claims (unit_basis="unspecified") in incorrect_units.
    c_valid_bg = build_claim_record("c_bg_ok", "TiO2", "band_gap", 1.82, "eV")
    res_ok = verify_claim(c_valid_bg, {"TiO2": [poly_mbj]}, env_uncal_hr)
    sl_df = evaluate_error_slices([c_valid_bg], [res_ok], ["Supported"], {"TiO2": [poly_mbj]}, n_boot=10)
    inc_units_n = int(sl_df.loc[sl_df["slice"] == "incorrect_units", "n"].iloc[0])
    assert inc_units_n == 0

    # Also verify fractional formula separation and phaseinfo detection in split_matminer.py.
    from provmat_verify.data_prep.split_matminer import split_matminer_datasets

    frac_bench = pd.DataFrame(
        [
            {"original_formula": "Hg0.7Cd0.3Te", "property": "band_gap", "expt_value_ev": 0.25},
            {"original_formula": "TiO2", "property": "band_gap", "expt_value_ev": 3.05},
            {"original_formula": "ZnO", "property": "band_gap", "expt_value_ev": 3.37},
        ]
    )
    dev_f, test_f, _ = split_matminer_datasets(
        data_dir=tmp_path / "frac_split",
        test_size=0.5,
        random_state=42,
        benchmark_df=frac_bench,
        outputs_dir=tmp_path,
    )
    assert "Hg0.7Cd0.3Te" not in set(dev_f["original_formula"]) | set(test_f["original_formula"])
    frac_saved = pd.read_parquet(tmp_path / "frac_split" / "expt_fractional_ood.parquet")
    assert list(frac_saved["original_formula"]) == ["Hg0.7Cd0.3Te"]

    phaseinfo_df = pd.DataFrame([{"formula": "TiO2", "e_form expt": -3.26, "pearson symbol": "tP6", "space group": "P42/mnm"}])
    rep_pi = inspect_experimental_datasets({"pi_ds": phaseinfo_df}, outputs_dir=tmp_path)
    assert rep_pi["pi_ds"]["phase_column"] == "space group"
    assert rep_pi["pi_ds"]["n_polymorph_rows"] == 1

    phaseinfo_only = pd.DataFrame([{"formula": "TiO2", "e_form": -3.26, "phaseinfo": "rutile"}])
    rep_p2 = inspect_experimental_datasets({"p2_ds": phaseinfo_only}, outputs_dir=tmp_path)
    assert rep_p2["p2_ds"]["phase_column"] == "phaseinfo"


def test_v7_clean_ablations_support_precision_matched_cov_and_functional_mismatch():
    env = _envelopes_ok()
    # 1. Fixed A2 preserves semilocal band-gap upper-bound abstention on single polymorphs;
    # Functional-guard ablation drops that guard and marks it Contradicted.
    poly_gap = PolymorphRecord(
        polymorph_key="SrO::mp-2472+JVASP-100",
        reduced_formula="SrO",
        mp_id="mp-2472",
        jid="JVASP-100",
        space_group_mp=225,
        space_group_jarvis=225,
        structure_matched=True,
        e_hull_mp=0.0,
        e_hull_jarvis=0.0,
        mp_formation_e=-3.0,
        jarvis_formation_e=-2.95,
        mp_bandgap_pbe=3.20,
        mp_bandgap_r2scan=None,
        jarvis_bandgap_optb88=3.40,
        jarvis_bandgap_mbj=None,
        is_hubbard_mp=None,
        db_versions={},
        struct_match_class="exact",
    )
    poly_unstable = PolymorphRecord(
        polymorph_key="SrO::mp-9999",
        reduced_formula="SrO",
        mp_id="mp-9999",
        jid=None,
        space_group_mp=186,
        space_group_jarvis=None,
        structure_matched=False,
        e_hull_mp=0.80,
        e_hull_jarvis=None,
        mp_formation_e=-1.0,
        jarvis_formation_e=None,
        mp_bandgap_pbe=0.0,
        mp_bandgap_r2scan=None,
        jarvis_bandgap_optb88=None,
        jarvis_bandgap_mbj=None,
        is_hubbard_mp=None,
        db_versions={},
    )
    c_sro = build_claim_record("c_sro", "SrO", "band_gap", 5.70, "eV")
    assert verify_multidb_phase_agnostic(c_sro, {"SrO": [poly_gap]}, envelopes=env).verdict == "Unverifiable"
    assert verify_ablation_functional_guard(c_sro, {"SrO": [poly_gap]}, envelopes=env).verdict == "Contradicted"
    assert verify_multidb_phase_agnostic(c_sro, {"SrO": [poly_gap, poly_unstable]}, envelopes=env, enforce_tau_hull=False).reason_code == "HIGH_SPREAD"

    # 2. Support precision, false-support rate, and cluster bootstrap CIs.
    m = compute_verification_metrics(
        ["Supported", "Supported", "Contradicted", "Unverifiable"],
        ["Supported", "Contradicted", "Contradicted", "Supported"],
    )
    assert m["precision_supported"] == pytest.approx(0.5)
    assert m["false_support_rate"] == pytest.approx(0.5)
    cis = bootstrap_metrics_by_chemsys(
        ["Supported", "Supported", "Contradicted"],
        ["Supported", "Contradicted", "Contradicted"],
        ["O-Sr", "O-Ti", "Al-O"],
        n_boot=100,
    )
    assert "precision_supported_ci_low" in cis and "false_support_rate_ci_high" in cis

    # 3. Matched coverage comparison.
    pm_res = [verify_claim(c_sro, {"SrO": [poly_gap]}, envelopes=env)]
    fg_res = [verify_ablation_functional_guard(c_sro, {"SrO": [poly_gap]}, envelopes=env)]
    mc_df = compute_matched_coverage_metrics(
        [c_sro],
        {"provmat_verify": pm_res, "a1b_functional_guard": fg_res},
        ["Supported"],
        ["O-Sr"],
        n_boot=50,
    )
    assert list(mc_df["matched_n_answered"]) == [0, 0]

    # 4. Functional-mismatch controlled test (HSE06, GW, pure PBE).
    expt_df = pd.DataFrame(
        [
            {"original_formula": "SrO", "reduced_formula": "SrO", "chemsys": "O-Sr", "property": "band_gap", "expt_value_ev": 3.30},
            {"original_formula": "FeO", "reduced_formula": "FeO", "chemsys": "Fe-O", "property": "formation_energy", "expt_value_ev": -1.78},
        ]
    )
    poly_feo = PolymorphRecord(**{**poly_gap.__dict__, "polymorph_key": "FeO::mp-1+JVASP-1", "reduced_formula": "FeO", "mp_formation_e": -1.80, "jarvis_formation_e": -1.75, "is_hubbard_mp": True})
    fnm_df = run_functional_mismatch_evaluation(
        expt_df, {"SrO": [poly_gap], "FeO": [poly_feo]}, envelopes=env, n_boot=50
    )
    hse_pm = fnm_df[(fnm_df["functional_tag"] == "HSE06") & (fnm_df["method"] == "provmat_verify")].iloc[0]
    pbe_pm = fnm_df[(fnm_df["functional_tag"] == "pure PBE") & (fnm_df["method"] == "provmat_verify")].iloc[0]
    assert hse_pm["provenance_incompat_rate"] == pytest.approx(1.0)
    assert hse_pm["abstention_gap_vs_a1"] > 0.0
    assert pbe_pm["provenance_incompat_rate"] == pytest.approx(0.5)


def test_final_freeze_hubbard_formula_mismatch_and_native_confidence(tmp_path: Path) -> None:
    """Verify MP2020 Hubbard derivation + source tracking, NdBRh3 mismatch guard, and native B3-B5 confidence."""
    from provmat_verify.baselines.sampling import evaluate_sampling_baselines
    from provmat_verify.data_prep.build_snapshots import derive_mp2020_hubbard, resolve_mp_hubbard_flags
    from provmat_verify.eval.metrics import score_verification_confidence
    from scripts.run_final_freeze import _verify_zero_expt_leakage_ast
    from scripts.run_llm_eval import _diagnose_extraction

    # 1. MP2020 documented U rule derives True for transition-metal oxides/fluorides and False otherwise.
    assert derive_mp2020_hubbard("Fe2O3") is True
    assert derive_mp2020_hubbard("FeF3") is True
    assert derive_mp2020_hubbard("SiO2") is False

    mp_df = pd.DataFrame(
        [
            {"mp_id": "mp-1", "formula_pretty": "Fe2O3", "reduced_formula": "Fe2O3", "is_hubbard_mp": pd.NA},
            {"mp_id": "mp-2", "formula_pretty": "SiO2", "reduced_formula": "O2Si", "is_hubbard_mp": pd.NA},
            {"mp_id": "mp-3", "formula_pretty": "CoO", "reduced_formula": "CoO", "is_hubbard_mp": True, "is_hubbard_source": "mp_api_thermo"},
        ]
    )
    resolved_df, report = resolve_mp_hubbard_flags(mp_df, cache_path=tmp_path / "hubbard_cache.parquet")
    assert list(resolved_df["is_hubbard_mp"]) == [True, False, True]
    assert list(resolved_df["is_hubbard_source"]) == ["mp2020_documented_u_rule", "mp2020_documented_u_rule", "mp_api_thermo"]
    assert report["n_hubbard_missing"] == 0

    # 2. Strict formula-match extraction rejects NdBRh3 -> NdRh3 and NdBRh3 -> NdBr3 hallucinations.
    claim_bad, err_reason, err_formula = _diagnose_extraction(
        "The band gap of NdRh3 is 0.40 eV.",
        {"item_id": "x1", "original_formula": "NdBRh3", "reduced_formula": "BNdRh3", "property": "band_gap"},
    )
    assert claim_bad is None
    assert err_reason == "formula_mismatch"
    assert err_formula == "NdRh3"

    claim_bad2, err_reason2, err_formula2 = _diagnose_extraction(
        "The band gap of NdBr3 is 1.20 eV.",
        {"item_id": "x2", "original_formula": "NdBRh3", "reduced_formula": "BNdRh3", "property": "band_gap"},
    )
    assert claim_bad2 is None
    assert err_reason2 == "formula_mismatch"
    assert err_formula2 == "NdBr3"

    # 3. Native non-experimental confidence scores for B3, B4, B5 + AST check on zero expt_value_ev reads.
    poly_tio2 = PolymorphRecord(
        polymorph_key="O2Ti::mp-2657+JVASP-1",
        reduced_formula="O2Ti",
        mp_id="mp-2657",
        jid="JVASP-1",
        space_group_mp=136,
        space_group_jarvis=136,
        structure_matched=True,
        e_hull_mp=0.0,
        e_hull_jarvis=0.0,
        mp_formation_e=-3.25,
        jarvis_formation_e=-3.10,
        mp_bandgap_pbe=1.80,
        mp_bandgap_r2scan=None,
        jarvis_bandgap_optb88=1.85,
        jarvis_bandgap_mbj=3.05,
        is_hubbard_mp=False,
        is_hubbard_source="mp2020_documented_u_rule",
        db_versions={},
        struct_match_class="exact",
    )
    c_ti = build_claim_record("c_ti", "TiO2", "band_gap", 3.05, "eV")
    samp = evaluate_sampling_baselines(
        claims=[c_ti],
        samples_by_claim={"c_ti": ["3.00 eV", "3.10 eV", "3.05 eV", "3.02 eV"]},
        run_pytorch_nli=False,
    )
    b3_res = samp["numeric_self_consistency"]["c_ti"]
    b4_map, b4_scores = evaluate_b4_retrieval_semantic([c_ti], {"O2Ti": [poly_tio2]}, use_pytorch=False)
    b5_map = evaluate_b5_hallumat_style(
        [c_ti],
        {"O2Ti": [poly_tio2]},
        samples_by_claim={"c_ti": ["3.00 eV", "3.10 eV"]},
        b4_scores=b4_scores,
        use_pytorch=False,
    )
    for res in (b3_res, b4_map["c_ti"], b5_map["c_ti"]):
        assert res.confidence is not None
        conf = score_verification_confidence(c_ti, res)
        assert 0.0 <= conf <= 1.0
        if res.verdict == "Unverifiable":
            assert conf == 0.0
    ast_check = _verify_zero_expt_leakage_ast(Path(__file__).resolve().parent.parent)
    assert ast_check["ast_zero_expt_leakage_verified"] is True


def test_blind_audit_export_and_kappa_scoring(tmp_path: Path) -> None:
    """Blind 100-claim sheet omits verifier/tolerance labels and computes inter-rater + consensus kappa."""
    from scripts.score_blind_audit import build_blind_audit_sheet, score_blind_audit

    rows = []
    for idx in range(12):
        mdl = ("m1", "m2", "m3")[idx % 3]
        prop = "formation_energy" if idx < 6 else "band_gap"
        rows.append(
            {
                "claim_id": f"cid_{idx}",
                "model": mdl,
                "original_formula": "TiO2",
                "reduced_formula": "O2Ti",
                "chemsys": "O-Ti",
                "property": prop,
                "greedy_reply": f"Value is {idx * 0.5} eV.",
                "raw_value": float(idx * 0.5),
                "raw_unit": "eV/atom" if prop == "formation_energy" else "eV",
                "norm_value_ev": float(idx * 0.5),
                "expt_value_ev": float(idx * 0.5) if idx % 2 == 0 else -9.0,
                "extracted_ok": True,
                "ground_truth_verdict": "Supported" if idx % 2 == 0 else "Contradicted",
            }
        )
    claims_csv = tmp_path / "claims.csv"
    pd.DataFrame(rows).to_csv(claims_csv, index=False)

    blind_csv = tmp_path / "blind.csv"
    blind_df = build_blind_audit_sheet(claims_csv=claims_csv, out_csv=blind_csv, limit=6, seed=42)
    assert len(blind_df) == 6
    assert "tolerance_label" not in blind_df.columns
    assert "ground_truth_verdict" not in blind_df.columns
    assert "expt_reference_value_ev" in blind_df.columns
    assert set(blind_df["model"]) == {"m1", "m2", "m3"}
    assert set(blind_df["property"]) == {"formation_energy", "band_gap"}

    # Fill simulated rater judgments matching ground truth perfectly on consensus rows.
    gt_map = {r["claim_id"]: r["ground_truth_verdict"] for r in rows}
    blind_df["rater1_label"] = blind_df["claim_id"].map(gt_map)
    blind_df["rater2_label"] = blind_df["claim_id"].map(gt_map)
    blind_df.to_csv(blind_csv, index=False)

    summary = score_blind_audit(blind_csv=blind_csv, claims_csv=claims_csv, out_json=tmp_path / "agree.json")
    assert summary["inter_rater"]["cohens_kappa"] == pytest.approx(1.0)
    assert summary["consensus_vs_tolerance"]["cohens_kappa"] == pytest.approx(1.0)
