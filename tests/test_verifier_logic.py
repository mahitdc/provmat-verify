"""Unit tests covering every gate (1-6c) of the Decision Precedence Matrix and zero-leakage rules."""

import pandas as pd
import pytest

from provmat_verify.data_prep.build_snapshots import normalize_jarvis_dataframe
from provmat_verify.data_prep.split_matminer import split_matminer_datasets
from provmat_verify.pipeline.calibrate import calibrate_envelopes
from provmat_verify.pipeline.extract import build_claim_record
from provmat_verify.pipeline.verifier import verify_claim
from provmat_verify.schemas import PolymorphRecord


def _sample_tio2_index() -> dict[str, list[PolymorphRecord]]:
    rutile = PolymorphRecord(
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
    )
    anatase = PolymorphRecord(
        polymorph_key="TiO2::mp-390+JVASP-1003",
        reduced_formula="TiO2",
        mp_id="mp-390",
        jid="JVASP-1003",
        space_group_mp=141,
        space_group_jarvis=141,
        structure_matched=True,
        e_hull_mp=0.02,
        e_hull_jarvis=0.03,
        mp_formation_e=-3.10,
        jarvis_formation_e=-3.05,
        mp_bandgap_pbe=2.10,
        mp_bandgap_r2scan=None,
        jarvis_bandgap_optb88=2.15,
        jarvis_bandgap_mbj=3.20,
        is_hubbard_mp=False,
        db_versions={"mp": "2024", "jarvis": "2024"},
    )
    high_energy = PolymorphRecord(
        polymorph_key="TiO2::mp-9999",
        reduced_formula="TiO2",
        mp_id="mp-9999",
        jid=None,
        space_group_mp=225,
        space_group_jarvis=None,
        structure_matched=False,
        e_hull_mp=0.55,
        e_hull_jarvis=None,
        mp_formation_e=-2.00,
        jarvis_formation_e=None,
        mp_bandgap_pbe=0.50,
        mp_bandgap_r2scan=None,
        jarvis_bandgap_optb88=None,
        jarvis_bandgap_mbj=None,
        is_hubbard_mp=False,
        db_versions={"mp": "2024", "jarvis": "2024"},
    )
    return {"TiO2": [rutile, anatase, high_energy]}


def _default_envelopes() -> dict:
    return {
        "formation_energy": {"calibrated_tol": 0.15},
        "band_gap_higher_rung": {"calibrated_tol": 0.30},
        "band_gap_semilocal": {"calibrated_tol": 0.25},
    }


def test_gate1_hard_invariants_and_precedence():
    index = _sample_tio2_index()
    env = _default_envelopes()

    # Negative band gap even when out_of_scope -> Gate 1 beats Gate 2.
    neg_bg = build_claim_record(
        claim_id="g1_neg_bg",
        original_formula="TiO2",
        prop="band_gap",
        raw_value=-0.5,
        raw_unit="eV",
        conditions_scope="out_of_scope",
    )
    res_neg = verify_claim(neg_bg, index, env)
    assert res_neg.verdict == "Contradicted"
    assert res_neg.reason_code == "HARD_INVARIANT"

    # Invalid space group / crystal system pair.
    bad_sg = build_claim_record(
        claim_id="g1_bad_sg",
        original_formula="TiO2",
        prop="band_gap",
        raw_value=3.0,
        raw_unit="eV",
        phase="Fm-3m triclinic",
    )
    res_sg = verify_claim(bad_sg, index, env)
    assert res_sg.verdict == "Contradicted"
    assert res_sg.reason_code == "HARD_INVARIANT"

    # Nonzero formation enthalpy for pure elemental reference state.
    elem_bad = build_claim_record(
        claim_id="g1_elem",
        original_formula="Si",
        prop="formation_energy",
        raw_value=-1.2,
        raw_unit="eV/atom",
        unit_basis="per_atom",
    )
    res_elem = verify_claim(elem_bad, index, env)
    assert res_elem.verdict == "Contradicted"
    assert res_elem.reason_code == "HARD_INVARIANT"

    # Extreme unphysical magnitude bounds.
    extreme_fe = build_claim_record(
        claim_id="g1_ext_fe",
        original_formula="TiO2",
        prop="formation_energy",
        raw_value=-14.0,
        raw_unit="eV/atom",
        unit_basis="per_atom",
    )
    res_ext = verify_claim(extreme_fe, index, env)
    assert res_ext.verdict == "Contradicted"
    assert res_ext.reason_code == "HARD_INVARIANT"


def test_gate2_scope_gate_precedence():
    index = _sample_tio2_index()
    env = _default_envelopes()

    # Out-of-scope beats Gate 3 (ambiguous unit basis) and DB lookup.
    oos = build_claim_record(
        claim_id="g2_oos",
        original_formula="TiO2",
        prop="formation_energy",
        raw_value=-3.2,
        raw_unit="eV",
        unit_basis="unspecified",
        conditions_scope="out_of_scope",
    )
    res = verify_claim(oos, index, env)
    assert res.verdict == "Unverifiable"
    assert res.reason_code == "OUT_OF_SCOPE"


def test_gate3_ambiguous_unit_basis():
    index = _sample_tio2_index()
    env = _default_envelopes()

    ambig = build_claim_record(
        claim_id="g3_ambig",
        original_formula="TiO2",
        prop="formation_energy",
        raw_value=-9.8,
        raw_unit="eV",
        unit_basis="unspecified",
    )
    res = verify_claim(ambig, index, env)
    assert res.verdict == "Unverifiable"
    assert res.reason_code == "AMBIGUOUS_UNIT_BASIS"


def test_gate4_coverage_db_miss_and_phase_not_found():
    index = _sample_tio2_index()
    env = _default_envelopes()

    miss = build_claim_record(
        claim_id="g4_miss",
        original_formula="ZrO2",
        prop="band_gap",
        raw_value=5.0,
        raw_unit="eV",
    )
    res_miss = verify_claim(miss, index, env)
    assert res_miss.verdict == "Unverifiable"
    assert res_miss.reason_code == "DB_MISS"

    phase_miss = build_claim_record(
        claim_id="g4_phase",
        original_formula="TiO2",
        prop="band_gap",
        raw_value=3.0,
        raw_unit="eV",
        phase="brookite",
    )
    res_phase = verify_claim(phase_miss, index, env)
    assert res_phase.verdict == "Unverifiable"
    assert res_phase.reason_code == "PHASE_NOT_FOUND"


def test_gate5_and_gate6_polymorph_consensus_and_conflict():
    index = _sample_tio2_index()
    env = _default_envelopes()

    # Gate 6a: Both accessible TiO2 polymorphs (rutile -3.25..-3.20, anatase -3.10..-3.05) support -3.15 with tol=0.15.
    consensus_sup = build_claim_record(
        claim_id="g6a_sup",
        original_formula="TiO2",
        prop="formation_energy",
        raw_value=-3.15,
        raw_unit="eV/atom",
        unit_basis="per_atom",
    )
    res_sup = verify_claim(consensus_sup, index, env)
    assert res_sup.verdict == "Supported"
    assert res_sup.reason_code == "CONSENSUS_SUPPORTED"
    assert len(res_sup.candidate_polymorphs) == 2  # excludes e_hull=0.55 high_energy phase

    # Gate 6b: All accessible polymorphs contradict -1.50 eV/atom.
    consensus_ref = build_claim_record(
        claim_id="g6b_ref",
        original_formula="TiO2",
        prop="formation_energy",
        raw_value=-1.50,
        raw_unit="eV/atom",
        unit_basis="per_atom",
    )
    res_ref = verify_claim(consensus_ref, index, env)
    assert res_ref.verdict == "Contradicted"
    assert res_ref.reason_code == "CONSENSUS_CONTRADICTED"

    # Gate 6c: -3.38 eV/atom is within rutile [-3.40, -3.05] but outside anatase [-3.25, -2.90] -> POLYMORPH_CONFLICT.
    conflict = build_claim_record(
        claim_id="g6c_conflict",
        original_formula="TiO2",
        prop="formation_energy",
        raw_value=-3.38,
        raw_unit="eV/atom",
        unit_basis="per_atom",
    )
    res_conf = verify_claim(conflict, index, env)
    assert res_conf.verdict == "Unverifiable"
    assert res_conf.reason_code == "POLYMORPH_CONFLICT"

    # Pinned to rutile resolves the conflict cleanly.
    pinned = build_claim_record(
        claim_id="g6a_pinned",
        original_formula="TiO2",
        prop="formation_energy",
        raw_value=-3.38,
        raw_unit="eV/atom",
        unit_basis="per_atom",
        phase="rutile",
    )
    res_pinned = verify_claim(pinned, index, env)
    assert res_pinned.verdict == "Supported"
    assert res_pinned.reason_code == "CONSENSUS_SUPPORTED"


def test_gate5_high_spread_and_semilocal_false_metal_guard():
    env = _default_envelopes()
    cfg = {"calibration": {"tau_spread_formation_energy": 0.25, "tau_spread_band_gap": 1.0, "metal_gap_threshold": 0.05}}

    spread_poly = PolymorphRecord(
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
        jarvis_formation_e=-1.10,  # spread = 0.70 > 0.25
        mp_bandgap_pbe=0.0,        # false metal in semilocal PBE
        mp_bandgap_r2scan=None,
        jarvis_bandgap_optb88=0.0,
        jarvis_bandgap_mbj=None,
        is_hubbard_mp=True,
        db_versions={},
    )
    index = {"FeO": [spread_poly]}

    fe_claim = build_claim_record("fe_spread", "FeO", "formation_energy", -1.45, "eV/atom", "per_atom")
    res_spread = verify_claim(fe_claim, index, env, cfg)
    assert res_spread.verdict == "Unverifiable"
    assert res_spread.reason_code == "SPREAD_ABSTAIN"

    # Semilocal DFT says metal (0.0 eV) while claim says 2.4 eV -> FALSE_METAL_GUARD -> Unverifiable.
    bg_claim = build_claim_record("bg_fm", "FeO", "band_gap", 2.4, "eV")
    res_fm = verify_claim(bg_claim, index, env, cfg)
    assert res_fm.verdict == "Unverifiable"
    assert res_fm.reason_code == "SPREAD_ABSTAIN"

    # Semilocal DFT predicts nonzero gap (0.60 eV), claim below lower bound (0.10 eV) -> Contradicted.
    si_poly = PolymorphRecord(
        polymorph_key="Si::mp-149",
        reduced_formula="Si",
        mp_id="mp-149",
        jid="JVASP-1000",
        space_group_mp=227,
        space_group_jarvis=227,
        structure_matched=True,
        e_hull_mp=0.0,
        e_hull_jarvis=0.0,
        mp_formation_e=0.0,
        jarvis_formation_e=0.0,
        mp_bandgap_pbe=0.61,
        mp_bandgap_r2scan=None,
        jarvis_bandgap_optb88=0.65,
        jarvis_bandgap_mbj=None,
        is_hubbard_mp=False,
        db_versions={},
    )
    si_low = build_claim_record("si_low", "Si", "band_gap", 0.05, "eV")
    res_si_low = verify_claim(si_low, {"Si": [si_poly]}, env, cfg)
    assert res_si_low.verdict == "Contradicted"

    # Semilocal DFT predicts 0.61-0.65 eV, experimental Si is 1.12 eV -> Unverifiable (SEMILOCAL_UNDEREST).
    si_expt = build_claim_record("si_expt", "Si", "band_gap", 1.12, "eV")
    res_si_expt = verify_claim(si_expt, {"Si": [si_poly]}, env, cfg)
    assert res_si_expt.verdict == "Unverifiable"


def test_zero_leakage_split_and_calibrate_and_jarvis_na(tmp_path):
    # Verify JARVIS 'na' becomes None/NaN and ehull stays separate from formation_energy_peratom.
    jv_raw = pd.DataFrame(
        [
            {
                "jid": "JVASP-10",
                "formula": "Ti2O4",
                "spg_number": 136,
                "ehull": 0.05,
                "formation_energy_peratom": -3.20,
                "optb88vdw_bandgap": 1.85,
                "mbj_bandgap": "na",
                "mpid": "mp-2657",
                "atoms": {},
            }
        ]
    )
    jv_norm = normalize_jarvis_dataframe(jv_raw)
    assert jv_norm.loc[0, "reduced_formula"] == "TiO2"
    assert pd.isna(jv_norm.loc[0, "jarvis_bandgap_mbj"])
    assert jv_norm.loc[0, "e_hull_jarvis"] == pytest.approx(0.05)
    assert jv_norm.loc[0, "jarvis_formation_e"] == pytest.approx(-3.20)

    # Verify GroupShuffleSplit + calibrate zero-leakage enforcement.
    bench = pd.DataFrame(
        [
            {"original_formula": "TiO2", "property": "formation_energy", "expt_value_ev": -3.26},
            {"original_formula": "Ti2O4", "property": "band_gap", "expt_value_ev": 3.05},
            {"original_formula": "SiO2", "property": "formation_energy", "expt_value_ev": -3.14},
            {"original_formula": "GaAs", "property": "band_gap", "expt_value_ev": 1.42},
            {"original_formula": "ZnO", "property": "band_gap", "expt_value_ev": 3.37},
        ]
    )
    dev_df, test_df, test_chemsys = split_matminer_datasets(
        data_dir=tmp_path, test_size=0.4, random_state=42, benchmark_df=bench, outputs_dir=tmp_path
    )
    assert set(dev_df["chemsys"]).isdisjoint(set(test_df["chemsys"]))

    # Missing test_chemsys.json must fail loudly.
    with pytest.raises(FileNotFoundError):
        calibrate_envelopes(data_dir=tmp_path / "missing", outputs_dir=tmp_path)

    aligned = pd.DataFrame(
        [
            {
                "reduced_formula": "TiO2",
                "structure_matched": True,
                "mp_formation_e": -3.25,
                "jarvis_formation_e": -3.20,
                "mp_bandgap_pbe": 1.80,
                "jarvis_bandgap_optb88": 1.85,
                "jarvis_bandgap_mbj": 3.05,
            },
            {
                "reduced_formula": "SiO2",
                "structure_matched": True,
                "mp_formation_e": -3.10,
                "jarvis_formation_e": -3.02,
                "mp_bandgap_pbe": 5.50,
                "jarvis_bandgap_optb88": 5.70,
                "jarvis_bandgap_mbj": None,
            },
            {
                "reduced_formula": "GaAs",
                "structure_matched": True,
                "mp_formation_e": -0.40,
                "jarvis_formation_e": -0.35,
                "mp_bandgap_pbe": 0.20,
                "jarvis_bandgap_optb88": 0.30,
                "jarvis_bandgap_mbj": None,
            },
            {
                "reduced_formula": "ZnO",
                "structure_matched": True,
                "mp_formation_e": -1.80,
                "jarvis_formation_e": -1.70,
                "mp_bandgap_pbe": 0.70,
                "jarvis_bandgap_optb88": 0.80,
                "jarvis_bandgap_mbj": None,
            },
        ]
    )
    envelopes = calibrate_envelopes(
        data_dir=tmp_path,
        outputs_dir=tmp_path,
        aligned_df=aligned,
    )
    assert envelopes["n_test_chemsys_excluded"] == len(test_chemsys)
    assert envelopes["formation_energy"]["n_pairs"] == len(set(dev_df["chemsys"]))


def test_dev_and_test_chemsys_never_overlap(tmp_path):
    bench = pd.DataFrame(
        [
            {"original_formula": "TiO2", "property": "formation_energy", "expt_value_ev": -3.26},
            {"original_formula": "Ti2O4", "property": "band_gap", "expt_value_ev": 3.05},
            {"original_formula": "SiO2", "property": "formation_energy", "expt_value_ev": -3.14},
            {"original_formula": "GaAs", "property": "band_gap", "expt_value_ev": 1.42},
            {"original_formula": "ZnO", "property": "band_gap", "expt_value_ev": 3.37},
            {"original_formula": "Al2O3", "property": "band_gap", "expt_value_ev": 8.80},
            {"original_formula": "Fe2O3", "property": "formation_energy", "expt_value_ev": -1.71},
        ]
    )
    for seed in (1, 7, 42, 99):
        dev_df, test_df, test_chemsys = split_matminer_datasets(
            data_dir=tmp_path, test_size=0.3, random_state=seed, benchmark_df=bench, outputs_dir=tmp_path
        )
        dev_sys = set(dev_df["chemsys"])
        test_sys = set(test_df["chemsys"])
        assert dev_sys.isdisjoint(test_sys)
        assert test_sys == set(test_chemsys)


def test_robust_clipped_calibration_guards_heavy_tail(tmp_path):
    # 9 pairs with 0.2 eV spread + 1 outlier false-metal pair with 3.0 eV spread.
    rows = [
        {
            "reduced_formula": f"Mg{i}O",
            "chemsys": f"Mg-O-{i}",
            "structure_matched": True,
            "mp_formation_e": -3.0,
            "jarvis_formation_e": -2.9,
            "mp_bandgap_pbe": 2.0,
            "jarvis_bandgap_optb88": 2.2,
            "jarvis_bandgap_mbj": None,
        }
        for i in range(9)
    ]
    rows.append(
        {
            "reduced_formula": "FeO",
            "chemsys": "Fe-O",
            "structure_matched": True,
            "mp_formation_e": -1.8,
            "jarvis_formation_e": -1.0,
            "mp_bandgap_pbe": 0.0,
            "jarvis_bandgap_optb88": 3.0,
            "jarvis_bandgap_mbj": None,
        }
    )
    envelopes = calibrate_envelopes(
        data_dir=tmp_path,
        outputs_dir=tmp_path,
        min_pairs=5,
        bg_semilocal_quantile=0.80,
        bg_semilocal_clip_max=0.60,
        fe_quantile=0.90,
        fe_clip_max=0.40,
        aligned_df=pd.DataFrame(rows),
        test_chemsys_list=["Cu-O"],
    )
    assert envelopes["band_gap_semilocal"]["q95"] > 1.5
    assert envelopes["band_gap_semilocal"]["calibrated_tol"] <= 0.60
    assert envelopes["formation_energy"]["calibrated_tol"] <= 0.40


def test_incomplete_coverage_prevents_false_consensus_contradicted():
    env = _default_envelopes()
    p1 = PolymorphRecord(
        polymorph_key="AB::mp-1",
        reduced_formula="AB",
        mp_id="mp-1",
        jid=None,
        space_group_mp=225,
        space_group_jarvis=None,
        structure_matched=False,
        e_hull_mp=0.0,
        e_hull_jarvis=None,
        mp_formation_e=-2.0,
        jarvis_formation_e=None,
        mp_bandgap_pbe=None,
        mp_bandgap_r2scan=None,
        jarvis_bandgap_optb88=None,
        jarvis_bandgap_mbj=None,
        is_hubbard_mp=False,
        db_versions={},
    )
    p2_missing = PolymorphRecord(
        polymorph_key="AB::JVASP-2",
        reduced_formula="AB",
        mp_id=None,
        jid="JVASP-2",
        space_group_mp=None,
        space_group_jarvis=221,
        structure_matched=False,
        e_hull_mp=None,
        e_hull_jarvis=0.02,
        mp_formation_e=None,
        jarvis_formation_e=None,
        mp_bandgap_pbe=None,
        mp_bandgap_r2scan=None,
        jarvis_bandgap_optb88=None,
        jarvis_bandgap_mbj=None,
        is_hubbard_mp=None,
        db_versions={},
    )
    claim = build_claim_record("ab_fe", "AlB", "formation_energy", 1.0, "eV/atom", "per_atom")
    res = verify_claim(claim, {"AlB": [p1, p2_missing]}, env)
    assert res.verdict == "Unverifiable"


def test_baselines_metrics_and_structure_alignment(tmp_path):
    import json
    from pymatgen.core import Lattice, Structure
    from provmat_verify.baselines.naive_multidb import verify_naive_multidb, verify_multidb_fixed_tol
    from provmat_verify.baselines.sampling import RPMLimiter, _resolve_nli_label_indices
    from provmat_verify.baselines.single_db import verify_jarvis_only, verify_mp_pbe_fixed
    from provmat_verify.data_prep.align_polymorphs import align_snapshots, load_polymorph_index
    from provmat_verify.data_prep.build_snapshots import build_snapshots
    from provmat_verify.eval.controlled_suite import build_controlled_suite, run_controlled_evaluation
    from provmat_verify.eval.metrics import (
        bootstrap_metrics_by_chemsys,
        compute_risk_coverage_curve,
        compute_verification_metrics,
    )
    from provmat_verify.eval.natural_llm_audit import export_manual_audit_sheet

    # Test dynamic NLI id2label lookup and RPMLimiter validation.
    class _FakeModel:
        class config:
            id2label = {0: "CONTRADICTION", 1: "ENTAILMENT", 2: "NEUTRAL"}

    entail_idx, contra_idx = _resolve_nli_label_indices(_FakeModel())
    assert entail_idx == 1 and contra_idx == 0
    limiter = RPMLimiter(max_rpm=38)
    limiter.acquire()

    # Test Arrow/Parquet snapshot build + StructureMatcher alignment + reuse check.
    struct = Structure(Lattice.cubic(4.2), ["Mg", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    mp_parquet = tmp_path / "mp_raw.parquet"
    pd.DataFrame(
        [
            {
                "material_id": "mp-1265",
                "formula_pretty": "MgO",
                "spacegroup_number": 225,
                "energy_above_hull": 0.0,
                "formation_energy_per_atom": -3.10,
                "band_gap": 4.45,
                "is_hubbard": False,
                "structure": json.dumps(struct.as_dict()),
            }
        ]
    ).to_parquet(mp_parquet, index=False)

    jv_parquet = tmp_path / "jv_raw.parquet"
    pd.DataFrame(
        [
            {
                "jid": "JVASP-116",
                "formula": "MgO",
                "spg_number": 225,
                "ehull": 0.0,
                "formation_energy_peratom": -3.05,
                "optb88vdw_bandgap": 4.50,
                "mbj_bandgap": 7.60,
                "mpid": "mp-1265",
                "atoms": json.dumps(struct.as_dict()),
            }
        ]
    ).to_parquet(jv_parquet, index=False)

    data_dir = tmp_path / "snap"
    versions = build_snapshots(data_dir=data_dir, mp_dataset_path=mp_parquet, jarvis_path=jv_parquet)
    assert versions["mp_rows"] == 1 and versions["jarvis_rows"] == 1
    # Reuse without force returns cached versions.
    assert build_snapshots(data_dir=data_dir) == versions

    # Restrict alignment to experimental set and confirm non-expt formulas are skipped.
    pd.DataFrame([{"reduced_formula": "MgO"}]).to_parquet(data_dir / "dev_expt.parquet", index=False)
    aligned_df = align_snapshots(data_dir=data_dir, max_workers=1, restrict_to_expt=True)
    assert len(aligned_df) == 1
    assert bool(aligned_df.loc[0, "structure_matched"]) is True
    assert pd.isna(aligned_df.loc[0, "mp_bandgap_r2scan"])
    idx = load_polymorph_index(data_dir / "aligned_polymorphs.parquet")
    assert "MgO" in idx

    # Test single_db, naive_multidb, controlled_suite (graded perturbations + separate OOD gate), metrics, and audit CSV.
    c = build_claim_record("mgo_fe", "MgO", "formation_energy", -3.08, "eV/atom", "per_atom")
    assert verify_mp_pbe_fixed(c, idx).verdict == "Supported"
    assert verify_jarvis_only(c, idx).verdict == "Supported"
    assert verify_naive_multidb(c, idx).verdict == "Supported"
    assert verify_multidb_fixed_tol(c, idx).verdict == "Supported"

    expt_df = pd.DataFrame([{"original_formula": "MgO", "property": "formation_energy", "expt_value_ev": -3.11}])
    suite = build_controlled_suite(expt_df, seed=42)
    report = run_controlled_evaluation(suite, idx, _default_envelopes())
    assert "main" in report and "masked_ood_gate_test" in report and "diagnostic_oracle" in report
    assert "diagnostic_expt_oracle" not in report["main"]
    assert set(report["main"]["provmat_verify"]["recall_by_perturbation"].keys()) == {"0.1", "0.25", "0.5", "1"}
    assert report["masked_ood_gate_test"]["provmat_verify"]["unverifiable_rate"] == 1.0

    m = compute_verification_metrics(["Supported", "Contradicted", "Unverifiable"], ["Supported", "Contradicted", "Supported"])
    assert m["far"] == 0.0 and m["recall"] == 1.0
    cis = bootstrap_metrics_by_chemsys(
        ["Supported", "Contradicted", "Unverifiable", "Contradicted"],
        ["Supported", "Contradicted", "Supported", "Supported"],
        ["O-Ti", "Al-O", "Fe-O", "Cu-O"],
        n_boot=200,
        seed=42,
    )
    assert cis["n_chemsys_clusters"] == 4.0
    assert 0.0 <= cis["far_ci_low"] <= cis["far_ci_high"] <= 1.0
    assert 0.0 <= cis["recall_ci_low"] <= cis["recall_ci_high"] <= 1.0
    _, _, aurc = compute_risk_coverage_curve([0.9, 0.7, 0.2], [True, True, False])
    assert 0.0 <= aurc <= 1.0

    csv_path = export_manual_audit_sheet([c], output_csv=tmp_path / "audit.csv")
    assert csv_path.exists()


def test_run_llm_eval_script_end_to_end_mocked_nim(tmp_path):
    import json
    import sys
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from scripts.run_llm_eval import _select_extracted_claim, run_llm_evaluation

    # Wrong-property fallback must return None instead of scoring the wrong property.
    assert _select_extracted_claim("The band gap of TiO2 is 3.05 eV.", {"item_id": "x", "property": "formation_energy"}) is None

    data_dir = tmp_path / "data"
    out_dir = tmp_path / "outputs"
    data_dir.mkdir()
    out_dir.mkdir()

    pd.DataFrame(
        [{"original_formula": "ZnO", "reduced_formula": "ZnO", "chemsys": "O-Zn", "property": "band_gap", "expt_value_ev": 3.37}]
    ).to_parquet(data_dir / "dev_expt.parquet", index=False)
    pd.DataFrame(
        [
            {"original_formula": "TiO2", "reduced_formula": "TiO2", "chemsys": "O-Ti", "property": "formation_energy", "expt_value_ev": -3.22},
            {"original_formula": "Al2O3", "reduced_formula": "Al2O3", "chemsys": "Al-O", "property": "formation_energy", "expt_value_ev": -3.40},
        ]
    ).to_parquet(data_dir / "test_expt.parquet", index=False)

    aligned_df = pd.DataFrame(
        [
            {
                "polymorph_key": "TiO2::mp-2657+JVASP-1002",
                "reduced_formula": "TiO2",
                "mp_id": "mp-2657",
                "jid": "JVASP-1002",
                "space_group_mp": 136,
                "space_group_jarvis": 136,
                "structure_matched": True,
                "e_hull_mp": 0.0,
                "e_hull_jarvis": 0.0,
                "mp_formation_e": -3.25,
                "jarvis_formation_e": -3.20,
                "mp_bandgap_pbe": 1.80,
                "mp_bandgap_r2scan": None,
                "jarvis_bandgap_optb88": 1.85,
                "jarvis_bandgap_mbj": 3.05,
                "is_hubbard_mp": False,
                "db_versions_json": "{}",
            }
        ]
    )
    aligned_df.to_parquet(data_dir / "aligned_polymorphs.parquet", index=False)
    (out_dir / "calibrated_envelopes.json").write_text(json.dumps(_default_envelopes()), encoding="utf-8")
    (out_dir / "frozen_params.json").write_text(json.dumps({"chosen_multiplier": 1.0}), encoding="utf-8")

    # (e) Missing frozen_params.json on non-dev split must raise FileNotFoundError.
    with pytest.raises(FileNotFoundError):
        run_llm_evaluation(
            split_path=data_dir / "test_expt.parquet",
            dev_path=data_dir / "dev_expt.parquet",
            aligned_path=data_dir / "aligned_polymorphs.parquet",
            envelopes_path=out_dir / "calibrated_envelopes.json",
            frozen_params_path=out_dir / "missing_frozen_params.json",
            config_path="configs/default.yaml",
            outputs_dir=out_dir,
            run_pytorch_nli=False,
        )

    class _FakeCompletions:
        def create(self, **kwargs):
            prompt = kwargs["messages"][0]["content"]
            class _Msg:
                content = (
                    "The formation energy of TiO2 is \u22123.22 eV/atom."
                    if "TiO2" in prompt
                    else "The formation energy of Al2O3 is -17.0 eV."  # bare eV -> ambiguous_unit
                )
            class _Choice:
                message = _Msg()
            class _Resp:
                choices = [_Choice()]
            return _Resp()

    class _FakeChat:
        completions = _FakeCompletions()

    class _FakeClient:
        chat = _FakeChat()

    metrics_df, claims_df = run_llm_evaluation(
        split_path=data_dir / "test_expt.parquet",
        dev_path=data_dir / "dev_expt.parquet",
        aligned_path=data_dir / "aligned_polymorphs.parquet",
        envelopes_path=out_dir / "calibrated_envelopes.json",
        frozen_params_path=out_dir / "frozen_params.json",
        config_path="configs/default.yaml",
        checkpoint_path=out_dir / "ckpt.jsonl",
        outputs_dir=out_dir,
        metrics_csv_path=out_dir / "metrics.csv",
        sensitivity_csv_path=out_dir / "sensitivity.csv",
        oracle_json_path=out_dir / "oracle_footnote.json",
        claims_csv_path=out_dir / "claims.csv",
        run_pytorch_nli=False,
        client=_FakeClient(),
    )
    assert (out_dir / "metrics.csv").exists()
    assert (out_dir / "llm_eval_metrics_by_model.csv").exists()
    assert (out_dir / "reason_code_counts.json").exists()
    assert (out_dir / "sensitivity.csv").exists()
    assert (out_dir / "oracle_footnote.json").exists()
    assert (out_dir / "claims.csv").exists()

    sens_df = pd.read_csv(out_dir / "sensitivity.csv")
    assert set(sens_df["label_tol_multiplier"]) == {0.5, 1.0, 2.0}
    assert "far_ci_low" in metrics_df.columns and "recall_ci_high" in metrics_df.columns
    assert "precision_contradicted" in metrics_df.columns and "aurc" in metrics_df.columns
    assert "diagnostic_expt_oracle" not in set(metrics_df["method"])
    # Default config queries 2 models x 2 test rows = 4 items (2 TiO2 evaluated, 2 Al2O3 ambiguous_unit).
    assert len(claims_df) == 4
    assert int(metrics_df.loc[0, "n_ambiguous_unit"]) == 2
    assert int(metrics_df.loc[0, "n_evaluated"]) == 2
    tio2_row = claims_df[claims_df["reduced_formula"] == "TiO2"].iloc[0]
    al2o3_row = claims_df[claims_df["reduced_formula"] == "Al2O3"].iloc[0]
    assert tio2_row["verdict_provmat_verify"] == "Supported"
    assert tio2_row["verdict_b3_numeric_sc"] == "Supported"
    assert bool(al2o3_row["ambiguous_unit"]) is True

