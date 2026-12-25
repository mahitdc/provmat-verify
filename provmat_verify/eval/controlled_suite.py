"""Controlled synthetic evaluation suite: true claims, graded & structural perturbations, and OOD gate."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from provmat_verify.baselines.naive_multidb import (
    verify_ablation_binary_forced,
    verify_ablation_functional_guard,
    verify_ablation_no_provenance,
    verify_ablation_one_db,
    verify_multidb_fixed_tol,
    verify_multidb_phase_agnostic,
    verify_naive_multidb,
)
from provmat_verify.baselines.single_db import verify_jarvis_only, verify_mp_pbe_fixed
from provmat_verify.eval.metrics import (
    accept_either_frame_oracle,
    bootstrap_metrics_by_chemsys,
    compute_method_aurc,
    compute_verification_metrics,
)
from provmat_verify.pipeline.extract import build_claim_record
from provmat_verify.pipeline.verifier import verify_claim
from provmat_verify.schemas import ClaimRecord, PolymorphRecord, VerificationResult, Verdict

DEFAULT_PERTURBATION_SIZES: tuple[float, ...] = (0.1, 0.25, 0.5, 1.0)


@dataclass
class ControlledExample:
    claim: ClaimRecord
    expected_verdict: Verdict
    category: str                  # "true_expt", "perturbed", "perturbed_unit", "perturbed_formula", "perturbed_polymorph", "perturbed_property", "masked_ood"
    expt_value_ev: Optional[float]
    perturbation_size: Optional[float] = None
    perturbation_type: Optional[str] = None


def build_controlled_suite(
    expt_df: pd.DataFrame,
    seed: int = 42,
    max_per_category: Optional[int] = None,
    perturbation_sizes: Sequence[float] = DEFAULT_PERTURBATION_SIZES,
    include_structural_perturbations: bool = True,
) -> list[ControlledExample]:
    """Generate true, graded numeric, unit/formula/polymorph/property perturbations, and masked OOD claims."""
    rng = np.random.default_rng(seed)
    examples: list[ControlledExample] = []

    rows = expt_df.to_dict(orient="records")
    if max_per_category is not None:
        rows = rows[:max_per_category]

    for idx, row in enumerate(rows):
        formula = str(row["original_formula"])
        prop = str(row["property"])
        expt_val = float(row["expt_value_ev"])
        unit = "eV/atom" if prop == "formation_energy" else "eV"
        basis = "per_atom" if prop == "formation_energy" else "unspecified"

        # 1. True experimental claim.
        true_claim = build_claim_record(
            claim_id=f"ctrl_true_{idx}",
            original_formula=formula,
            prop=prop,  # type: ignore[arg-type]
            raw_value=expt_val,
            raw_unit=unit,
            unit_basis=basis,  # type: ignore[arg-type]
            claimed_method="expt",
            conditions_scope="ambient_bulk",
            quote_span=f"Experimental {prop} of {formula} is {expt_val:.4f} {unit}.",
        )
        examples.append(ControlledExample(true_claim, "Supported", "true_expt", expt_val, None, None))

        # 2. Graded numeric perturbations (0.1, 0.25, 0.5, 1.0 eV).
        for p_size in perturbation_sizes:
            sign = float(rng.choice([-1.0, 1.0]))
            bad_val = expt_val + sign * float(p_size)
            if prop == "band_gap" and bad_val < 0.0:
                bad_val = expt_val + float(p_size)

            bad_claim = build_claim_record(
                claim_id=f"ctrl_bad_{idx}_{p_size}",
                original_formula=formula,
                prop=prop,  # type: ignore[arg-type]
                raw_value=bad_val,
                raw_unit=unit,
                unit_basis=basis,  # type: ignore[arg-type]
                claimed_method="expt",
                conditions_scope="ambient_bulk",
                quote_span=f"Experimental {prop} of {formula} is {bad_val:.4f} {unit}.",
            )
            examples.append(
                ControlledExample(bad_claim, "Contradicted", "perturbed", expt_val, float(p_size), "numeric")
            )

        # 3. Unit, formula, polymorph, and property perturbations (Step 7).
        if include_structural_perturbations:
            # Unit perturbation: mislabel eV/atom as kJ/mol per_fu or eV as meV without numeric scaling.
            if prop == "formation_energy":
                unit_claim = build_claim_record(
                    claim_id=f"ctrl_unit_{idx}",
                    original_formula=formula,
                    prop="formation_energy",
                    raw_value=expt_val,
                    raw_unit="kJ/mol",
                    unit_basis="per_fu",
                    claimed_method="expt",
                    conditions_scope="ambient_bulk",
                    quote_span=f"Formation energy of {formula} is {expt_val:.4f} kJ/mol per formula unit.",
                )
            else:
                unit_claim = build_claim_record(
                    claim_id=f"ctrl_unit_{idx}",
                    original_formula=formula,
                    prop="band_gap",
                    raw_value=expt_val if abs(expt_val) > 0.2 else 2.5,
                    raw_unit="meV",
                    unit_basis="unspecified",
                    claimed_method="expt",
                    conditions_scope="ambient_bulk",
                    quote_span=f"Band gap of {formula} is {expt_val:.4f} meV.",
                )
            examples.append(
                ControlledExample(unit_claim, "Contradicted", "perturbed_unit", expt_val, None, "unit")
            )

            # Formula perturbation: pair formula with a distant value from another row (or shifted value).
            other_idx = (idx + 1) % len(rows)
            other_val = float(rows[other_idx]["expt_value_ev"])
            if abs(other_val - expt_val) < 1.0:
                other_val = expt_val + (1.5 if expt_val <= 0 else -1.5)
                if prop == "band_gap" and other_val < 0:
                    other_val = expt_val + 1.5
            formula_claim = build_claim_record(
                claim_id=f"ctrl_formula_{idx}",
                original_formula=formula,
                prop=prop,  # type: ignore[arg-type]
                raw_value=other_val,
                raw_unit=unit,
                unit_basis=basis,  # type: ignore[arg-type]
                claimed_method="expt",
                conditions_scope="ambient_bulk",
                quote_span=f"Experimental {prop} of {formula} is {other_val:.4f} {unit}.",
            )
            examples.append(
                ControlledExample(formula_claim, "Contradicted", "perturbed_formula", expt_val, None, "formula")
            )

            # Space-group / crystal-system invariant perturbation: SG 225 triclinic mismatch.
            poly_claim = build_claim_record(
                claim_id=f"ctrl_sg_invariant_{idx}",
                original_formula=formula,
                prop=prop,  # type: ignore[arg-type]
                raw_value=expt_val,
                raw_unit=unit,
                unit_basis=basis,  # type: ignore[arg-type]
                phase="SG 225 triclinic",
                claimed_method="expt",
                conditions_scope="ambient_bulk",
                quote_span=f"Triclinic SG 225 {formula} has {prop} {expt_val:.4f} {unit}.",
            )
            examples.append(
                ControlledExample(poly_claim, "Contradicted", "perturbed_sg_invariant", expt_val, None, "sg_invariant")
            )

            # Property-label perturbation: swap formation_energy <-> band_gap.
            swapped_prop = "band_gap" if prop == "formation_energy" else "formation_energy"
            swapped_unit = "eV" if swapped_prop == "band_gap" else "eV/atom"
            swapped_basis = "unspecified" if swapped_prop == "band_gap" else "per_atom"
            prop_claim = build_claim_record(
                claim_id=f"ctrl_property_{idx}",
                original_formula=formula,
                prop=swapped_prop,  # type: ignore[arg-type]
                raw_value=expt_val,
                raw_unit=swapped_unit,
                unit_basis=swapped_basis,  # type: ignore[arg-type]
                claimed_method="expt",
                conditions_scope="ambient_bulk",
                quote_span=f"Experimental {swapped_prop} of {formula} is {expt_val:.4f} {swapped_unit}.",
            )
            examples.append(
                ControlledExample(prop_claim, "Contradicted", "perturbed_property", expt_val, None, "property")
            )

        # 4. Masked / OOD gate test cases (reported separately from main FAR/recall).
        if prop == "formation_energy" and idx % 2 == 0:
            ood_claim = build_claim_record(
                claim_id=f"ctrl_ood_{idx}",
                original_formula=formula,
                prop="formation_energy",
                raw_value=expt_val,
                raw_unit="eV",
                unit_basis="unspecified",
                claimed_method="unspecified",
                conditions_scope="ambient_bulk",
                quote_span=f"Formation energy of {formula} is {expt_val:.4f} eV.",
            )
        else:
            ood_claim = build_claim_record(
                claim_id=f"ctrl_ood_{idx}",
                original_formula=formula,
                prop=prop,  # type: ignore[arg-type]
                raw_value=expt_val,
                raw_unit=unit,
                unit_basis=basis,  # type: ignore[arg-type]
                claimed_method="expt",
                conditions_scope="out_of_scope",
                quote_span=f"At 15 GPa high pressure, {prop} of {formula} is {expt_val:.4f} {unit}.",
            )
        examples.append(ControlledExample(ood_claim, "Unverifiable", "masked_ood", expt_val, None, None))

    return examples


def _predict_all_systems(
    examples: list[ControlledExample],
    polymorph_index: Mapping[str, list[PolymorphRecord]],
    envelopes: Optional[dict[str, Any]],
    config: Optional[dict[str, Any]],
    decision_multiplier: float = 1.0,
) -> dict[str, list[VerificationResult]]:
    systems: dict[str, list[VerificationResult]] = {
        "provmat_verify": [],
        "mp_pbe_fixed": [],
        "jarvis_only": [],
        "naive_multidb": [],
        "ablation_metadata_gate_only": [],
        "ablation_functional_guard": [],
        "ablation_phase_agnostic": [],
        "ablation_phase_agnostic_no_hull": [],
        "ablation_fixed_tol": [],
        "ablation_binary_forced": [],
        "ablation_one_db_mp": [],
        "diagnostic_expt_oracle": [],
    }
    for ex in examples:
        systems["provmat_verify"].append(
            verify_claim(ex.claim, polymorph_index, envelopes=envelopes, config=config, decision_multiplier=decision_multiplier)
        )
        systems["mp_pbe_fixed"].append(
            verify_mp_pbe_fixed(ex.claim, polymorph_index)
        )
        systems["jarvis_only"].append(
            verify_jarvis_only(ex.claim, polymorph_index)
        )
        systems["naive_multidb"].append(
            verify_naive_multidb(ex.claim, polymorph_index)
        )
        systems["ablation_metadata_gate_only"].append(
            verify_ablation_no_provenance(ex.claim, polymorph_index, envelopes=envelopes, config=config, decision_multiplier=decision_multiplier)
        )
        systems["ablation_functional_guard"].append(
            verify_ablation_functional_guard(ex.claim, polymorph_index, envelopes=envelopes, config=config, decision_multiplier=decision_multiplier)
        )
        systems["ablation_phase_agnostic"].append(
            verify_multidb_phase_agnostic(
                ex.claim,
                polymorph_index,
                envelopes=envelopes,
                config=config,
                decision_multiplier=decision_multiplier,
                enforce_tau_hull=True,
            )
        )
        systems["ablation_phase_agnostic_no_hull"].append(
            verify_multidb_phase_agnostic(
                ex.claim,
                polymorph_index,
                envelopes=envelopes,
                config=config,
                decision_multiplier=decision_multiplier,
                enforce_tau_hull=False,
            )
        )
        systems["ablation_fixed_tol"].append(
            verify_multidb_fixed_tol(ex.claim, polymorph_index, config=config)
        )
        systems["ablation_binary_forced"].append(
            verify_ablation_binary_forced(ex.claim, polymorph_index, envelopes=envelopes, config=config, decision_multiplier=decision_multiplier)
        )
        systems["ablation_one_db_mp"].append(
            verify_ablation_one_db(ex.claim, polymorph_index, db="mp", envelopes=envelopes, config=config, decision_multiplier=decision_multiplier)
        )
        systems["diagnostic_expt_oracle"].append(
            accept_either_frame_oracle(
                ex.claim, ex.expt_value_ev, polymorph_index, envelopes=envelopes, config=config
            )
        )
    return systems


def run_controlled_evaluation(
    examples: list[ControlledExample],
    polymorph_index: Mapping[str, list[PolymorphRecord]],
    envelopes: Optional[dict[str, Any]] = None,
    config: Optional[dict[str, Any]] = None,
    decision_multiplier: float = 1.0,
    n_boot: int = 500,
) -> dict[str, dict[str, Any]]:
    """Evaluate FAR/recall/precision/AURC on synthetic true+perturbed claims and separate OOD gate."""
    main_examples = [ex for ex in examples if ex.category != "masked_ood"]
    ood_examples = [ex for ex in examples if ex.category == "masked_ood"]

    main_res = _predict_all_systems(main_examples, polymorph_index, envelopes, config, decision_multiplier)
    main_claims = [ex.claim for ex in main_examples]
    main_gt = [ex.expected_verdict for ex in main_examples]
    main_chemsys = [ex.claim.chemsys for ex in main_examples]

    pert_sizes = sorted(
        {ex.perturbation_size for ex in main_examples if ex.perturbation_type == "numeric" and ex.perturbation_size is not None}
    )
    pert_types = sorted(
        {ex.perturbation_type for ex in main_examples if ex.perturbation_type and ex.perturbation_type != "numeric"}
    )

    main_metrics: dict[str, dict[str, Any]] = {}
    oracle_footnote: dict[str, Any] = {}
    for name, results in main_res.items():
        preds = [r.verdict for r in results]
        aurc, _ = compute_method_aurc(main_claims, results, main_gt)
        metrics: dict[str, Any] = {
            **compute_verification_metrics(preds, main_gt),
            "aurc": float(aurc),
            **bootstrap_metrics_by_chemsys(preds, main_gt, main_chemsys, n_boot=n_boot, seed=42),
        }
        recall_by_size: dict[str, float] = {}
        for size in pert_sizes:
            idxs = [
                i
                for i, ex in enumerate(main_examples)
                if ex.perturbation_type == "numeric" and ex.perturbation_size == size
            ]
            if idxs:
                hits = sum(1 for i in idxs if preds[i] == "Contradicted")
                recall_by_size[f"{size:g}"] = float(hits / len(idxs))
        metrics["recall_by_perturbation"] = recall_by_size

        recall_by_type: dict[str, float] = {}
        for ptype in pert_types:
            idxs = [i for i, ex in enumerate(main_examples) if ex.perturbation_type == ptype]
            if idxs:
                hits = sum(1 for i in idxs if preds[i] == "Contradicted")
                recall_by_type[ptype] = float(hits / len(idxs))
        metrics["recall_by_perturbation_type"] = recall_by_type

        if name == "diagnostic_expt_oracle":
            oracle_footnote = metrics
        else:
            main_metrics[name] = metrics

    ood_res = _predict_all_systems(ood_examples, polymorph_index, envelopes, config, decision_multiplier)
    ood_metrics: dict[str, dict[str, float]] = {}
    for name, results in ood_res.items():
        if name == "diagnostic_expt_oracle":
            continue
        preds = [r.verdict for r in results]
        n_ood = len(preds)
        if n_ood == 0:
            ood_metrics[name] = {
                "n_total": 0.0,
                "unverifiable_rate": 0.0,
                "false_supported_rate": 0.0,
                "false_contradicted_rate": 0.0,
            }
        else:
            ood_metrics[name] = {
                "n_total": float(n_ood),
                "unverifiable_rate": float(sum(1 for p in preds if p == "Unverifiable") / n_ood),
                "false_supported_rate": float(sum(1 for p in preds if p == "Supported") / n_ood),
                "false_contradicted_rate": float(sum(1 for p in preds if p == "Contradicted") / n_ood),
            }

    return {
        "main": main_metrics,
        "masked_ood_gate_test": ood_metrics,
        "diagnostic_oracle": oracle_footnote,
    }


def _bootstrap_rate_ci(
    hits: Sequence[int],
    chemsys: Sequence[str],
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Point estimate and 95% chemsys-clustered bootstrap CI for a binary indicator rate."""
    if not hits:
        return 0.0, 0.0, 0.0
    point = float(sum(hits) / len(hits))
    groups: dict[str, list[int]] = {}
    for idx, sys_name in enumerate(chemsys):
        groups.setdefault(str(sys_name), []).append(idx)
    group_lists = list(groups.values())
    if len(group_lists) < 2 or n_boot <= 0:
        return point, point, point

    rng = np.random.default_rng(seed)
    boot: list[float] = []
    n_g = len(group_lists)
    for _ in range(n_boot):
        picked = rng.integers(0, n_g, size=n_g)
        samp = [hits[i] for g in picked for i in group_lists[int(g)]]
        if samp:
            boot.append(float(sum(samp) / len(samp)))
    if not boot:
        return point, point, point
    return point, float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))


def build_functional_mismatch_suite(
    expt_df: pd.DataFrame,
    polymorph_index: Mapping[str, list[PolymorphRecord]],
    max_items: Optional[int] = None,
) -> list[ControlledExample]:
    """Build real DFT-tagged functional-mismatch test cases (HSE06, GW, pure PBE) on DB-matched rows."""
    examples: list[ControlledExample] = []
    rows = expt_df.to_dict(orient="records")
    if max_items is not None:
        rows = rows[:max_items]

    for idx, row in enumerate(rows):
        reduced = str(row["reduced_formula"])
        if not polymorph_index.get(reduced):
            continue
        formula = str(row["original_formula"])
        prop = str(row["property"])
        expt_val = float(row["expt_value_ev"])
        unit = "eV/atom" if prop == "formation_energy" else "eV"
        basis = "per_atom" if prop == "formation_energy" else "unspecified"

        for tag_key, tag_phrase in (("HSE06", "HSE06 DFT"), ("GW", "GW"), ("pure PBE", "pure PBE")):
            claim = build_claim_record(
                claim_id=f"fnm_{tag_key.replace(' ', '_')}_{idx}",
                original_formula=formula,
                prop=prop,  # type: ignore[arg-type]
                raw_value=expt_val,
                raw_unit=unit,
                unit_basis=basis,  # type: ignore[arg-type]
                claimed_method="dft",
                conditions_scope="ambient_bulk",
                quote_span=f"The {tag_phrase} {prop} of {formula} is {expt_val:.4f} {unit}.",
            )
            examples.append(
                ControlledExample(
                    claim=claim,
                    expected_verdict="Unverifiable",
                    category="functional_mismatch",
                    expt_value_ev=expt_val,
                    perturbation_size=None,
                    perturbation_type=tag_key,
                )
            )
    return examples


def run_functional_mismatch_evaluation(
    expt_df: pd.DataFrame,
    polymorph_index: Mapping[str, list[PolymorphRecord]],
    envelopes: Optional[dict[str, Any]] = None,
    config: Optional[dict[str, Any]] = None,
    decision_multiplier: float = 1.0,
    max_items: Optional[int] = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """Evaluate ProvMat-Verify vs A1 (metadata-gate only) and Functional-guard ablation on HSE06/GW/pure PBE."""
    suite = build_functional_mismatch_suite(expt_df, polymorph_index, max_items=max_items)
    if not suite:
        return pd.DataFrame()

    method_fns = {
        "provmat_verify": lambda c: verify_claim(
            c, polymorph_index, envelopes=envelopes, config=config, decision_multiplier=decision_multiplier
        ),
        "a1_metadata_gate_only": lambda c: verify_ablation_no_provenance(
            c, polymorph_index, envelopes=envelopes, config=config, decision_multiplier=decision_multiplier
        ),
        "a1b_functional_guard": lambda c: verify_ablation_functional_guard(
            c, polymorph_index, envelopes=envelopes, config=config, decision_multiplier=decision_multiplier
        ),
        "b1_mp_only": lambda c: verify_mp_pbe_fixed(c, polymorph_index),
        "b2_naive_multidb": lambda c: verify_naive_multidb(c, polymorph_index),
    }

    per_method_res: dict[str, list[VerificationResult]] = {
        m: [fn(ex.claim) for ex in suite] for m, fn in method_fns.items()
    }

    rows: list[dict[str, Any]] = []
    tag_groups = ["HSE06", "GW", "pure PBE", "pooled"]
    for tag in tag_groups:
        idxs = [i for i, ex in enumerate(suite) if tag == "pooled" or ex.perturbation_type == tag]
        sub_sys = [suite[i].claim.chemsys for i in idxs]
        pm_abs_hits = [1 if per_method_res["provmat_verify"][i].verdict == "Unverifiable" else 0 for i in idxs]
        a1_abs_hits = [1 if per_method_res["a1_metadata_gate_only"][i].verdict == "Unverifiable" else 0 for i in idxs]

        for m in method_fns:
            m_res = [per_method_res[m][i] for i in idxs]
            abs_hits = [1 if r.verdict == "Unverifiable" else 0 for r in m_res]
            prov_hits = [1 if r.reason_code == "PROVENANCE_INCOMPATIBLE" else 0 for r in m_res]
            false_dec_hits = [1 if r.verdict in ("Supported", "Contradicted") else 0 for r in m_res]
            abs_pt, abs_lo, abs_hi = _bootstrap_rate_ci(abs_hits, sub_sys, n_boot=n_boot, seed=seed)
            prov_pt, prov_lo, prov_hi = _bootstrap_rate_ci(prov_hits, sub_sys, n_boot=n_boot, seed=seed)
            fd_pt, fd_lo, fd_hi = _bootstrap_rate_ci(false_dec_hits, sub_sys, n_boot=n_boot, seed=seed)
            gap_hits = [p - a for p, a in zip(pm_abs_hits, a1_abs_hits)] if m == "provmat_verify" else [0] * len(idxs)
            gap_pt, gap_lo, gap_hi = _bootstrap_rate_ci(gap_hits, sub_sys, n_boot=n_boot, seed=seed)

            rows.append(
                {
                    "functional_tag": tag,
                    "method": m,
                    "n_claims": int(len(idxs)),
                    "n_chemsys_clusters": int(len(set(sub_sys))),
                    "abstention_rate": abs_pt,
                    "abstention_ci_low": abs_lo,
                    "abstention_ci_high": abs_hi,
                    "provenance_incompat_rate": prov_pt,
                    "provenance_incompat_ci_low": prov_lo,
                    "provenance_incompat_ci_high": prov_hi,
                    "false_decision_rate": fd_pt,
                    "false_decision_ci_low": fd_lo,
                    "false_decision_ci_high": fd_hi,
                    "abstention_gap_vs_a1": gap_pt if m == "provmat_verify" else None,
                    "abstention_gap_vs_a1_ci_low": gap_lo if m == "provmat_verify" else None,
                    "abstention_gap_vs_a1_ci_high": gap_hi if m == "provmat_verify" else None,
                }
            )
    return pd.DataFrame(rows)
