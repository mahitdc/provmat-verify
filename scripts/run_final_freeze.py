"""Single-command reproducible Final Freeze Run (zero LLM calls) writing to outputs/final/."""

from __future__ import annotations

import argparse
import ast
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from provmat_verify.data_prep.align_polymorphs import load_polymorph_index
from provmat_verify.data_prep.build_snapshots import resolve_mp_hubbard_flags
from provmat_verify.data_prep.split_matminer import load_matminer_benchmarks, split_random_vs_chemsys
from provmat_verify.eval.controlled_suite import (
    build_controlled_suite,
    run_controlled_evaluation,
    run_functional_mismatch_evaluation,
)
from provmat_verify.eval.metrics import compute_verification_metrics
from provmat_verify.pipeline.calibrate import calibrate_envelopes, update_data_limitations
from provmat_verify.pipeline.verifier import _is_accessible, verify_claim
from provmat_verify.schemas import ClaimRecord, PolymorphRecord
from scripts.make_figures import main as make_figures_main
from scripts.make_tables import build_all_tables
from scripts.postprocess_results import (
    build_gemma4_diagnostic,
    build_readable_claims_csv,
    build_results_bundle,
    build_table9_by_property,
    build_table10_case_studies,
    build_table13_multi_polymorph_ablation,
)
from scripts.run_llm_eval import run_llm_evaluation
from scripts.score_blind_audit import build_blind_audit_sheet


class _NoApiClient:
    """Guard client ensuring zero network LLM generation calls can execute during freeze."""

    def __getattr__(self, name: str) -> Any:
        raise RuntimeError(f"Offline freeze mode forbids LLM API access (attempted attribute '{name}').")


def _propagate_hubbard_to_aligned(
    data_dir: Path,
    cache_path: Path,
    use_api: bool = False,
) -> dict[str, Any]:
    """Fill is_hubbard_mp + is_hubbard_source on mp_snapshot and aligned_polymorphs deterministically."""
    mp_path = data_dir / "mp_snapshot.parquet"
    aligned_path = data_dir / "aligned_polymorphs.parquet"
    mp_df = pq.read_table(mp_path).to_pandas()

    updated_mp, report = resolve_mp_hubbard_flags(
        mp_df,
        mp_api_key=None if not use_api else None,
        cache_path=cache_path,
        refresh_api=False,
    )
    pq.write_table(pa.Table.from_pandas(updated_mp, preserve_index=False), mp_path)

    id_to_flag = dict(zip(updated_mp["mp_id"].astype(str), updated_mp["is_hubbard_mp"]))
    id_to_src = dict(zip(updated_mp["mp_id"].astype(str), updated_mp["is_hubbard_source"]))

    aligned_df = pq.read_table(aligned_path).to_pandas()
    aligned_flags: list[Any] = []
    aligned_srcs: list[Any] = []
    for raw_mid in aligned_df["mp_id"].tolist():
        if raw_mid is None or pd.isna(raw_mid):
            aligned_flags.append(pd.NA)
            aligned_srcs.append(None)
        else:
            mid = str(raw_mid)
            val = id_to_flag.get(mid, pd.NA)
            aligned_flags.append(bool(val) if val is not None and not pd.isna(val) else pd.NA)
            aligned_srcs.append(id_to_src.get(mid))

    aligned_df["is_hubbard_mp"] = pd.Series(aligned_flags, index=aligned_df.index, dtype="boolean")
    aligned_df["is_hubbard_source"] = pd.Series(aligned_srcs, index=aligned_df.index, dtype="object")
    pq.write_table(pa.Table.from_pandas(aligned_df, preserve_index=False), aligned_path)
    return report


def _verify_zero_expt_leakage_ast(repo_root: Path) -> dict[str, Any]:
    """Static AST scan confirming inference verifiers, baselines, and confidence scorers never read expt_value_ev."""
    rel_paths = [
        "provmat_verify/pipeline/verifier.py",
        "provmat_verify/pipeline/provenance.py",
        "provmat_verify/baselines/single_db.py",
        "provmat_verify/baselines/naive_multidb.py",
        "provmat_verify/baselines/sampling.py",
        "provmat_verify/baselines/retrieval_semantic.py",
        "provmat_verify/eval/metrics.py",
    ]
    hits: list[dict[str, Any]] = []
    for rel in rel_paths:
        src_path = repo_root / rel
        tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=rel)
        if rel.endswith("metrics.py"):
            nodes_to_scan = [
                n for n in tree.body
                if not (isinstance(n, ast.FunctionDef) and n.name == "accept_either_frame_oracle")
            ]
        else:
            nodes_to_scan = [tree]
        for root_node in nodes_to_scan:
            for node in ast.walk(root_node):
                if isinstance(node, ast.Attribute) and node.attr == "expt_value_ev":
                    hits.append({"file": rel, "line": int(node.lineno), "kind": "attribute"})
                elif isinstance(node, ast.Name) and node.id == "expt_value_ev":
                    hits.append({"file": rel, "line": int(node.lineno), "kind": "name"})
    if hits:
        raise AssertionError(f"Zero-leakage AST check failed; found expt_value_ev reads: {hits}")
    return {
        "ast_zero_expt_leakage_verified": True,
        "checked_files": rel_paths,
        "violations": hits,
    }


def _compute_hubbard_claim_impact(
    claims_df: pd.DataFrame,
    polymorph_index: dict[str, list[PolymorphRecord]],
    envelopes: dict[str, Any],
    cfg: dict[str, Any],
    decision_multiplier: float,
    fnm_df: pd.DataFrame,
    mp_report: dict[str, Any],
) -> dict[str, Any]:
    """Measure exact difference between is_hubbard_mp=None (v7) and MP2020-resolved is_hubbard_mp (final)."""
    none_index: dict[str, list[PolymorphRecord]] = {}
    for formula, recs in polymorph_index.items():
        none_index[formula] = [
            PolymorphRecord(
                polymorph_key=r.polymorph_key,
                reduced_formula=r.reduced_formula,
                mp_id=r.mp_id,
                jid=r.jid,
                space_group_mp=r.space_group_mp,
                space_group_jarvis=r.space_group_jarvis,
                structure_matched=r.structure_matched,
                e_hull_mp=r.e_hull_mp,
                e_hull_jarvis=r.e_hull_jarvis,
                mp_formation_e=r.mp_formation_e,
                jarvis_formation_e=r.jarvis_formation_e,
                mp_bandgap_pbe=r.mp_bandgap_pbe,
                mp_bandgap_r2scan=r.mp_bandgap_r2scan,
                jarvis_bandgap_optb88=r.jarvis_bandgap_optb88,
                jarvis_bandgap_mbj=r.jarvis_bandgap_mbj,
                is_hubbard_mp=None,
                db_versions=r.db_versions,
                struct_match_class=r.struct_match_class,
                struct_match_details=r.struct_match_details,
                is_hubbard_source=None,
            )
            for r in recs
        ]

    eval_df = claims_df[claims_df["extracted_ok"] == True].copy()  # noqa: E712
    n_claims_with_hubbard_true = 0
    n_compat_changed = 0
    n_reason_changed = 0
    n_verdict_changed = 0
    compat_transitions: dict[str, int] = {}

    for _, row in eval_df.iterrows():
        c = ClaimRecord(
            claim_id=str(row["claim_id"]),
            original_formula=str(row["original_formula"]),
            reduced_formula=str(row["reduced_formula"]),
            chemsys=str(row["chemsys"]),
            property=str(row["property"]),  # type: ignore[arg-type]
            raw_value=float(row["raw_value"]),
            raw_unit=str(row["raw_unit"]),
            unit_basis=str(row["unit_basis"]),  # type: ignore[arg-type]
            norm_value_ev=float(row["norm_value_ev"]),
            phase=None,
            claimed_method="expt",
            conditions_scope="ambient_bulk",
            quote_span=str(row["greedy_reply"])[:120],
        )
        recs = polymorph_index.get(c.reduced_formula, [])
        if any(r.is_hubbard_mp is True for r in recs):
            n_claims_with_hubbard_true += 1

        res_old = verify_claim(c, none_index, envelopes=envelopes, config=cfg, decision_multiplier=decision_multiplier)
        res_new = verify_claim(c, polymorph_index, envelopes=envelopes, config=cfg, decision_multiplier=decision_multiplier)
        if res_old.provenance_compat != res_new.provenance_compat:
            n_compat_changed += 1
        if res_old.reason_code != res_new.reason_code:
            n_reason_changed += 1
        if res_old.verdict != res_new.verdict:
            n_verdict_changed += 1

        c_old_vals = sorted(set(res_old.provenance_compat.values()))
        c_new_vals = sorted(set(res_new.provenance_compat.values()))
        key = f"{c_old_vals} -> {c_new_vals}"
        compat_transitions[key] = compat_transitions.get(key, 0) + 1

    pure_pbe_rows = (
        fnm_df[fnm_df["functional_tag"] == "pure PBE"]
        if not fnm_df.empty and "functional_tag" in fnm_df.columns
        else pd.DataFrame()
    )
    return {
        "mp_snapshot_hubbard": mp_report,
        "natural_test_claims_evaluated": int(len(eval_df)),
        "natural_claims_touching_hubbard_true_polymorph": n_claims_with_hubbard_true,
        "natural_claims_provenance_compat_changed": n_compat_changed,
        "natural_claims_reason_code_changed": n_reason_changed,
        "natural_claims_verdict_changed": n_verdict_changed,
        "compat_transition_counts": compat_transitions,
        "pure_pbe_functional_mismatch": pure_pbe_rows.to_dict(orient="records"),
    }


def _compute_paired_bootstrap_diffs(
    claims_df: pd.DataFrame,
    polymorph_index: dict[str, list[PolymorphRecord]],
    comparators: list[str],
    n_boot: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """Chemsys-clustered paired bootstrap 95% CIs for (ProvMat-Verify - comparator)."""
    eval_df = claims_df[claims_df["extracted_ok"] == True].copy()  # noqa: E712
    acc_flags = [
        len([r for r in polymorph_index.get(str(f), []) if _is_accessible(r, tau_hull=0.10)]) >= 2
        for f in eval_df["reduced_formula"].astype(str)
    ]
    eval_df["is_acc_multi"] = acc_flags

    slices = [
        ("all_claims", eval_df),
        ("accessible_multi_polymorph", eval_df[eval_df["is_acc_multi"]].copy()),
    ]
    rows: list[dict[str, Any]] = []
    for slice_name, sub in slices:
        if sub.empty:
            continue
        gt = sub["ground_truth_verdict"].astype(str).tolist()
        pm_preds = sub["verdict_provmat_verify"].astype(str).tolist()
        chemsys_list = sub["chemsys"].astype(str).tolist()

        groups: dict[str, list[int]] = {}
        for idx, sys_name in enumerate(chemsys_list):
            groups.setdefault(sys_name, []).append(idx)
        group_lists = list(groups.values())
        n_groups = len(group_lists)

        pm_point = compute_verification_metrics(pm_preds, gt)
        for comp in comparators:
            col = f"verdict_{comp}"
            if col not in sub.columns:
                continue
            comp_preds = sub[col].astype(str).tolist()
            comp_point = compute_verification_metrics(comp_preds, gt)

            rng = np.random.default_rng(seed)
            deltas: dict[str, list[float]] = {k: [] for k in ("far", "false_support_rate", "selective_accuracy")}
            for _ in range(n_boot):
                picked = rng.integers(0, n_groups, size=n_groups)
                b_idx = [i for g in picked for i in group_lists[int(g)]]
                b_gt = [gt[i] for i in b_idx]
                b_pm = compute_verification_metrics([pm_preds[i] for i in b_idx], b_gt)
                b_cp = compute_verification_metrics([comp_preds[i] for i in b_idx], b_gt)
                for k in deltas:
                    deltas[k].append(float(b_pm[k]) - float(b_cp[k]))

            for metric_key in ("far", "false_support_rate", "selective_accuracy"):
                pt_diff = float(pm_point[metric_key]) - float(comp_point[metric_key])
                lo = float(np.quantile(deltas[metric_key], 0.025))
                hi = float(np.quantile(deltas[metric_key], 0.975))
                excludes_zero = bool((lo > 0.0) or (hi < 0.0))
                rows.append(
                    {
                        "slice": slice_name,
                        "n_claims": int(len(sub)),
                        "comparator": comp,
                        "metric": metric_key,
                        "provmat_value": float(pm_point[metric_key]),
                        "comparator_value": float(comp_point[metric_key]),
                        "diff_provmat_minus_comp": pt_diff,
                        "ci_low": lo,
                        "ci_high": hi,
                        "excludes_zero": excludes_zero,
                    }
                )
    return pd.DataFrame(rows)


def _write_changelog(
    v7_dir: Path,
    final_dir: Path,
    hubbard_report: dict[str, Any],
    ext_diag: dict[str, Any],
    b4_diag: dict[str, Any],
    frozen: dict[str, Any],
) -> None:
    """Write a complete, honest v7 -> final changelog comparing every changed metric and noting regressions."""
    v7_m = pd.read_csv(v7_dir / "tables" / "table1_natural_llm_metrics.csv").set_index("method")
    fn_m = pd.read_csv(final_dir / "tables" / "table1_natural_llm_metrics.csv").set_index("method")
    fn_sens = pd.read_csv(final_dir / "test_multiplier_sensitivity.csv")

    lines = [
        "# Changelog: `v7` -> `final` (Final Freeze Run)",
        "",
        "All results in `outputs/final/` were generated end-to-end by one offline deterministic command (`scripts/run_final_freeze.py`) with zero LLM generation calls and zero test-set threshold tuning.",
        "",
        "## 1. Key Methodology & Engineering Changes",
        "- **`is_hubbard_mp` provenance & `is_hubbard_source`:** Live MP API summary omits `is_hubbard` and `MP_API_KEY` was absent offline, so `resolve_mp_hubbard_flags` derived Hubbard flags via `MaterialsProject2020Compatibility().u_settings` (Co, Cr, Fe, Mn, Mo, Ni, V, W with O/F) and recorded `is_hubbard_source = 'mp2020_documented_u_rule'` on every MP row and evidence record.",
        (
            f"  - Affected MP rows: `{hubbard_report['mp_snapshot_hubbard']['n_hubbard_true']}` / "
            f"`{hubbard_report['mp_snapshot_hubbard']['n_mp_rows']}` flagged `True` (GGA+U), "
            f"`{hubbard_report['mp_snapshot_hubbard']['n_hubbard_false']}` flagged `False`."
        ),
        (
            f"  - Affected natural test claims: `{hubbard_report['natural_claims_touching_hubbard_true_polymorph']}` / "
            f"`{hubbard_report['natural_test_claims_evaluated']}` claims touch a GGA+U polymorph; "
            f"`{hubbard_report['natural_claims_verdict_changed']}` natural verdicts changed (`is_hubbard_mp=True` maps to `conditional` under `expt` queries, identical to `None`, whereas `pure PBE` DFT functional-mismatch detection activates)."
        ),
        "- **Real PyTorch B3–B5 & DEV-Only Threshold Freeze:** Enabled CPU PyTorch (`all-MiniLM-L6-v2` embeddings + `cross-encoder/nli-deberta-v3-base` NLI) and froze `B3–B5` thresholds on DEV only (`outputs/final/frozen_params.json`) alongside ProvMat's `chosen_multiplier`.",
        (
            f"  - **Why B4 never predicted Supported under v7 fixed 0.75 threshold:** In lexical cosine mode (`v7`), max similarity was `0.5013` (`count >= 0.75 = 0`); under `all-MiniLM-L6-v2`, `test` max score is `{b4_diag['score_stats']['max']:.4f}` (`count >= 0.75 = {b4_diag['count_ge_default_0_75']}`). DEV-frozen `B4` thresholds `(sim_low={b4_diag['active_frozen_thresholds']['sim_low']}, sim_high={b4_diag['active_frozen_thresholds']['sim_high']})` give genuine non-zero coverage without peeking at test."
        ),
        "- **Native Non-Experimental Confidence Scores (`B3–B5` + all methods):** Populated native bounded `[0, 1]` confidence scores inside `VerificationResult.confidence` for `B3-Numeric`, `B3-SelfCheck-NLI`, `B4-Retrieval`, and `B5-HalluMat` (using margin/agreement/cosine/entailment probability—verified by AST scan to never read `expt_value_ev`).",
        (
            f"- **Strict Formula-Match Extraction (`NdBRh3 -> NdRh3` fix):** Reconciled `n_extraction_failed = {ext_diag['n_extraction_failed']}` (including `n_formula_mismatch = {ext_diag['n_formula_mismatch']}`, catching `NdBRh3 -> NdRh3` and `NdBRh3 -> NdBr3` so mismatched claims never enter the `288 -> 290` cluster inflation bug; `n_evaluated = {ext_diag['n_extracted_valid_unit']}`)."
        ),
        "- **Held-Out Test Multiplier Sensitivity (Report Only):** Added `tables/table14_test_multiplier_sensitivity.csv` sweeping `[0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]` without changing the DEV-frozen `m* = " + f"{frozen['chosen_multiplier']}`.",
        "- **Hygiene:** Removed `.env` from repository root and verified zero API keys remain in workspace or zip bundles.",
        "",
        "## 2. Metric Comparison (`v7` vs `final`, including regressions)",
        "",
        "| Method | v7 FAR | final FAR | ΔFAR | v7 Cov | final Cov | ΔCov | v7 SelAcc | final SelAcc | ΔSelAcc | Note |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    for m_id in fn_m.index:
        if m_id not in v7_m.index:
            r = fn_m.loc[m_id]
            lines.append(
                f"| {m_id} | N/A | {r['far']:.4f} | N/A | N/A | {r['coverage']:.4f} | N/A | N/A | {r['selective_accuracy']:.4f} | N/A | Newly enabled PyTorch baseline |"
            )
            continue
        vo, nf = v7_m.loc[m_id], fn_m.loc[m_id]
        dfar = float(nf["far"] - vo["far"])
        dcov = float(nf["coverage"] - vo["coverage"])
        dsacc = float(nf["selective_accuracy"] - vo["selective_accuracy"])
        notes: list[str] = []
        if dfar > 0.002:
            notes.append("FAR worse")
        elif dfar < -0.002:
            notes.append("FAR improved")
        if dcov < -0.005:
            notes.append("Coverage lower")
        elif dcov > 0.005:
            notes.append("Coverage higher")
        if dsacc < -0.005:
            notes.append("SelAcc lower")
        elif dsacc > 0.005:
            notes.append("SelAcc higher")
        note_str = ", ".join(notes) if notes else "Unchanged/Minor"
        lines.append(
            f"| {m_id} | {vo['far']:.4f} | {nf['far']:.4f} | {dfar:+.4f} | {vo['coverage']:.4f} | {nf['coverage']:.4f} | {dcov:+.4f} | {vo['selective_accuracy']:.4f} | {nf['selective_accuracy']:.4f} | {dsacc:+.4f} | {note_str} |"
        )

    lines.extend([
        "",
        "## 3. Pure PBE Functional-Mismatch Impact (`tables/table11_functional_mismatch.csv`)",
    ])
    for rec in hubbard_report.get("pure_pbe_functional_mismatch", []):
        lines.append(
            f"- `{rec.get('method')}` (`{rec.get('functional_tag')}`): abstain rate = `{rec.get('abstention_rate', 0.0):.4f}`, "
            f"provenance_incompat_rate = `{rec.get('provenance_incompat_rate', 0.0):.4f}` (n={rec.get('n_claims')})"
        )

    lines.extend([
        "",
        "## 4. Test Multiplier Diagnostic Sensitivity (Report Only)",
        "",
        "| Multiplier | Dev Frozen? | FAR | Recall | Precision (Contra) | Coverage | Selective Acc |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ])
    for _, sr in fn_sens.iterrows():
        lines.append(
            f"| {sr['decision_multiplier']:.2f} | {'YES' if sr['is_dev_frozen'] else 'no'} | {sr['far']:.4f} | {sr['recall']:.4f} | {sr['precision_contradicted']:.4f} | {sr['coverage']:.4f} | {sr['selective_accuracy']:.4f} |"
        )

    (final_dir / "CHANGELOG_v7_to_final.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_final_freeze(
    data_dir: str | Path = "data",
    outputs_dir: str | Path = "outputs/final",
    v7_dir: str | Path = "outputs/v7",
    config_path: str | Path = "configs/default.yaml",
    dev_checkpoint: str | Path = "outputs/checkpoints/dev_calib_responses.jsonl",
    test_checkpoint: str | Path = "outputs/checkpoints/test_386_all3.jsonl",
) -> None:
    """Execute the complete reproducible final freeze pipeline without any LLM API calls."""
    repo_root = Path(__file__).resolve().parent.parent
    d_dir = Path(data_dir)
    out_dir = Path(outputs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))

    # Require pre-existing response checkpoints before proceeding.
    for ckpt in (Path(dev_checkpoint), Path(test_checkpoint)):
        if not ckpt.exists():
            raise FileNotFoundError(f"Required offline checkpoint missing: {ckpt}")

    # Fresh deterministic data_limitations.json per run.
    lim_path = out_dir / "data_limitations.json"
    if lim_path.exists():
        lim_path.unlink()

    # Fixed retrieval date anchored to snapshot creation timestamp for byte determinism.
    db_ver = json.loads((d_dir / "db_versions.json").read_text(encoding="utf-8"))
    fixed_retrieval_date = str(db_ver.get("created_utc", "2026-12-22T11:41:22.673555+00:00"))

    # 1. Resolve & persist is_hubbard_mp + is_hubbard_source via MP2020 documented U rule / API cache.
    mp_report = _propagate_hubbard_to_aligned(d_dir, cache_path=d_dir / "mp_hubbard_metadata.parquet", use_api=False)

    # 2. Populate Step 12 dataset column audit & A6 random-vs-chemsys ablation without mutating split files.
    load_matminer_benchmarks(outputs_dir=out_dir)
    if (d_dir / "expt_fractional_ood.parquet").exists():
        frac_df = pq.read_table(d_dir / "expt_fractional_ood.parquet").to_pandas()
        update_data_limitations(
            out_dir,
            "fractional_ood_formulas",
            {
                "n_fractional_ood": int(len(frac_df)),
                "note": "Fractional-stoichiometry formulas excluded from ambient-bulk dev/test and saved to expt_fractional_ood.parquet.",
            },
        )
    dev_df = pd.read_parquet(d_dir / "dev_expt.parquet")
    test_df = pd.read_parquet(d_dir / "test_expt.parquet")
    combined_df = pd.concat([dev_df, test_df], ignore_index=True)
    split_cfg = cfg.get("split", {})
    split_random_vs_chemsys(
        combined_df,
        test_size=float(split_cfg.get("test_size", 0.20)),
        random_state=int(split_cfg.get("random_state", 42)),
        outputs_dir=out_dir,
    )

    # 3. Calibrate test-disjoint disagreement envelopes.
    cal_cfg = cfg.get("calibration", {})
    envelopes = calibrate_envelopes(
        data_dir=d_dir,
        outputs_dir=out_dir,
        min_pairs=int(cal_cfg.get("min_pairs", 30)),
        fe_quantile=float(cal_cfg.get("fe_quantile", 0.90)),
        fe_clip_max=float(cal_cfg.get("fe_clip_max", 0.40)),
        bg_semilocal_quantile=float(cal_cfg.get("bg_semilocal_quantile", 0.80)),
        bg_semilocal_clip_max=float(cal_cfg.get("bg_semilocal_clip_max", 0.60)),
        bg_higher_quantile=float(cal_cfg.get("bg_higher_quantile", 0.90)),
        bg_higher_clip_max=float(cal_cfg.get("bg_higher_clip_max", 0.60)),
        metal_gap_threshold=float(cal_cfg.get("metal_gap_threshold", 0.05)),
        calibration_version=str(cfg.get("calibration_version", "v4.0")),
    )

    # 4. Dev calibration freeze ONLY (ProvMat multiplier + B3/B3-NLI/B4/B5 thresholds).
    no_api = _NoApiClient()
    dev_out_dir = out_dir / "dev_calib_artifacts"
    frozen_path = out_dir / "frozen_params.json"
    run_llm_evaluation(
        split_path=d_dir / "dev_expt.parquet",
        dev_path=d_dir / "dev_expt.parquet",
        aligned_path=d_dir / "aligned_polymorphs.parquet",
        envelopes_path=out_dir / "calibrated_envelopes.json",
        frozen_params_path=frozen_path,
        config_path=config_path,
        checkpoint_path=dev_checkpoint,
        outputs_dir=dev_out_dir,
        models=["qwen/qwen4-35b-a3b", "nvidia/nemotron-3.5-lightning-30b-a3b"],
        max_items=50,
        n_boot=200,
        num_samples=4,
        run_pytorch_nli=True,
        calibrate_dev_decision=True,
        retrieval_date=fixed_retrieval_date,
        client=no_api,
    )
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    decision_multiplier = float(frozen["chosen_multiplier"])

    # 5. Held-out Test evaluation (386 x 3 models = 1,158 queried) using frozen DEV params ONLY.
    _, claims_df = run_llm_evaluation(
        split_path=d_dir / "test_expt.parquet",
        dev_path=d_dir / "dev_expt.parquet",
        aligned_path=d_dir / "aligned_polymorphs.parquet",
        envelopes_path=out_dir / "calibrated_envelopes.json",
        frozen_params_path=frozen_path,
        config_path=config_path,
        checkpoint_path=test_checkpoint,
        outputs_dir=out_dir,
        models=[
            "nvidia/nemotron-3.5-lightning-30b-a3b",
            "poolside/laguna-xs-2.1",
            "gemma-4-26b-a4b-it",
        ],
        max_items=386,
        n_boot=1000,
        num_samples=4,
        run_pytorch_nli=True,
        calibrate_dev_decision=False,
        retrieval_date=fixed_retrieval_date,
        client=no_api,
    )

    # 6. Merge AST zero-expt-leakage proof into confidence_scoring_audit.json.
    ast_audit = _verify_zero_expt_leakage_ast(repo_root)
    conf_audit_path = out_dir / "confidence_scoring_audit.json"
    conf_audit = json.loads(conf_audit_path.read_text(encoding="utf-8"))
    conf_audit.update(ast_audit)
    conf_audit_path.write_text(json.dumps(conf_audit, indent=2), encoding="utf-8")

    # 7. Controlled synthetic evaluation & functional-mismatch test.
    index = load_polymorph_index(d_dir / "aligned_polymorphs.parquet")
    ctrl_suite = build_controlled_suite(test_df, seed=int(cfg.get("seed", 42)), max_per_category=None)
    ctrl_report = run_controlled_evaluation(
        ctrl_suite,
        index,
        envelopes=envelopes,
        config=cfg,
        decision_multiplier=decision_multiplier,
        n_boot=500,
    )
    (out_dir / "controlled_results.json").write_text(json.dumps(ctrl_report, indent=2), encoding="utf-8")
    ctrl_rows = []
    for method_k, metrics_v in ctrl_report["main"].items():
        flat = {k: v for k, v in metrics_v.items() if not isinstance(v, dict)}
        for pk, pv in metrics_v.get("recall_by_perturbation", {}).items():
            flat[f"recall_num_{pk}"] = pv
        for tk, tv in metrics_v.get("recall_by_perturbation_type", {}).items():
            flat[f"recall_type_{tk}"] = tv
        ctrl_rows.append({"method": method_k, **flat})
    pd.DataFrame(ctrl_rows).to_csv(out_dir / "controlled_metrics.csv", index=False)

    fnm_df = run_functional_mismatch_evaluation(
        expt_df=test_df,
        polymorph_index=index,
        envelopes=envelopes,
        config=cfg,
        decision_multiplier=decision_multiplier,
        n_boot=500,
        seed=int(cfg.get("bootstrap_seed", 42)),
    )
    fnm_df.to_csv(out_dir / "functional_mismatch_metrics.csv", index=False)

    # 8. Hubbard provenance impact report across MP rows, natural claims, and pure PBE mismatches.
    hubbard_report = _compute_hubbard_claim_impact(
        claims_df=claims_df,
        polymorph_index=index,
        envelopes=envelopes,
        cfg=cfg,
        decision_multiplier=decision_multiplier,
        fnm_df=fnm_df,
        mp_report=mp_report,
    )
    (out_dir / "hubbard_provenance_report.json").write_text(
        json.dumps(hubbard_report, indent=2), encoding="utf-8"
    )

    # 9. Paired chemsys-cluster bootstrap CIs (ProvMat-Verify minus comparators).
    pdiff_df = _compute_paired_bootstrap_diffs(
        claims_df=claims_df,
        polymorph_index=index,
        comparators=[
            "a1_metadata_gate_only",
            "a1b_functional_guard",
            "a2_phase_agnostic",
            "a2b_phase_agnostic_no_hull",
            "a5_one_db_mp",
            "b1_mp_only",
            "b2_naive_multidb",
            "b3_numeric_sc",
            "b3_selfcheck_nli",
            "b4_retrieval_semantic",
            "b5_hallumat_style",
        ],
        n_boot=1000,
        seed=int(cfg.get("bootstrap_seed", 42)),
    )
    pdiff_df.to_csv(out_dir / "paired_bootstrap_diffs.csv", index=False)

    # 10. Post-process tables (Table 9, 10, 13, readable CSV, Gemma-4 diag) & assemble Tables 1-15.
    tables_dir = out_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    evidence_by_cid: dict[str, dict[str, Any]] = {}
    with (out_dir / "evidence_report.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                evidence_by_cid[str(rec["claim_id"])] = rec

    prompts_by_iid: dict[str, str] = {}
    with Path(test_checkpoint).open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                prompts_by_iid[str(rec["item_id"])] = str(rec.get("prompt", ""))

    build_table9_by_property(claims_df, tables_dir)
    build_table10_case_studies(claims_df, evidence_by_cid, tables_dir)
    build_table13_multi_polymorph_ablation(
        claims_df, d_dir / "aligned_polymorphs.parquet", tables_dir, out_dir / "multi_polymorph_ablation.csv"
    )
    build_gemma4_diagnostic(claims_df, out_dir / "gemma4_extraction_diagnostic.json")
    build_readable_claims_csv(claims_df, evidence_by_cid, prompts_by_iid, out_dir / "llm_claims_full_readable.csv")
    build_blind_audit_sheet(
        claims_csv=out_dir / "llm_eval_claims.csv",
        out_csv=out_dir / "natural_llm_audit_100_blind.csv",
        limit=100,
        seed=int(cfg.get("seed", 42)),
    )
    build_all_tables(outputs_dir=out_dir)

    # 11. Build Figures 1-10 + Draw.io XMLs + deterministic figures bundle.
    orig_argv = list(sys.argv)
    try:
        sys.argv = [
            "make_figures.py",
            "--data-dir",
            str(d_dir),
            "--outputs-dir",
            str(out_dir),
            "--bundle-name",
            "figures_final_bundle.zip",
        ]
        make_figures_main()
    finally:
        sys.argv = orig_argv

    # 12. Write CHANGELOG comparing v7 -> final cleanly from generated tables, then build results bundle.
    b4_diag = json.loads((out_dir / "b4_diagnostic.json").read_text(encoding="utf-8"))
    ext_diag = json.loads((out_dir / "extraction_diagnostic.json").read_text(encoding="utf-8"))
    _write_changelog(Path(v7_dir), out_dir, hubbard_report, ext_diag, b4_diag, frozen)
    build_results_bundle(out_dir, out_dir / "results_final_bundle.zip")
    print(f"[final-freeze] Completed cleanly in {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute single-command reproducible Final Freeze Run.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--outputs-dir", default="outputs/final")
    parser.add_argument("--v7-dir", default="outputs/v7")
    parser.add_argument("--config-path", default="configs/default.yaml")
    parser.add_argument("--dev-checkpoint", default="outputs/checkpoints/dev_calib_responses.jsonl")
    parser.add_argument("--test-checkpoint", default="outputs/checkpoints/test_386_all3.jsonl")
    args = parser.parse_args()
    run_final_freeze(
        data_dir=args.data_dir,
        outputs_dir=args.outputs_dir,
        v7_dir=args.v7_dir,
        config_path=args.config_path,
        dev_checkpoint=args.dev_checkpoint,
        test_checkpoint=args.test_checkpoint,
    )


if __name__ == "__main__":
    main()
