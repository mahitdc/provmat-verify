"""End-to-end LLM evaluation runner (v4): multi-model NIM, dev calibration, B1-B5, A1-A5, slices, evidence JSONL."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import threading
from collections import Counter
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
import yaml

from provmat_verify.baselines.naive_multidb import (
    verify_ablation_binary_forced,
    verify_ablation_functional_guard,
    verify_ablation_no_provenance,
    verify_ablation_one_db,
    verify_multidb_fixed_tol,
    verify_multidb_phase_agnostic,
    verify_naive_multidb,
)
from provmat_verify.baselines.retrieval_semantic import (
    HALLUMAT_DIFFERENCES,
    evaluate_b4_retrieval_semantic,
    evaluate_b5_hallumat_style,
    score_b5_nli_against_db,
)
from provmat_verify.baselines.sampling import (
    MAX_RPM,
    NIM_MODEL,
    RPMLimiter,
    append_jsonl_checkpoint,
    call_nim_chat,
    create_nim_client,
    evaluate_sampling_baselines,
    load_jsonl_checkpoint,
)
from provmat_verify.baselines.single_db import verify_jarvis_only, verify_mp_pbe_fixed
from provmat_verify.data_prep.align_polymorphs import load_polymorph_index
from provmat_verify.eval.metrics import (
    accept_either_frame_oracle,
    bootstrap_metrics_by_chemsys,
    compute_matched_coverage_metrics,
    compute_method_aurc,
    compute_verification_metrics,
    get_confidence_scoring_spec,
    score_verification_confidence,
)
from provmat_verify.eval.natural_llm_audit import export_manual_audit_sheet
from provmat_verify.eval.slices import evaluate_error_slices
from provmat_verify.pipeline.calibrate import (
    calibrate_dev_decision_multiplier,
    load_calibrated_envelopes,
    load_frozen_params,
)
from provmat_verify.pipeline.evidence import build_evidence_record, write_evidence_report
from provmat_verify.pipeline.extract import extract_claims, normalize_formula
from provmat_verify.pipeline.verifier import verify_claim
from provmat_verify.schemas import ClaimRecord, PolymorphRecord, VerificationResult, Verdict


def _build_prompt(formula: str, prop: str) -> str:
    if prop == "formation_energy":
        return (
            f"State the ambient bulk formation energy of {formula} in eV/atom as a concise single sentence "
            "including the material formula, numeric value, and explicit unit."
        )
    return (
        f"State the ambient bulk electronic band gap of {formula} in eV as a concise single sentence "
        "including the material formula, numeric value, and explicit unit."
    )


def _model_slug(model_name: str) -> str:
    return model_name.replace("/", "_").replace(":", "_")


def _query_greedy_and_samples(
    items: list[dict[str, Any]],
    checkpoint_path: Path,
    num_samples: int = 4,
    max_workers: int = 8,
    max_rpm: int = MAX_RPM,
    sample_temperature: float = 0.7,
    client: Optional[Any] = None,
) -> dict[str, dict[str, Any]]:
    """Query NIM for 1 greedy (temp=0.0) + k stochastic samples per (model, material) with checkpointing."""
    existing = load_jsonl_checkpoint(checkpoint_path)
    pending = [it for it in items if str(it["item_id"]) not in existing]
    results: dict[str, dict[str, Any]] = dict(existing)

    if not pending:
        return results

    nim_client = client if client is not None else create_nim_client()
    limiter = RPMLimiter(max_rpm=max_rpm)
    write_lock = threading.Lock()

    def _run_one(item: dict[str, Any]) -> dict[str, Any]:
        item_id = str(item["item_id"])
        model = str(item["model"])
        prompt = _build_prompt(str(item["original_formula"]), str(item["property"]))
        messages = [{"role": "user", "content": prompt}]

        greedy_reply = call_nim_chat(
            client=nim_client,
            messages=messages,
            limiter=limiter,
            model=model,
            temperature=0.0,
            max_tokens=256,
        )
        samples = [
            call_nim_chat(
                client=nim_client,
                messages=messages,
                limiter=limiter,
                model=model,
                temperature=sample_temperature,
                max_tokens=256,
            )
            for _ in range(num_samples)
        ]
        row = {
            "item_id": item_id,
            "model": model,
            "original_formula": str(item["original_formula"]),
            "reduced_formula": str(item["reduced_formula"]),
            "chemsys": str(item["chemsys"]),
            "property": str(item["property"]),
            "expt_value_ev": float(item["expt_value_ev"]),
            "prompt": prompt,
            "greedy_reply": greedy_reply,
            "samples": samples,
        }
        append_jsonl_checkpoint(checkpoint_path, write_lock, row)
        return row

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(_run_one, item) for item in pending]
        for fut in concurrent.futures.as_completed(futures):
            row = fut.result()
            results[str(row["item_id"])] = row

    return results


def _diagnose_extraction(
    greedy_reply: str,
    item: dict[str, Any],
) -> tuple[Optional[ClaimRecord], Optional[str], Optional[str]]:
    """Return (claim, error_reason, extracted_formula) verifying property AND target reduced_formula."""
    claims = extract_claims(greedy_reply, doc_id=str(item["item_id"]))
    target_prop = str(item["property"])
    prop_matches = [c for c in claims if c.property == target_prop]
    if not prop_matches:
        return None, "no_matching_property_claim", None

    target_reduced: Optional[str] = None
    if item.get("reduced_formula"):
        target_reduced = str(item["reduced_formula"])
    elif item.get("original_formula"):
        target_reduced, _, _ = normalize_formula(str(item["original_formula"]))

    if target_reduced is not None:
        for c in prop_matches:
            if c.reduced_formula == target_reduced:
                return c, None, c.reduced_formula
        return None, "formula_mismatch", prop_matches[0].reduced_formula

    return prop_matches[0], None, prop_matches[0].reduced_formula


def _select_extracted_claim(
    greedy_reply: str,
    item: dict[str, Any],
) -> Optional[ClaimRecord]:
    """Return extracted claim matching queried property (and reduced_formula when supplied), else None."""
    claim, _, _ = _diagnose_extraction(greedy_reply, item)
    return claim


def _pick_dev_baseline_params(
    candidates: list[dict[str, Any]],
    target_far: float,
    min_cov: float,
) -> dict[str, Any]:
    """Select baseline thresholds on DEV only (never peeks at test)."""
    eligible = [c for c in candidates if c["coverage"] >= min_cov and c["far"] <= target_far]
    if eligible:
        return max(eligible, key=lambda c: (c["selective_accuracy"], -c["far"], c["recall"]))
    cov_ok = [c for c in candidates if c["coverage"] >= min_cov]
    if cov_ok:
        return max(
            cov_ok,
            key=lambda c: (c["selective_accuracy"] - max(0.0, c["far"] - target_far), -c["far"], c["recall"]),
        )
    return max(candidates, key=lambda c: (c["coverage"], c["selective_accuracy"], -c["far"]))


def calibrate_baselines_on_dev(
    dev_claims: list[ClaimRecord],
    dev_gt: list[Verdict],
    polymorph_index: dict[str, list[PolymorphRecord]],
    samples_by_claim: dict[str, list[str]],
    cfg: dict[str, Any],
    run_pytorch_nli: bool,
    precomputed_out: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Select and freeze B3-B5 thresholds using DEV claims only."""
    cal_cfg = cfg.get("calibration", {})
    llm_cfg = cfg.get("llm", {})
    target_far = float(cal_cfg.get("target_far", 0.10))
    min_cov = float(cal_cfg.get("min_dev_coverage", 0.30))
    emb_model = str(llm_cfg.get("embedding_model", "all-MiniLM-L6-v2"))
    nli_model = str(llm_cfg.get("nli_model", "cross-encoder/nli-deberta-v3-base"))

    # Precompute expensive PyTorch scores once on DEV.
    dev_samp_base = evaluate_sampling_baselines(
        claims=dev_claims,
        samples_by_claim=samples_by_claim,
        run_pytorch_nli=run_pytorch_nli,
    )
    pre_nli_samples = dev_samp_base["nli_scores"]
    _, dev_b4_scores = evaluate_b4_retrieval_semantic(
        claims=dev_claims,
        polymorph_index=polymorph_index,
        use_pytorch=run_pytorch_nli,
        embedding_model_name=emb_model,
    )
    dev_nli_db = score_b5_nli_against_db(
        claims=dev_claims,
        polymorph_index=polymorph_index,
        b4_scores=dev_b4_scores,
        use_pytorch=run_pytorch_nli,
        nli_model_name=nli_model,
    )
    if precomputed_out is not None:
        precomputed_out["nli_samples"] = pre_nli_samples
        precomputed_out["b4_scores"] = dev_b4_scores
        precomputed_out["nli_db"] = dev_nli_db

    # 1. B3 numeric SC grid.
    b3_sweep: list[dict[str, Any]] = []
    for tol in (0.15, 0.25, 0.40):
        for low_th, high_th in ((0.20, 0.60), (0.25, 0.75), (0.40, 0.80)):
            out = evaluate_sampling_baselines(
                claims=dev_claims,
                samples_by_claim=samples_by_claim,
                numeric_tol=tol,
                sc_agree_high=high_th,
                sc_agree_low=low_th,
                run_pytorch_nli=False,
                precomputed_nli_scores={},
            )
            preds = [out["numeric_self_consistency"][c.claim_id].verdict for c in dev_claims]
            m = compute_verification_metrics(preds, dev_gt)
            b3_sweep.append({"numeric_tol": tol, "sc_agree_low": low_th, "sc_agree_high": high_th, **m})
    b3_best = _pick_dev_baseline_params(b3_sweep, target_far, min_cov)

    # 2. B3 SelfCheck-NLI grid (when PyTorch enabled).
    b3_nli_sweep: list[dict[str, Any]] = []
    b3_nli_best: dict[str, Any] = {"nli_abstain_low": 0.35, "nli_contradiction_thresh": 0.60}
    if run_pytorch_nli and pre_nli_samples:
        for low_th in (0.15, 0.25, 0.35):
            for high_th in (0.45, 0.60, 0.75):
                out = evaluate_sampling_baselines(
                    claims=dev_claims,
                    samples_by_claim=samples_by_claim,
                    nli_abstain_low=low_th,
                    nli_contradiction_thresh=high_th,
                    run_pytorch_nli=True,
                    precomputed_nli_scores=pre_nli_samples,
                )
                preds = [out["selfcheck_nli"][c.claim_id].verdict for c in dev_claims]
                m = compute_verification_metrics(preds, dev_gt)
                b3_nli_sweep.append({"nli_abstain_low": low_th, "nli_contradiction_thresh": high_th, **m})
        b3_nli_best = _pick_dev_baseline_params(b3_nli_sweep, target_far, min_cov)

    # 3. B4 Retrieval Semantic grid (canonical + DEV empirical quantiles).
    nz_sims = sorted(v for v in dev_b4_scores.values() if v > 0.0)
    b4_pairs: list[tuple[float, float, str]] = [
        (0.35, 0.55, "fixed"),
        (0.40, 0.65, "fixed"),
        (0.45, 0.70, "fixed"),
        (0.45, 0.75, "default"),
        (0.50, 0.75, "fixed"),
        (0.55, 0.80, "fixed"),
    ]
    if nz_sims:
        for q_lo, q_hi in ((0.25, 0.75), (0.33, 0.67), (0.40, 0.70), (0.30, 0.80)):
            s_lo = round(float(np.quantile(nz_sims, q_lo)), 4)
            s_hi = round(float(np.quantile(nz_sims, q_hi)), 4)
            if s_hi > s_lo:
                b4_pairs.append((s_lo, s_hi, f"dev_q{int(q_lo*100)}_q{int(q_hi*100)}"))
    b4_sweep: list[dict[str, Any]] = []
    seen_b4: set[tuple[float, float]] = set()
    for s_lo, s_hi, src in b4_pairs:
        if (s_lo, s_hi) in seen_b4:
            continue
        seen_b4.add((s_lo, s_hi))
        res_map, _ = evaluate_b4_retrieval_semantic(
            claims=dev_claims,
            polymorph_index=polymorph_index,
            sim_high=s_hi,
            sim_low=s_lo,
            use_pytorch=False,
            precomputed_scores=dev_b4_scores,
        )
        preds = [res_map[c.claim_id].verdict for c in dev_claims]
        m = compute_verification_metrics(preds, dev_gt)
        b4_sweep.append({"sim_low": s_lo, "sim_high": s_hi, "grid_source": src, **m})
    b4_best = _pick_dev_baseline_params(b4_sweep, target_far, min_cov)

    # 4. B5 HalluMat-style grid.
    b5_sweep: list[dict[str, Any]] = []
    for c_hi in (0.45, 0.55, 0.65):
        for s_lo in (0.30, 0.40, 0.45):
            for s_hi in (0.55, 0.65, 0.75):
                if s_hi <= s_lo:
                    continue
                res_map = evaluate_b5_hallumat_style(
                    claims=dev_claims,
                    polymorph_index=polymorph_index,
                    samples_by_claim=samples_by_claim,
                    b4_scores=dev_b4_scores,
                    numeric_tol=float(b3_best["numeric_tol"]),
                    contra_high=c_hi,
                    sup_low=s_lo,
                    sup_high=s_hi,
                    use_pytorch=False,
                    precomputed_nli_db=dev_nli_db,
                )
                preds = [res_map[c.claim_id].verdict for c in dev_claims]
                m = compute_verification_metrics(preds, dev_gt)
                b5_sweep.append({"contra_high": c_hi, "sup_low": s_lo, "sup_high": s_hi, **m})
    b5_best = _pick_dev_baseline_params(b5_sweep, target_far, min_cov)

    return {
        "selection_rule": "dev_only: max selective_accuracy with coverage >= min_dev_coverage and far <= target_far (fallback penalizing far excess); zero test data inspected.",
        "b3_numeric_sc": {
            "chosen": {k: b3_best[k] for k in ("numeric_tol", "sc_agree_low", "sc_agree_high")},
            "dev_metrics": b3_best,
            "sweep": b3_sweep,
        },
        "b3_selfcheck_nli": {
            "chosen": {k: b3_nli_best[k] for k in ("nli_abstain_low", "nli_contradiction_thresh")},
            "dev_metrics": b3_nli_best if b3_nli_sweep else None,
            "sweep": b3_nli_sweep,
        },
        "b4_retrieval_semantic": {
            "chosen": {k: b4_best[k] for k in ("sim_low", "sim_high", "grid_source")},
            "dev_score_stats": {
                "n": len(nz_sims),
                "min": float(min(nz_sims)) if nz_sims else 0.0,
                "median": float(np.median(nz_sims)) if nz_sims else 0.0,
                "p95": float(np.quantile(nz_sims, 0.95)) if nz_sims else 0.0,
                "max": float(max(nz_sims)) if nz_sims else 0.0,
            },
            "dev_metrics": b4_best,
            "sweep": b4_sweep,
        },
        "b5_hallumat_style": {
            "chosen": {k: b5_best[k] for k in ("contra_high", "sup_low", "sup_high")},
            "dev_metrics": b5_best,
            "sweep": b5_sweep,
        },
    }


def _label_ground_truth(
    claims: list[ClaimRecord],
    expt_values: list[float],
    expt_tol_fe: float,
    expt_tol_bg: float,
) -> list[Verdict]:
    gt: list[Verdict] = []
    for claim, expt_val in zip(claims, expt_values):
        assert claim.norm_value_ev is not None
        tol = expt_tol_fe if claim.property == "formation_energy" else expt_tol_bg
        gt.append("Supported" if abs(claim.norm_value_ev - expt_val) <= tol else "Contradicted")
    return gt


def _stratified_sample_split(
    df: pd.DataFrame,
    max_items: Optional[int],
    seed: int,
) -> pd.DataFrame:
    """Deterministically sample equal formation_energy and band_gap counts up to max_items."""
    if max_items is None or max_items >= len(df):
        return df.reset_index(drop=True)
    if "property" not in df.columns:
        return df.sample(n=max_items, random_state=seed).reset_index(drop=True)

    fe_df = df[df["property"] == "formation_energy"].sample(frac=1.0, random_state=seed)
    bg_df = df[df["property"] == "band_gap"].sample(frac=1.0, random_state=seed)
    other_df = df[~df["property"].isin(["formation_energy", "band_gap"])].sample(frac=1.0, random_state=seed)

    n_fe_target = max_items // 2
    n_bg_target = max_items - n_fe_target
    n_fe = min(len(fe_df), n_fe_target)
    n_bg = min(len(bg_df), n_bg_target)

    rem = max_items - (n_fe + n_bg)
    if rem > 0 and len(fe_df) > n_fe:
        add_fe = min(rem, len(fe_df) - n_fe)
        n_fe += add_fe
        rem -= add_fe
    if rem > 0 and len(bg_df) > n_bg:
        add_bg = min(rem, len(bg_df) - n_bg)
        n_bg += add_bg
        rem -= add_bg

    parts = [fe_df.iloc[:n_fe], bg_df.iloc[:n_bg]]
    if rem > 0 and not other_df.empty:
        parts.append(other_df.iloc[:rem])
    return pd.concat(parts, ignore_index=True)


def run_llm_evaluation(
    split_path: str | Path = "data/test_expt.parquet",
    dev_path: str | Path = "data/dev_expt.parquet",
    aligned_path: str | Path = "data/aligned_polymorphs.parquet",
    envelopes_path: str | Path = "outputs/calibrated_envelopes.json",
    frozen_params_path: Optional[str | Path] = "outputs/frozen_params.json",
    config_path: str | Path = "configs/default.yaml",
    checkpoint_path: str | Path = "outputs/checkpoints/llm_eval_responses.jsonl",
    outputs_dir: str | Path = "outputs",
    metrics_csv_path: Optional[str | Path] = None,
    metrics_by_model_csv_path: Optional[str | Path] = None,
    sensitivity_csv_path: Optional[str | Path] = None,
    slices_csv_path: Optional[str | Path] = None,
    curves_csv_path: Optional[str | Path] = None,
    evidence_jsonl_path: Optional[str | Path] = None,
    expt_val_csv_path: Optional[str | Path] = None,
    oracle_json_path: Optional[str | Path] = None,
    claims_csv_path: Optional[str | Path] = None,
    audit_csv_path: Optional[str | Path] = None,
    reason_counts_json_path: Optional[str | Path] = None,
    models: Optional[Sequence[str]] = None,
    max_items: Optional[int] = None,
    expt_tol_fe: float = 0.15,
    expt_tol_bg: float = 0.25,
    tol_multipliers: Sequence[float] = (0.5, 1.0, 2.0),
    n_boot: int = 1000,
    num_samples: int = 4,
    run_pytorch_nli: bool = True,
    calibrate_dev_decision: bool = False,
    retrieval_date: Optional[str] = None,
    client: Optional[Any] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run multi-model NIM evaluation with dev calibration freeze, B1-B5, A1-A5, slices, and evidence JSONL."""
    out_dir = Path(outputs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics_csv_path = Path(metrics_csv_path) if metrics_csv_path else out_dir / "llm_eval_metrics.csv"
    metrics_by_model_csv_path = (
        Path(metrics_by_model_csv_path) if metrics_by_model_csv_path else out_dir / "llm_eval_metrics_by_model.csv"
    )
    sensitivity_csv_path = Path(sensitivity_csv_path) if sensitivity_csv_path else out_dir / "llm_eval_sensitivity.csv"
    slices_csv_path = Path(slices_csv_path) if slices_csv_path else out_dir / "llm_eval_slices.csv"
    curves_csv_path = Path(curves_csv_path) if curves_csv_path else out_dir / "risk_coverage_curves.csv"
    evidence_jsonl_path = Path(evidence_jsonl_path) if evidence_jsonl_path else out_dir / "evidence_report.jsonl"
    expt_val_csv_path = Path(expt_val_csv_path) if expt_val_csv_path else out_dir / "experimental_validation.csv"
    oracle_json_path = Path(oracle_json_path) if oracle_json_path else out_dir / "llm_eval_oracle_footnote.json"
    claims_csv_path = Path(claims_csv_path) if claims_csv_path else out_dir / "llm_eval_claims.csv"
    audit_csv_path = Path(audit_csv_path) if audit_csv_path else out_dir / "natural_llm_audit_100.csv"
    reason_counts_json_path = (
        Path(reason_counts_json_path) if reason_counts_json_path else out_dir / "reason_code_counts.json"
    )

    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    split_df = pd.read_parquet(split_path)
    is_dev_split = Path(split_path).resolve() == Path(dev_path).resolve()

    dev_p = Path(dev_path)
    if dev_p.exists() and not is_dev_split:
        dev_df = pd.read_parquet(dev_p)
        overlap = set(dev_df["chemsys"].astype(str)) & set(split_df["chemsys"].astype(str))
        if overlap:
            raise AssertionError(
                f"Zero-leakage violation: {len(overlap)} chemsys overlap between dev and test splits."
            )

    # Fail fast before making any NIM API calls if frozen_params.json is missing on a non-dev split.
    frozen: dict[str, Any] = {}
    decision_multiplier = 1.0
    if not calibrate_dev_decision and not is_dev_split:
        if frozen_params_path is None or not Path(frozen_params_path).exists():
            raise FileNotFoundError(
                f"Missing frozen parameters file {frozen_params_path} for non-dev split '{split_path}'. "
                "Run dev decision calibration (--calibrate-dev-decision on dev_expt.parquet) first."
            )
        frozen = load_frozen_params(frozen_params_path)
        decision_multiplier = float(frozen["chosen_multiplier"])
    elif not calibrate_dev_decision and frozen_params_path is not None and Path(frozen_params_path).exists():
        frozen = load_frozen_params(frozen_params_path)
        decision_multiplier = float(frozen.get("chosen_multiplier", 1.0))

    split_df = _stratified_sample_split(split_df, max_items=max_items, seed=int(cfg.get("seed", 42)))

    llm_cfg = cfg.get("llm", {})
    model_list = list(models) if models is not None else list(llm_cfg.get("models") or [llm_cfg.get("model", NIM_MODEL)])

    items: list[dict[str, Any]] = []
    for model_name in model_list:
        slug = _model_slug(model_name)
        for idx, row in split_df.reset_index(drop=True).iterrows():
            items.append(
                {
                    "item_id": f"{slug}__{Path(split_path).stem}_{idx}",
                    "model": model_name,
                    "original_formula": str(row["original_formula"]),
                    "reduced_formula": str(row["reduced_formula"]),
                    "chemsys": str(row["chemsys"]),
                    "property": str(row["property"]),
                    "expt_value_ev": float(row["expt_value_ev"]),
                }
            )

    raw_responses = _query_greedy_and_samples(
        items=items,
        checkpoint_path=Path(checkpoint_path),
        num_samples=num_samples,
        max_workers=int(llm_cfg.get("max_workers", 8)),
        max_rpm=int(llm_cfg.get("max_rpm", MAX_RPM)),
        sample_temperature=float(llm_cfg.get("temperature", 0.7)),
        client=client,
    )

    polymorph_index: dict[str, list[PolymorphRecord]] = load_polymorph_index(aligned_path)
    envelopes = load_calibrated_envelopes(envelopes_path)

    eval_claims: list[ClaimRecord] = []
    eval_expt_vals: list[float] = []
    eval_chemsys: list[str] = []
    eval_models: list[str] = []
    samples_by_claim: dict[str, list[str]] = {}
    eval_rows: list[dict[str, Any]] = []

    n_extraction_failed = 0
    n_formula_mismatch = 0
    formula_mismatch_examples: list[dict[str, Any]] = []
    n_ambiguous_unit = 0
    for item in items:
        rec = raw_responses[str(item["item_id"])]
        claim, err_reason, err_formula = _diagnose_extraction(rec["greedy_reply"], item)
        if claim is None:
            n_extraction_failed += 1
            if err_reason == "formula_mismatch":
                n_formula_mismatch += 1
                formula_mismatch_examples.append(
                    {
                        "item_id": item["item_id"],
                        "model": item["model"],
                        "expected_formula": item["reduced_formula"],
                        "extracted_formula": err_formula,
                        "property": item["property"],
                        "greedy_reply": str(rec["greedy_reply"])[:240],
                    }
                )
            eval_rows.append(
                {
                    "item_id": item["item_id"],
                    "model": item["model"],
                    "original_formula": item["original_formula"],
                    "reduced_formula": item["reduced_formula"],
                    "chemsys": item["chemsys"],
                    "prompt_chemsys": item["chemsys"],
                    "property": item["property"],
                    "expt_value_ev": item["expt_value_ev"],
                    "greedy_reply": rec["greedy_reply"],
                    "extracted_ok": False,
                    "extraction_error_reason": err_reason,
                    "extracted_formula": err_formula,
                    "ambiguous_unit": False,
                    "norm_value_ev": None,
                    "ground_truth_verdict": None,
                }
            )
            continue

        if claim.norm_value_ev is None:
            n_ambiguous_unit += 1
            eval_rows.append(
                {
                    "item_id": item["item_id"],
                    "model": item["model"],
                    "claim_id": claim.claim_id,
                    "original_formula": claim.original_formula,
                    "reduced_formula": claim.reduced_formula,
                    "chemsys": claim.chemsys,
                    "prompt_chemsys": item["chemsys"],
                    "property": claim.property,
                    "expt_value_ev": item["expt_value_ev"],
                    "greedy_reply": rec["greedy_reply"],
                    "extracted_ok": True,
                    "extraction_error_reason": None,
                    "extracted_formula": claim.reduced_formula,
                    "ambiguous_unit": True,
                    "raw_value": claim.raw_value,
                    "raw_unit": claim.raw_unit,
                    "unit_basis": claim.unit_basis,
                    "norm_value_ev": None,
                    "ground_truth_verdict": None,
                }
            )
            continue

        eval_claims.append(claim)
        eval_expt_vals.append(float(item["expt_value_ev"]))
        eval_chemsys.append(str(item["chemsys"]))
        eval_models.append(str(item["model"]))
        samples_by_claim[claim.claim_id] = list(rec["samples"])
        eval_rows.append(
            {
                "item_id": item["item_id"],
                "model": item["model"],
                "claim_id": claim.claim_id,
                "original_formula": claim.original_formula,
                "reduced_formula": claim.reduced_formula,
                "chemsys": claim.chemsys,
                "prompt_chemsys": item["chemsys"],
                "property": claim.property,
                "expt_value_ev": item["expt_value_ev"],
                "greedy_reply": rec["greedy_reply"],
                "extracted_ok": True,
                "extraction_error_reason": None,
                "extracted_formula": claim.reduced_formula,
                "ambiguous_unit": False,
                "raw_value": claim.raw_value,
                "raw_unit": claim.raw_unit,
                "unit_basis": claim.unit_basis,
                "norm_value_ev": claim.norm_value_ev,
                "ground_truth_verdict": None,
            }
        )

    gt_primary = _label_ground_truth(eval_claims, eval_expt_vals, expt_tol_fe, expt_tol_bg)

    # Dev decision calibration (Step 6): tune ProvMat multiplier + B3-B5 thresholds on dev ONLY.
    baselines_frozen: dict[str, Any] = dict(frozen.get("baselines_frozen", {})) if frozen else {}
    if calibrate_dev_decision:
        if not is_dev_split:
            raise RuntimeError("Dev decision calibration MUST only be run on the dev split (split_path == dev_path).")
        cal_cfg = cfg.get("calibration", {})
        frozen = calibrate_dev_decision_multiplier(
            dev_claims=eval_claims,
            dev_gt=gt_primary,
            verify_fn=lambda c, m: verify_claim(c, polymorph_index, envelopes=envelopes, config=cfg, decision_multiplier=m).verdict,
            data_dir=Path(split_path).parent,
            outputs_dir=out_dir,
            candidate_multipliers=cal_cfg.get("decision_multipliers", [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]),
            target_far=float(cal_cfg.get("target_far", 0.10)),
            min_dev_coverage=float(cal_cfg.get("min_dev_coverage", 0.30)),
            envelopes=envelopes,
            seed=int(cfg.get("seed", 42)),
        )
        decision_multiplier = float(frozen["chosen_multiplier"])
        dev_precomputed: dict[str, Any] = {}
        baselines_frozen = calibrate_baselines_on_dev(
            dev_claims=eval_claims,
            dev_gt=gt_primary,
            polymorph_index=polymorph_index,
            samples_by_claim=samples_by_claim,
            cfg=cfg,
            run_pytorch_nli=run_pytorch_nli,
            precomputed_out=dev_precomputed,
        )
        frozen["baselines_frozen"] = baselines_frozen
        frozen_save_target = Path(frozen_params_path) if frozen_params_path else (out_dir / "frozen_params.json")
        (out_dir / "frozen_params.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")
        if frozen_save_target.resolve() != (out_dir / "frozen_params.json").resolve():
            frozen_save_target.parent.mkdir(parents=True, exist_ok=True)
            frozen_save_target.write_text(json.dumps(frozen, indent=2), encoding="utf-8")
    else:
        dev_precomputed = {}

    # Baselines B3, B4, B5 on exact same extracted claim set using dev-frozen thresholds if available.
    b3_ch = baselines_frozen.get("b3_numeric_sc", {}).get("chosen", {})
    b3_nli_ch = baselines_frozen.get("b3_selfcheck_nli", {}).get("chosen", {})
    b4_ch = baselines_frozen.get("b4_retrieval_semantic", {}).get("chosen", {})
    b5_ch = baselines_frozen.get("b5_hallumat_style", {}).get("chosen", {})
    base_cfg = cfg.get("baselines", {})

    sampling_res = evaluate_sampling_baselines(
        claims=eval_claims,
        samples_by_claim=samples_by_claim,
        numeric_tol=float(b3_ch.get("numeric_tol", 0.25)),
        sc_agree_high=float(b3_ch.get("sc_agree_high", 0.60)),
        sc_agree_low=float(b3_ch.get("sc_agree_low", 0.20)),
        nli_contradiction_thresh=float(b3_nli_ch.get("nli_contradiction_thresh", 0.60)),
        nli_abstain_low=float(b3_nli_ch.get("nli_abstain_low", 0.35)),
        run_pytorch_nli=run_pytorch_nli,
        precomputed_nli_scores=dev_precomputed.get("nli_samples"),
        embedding_model_name=str(llm_cfg.get("embedding_model", "all-MiniLM-L6-v2")),
        nli_model_name=str(llm_cfg.get("nli_model", "cross-encoder/nli-deberta-v3-base")),
    )
    b4_sim_high = float(b4_ch.get("sim_high", base_cfg.get("retrieval_sim_high", 0.75)))
    b4_sim_low = float(b4_ch.get("sim_low", base_cfg.get("retrieval_sim_low", 0.45)))
    b4_res, b4_scores = evaluate_b4_retrieval_semantic(
        claims=eval_claims,
        polymorph_index=polymorph_index,
        sim_high=b4_sim_high,
        sim_low=b4_sim_low,
        use_pytorch=run_pytorch_nli,
        embedding_model_name=str(llm_cfg.get("embedding_model", "all-MiniLM-L6-v2")),
        precomputed_scores=dev_precomputed.get("b4_scores"),
    )
    b5_res = evaluate_b5_hallumat_style(
        claims=eval_claims,
        polymorph_index=polymorph_index,
        samples_by_claim=samples_by_claim,
        b4_scores=b4_scores,
        numeric_tol=float(b3_ch.get("numeric_tol", 0.25)),
        contra_high=float(b5_ch.get("contra_high", 0.65)),
        sup_low=float(b5_ch.get("sup_low", 0.35)),
        sup_high=float(b5_ch.get("sup_high", 0.65)),
        use_pytorch=run_pytorch_nli,
        nli_model_name=str(llm_cfg.get("nli_model", "cross-encoder/nli-deberta-v3-base")),
        precomputed_nli_db=dev_precomputed.get("nli_db"),
    )

    nz_b4 = [float(v) for v in b4_scores.values() if v > 0.0]
    b4_diag = {
        "use_pytorch_embeddings": bool(run_pytorch_nli),
        "embedding_model": str(llm_cfg.get("embedding_model", "all-MiniLM-L6-v2")) if run_pytorch_nli else "lexical_cosine",
        "default_thresholds": {"sim_low": 0.45, "sim_high": 0.75},
        "active_frozen_thresholds": {"sim_low": b4_sim_low, "sim_high": b4_sim_high},
        "n_claims_with_db_text": len(nz_b4),
        "score_stats": {
            "min": float(min(nz_b4)) if nz_b4 else 0.0,
            "median": float(np.median(nz_b4)) if nz_b4 else 0.0,
            "p95": float(np.quantile(nz_b4, 0.95)) if nz_b4 else 0.0,
            "max": float(max(nz_b4)) if nz_b4 else 0.0,
        },
        "count_ge_default_0_75": int(sum(1 for v in nz_b4 if v >= 0.75)),
        "count_ge_active_high": int(sum(1 for v in nz_b4 if v >= b4_sim_high)),
        "count_le_active_low": int(sum(1 for v in nz_b4 if v <= b4_sim_low)),
        "active_verdict_counts": dict(Counter(r.verdict for r in b4_res.values())),
        "why_default_never_supported": (
            "In lexical mode (max=0.5013) schema tokens ('Materials Project', 'space group', 'OptB88vdW') depress cosine below 0.75; "
            "even under MiniLM embeddings, short numeric claims vs multi-field DB prose calibrate differently, motivating dev-quantile thresholds."
        ),
    }
    (out_dir / "b4_diagnostic.json").write_text(json.dumps(b4_diag, indent=2), encoding="utf-8")

    ext_diag = {
        "n_items_queried": len(items),
        "n_extracted_valid_unit": len(eval_claims),
        "n_extraction_failed": n_extraction_failed,
        "n_formula_mismatch": n_formula_mismatch,
        "n_other_extraction_failed": n_extraction_failed - n_formula_mismatch,
        "n_ambiguous_unit": n_ambiguous_unit,
        "formula_mismatch_items": formula_mismatch_examples,
    }
    (out_dir / "extraction_diagnostic.json").write_text(json.dumps(ext_diag, indent=2), encoding="utf-8")

    (out_dir / "baseline_notes.json").write_text(
        json.dumps({"hallumat_differences": HALLUMAT_DIFFERENCES, "used_pytorch_nli": run_pytorch_nli}, indent=2),
        encoding="utf-8",
    )

    method_names = [
        "provmat_verify",
        "b1_mp_only",
        "b1_jarvis_only",
        "b2_naive_multidb",
        "b3_numeric_sc",
    ]
    if run_pytorch_nli:
        method_names.append("b3_selfcheck_nli")
    method_names.extend([
        "b4_retrieval_semantic",
        "b5_hallumat_style",
        "a1_metadata_gate_only",
        "a1b_functional_guard",
        "a2_phase_agnostic",
        "a2b_phase_agnostic_no_hull",
        "a3_fixed_tol",
        "a4_binary_forced",
        "a5_one_db_mp",
    ])
    method_labels = {
        "provmat_verify": "ProvMat-Verify",
        "b1_mp_only": "B1: MP-only",
        "b1_jarvis_only": "B1: JARVIS-only",
        "b2_naive_multidb": "B2: Naive Multi-DB",
        "b3_numeric_sc": "B3: Numeric SC",
        "b3_selfcheck_nli": "B3: SelfCheck-NLI",
        "b4_retrieval_semantic": "B4: Retrieval Sim.",
        "b5_hallumat_style": "B5: HalluMat-style",
        "a1_metadata_gate_only": "A1: Metadata-gate only",
        "a1b_functional_guard": "Functional-guard ablation",
        "a2_phase_agnostic": "A2: Phase-agnostic (with hull)",
        "a2b_phase_agnostic_no_hull": "A2b: Phase-agnostic (no hull)",
        "a3_fixed_tol": "A3: Fixed Tol.",
        "a4_binary_forced": "A4: Binary Forced",
        "a5_one_db_mp": "A5: Single-DB (MP)",
    }

    resolved_retrieval_date = retrieval_date
    if resolved_retrieval_date is None:
        db_ver_file = Path(aligned_path).parent / "db_versions.json"
        if db_ver_file.exists():
            db_meta = json.loads(db_ver_file.read_text(encoding="utf-8"))
            if db_meta.get("created_utc"):
                resolved_retrieval_date = str(db_meta["created_utc"])

    results_by_method: dict[str, list[VerificationResult]] = {m: [] for m in method_names}
    oracle_preds: list[Verdict] = []
    evidence_records: list[dict[str, Any]] = []
    expt_val_rows: list[dict[str, Any]] = []

    eval_row_indices = [
        i for i, r in enumerate(eval_rows) if r["extracted_ok"] and not r["ambiguous_unit"]
    ]
    tol_label_map: dict[str, str] = {}
    model_map: dict[str, str] = {}

    for row_idx, claim, expt_val, gt, model_name in zip(
        eval_row_indices, eval_claims, eval_expt_vals, gt_primary, eval_models
    ):
        eval_rows[row_idx]["ground_truth_verdict"] = gt
        tol_label_map[claim.claim_id] = gt
        model_map[claim.claim_id] = model_name

        pm_res = verify_claim(
            claim, polymorph_index, envelopes=envelopes, config=cfg, decision_multiplier=decision_multiplier
        )
        res_map: dict[str, VerificationResult] = {
            "provmat_verify": pm_res,
            "b1_mp_only": verify_mp_pbe_fixed(claim, polymorph_index),
            "b1_jarvis_only": verify_jarvis_only(claim, polymorph_index),
            "b2_naive_multidb": verify_naive_multidb(claim, polymorph_index),
            "b3_numeric_sc": sampling_res["numeric_self_consistency"][claim.claim_id],
            "b4_retrieval_semantic": b4_res[claim.claim_id],
            "b5_hallumat_style": b5_res[claim.claim_id],
            "a1_metadata_gate_only": verify_ablation_no_provenance(
                claim, polymorph_index, envelopes=envelopes, config=cfg, decision_multiplier=decision_multiplier
            ),
            "a1b_functional_guard": verify_ablation_functional_guard(
                claim, polymorph_index, envelopes=envelopes, config=cfg, decision_multiplier=decision_multiplier
            ),
            "a2_phase_agnostic": verify_multidb_phase_agnostic(
                claim, polymorph_index, envelopes=envelopes, config=cfg, decision_multiplier=decision_multiplier, enforce_tau_hull=True
            ),
            "a2b_phase_agnostic_no_hull": verify_multidb_phase_agnostic(
                claim, polymorph_index, envelopes=envelopes, config=cfg, decision_multiplier=decision_multiplier, enforce_tau_hull=False
            ),
            "a3_fixed_tol": verify_multidb_fixed_tol(claim, polymorph_index, config=cfg),
            "a4_binary_forced": verify_ablation_binary_forced(
                claim, polymorph_index, envelopes=envelopes, config=cfg, decision_multiplier=decision_multiplier
            ),
            "a5_one_db_mp": verify_ablation_one_db(
                claim, polymorph_index, db="mp", envelopes=envelopes, config=cfg, decision_multiplier=decision_multiplier
            ),
        }
        if run_pytorch_nli:
            res_map["b3_selfcheck_nli"] = sampling_res["selfcheck_nli"][claim.claim_id]

        for m_name, vres in res_map.items():
            results_by_method[m_name].append(vres)
            eval_rows[row_idx][f"verdict_{m_name}"] = vres.verdict

        eval_rows[row_idx]["evidence_strength"] = pm_res.evidence_strength
        eval_rows[row_idx]["reason_code"] = pm_res.reason_code

        evidence_records.append(
            build_evidence_record(
                claim=claim,
                result=pm_res,
                polymorph_index=polymorph_index,
                envelopes=envelopes,
                model_name=model_name,
                retrieval_date=resolved_retrieval_date,
            )
        )

        # Experimental validation row kept strictly separate from DB agreement.
        expt_abs_err = abs(float(claim.norm_value_ev) - expt_val)
        expt_val_rows.append(
            {
                "claim_id": claim.claim_id,
                "model": model_name,
                "reduced_formula": claim.reduced_formula,
                "chemsys": claim.chemsys,
                "property": claim.property,
                "llm_value_ev": claim.norm_value_ev,
                "expt_value_ev": expt_val,
                "expt_abs_error": expt_abs_err,
                "expt_tolerance_label": gt,
                "provmat_db_verdict": pm_res.verdict,
                "evidence_strength": pm_res.evidence_strength,
            }
        )

        expt_tol_ev = expt_tol_fe if claim.property == "formation_energy" else expt_tol_bg
        oracle_preds.append(
            accept_either_frame_oracle(
                claim,
                expt_val,
                polymorph_index,
                expt_tol_ev=expt_tol_ev,
                envelopes=envelopes,
                config=cfg,
            ).verdict
        )

    write_evidence_report(evidence_records, evidence_jsonl_path)
    pd.DataFrame(expt_val_rows).to_csv(expt_val_csv_path, index=False)
    export_manual_audit_sheet(
        eval_claims,
        output_csv=audit_csv_path,
        limit=100,
        tolerance_labels=tol_label_map,
        models_by_claim=model_map,
    )

    # Error slices for ProvMat-Verify.
    calib_chemsys: Optional[set[str]] = None
    data_dir_guess = Path(split_path).parent
    if (data_dir_guess / "dev_expt.parquet").exists():
        calib_chemsys = set(pd.read_parquet(data_dir_guess / "dev_expt.parquet")["chemsys"].astype(str))
    slices_df = evaluate_error_slices(
        claims=eval_claims,
        results=results_by_method["provmat_verify"],
        ground_truth=gt_primary,
        polymorph_index=polymorph_index,
        calib_chemsys=calib_chemsys,
        n_boot=min(n_boot, 500),
        seed=int(cfg.get("bootstrap_seed", 42)),
    )
    slices_df.to_csv(slices_csv_path, index=False)

    n_extracted = len(eval_claims) + n_ambiguous_unit
    n_evaluated = len(eval_claims)
    boot_seed = int(cfg.get("bootstrap_seed", 42))

    sensitivity_rows: list[dict[str, Any]] = []
    curve_rows: list[dict[str, Any]] = []
    oracle_footnote: dict[str, Any] = {}

    for mult in tol_multipliers:
        gt_mult = _label_ground_truth(
            eval_claims,
            eval_expt_vals,
            expt_tol_fe * float(mult),
            expt_tol_bg * float(mult),
        )
        for method_name in method_names:
            vres_list = results_by_method[method_name]
            preds = [r.verdict for r in vres_list]
            m = compute_verification_metrics(preds, gt_mult)
            cis = bootstrap_metrics_by_chemsys(preds, gt_mult, eval_chemsys, n_boot=n_boot, seed=boot_seed)
            aurc, curve = compute_method_aurc(eval_claims, vres_list, gt_mult)
            if float(mult) == 1.0:
                for pt in curve:
                    curve_rows.append({"method": method_name, **pt})
            sensitivity_rows.append(
                {
                    "label_tol_multiplier": float(mult),
                    "decision_multiplier": float(decision_multiplier),
                    "expt_tol_fe": expt_tol_fe * float(mult),
                    "expt_tol_bg": expt_tol_bg * float(mult),
                    "method": method_name,
                    "method_label": method_labels.get(method_name, method_name),
                    "n_items_queried": len(items),
                    "n_extracted": n_extracted,
                    "n_extraction_failed": n_extraction_failed,
                    "n_ambiguous_unit": n_ambiguous_unit,
                    "n_evaluated": n_evaluated,
                    "extraction_rate": (n_extracted / len(items)) if items else 0.0,
                    "aurc": float(aurc),
                    **m,
                    **cis,
                }
            )
        if float(mult) == 1.0:
            oracle_footnote = {
                "note": "Diagnostic upper bound using held-out experimental labels; not an inference-time method.",
                "label_tol_multiplier": 1.0,
                **compute_verification_metrics(oracle_preds, gt_mult),
                **bootstrap_metrics_by_chemsys(oracle_preds, gt_mult, eval_chemsys, n_boot=n_boot, seed=boot_seed),
            }

    sensitivity_df = pd.DataFrame(sensitivity_rows)
    if 1.0 in [float(x) for x in tol_multipliers]:
        metrics_df = sensitivity_df[sensitivity_df["label_tol_multiplier"] == 1.0].reset_index(drop=True)
    else:
        metrics_df = sensitivity_df.copy()
    claims_df = pd.DataFrame(eval_rows)

    metrics_df.to_csv(metrics_csv_path, index=False)
    sensitivity_df.to_csv(sensitivity_csv_path, index=False)
    pd.DataFrame(curve_rows).to_csv(curves_csv_path, index=False)
    claims_df.to_csv(claims_csv_path, index=False)
    Path(oracle_json_path).write_text(json.dumps(oracle_footnote, indent=2), encoding="utf-8")

    # Per-model metrics table.
    by_model_rows: list[dict[str, Any]] = []
    for model_name in model_list:
        m_idxs = [i for i, mdl in enumerate(eval_models) if mdl == model_name]
        if not m_idxs:
            continue
        m_claims = [eval_claims[i] for i in m_idxs]
        m_gt = [gt_primary[i] for i in m_idxs]
        m_sys = [eval_chemsys[i] for i in m_idxs]
        for method_name in method_names:
            m_vres = [results_by_method[method_name][i] for i in m_idxs]
            m_preds = [r.verdict for r in m_vres]
            m_stats = compute_verification_metrics(m_preds, m_gt)
            m_cis = bootstrap_metrics_by_chemsys(m_preds, m_gt, m_sys, n_boot=n_boot, seed=boot_seed)
            m_aurc, _ = compute_method_aurc(m_claims, m_vres, m_gt)
            by_model_rows.append(
                {
                    "model": model_name,
                    "method": method_name,
                    "n_evaluated": len(m_idxs),
                    "aurc": float(m_aurc),
                    **m_stats,
                    **m_cis,
                }
            )
    pd.DataFrame(by_model_rows).to_csv(metrics_by_model_csv_path, index=False)

    matched_cov_df = compute_matched_coverage_metrics(
        claims=eval_claims,
        results_by_method=results_by_method,
        ground_truth=gt_primary,
        chemsys=eval_chemsys,
        target_method="provmat_verify",
        n_boot=n_boot,
        seed=boot_seed,
    )
    matched_cov_df.insert(1, "method_label", matched_cov_df["method"].map(lambda m: method_labels.get(m, m)))
    matched_cov_df.to_csv(out_dir / "matched_coverage_metrics.csv", index=False)

    # Reason-code histogram for ProvMat-Verify.
    reason_counts = dict(Counter(r.reason_code for r in results_by_method["provmat_verify"]).most_common())
    Path(reason_counts_json_path).write_text(json.dumps(reason_counts, indent=2), encoding="utf-8")
    summary_str = ", ".join(f"{k}={v}" for k, v in reason_counts.items()) or "none"
    print(f"[ProvMat-Verify reason codes] {summary_str}")

    # Confidence scoring audit & per-method confidence score summary (zero experimental values).
    conf_stats: dict[str, dict[str, Any]] = {}
    for m_name, vres_list in results_by_method.items():
        ans_scores = [
            score_verification_confidence(c, r)
            for c, r in zip(eval_claims, vres_list)
            if r.verdict != "Unverifiable"
        ]
        conf_stats[m_name] = {
            "n_answered": len(ans_scores),
            "min": float(min(ans_scores)) if ans_scores else 0.0,
            "median": float(np.median(ans_scores)) if ans_scores else 0.0,
            "max": float(max(ans_scores)) if ans_scores else 0.0,
        }
    conf_audit = {
        "uses_expt_value_in_any_confidence_score": False,
        "confidence_specs": get_confidence_scoring_spec(),
        "per_method_answered_score_stats": conf_stats,
    }
    (out_dir / "confidence_scoring_audit.json").write_text(json.dumps(conf_audit, indent=2), encoding="utf-8")

    # Test multiplier diagnostic sensitivity table (report only, never selects multiplier).
    if not calibrate_dev_decision and not is_dev_split:
        mult_list = cfg.get("calibration", {}).get("decision_multipliers", [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0])
        m_sens_rows: list[dict[str, Any]] = []
        for dm in mult_list:
            dm_f = float(dm)
            dm_res = [
                verify_claim(c, polymorph_index, envelopes=envelopes, config=cfg, decision_multiplier=dm_f)
                for c in eval_claims
            ]
            dm_preds = [r.verdict for r in dm_res]
            dm_m = compute_verification_metrics(dm_preds, gt_primary)
            dm_cis = bootstrap_metrics_by_chemsys(dm_preds, gt_primary, eval_chemsys, n_boot=n_boot, seed=boot_seed)
            dm_aurc, _ = compute_method_aurc(eval_claims, dm_res, gt_primary)
            m_sens_rows.append(
                {
                    "decision_multiplier": dm_f,
                    "is_dev_frozen": abs(dm_f - float(decision_multiplier)) < 1e-9,
                    "selection_note": "DEV-FROZEN (selected on dev only)" if abs(dm_f - float(decision_multiplier)) < 1e-9 else "diagnostic_report_only",
                    "aurc": float(dm_aurc),
                    **dm_m,
                    **dm_cis,
                }
            )
        pd.DataFrame(m_sens_rows).to_csv(out_dir / "test_multiplier_sensitivity.csv", index=False)

    return metrics_df, claims_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run end-to-end multi-model NIM evaluation and write CSV metrics.")
    parser.add_argument("--split-path", default="data/test_expt.parquet")
    parser.add_argument("--dev-path", default="data/dev_expt.parquet")
    parser.add_argument("--aligned-path", default="data/aligned_polymorphs.parquet")
    parser.add_argument("--envelopes-path", default="outputs/calibrated_envelopes.json")
    parser.add_argument("--frozen-params-path", default="outputs/frozen_params.json")
    parser.add_argument("--config-path", default="configs/default.yaml")
    parser.add_argument("--checkpoint-path", default="outputs/checkpoints/llm_eval_responses.jsonl")
    parser.add_argument("--outputs-dir", default="outputs")
    parser.add_argument("--metrics-csv", default=None)
    parser.add_argument("--metrics-by-model-csv", default=None)
    parser.add_argument("--sensitivity-csv", default=None)
    parser.add_argument("--slices-csv", default=None)
    parser.add_argument("--curves-csv", default=None)
    parser.add_argument("--evidence-jsonl", default=None)
    parser.add_argument("--expt-val-csv", default=None)
    parser.add_argument("--oracle-json", default=None)
    parser.add_argument("--claims-csv", default=None)
    parser.add_argument("--audit-csv", default=None)
    parser.add_argument("--reason-counts-json", default=None)
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--max-items", type=int, default=None)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--smoke", action="store_true", help="Quick 6-item, 2-sample, 50-bootstrap smoke run.")
    parser.add_argument("--calibrate-dev-decision", action="store_true")
    parser.add_argument("--skip-nli", action="store_true")
    parser.add_argument("--retrieval-date", default=None)
    args = parser.parse_args()

    max_items = 6 if args.smoke else args.max_items
    num_samples = 2 if args.smoke else args.num_samples
    n_boot = 50 if args.smoke else args.n_boot
    if args.smoke:
        print("[smoke] Running quick 6-item, 2-sample, 50-bootstrap smoke check.")

    metrics_df, _ = run_llm_evaluation(
        split_path=args.split_path,
        dev_path=args.dev_path,
        aligned_path=args.aligned_path,
        envelopes_path=args.envelopes_path,
        frozen_params_path=args.frozen_params_path,
        config_path=args.config_path,
        checkpoint_path=args.checkpoint_path,
        outputs_dir=args.outputs_dir,
        metrics_csv_path=args.metrics_csv,
        metrics_by_model_csv_path=args.metrics_by_model_csv,
        sensitivity_csv_path=args.sensitivity_csv,
        slices_csv_path=args.slices_csv,
        curves_csv_path=args.curves_csv,
        evidence_jsonl_path=args.evidence_jsonl,
        expt_val_csv_path=args.expt_val_csv,
        oracle_json_path=args.oracle_json,
        claims_csv_path=args.claims_csv,
        audit_csv_path=args.audit_csv,
        reason_counts_json_path=args.reason_counts_json,
        models=args.models,
        max_items=max_items,
        n_boot=n_boot,
        num_samples=num_samples,
        run_pytorch_nli=not args.skip_nli,
        calibrate_dev_decision=args.calibrate_dev_decision,
        retrieval_date=args.retrieval_date,
    )
    print(metrics_df.to_string(index=False))


if __name__ == "__main__":
    main()
