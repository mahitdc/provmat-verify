"""Offline post-processing for 3-model results: Table 9, Table 10, Gemma-4 diagnostic, readable CSV, and bundle zip."""

from __future__ import annotations

import argparse
import json
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from provmat_verify.data_prep.align_polymorphs import load_polymorph_index
from provmat_verify.eval.metrics import bootstrap_metrics_by_chemsys, compute_verification_metrics
from provmat_verify.pipeline.extract import _VALUE_UNIT_RE, extract_claims, normalize_unicode_minus
from provmat_verify.pipeline.verifier import _is_accessible


def _df_to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    body = []
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if isinstance(v, float) and pd.notna(v):
                vals.append(f"{v:.4f}")
            elif pd.isna(v):
                vals.append("")
            else:
                vals.append(str(v).replace("|", "\\|").replace("\n", " "))
        body.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, sep, *body])

METHODS = [
    "provmat_verify",
    "b1_mp_only",
    "b1_jarvis_only",
    "b2_naive_multidb",
    "b3_numeric_sc",
    "b3_selfcheck_nli",
    "b4_retrieval_semantic",
    "b5_hallumat_style",
    "a1_metadata_gate_only",
    "a1b_functional_guard",
    "a2_phase_agnostic",
    "a2b_phase_agnostic_no_hull",
    "a3_fixed_tol",
    "a4_binary_forced",
    "a5_one_db_mp",
]

METHOD_LABELS = {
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

_HEDGING_RE = re.compile(
    r"\b(cannot|can't|unable|unknown|uncertain|not\s+available|no\s+(?:experimental|reliable|known)|"
    r"do\s+not\s+know|don't\s+know|varies\s+widely|depends\s+on|insufficient)\b",
    re.IGNORECASE,
)


def _format_db_values(db_entries: list[dict[str, Any]], prop: str) -> tuple[str, str, str]:
    mp_vals: list[str] = []
    jarvis_vals: list[str] = []
    db_ids: list[str] = []
    for entry in db_entries:
        if entry.get("mp_id"):
            db_ids.append(str(entry["mp_id"]))
        if entry.get("jid"):
            db_ids.append(str(entry["jid"]))
        if prop == "formation_energy":
            if entry.get("mp_formation_e") is not None:
                mp_vals.append(f"{float(entry['mp_formation_e']):.4f}")
            if entry.get("jarvis_formation_e") is not None:
                jarvis_vals.append(f"{float(entry['jarvis_formation_e']):.4f}")
        else:
            if entry.get("mp_bandgap_pbe") is not None:
                mp_vals.append(f"{float(entry['mp_bandgap_pbe']):.4f}")
            if entry.get("jarvis_bandgap_optb88") is not None:
                jarvis_vals.append(f"{float(entry['jarvis_bandgap_optb88']):.4f}(OptB88)")
            if entry.get("jarvis_bandgap_mbj") is not None:
                jarvis_vals.append(f"{float(entry['jarvis_bandgap_mbj']):.4f}(mBJ)")
    return (
        "; ".join(mp_vals) if mp_vals else "None",
        "; ".join(jarvis_vals) if jarvis_vals else "None",
        "; ".join(dict.fromkeys(db_ids)) if db_ids else "None",
    )


def _verdict_to_human(verdict: Any, extracted_ok: bool = True) -> str:
    if not extracted_ok:
        return "Extraction Failed"
    if verdict == "Contradicted":
        return "Hallucinated"
    if verdict == "Supported":
        return "Not Hallucinated"
    if verdict == "Unverifiable":
        return "Unable to Verify"
    return str(verdict)


def build_table9_by_property(claims_df: pd.DataFrame, tables_dir: Path) -> pd.DataFrame:
    eval_df = claims_df[claims_df["extracted_ok"] == True].copy()  # noqa: E712
    active_methods = [m for m in METHODS if f"verdict_{m}" in eval_df.columns]
    if "verdict_a1_no_provenance" in eval_df.columns and "verdict_a1_metadata_gate_only" not in eval_df.columns:
        eval_df["verdict_a1_metadata_gate_only"] = eval_df["verdict_a1_no_provenance"]
        active_methods = [m for m in METHODS if f"verdict_{m}" in eval_df.columns]

    rows: list[dict[str, Any]] = []
    for prop in ("formation_energy", "band_gap"):
        sub = eval_df[eval_df["property"] == prop].reset_index(drop=True)
        gt = sub["ground_truth_verdict"].astype(str).tolist()
        chemsys = sub["chemsys"].astype(str).tolist()
        n_clusters = len(set(chemsys))
        for method in active_methods:
            preds = sub[f"verdict_{method}"].astype(str).tolist()
            m = compute_verification_metrics(preds, gt)
            boot = bootstrap_metrics_by_chemsys(preds, gt, chemsys, n_boot=1000, seed=42)
            rows.append(
                {
                    "property": prop,
                    "method": method,
                    "method_label": METHOD_LABELS.get(method, method),
                    "n_claims": int(len(sub)),
                    "n_chemsys_clusters": int(n_clusters),
                    "far": m["far"],
                    "far_ci_low": boot["far_ci_low"],
                    "far_ci_high": boot["far_ci_high"],
                    "recall": m["recall"],
                    "recall_ci_low": boot["recall_ci_low"],
                    "recall_ci_high": boot["recall_ci_high"],
                    "precision_contradicted": m["precision_contradicted"],
                    "precision_contradicted_ci_low": boot["precision_contradicted_ci_low"],
                    "precision_contradicted_ci_high": boot["precision_contradicted_ci_high"],
                    "precision_supported": m["precision_supported"],
                    "precision_supported_ci_low": boot["precision_supported_ci_low"],
                    "precision_supported_ci_high": boot["precision_supported_ci_high"],
                    "false_support_rate": m["false_support_rate"],
                    "false_support_rate_ci_low": boot["false_support_rate_ci_low"],
                    "false_support_rate_ci_high": boot["false_support_rate_ci_high"],
                    "coverage": m["coverage"],
                    "coverage_ci_low": boot["coverage_ci_low"],
                    "coverage_ci_high": boot["coverage_ci_high"],
                    "selective_accuracy": m["selective_accuracy"],
                    "selective_accuracy_ci_low": boot["selective_accuracy_ci_low"],
                    "selective_accuracy_ci_high": boot["selective_accuracy_ci_high"],
                }
            )
    t9_df = pd.DataFrame(rows)
    t9_df.to_csv(tables_dir / "table9_by_property.csv", index=False)
    (tables_dir / "table9_by_property.md").write_text(_df_to_markdown(t9_df) + "\n", encoding="utf-8")
    return t9_df


def build_table13_multi_polymorph_ablation(
    claims_df: pd.DataFrame,
    aligned_path: Path,
    tables_dir: Path,
    out_csv_path: Path,
) -> pd.DataFrame:
    """Evaluate ProvMat-Verify vs phase-agnostic & functional ablations on raw and accessible multi-polymorph slices."""
    eval_df = claims_df[claims_df["extracted_ok"] == True].copy()  # noqa: E712
    idx = load_polymorph_index(aligned_path)

    raw_flags: list[bool] = []
    acc_flags: list[bool] = []
    for f in eval_df["reduced_formula"].astype(str):
        recs = idx.get(f, [])
        acc = [x for x in recs if _is_accessible(x, tau_hull=0.10)]
        raw_flags.append(len(recs) >= 2)
        acc_flags.append(len(acc) >= 2)

    eval_df["is_raw_multi"] = raw_flags
    eval_df["is_acc_multi"] = acc_flags

    slice_defs = [
        ("all_claims", eval_df),
        ("raw_multi_polymorph", eval_df[eval_df["is_raw_multi"]]),
        ("accessible_multi_polymorph", eval_df[eval_df["is_acc_multi"]]),
    ]
    focus_methods = [
        m for m in (
            "provmat_verify",
            "a1_metadata_gate_only",
            "a1b_functional_guard",
            "a2_phase_agnostic",
            "a2b_phase_agnostic_no_hull",
            "b1_mp_only",
            "b2_naive_multidb",
        )
        if f"verdict_{m}" in eval_df.columns
    ]

    rows: list[dict[str, Any]] = []
    for s_name, sub in slice_defs:
        gt = sub["ground_truth_verdict"].astype(str).tolist()
        sys_list = sub["chemsys"].astype(str).tolist()
        for m_name in focus_methods:
            preds = sub[f"verdict_{m_name}"].astype(str).tolist()
            m = compute_verification_metrics(preds, gt)
            boot = bootstrap_metrics_by_chemsys(preds, gt, sys_list, n_boot=1000, seed=42)
            rows.append(
                {
                    "slice": s_name,
                    "method": m_name,
                    "method_label": METHOD_LABELS.get(m_name, m_name),
                    **m,
                    **boot,
                }
            )
    out_df = pd.DataFrame(rows)
    out_df.to_csv(out_csv_path, index=False)
    out_df.to_csv(tables_dir / "table13_multi_polymorph_ablation.csv", index=False)
    (tables_dir / "table13_multi_polymorph_ablation.md").write_text(_df_to_markdown(out_df) + "\n", encoding="utf-8")
    return out_df


def build_table10_case_studies(
    claims_df: pd.DataFrame,
    evidence_by_cid: dict[str, dict[str, Any]],
    tables_dir: Path,
) -> pd.DataFrame:
    eval_df = claims_df[claims_df["extracted_ok"] == True].copy()  # noqa: E712

    def _quote_for_row(row: pd.Series) -> str:
        raw = str(row["greedy_reply"]).strip().replace("\n", " ")
        return raw[:240]

    used_models: list[str] = []
    used_vals: set[float] = set()

    def _pick_diverse(cands: pd.DataFrame, prefer_models: tuple[str, ...] = ()) -> pd.Series:
        non_repeated = cands[~cands["norm_value_ev"].round(4).isin(used_vals)]
        pool = non_repeated if not non_repeated.empty else cands
        if pool.empty:
            return None
        for m in prefer_models:
            sub = pool[pool["model"] == m]
            if not sub.empty:
                row = sub.iloc[0]
                used_models.append(str(row["model"]))
                used_vals.add(round(float(row["norm_value_ev"]), 4))
                return row
        fresh_model = pool[~pool["model"].isin(used_models)]
        pick_df = fresh_model if not fresh_model.empty else pool
        row = pick_df.iloc[0]
        used_models.append(str(row["model"]))
        used_vals.add(round(float(row["norm_value_ev"]), 4))
        return row

    # (a) Real hallucination caught (CONSENSUS_CONTRADICTED)
    cand_a = eval_df[
        (eval_df["ground_truth_verdict"] == "Contradicted")
        & (eval_df["verdict_provmat_verify"] == "Contradicted")
        & (eval_df["reason_code"] == "CONSENSUS_CONTRADICTED")
        & (eval_df["evidence_strength"] == "multi_db")
    ]
    if cand_a.empty:
        cand_a = eval_df[
            (eval_df["ground_truth_verdict"] == "Contradicted")
            & (eval_df["verdict_provmat_verify"] == "Contradicted")
        ]
    row_a = _pick_diverse(cand_a, prefer_models=("poolside/laguna-xs-2.1", "gemma-4-26b-a4b-it"))

    # (b) True claim verified (CONSENSUS_SUPPORTED)
    cand_b = eval_df[
        (eval_df["ground_truth_verdict"] == "Supported")
        & (eval_df["verdict_provmat_verify"] == "Supported")
        & (eval_df["reason_code"] == "CONSENSUS_SUPPORTED")
        & (eval_df["evidence_strength"] == "multi_db")
    ]
    if cand_b.empty:
        cand_b = eval_df[
            (eval_df["ground_truth_verdict"] == "Supported")
            & (eval_df["verdict_provmat_verify"] == "Supported")
        ]
    row_b = _pick_diverse(cand_b, prefer_models=("gemma-4-26b-a4b-it", "poolside/laguna-xs-2.1"))

    # (c) POLYMORPH_CONFLICT preventing a false accusation
    cand_c = eval_df[
        (eval_df["verdict_provmat_verify"] == "Unverifiable")
        & (eval_df["reason_code"] == "POLYMORPH_CONFLICT")
    ]
    cand_c_true = cand_c[cand_c["ground_truth_verdict"] == "Supported"]
    row_c = _pick_diverse(
        cand_c_true if not cand_c_true.empty else cand_c,
        prefer_models=("gemma-4-26b-a4b-it", "poolside/laguna-xs-2.1", "nvidia/nemotron-3.5-lightning-30b-a3b"),
    )

    # (d) Wide-gap semiconductor where b1_mp_only falsely accused a true expt gap while provmat abstained
    cand_d = eval_df[
        (eval_df["property"] == "band_gap")
        & (eval_df["ground_truth_verdict"] == "Supported")
        & (eval_df["verdict_b1_mp_only"] == "Contradicted")
        & (eval_df["verdict_provmat_verify"] == "Unverifiable")
        & (eval_df["reason_code"] == "SPREAD_ABSTAIN")
    ].sort_values("expt_value_ev", ascending=False)
    if cand_d.empty:
        cand_d = eval_df[
            (eval_df["property"] == "band_gap")
            & (eval_df["ground_truth_verdict"] == "Supported")
            & (eval_df["verdict_b1_mp_only"] == "Contradicted")
            & (eval_df["verdict_provmat_verify"] == "Unverifiable")
        ].sort_values("expt_value_ev", ascending=False)
    row_d = _pick_diverse(cand_d, prefer_models=("nvidia/nemotron-3.5-lightning-30b-a3b",))

    # (e) Honest failure mode: false accusation (GT=Supported, provmat_verify=Contradicted)
    cand_e = eval_df[
        (eval_df["ground_truth_verdict"] == "Supported")
        & (eval_df["verdict_provmat_verify"] == "Contradicted")
    ]
    row_e = _pick_diverse(cand_e, prefer_models=("poolside/laguna-xs-2.1", "gemma-4-26b-a4b-it"))

    selections = [
        (lbl, rw)
        for lbl, rw in [
            ("(a) Caught Hallucination", row_a),
            ("(b) Verified True Claim", row_b),
            ("(c) Polymorph Conflict Abstention", row_c),
            ("(d) Wide-Gap Semilocal Guard", row_d),
            ("(e) False Accusation Failure Mode", row_e),
        ]
        if rw is not None
    ]

    out_rows: list[dict[str, Any]] = []
    for label, row in selections:
        cid = str(row["claim_id"])
        ev = evidence_by_cid.get(cid, {})
        mp_vals, jarvis_vals, _ = _format_db_values(
            list(ev.get("database_values_and_ids", [])),
            str(row["property"]),
        )
        out_rows.append(
            {
                "case_type": label,
                "formula": str(row["original_formula"]),
                "property": str(row["property"]),
                "model": str(row["model"]),
                "quote_span": _quote_for_row(row),
                "llm_value_ev": round(float(row["norm_value_ev"]), 4),
                "expt_value_ev": round(float(row["expt_value_ev"]), 4),
                "mp_values_ev": mp_vals,
                "jarvis_values_ev": jarvis_vals,
                "ground_truth": str(row["ground_truth_verdict"]),
                "b1_mp_only_verdict": str(row["verdict_b1_mp_only"]),
                "provmat_verify_verdict": str(row["verdict_provmat_verify"]),
                "reason_code": str(row["reason_code"]),
            }
        )

    t10_df = pd.DataFrame(out_rows)
    t10_df.to_csv(tables_dir / "table10_case_studies.csv", index=False)
    (tables_dir / "table10_case_studies.md").write_text(_df_to_markdown(t10_df) + "\n", encoding="utf-8")
    return t10_df


def build_gemma4_diagnostic(claims_df: pd.DataFrame, out_path: Path) -> dict[str, Any]:
    gemma_fail = claims_df[
        (claims_df["model"] == "gemma-4-26b-a4b-it") & (claims_df["extracted_ok"] == False)  # noqa: E712
    ].copy()

    cat_counts: Counter[str] = Counter()
    prop_counts: Counter[str] = Counter()
    samples: list[dict[str, Any]] = []
    seen_cats: set[str] = set()

    for _, row in gemma_fail.iterrows():
        raw = str(row["greedy_reply"] if pd.notna(row["greedy_reply"]) else "").strip()
        norm = normalize_unicode_minus(raw)
        err_reason = str(row.get("extraction_error_reason") or "")
        if not raw:
            cat = "empty_reply"
        elif err_reason == "formula_mismatch":
            cat = "formula_mismatch"
        elif "$" in raw or "\\text{" in raw:
            cat = "latex_math_formatting"
        elif _HEDGING_RE.search(norm) and _VALUE_UNIT_RE.search(norm) is None:
            cat = "refusal_or_hedging"
        elif _VALUE_UNIT_RE.search(norm) is None:
            cat = "missing_numeric_or_unit"
        else:
            cat = err_reason or "formula_or_property_mismatch"

        cat_counts[cat] += 1
        prop_counts[str(row["property"])] += 1
        if len(samples) < 5 and (cat not in seen_cats or len(samples) >= len(cat_counts)):
            seen_cats.add(cat)
            samples.append(
                {
                    "item_id": str(row["item_id"]),
                    "original_formula": str(row["original_formula"]),
                    "property": str(row["property"]),
                    "category": cat,
                    "raw_reply_preview": raw[:200],
                }
            )

    # Fill up to 5 samples if fewer than 5 distinct categories appeared.
    if len(samples) < 5:
        existing_ids = {s["item_id"] for s in samples}
        for _, row in gemma_fail.iterrows():
            iid = str(row["item_id"])
            if iid in existing_ids:
                continue
            raw = str(row["greedy_reply"] if pd.notna(row["greedy_reply"]) else "").strip()
            samples.append(
                {
                    "item_id": iid,
                    "original_formula": str(row["original_formula"]),
                    "property": str(row["property"]),
                    "category": "additional_sample",
                    "raw_reply_preview": raw[:200],
                }
            )
            if len(samples) >= 5:
                break

    diag = {
        "model": "gemma-4-26b-a4b-it",
        "n_total_queried": int((claims_df["model"] == "gemma-4-26b-a4b-it").sum()),
        "n_extraction_failed": int(len(gemma_fail)),
        "by_category": dict(cat_counts),
        "by_property": dict(prop_counts),
        "sample_raw_replies": samples,
    }
    out_path.write_text(json.dumps(diag, indent=2), encoding="utf-8")
    return diag


def build_readable_claims_csv(
    claims_df: pd.DataFrame,
    evidence_by_cid: dict[str, dict[str, Any]],
    prompts_by_iid: dict[str, str],
    out_path: Path,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for _, row in claims_df.iterrows():
        cid = str(row["claim_id"]) if pd.notna(row.get("claim_id")) else ""
        iid = str(row["item_id"])
        ok = bool(row["extracted_ok"])
        ev = evidence_by_cid.get(cid, {})
        db_entries = list(ev.get("database_values_and_ids", []))
        mp_vals, jarvis_vals, db_ids = _format_db_values(db_entries, str(row["property"]))
        hubbard_sources = "; ".join(
            sorted({str(e.get("is_hubbard_source")) for e in db_entries if e.get("is_hubbard_source")})
        ) or "None"
        gt_raw = str(row["ground_truth_verdict"]) if pd.notna(row.get("ground_truth_verdict")) else "N/A"
        pv_raw = str(row["verdict_provmat_verify"]) if "verdict_provmat_verify" in row and pd.notna(row["verdict_provmat_verify"]) else "N/A"
        rows.append(
            {
                "item_id": iid,
                "claim_id": cid,
                "model": str(row["model"]),
                "material": str(row["original_formula"]),
                "reduced_formula": str(row["reduced_formula"]),
                "chemsys": str(row["chemsys"]),
                "property": str(row["property"]),
                "question_asked": prompts_by_iid.get(iid, ""),
                "llm_response": str(row["greedy_reply"] if pd.notna(row["greedy_reply"]) else ""),
                "extracted_ok": ok,
                "extraction_error_reason": str(row["extraction_error_reason"]) if "extraction_error_reason" in row and pd.notna(row["extraction_error_reason"]) else "",
                "extracted_formula": str(row["extracted_formula"]) if "extracted_formula" in row and pd.notna(row["extracted_formula"]) else "",
                "llm_value_ev": row["norm_value_ev"] if pd.notna(row["norm_value_ev"]) else None,
                "expt_value_ev": float(row["expt_value_ev"]),
                "ground_truth_label": gt_raw,
                "ground_truth_status": _verdict_to_human(gt_raw, ok),
                "mp_evidence_ev": mp_vals,
                "jarvis_evidence_ev": jarvis_vals,
                "database_ids": db_ids,
                "is_hubbard_sources": hubbard_sources,
                "structural_match_class": str(ev.get("structural_match_class", "N/A")),
                "provenance_compat": str(ev.get("provenance_compat", "N/A")),
                "evidence_strength": str(row["evidence_strength"] if pd.notna(row["evidence_strength"]) else "none"),
                "provmat_verdict": pv_raw,
                "provmat_status": _verdict_to_human(pv_raw, ok),
                "reason_code": str(row["reason_code"] if pd.notna(row["reason_code"]) else "EXTRACTION_FAILED"),
                "b1_mp_only_verdict": str(row["verdict_b1_mp_only"] if pd.notna(row["verdict_b1_mp_only"]) else "N/A"),
                "b2_naive_multidb_verdict": str(row["verdict_b2_naive_multidb"] if pd.notna(row["verdict_b2_naive_multidb"]) else "N/A"),
                "b3_numeric_sc_verdict": str(row["verdict_b3_numeric_sc"] if "verdict_b3_numeric_sc" in row and pd.notna(row["verdict_b3_numeric_sc"]) else "N/A"),
                "b3_selfcheck_nli_verdict": str(row["verdict_b3_selfcheck_nli"] if "verdict_b3_selfcheck_nli" in row and pd.notna(row["verdict_b3_selfcheck_nli"]) else "N/A"),
                "b4_retrieval_semantic_verdict": str(row["verdict_b4_retrieval_semantic"] if "verdict_b4_retrieval_semantic" in row and pd.notna(row["verdict_b4_retrieval_semantic"]) else "N/A"),
                "b5_hallumat_style_verdict": str(row["verdict_b5_hallumat_style"] if "verdict_b5_hallumat_style" in row and pd.notna(row["verdict_b5_hallumat_style"]) else "N/A"),
            }
        )
    out_df = pd.DataFrame(rows)
    out_df.to_csv(out_path, index=False)
    return out_df


def build_results_bundle(outputs_dir: Path, bundle_path: Path) -> list[str]:
    files_to_zip: list[Path] = []
    tables_dir = outputs_dir / "tables"
    for p in sorted(tables_dir.glob("table*")):
        if p.suffix in (".md", ".csv"):
            files_to_zip.append(p)

    extras = [
        outputs_dir / "llm_eval_metrics_by_model.csv",
        outputs_dir / "reason_code_counts.json",
        outputs_dir / "frozen_params.json",
        outputs_dir / "data_limitations.json",
        outputs_dir / "llm_eval_oracle_footnote.json",
        outputs_dir / "gemma4_extraction_diagnostic.json",
        outputs_dir / "llm_claims_full_readable.csv",
    ]
    for opt_name in (
        "functional_mismatch_metrics.csv",
        "matched_coverage_metrics.csv",
        "multi_polymorph_ablation.csv",
        "test_multiplier_sensitivity.csv",
        "hubbard_provenance_report.json",
        "extraction_diagnostic.json",
        "b4_diagnostic.json",
        "confidence_scoring_audit.json",
        "paired_bootstrap_diffs.csv",
        "baseline_notes.json",
        "CHANGELOG_v7_to_final.md",
        "natural_llm_audit_100_blind.csv",
    ):
        if (outputs_dir / opt_name).exists():
            extras.append(outputs_dir / opt_name)
    for p in extras:
        if not p.exists():
            raise FileNotFoundError(f"Expected output file missing before bundling: {p}")
        files_to_zip.append(p)

    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in files_to_zip:
            arcname = p.relative_to(outputs_dir).as_posix()
            zi = zipfile.ZipInfo(filename=arcname, date_time=(2026, 12, 23, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(zi, p.read_bytes())
    return [p.relative_to(outputs_dir).as_posix() for p in files_to_zip]


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline post-processing for 3-model results.")
    parser.add_argument("--outputs-dir", default="outputs")
    parser.add_argument("--aligned-path", default="data/aligned_polymorphs.parquet")
    parser.add_argument("--checkpoint-path", default="outputs/checkpoints/test_386_all3.jsonl")
    parser.add_argument("--bundle-name", default="results_bundle.zip")
    args = parser.parse_args()

    outputs_dir = Path(args.outputs_dir)
    tables_dir = outputs_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    claims_df = pd.read_csv(outputs_dir / "llm_eval_claims.csv")

    evidence_by_cid: dict[str, dict[str, Any]] = {}
    with (outputs_dir / "evidence_report.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                evidence_by_cid[str(rec["claim_id"])] = rec

    prompts_by_iid: dict[str, str] = {}
    with Path(args.checkpoint_path).open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                prompts_by_iid[str(rec["item_id"])] = str(rec.get("prompt", ""))

    t9 = build_table9_by_property(claims_df, tables_dir)
    t10 = build_table10_case_studies(claims_df, evidence_by_cid, tables_dir)
    t13 = build_table13_multi_polymorph_ablation(
        claims_df, Path(args.aligned_path), tables_dir, outputs_dir / "multi_polymorph_ablation.csv"
    )
    diag = build_gemma4_diagnostic(claims_df, outputs_dir / "gemma4_extraction_diagnostic.json")
    readable = build_readable_claims_csv(
        claims_df,
        evidence_by_cid,
        prompts_by_iid,
        outputs_dir / "llm_claims_full_readable.csv",
    )
    bundled = build_results_bundle(outputs_dir, outputs_dir / args.bundle_name)

    print(f"Table 9 rows: {len(t9)}")
    print(f"Table 10 rows: {len(t10)}")
    print(f"Table 13 rows: {len(t13)}")
    print(f"Gemma-4 diagnostic: {json.dumps(diag)}")
    print(f"Readable CSV rows: {len(readable)}")
    print(f"Bundled {len(bundled)} files into {outputs_dir / args.bundle_name}")


if __name__ == "__main__":
    main()
