"""Natural LLM prose evaluation, 100-claim adjudication sheet, and Cohen's kappa agreement."""

from __future__ import annotations

import concurrent.futures
import csv
import dataclasses
import json
import threading
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from provmat_verify.baselines.sampling import (
    MAX_RPM,
    NIM_MODEL,
    RPMLimiter,
    append_jsonl_checkpoint,
    call_nim_chat,
    create_nim_client,
    load_jsonl_checkpoint,
)
from provmat_verify.pipeline.calibrate import update_data_limitations
from provmat_verify.pipeline.extract import extract_claims
from provmat_verify.schemas import ClaimRecord


def generate_natural_llm_claims(
    prompts: list[dict[str, str]],
    checkpoint_path: str | Path = "outputs/checkpoints/natural_llm_responses.jsonl",
    max_workers: int = 8,
    max_rpm: int = MAX_RPM,
    model: str = NIM_MODEL,
    temperature: float = 0.2,
    client: Optional[Any] = None,
) -> tuple[list[dict[str, Any]], list[ClaimRecord]]:
    """Query NVIDIA NIM concurrently with checkpointing and extract ClaimRecord objects."""
    ckpt_path = Path(checkpoint_path)
    existing = load_jsonl_checkpoint(ckpt_path)
    pending = [p for p in prompts if str(p["prompt_id"]) not in existing]
    responses_by_id: dict[str, dict[str, Any]] = dict(existing)

    if pending:
        nim_client = client if client is not None else create_nim_client()
        limiter = RPMLimiter(max_rpm=max_rpm)
        write_lock = threading.Lock()

        def _query_one(item: dict[str, str]) -> dict[str, Any]:
            pid = str(item["prompt_id"])
            reply = call_nim_chat(
                client=nim_client,
                messages=[{"role": "user", "content": item["prompt"]}],
                limiter=limiter,
                model=model,
                temperature=temperature,
                max_tokens=320,
            )
            record = {"item_id": pid, "prompt": item["prompt"], "response": reply}
            append_jsonl_checkpoint(ckpt_path, write_lock, record)
            return record

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(_query_one, item) for item in pending]
            for fut in concurrent.futures.as_completed(futures):
                rec = fut.result()
                responses_by_id[str(rec["item_id"])] = rec

    ordered_responses = [responses_by_id[str(p["prompt_id"])] for p in prompts]
    extracted_claims: list[ClaimRecord] = []
    for rec in ordered_responses:
        extracted_claims.extend(extract_claims(rec["response"], doc_id=str(rec["item_id"])))
    return ordered_responses, extracted_claims


def export_manual_audit_sheet(
    claims: list[ClaimRecord],
    output_csv: str | Path = "outputs/natural_llm_audit_100.csv",
    limit: int = 100,
    tolerance_labels: Optional[dict[str, str]] = None,
    models_by_claim: Optional[dict[str, str]] = None,
) -> Path:
    """Export up to `limit` claims with empty adjudicated_label and tolerance_label for manual review."""
    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    subset = claims[:limit]
    tol_map = tolerance_labels or {}
    model_map = models_by_claim or {}

    fieldnames = [
        "claim_id",
        "model",
        "original_formula",
        "reduced_formula",
        "chemsys",
        "property",
        "raw_value",
        "raw_unit",
        "unit_basis",
        "norm_value_ev",
        "phase",
        "claimed_method",
        "conditions_scope",
        "quote_span",
        "tolerance_label",
        "adjudicated_label",
        "human_extraction_correct",
        "human_notes",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for claim in subset:
            row = dataclasses.asdict(claim)
            row["model"] = model_map.get(claim.claim_id, "")
            row["tolerance_label"] = tol_map.get(claim.claim_id, "")
            row["adjudicated_label"] = ""
            row["human_extraction_correct"] = ""
            row["human_notes"] = ""
            writer.writerow(row)
    return out_path


def compute_adjudication_agreement(
    audit_csv: str | Path = "outputs/natural_llm_audit_100.csv",
    output_json: str | Path = "outputs/adjudication_agreement.json",
    outputs_dir: str | Path = "outputs",
) -> dict[str, Any]:
    """Compute raw agreement and Cohen's kappa between adjudicated_label and tolerance_label."""
    df = pd.read_csv(audit_csv)
    if "adjudicated_label" not in df.columns or "tolerance_label" not in df.columns:
        raise ValueError("Audit CSV must contain 'adjudicated_label' and 'tolerance_label' columns.")

    valid = df[
        df["adjudicated_label"].notna()
        & (df["adjudicated_label"].astype(str).str.strip() != "")
        & df["tolerance_label"].notna()
        & (df["tolerance_label"].astype(str).str.strip() != "")
    ].copy()

    if len(valid) < 2:
        msg = f"NOT_AVAILABLE: fewer than 2 non-empty adjudicated_label rows in {audit_csv} (found {len(valid)})."
        update_data_limitations(outputs_dir, "manual_adjudication_agreement", msg)
        summary = {"status": msg, "n_adjudicated": int(len(valid)), "cohens_kappa": None, "percent_agreement": None}
        Path(output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(output_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    y_adj = valid["adjudicated_label"].astype(str).str.strip().tolist()
    y_tol = valid["tolerance_label"].astype(str).str.strip().tolist()

    raw_agree = float(sum(a == b for a, b in zip(y_adj, y_tol)) / len(y_adj))
    labels = sorted(set(y_adj) | set(y_tol))
    kappa = 1.0 if len(labels) == 1 else float(cohen_kappa_score(y_adj, y_tol, labels=labels))

    summary = {
        "status": "COMPUTED",
        "n_adjudicated": int(len(valid)),
        "labels": labels,
        "percent_agreement": raw_agree,
        "cohens_kappa": kappa,
    }
    Path(output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(output_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
