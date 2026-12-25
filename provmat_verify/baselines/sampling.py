"""Black-box sampling baselines: Numeric Self-Consistency and SelfCheckGPT / Semantic NLI."""

from __future__ import annotations

import concurrent.futures
import json
import os
import re
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Optional

import numpy as np

from provmat_verify.pipeline.extract import (
    _VALUE_UNIT_RE,
    convert_to_ev,
    infer_unit_basis,
    normalize_latex_math,
    normalize_unicode_minus,
)
from provmat_verify.schemas import ClaimRecord, PropertyType, VerificationResult, Verdict

NIM_BASE_URL = "https://integrate.api.nvidia.com/v1"
NIM_MODEL = "qwen/qwen4-35b-a3b"
MAX_RPM = 38
REQUEST_TIMEOUT_S = 90

_CHANNEL_BLOCK_RE = re.compile(r"<\|?channel\|?>[\s\S]*?(?:<\|?channel\|?>|$)", re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<(?:think|thought)>[\s\S]*?</(?:think|thought)>", re.IGNORECASE)


def strip_thinking_tags(text: str) -> str:
    """Remove <channel|>, <think>, and <thought> reasoning blocks if present."""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    if "<channel" in cleaned or "channel|>" in cleaned:
        cleaned = _CHANNEL_BLOCK_RE.sub("", cleaned)
        cleaned = re.sub(r"</?\|?channel\|?>", "", cleaned)
    return cleaned.strip()


class RPMLimiter:
    """Thread-safe sliding-window requests-per-minute rate limiter."""

    def __init__(self, max_rpm: int = MAX_RPM) -> None:
        if max_rpm <= 0:
            raise ValueError(f"max_rpm must be positive, got {max_rpm}")
        self.max_rpm = max_rpm
        self._timestamps: deque[float] = deque()
        self._lock = threading.Lock()

    def acquire(self) -> None:
        while True:
            with self._lock:
                now = time.monotonic()
                while self._timestamps and now - self._timestamps[0] >= 60.0:
                    self._timestamps.popleft()
                if len(self._timestamps) < self.max_rpm:
                    self._timestamps.append(now)
                    return
                sleep_for = 60.0 - (now - self._timestamps[0]) + 0.05
            time.sleep(max(sleep_for, 0.05))


def _extract_retry_after(exc: Exception) -> Optional[float]:
    response = getattr(exc, "response", None)
    if response is not None:
        headers = getattr(response, "headers", None)
        if headers:
            raw = headers.get("Retry-After") or headers.get("retry-after")
            if raw is not None:
                try:
                    return float(raw)
                except ValueError:
                    return None
    return None


def call_nim_chat(
    client: Any,
    messages: list[dict[str, str]],
    limiter: RPMLimiter,
    model: str = NIM_MODEL,
    temperature: float = 0.7,
    max_tokens: int = 512,
    max_retries: int = 5,
) -> str:
    """Call OpenAI-compatible chat endpoint with RPM limiting and 429/503 backoff."""
    is_google = "googleapis.com" in str(getattr(client, "base_url", ""))
    extra_kwargs: dict[str, Any] = (
        {"reasoning_effort": "minimal"}
        if is_google
        else {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}
    )
    for attempt in range(max_retries):
        limiter.acquire()
        try:
            try:
                resp = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=REQUEST_TIMEOUT_S,
                    **extra_kwargs,
                )
            except TypeError:
                resp = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=REQUEST_TIMEOUT_S,
                )
            content = resp.choices[0].message.content or ""
            return strip_thinking_tags(content)
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            is_retryable = (
                status in (429, 500, 502, 503, 504)
                or "429" in str(exc)
                or "503" in str(exc)
                or "rate limit" in str(exc).lower()
            )
            if not is_retryable or attempt == max_retries - 1:
                raise
            retry_after = _extract_retry_after(exc)
            backoff = retry_after if retry_after is not None else min(60.0, (2.0 ** attempt) * 2.0)
            time.sleep(backoff)
    raise RuntimeError("Exhausted retries calling NVIDIA NIM chat completion.")


def create_nim_client(
    api_key: Optional[str] = None,
    base_url: str = NIM_BASE_URL,
) -> Any:
    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv()
    except Exception:
        pass
    try:
        import truststore  # type: ignore

        truststore.inject_into_ssl()
    except Exception:
        pass
    from openai import OpenAI  # type: ignore

    key = api_key or os.environ.get("NVIDIA_API_KEY")
    if not key:
        raise RuntimeError("NVIDIA_API_KEY environment variable is not set.")
    return OpenAI(base_url=base_url, api_key=key, timeout=REQUEST_TIMEOUT_S)


def load_jsonl_checkpoint(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            records[str(row["item_id"])] = row
    return records


def append_jsonl_checkpoint(path: Path, lock: threading.Lock, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(row) + "\n"
    with lock:
        with path.open("a", encoding="utf-8") as fh:
            fh.write(payload)


def _resolve_nli_label_indices(model: Any) -> tuple[int, int]:
    """Dynamically verify entailment and contradiction label indices from model.config.id2label."""
    config = getattr(model, "config", None) or getattr(getattr(model, "model", None), "config", None)
    id2label = getattr(config, "id2label", None)
    if not id2label:
        raise RuntimeError("NLI CrossEncoder model does not expose config.id2label.")

    entail_idx: Optional[int] = None
    contra_idx: Optional[int] = None
    for raw_idx, label in id2label.items():
        idx = int(raw_idx)
        low = str(label).lower()
        if "entail" in low:
            entail_idx = idx
        elif "contradict" in low:
            contra_idx = idx

    if entail_idx is None or contra_idx is None:
        raise RuntimeError(f"Could not find entailment/contradiction indices in id2label={id2label}")
    return entail_idx, contra_idx


def _parse_sample_numeric(
    text: str,
    original_formula: Optional[str] = None,
    prop: Optional[PropertyType] = None,
) -> Optional[float]:
    """Parse the numeric value immediately preceding an energy unit (skipping formula subscripts)."""
    text = normalize_latex_math(normalize_unicode_minus(text))
    match = _VALUE_UNIT_RE.search(text)
    if not match:
        return None
    try:
        raw_val = float(match.group("val"))
    except ValueError:
        return None

    raw_unit = re.sub(r"\s+", "", match.group("unit"))
    post_text = match.group("post") or ""

    if prop is not None and original_formula is not None:
        basis = infer_unit_basis(prop, raw_unit, post_text=post_text, context=text)
        converted = convert_to_ev(raw_val, raw_unit, basis, original_formula, prop)
        if converted is not None:
            return converted

    if raw_unit.lower().startswith("mev"):
        return raw_val * 1e-3
    return raw_val


def collect_llm_samples(
    claims: list[ClaimRecord],
    checkpoint_path: str | Path = "outputs/checkpoints/sampling_samples.jsonl",
    num_samples: int = 5,
    max_workers: int = 8,
    max_rpm: int = MAX_RPM,
    temperature: float = 0.7,
    model: str = NIM_MODEL,
    client: Optional[Any] = None,
) -> dict[str, list[str]]:
    """Concurrently collect k stochastic LLM responses per claim with incremental checkpointing."""
    ckpt_path = Path(checkpoint_path)
    existing = load_jsonl_checkpoint(ckpt_path)
    pending = [c for c in claims if c.claim_id not in existing]
    results: dict[str, list[str]] = {cid: list(row["samples"]) for cid, row in existing.items()}

    if not pending:
        return results

    nim_client = client if client is not None else create_nim_client()
    limiter = RPMLimiter(max_rpm=max_rpm)
    write_lock = threading.Lock()

    def _run_one(claim: ClaimRecord) -> tuple[str, list[str]]:
        prop_label = "formation energy (in eV/atom)" if claim.property == "formation_energy" else "band gap (in eV)"
        prompt = (
            f"State the ambient bulk {prop_label} of {claim.reduced_formula} as a concise sentence "
            "giving the numeric value and units."
        )
        samples: list[str] = []
        for _ in range(num_samples):
            reply = call_nim_chat(
                client=nim_client,
                messages=[{"role": "user", "content": prompt}],
                limiter=limiter,
                model=model,
                temperature=temperature,
                max_tokens=160,
            )
            samples.append(reply)
        append_jsonl_checkpoint(ckpt_path, write_lock, {"item_id": claim.claim_id, "samples": samples})
        return claim.claim_id, samples

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(_run_one, claim) for claim in pending]
        for fut in concurrent.futures.as_completed(futures):
            cid, samples = fut.result()
            results[cid] = samples

    return results


def _score_samples_pytorch(
    claims: list[ClaimRecord],
    samples_by_claim: dict[str, list[str]],
    embedding_model_name: str = "all-MiniLM-L6-v2",
    nli_model_name: str = "cross-encoder/nli-deberta-v3-base",
) -> dict[str, dict[str, float]]:
    """Run batched SentenceTransformer & CrossEncoder NLI scoring sequentially outside HTTP threads."""
    from sentence_transformers import CrossEncoder, SentenceTransformer  # type: ignore

    embedder = SentenceTransformer(embedding_model_name)
    nli = CrossEncoder(nli_model_name)
    entail_idx, contra_idx = _resolve_nli_label_indices(nli)

    scores: dict[str, dict[str, float]] = {}
    claim_texts: dict[str, str] = {}
    unique_texts: list[str] = []
    seen_texts: set[str] = set()
    active_claims: list[ClaimRecord] = []
    pair_list: list[tuple[str, str]] = []
    unique_pairs: list[tuple[str, str]] = []
    pair_to_uid: dict[tuple[str, str], int] = {}
    pair_uids_by_claim: dict[str, list[int]] = {}

    for claim in claims:
        samples = samples_by_claim.get(claim.claim_id, [])
        if not samples:
            scores[claim.claim_id] = {"embed_sim": 0.0, "nli_contradiction": 0.5, "nli_entailment": 0.0}
            continue
        active_claims.append(claim)
        ct = claim.quote_span or (
            f"The {claim.property.replace('_', ' ')} of {claim.original_formula} is "
            f"{claim.raw_value} {claim.raw_unit}."
        )
        claim_texts[claim.claim_id] = ct
        for txt in [ct] + list(samples):
            if txt not in seen_texts:
                seen_texts.add(txt)
                unique_texts.append(txt)
        uids: list[int] = []
        for s in samples:
            p = (s, ct)
            uid = pair_to_uid.get(p)
            if uid is None:
                uid = len(unique_pairs)
                pair_to_uid[p] = uid
                unique_pairs.append(p)
            uids.append(uid)
        pair_uids_by_claim[claim.claim_id] = uids

    if not active_claims:
        return scores

    emb_arr = np.asarray(
        embedder.encode(unique_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    )
    emb_map = {txt: emb_arr[idx] for idx, txt in enumerate(unique_texts)}

    # Deduplicate and sort NLI pairs by total length so short claims never pad to rare 900-char outliers.
    order = sorted(range(len(unique_pairs)), key=lambda idx: len(unique_pairs[idx][0]) + len(unique_pairs[idx][1]))
    sorted_pairs = [unique_pairs[idx] for idx in order]
    sorted_logits = np.asarray(nli.predict(sorted_pairs, batch_size=16, show_progress_bar=False))
    logits = np.empty_like(sorted_logits)
    for pos, orig_idx in enumerate(order):
        logits[orig_idx] = sorted_logits[pos]
    exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

    for claim in active_claims:
        samples = samples_by_claim[claim.claim_id]
        ct = claim_texts[claim.claim_id]
        claim_emb = emb_map[ct]
        sample_embs = np.vstack([emb_map[s] for s in samples])
        mean_cos = float(np.mean(sample_embs @ claim_emb))
        uids = pair_uids_by_claim[claim.claim_id]
        mean_contra = float(np.mean(probs[uids, contra_idx]))
        mean_entail = float(np.mean(probs[uids, entail_idx]))
        scores[claim.claim_id] = {
            "embed_sim": mean_cos,
            "nli_contradiction": mean_contra,
            "nli_entailment": mean_entail,
        }
    return scores


def evaluate_sampling_baselines(
    claims: list[ClaimRecord],
    samples_by_claim: Optional[dict[str, list[str]]] = None,
    checkpoint_path: str | Path = "outputs/checkpoints/sampling_samples.jsonl",
    num_samples: int = 5,
    numeric_tol: float = 0.25,
    sc_agree_high: float = 0.6,
    sc_agree_low: float = 0.2,
    nli_contradiction_thresh: float = 0.60,
    nli_abstain_low: float = 0.35,
    run_pytorch_nli: bool = True,
    precomputed_nli_scores: Optional[dict[str, dict[str, float]]] = None,
    embedding_model_name: str = "all-MiniLM-L6-v2",
    nli_model_name: str = "cross-encoder/nli-deberta-v3-base",
    max_workers: int = 8,
    max_rpm: int = MAX_RPM,
    client: Optional[Any] = None,
) -> dict[str, dict[str, Any]]:
    """Run Numeric Self-Consistency and SelfCheckGPT/NLI baselines on the exact claim set."""
    if samples_by_claim is None:
        samples_by_claim = collect_llm_samples(
            claims=claims,
            checkpoint_path=checkpoint_path,
            num_samples=num_samples,
            max_workers=max_workers,
            max_rpm=max_rpm,
            client=client,
        )

    # Local PyTorch scoring runs in a single batched pass after all HTTP calls finish.
    if precomputed_nli_scores is not None:
        nli_scores = precomputed_nli_scores
    else:
        nli_scores = (
            _score_samples_pytorch(
                claims,
                samples_by_claim,
                embedding_model_name=embedding_model_name,
                nli_model_name=nli_model_name,
            )
            if run_pytorch_nli
            else {}
        )

    numeric_results: dict[str, VerificationResult] = {}
    selfcheck_results: dict[str, VerificationResult] = {}
    numeric_agreements: dict[str, Optional[float]] = {}

    for claim in claims:
        samples = samples_by_claim.get(claim.claim_id, [])
        parsed_nums = [
            v
            for v in (
                _parse_sample_numeric(s, original_formula=claim.original_formula, prop=claim.property)
                for s in samples
            )
            if v is not None
        ]

        if not parsed_nums or claim.norm_value_ev is None:
            numeric_agreements[claim.claim_id] = None
            num_verdict: Verdict = "Unverifiable"
            num_reason = "SAMPLING_NO_NUMERIC"
            num_conf = 0.0
        else:
            agreement = float(np.mean([abs(v - claim.norm_value_ev) <= numeric_tol for v in parsed_nums]))
            numeric_agreements[claim.claim_id] = agreement
            if agreement >= sc_agree_high:
                num_verdict = "Supported"
                num_reason = "NUMERIC_SELF_CONSISTENT"
                num_conf = 0.5 + 0.5 * ((agreement - sc_agree_high) / max(1.0 - sc_agree_high, 1e-6))
            elif agreement <= sc_agree_low:
                num_verdict = "Contradicted"
                num_reason = "NUMERIC_INCONSISTENT"
                num_conf = 0.5 + 0.5 * ((sc_agree_low - agreement) / max(sc_agree_low, 1e-6))
            else:
                num_verdict = "Unverifiable"
                num_reason = "NUMERIC_UNCERTAIN"
                num_conf = 0.0
            num_conf = float(max(0.0, min(1.0, num_conf)))

        numeric_results[claim.claim_id] = VerificationResult(
            claim_id=claim.claim_id,
            verdict=num_verdict,
            reason_code=num_reason,
            candidate_polymorphs=[],
            per_polymorph_verdicts={},
            envelope_bounds={},
            confidence=num_conf,
        )

        sc = nli_scores.get(claim.claim_id)
        if sc is None:
            sc_verdict: Verdict = "Unverifiable"
            sc_reason = "NLI_SKIPPED"
            sc_conf = 0.0
        elif sc["nli_contradiction"] >= nli_contradiction_thresh:
            sc_verdict = "Contradicted"
            sc_reason = "SELFCHECK_NLI_CONTRADICTION"
            sc_conf = 0.5 + 0.5 * (
                (sc["nli_contradiction"] - nli_contradiction_thresh) / max(1.0 - nli_contradiction_thresh, 1e-6)
            )
        elif sc["nli_contradiction"] <= nli_abstain_low:
            sc_verdict = "Supported"
            sc_reason = "SELFCHECK_NLI_CONSISTENT"
            sc_conf = 0.5 + 0.5 * (
                (nli_abstain_low - sc["nli_contradiction"]) / max(nli_abstain_low, 1e-6)
            )
        else:
            sc_verdict = "Unverifiable"
            sc_reason = "SELFCHECK_NLI_UNCERTAIN"
            sc_conf = 0.0
        sc_conf = float(max(0.0, min(1.0, sc_conf)))

        selfcheck_results[claim.claim_id] = VerificationResult(
            claim_id=claim.claim_id,
            verdict=sc_verdict,
            reason_code=sc_reason,
            candidate_polymorphs=[],
            per_polymorph_verdicts={},
            envelope_bounds={},
            confidence=sc_conf,
        )

    return {
        "numeric_self_consistency": numeric_results,
        "selfcheck_nli": selfcheck_results,
        "nli_scores": nli_scores,
        "numeric_agreements": numeric_agreements,
    }
