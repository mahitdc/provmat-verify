"""Baselines B4 (Semantic/Retrieval) and B5 (HalluMat-style hybrid verification)."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Mapping, Optional

import numpy as np

from provmat_verify.baselines.sampling import _parse_sample_numeric, _resolve_nli_label_indices
from provmat_verify.schemas import ClaimRecord, PolymorphRecord, VerificationResult, Verdict

HALLUMAT_DIFFERENCES: list[str] = [
    "Uses offline versioned Materials Project + JARVIS-DFT Parquet snapshots instead of live web/literature RAG.",
    "Evaluates single extracted material-property claims from configured NIM models rather than HalluMatBench's full free-form prompt suite.",
    "Uses SentenceTransformer (all-MiniLM-L6-v2) + CrossEncoder NLI (or lexical similarity + numeric consistency when --skip-nli is passed) instead of proprietary GPT-4 judge prompts.",
]

_TOKEN_RE = re.compile(r"[a-z0-9.+-]+")


def format_db_evidence_text(
    reduced_formula: str,
    records: list[PolymorphRecord],
    prop: str,
) -> list[str]:
    """Render retrieved database records as canonical text snippets for retrieval/semantic scoring."""
    snippets: list[str] = []
    for rec in records:
        sg = rec.space_group_mp if rec.space_group_mp is not None else rec.space_group_jarvis
        sg_str = f"space group {sg}" if sg is not None else "unknown space group"
        if prop == "formation_energy":
            parts = []
            if rec.mp_formation_e is not None:
                parts.append(f"Materials Project formation energy {rec.mp_formation_e:.3f} eV/atom")
            if rec.jarvis_formation_e is not None:
                parts.append(f"JARVIS OptB88vdW formation energy {rec.jarvis_formation_e:.3f} eV/atom")
        else:
            parts = []
            if rec.jarvis_bandgap_mbj is not None:
                parts.append(f"JARVIS TB-mBJ band gap {rec.jarvis_bandgap_mbj:.3f} eV")
            if rec.mp_bandgap_pbe is not None:
                parts.append(f"Materials Project PBE band gap {rec.mp_bandgap_pbe:.3f} eV")
            if rec.jarvis_bandgap_optb88 is not None:
                parts.append(f"JARVIS OptB88vdW band gap {rec.jarvis_bandgap_optb88:.3f} eV")
        if parts:
            snippets.append(f"{reduced_formula} ({sg_str}): " + "; ".join(parts) + ".")
    return snippets


def _lexical_cosine(text_a: str, text_b: str) -> float:
    counts_a = Counter(_TOKEN_RE.findall(text_a.lower()))
    counts_b = Counter(_TOKEN_RE.findall(text_b.lower()))
    if not counts_a or not counts_b:
        return 0.0
    common = set(counts_a.keys()) & set(counts_b.keys())
    dot = sum(counts_a[t] * counts_b[t] for t in common)
    norm_a = math.sqrt(sum(v * v for v in counts_a.values()))
    norm_b = math.sqrt(sum(v * v for v in counts_b.values()))
    return float(dot / (norm_a * norm_b)) if norm_a > 0 and norm_b > 0 else 0.0


def evaluate_b4_retrieval_semantic(
    claims: list[ClaimRecord],
    polymorph_index: Mapping[str, list[PolymorphRecord]],
    sim_high: float = 0.75,
    sim_low: float = 0.45,
    use_pytorch: bool = True,
    embedding_model_name: str = "all-MiniLM-L6-v2",
    precomputed_scores: Optional[dict[str, float]] = None,
) -> tuple[dict[str, VerificationResult], dict[str, float]]:
    """Baseline B4: Embedding cosine similarity of claim text against retrieved DB text."""
    embedder = None
    if use_pytorch and precomputed_scores is None:
        from sentence_transformers import SentenceTransformer  # type: ignore

        embedder = SentenceTransformer(embedding_model_name)

    results: dict[str, VerificationResult] = {}
    scores: dict[str, float] = {}
    snippets_by_cid: dict[str, list[str]] = {}
    claim_texts: dict[str, str] = {}
    unique_texts: list[str] = []
    seen_texts: set[str] = set()

    for claim in claims:
        records = polymorph_index.get(claim.reduced_formula, [])
        snippets = format_db_evidence_text(claim.reduced_formula, records, claim.property)
        snippets_by_cid[claim.claim_id] = snippets
        if not snippets:
            continue
        if precomputed_scores is not None and claim.claim_id in precomputed_scores:
            continue
        ct = claim.quote_span or (
            f"The {claim.property.replace('_', ' ')} of {claim.original_formula} is "
            f"{claim.raw_value} {claim.raw_unit}."
        )
        claim_texts[claim.claim_id] = ct
        if embedder is not None:
            for txt in [ct] + snippets:
                if txt not in seen_texts:
                    seen_texts.add(txt)
                    unique_texts.append(txt)

    emb_map: dict[str, np.ndarray] = {}
    if embedder is not None and unique_texts:
        emb_arr = np.asarray(
            embedder.encode(unique_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
        )
        emb_map = {txt: emb_arr[idx] for idx, txt in enumerate(unique_texts)}

    for claim in claims:
        records = polymorph_index.get(claim.reduced_formula, [])
        snippets = snippets_by_cid[claim.claim_id]
        if not snippets:
            scores[claim.claim_id] = 0.0
            results[claim.claim_id] = VerificationResult(
                claim_id=claim.claim_id,
                verdict="Unverifiable",
                reason_code="B4_DB_MISS",
                candidate_polymorphs=[],
                per_polymorph_verdicts={},
                envelope_bounds={},
                confidence=0.0,
            )
            continue

        if precomputed_scores is not None and claim.claim_id in precomputed_scores:
            max_sim = float(precomputed_scores[claim.claim_id])
        else:
            ct = claim_texts[claim.claim_id]
            if embedder is not None:
                c_emb = emb_map[ct]
                sims = [float(emb_map[snip] @ c_emb) for snip in snippets]
            else:
                sims = [_lexical_cosine(ct, snip) for snip in snippets]
            max_sim = max(sims)

        scores[claim.claim_id] = max_sim
        if max_sim >= sim_high:
            verdict: Verdict = "Supported"
            reason = "B4_HIGH_SIM"
            conf = 0.5 + 0.5 * ((max_sim - sim_high) / max(1.0 - sim_high, 1e-6))
        elif max_sim <= sim_low:
            verdict = "Contradicted"
            reason = "B4_LOW_SIM"
            conf = 0.5 + 0.5 * ((sim_low - max_sim) / max(sim_low, 1e-6))
        else:
            verdict = "Unverifiable"
            reason = "B4_UNCERTAIN_SIM"
            conf = 0.0
        conf = float(max(0.0, min(1.0, conf)))

        results[claim.claim_id] = VerificationResult(
            claim_id=claim.claim_id,
            verdict=verdict,
            reason_code=reason,
            candidate_polymorphs=[r.polymorph_key for r in records],
            per_polymorph_verdicts={},
            envelope_bounds={},
            confidence=conf,
        )
    return results, scores


def score_b5_nli_against_db(
    claims: list[ClaimRecord],
    polymorph_index: Mapping[str, list[PolymorphRecord]],
    b4_scores: dict[str, float],
    use_pytorch: bool = True,
    nli_model_name: str = "cross-encoder/nli-deberta-v3-base",
) -> dict[str, tuple[float, float]]:
    """Compute (db_entail, db_contra) scores once per claim for B5."""
    nli = None
    entail_idx = 0
    contra_idx = 2
    if use_pytorch:
        from sentence_transformers import CrossEncoder  # type: ignore

        nli = CrossEncoder(nli_model_name)
        entail_idx, contra_idx = _resolve_nli_label_indices(nli)

    out: dict[str, tuple[float, float]] = {}
    unique_pairs: list[tuple[str, str]] = []
    pair_to_uid: dict[tuple[str, str], int] = {}
    claim_uids: list[tuple[str, list[int]]] = []
    for claim in claims:
        records = polymorph_index.get(claim.reduced_formula, [])
        snippets = format_db_evidence_text(claim.reduced_formula, records, claim.property)
        if not snippets:
            continue
        claim_text = claim.quote_span or (
            f"The {claim.property.replace('_', ' ')} of {claim.original_formula} is "
            f"{claim.raw_value} {claim.raw_unit}."
        )
        ret_sim = b4_scores.get(claim.claim_id, 0.5)
        if nli is not None:
            uids: list[int] = []
            for snip in snippets:
                p = (snip, claim_text)
                uid = pair_to_uid.get(p)
                if uid is None:
                    uid = len(unique_pairs)
                    pair_to_uid[p] = uid
                    unique_pairs.append(p)
                uids.append(uid)
            claim_uids.append((claim.claim_id, uids))
        else:
            out[claim.claim_id] = (ret_sim, 1.0 - ret_sim)

    if nli is not None and unique_pairs:
        order = sorted(range(len(unique_pairs)), key=lambda idx: len(unique_pairs[idx][0]) + len(unique_pairs[idx][1]))
        sorted_pairs = [unique_pairs[idx] for idx in order]
        sorted_logits = np.asarray(nli.predict(sorted_pairs, batch_size=16, show_progress_bar=False))
        logits = np.empty_like(sorted_logits)
        for pos, orig_idx in enumerate(order):
            logits[orig_idx] = sorted_logits[pos]
        exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
        for cid, uids in claim_uids:
            out[cid] = (float(np.max(probs[uids, entail_idx])), float(np.min(probs[uids, contra_idx])))
    return out


def evaluate_b5_hallumat_style(
    claims: list[ClaimRecord],
    polymorph_index: Mapping[str, list[PolymorphRecord]],
    samples_by_claim: dict[str, list[str]],
    b4_scores: Optional[dict[str, float]] = None,
    numeric_tol: float = 0.25,
    contra_high: float = 0.65,
    sup_low: float = 0.35,
    sup_high: float = 0.65,
    sc_min: float = 0.5,
    use_pytorch: bool = True,
    nli_model_name: str = "cross-encoder/nli-deberta-v3-base",
    precomputed_nli_db: Optional[dict[str, tuple[float, float]]] = None,
) -> dict[str, VerificationResult]:
    """Baseline B5: HalluMat-style hybrid combining retrieval, self-consistency, and semantic/NLI scoring."""
    if b4_scores is None:
        _, b4_scores = evaluate_b4_retrieval_semantic(
            claims, polymorph_index, use_pytorch=use_pytorch
        )

    if precomputed_nli_db is None:
        precomputed_nli_db = score_b5_nli_against_db(
            claims, polymorph_index, b4_scores, use_pytorch=use_pytorch, nli_model_name=nli_model_name
        )

    results: dict[str, VerificationResult] = {}
    for claim in claims:
        records = polymorph_index.get(claim.reduced_formula, [])
        if claim.claim_id not in precomputed_nli_db:
            results[claim.claim_id] = VerificationResult(
                claim_id=claim.claim_id,
                verdict="Unverifiable",
                reason_code="B5_HALLUMAT_DB_MISS",
                candidate_polymorphs=[],
                per_polymorph_verdicts={},
                envelope_bounds={},
                confidence=0.0,
            )
            continue

        # Component 1: Self-consistency fraction on stochastic samples.
        samples = samples_by_claim.get(claim.claim_id, [])
        parsed = [
            v
            for v in (_parse_sample_numeric(s, claim.original_formula, claim.property) for s in samples)
            if v is not None
        ]
        if parsed and claim.norm_value_ev is not None:
            sc_score = float(np.mean([abs(v - claim.norm_value_ev) <= numeric_tol for v in parsed]))
        else:
            sc_score = 0.5

        # Component 2 & 3: Retrieval semantic similarity + NLI against retrieved DB text.
        ret_sim = b4_scores.get(claim.claim_id, 0.5)
        db_entail, db_contra = precomputed_nli_db[claim.claim_id]

        combined_support = 0.4 * sc_score + 0.3 * ret_sim + 0.3 * db_entail
        if db_contra >= contra_high or combined_support < sup_low:
            verdict: Verdict = "Contradicted"
            reason = "B5_HALLUMAT_CONTRADICTED"
            margin = max(
                (db_contra - contra_high) / max(1.0 - contra_high, 1e-6),
                (sup_low - combined_support) / max(sup_low, 1e-6),
                0.0,
            )
            conf = 0.5 + 0.5 * margin
        elif combined_support >= sup_high and sc_score >= sc_min:
            verdict = "Supported"
            reason = "B5_HALLUMAT_SUPPORTED"
            conf = 0.5 + 0.5 * ((combined_support - sup_high) / max(1.0 - sup_high, 1e-6))
        else:
            verdict = "Unverifiable"
            reason = "B5_HALLUMAT_ABSTAIN"
            conf = 0.0
        conf = float(max(0.0, min(1.0, conf)))

        results[claim.claim_id] = VerificationResult(
            claim_id=claim.claim_id,
            verdict=verdict,
            reason_code=reason,
            candidate_polymorphs=[r.polymorph_key for r in records],
            per_polymorph_verdicts={},
            envelope_bounds={},
            confidence=conf,
        )

    return results
