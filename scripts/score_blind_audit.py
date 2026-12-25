"""Export a stratified 100-claim blind human audit sheet and compute inter-rater / vs-tolerance Cohen's kappa."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import cohen_kappa_score


def build_blind_audit_sheet(
    claims_csv: str | Path = "outputs/final/llm_eval_claims.csv",
    out_csv: str | Path = "outputs/final/natural_llm_audit_100_blind.csv",
    limit: int = 100,
    seed: int = 42,
) -> pd.DataFrame:
    """Create a model- and property-stratified blind audit CSV with reference expt values and NO verifier labels."""
    df = pd.read_csv(claims_csv)
    eval_df = df[df["extracted_ok"] == True].copy()  # noqa: E712
    if eval_df.empty:
        raise ValueError(f"No extracted claims found in {claims_csv}")

    # Sample evenly across every (model, property) stratum.
    groups = sorted(eval_df.groupby(["model", "property"]), key=lambda kv: kv[0])
    n_groups = len(groups)
    base_n = limit // n_groups
    rem = limit % n_groups

    parts: list[pd.DataFrame] = []
    used_cids: set[str] = set()
    for idx, (_key, gdf) in enumerate(groups):
        take = min(len(gdf), base_n + (1 if idx < rem else 0))
        picked = gdf.sample(n=take, random_state=seed + idx)
        parts.append(picked)
        used_cids.update(picked["claim_id"].astype(str))

    out_sample = pd.concat(parts, ignore_index=True)
    if len(out_sample) < limit:
        leftover = eval_df[~eval_df["claim_id"].astype(str).isin(used_cids)]
        need = min(len(leftover), limit - len(out_sample))
        if need > 0:
            out_sample = pd.concat([out_sample, leftover.sample(n=need, random_state=seed)], ignore_index=True)

    # Shuffle rows so raters do not see contiguous blocks per model or property.
    out_sample = out_sample.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    blind_df = pd.DataFrame(
        {
            "claim_id": out_sample["claim_id"].astype(str),
            "model": out_sample["model"].astype(str),
            "material": out_sample["original_formula"].astype(str),
            "reduced_formula": out_sample["reduced_formula"].astype(str),
            "chemsys": out_sample["chemsys"].astype(str),
            "property": out_sample["property"].astype(str),
            "llm_raw_response": out_sample["greedy_reply"].astype(str),
            "extracted_raw_value": out_sample["raw_value"],
            "extracted_raw_unit": out_sample["raw_unit"].astype(str),
            "extracted_norm_value_ev": out_sample["norm_value_ev"],
            "expt_reference_value_ev": out_sample["expt_value_ev"],
            "reference_unit": out_sample["property"].map(
                lambda p: "eV/atom" if str(p) == "formation_energy" else "eV"
            ),
            "rater1_label": "",
            "rater2_label": "",
            "human_extraction_correct": "",
            "human_notes": "",
        }
    )

    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    blind_df.to_csv(out_path, index=False)
    return blind_df


def _kappa_pair(y_a: list[str], y_b: list[str]) -> tuple[float, float, list[str]]:
    agree = float(sum(a == b for a, b in zip(y_a, y_b)) / len(y_a))
    labels = sorted(set(y_a) | set(y_b))
    kappa = 1.0 if len(labels) <= 1 else float(cohen_kappa_score(y_a, y_b, labels=labels))
    return agree, kappa, labels


def score_blind_audit(
    blind_csv: str | Path = "outputs/final/natural_llm_audit_100_blind.csv",
    claims_csv: str | Path = "outputs/final/llm_eval_claims.csv",
    out_json: str | Path = "outputs/final/blind_adjudication_agreement.json",
) -> dict[str, Any]:
    """Compute inter-rater Cohen's kappa and human-vs-tolerance Cohen's kappa."""
    blind_df = pd.read_csv(blind_csv)
    claims_df = pd.read_csv(claims_csv)
    merged = blind_df.merge(
        claims_df[["claim_id", "ground_truth_verdict"]],
        on="claim_id",
        how="left",
    )

    def _clean(col: str) -> pd.Series:
        if col not in merged.columns:
            return pd.Series([""] * len(merged), index=merged.index)
        return merged[col].fillna("").astype(str).str.strip()

    r1 = _clean("rater1_label")
    r2 = _clean("rater2_label")
    gt = _clean("ground_truth_verdict")

    summary: dict[str, Any] = {"n_sheet_rows": int(len(merged))}

    both_mask = (r1 != "") & (r2 != "")
    if int(both_mask.sum()) >= 2:
        y1 = r1[both_mask].tolist()
        y2 = r2[both_mask].tolist()
        agree, kappa, labels = _kappa_pair(y1, y2)
        summary["inter_rater"] = {
            "status": "COMPUTED",
            "n": int(both_mask.sum()),
            "labels": labels,
            "percent_agreement": agree,
            "cohens_kappa": kappa,
        }
    else:
        summary["inter_rater"] = {
            "status": f"NOT_AVAILABLE: need >=2 rows with both rater1_label and rater2_label filled (found {int(both_mask.sum())}).",
            "n": int(both_mask.sum()),
        }

    for rater_col, s_ser in (("rater1_vs_tolerance", r1), ("rater2_vs_tolerance", r2)):
        m = (s_ser != "") & (gt != "")
        if int(m.sum()) >= 2:
            agree, kappa, labels = _kappa_pair(s_ser[m].tolist(), gt[m].tolist())
            summary[rater_col] = {
                "status": "COMPUTED",
                "n": int(m.sum()),
                "labels": labels,
                "percent_agreement": agree,
                "cohens_kappa": kappa,
            }
        else:
            summary[rater_col] = {
                "status": f"NOT_AVAILABLE: fewer than 2 filled rows in {rater_col.split('_')[0]} (found {int(m.sum())}).",
                "n": int(m.sum()),
            }

    consensus_mask = both_mask & (r1 == r2) & (gt != "")
    if int(consensus_mask.sum()) >= 2:
        agree, kappa, labels = _kappa_pair(r1[consensus_mask].tolist(), gt[consensus_mask].tolist())
        summary["consensus_vs_tolerance"] = {
            "status": "COMPUTED",
            "n": int(consensus_mask.sum()),
            "labels": labels,
            "percent_agreement": agree,
            "cohens_kappa": kappa,
        }

    out_path = Path(out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Export or score the stratified 100-claim blind audit sheet.")
    parser.add_argument("--export", action="store_true", help="Export blind CSV without automated verifier labels.")
    parser.add_argument("--claims-csv", default="outputs/final/llm_eval_claims.csv")
    parser.add_argument("--blind-csv", default="outputs/final/natural_llm_audit_100_blind.csv")
    parser.add_argument("--out-json", default="outputs/final/blind_adjudication_agreement.json")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.export:
        df = build_blind_audit_sheet(args.claims_csv, args.blind_csv, limit=args.limit, seed=args.seed)
        print(f"Exported {len(df)} blind audit rows to {args.blind_csv}")
    else:
        res = score_blind_audit(args.blind_csv, args.claims_csv, args.out_json)
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
