"""Run the synthetic controlled suite (graded numeric + unit/formula/sg_invariant/property perturbations)."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd
import yaml

from provmat_verify.data_prep.align_polymorphs import load_polymorph_index
from provmat_verify.eval.controlled_suite import (
    build_controlled_suite,
    run_controlled_evaluation,
    run_functional_mismatch_evaluation,
)
from provmat_verify.pipeline.calibrate import load_calibrated_envelopes, load_frozen_params
from provmat_verify.pipeline.verifier import verify_claim


def main() -> None:
    parser = argparse.ArgumentParser(description="Run controlled synthetic evaluation suite.")
    parser.add_argument("--split-path", default="data/test_expt.parquet")
    parser.add_argument("--dev-path", default="data/dev_expt.parquet")
    parser.add_argument("--aligned-path", default="data/aligned_polymorphs.parquet")
    parser.add_argument("--envelopes-path", default="outputs/calibrated_envelopes.json")
    parser.add_argument("--frozen-params-path", default="outputs/frozen_params.json")
    parser.add_argument("--config-path", default="configs/default.yaml")
    parser.add_argument("--output-json", default="outputs/controlled_results.json")
    parser.add_argument("--output-csv", default="outputs/controlled_metrics.csv")
    parser.add_argument("--functional-mismatch-csv", default=None)
    parser.add_argument("--reason-counts-json", default="outputs/controlled_reason_code_counts.json")
    parser.add_argument("--max-items", type=int, default=None)
    parser.add_argument("--n-boot", type=int, default=500)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config_path).read_text(encoding="utf-8"))
    index = load_polymorph_index(args.aligned_path)
    envelopes = load_calibrated_envelopes(args.envelopes_path)
    expt_df = pd.read_parquet(args.split_path)

    is_dev_split = Path(args.split_path).resolve() == Path(args.dev_path).resolve()
    if Path(args.frozen_params_path).exists():
        decision_multiplier = float(load_frozen_params(args.frozen_params_path)["chosen_multiplier"])
    elif not is_dev_split:
        raise FileNotFoundError(
            f"Missing frozen parameters file {args.frozen_params_path} for non-dev split '{args.split_path}'. "
            "Run dev decision calibration before evaluating test."
        )
    else:
        decision_multiplier = 1.0

    suite = build_controlled_suite(
        expt_df,
        seed=int(cfg.get("seed", 42)),
        max_per_category=args.max_items,
    )
    report = run_controlled_evaluation(
        suite,
        index,
        envelopes=envelopes,
        config=cfg,
        decision_multiplier=decision_multiplier,
        n_boot=args.n_boot,
    )

    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    rows = []
    for method, metrics in report["main"].items():
        flat = {k: v for k, v in metrics.items() if not isinstance(v, dict)}
        for p_k, p_v in metrics.get("recall_by_perturbation", {}).items():
            flat[f"recall_num_{p_k}"] = p_v
        for t_k, t_v in metrics.get("recall_by_perturbation_type", {}).items():
            flat[f"recall_type_{t_k}"] = t_v
        rows.append({"method": method, **flat})
    pd.DataFrame(rows).to_csv(args.output_csv, index=False)

    reason_counts = dict(
        Counter(
            verify_claim(ex.claim, index, envelopes=envelopes, config=cfg, decision_multiplier=decision_multiplier).reason_code
            for ex in suite
        ).most_common()
    )
    Path(args.reason_counts_json).write_text(json.dumps(reason_counts, indent=2), encoding="utf-8")

    fnm_csv = Path(args.functional_mismatch_csv) if args.functional_mismatch_csv else out_json.parent / "functional_mismatch_metrics.csv"
    fnm_df = run_functional_mismatch_evaluation(
        expt_df=expt_df,
        polymorph_index=index,
        envelopes=envelopes,
        config=cfg,
        decision_multiplier=decision_multiplier,
        max_items=args.max_items,
        n_boot=args.n_boot,
        seed=int(cfg.get("bootstrap_seed", 42)),
    )
    fnm_df.to_csv(fnm_csv, index=False)

    summary_str = ", ".join(f"{k}={v}" for k, v in reason_counts.items()) or "none"
    print(f"[ProvMat-Verify controlled reason codes] {summary_str}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
