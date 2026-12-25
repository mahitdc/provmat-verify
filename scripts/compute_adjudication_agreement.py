"""Compute agreement and Cohen's kappa between human adjudicated_label and tolerance_label."""

from __future__ import annotations

import argparse
import json

from provmat_verify.eval.natural_llm_audit import compute_adjudication_agreement


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute manual adjudication agreement & Cohen's kappa.")
    parser.add_argument("--audit-csv", default="outputs/natural_llm_audit_100.csv")
    parser.add_argument("--output-json", default="outputs/adjudication_agreement.json")
    parser.add_argument("--outputs-dir", default="outputs")
    args = parser.parse_args()

    result = compute_adjudication_agreement(
        audit_csv=args.audit_csv,
        output_json=args.output_json,
        outputs_dir=args.outputs_dir,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
