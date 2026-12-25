# Reproducing ProvMat-Verify (v6)

All seeds (`seed: 42`, `split.random_state: 42`, `bootstrap_seed: 42`) and hyperparameters are locked in `configs/default.yaml`.

## 0. Environment & API Keys

**Windows Command Prompt (`cmd.exe`):**
```cmd
cd provmat-verify
set MP_API_KEY=your_materials_project_api_key
set NVIDIA_API_KEY=your_nvidia_nim_api_key
python -m pytest -v
```

**Windows PowerShell:**
```powershell
cd provmat-verify
$env:MP_API_KEY = "your_materials_project_api_key"
$env:NVIDIA_API_KEY = "your_nvidia_nim_api_key"
python -m pytest -v
```

**Linux / Colab Bash:**
```bash
export MP_API_KEY="your_materials_project_api_key"
export NVIDIA_API_KEY="your_nvidia_nim_api_key"
python -m pytest -v
```

## 1. Offline Data Preparation & Zero-Leakage Splits (Strict Order)

`split_matminer.py` runs **first** so `build_snapshots.py` fetches MP structures only for experimental formulas (avoiding 163k full `Structure` downloads):

```bash
python -m provmat_verify.data_prep.split_matminer --data-dir data --outputs-dir outputs
python -m provmat_verify.data_prep.build_snapshots --data-dir data --restrict-to-expt
python -m provmat_verify.data_prep.align_polymorphs --data-dir data
python -m provmat_verify.pipeline.calibrate --data-dir data --outputs-dir outputs
```

Outputs produced:
- `data/dev_expt.parquet`, `data/test_expt.parquet`, `data/test_chemsys.json`, `data/expt_fractional_ood.parquet`
- `data/mp_snapshot.parquet`, `data/jarvis_snapshot.parquet`, `data/db_versions.json`
- `data/aligned_polymorphs.parquet`, `data/pair_classifications.parquet`
- `outputs/calibrated_envelopes.json`, `outputs/ablation_a6_split_comparison.json`, `outputs/data_limitations.json`

## 2. Quick 60-Second End-to-End Smoke Check (Optional)

```bash
python scripts/run_llm_eval.py --split-path data/dev_expt.parquet --smoke --checkpoint-path outputs/checkpoints/smoke_dev.jsonl --skip-nli
```

## 3. Dev-Stage Decision Calibration (No Test Data Touched)

Runs property-stratified multi-model NIM querying on 50 dev materials, selects the smallest decision multiplier with `dev_far <= target_far` AND `dev_coverage >= min_dev_coverage`, and freezes it to `outputs/frozen_params.json`:

```bash
python scripts/run_llm_eval.py --split-path data/dev_expt.parquet --max-items 50 --calibrate-dev-decision --checkpoint-path outputs/checkpoints/dev_calib_responses.jsonl --metrics-csv outputs/dev_llm_eval_metrics.csv --metrics-by-model-csv outputs/dev_llm_eval_metrics_by_model.csv --sensitivity-csv outputs/dev_llm_eval_sensitivity.csv --slices-csv outputs/dev_llm_eval_slices.csv --curves-csv outputs/dev_risk_coverage_curves.csv --evidence-jsonl outputs/dev_evidence_report.jsonl --expt-val-csv outputs/dev_experimental_validation.csv --oracle-json outputs/dev_oracle_footnote.json --claims-csv outputs/dev_llm_eval_claims.csv --audit-csv outputs/dev_audit_100.csv --reason-counts-json outputs/dev_reason_code_counts.json --skip-nli
```

## 4. Held-Out Test Evaluation (Natural LLM Claims)

Uses `outputs/frozen_params.json` unchanged on 120 property-stratified held-out test materials (remove `--skip-nli` when PyTorch NLI scoring is enabled):

```bash
python scripts/run_llm_eval.py --split-path data/test_expt.parquet --dev-path data/dev_expt.parquet --frozen-params-path outputs/frozen_params.json --max-items 120 --checkpoint-path outputs/checkpoints/test_responses.jsonl --skip-nli
```

## 5. Synthetic Controlled Suite (Graded Numeric + Unit/Formula/SG-Invariant/Property Perturbations)

```bash
python scripts/run_controlled_eval.py --split-path data/test_expt.parquet --dev-path data/dev_expt.parquet --frozen-params-path outputs/frozen_params.json
```

## 6. Manual Adjudication Agreement (Cohen's Kappa)

After filling in `adjudicated_label` in `outputs/natural_llm_audit_100.csv`:

```bash
python scripts/compute_adjudication_agreement.py --audit-csv outputs/natural_llm_audit_100.csv
```

## 7. Build All Paper Tables

```bash
python scripts/make_tables.py --outputs-dir outputs
```
