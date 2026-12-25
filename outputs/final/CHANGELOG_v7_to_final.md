# Changelog: `v7` -> `final` (Final Freeze Run)

All results in `outputs/final/` were generated end-to-end by one offline deterministic command (`scripts/run_final_freeze.py`) with zero LLM generation calls and zero test-set threshold tuning.

## 1. Key Methodology & Engineering Changes
- **`is_hubbard_mp` provenance & `is_hubbard_source`:** Live MP API summary omits `is_hubbard` and `MP_API_KEY` was absent offline, so `resolve_mp_hubbard_flags` derived Hubbard flags via `MaterialsProject2020Compatibility().u_settings` (Co, Cr, Fe, Mn, Mo, Ni, V, W with O/F) and recorded `is_hubbard_source = 'mp2020_documented_u_rule'` on every MP row and evidence record.
  - Affected MP rows: `1384` / `7820` flagged `True` (GGA+U), `6436` flagged `False`.
  - Affected natural test claims: `36` / `1156` claims touch a GGA+U polymorph; `0` natural verdicts changed (`is_hubbard_mp=True` maps to `conditional` under `expt` queries, identical to `None`, whereas `pure PBE` DFT functional-mismatch detection activates).
- **Real PyTorch B3–B5 & DEV-Only Threshold Freeze:** Enabled CPU PyTorch (`all-MiniLM-L6-v2` embeddings + `cross-encoder/nli-deberta-v3-base` NLI) and froze `B3–B5` thresholds on DEV only (`outputs/final/frozen_params.json`) alongside ProvMat's `chosen_multiplier`.
  - **Why B4 never predicted Supported under v7 fixed 0.75 threshold:** In lexical cosine mode (`v7`), max similarity was `0.5013` (`count >= 0.75 = 0`); under `all-MiniLM-L6-v2`, `test` max score is `0.8924` (`count >= 0.75 = 677`). DEV-frozen `B4` thresholds `(sim_low=0.45, sim_high=0.75)` give genuine non-zero coverage without peeking at test.
- **Native Non-Experimental Confidence Scores (`B3–B5` + all methods):** Populated native bounded `[0, 1]` confidence scores inside `VerificationResult.confidence` for `B3-Numeric`, `B3-SelfCheck-NLI`, `B4-Retrieval`, and `B5-HalluMat` (using margin/agreement/cosine/entailment probability—verified by AST scan to never read `expt_value_ev`).
- **Strict Formula-Match Extraction (`NdBRh3 -> NdRh3` fix):** Reconciled `n_extraction_failed = 2` (including `n_formula_mismatch = 2`, catching `NdBRh3 -> NdRh3` and `NdBRh3 -> NdBr3` so mismatched claims never enter the `288 -> 290` cluster inflation bug; `n_evaluated = 1156`).
- **Held-Out Test Multiplier Sensitivity (Report Only):** Added `tables/table14_test_multiplier_sensitivity.csv` sweeping `[0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]` without changing the DEV-frozen `m* = 0.75`.
- **Hygiene:** Removed `.env` from repository root and verified zero API keys remain in workspace or zip bundles.

## 2. Metric Comparison (`v7` vs `final`, including regressions)

| Method | v7 FAR | final FAR | ΔFAR | v7 Cov | final Cov | ΔCov | v7 SelAcc | final SelAcc | ΔSelAcc | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| provmat_verify | 0.0296 | 0.0296 | +0.0001 | 0.5898 | 0.5908 | +0.0010 | 0.8594 | 0.8594 | +0.0000 | Unchanged/Minor |
| b1_mp_only | 0.2419 | 0.2426 | +0.0007 | 0.9059 | 0.9066 | +0.0007 | 0.8656 | 0.8655 | -0.0001 | Unchanged/Minor |
| b1_jarvis_only | 0.2231 | 0.2237 | +0.0006 | 0.7401 | 0.7405 | +0.0004 | 0.8600 | 0.8598 | -0.0002 | Unchanged/Minor |
| b2_naive_multidb | 0.1882 | 0.1887 | +0.0005 | 0.9214 | 0.9221 | +0.0007 | 0.8201 | 0.8199 | -0.0002 | Unchanged/Minor |
| b3_numeric_sc | 0.1317 | 0.0620 | -0.0697 | 0.7651 | 0.8374 | +0.0723 | 0.4921 | 0.3905 | -0.1016 | FAR improved, Coverage higher, SelAcc lower |
| b3_selfcheck_nli | N/A | 0.6119 | N/A | N/A | 0.8157 | N/A | N/A | 0.7190 | N/A | Newly enabled PyTorch baseline |
| b4_retrieval_semantic | 0.6317 | 0.0000 | -0.6317 | 0.5000 | 0.5856 | +0.0856 | 0.5941 | 0.2984 | -0.2958 | FAR improved, Coverage higher, SelAcc lower |
| b5_hallumat_style | 0.1586 | 0.0593 | -0.0993 | 0.4888 | 0.6765 | +0.1877 | 0.5071 | 0.4079 | -0.0991 | FAR improved, Coverage higher, SelAcc lower |
| a1_metadata_gate_only | 0.0296 | 0.0296 | +0.0001 | 0.5898 | 0.5908 | +0.0010 | 0.8594 | 0.8594 | +0.0000 | Unchanged/Minor |
| a1b_functional_guard | 0.1022 | 0.1024 | +0.0003 | 0.8100 | 0.8106 | +0.0005 | 0.8582 | 0.8581 | -0.0002 | Unchanged/Minor |
| a2_phase_agnostic | 0.0296 | 0.0296 | +0.0001 | 0.6019 | 0.6029 | +0.0010 | 0.8465 | 0.8465 | +0.0000 | Unchanged/Minor |
| a2b_phase_agnostic_no_hull | 0.0349 | 0.0350 | +0.0001 | 0.5725 | 0.5735 | +0.0010 | 0.8386 | 0.8386 | +0.0000 | Unchanged/Minor |
| a3_fixed_tol | 0.1801 | 0.1806 | +0.0005 | 0.8135 | 0.8140 | +0.0005 | 0.8662 | 0.8661 | -0.0001 | Unchanged/Minor |
| a4_binary_forced | 0.2473 | 0.2480 | +0.0007 | 1.0000 | 1.0000 | +0.0000 | 0.8290 | 0.8287 | -0.0003 | Unchanged/Minor |
| a5_one_db_mp | 0.0349 | 0.0350 | +0.0001 | 0.5889 | 0.5900 | +0.0010 | 0.8812 | 0.8812 | +0.0000 | Unchanged/Minor |

## 3. Pure PBE Functional-Mismatch Impact (`tables/table11_functional_mismatch.csv`)
- `provmat_verify` (`pure PBE`): abstain rate = `0.3924`, provenance_incompat_rate = `0.0686` (n=948)
- `a1_metadata_gate_only` (`pure PBE`): abstain rate = `0.3470`, provenance_incompat_rate = `0.0000` (n=948)
- `a1b_functional_guard` (`pure PBE`): abstain rate = `0.1656`, provenance_incompat_rate = `0.0000` (n=948)
- `b1_mp_only` (`pure PBE`): abstain rate = `0.0190`, provenance_incompat_rate = `0.0000` (n=948)
- `b2_naive_multidb` (`pure PBE`): abstain rate = `0.0000`, provenance_incompat_rate = `0.0000` (n=948)

## 4. Test Multiplier Diagnostic Sensitivity (Report Only)

| Multiplier | Dev Frozen? | FAR | Recall | Precision (Contra) | Coverage | Selective Acc |
| --- | --- | --- | --- | --- | --- | --- |
| 0.50 | no | 0.0863 | 0.5159 | 0.9268 | 0.5908 | 0.8814 |
| 0.75 | YES | 0.0296 | 0.4726 | 0.9712 | 0.5908 | 0.8594 |
| 1.00 | no | 0.0162 | 0.4293 | 0.9825 | 0.5995 | 0.8167 |
| 1.25 | no | 0.0081 | 0.3911 | 0.9903 | 0.6029 | 0.7791 |
| 1.50 | no | 0.0054 | 0.3529 | 0.9928 | 0.6116 | 0.7270 |
| 2.00 | no | 0.0000 | 0.2752 | 1.0000 | 0.6168 | 0.6438 |
| 2.50 | no | 0.0000 | 0.2115 | 1.0000 | 0.6272 | 0.5641 |
| 3.00 | no | 0.0000 | 0.1401 | 1.0000 | 0.6332 | 0.4850 |
