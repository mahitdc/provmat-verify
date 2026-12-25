# ProvMat-Verify

**Functional-Aware and Polymorph-Resolved Verification for LLM-Generated Material-Property Claims**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Tests](https://img.shields.io/badge/unit%20tests-36%20passing-brightgreen.svg)](tests/)
[![Zero Leakage](https://img.shields.io/badge/data%20split-0%25%20chemsys%20leakage-0ea5e9.svg)](configs/default.yaml)
[![Repository](https://img.shields.io/badge/GitHub-mahitdc%2Fprovmat--verify-181717.svg)](https://github.com/mahitdc/provmat-verify)

<p align="center">
  <img src="assets/provmat_verify_workflow.gif" alt="ProvMat-Verify 4-Stage Pipeline Walkthrough" width="880"/>
</p>

<p align="center">
  <img src="assets/provmat_verify_polymorph_demo.gif" alt="GaP Polymorph Envelope Sweep and 1,156-Claim Benchmark" width="880"/>
</p>

---

## 1. What Is This Project? (Simple Explanation)

Large Language Models (LLMs) often give confident answers about material properties—such as a crystal's **formation energy** ($E_f$, how energetically stable a compound is) or **electronic band gap** ($E_g$, whether it conducts like a metal or insulates like glass). Even small numerical errors can break downstream materials research.

**Why simple database fact-checking fails:**
1. **Unit & formula mix-ups:** An LLM may report energy *per formula unit* (`kJ/mol` or `eV/f.u.`) when `eV/atom` was requested, or drop/swap an element (`NdRh₃` instead of `NdBRh₃`).
2. **Same formula, different 3D crystals (polymorphs):** One formula (like `GaP`) can form multiple stable 3D structures with different band gaps. Merging all shapes into one interval approves wrong values or triggers false alarms.
3. **Physics databases disagree & DFT has known limits:** Materials Project (`MP2020`) and `JARVIS-DFT` (`OptB88vdW`) use different settings and reference states, so their numbers naturally differ slightly—and semilocal DFT systematically underestimates experimental band gaps.

### How ProvMat-Verify Solves It

Instead of forcing every claim into a risky **True / False** guess, **ProvMat-Verify** runs a **deterministic 5-stage, 6-gate pipeline** over offline computational snapshots (with zero runtime access to experimental test answers) and outputs one of **three honest verdicts**:

| Verdict | Meaning in Plain English | When It Fires |
|---|---|---|
| **Supported** | Consistent with physics databases | Claim falls inside calibrated bounds across **every** accessible 3D crystal polymorph |
| **Contradicted** | Clear numerical hallucination or impossible physics | Violates basic physical laws, or falls outside calibrated bounds across **all** accessible polymorphs |
| **Unverifiable** | Refuses to guess when evidence is unsafe | Missing database coverage, vague units (`bare eV`), out-of-scope conditions, conflicting crystal shapes, or values above semilocal DFT band-gap limits |

<p align="center">
  <img src="assets/fig1_architecture.png" alt="ProvMat-Verify Layered System Architecture" width="880"/>
</p>

---

## 2. How the 6 Gates Work (Step by Step)

1. **Stage 1 — Parsing & Normalization (`extract.py`):** Cleans Unicode signs, subscripts, and LaTeX (`\text{}`, `\ce{}`), canonicalizes formulas with `pymatgen`, rejects mismatched formulas (`NdRh₃` / `NdBr₃` vs. `NdBRh₃`), and converts molar/formula-unit values using the *original* atom count (`kJ/mol` ÷ 96.485 ÷ $N_{\text{atoms}}$).
2. **Gate 1 — Physical Invariants (`invariants.py`):** Catches impossible claims immediately (`Eg ∉ [0, 20]` eV, bulk `Ef ∉ [-10, 5]` eV/atom, elemental `|Ef| > 0.02` eV/atom, or invalid crystal-system/space-group pairings → `Contradicted`).
3. **Gate 2 — Ambient-Bulk Scope (`invariants.py`):** Restricts checks to 3D stoichiometric ambient bulk crystals; abstains cleanly (`OUT_OF_SCOPE`) on high pressure/temperature, 2D layers, surfaces, defects, doping, and alloys.
4. **Gate 3 — Unit-Basis Check (`verifier.py`):** Never guesses bare `eV` / `meV` on formation energy (`Unverifiable`).
5. **Gate 4 — Dual-DB Alignment & Stability (`align_polymorphs.py`, `verifier.py`):** Matches offline `Materials Project (2026.09.28)` and `JARVIS-DFT (dft_3d)` records via `pymatgen.analysis.structure_matcher.StructureMatcher` and filters out unstable phases (`e_hull > 0.10` eV/atom).
6. **Gates 5 & 6 — Calibrated Envelopes & Multi-Polymorph Consensus (`calibrate.py`, `verifier.py`):** Applies empirical MP–JARVIS disagreement quantiles (`Q90 = 0.2484` eV/atom for $E_f$, `Q80 = 0.3758` eV for non-metallic semilocal $E_g$) scaled by a development-frozen multiplier (`m* = 0.75` → active tolerances `±0.1863` eV/atom and `±0.2819` eV), guards semilocal band-gap underestimation asymmetrically, and evaluates each crystal polymorph independently before requiring unanimous consensus.

<p align="center">
  <img src="assets/fig2_polymorph_example.png" alt="GaP Polymorph-Resolved Verification Example" width="880"/>
</p>

---

## 3. Main Results (`n = 1,156` Natural LLM Claims, `288` Unseen Chemical Systems)

Evaluated across three open-weight LLMs (**Nemotron-3.5-30B-A3B**, **Poolside Laguna-xs-2.1**, **Gemma-4-26B-A4B**) under a strict chemical-system-disjoint holdout (`0%` train/calibration overlap vs. `29.52%` overlap under random row-wise splitting):

| Method | FAR ↓ (95% CI) | Recall ↑ | Contradicted Precision ↑ | Supported Precision ↑ | FSR ↓ | Coverage | Selective Acc. ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| B1: MP-only (`Jain et al., 2013`) | 0.2426 `[0.1899, 0.2992]` | 0.8382 | 0.8797 | 0.8300 | 0.0650 | 0.9066 | 0.8655 |
| B1: JARVIS-only (`Choudhary et al., 2020`) | 0.2237 `[0.1694, 0.2778]` | 0.6752 | 0.8646 | 0.8477 | 0.0471 | 0.7405 | 0.8598 |
| B2: Naive Multi-DB | 0.1887 `[0.1428, 0.2347]` | 0.7631 | 0.8954 | 0.6927 | 0.1554 | 0.9221 | 0.8199 |
| B3: Numeric Self-Consistency | 0.0620 `[0.0395, 0.0853]` | 0.0904 | 0.7553 | 0.3513 | 0.7223 | 0.8374 | 0.3905 |
| B3: SelfCheck-NLI (`Manakul et al., 2023`) | 0.6119 `[0.5569, 0.6641]` | 0.7643 | 0.7255 | 0.6724 | 0.0484 | 0.8157 | 0.7190 |
| B4: Retrieval Similarity *(diagnostic\*)* | 0.0000 | 0.0000 | — | 0.2984 | 0.6051 | 0.5856 | 0.2984 |
| B5: HalluMat-style (`Vangala et al., 2025`) | 0.0593 `[0.0381, 0.0803]` | 0.0854 | 0.7528 | 0.3636 | 0.5618 | 0.6765 | 0.4079 |
| **ProvMat-Verify (Proposed)** | **0.0296** `[0.0125, 0.0497]` | 0.4726 | **0.9712** | 0.7176 | 0.1083 | 0.5908 | 0.8594 |

*\*Diagnostic B4 emits zero `Contradicted` calls (677 `Supported`, 479 `Unverifiable`), so its 0.00% FAR is non-informative.*

**Key Empirical Findings & Honest Trade-offs:**
- **False accusations & precision:** `2.96%` FAR (`11 / 371` true claims flagged) with `97.12%` contradiction precision at `59.08%` coverage (`683 / 1,156`). At equal `683`-claim coverage, `B1: MP-only` reaches higher selective accuracy (`95.17%` vs. `85.94%`) but ~3× higher FAR (`8.89%` vs. `2.96%`).
- **Formation Energy vs. Band Gap:** High coverage and recall on formation energy (`88.08%` coverage, `78.54%` recall, `97.08%` precision), whereas band-gap verification stays intentionally conservative (`29.98%` coverage, `10.53%` recall, `0.46%` FAR) due to semilocal DFT gap underestimation and absent higher-rung MP `r2SCAN` gap calibration pairs.
- **Polymorph separation:** On a *post-hoc* subset of `225` accessible multi-polymorph claims, separating crystal shapes reduced wrong approvals (`FSR`) from **`18.83%` → `11.69%`** (`FAR` stayed `0.0141` in both) and improved selective accuracy (`82.46%` → `87.90%`).
- **Controlled guard suites:** `100%` abstention on all `1,043` masked out-of-scope (`eV` / `15 GPa`) claims, `100%` recall on `sg_invariant` structural corruptions, and `100%` abstention on `HSE06` / `GW` method-tagged claims across `2,844` controlled claims (`0` verdict changes on untagged natural prompts).

---

## 4. Repository Structure

```text
provmat-verify/
├── assets/                   # README animations (GIFs) & architecture/polymorph figures
├── configs/default.yaml      # Locked seeds, alignment tolerances, and calibration settings
├── data/                     # Offline MP & JARVIS Parquet snapshots, GroupShuffleSplit dev/test splits
├── notebooks/                # Environment check & Stage 2/3 alignment walkthrough notebooks
├── outputs/final/            # Frozen calibration parameters, audit JSONL logs, CSV/MD tables, figures
├── provmat_verify/           # Core Python package (extract, invariants, align, calibrate, provenance, verifier, baselines, eval)
├── scripts/                  # Freeze reproduction, controlled suite, figure & table scripts
├── tests/                    # 36 deterministic unit tests
├── pyproject.toml            # Package install configuration
├── requirements.txt          # Python dependencies
└── reproduce.md              # Step-by-step full pipeline reproduction guide
```

---

## 5. Quickstart & Verification

### Install & Run All 36 Unit Tests (Offline, No API Keys Needed)

```bash
git clone https://github.com/mahitdc/provmat-verify.git
cd provmat-verify
pip install -e ".[dev]"
python -m pytest -v
```

### Reproduce Tables & Figures from Frozen Audit Artifacts

```bash
python scripts/make_tables.py --outputs-dir outputs/final
python scripts/make_figures.py --data-dir data --outputs-dir outputs/final
```

To rebuild database snapshots, run live LLM queries across NVIDIA NIM endpoints, or re-run the frozen benchmark pipeline from scratch, see [`reproduce.md`](reproduce.md). Zero API keys or credentials are included in this repository—set `MP_API_KEY` / `NVIDIA_API_KEY` via environment variables only if re-querying live endpoints.

---

## 6. Authors & Disclosure

- **Mahit Naresh Daswani Chanchlani**\* (`Department of Artificial Intelligence`, MPSTME, SVKM's NMIMS, Mumbai, India)
- **Ruchi Sharma** (`Department of Information Technology`, MPSTME, SVKM's NMIMS, Mumbai, India)

*\*Corresponding author (`mahitnaresh.daswanichanchlani75@nmims.in`). Software refactoring, formatting, and visualization scripting included assistance from Google Gemini, reviewed and validated by the authors.*
