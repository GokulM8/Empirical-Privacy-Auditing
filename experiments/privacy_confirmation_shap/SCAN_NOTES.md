# Scan Notes: Privacy Confirmation and SHAP (Phase 0)

**Date:** 2026-10-26

**Repository state:** HEAD `f5cee21`. The same 5 earlier-gate modifications as before; no other tracked changes.

## 1. Existing privacy designs

| | privacy_fidelity_tstr (PFT) | tt_svd Gate C privacy diagnostic |
|---|---|---|
| Splits × seeds | 10 corrected-C splits × generator seeds 11, 22, 33 | **B1 splits 42, 102, 256 × seeds 11, 22, 33 (9 runs)** |
| Generators fitted on | All 6,786 training diabetics of the split | **B1 fit rows only** (4,750 training diabetics) |
| Members / non-members (distance MIA) | 1,696 training diabetics (`default_rng(10_000 + split)`) / the 1,696 **test** diabetics | 1,358 fit rows (`default_rng(10_000 + split)`) / the 1,358 **assess** rows (real held-out training diabetics) |
| Synthetic n | 3,393 (r = 50) | 1,358 |
| Comparators | mps_grid, mps_jitter, smote, ctrl_uniform, ctrl_marginal, gaussian_copula | tt_L3_repaired, tt_L1_old_grid, canonical_mps_R0 (grid decode), gaussian_copula, smote, independent_product, holdout reference (the assess rows) |
| **Repaired MPS present?** | **No.** It was never fitted on full training sets. | **Yes** |
| Per-run values saved? | Yes: `per_run_privacy.csv` (540 rows) | Yes: `gate_C_20261026/privacy_diagnostics.csv` (63 rows). The synthetic sets were **not** saved. |

Further details of the tt_svd design:
- **Distance rules:** standardised on fit rows; near copy = DCR < the real-to-real leave-one-out 5th percentile; exact = equal at dataset precision.
- **SMOTE:** the DF-1 arm (`run_df1.arm_samples("smote")`): SMOTENC with fit-row minority anchors plus all training majority rows; synthetic rows only.

**Exact regeneration of the tt_svd sets** from saved artifacts and the original functions and seeds:
- deterministic cross-fitted TT-SVD (`cv_select`) on the fit rows;
- saved R0 cores;
- seeded sampling.

**Verified:** recomputed distance metrics equal the saved per-run values for **all 45 run × method combinations** (repaired MPS, SMOTE, copula, independent product and the holdout reference). The maximum absolute difference is **9.9e-17**. The stop condition does not apply.

**There is no "canonical MPS-jitter" set in the tt_svd design.** It is derived, without retraining, from the same saved R0 levels by jitter-decoding inside the grid bins (`representation.OldGrid(jitter=True)`; seed seed·1000 + 900). This is a new decode of an existing model, not a new generator.

## 2. Consequences for this study

- **The primary endpoint (repaired MPS vs SMOTE) can only use the tt_svd design.** That gives 9 runs, which come from 3 splits.
  - Runs within a split share their data.
  - On splits 42 and 256, all 3 seeds selected the same TT model, so runs differ only in sampling and fold assignment.
  - The **run (n = 9) is used as the unit**, as the brief specifies ("paired over the available runs"). A **split-level (n = 3) sensitivity analysis** is reported alongside it.
- **The model-based attack needs non-members seen by no generator, plus a real "holdout reference" synthetic set.** Within the tt_svd data:
  - **non-members = the 678 stop rows**, which were never used by TT, R0, the copula or SMOTE;
  - **members = 678 fit rows** (`default_rng(20_000 + split)`);
  - **holdout-reference S = the 1,358 assess rows** (real patients outside both pools);
  - every generator's S is its 1,358-row set.
  - **The test split is not used.**
- **The repaired MPS cannot appear in a 10-split SHAP design** without new training, which is forbidden. For SHAP:
  - the PFT sets (10 splits) give original, +smote, +mps_jitter, +gaussian_copula and +ctrl_marginal;
  - **+repaired_mps uses splits 42, 102 and 256 only**, with its B1 fit-row models. That model saw 70% of the training diabetics, while the others saw all of them; this is a confound to state;
  - **the repaired-vs-SMOTE SHAP test therefore has n = 3** and cannot reach significance with an exact Wilcoxon test (minimum p = 0.25).

## 3. Classifier and SHAP tooling

- **Classifier:** `evaluate_downstream_fixed.evaluate()` uses `XGBClassifier(n_estimators=100, random_state=seed, eval_metric="logloss", n_jobs=-1)`, threshold 0.5. In C/PFT mode, seed = split seed.
  - For SHAP the identical constructor is fitted on identical matrices.
  - Its predictions are checked to equal the `evaluate()` path.
  - `OMP_NUM_THREADS=1` keeps it deterministic.
- **`shap` is installed.** Attributions are computed with **XGBoost's built-in exact TreeSHAP**, `Booster.predict(pred_contribs=True)`, the tree path-dependent algorithm. **No background sample is needed.**
  - Values are in log-odds (margin) space.
  - Each row's contributions plus the bias equal the model margin (tested).
  - The plots are drawn with matplotlib using a colour-blind-safe palette.

## 4. Earlier context (not re-derived)

- **PFT:** MPS-jitter beats SMOTE on distance privacy (Holm p < 1e-8), while SMOTE beats MPS on fidelity and TSTR PR-AUC/ROC-AUC.
- **tt_svd:** the repaired MPS sits at the holdout level (median DCR 0.185 against 0.179), as does the copula (0.185). SMOTE is below it (0.093).
