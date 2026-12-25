# Protocol: 10-Split Confirmation of the Repaired MPS Privacy Advantage over SMOTE

**Status:** frozen before any metric is computed on splits 512, 1023, 2024, 3141, 4096, 5555 or 7777. The SHA-256 of this file is in `PROTOCOL.sha256` and in every `run_config.json`. Later changes are logged in `PROTOCOL_DEVIATIONS.md` with a timestamp and a reason.

**Type:** confirmatory. The method, attacks, metrics and endpoint are identical to `../privacy_confirmation_shap/` (its PROTOCOL.md, SHA `970ebe55…`). The result is reported whichever way it goes. MPS here is a classical tensor-network simulation, and no quantum advantage is claimed.

## 1. Units and data roles

- **Splits:** the 10 corrected-Experiment-C split seeds: 42, 102, 256, 512, 1023, 2024, 3141, 4096, 5555, 7777.
- **Generator seeds:** 11, 22 and 33 in every split.
  - Each metric is averaged over the 3 seeds within a split.
  - **The split is the unit of analysis (n = 10).**
- **Data roles:** per split, exactly as in `SCAN_NOTES.md` §2 (`b1_common.load_partitions`):
  - fit / stop / assess = 4,750 / 678 / 1,358 training diabetics;
  - **the test split is never used.**
- **Original splits:** 42, 102 and 256 are 3 of the 10. Their values are those of the earlier study (reproduced exactly in Phase 0), recomputed in the same run.

## 2. Generators (no redesign)

- **Repaired MPS:** the representation `Representation("new")` fitted on fit rows, then the frozen tt_svd selection `cv_select.cross_fit_select`.
  - K = 5 on fit rows; 11 smoothing settings × ranks {1, 2, 4, 8} per bond (704 configurations).
  - Lowest mean fold NLL; ties go to fewer parameters, then grid order.
  - Fold seed = generator seed; sampling `sample(1358, seed)`; decode seed `seed·1000 + 1`.
  - **Re-selection per split and seed by this procedure only.** Nothing is tuned on attack results.
- **SMOTE, Gaussian copula, independent marginal and holdout reference:** exactly `pcs.b1_synthetic_sets`.
- **Canonical MPS-jitter and canonical MPS grid:** from the saved Stage B1 R0 cores, which exist **only for splits 42, 102 and 256**.
  - They are reported descriptively on those 3 splits and enter no test.
  - The saved PFT MPS-jitter sets are not used: their generators saw the stop and assess rows (`SCAN_NOTES.md` §3).

## 3. Metrics (imported from `../privacy_confirmation_shap/pcs.py`, unchanged)

- **Model-based attack:** `pcs.attack_for_set`.
  - Records: the 678 members and 678 non-members.
  - 8 features: d1/d2/d5/d10, counts within τ at the p5/p25/p50 of the holdout DCR, and log-KDE.
  - XGBoost (100 trees, depth 3), 5-fold out-of-fold.
  - Reported: AUC, TPR@1%FPR, and the **permuted-label AUC** (`default_rng(30_000 + 100·split + seed)`) as the chance level.
- **Distance metrics and distance-based MIA:** `pcs.distance_metrics` (members `default_rng(10_000 + split)`, non-members = the assess rows):
  - median DCR;
  - DCR p5;
  - near-copy rate (`frac_below_rr_p5`);
  - exact-copy rate (`exact_match_rate`, at dataset precision);
  - NNDR;
  - distance-MIA AUC (`mia_auc`).
- **Worst-case attack AUC:** per run, `max(model attack AUC, distance-MIA AUC)`, the strongest adversary available.
  - For the holdout reference the distance MIA is undefined (its rows are that attack's non-members), so its worst case is the model attack AUC. This applies only to the descriptive holdout rows.
- **Recorded per repaired-MPS run:**
  - selected smoothing (method, value);
  - selected and used ranks;
  - CV NLL;
  - parameter count;
  - normalisation error.

## 4. Endpoints and tests

**Primary endpoint (one only):** model-based attack AUC, repaired MPS − SMOTE, paired over the 10 splits.
- **Tests:** two-sided paired t-test (9 df), 95% t CI, exact Wilcoxon signed-rank test, Cohen's d_z. Also reported: the number of splits favouring MPS.
- **Confirmed** iff t-test p < 0.05 **and** the mean difference < 0. Otherwise **not confirmed**.

**Secondary family, Holm-corrected** (6 tests, repaired MPS − SMOTE, n = 10, split means):

| # | metric | better |
|---|---|---|
| 1 | attack TPR@1%FPR | lower |
| 2 | distance-MIA AUC (raw) | lower |
| 3 | worst-case attack AUC | lower |
| 4 | median DCR | higher |
| 5 | near-copy rate | lower |
| 6 | exact-copy rate | lower |

Splits with zero variance are handled as in `analyze_pcs.paired`: if all differences are identical and non-zero, p = 0; if all are zero, p = 1.

**Descriptive** (no tests): the holdout reference, Gaussian copula, independent marginal and the canonical MPS on its 3 splits, plus the permuted-label AUC for every method. Each is shown as mean ± SD over splits in every table.

**Pooling rule, pre-specified:**
1. **The 10-split result above is the confirmatory result.** It contains the 3 original splits as 3 of the 10.
2. **Supplementary view:** the same tests on the **7 new splits only** (512 … 7777) are reported as an out-of-sample replication, with no confirmatory claim. They are labelled "new-split view".
3. **No split is ever dropped or selected after results.** A split that crashes is rerun with the same code. If it cannot complete, that is reported as a deviation, never silently omitted.

## 5. Wording

- **"MPS outperformed SMOTE":** only where Holm p < 0.05 in MPS's favour. For the primary endpoint, raw p < 0.05 with mean < 0.
- **"SMOTE outperformed MPS":** in the reverse case.
- **Otherwise "statistically equivalent"**, meaning no significant difference. No formal equivalence (TOST) test is run.
- Privacy results never imply classification, fidelity or utility superiority.

## 6. Run procedure

1. **Smoke:** split 512 × seed 11, written to `smoke/`, for sanity checks only (finite values, n = 1,358 per set, parameter count > 0, normalisation error < 1e-9). Smoke values are not used in the analysis; the full run recomputes them.
2. **Full run:** 10 splits × 3 seeds × all methods.
   - Each split is written to its own part file, `parts/split_<s>.csv`; finished parts are skipped on restart and never overwritten.
   - `OMP_NUM_THREADS=1`.
3. **Outputs:**
   - `run_config.json`;
   - `per_run_privacy.csv`;
   - `per_split_privacy.csv`;
   - `paired_tests.csv` (the columns of `reconciliation/corrected/paired_tests.csv`, plus `statement`);
   - `figures/privacy_by_split.png` (Okabe–Ito, 200 dpi): per-split model attack AUC for the repaired MPS and SMOTE joined by lines, with the holdout reference and the permuted-label chance level as horizontal bands (mean ± SD over splits);
   - `RESULTS.md`.
