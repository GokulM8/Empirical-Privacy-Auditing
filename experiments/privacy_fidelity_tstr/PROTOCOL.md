# Protocol: Privacy, Fidelity and TSTR Evaluation of MPS-QCBM vs SMOTE

**Frozen:** 2026-10-26, before any privacy, fidelity or TSTR metric was computed.
- Its SHA-256 is recorded in every `run_config.json`.
- Changes go to `PROTOCOL_DEVIATIONS.md` with a timestamp; nothing here is edited after freezing.

**What was examined before writing:** the scan checks in `SCAN_NOTES.md`, i.e. the SMOTE hash and MPS reproduction checks. No outcome metric of this study was computed.

**What MPS-QCBM is here:** a classical tensor-network (MPS) simulation. No quantum-advantage claim is made.

## 1. Data and leakage rule

- **Splits:** the 10 corrected-C splits (42, 102, 256, 512, 1023, 2024, 3141, 4096, 5555, 7777), reproduced with `prepare_data.load_raw_train_test(seed)`.
- **Generator seeds:** 11, 22 and 33 per split, matching the saved corrected-C jobs.
- **Fitting:** every generator and every fitted transform (scalers, copula) uses **training rows only**.
- **Test rows are used only as evaluation data:**
  - the TSTR/TRTR classifier test set;
  - the **non-member** set of the membership-inference test.

  They are never fitted on.
- **Privacy** is measured against **training diabetics**.
- **MPS:** the saved `model.pkl` files are used as they are; nothing is retrained.

## 2. Generators

`r` is the augmentation ratio (30, 40 or 50); `n_r = int(6786·r/100)`, i.e. 2,035 / 2,714 / 3,393.

| Generator | Privacy and fidelity sets (n_r rows) | TSTR set (n_min = 6,786 rows; fresh) |
|---|---|---|
| `mps_grid` | Saved `synthetic/mps_m{r}.csv`, unchanged. A fresh draw `rce.mps_samples(model, n_r, gen, minmax)` must equal it (atol 1e-12); otherwise the job fails. | `rce.mps_samples(model, n_min, gen·1000 + 700, minmax)` |
| `mps_jitter` | The **same grid levels** as `mps_grid`. Values are level + U(−0.5, 0.5) (`default_rng(gen·1000 + r + 900)`), clipped to [0, 15], divided by 15, then inverse MinMax. This is **uniform within each quantisation bin; see `PROTOCOL_DEVIATIONS.md` D1.** | The TSTR `mps_grid` levels, jittered with `default_rng(gen·1000 + 700 + 900)` |
| `smote` | Regenerated: `evaluator.matched_smote(x_train, y_train, n_r, gen, standardize=True)`; synthetic rows only (hash-verified, `SCAN_NOTES.md` §2) | `matched_smote(x_train, y_train, n_min, gen, standardize=True)`, synthetic rows only. **SMOTE needs real anchors**, so all real training diabetics are used as anchors and then **dropped** from the TSTR training set. |
| `ctrl_uniform` | Saved `ctrl_uniform_m{r}.csv` | `rce.uniform_control(n_min, gen·1000 + 700, minmax)` |
| `ctrl_marginal` | Saved `ctrl_marginal_m{r}.csv` | `rce.marginal_control(n_min, gen·1000 + 700 + 500, minmax, encoded_minority)` |
| `gaussian_copula` | **Self-written** (the `copulas` package is not installed), fitted on the training diabetics' 4 continuous features. Fit: average ranks u = rank/(n+1), z = Φ⁻¹(u), R = corr(z). Sample: z ~ N(0, R) via Cholesky, u = Φ(z), x = the linearly interpolated empirical quantile of each feature. Values stay inside the training range; discrete features such as HbA1c can take interpolated values. Seed `default_rng(gen·1000 + r + 800)`. | The same fit, `default_rng(gen·1000 + 700 + 800)` |

- **Smoking:** for MPS (grid and jitter), the copula and both controls it comes from `evaluator.sample_smoking(raw_train, n, gen)`, as in the runner. SMOTENC generates its own.
- **Feature space:** every synthetic set enters `evaluator.synthetic_feature_frame(…, "independent")`, i.e. raw clinical units, the same as corrected C.

## 3. Track E: privacy (primary endpoint here)

**Distance space:** distances use the 4 continuous features, standardised with a `StandardScaler` fitted on the **training diabetics**; smoking is ignored. Computed at each r for every split × generator seed × generator.

| Metric | Definition | Better |
|---|---|---|
| `dcr_median` | Median Euclidean distance from each synthetic row to its nearest training diabetic | higher |
| `dcr_p5` | 5th percentile of that distance | higher |
| `frac_below_rr_p5` | Fraction of synthetic rows whose DCR is below q, the 5th percentile of the leave-one-out nearest-neighbour distance among training diabetics (the second-nearest neighbour when the nearest is the row itself; duplicates give 0) | lower |
| `nndr_median` | Median of d₁/d₂ (nearest over second-nearest training-diabetic distance; d₂ = 0 is defined as 1.0) | higher |
| `exact_match_rate` | Fraction of synthetic rows whose 4 continuous features, rounded to dataset precision (HbA1c 1, age 2, glucose 0, BMI 2 decimals), equal some training diabetic's | lower |
| `mia_auc` | Members: 1,696 training diabetics sampled with `default_rng(10_000 + split)`. Non-members: all 1,696 test diabetics. Score = −(distance to the nearest synthetic row). AUC of members vs non-members. | \|AUC − 0.5\| lower |

**PRIMARY ENDPOINT (the only one):** `dcr_median` at r = 50, **`mps_jitter` vs `smote`**.
- **Unit:** split; each split is averaged over its 3 generator seeds, giving n = 10.
- **Tests:** a two-sided paired t-test, a 95% t CI of the mean difference (`mps_jitter − smote`), and an exact Wilcoxon signed-rank test.
- **Noise-control sanity check (prespecified):**
  - **S1 (required):** `ctrl_uniform` has the highest split-mean `dcr_median` at r = 50 among all six generators on at least 9 of 10 splits. This confirms the metric's orientation.
  - **S2 (reported):** the relative position ρ = (`mps_jitter` − `smote`) / (`ctrl_uniform` − `smote`), averaged over splits. **If ρ ≥ 0.8, RESULTS states explicitly that MPS's privacy sits next to uniform noise.**
- **"MPS wins the primary endpoint"** only if p_t < 0.05, the mean difference is > 0, **and** S1 holds.
- **A privacy result alone is never reported as an overall win.** It is always reported next to its TSTR utility.

**Secondary family E** (Holm within the family). Contrasts `mps_jitter − smote` and `mps_grid − smote`, for:
- `dcr_median` at r = 30 and 40;
- `mps_grid` `dcr_median` at r = 50 (that contrast only);
- `dcr_p5`, `frac_below_rr_p5`, `nndr_median`, `exact_match_rate` and `mia_auc` (as |AUC − 0.5|), all at r = 50.

## 4. Track D: fidelity (secondary)

At r = 50, each generator's synthetic set is compared with **all training diabetics**, on the 4 continuous features. These are the features the MPS models; smoking is excluded so that SMOTENC's preserved smoking link is not compared with an independently drawn one.

| Metric | Definition | Better |
|---|---|---|
| `wasserstein_std_mean` | Mean over features of the 1-D Wasserstein distance, divided by the feature's training-diabetic SD | lower |
| `js_mean` | Mean over features of the JS distance (20-bin histograms on the real range; `evaluate_generation.metrics`) | lower |
| `corr_diff_pearson` | Mean \|Δ\| of the Pearson correlation matrix (`evaluate_generation.metrics`) | lower |
| `corr_diff_spearman` | The same for Spearman correlation (new) | lower |
| `mmd2` | RBF MMD² on standardised features (`evaluate_generation.metrics`; 1,000-row bounded estimate) | lower |
| `unique_fraction` | Unique synthetic rows / n (`evaluate_generation.metrics`) | descriptive only (not tested) |
| `discriminator_auc` | 5-fold stratified CV, XGBoost (100 trees, n_jobs = 1, random_state = gen), synthetic vs an equal-size random subset of training diabetics (`default_rng(20_000 + 100·split + gen)`), standardised features. Mean AUC. | \|AUC − 0.5\| lower |
| `cluster_mix_dev` | k-means (k = 4, random_state = 0, n_init = 10) on pooled standardised real + synthetic rows. Mean over clusters of \|synthetic share in cluster − overall synthetic share\|. | lower |
| `silhouette` | Silhouette of that clustering, on 5,000 pooled rows (`default_rng(30_000 + 100·split + gen)`) | descriptive only |

**Family D** (Holm): contrasts `mps_jitter − smote`, `mps_grid − smote` and `mps_jitter − gaussian_copula`, for the 7 tested metrics.

## 5. Track B: TSTR (secondary; the key utility test)

- **Training set:** **all real training non-diabetics + n_min = 6,786 synthetic diabetics** (§2, TSTR column). The real training diabetics are **excluded**.
- **Reference ceiling (TRTR):** the same classifier trained on the real training set (all rows).
- **Test set:** that split's untouched test set.

**Classifiers:**
- **Primary:** `evaluator.evaluate`, i.e. XGBoost with 100 trees, logloss, `random_state` = split seed and **threshold 0.5**.
- **Secondary:** logistic regression (`StandardScaler` + `LogisticRegression(max_iter=5000)`, fitted on the same matrix, threshold 0.5).

**Metrics:** F1, precision, recall, ROC-AUC, PR-AUC and Brier score.

**Family B-XGB** (Holm): contrasts
- `mps_jitter − smote`;
- `mps_grid − smote`;
- `mps_jitter − gaussian_copula`;
- `mps_jitter − ctrl_uniform`, `mps_grid − ctrl_uniform`, `smote − ctrl_uniform` and `gaussian_copula − ctrl_uniform`;

each on F1, PR-AUC and ROC-AUC, with higher being better. **Family B-LR:** the same contrasts with logistic regression, Holm within B-LR. Precision, recall and Brier are descriptive.

## 6. Statistics and reporting

**Tests:** the unit is the split (n = 10), with each split averaged over its 3 generator seeds. Each contrast gets a paired t-test, a 95% t CI, Cohen's d_z and an exact Wilcoxon test. `paired_tests.csv` uses the same columns as `reconciliation/corrected/paired_tests.csv`.

**Wording per contrast and metric:**

| Condition | Statement |
|---|---|
| Holm p < 0.05 **and** the direction favours MPS | "MPS outperformed SMOTE" |
| Holm p < 0.05 **and** the direction favours SMOTE | "SMOTE outperformed MPS" |
| Otherwise | "statistically equivalent" — **meaning no significant difference; no formal equivalence (TOST) test was run** |

**What else is reported:** where `ctrl_uniform` and `gaussian_copula` sit relative to MPS and SMOTE, and the run's limitations: one dataset, a classical simulation, and distance-based membership inference only.

## 7. Execution

1. **Smoke run** on one split × one generator seed (split 42, gen 11), into `smoke_20261026/`, inspected for sanity before the full run.
2. **Full run** of all 10 × 3 jobs, with 1 thread per worker (`OMP_NUM_THREADS=1`).
3. **No commits.**
