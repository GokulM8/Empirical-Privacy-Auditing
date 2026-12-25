# Protocol: Privacy Confirmation (Repaired MPS vs SMOTE) and SHAP Explainability

**Frozen:** 2026-10-26, before any new metric was computed.
- **Only one computation preceded it:** the regeneration check, which *recomputed already-saved* tt_svd distance metrics (`SCAN_NOTES.md` §1).
- SHA-256 is in `PROTOCOL.sha256` and in every `run_config.json`.
- Later changes go to `PROTOCOL_DEVIATIONS.md`.

**What MPS is here:** a classical tensor-network simulation. No quantum-advantage claim is made.

## 1. Designs (from SCAN_NOTES.md §2)

**Privacy: design B1.**
- **Data:** splits 42, 102 and 256 × seeds 11, 22 and 33, giving **9 runs, the primary unit**. A split-level n = 3 sensitivity analysis is reported for every privacy test.
- **Training diabetics:** fit rows (4,750).
- **Real held-out diabetics:** assess rows (1,358).
- **Never-seen diabetics:** stop rows (678).
- **No test rows are used.**
- **Synthetic sets** (1,358 rows each; regenerated exactly, plus the derived MPS-jitter decode):

| Set | Source |
|---|---|
| `repaired_mps` | TT-SVD L3 |
| `mps_jitter` | Canonical R0 levels + in-bin jitter, seed s·1000 + 900 |
| `gaussian_copula` | — |
| `smote` | DF-1 SMOTENC arm |
| `independent_marginal` | Add-0.5 independent product, repaired encoding |
| **`holdout_reference`** | The assess rows themselves |

**SHAP: design PFT.**
- **Data:** the 10 corrected-C splits × generator seeds 11, 22 and 33. The unit is the split, with seeds averaged within a split.
- **Sets:** the PFT ratio-50 and TSTR sets (`pft.ratio_sets`, `pft.tstr_sets`) for smote, mps_jitter, gaussian_copula and ctrl_marginal.
- **`repaired_mps`** on splits 42, 102 and 256 only, from the B1 fit-row TT-SVD models. Augmentation: 3,393 rows, sample seed s, decode s·1000 + 1. TSTR: 6,786 rows, sample s·1000 + 700, decode s·1000 + 701. Smoking comes from `sample_smoking(raw_train, n, s)`.

## 2. Primary endpoint (one only)

**Model-based membership-inference AUC, `repaired_mps` vs `smote`, paired over the 9 runs.**
- **Direction:** lower AUC means less disclosure; 0.5 means no measurable disclosure.
- **Tests:** a two-sided paired t-test, a 95% t CI of the mean difference (repaired − SMOTE), and an exact Wilcoxon signed-rank test.
- **"MPS wins":** p_t < 0.05 **and** a mean difference < 0.
- **Always reported next to it:** each run's permuted-label AUC (the chance level), the holdout reference, and the split-level n = 3 sensitivity analysis.

## 3. The model-based attack (applied identically to all six comparators, every run)

**Pools:**
- members = 678 fit rows (`default_rng(20_000 + split)`);
- non-members = the 678 stop rows.

**Feature space:** the 4 continuous features, standardised with a `StandardScaler` fitted on the members.

**Holdout reference DCR:** the nearest-neighbour distance from each assess row to the fit rows in that space. τ ∈ {its 5th, 25th, 50th percentiles}.

**Attack features** for each pool record x, against the comparator's set S:
- distances to the 1st, 2nd, 5th and 10th nearest rows of S;
- the number of S rows within each τ;
- log Gaussian-KDE density of S at x (`scipy.stats.gaussian_kde`, Scott's rule on S).

**Attacker:** `XGBClassifier(n_estimators=100, max_depth=3, random_state=seed, n_jobs=1)`.

**Evaluation:**
- 5-fold `StratifiedKFold(shuffle=True, random_state=seed)`;
- **out-of-fold ROC-AUC** and **TPR at FPR ≤ 1%** (the largest TPR on the out-of-fold ROC curve with FPR ≤ 0.01);
- **Null:** the same pipeline once per run with labels permuted (`default_rng(30_000 + 100·split + seed)`).

## 4. Secondary families (Holm within each family; unit = run, n = 9, unless stated)

**P1: distance-based metrics, `repaired_mps` vs `smote`,** using the saved, exactly reproduced tt_svd rules:

| Metric | Better |
|---|---|
| `dcr_median` | higher |
| `dcr_p5` | higher |
| `frac_below_rr_p5` (near-copy rate) | lower |
| `exact_match_rate` | lower |
| `\|mia_auc − 0.5\|` (distance-based MIA) | lower |
| `nndr_median` | higher |

**P2: model-based attack, secondary contrasts:**
- `mps_jitter − smote` on attack AUC (lower better) and TPR@1%FPR (lower better);
- `repaired_mps − smote` on TPR@1%FPR.

**S: SHAP** (design PFT; unit = split). Contrasts:
- `+mps_jitter − +smote` (n = 10);
- `+repaired_mps − +smote` (n = 3; it cannot reach exact-Wilcoxon significance, as stated in advance).

Metrics:
- **attribution distance** (lower better);
- **Kendall's τ** with `original` (higher better).

Each is computed for **augmentation** and for **TSTR**, giving 2 × 2 × 2 = 8 tests.

**Descriptive only, not tested:**
- the copula and independent-marginal comparisons in the privacy tables;
- SHAP global importance;
- ctrl_marginal.

## 5. SHAP definitions

**Models:** identical XGBoost (`evaluate()` settings, `random_state` = split seed, `n_jobs=-1` with `OMP_NUM_THREADS=1`):
- `original` (real training data);
- `+gen` (real training data + 3,393 synthetic diabetics; `evaluator.build_augmented`);
- `tstr_gen` (real training non-diabetics + 6,786 synthetic diabetics; `pft.tstr_matrix`).

**Attributions:** exact path-dependent TreeSHAP (`pred_contribs=True`, log-odds) on the **test split's real rows**, which are used **only to explain**. Features: HbA1c, age, glucose, BMI and smoking history.

**Endpoints:**
1. Global importance: mean |SHAP| per feature.
2. Kendall's τ between a model's 5-feature mean-|SHAP| vector and `original`'s.
3. **Attribution distance:** the mean over test rows of the L1 distance between the row's 5 SHAP values under the model and under `original` (the same split).
4. The paired contrasts in Family S.

**Figures** (200 dpi, colour-blind-safe Okabe–Ito palette, `figures/`):
- grouped bar of mean |SHAP|;
- beeswarm (illustrative: split 42, seed 11) for `original`, `+smote` and `+repaired_mps`;
- dependence plots of HbA1c and glucose for those three.

**Interpretation:**
- A smaller distance means "closer to the real-data model's reasoning", not better or more accurate.
- SHAP values are not causal effects.

## 6. Statistics and wording

- **Paired tests:** a paired t-test, a 95% t CI, Cohen's d_z and an exact Wilcoxon test. `paired_tests.csv` uses the columns of `reconciliation/corrected/paired_tests.csv`, plus `statement`.
- **Wording:**
  - "MPS outperformed SMOTE" only where Holm p < 0.05 (raw p for the single primary test) and the direction favours MPS;
  - "SMOTE outperformed MPS" in the reverse case;
  - otherwise "statistically equivalent", meaning no significant difference. **No formal equivalence (TOST) test is run.**
- **No change of metric, threshold, pool or endpoint after results.**
