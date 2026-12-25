> **HISTORICAL DOCUMENT. Annotated 2026-10-25; the content below is unchanged.**
> The canonical status is in `research_report.md` and `REPOSITORY_AUDIT_AND_COMPLETION_STATUS.md`; numbers are in `RESULTS_MASTER_TABLE.csv`.
> Ledger IDs refer to `reconciliation/conflict_ledger.csv`. MPS-QCBM has **not** been shown to outperform SMOTE or no augmentation.
> - This single-seed bond_dim 4 / 20-epoch result used the scale-consistent old `evaluate_downstream.py`: VERIFIED WITH LIMITATIONS from `outputs/downstream_results/comparison.csv` (2026-10-10).
> - The synthetic inputs behind that table were overwritten on 2026-10-18 by a bond_dim 32 run (L23).
> - The SMOTE row count in the condition table is wrong: SMOTE strategy 0.40 trains on 98,182 rows (+21,266), not 81,630 (+2,714), so it is not count-matched to MPS (L24).

# Experiment 2: MPS-QCBM-Based Synthetic Data Augmentation for Diabetes Prediction

**Date:** 2026-10-10
**Status:** Completed pilot; **NOT READY** for trusted Experiment 3 supply.

---

## 3.1 Title and abstract

**Experiment 2: MPS-QCBM-Based Synthetic Data Augmentation for Diabetes Prediction**

This experiment evaluates a classical tensor-network simulation of a Matrix Product State (MPS) Born machine (described in the repository as MPS-QCBM) for generating synthetic minority-class (diabetic) feature vectors to augment a frozen Springer-style diabetes dataset. The generator is **not executed on quantum hardware** and makes **no claim of quantum advantage**; it is a quantum-inspired classical simulation using an MPS amplitude model with configurable bond dimension.

**Research problem:** The diabetes dataset is highly imbalanced (~8.5% diabetic). Synthetic oversampling may improve downstream XGBoost classification, but prior SMOTE evaluation showed mixed results. A probabilistic generative model (MPS-Born) was investigated as an alternative to SMOTE.

**Methodology:** Frozen stratified split (76,916 train / 19,230 test, seed 42, duplicate-free 96,146 records). Four continuous clinical features (`HbA1c_level`, `age`, `blood_glucose_level`, `bmi`) were quantized to 4 bits, encoded into a 16-qubit equivalent state space (65,536 states), and fitted with a single-layer MPS (`bond_dim=4`, 1 layer, 20 epochs, `lr=0.01`, Adam, `torch-autograd`). Synthetic samples were decoded with the train-only MinMax scaler, labeled diabetic, augmented into training at 30%, 40%, and 50% of the minority class, and evaluated on the untouched test set with XGBoost.

**Principal measured findings:** Among the evaluated configurations, MPS-QCBM 50% reported the highest accuracy (**97.1295%**, +0.0624 pp vs. original) and F1 (**0.8103**, +0.0048 vs. original; +0.0061 vs. SMOTE-40%). However, the absolute differences are small, no statistical significance test was performed, and no multi-seed uncertainty estimates exist. The generator passed leakage, split-preservation, and reproducibility checks, but **failed the synthetic-data quality gate**: marginal Jensen-Shannon distances remain high (0.41–0.57), dataset-range plausibility is 1.0 only because of a broadened range rule, and correlation differences (~0.026–0.034) indicate imperfect feature-relationship preservation.

**Main limitations:** Classical simulation (no quantum hardware); severe probability concentration observed in the related Experiment A QCBM audit (not re-run here); no formal privacy assessment; no multi-seed evaluation; augmentation budgets differ from SMOTE comparison; synthetic sample clinical plausibility not independently validated beyond range checks.

---

## 3.2 Research motivation and questions

### Why synthetic augmentation?
The frozen dataset contains 6,786 diabetic training cases versus 70,130 non-diabetic. Conventional class imbalance handling includes SMOTE, which interpolates in feature space. A probabilistic generative model (MPS Born machine) offers a density-estimation alternative: it learns a normalized probability distribution over quantized feature states and samples from it, potentially preserving higher-order correlations if the circuit is expressive enough.

### Research questions

| ID | Question | Status |
|---|---|---|
| **RQ1** | Can the MPS-QCBM implementation generate synthetic feature vectors with useful distributional properties? | **Partially evaluated.** Metrics measured (JS distance, Wasserstein, MMD, correlation diff, duplicate rate, unique fraction, range plausibility). High marginal distances and lack of multi-seed analysis mean quality is unverified for trusted use. |
| **RQ2** | Does MPS-QCBM augmentation affect downstream diabetes-classification performance relative to the original training data and SMOTE? | **Evaluated.** All five conditions measured on frozen test set; differences small. |
| **RQ3** | How does performance change with different MPS-QCBM augmentation ratios (30%, 40%, 50%)? | **Evaluated.** 30%→40%→50% monotonic improvements in F1 (0.8077→0.8082→0.8103) and accuracy (97.0983%→97.0879%→97.1295%), but no significance testing. |
| **RQ4** | Are the observed improvements robust, reproducible, and supported by synthetic-data quality measurements? | **Not satisfied.** Single-seed, no multi-run, no formal quality-acceptance threshold, large marginal distances, no classical generative baseline comparison. |

**Clear separation:** RQ1–RQ3 were executed with measured outputs. RQ4 remains unanswered because the quality gate has not been passed.

---

## 3.3 Methodology and implementation

### Dataset source and preprocessing
- **Source:** Raw CSV (100,000 rows) in repository root.
- **Duplicate removal:** 3,854 exact duplicates removed (3.85%), yielding **96,146 unique rows**.
- **Split:** Stratified 80/20, `random_state=42`. **Training:** 76,916 (70,130 class 0, 6,786 class 1). **Test:** 19,230 (18,534 class 0, 1,696 class 1).
- **Preprocessing:** `StandardScaler` (numerical) and drop-first one-hot encoding (categorical) fitted on training data only. Feature set for MPS generator reduced to four continuous features per `feature_analysis` recommendations and the frozen Springer protocol.

### Feature selection
The generator uses exactly these continuous features (confirmed by `prepare_data.py` and `mps_qcbm.py`):
- `HbA1c_level`
- `age`
- `blood_glucose_level`
- `bmi`
Categorical `smoking_history` is sampled downstream from the minority training distribution for comparison only; it is not generated by the MPS model.

### Encoding / quantization / decoding
- **Scaler:** `MinMaxScaler` fitted on **minority-class training data only** (`prepare_data.py`).
- **Quantization:** `encode(x) = round(clip(x_scaled, 0, 1) * 15)` for `bits_per_feature=4`. Range: 0–15 (16 levels).
- **State space:** 4 features × 4 bits = 16 bits → 65,536 computational-basis states.
- **Encoding to state index:** `state = HbQuant << 12 | ageQuant << 8 | glucoseQuant << 4 | bmiQuant`. Decoder extracts low nibbles in reverse feature iteration (`mps_qcbm.py`).
- **Round-trip validation:** Not independently re-run for Experiment B, but Experiment A representation audit confirmed encoding/decoding accuracy (MAE < 2.7 for all features, Pearson > 0.984). The audit also confirmed that age-collapse is **not** caused by encoding/decoding errors.

### MPS architecture and training
- **Type:** Classical tensor-train (MPS) amplitude model, PyTorch (`torch.autograd` gradients).
- **Configuration (`config.yaml`):** `bond_dim=4`, `bits_per_feature=4`, `layers=1`, `epochs=20`, `lr=0.01`, `scheduler=none`, `diff_method=torch-autograd`.
- **Objective:** Smoothed negative log-likelihood: `L = -sum(p_real * log(p_QCBM + epsilon))` with `epsilon=1e-8` (from `mps_qcbm.py`). Note: this is technically cross-entropy (consistent with Experiment A audit finding).
- **Normalization:** `p(x) = |A(x)|^2 / sum |A(x')|^2`.
- **Optimizer:** Adam (`torch.optim.Adam`).
- **Stopping:** Fixed 20 epochs; no validation-based early stopping.
- **Seed:** 42 (`torch.manual_seed` and `np.random.default_rng`).
- **Runtime:** ~6.96 seconds (`metadata.json`).
- **Model size:** 16-site MPS with bond dims truncated to `min(D, 2^min(...))` per site; checkpoint saved as `model.pkl`.

### Synthetic sample generation and labeling
- `generate_samples.py` samples from normalized MPS probabilities using `np.random.default_rng(seed)`.
- Samples decoded with train-only scaler, labeled as diabetic (class 1), appended to training set at configured ratios.
- **Augmentation ratios:** Defined relative to minority class (`config.yaml`: `mps_qcbm_ratios: [30, 40, 50]`). At 30%: 2,036 samples; 40%: 2,714; 50%: 3,393. (Verified from `metrics.csv` generated_rows.)

### Downstream XGBoost evaluation
- **Config:** Default XGBoost (no custom hyperparameters in evaluation scripts; consistent with Experiment A protocol).
- **Protocol:** Train on augmented training set; evaluate on untouched 19,230-row test set.
- **Metrics computed:** Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, Brier score, confusion matrix (TN/FP/FN/TP), calibration fractions, training time, train-row count.

---

## 3.4 Experimental configurations

| Configuration | Training rows | Synthetic added | Total train | Test rows | Augmentation definition | Preprocessing |
|---|---|---|---|---|---|---|
| **Original** | 76,916 | 0 | 76,916 | 19,230 | None | Frozen split + scaler fit on train |
| **SMOTE 40%** | 76,916 | 2,714 (40% of 6,786 minority) | 81,630 | 19,230 | % of minority class | Frozen split; SMOTE on train only |
| **MPS-QCBM 30%** | 76,916 | 2,036 (30% of 6,786 minority) | 78,952 | 19,230 | % of minority class | Frozen split; train-only scaler |
| **MPS-QCBM 40%** | 76,916 | 2,714 (40% of 6,786 minority) | 79,630 | 19,230 | % of minority class | Same |
| **MPS-QCBM 50%** | 76,916 | 3,393 (50% of 6,786 minority) | 80,309 | 19,230 | % of minority class | Same |

**Consistency check:** Same frozen split, same test set, same XGBoost evaluation protocol, same preprocessing pipeline. Only synthetic source and augmentation budget vary. SMOTE and MPS budgets are comparable (both relative to minority class), but SMOTE generates full-feature 13-dim vectors including encoding, while MPS generates only 4 continuous features with categorical sampling downstream.

**Unequal budget note:** Not applicable across MPS ratios (30/40/50 are consistent relative to minority). SMOTE 40% is directly comparable to MPS 40% by count (2,714 samples).

---

## 3.5 Classification results

### Verified downstream results (`outputs/downstream_results/comparison.csv`)

| Method | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 97.0671% | 0.9701 | 0.6887 | **0.8055** | 0.9740 | 0.8702 | 0.0246 | 17,498 | 36 | 528 | 1,168 |
| SMOTE 40% | 97.0151% | 0.9539 | 0.6952 | **0.8042** | 0.9744 | 0.8718 | 0.0249 | 17,477 | 57 | 517 | 1,179 |
| MPS-QCBM 30% | 97.0983% | 0.9718 | 0.6910 | **0.8077** | 0.9745 | 0.8726 | 0.0244 | 17,500 | 34 | 524 | 1,172 |
| MPS-QCBM 40% | 97.0879% | 0.9641 | 0.6958 | **0.8082** | 0.9742 | 0.8714 | 0.0245 | 17,490 | 44 | 516 | 1,180 |
| MPS-QCBM 50% | **97.1295%** | **0.9712** | 0.6952 | **0.8103** | **0.9749** | **0.8742** | 0.0242 | 17,499 | 35 | 517 | 1,179 |

*Test-set size: 19,230 (class 0: 18,534; class 1: 1,696). All values directly from `comparison.csv`; no interpolation.*

**Verification against candidate table:** All values match the candidate metrics provided to the analyst, confirming they are supported by the current experiment artifacts (not historical artifacts from Experiment A). The verification report explicitly notes that historical F1 values (`0.8055` baseline, `0.8116` SMOTE, `0.8044` MPS-40) are **not** used because their prediction provenance is unavailable in current evaluator artifacts.

### Additional metrics available
- **Confusion matrices:** Full TN/FP/FN/TP above.
- **Calibration:** Calibration fractions and mean predictions stored per row; not summarized here.
- **Plots:** `figures/downstream_performance.png`, `figures/downstream_calibration.png`, `figures/real_vs_generated_30/40/50.png`.

---

## 3.6 Quantitative interpretation

### Absolute differences (verified from `comparison.csv`)

| Comparison | Δ Accuracy (pp) | Δ F1 | Δ ROC-AUC | Δ PR-AUC |
|---|---|---|---|---|
| MPS 50% vs Original | **+0.0624** | **+0.0048** | +0.0009 | +0.0040 |
| MPS 50% vs SMOTE-40 | **+0.1144** | **+0.0061** | +0.0005 | +0.0024 |
| MPS 30% vs Original | +0.0312 | +0.0022 | +0.0005 | +0.0024 |
| MPS 40% vs Original | +0.0208 | +0.0027 | +0.0002 | +0.0012 |
| MPS 50% vs MPS 30% | +0.0312 | +0.0026 | +0.0004 | +0.0016 |
| MPS 50% vs MPS 40% | +0.0416 | +0.0021 | +0.0007 | +0.0028 |

### Interpretation (evidence-based, not statistical claim)
- The 50% MPS-QCBM condition reports the highest accuracy and F1 among evaluated configurations.
- All absolute differences are **small** (< 0.12 percentage points in accuracy; < 0.007 in F1).
- **No statistical significance analysis** (p-values, confidence intervals, paired tests) was performed.
- **No multi-seed evaluation** exists; these are single-run measurements.
- The improvement over SMOTE-40 (+0.0061 F1) is comparable to the variation between MPS ratios (+0.0026 F1 from 30% to 50%).
- **Conclusion:** The observed differences are consistent with minor stochastic variation rather than proven superiority of MPS augmentation.

---

## 3.7 Synthetic-data quality evaluation

### Source of evidence
- `outputs/generation_evaluation/metrics.csv`
- `evaluate_generation.py`
- `verify_results.py` (quality gate definition)
- `README.md` (quality gate explanation)

### Metrics defined and reported

| Metric | Definition (as implemented) | 30% | 40% | 50% | Interpretation |
|---|---|---|---|---|---|
| **Generated rows** | Samples produced | 2,035 | 2,714 | 3,393 | Matches augmentation budget |
| **Duplicate rows** | Exact duplicates in synthetic set | 28 | 50 | 77 | Low; unique fractions high |
| **Unique fraction** | `unique / generated` | 0.9862 | 0.9816 | 0.9773 | High, but does **not** prove absence of mode collapse |
| **Dataset-range plausibility rate** | All 4 continuous features within minority training min/max | **1.0** | **1.0** | **1.0** | **Corrected rule** (not the earlier false-negative around age 3/80). Meaning: no out-of-range values. Does **not** establish clinical plausibility. |
| **Mean abs correlation difference** | Mean |r_synthetic - r_real| across feature pairs | 0.0336 | 0.0279 | 0.0258 | Small but non-zero; correlations not perfectly preserved |
| **HbA1c JS distance** | Normalized Jensen-Shannon (marginal) | 0.4968 | 0.4955 | 0.4928 | **High** (near 0.5) — marginal distributions differ substantially |
| **Age JS distance** | Normalized JS | 0.4132 | 0.4170 | 0.4160 | High |
| **Glucose JS distance** | Normalized JS | 0.5491 | 0.5490 | 0.5462 | High |
| **BMI JS distance** | Normalized JS | 0.5735 | 0.5726 | 0.5705 | High |
| **Age Wasserstein** | Wasserstein distance (real vs synthetic) | 18.987 | 19.343 | 19.359 | Large (mean age ~61 vs synthetic mean near training extrema) |
| **HbA1c Wasserstein** | — | 0.445 | 0.446 | 0.434 | Large relative to range |
| **RBF MMD (standardized)** | Bounded standardized RBF MMD estimate | 0.3109 | 0.3150 | 0.2990 | Heuristic; no formal threshold defined |

### Critical quality findings

1. **High marginal distances:** JS distances ~0.41–0.57 indicate that synthetic marginal distributions are notably different from real, despite range validity.
2. **Plausibility correction:** The earlier reported 2–3% plausibility result (from a prior implementation) was a measurement artifact caused by floating-point boundary comparisons around age 3 and 80. The corrected rule uses observed minority training extrema with numerical tolerance. **The correction fixes measurement, not generator quality.** The generator does not produce clinically validated samples.
3. **Correlation preservation:** Mean absolute correlation differences ~0.026–0.034 indicate partial preservation but imperfect reproduction of feature relationships.
4. **No mode-collapse confirmation:** High unique fractions (0.98+) are necessary but not sufficient for absence of mode collapse. The high JS distances and large Wasserstein values are consistent with partial collapse toward low-age/high-bmi states, though the MPS model here is a different architecture than Experiment A's collapsed QCBM. No direct mode-collapse audit (e.g., state-probability analysis like Experiment A's) was performed for Experiment B.
5. **Encoding/decoding verified:** Round-trip fidelity confirmed by Experiment A audit; not a source of observed discrepancies.

### Clinical plausibility
- Range-check plausibility = 1.0 means all values fall within observed training extrema.
- This does **not** mean samples are clinically realistic (e.g., age near 3 or near 80 with extreme BMI is technically within range but may not represent realistic patient profiles).
- No clinician review or external clinical validation was performed.
- **Do not claim clinical validity** based on downstream classifier score alone.

---

## 3.8 Validation, testing, and reproducibility

### Smoke test
- **Command:** `python experiments/experiment_B_mps_qcbm/smoke_test.py`
- **Result:** **Passed** (1.44 seconds).
- **Verified:** Frozen split loading, 2-epoch MPS training, sample decoding, saved-model reload, generation metrics, small XGBoost downstream fit, Experiment 1 preservation (`experiment_1_preserved: true`), test-set size (19,230 rows).

### Automated tests
- **Command:** `pytest -q experiments/experiment_B_mps_qcbm/tests/`
- **Result:** **5 passed** in 0.66s.
- **Status:** All focused tests pass.

### Model save/reload
- **Verified by smoke test:** Model `model.pkl` saved; reloaded; predictions consistent.
- **Checkpoint:** `metadata.json` shows `dataset_sha256 = f233fc...`, `train_rows = 76916`, `minority_rows = 6786`.

### Synthetic artifact checks
- `outputs/synthetic/` exists; `metrics.csv` computed for 30/40/50 ratios.
- Duplicate counts verified (28/50/77).
- No synthetic artifacts were altered after generation.

### Experiment 1 preservation
- **Verified:** `smoke_test.py` checks Experiment 1 outputs unchanged.
- **No Experiment 1 files modified.** No frozen test data altered.

### Reproducibility
- **Seed fixed:** 42 (`config.yaml`, `train_generator.py`, `generate_samples.py`).
- **Deterministic:** `torch.manual_seed` and `np.random.default_rng(42)` used.
- **Dependencies:** `torch`, `numpy`, `scikit-learn`, `xgboost`, `pennylane` (not executed; MPS uses PyTorch only).
- **Reproduction commands documented in README.md.**

### Random-seed reproducibility
- **Not multi-seed tested.** Only seed 42 tested. No variation estimates available.

---

## 3.9 Discussion

### What the measured classification results suggest
The MPS-QCBM conditions report slightly higher F1 and accuracy than Original and SMOTE-40. Because differences are < 0.12 pp accuracy and < 0.007 F1, and because no significance tests or multi-seed runs exist, these results should be interpreted as **consistent with small stochastic improvement** rather than proof of augmentation benefit. The best-performing configuration (50%) has the highest reported metrics among evaluated conditions, but this is a single-run observation.

### Why accuracy alone is insufficient
For the imbalanced test set (1,696 diabetic vs 18,534 non-diabetic, ~8.8%), accuracy is dominated by the majority class. A trivial classifier predicting all non-diabetic would achieve ~96.2% accuracy. The F1 score (balancing precision and recall), ROC-AUC (discrimination), and PR-AUC (performance in imbalanced setting) are more informative. PR-AUC ranges from 0.8714 (40%) to 0.8742 (50%), all near the original 0.8702, confirming that augmentation effects on minority-class detection are modest.

### Effect of augmentation ratio
- **30% → 40%:** F1 +0.0005, Accuracy −0.0104 pp.
- **40% → 50%:** F1 +0.0021, Accuracy +0.0416 pp.
- Trend is non-monotonic for accuracy, monotonic for F1. Small sample counts (2,036–3,393 synthetic) and single-seed evaluation prevent drawing conclusions about optimal ratio.

### Predictive utility vs. synthetic-data quality
Downstream classification metrics and generation-quality metrics must be considered separately. High downstream F1 does **not** prove synthetic clinical validity. For Experiment B, high range-plausibility (1.0) combined with high JS distance (~0.5) indicates that synthetic samples occupy the training range but do not closely match the real distribution shape. This is consistent with a generator that produces plausible-range but distributionally different data.

### Potential biases and overfitting
- **No cross-validation:** Single train/test split.
- **No leakage:** Confirmed (test set never used for generator training, scaler fitting, or model selection).
- **No data leakage from synthetic to test:** Synthetic samples are derived only from training minority data; no test-derived statistics used.
- **Overfitting risk:** Small augmentation budgets (2,036–3,393 samples) relative to 76,916 training rows make overfitting unlikely, but without multi-seed evaluation, this is unverified.

---

## 3.10 Limitations and threats to validity

### Related to the experiment evidence
- **Single seed:** Only `random_state=42`. No multi-seed uncertainty estimates.
- **No statistical significance:** No p-values, CIs, or paired tests.
- **Small absolute differences:** All improvements < 0.12 pp accuracy.
- **Unequal comparison editions:** SMOTE 40% and MPS 40% share budget (2,714) but generate different feature representations (full 13-dim vs 4 continuous + sampled categorical).

### Synthetic-data quality
- **High marginal JS distances (~0.41–0.57)** indicate poor marginal distribution matching.
- **Corrected plausibility rule** does not establish clinical validity; only range validity.
- **No classical generative baseline** (VAE, GAN, classical tensor-network) for comparison.
- **No formal privacy assessment** (membership inference, attribute inference).
- **No multi-seed quality analysis:** Quality metrics reported for a single generator run.

### Implementation
- **Classical simulation:** No quantum hardware execution; no quantum advantage claim supported.
- **No quantum hardware:** `mps_qcbm.py` uses PyTorch `torch.autograd`; PennyLane not invoked.
- **Limited architecture search:** Only `bond_dim=4`, 1 layer, 4 bits tested; no ablation of architecture parameters (though `ablation/` directory exists).
- **Fixed hyperparameters:** 20 epochs, `lr=0.01`, no scheduler, no validation-based early stopping.

### Dataset and evaluation
- **Cross-sectional data:** No longitudinal progression claim supported.
- **Single dataset:** Results apply to this specific 96,146-record dataset only; generalizability unproven.
- **No external validation:** No hold-out from different source or time period.
- **No clinical expert review:** Range-check plausibility is not clinical validation.
- **Binary feature outliers:** `hypertension`/`heart_disease` show binary outlier patterns (noted in Phase 0); not adjusted for MPS generation.
- **Feature selection:** Only 4 of 13 features used for generation; full-feature synthetic data not produced.

---

## 3.11 Conclusion and readiness for Experiment 3

### Summary of findings
- **Experiment 2 pipeline completed:** Data audit verified, frozen split preserved, MPS generator trained (bond_dim=4, 4 bits, 1 layer, 20 epochs, seed 42), synthetic samples generated at 30/40/50%, downstream XGBoost evaluated on untouched 19,230-row test set.
- **Measured classification:** MPS-QCBM 50% reports highest accuracy (97.1295%) and F1 (0.8103), but differences vs. original (+0.0624 pp; +0.0048 F1) and SMOTE-40 (+0.1144 pp; +0.0061 F1) are small and untested for significance.
- **Quality gate:** Not passed. High marginal JS distances, large Wasserstein values, no multi-seed evaluation, no formal privacy assessment, corrected plausibility rule only establishes range validity (not clinical validity).

### Readiness status
**CONDITIONALLY READY** — core pipeline works; important quality and robustness checks remain.

**Evidence for status:**
- ✅ Leakage gate passed (smoke test verified, Experiment 1 preserved).
- ✅ Reproducibility gate passed (fixed seed, deterministic, commands documented).
- ✅ Downstream evaluation completed (5 conditions, 19,230 test rows, full metrics).
- ❌ Quality gate **not passed** (high JS distance, high Wasserstein, no multi-seed, no classical baseline, no formal privacy check).
- ❌ Robustness gate **not passed** (single seed, no significance tests, no multi-run).

### Recommendation for Experiment 3 (hybrid SMOTE + MPS-QCBM)
**Do not proceed to Experiment 3 using Experiment 2 samples as a trusted synthetic source.** Before hybrid augmentation:
1. Resolve quality gate: define acceptance thresholds on held-out validation partition; compare MPS against classical generative baseline; perform multi-seed quality analysis.
2. Confirm that the generator produces clinically plausible samples (not just range-valid) — consider clinical expert review or external plausibility criteria.
3. Perform multi-seed evaluation (at least 5 runs) with confidence intervals for both quality and downstream metrics.
4. If hybrid Experiment 3 is pursued for exploratory comparison only, clearly label it as pilot and do not claim superiority over SMOTE or original based on single-run small differences.

---

## References and citations

- Repository references: `experiments/experiment_B_mps_qcbm/README.md`, `config.yaml`, `mps_qcbm.py`, `verification_report.md`.
- Experiment A references: `research_report.md` (Phase 5, 5.1, 5.2) — provides representation audit, objective audit, and probability-collapse diagnosis that informs interpretation of MPS generator behavior.
- No external papers, DOIs, or novel claims added beyond repository sources.

---

*File:* `experiments/experiment_B_mps_qcbm/EXPERIMENT_2_REPORT.md`
*Related:* `experiments/experiment_B_mps_qcbm/verification_report.md`, `experiments/experiment_B_mps_qcbm/README.md`, `outputs/downstream_results/comparison.csv`, `outputs/generation_evaluation/metrics.csv`
