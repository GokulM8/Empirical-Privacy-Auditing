# Results: Privacy Confirmation (Repaired MPS vs SMOTE) and SHAP Explainability

**Date:** 2026-10-26

**Protocol:** `PROTOCOL.md`, SHA-256 `970ebe5567acb41e78542f7dccdc504a19f3632343a930aead8440ea351b997e`. It was frozen before any new metric was computed, and the same hash is recorded in `run_config.json` and `summary.json`.

**Deviations:** none (`PROTOCOL_DEVIATIONS.md`).

**Generators:** none were retrained. Every synthetic set was regenerated deterministically from saved models or original functions and seeds. Recomputed distance metrics equal the saved tt_svd values exactly (max |diff| = 0). Original-model F1 equals corrected C, and all 120 TSTR F1 values equal PFT (max |diff| = 0.0); see `consistency_checks.json` and `logs/`.

**What this study can show:** disclosure risk *as measured* by distance metrics and by a membership-inference attack. It says nothing about classification, fidelity or utility superiority, and it makes no claim of quantum advantage. The MPS is a classically simulated tensor network.

## 1. Primary endpoint

The endpoint is model-based membership-inference AUC, repaired MPS − SMOTE, paired over the 9 runs of design B1 (splits 42/102/256 × seeds 11/22/33).

The attacker is XGBoost on nearest-neighbour, radius-count and KDE features of each record against the synthetic set, scored by 5-fold out-of-fold AUC:
- **members:** 678 generator-training (fit) rows;
- **non-members:** 678 stop rows that no generator saw.

**The repaired MPS outperformed SMOTE on the primary endpoint.**
- Attack AUC was **0.5055** against the repaired MPS and **0.5451** against SMOTE.
- The difference is **−0.0396 (95% CI −0.0573 to −0.0219)**: paired t-test p = **0.00085**, exact Wilcoxon p = 0.0039, Cohen's d_z = −1.73. The difference was negative in **9 of 9 runs**.
- Against the repaired MPS, the attack sits at chance:
  - permuted-label AUC 0.5057;
  - holdout reference 0.4968, where the "synthetic" set is 1,358 real patients outside both pools.
- Against SMOTE, the attack detects membership above chance (permuted AUC 0.4932).

Runs within a split share data. The split-level sensitivity analysis (n = 3) gives the same mean difference, −0.0396 (95% CI −0.0769 to −0.0023, t-test p = 0.045). Its exact Wilcoxon p is 0.25, the smallest value possible with n = 3, so the split-level result is directionally consistent but rests on only three independent splits.

## 2. Privacy table (design B1, 9 runs, mean ± SD)

For the model-attack AUC, 0.5 = chance. The permuted-label AUC is the empirical chance level for the same pipeline.

| method | median DCR ↑ | DCR p5 ↑ | near-copy rate ↓ | exact-match rate ↓ | NNDR ↑ | distance-MIA AUC (0.5 best) | **model-attack AUC ↓** | attack TPR@1%FPR ↓ | permuted-label AUC (chance) |
|---|---|---|---|---|---|---|---|---|---|
| holdout reference (real assess rows) | 0.1794 ± 0.0009 | 0.0396 ± 0.0104 | 0.0466 ± 0.0058 | 0.0268 ± 0.0010 | 0.7846 ± 0.0051 | n/a (these rows are the non-members) | 0.4968 ± 0.0116 | 0.0093 ± 0.0061 | 0.4985 ± 0.0187 |
| **repaired MPS** | 0.1847 ± 0.0025 | 0.0371 ± 0.0041 | 0.0362 ± 0.0061 | 0.0003 ± 0.0004 | 0.8010 ± 0.0050 | 0.4931 ± 0.0073 | **0.5055 ± 0.0149** | 0.0108 ± 0.0064 | 0.5057 ± 0.0176 |
| MPS-jitter (canonical R0, jitter decode) | 0.2155 ± 0.0091 | 0.0887 ± 0.0043 | 0.0017 ± 0.0008 | 0.0000 ± 0.0000 | 0.8321 ± 0.0056 | 0.4956 ± 0.0130 | 0.4994 ± 0.0181 | 0.0079 ± 0.0060 | 0.5074 ± 0.0282 |
| canonical MPS (grid decode) | 0.2046 ± 0.0130 | 0.0801 ± 0.0150 | 0.0060 ± 0.0075 | 0.0000 ± 0.0000 | 0.8278 ± 0.0118 | 0.5008 ± 0.0153 | 0.5017 ± 0.0175 | 0.0118 ± 0.0112 | 0.4959 ± 0.0166 |
| Gaussian copula | 0.1845 ± 0.0042 | 0.0321 ± 0.0063 | 0.0477 ± 0.0042 | 0.0284 ± 0.0031 | 0.7883 ± 0.0059 | 0.4963 ± 0.0101 | 0.4962 ± 0.0157 | 0.0072 ± 0.0049 | 0.4966 ± 0.0247 |
| **SMOTE** | 0.0928 ± 0.0014 | 0.0094 ± 0.0006 | 0.1546 ± 0.0194 | 0.0140 ± 0.0032 | 0.5878 ± 0.0158 | 0.5954 ± 0.0046 | **0.5451 ± 0.0120** | 0.0533 ± 0.0141 | 0.4932 ± 0.0274 |
| independent marginals (TT ranks 1) | 0.1918 ± 0.0036 | 0.0427 ± 0.0052 | 0.0304 ± 0.0067 | 0.0004 ± 0.0006 | 0.8011 ± 0.0072 | 0.4893 ± 0.0065 | 0.4957 ± 0.0236 | 0.0108 ± 0.0061 | 0.5020 ± 0.0247 |

How to read the table (copula, MPS-jitter, grid and marginal rows are descriptive, not tested):
- **SMOTE** is the only method whose rows sit measurably closer to training patients than unseen real patients do.
  - Its median DCR is about half the holdout value.
  - Its near-copy rate is 3.3× the holdout rate.
  - Both attacks detect membership (distance-MIA 0.595; model attack 0.545, TPR@1%FPR 5.3% vs about 1% for the others).
- **The repaired MPS, the copula and the independent-marginal control** all sit at the holdout reference level on every distance and attack metric.
  - The repaired MPS and the copula are practically indistinguishable on median DCR (0.1847 vs 0.1845).
  - The copula's attack AUC (0.4962) is slightly lower than the repaired MPS's (0.5055). Both are within one SD of the permuted chance level.
- **The repaired MPS's privacy level is the level of an honest held-out sample, not something better.** Real unseen patients are at the same distance, because the DCR of the holdout reference is 0.179.
- **MPS-jitter and grid MPS** sit further from the training data than real patients do (median DCR 0.20–0.22). This is consistent with their documented loss of fidelity (`../privacy_fidelity_tstr/`), not with extra protection.
- **Exact matches:** the repaired MPS (0.03%) has fewer than the holdout (2.7%) because jitter decoding makes ties at dataset precision rare.

## 3. Paired tests (Holm within each family; `paired_tests.csv`)

### Family P1: distance metrics, repaired MPS − SMOTE (9 runs)

| metric | mean MPS | mean SMOTE | diff [95% CI] | p (t) | Wilcoxon p | Holm p | statement |
|---|---|---|---|---|---|---|---|
| median DCR ↑ | 0.1847 | 0.0928 | +0.0919 [+0.0899, +0.0939] | 6.7e-14 | 0.0039 | 4.0e-13 | MPS outperformed SMOTE |
| DCR p5 ↑ | 0.0371 | 0.0094 | +0.0277 [+0.0246, +0.0309] | 3.6e-08 | 0.0039 | 7.2e-08 | MPS outperformed SMOTE |
| near-copy rate ↓ | 0.0362 | 0.1546 | −0.1185 [−0.1312, −0.1058] | 2.3e-08 | 0.0039 | 6.9e-08 | MPS outperformed SMOTE |
| exact-match rate ↓ | 0.0003 | 0.0140 | −0.0137 [−0.0162, −0.0111] | 1.8e-06 | 0.0039 | 1.8e-06 | MPS outperformed SMOTE |
| \|distance-MIA AUC − 0.5\| ↓ | 0.0085 | 0.0954 | −0.0869 [−0.0908, −0.0829] | 2.5e-11 | 0.0039 | 1.3e-10 | MPS outperformed SMOTE |
| median NNDR ↑ | 0.8010 | 0.5878 | +0.2132 [+0.1994, +0.2270] | 4.3e-10 | 0.0039 | 1.7e-09 | MPS outperformed SMOTE |

### Family P2: model-based attack (9 runs)

| contrast | metric | mean T | mean SMOTE | diff [95% CI] | p (t) | Wilcoxon p | Holm p | statement |
|---|---|---|---|---|---|---|---|---|
| MPS-jitter − SMOTE | attack AUC ↓ | 0.4994 | 0.5451 | −0.0457 [−0.0611, −0.0303] | 1.3e-04 | 0.0039 | 2.0e-04 | MPS outperformed SMOTE |
| MPS-jitter − SMOTE | TPR@1%FPR ↓ | 0.0079 | 0.0533 | −0.0454 [−0.0563, −0.0345] | 1.2e-05 | 0.0039 | 3.5e-05 | MPS outperformed SMOTE |
| repaired MPS − SMOTE | TPR@1%FPR ↓ | 0.0108 | 0.0533 | −0.0424 [−0.0562, −0.0287] | 1.0e-04 | 0.0039 | 2.0e-04 | MPS outperformed SMOTE |

**Split-level sensitivity (n = 3, descriptive):** every P1 and P2 contrast checked keeps its direction and stays below 0.05 at the split level, both raw and after Holm within the sensitivity set:
- median DCR: Holm p = 4.8e-04;
- near-copy rate: Holm p = 0.014;
- |MIA − 0.5|: Holm p = 6.8e-04;
- MPS-jitter attack AUC: p = 0.048.

The exact Wilcoxon p is 0.25 throughout, the floor for n = 3.

### Family S: SHAP attribution shift relative to the real-data model (unit = split)

A smaller attribution distance, or a higher Kendall τ, means the model explains its predictions more like the real-data model does. That is **not** the same as being better or more accurate.

| contrast | metric | n | mean MPS | mean SMOTE | diff [95% CI] | p (t) | Wilcoxon p | Holm p | statement |
|---|---|---|---|---|---|---|---|---|---|
| +MPS-jitter − +SMOTE | attribution distance ↓ (augmentation) | 10 | 1.2577 | 1.1444 | +0.1133 [+0.0846, +0.1420] | 9.1e-06 | 0.0020 | 5.4e-05 | SMOTE outperformed MPS |
| +MPS-jitter − +SMOTE | Kendall τ ↑ (augmentation) | 10 | 1.0000 | 1.0000 | 0 (all τ = 1) | 1 | n/a | 1 | statistically equivalent |
| +repaired MPS − +SMOTE | attribution distance ↓ (augmentation) | 3 | 1.3326 | 1.1647 | +0.1680 [+0.0617, +0.2742] | 0.021 | 0.25 | 0.105 | statistically equivalent |
| +repaired MPS − +SMOTE | Kendall τ ↑ (augmentation) | 3 | 1.0000 | 1.0000 | 0 (all τ = 1) | 1 | n/a | 1 | statistically equivalent |
| TSTR MPS-jitter − TSTR SMOTE | attribution distance ↓ | 10 | 5.0882 | 2.7240 | +2.3642 [+2.2593, +2.4691] | 2.2e-12 | 0.0020 | 1.7e-11 | SMOTE outperformed MPS |
| TSTR MPS-jitter − TSTR SMOTE | Kendall τ ↑ | 10 | 0.8467 | 1.0000 | −0.1533 [−0.1855, −0.1211] | 1.9e-06 | 0.0020 | 1.3e-05 | SMOTE outperformed MPS |
| TSTR repaired MPS − TSTR SMOTE | attribution distance ↓ | 3 | 2.5052 | 2.7264 | −0.2213 [−0.4257, −0.0169] | 0.043 | 0.25 | 0.173 | statistically equivalent |
| TSTR repaired MPS − TSTR SMOTE | Kendall τ ↑ | 3 | 1.0000 | 1.0000 | 0 (all τ = 1) | 1 | n/a | 1 | statistically equivalent |

"Statistically equivalent" means no Holm-significant difference. No formal equivalence (TOST) test was run.

Notes on the repaired-MPS rows:
- With n = 3 they cannot reach significance with an exact Wilcoxon test, and Holm-adjusted t-tests did not reach it either.
- Their raw directions differ by setting:
  - in augmentation, the repaired MPS shifts attributions *more* than SMOTE;
  - in TSTR, it shifts them *less*.
- The repaired MPS was fitted on 70% of the training diabetics (B1 fit rows), while every other generator was fitted on all of them. That is a confound.

## 4. SHAP explainability

The attributions are exact TreeSHAP from XGBoost (`pred_contribs=True`, log-odds), computed on the real test rows, which were used only to explain. Per-row contributions plus the bias equal the model margin; this is tested.

**Figures:**
- `figures/shap_mean_abs_grouped_bar.png`: global mean |SHAP| by training data, for augmentation and TSTR, over splits 42/102/256 so every model is on the same splits.
- `figures/shap_beeswarm_split42.png`: per-row attributions for original, +SMOTE and +repaired MPS (split 42, seed 11, illustrative).
- `figures/shap_dependence_hba1c_glucose_split42.png`: SHAP against value for HbA1c and glucose, for the same three models.

![Grouped bar](figures/shap_mean_abs_grouped_bar.png)
![Beeswarm](figures/shap_beeswarm_split42.png)
![Dependence](figures/shap_dependence_hba1c_glucose_split42.png)

### Mean |SHAP| (log-odds), mean over the 10 splits × 3 generator seeds

+repaired MPS and TSTR repaired MPS use 3 splits.

| model | HbA1c | glucose | age | BMI | smoking | attribution distance | Kendall τ | test ROC-AUC |
|---|---|---|---|---|---|---|---|---|
| original | 2.773 | 2.110 | 0.891 | 0.466 | 0.189 | 0 | 1 | 0.9749 |
| +SMOTE | 3.021 | 2.170 | 0.860 | 0.433 | 0.182 | 1.144 | 1 | 0.9750 |
| +MPS-jitter | 3.012 | 2.149 | 0.791 | 0.425 | 0.198 | 1.258 | 1 | 0.9750 |
| +repaired MPS (3 splits) | 2.954 | 2.141 | 0.679 | 0.401 | 0.250 | 1.333 | 1 | 0.9745 |
| +Gaussian copula | 2.970 | 2.174 | 0.784 | 0.484 | 0.204 | 1.175 | 1 | 0.9752 |
| +independent marginals | 2.940 | 2.178 | 0.838 | 0.487 | 0.197 | 1.119 | 1 | 0.9749 |
| TSTR SMOTE | 2.930 | 2.085 | 0.971 | 0.492 | 0.211 | 2.724 | 1 | 0.9702 |
| TSTR MPS-jitter | 3.526 | 2.766 | 0.702 | 0.791 | 0.221 | 5.088 | 0.847 | 0.9512 |
| TSTR repaired MPS (3 splits) | 2.504 | 1.841 | 1.286 | 0.391 | 0.233 | 2.505 | 1 | 0.9603 |
| TSTR Gaussian copula | 2.730 | 2.069 | 1.080 | 0.673 | 0.295 | 1.727 | 1 | 0.9733 |
| TSTR independent marginals | 2.435 | 2.428 | 0.681 | 2.917 | 0.130 | 7.737 | 0.353 | 0.9110 |

The same table restricted to the three common splits is in `results_tables.md`; its values are close to these. The ROC-AUC column is context only and was not a tested endpoint here.

### Plain-language reading

- **Augmentation barely changes the classifier's reasoning, whichever generator is used.**
  - All five augmented models keep the real model's feature ranking: HbA1c > glucose > age > BMI > smoking (Kendall τ = 1 in every split).
  - Each raises the weight on HbA1c by about 7–9%.
  - In the dependence plots, the HbA1c and glucose step functions of +SMOTE and +repaired MPS lie on top of the real-data curve: steps at HbA1c ≈ 6.7% and glucose ≈ 200 mg/dL, and the dip near 155–160 mg/dL.
  - The differences are small vertical offsets, at most about 0.5 log-odds in the low-value region.
- **SMOTE-augmented attributions stay slightly closer to the real model's than MPS-jitter-augmented attributions do** (Holm-significant; difference +0.11 log-odds of L1 per row).
  - +repaired MPS shifts age attribution down (0.68 vs 0.89) and smoking attribution up (0.25 vs 0.19).
  - The beeswarm plots show this as a narrower age spread.
  - This difference was not significant (n = 3).
- **Training on synthetic data alone exposes each generator's distortions more clearly.**
  - TSTR on MPS-jitter over-weights HbA1c and glucose and inflates BMI, and its ranking changes in most splits (τ = 0.85).
  - The independent-marginal control, which has no dependence structure, makes BMI the top attribution (τ = 0.35).
  - TSTR on the repaired MPS keeps the real ranking, but leans more on age (1.29 vs 0.89) and less on HbA1c and glucose.
  - TSTR on SMOTE and on the copula stay closest to the real model's attributions.
- **Attributions describe what the fitted model uses, not causal effects of the features on diabetes.**

## 5. Verdicts

| family | verdict |
|---|---|
| **Primary** | **The repaired MPS outperformed SMOTE**: model-attack AUC −0.0396 [−0.0573, −0.0219], p = 0.00085, 9/9 runs. |
| **P1 (distance)** | **The repaired MPS outperformed SMOTE on all 6 metrics** (Holm p ≤ 1.8e-06). |
| **P2 (attack)** | **MPS outperformed SMOTE on all 3 tests**: MPS-jitter AUC and TPR@1%FPR, and repaired-MPS TPR@1%FPR (Holm p ≤ 2.0e-04). |
| **S (SHAP shift)** | **MPS-jitter vs SMOTE:** SMOTE outperformed MPS on 3 of 4 tests (augmentation distance, TSTR distance, TSTR τ); augmentation τ was statistically equivalent (all τ = 1). **Repaired MPS vs SMOTE (n = 3):** statistically equivalent on all 4 tests. |

**Placement relative to the repaired MPS** (descriptive, not tested):
- **SMOTE** is measurably more disclosive.
- **The Gaussian copula** is at the same level on distances and attack AUC, with a slightly lower attack AUC. It also had the better fidelity/TSTR trade-off in earlier work.
- **The holdout reference** is at the same level, with a slightly lower attack AUC.

**The repaired MPS's advantage over SMOTE is therefore "privacy at the level of an unseen real sample", which the copula also achieves.** It is not a privacy advantage over the copula or over real held-out data.

## 6. Limitations

- **One dataset:** a Kaggle diabetes-prediction dataset; five features; diabetic class only.
- **Empirical measures only.** Distance metrics and two membership-inference attacks were measured; none is a differential-privacy guarantee, and a stronger attacker could do better. The attack used 678 members and 678 non-members per run.
- **Pseudo-replication.** The 9 privacy runs come from 3 splits, and on splits 42 and 256 all seeds selected the same TT model. Split-level results (n = 3) agree in direction, but rest on three independent units.
- **The repaired MPS exists only in the B1 design**, fitted on 70% of the training diabetics. Its SHAP comparison has n = 3 and is confounded by the size of its training set.
- **Classical simulation.** The MPS is a classically simulated tensor-network Born machine. Nothing here concerns quantum hardware or quantum advantage.
- **SHAP is not causal.** It is model-specific (one XGBoost configuration), and a closer attribution profile is not evidence of better utility.
- **Privacy only.** This study does not establish classification, fidelity or utility superiority. Earlier work found SMOTE better than MPS on fidelity and TSTR.
