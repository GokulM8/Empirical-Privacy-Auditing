# Results: 10-Split Confirmation of the Repaired MPS Privacy Advantage over SMOTE

**Date:** 2026-10-26

**Protocol:** `PROTOCOL.md`, SHA-256 `bde0676e1f8a3b2a280ba3da49602cc5f6d5c28827e806dbc5e357ba6c6b4b7b`. It was frozen before any metric was computed on the new splits, and the hash is recorded in `run_config.json` and `summary.json`.

**Deviations:** one entry, which is a fix to the smoke-run checker; it changes no protocol element (`PROTOCOL_DEVIATIONS.md`).

**Type:** confirmatory. The method, attacks, metrics and endpoint are identical to `../privacy_confirmation_shap/`. MPS here is a classical tensor-network simulation, and no quantum advantage is claimed.

**Reproduction:**
- Phase 0 re-ran original split 42 and matched all 21 saved run × method rows (max |diff| 9.9e-17).
- In the full run, all 63 rows of the 3 original splits equal the earlier study's values (max |diff| 0.0).

## 1. Primary endpoint: CONFIRMED

The endpoint is model-based membership-inference AUC, repaired MPS − SMOTE, with the split as the unit (n = 10, mean of generator seeds 11/22/33 within each split).

The attack's AUC was **0.5076** against the repaired MPS and **0.5605** against SMOTE.
- The difference is **−0.0528 (95% CI −0.0621 to −0.0435)**: paired t-test t(9) = −12.83, **p = 4.3e-07**; exact Wilcoxon **p = 0.0020**; Cohen's d_z = −4.06.
- **All 10 of 10 splits favour MPS.**
- The preregistered criterion (p < 0.05, difference < 0) is met, so **the repaired MPS outperformed SMOTE.**

The pre-specified **new-split view**, using the 7 splits not seen by the earlier study, replicates the result on its own:
- difference −0.0585 (95% CI −0.0653 to −0.0517);
- t-test p = 7.5e-07, exact Wilcoxon p = 0.0156;
- 7 of 7 splits favour MPS.

The earlier 3-split estimate (−0.0396) is in the same direction and slightly smaller.

![Per-split attack AUC](figures/privacy_by_split.png)

## 2. Every method on every metric (10 splits; mean ± SD over split means)

| method | model attack AUC ↓ | attack TPR@1%FPR ↓ | permuted-label AUC (chance) | distance-MIA AUC ↓ | worst-case AUC ↓ | median DCR ↑ | DCR p5 ↑ | near-copy rate ↓ | exact-copy rate ↓ | NNDR ↑ |
|---|---|---|---|---|---|---|---|---|---|---|
| holdout reference (real assess rows) | 0.4864 ± 0.0166 | 0.0076 ± 0.0024 | 0.5000 ± 0.0104 | n/a | 0.4864 ± 0.0166 | 0.1816 ± 0.0037 | 0.0359 ± 0.0076 | 0.0496 ± 0.0070 | 0.0257 ± 0.0032 | 0.7880 ± 0.0069 |
| **repaired MPS** | **0.5076 ± 0.0089** | 0.0094 ± 0.0027 | 0.5027 ± 0.0091 | 0.4982 ± 0.0078 | 0.5119 ± 0.0074 | 0.1835 ± 0.0021 | 0.0364 ± 0.0020 | 0.0438 ± 0.0151 | 0.0004 ± 0.0003 | 0.7975 ± 0.0047 |
| **SMOTE** | **0.5605 ± 0.0130** | 0.0514 ± 0.0094 | 0.4937 ± 0.0135 | 0.5960 ± 0.0087 | 0.5968 ± 0.0078 | 0.0934 ± 0.0020 | 0.0092 ± 0.0003 | 0.1767 ± 0.0417 | 0.0121 ± 0.0021 | 0.5906 ± 0.0112 |
| Gaussian copula | 0.4990 ± 0.0123 | 0.0101 ± 0.0045 | 0.4971 ± 0.0125 | 0.4947 ± 0.0097 | 0.5036 ± 0.0119 | 0.1853 ± 0.0016 | 0.0304 ± 0.0040 | 0.0514 ± 0.0054 | 0.0285 ± 0.0017 | 0.7898 ± 0.0040 |
| independent marginal | 0.4973 ± 0.0109 | 0.0117 ± 0.0033 | 0.5084 ± 0.0105 | 0.4932 ± 0.0095 | 0.5052 ± 0.0059 | 0.1916 ± 0.0024 | 0.0428 ± 0.0021 | 0.0351 ± 0.0115 | 0.0004 ± 0.0003 | 0.8014 ± 0.0037 |

**Canonical MPS (saved R0 cores, splits 42/102/256 only; descriptive).** It cannot be evaluated on the other 7 splits without training new models; the PFT sets saw the stop and assess rows (`SCAN_NOTES.md` §3).

| method (3 splits) | model attack AUC | worst-case AUC | median DCR | near-copy rate |
|---|---|---|---|---|
| MPS-jitter | 0.4994 ± 0.0142 | 0.5073 ± 0.0084 | 0.2155 ± 0.0042 | 0.0017 ± 0.0002 |
| canonical MPS (grid decode) | 0.5017 ± 0.0140 | 0.5090 ± 0.0058 | 0.2046 ± 0.0112 | 0.0060 ± 0.0080 |
| repaired MPS (same 3 splits) | 0.5055 ± 0.0079 | 0.5069 ± 0.0070 | 0.1847 ± 0.0016 | 0.0362 ± 0.0052 |
| SMOTE (same 3 splits) | 0.5451 ± 0.0071 | 0.5954 ± 0.0017 | 0.0928 ± 0.0006 | 0.1546 ± 0.0221 |

The full tables, including the new-split view, are in `results_tables.md`.

### Where the comparators sit (descriptive; no test was preregistered for these contrasts)

- **SMOTE** is the only method clearly above every reference.
  - Its attack AUC of 0.5605 compares with a chance level of 0.4937.
  - Its TPR at 1% FPR is 5.1%, against about 1% for every other method.
  - Its near-copy rate is 3.6× the holdout rate.
- **The repaired MPS sits close to, but slightly above, the references on the model attack.**
  - Its attack AUC of 0.5076 is above its own permuted chance level of 0.5027.
  - It is above the holdout reference (0.4864) in **10 of 10** splits (mean +0.021).
  - It is above the Gaussian copula (0.4990) in **8 of 10** splits (mean +0.009).
  - On distance metrics it is at holdout level: median DCR 0.1835 vs 0.1816. Its exact-copy rate (0.04%) is far below the holdout rate (2.6%), because jitter decoding makes ties rare.
  - The 0.02-AUC gap to the holdout reference is small next to the 0.053 gap to SMOTE, but it is consistent across splits. **This study therefore does not support "indistinguishable from real held-out data" for the repaired MPS.**
- **The Gaussian copula and the independent-marginal control** sit at or near chance on the model attack, with distance metrics at holdout level.
  - On these empirical measures the copula reaches the same or a slightly lower disclosure level than the repaired MPS.
  - The copula's exact-copy rate (2.85%) matches the holdout rate, as expected for a continuous generator evaluated at dataset precision.
- **The holdout reference's attack AUC (0.4864) is below 0.5.**
  - That is 2.6 standard errors below the permuted-label level of 0.5000, which comes from the same pipeline with shuffled labels and is the cleaner chance reference.
  - The cause was not investigated. Both references are shown in the figure.

## 3. Secondary endpoints (repaired MPS − SMOTE, n = 10 splits, Holm within the family of 6)

| metric | mean MPS | mean SMOTE | diff [95% CI] | p (t) | Wilcoxon p | Holm p | statement |
|---|---|---|---|---|---|---|---|
| attack TPR@1%FPR ↓ | 0.0094 | 0.0514 | −0.0420 [−0.0482, −0.0359] | 8.4e-08 | 0.0020 | 1.6e-07 | MPS outperformed SMOTE |
| distance-MIA AUC ↓ | 0.4982 | 0.5960 | −0.0977 [−0.1021, −0.0934] | 2.3e-12 | 0.0020 | 1.2e-11 | MPS outperformed SMOTE |
| worst-case attack AUC ↓ | 0.5119 | 0.5968 | −0.0849 [−0.0923, −0.0775] | 9.1e-10 | 0.0020 | 3.7e-09 | MPS outperformed SMOTE |
| median DCR ↑ | 0.1835 | 0.0934 | +0.0901 [+0.0877, +0.0925] | 2.4e-14 | 0.0020 | 1.5e-13 | MPS outperformed SMOTE |
| near-copy rate ↓ | 0.0438 | 0.1767 | −0.1329 [−0.1521, −0.1136] | 7.9e-08 | 0.0020 | 1.6e-07 | MPS outperformed SMOTE |
| exact-copy rate ↓ | 0.0004 | 0.0121 | −0.0117 [−0.0132, −0.0102] | 3.1e-08 | 0.0020 | 9.3e-08 | MPS outperformed SMOTE |

**New-split view (7 splits; Holm within the family):** all 6 secondary contrasts are in the same direction, with Holm p between 6.3e-09 and 4.1e-05 (`paired_tests.csv`, family `secondary_new_split_view`).

## 4. Hyperparameter stability (repaired MPS; re-selected per split and seed by the frozen K = 5 CV)

| split | selected ranks (seed 11 / 22 / 33) |
|---|---|
| 42 | 1-1-4 / 1-1-4 / 1-1-4 |
| 102 | 1-1-2 / 1-1-4 / 1-1-2 |
| 256 | 1-1-4 / 1-1-4 / 1-1-4 |
| 512 | 1-1-4 / 1-1-4 / 1-1-4 |
| 1023 | 1-1-4 / 1-1-4 / 1-1-4 |
| 2024 | 1-1-4 / 1-1-4 / 1-1-4 |
| 3141 | 1-1-2 / 1-1-2 / 1-1-2 |
| 4096 | 1-1-4 / 1-1-4 / 1-1-4 |
| 5555 | 1-1-2 / 1-1-2 / 1-1-4 |
| 7777 | 1-1-2 / 1-1-2 / 1-1-2 |

- **Smoothing:** add α = 0.01 in all 30 runs.
- **Ranks:** 1-1-4 (150 parameters) in 20 runs and 1-1-2 (88 parameters) in 10. The ranks used always equal the ranks selected.
- **Site dimensions:** 13-13-15-16 in every split (HbA1c, glucose, age, BMI).
- **Normalisation error:** at most 2.2e-16.

The selected structure is stable. HbA1c and glucose are coupled only through a rank-1 bond; the age–BMI bond carries rank 2–4. The model is small, at 88–150 parameters. Nothing was tuned on attack results.

## 5. Verdicts

| endpoint | verdict |
|---|---|
| **Primary: model attack AUC** | **CONFIRMED. The repaired MPS outperformed SMOTE**: −0.0528 [−0.0621, −0.0435], p = 4.3e-07, Wilcoxon p = 0.0020, 10/10 splits. |
| TPR@1%FPR | The repaired MPS outperformed SMOTE (Holm p = 1.6e-07). |
| Distance-MIA AUC | The repaired MPS outperformed SMOTE (Holm p = 1.2e-11). |
| Worst-case AUC | The repaired MPS outperformed SMOTE (Holm p = 3.7e-09). |
| Median DCR | The repaired MPS outperformed SMOTE (Holm p = 1.5e-13). |
| Near-copy rate | The repaired MPS outperformed SMOTE (Holm p = 1.6e-07). |
| Exact-copy rate | The repaired MPS outperformed SMOTE (Holm p = 9.3e-08). |

## 6. Limitations

- **One dataset.** The 10 splits are different random 80/20 partitions of the *same* dataset, so their training sets overlap heavily. They establish robustness to the partition, not generalisation to other populations or datasets.
- **Empirical disclosure measures only.** These are two membership-inference attacks and distance metrics, not a differential-privacy guarantee. A stronger or differently informed attacker could do better. Each attack used 678 members and 678 non-members.
- **Classical simulation.** The repaired MPS is a classically computed TT-SVD tensor network (88–150 parameters). Nothing here concerns quantum hardware or quantum advantage.
- **The copula reaches the same privacy level.** The Gaussian copula's attack AUC (0.4990) and distance metrics are at or slightly below the repaired MPS's. So the result is "MPS is less disclosive than SMOTE", not "MPS is the most private generator". The repaired MPS also sits slightly above the holdout reference on the model attack in 10/10 splits (descriptive).
- **Privacy only.** Nothing here concerns classification, fidelity or utility. Earlier work found SMOTE better than MPS on fidelity and TSTR utility.
- **Canonical MPS comparators** are available on 3 splits only.
