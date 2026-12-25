# Generated tables (analyze_pcs.py)

## Privacy (design B1; 9 runs; mean ± SD)
| method | median DCR | DCR p5 | near-copy rate | exact-match rate | NNDR | distance-MIA AUC | **model-attack AUC** | attack TPR@1%FPR | permuted-label AUC (chance) |
|---|---|---|---|---|---|---|---|---|---|
| holdout_reference | 0.1794 ± 0.0009 | 0.0396 ± 0.0104 | 0.0466 ± 0.0058 | 0.0268 ± 0.0010 | 0.7846 ± 0.0051 | n/a (these rows are the non-members) | 0.4968 ± 0.0116 | 0.0093 ± 0.0061 | 0.4985 ± 0.0187 |
| repaired_mps | 0.1847 ± 0.0025 | 0.0371 ± 0.0041 | 0.0362 ± 0.0061 | 0.0003 ± 0.0004 | 0.8010 ± 0.0050 | 0.4931 ± 0.0073 | 0.5055 ± 0.0149 | 0.0108 ± 0.0064 | 0.5057 ± 0.0176 |
| mps_jitter | 0.2155 ± 0.0091 | 0.0887 ± 0.0043 | 0.0017 ± 0.0008 | 0.0000 ± 0.0000 | 0.8321 ± 0.0056 | 0.4956 ± 0.0130 | 0.4994 ± 0.0181 | 0.0079 ± 0.0060 | 0.5074 ± 0.0282 |
| gaussian_copula | 0.1845 ± 0.0042 | 0.0321 ± 0.0063 | 0.0477 ± 0.0042 | 0.0284 ± 0.0031 | 0.7883 ± 0.0059 | 0.4963 ± 0.0101 | 0.4962 ± 0.0157 | 0.0072 ± 0.0049 | 0.4966 ± 0.0247 |
| smote | 0.0928 ± 0.0014 | 0.0094 ± 0.0006 | 0.1546 ± 0.0194 | 0.0140 ± 0.0032 | 0.5878 ± 0.0158 | 0.5954 ± 0.0046 | 0.5451 ± 0.0120 | 0.0533 ± 0.0141 | 0.4932 ± 0.0274 |
| independent_marginal | 0.1918 ± 0.0036 | 0.0427 ± 0.0052 | 0.0304 ± 0.0067 | 0.0004 ± 0.0006 | 0.8011 ± 0.0072 | 0.4893 ± 0.0065 | 0.4957 ± 0.0236 | 0.0108 ± 0.0061 | 0.5020 ± 0.0247 |
| canonical_mps_grid | 0.2046 ± 0.0130 | 0.0801 ± 0.0150 | 0.0060 ± 0.0075 | 0.0000 ± 0.0000 | 0.8278 ± 0.0118 | 0.5008 ± 0.0153 | 0.5017 ± 0.0175 | 0.0118 ± 0.0112 | 0.4959 ± 0.0166 |

## Primary endpoint
| family | contrast | metric | n | mean T | mean C | diff [95% CI] | p (t) | Wilcoxon p | Holm p | statement |
|---|---|---|---|---|---|---|---|---|---|---|
| primary | repaired_mps − smote | model_attack_auc | 9 | 0.5055 | 0.5451 | -0.0396 [-0.0573, -0.0219] | 0.000854 | 0.00391 | 0.000854 | MPS outperformed SMOTE |

Split-level sensitivity (n = 3):
| family | contrast | metric | n | mean T | mean C | diff [95% CI] | p (t) | Wilcoxon p | Holm p | statement |
|---|---|---|---|---|---|---|---|---|---|---|
| primary_sensitivity_split_level | repaired_mps − smote | model_attack_auc | 3 | 0.5055 | 0.5451 | -0.0396 [-0.0769, -0.0023] | 0.0448 | 0.25 | 0.0448 | MPS outperformed SMOTE |

## Family P1
| family | contrast | metric | n | mean T | mean C | diff [95% CI] | p (t) | Wilcoxon p | Holm p | statement |
|---|---|---|---|---|---|---|---|---|---|---|
| P1 | repaired_mps − smote | dcr_median | 9 | 0.1847 | 0.0928 | +0.0919 [+0.0899, +0.0939] | 6.7e-14 | 0.00391 | 4.02e-13 | MPS outperformed SMOTE |
| P1 | repaired_mps − smote | dcr_p5 | 9 | 0.0371 | 0.0094 | +0.0277 [+0.0246, +0.0309] | 3.62e-08 | 0.00391 | 7.24e-08 | MPS outperformed SMOTE |
| P1 | repaired_mps − smote | frac_below_rr_p5 | 9 | 0.0362 | 0.1546 | -0.1185 [-0.1312, -0.1058] | 2.29e-08 | 0.00391 | 6.86e-08 | MPS outperformed SMOTE |
| P1 | repaired_mps − smote | exact_match_rate | 9 | 0.0003 | 0.0140 | -0.0137 [-0.0162, -0.0111] | 1.79e-06 | 0.00391 | 1.79e-06 | MPS outperformed SMOTE |
| P1 | repaired_mps − smote | mia_auc_dev | 9 | 0.0085 | 0.0954 | -0.0869 [-0.0908, -0.0829] | 2.51e-11 | 0.00391 | 1.26e-10 | MPS outperformed SMOTE |
| P1 | repaired_mps − smote | nndr_median | 9 | 0.8010 | 0.5878 | +0.2132 [+0.1994, +0.2270] | 4.29e-10 | 0.00391 | 1.71e-09 | MPS outperformed SMOTE |

## Family P2
| family | contrast | metric | n | mean T | mean C | diff [95% CI] | p (t) | Wilcoxon p | Holm p | statement |
|---|---|---|---|---|---|---|---|---|---|---|
| P2 | mps_jitter − smote | model_attack_auc | 9 | 0.4994 | 0.5451 | -0.0457 [-0.0611, -0.0303] | 0.000132 | 0.00391 | 0.000203 | MPS outperformed SMOTE |
| P2 | mps_jitter − smote | model_attack_tpr_at_1pct_fpr | 9 | 0.0079 | 0.0533 | -0.0454 [-0.0563, -0.0345] | 1.17e-05 | 0.00391 | 3.51e-05 | MPS outperformed SMOTE |
| P2 | repaired_mps − smote | model_attack_tpr_at_1pct_fpr | 9 | 0.0108 | 0.0533 | -0.0424 [-0.0562, -0.0287] | 0.000102 | 0.00391 | 0.000203 | MPS outperformed SMOTE |

## Family S
| family | contrast | metric | n | mean T | mean C | diff [95% CI] | p (t) | Wilcoxon p | Holm p | statement |
|---|---|---|---|---|---|---|---|---|---|---|
| S | +mps_jitter − +smote | attribution_distance_vs_original (augmentation) | 10 | 1.2577 | 1.1444 | +0.1133 [+0.0846, +0.1420] | 9.05e-06 | 0.00195 | 5.43e-05 | SMOTE outperformed MPS |
| S | +mps_jitter − +smote | kendall_tau_vs_original (augmentation) | 10 | 1.0000 | 1.0000 | +0.0000 [+0.0000, +0.0000] | 1 | nan | 1 | statistically equivalent (no significant difference; no formal equivalence test) |
| S | +repaired_mps − +smote | attribution_distance_vs_original (augmentation) | 3 | 1.3326 | 1.1647 | +0.1680 [+0.0617, +0.2742] | 0.0209 | 0.25 | 0.105 | statistically equivalent (no significant difference; no formal equivalence test) |
| S | +repaired_mps − +smote | kendall_tau_vs_original (augmentation) | 3 | 1.0000 | 1.0000 | +0.0000 [+0.0000, +0.0000] | 1 | nan | 1 | statistically equivalent (no significant difference; no formal equivalence test) |
| S | tstr_mps_jitter − tstr_smote | attribution_distance_vs_original (tstr) | 10 | 5.0882 | 2.7240 | +2.3642 [+2.2593, +2.4691] | 2.16e-12 | 0.00195 | 1.73e-11 | SMOTE outperformed MPS |
| S | tstr_mps_jitter − tstr_smote | kendall_tau_vs_original (tstr) | 10 | 0.8467 | 1.0000 | -0.1533 [-0.1855, -0.1211] | 1.91e-06 | 0.00195 | 1.34e-05 | SMOTE outperformed MPS |
| S | tstr_repaired_mps − tstr_smote | attribution_distance_vs_original (tstr) | 3 | 2.5052 | 2.7264 | -0.2213 [-0.4257, -0.0169] | 0.0431 | 0.25 | 0.173 | statistically equivalent (no significant difference; no formal equivalence test) |
| S | tstr_repaired_mps − tstr_smote | kendall_tau_vs_original (tstr) | 3 | 1.0000 | 1.0000 | +0.0000 [+0.0000, +0.0000] | 1 | nan | 1 | statistically equivalent (no significant difference; no formal equivalence test) |

## Split-level sensitivity (descriptive)
| family | contrast | metric | n | mean T | mean C | diff [95% CI] | p (t) | Wilcoxon p | Holm p | statement |
|---|---|---|---|---|---|---|---|---|---|---|
| P1_sensitivity_split_level | repaired_mps − smote | dcr_median | 3 | 0.1847 | 0.0928 | +0.0919 [+0.0876, +0.0962] | 0.000121 | 0.25 | 0.000483 | MPS outperformed SMOTE |
| P1_sensitivity_split_level | repaired_mps − smote | frac_below_rr_p5 | 3 | 0.0362 | 0.1546 | -0.1185 [-0.1610, -0.0759] | 0.0069 | 0.25 | 0.0138 | MPS outperformed SMOTE |
| P1_sensitivity_split_level | repaired_mps − smote | mia_auc_dev | 3 | 0.0085 | 0.0954 | -0.0869 [-0.0925, -0.0813] | 0.000227 | 0.25 | 0.00068 | MPS outperformed SMOTE |
| P2_sensitivity_split_level | mps_jitter − smote | model_attack_auc | 3 | 0.4994 | 0.5451 | -0.0457 [-0.0902, -0.0011] | 0.0478 | 0.25 | 0.0478 | MPS outperformed SMOTE |

## SHAP global importance and distances (10 splits; +repaired_mps / tstr_repaired_mps rows use 3 splits)
| model                |   mean_abs_shap_HbA1c_level |   mean_abs_shap_age |   mean_abs_shap_blood_glucose_level |   mean_abs_shap_bmi |   mean_abs_shap_smoking_history |   attribution_distance_vs_original |   kendall_tau_vs_original |   test_roc_auc |
|:---------------------|----------------------------:|--------------------:|------------------------------------:|--------------------:|--------------------------------:|-----------------------------------:|--------------------------:|---------------:|
| +ctrl_marginal       |                      2.9402 |              0.8376 |                              2.1777 |              0.4868 |                          0.1971 |                             1.1189 |                    1      |         0.9749 |
| +gaussian_copula     |                      2.9698 |              0.7843 |                              2.1742 |              0.4841 |                          0.2041 |                             1.1751 |                    1      |         0.9752 |
| +mps_jitter          |                      3.0118 |              0.7907 |                              2.1489 |              0.4249 |                          0.1975 |                             1.2577 |                    1      |         0.975  |
| +repaired_mps        |                      2.9543 |              0.6789 |                              2.1408 |              0.4006 |                          0.2502 |                             1.3326 |                    1      |         0.9745 |
| +smote               |                      3.0211 |              0.8597 |                              2.1696 |              0.4327 |                          0.1821 |                             1.1444 |                    1      |         0.975  |
| original             |                      2.7731 |              0.8913 |                              2.1096 |              0.4657 |                          0.1885 |                             0      |                    1      |         0.9749 |
| tstr_ctrl_marginal   |                      2.4352 |              0.6811 |                              2.4282 |              2.9167 |                          0.1295 |                             7.7373 |                    0.3533 |         0.911  |
| tstr_gaussian_copula |                      2.7304 |              1.0796 |                              2.0687 |              0.6734 |                          0.2947 |                             1.7265 |                    1      |         0.9733 |
| tstr_mps_jitter      |                      3.5258 |              0.7017 |                              2.7661 |              0.7912 |                          0.2211 |                             5.0882 |                    0.8467 |         0.9512 |
| tstr_repaired_mps    |                      2.5044 |              1.286  |                              1.8409 |              0.3912 |                          0.2331 |                             2.5052 |                    1      |         0.9603 |
| tstr_smote           |                      2.9304 |              0.9706 |                              2.0854 |              0.4919 |                          0.2112 |                             2.724  |                    1      |         0.9702 |

## SHAP, splits 42/102/256 only (all models on the same 3 splits)
| model                |   mean_abs_shap_HbA1c_level |   mean_abs_shap_age |   mean_abs_shap_blood_glucose_level |   mean_abs_shap_bmi |   mean_abs_shap_smoking_history |   attribution_distance_vs_original |   kendall_tau_vs_original |   test_roc_auc |
|:---------------------|----------------------------:|--------------------:|------------------------------------:|--------------------:|--------------------------------:|-----------------------------------:|--------------------------:|---------------:|
| +ctrl_marginal       |                      2.9238 |              0.8287 |                              2.1813 |              0.5018 |                          0.1973 |                             1.1318 |                    1      |         0.9742 |
| +gaussian_copula     |                      2.9561 |              0.781  |                              2.1698 |              0.4729 |                          0.208  |                             1.1882 |                    1      |         0.9746 |
| +mps_jitter          |                      2.9883 |              0.7868 |                              2.1541 |              0.4331 |                          0.2084 |                             1.2658 |                    1      |         0.9744 |
| +repaired_mps        |                      2.9543 |              0.6789 |                              2.1408 |              0.4006 |                          0.2502 |                             1.3326 |                    1      |         0.9745 |
| +smote               |                      3.0068 |              0.8495 |                              2.1655 |              0.4397 |                          0.1857 |                             1.1647 |                    1      |         0.9742 |
| original             |                      2.7457 |              0.8779 |                              2.098  |              0.4627 |                          0.1902 |                             0      |                    1      |         0.9742 |
| tstr_ctrl_marginal   |                      2.5253 |              0.726  |                              2.4051 |              2.881  |                          0.1291 |                             7.7467 |                    0.3556 |         0.9093 |
| tstr_gaussian_copula |                      2.7167 |              1.0841 |                              2.0534 |              0.6749 |                          0.295  |                             1.7204 |                    1      |         0.9723 |
| tstr_mps_jitter      |                      3.5163 |              0.6767 |                              2.7456 |              0.813  |                          0.2213 |                             5.0654 |                    0.8444 |         0.9507 |
| tstr_repaired_mps    |                      2.5044 |              1.286  |                              1.8409 |              0.3912 |                          0.2331 |                             2.5052 |                    1      |         0.9603 |
| tstr_smote           |                      2.9053 |              0.9629 |                              2.0959 |              0.4712 |                          0.2154 |                             2.7264 |                    1      |         0.9694 |
