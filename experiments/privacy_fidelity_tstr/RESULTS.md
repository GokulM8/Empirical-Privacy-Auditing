# Results: Privacy, Fidelity and TSTR, MPS-QCBM vs SMOTE

**Date:** 2026-10-26

**Protocol:** `PROTOCOL.md` (SHA-256 `7a463e02…779a`), frozen before any result. Deviations D1 and D2 (`PROTOCOL_DEVIATIONS.md`) were both logged before any metric was examined.

**Data:** 10 corrected-C splits × 3 generator seeds; the unit is the split (n = 10); saved `model.pkl` files were used as they are (no retraining).

**Run:** 75 s on 4 workers, 0 failed jobs.

**Generated tables:** `results_tables.md`. Every test, with the same columns as the corrected reconciliation: `paired_tests.csv`.

MPS-QCBM here is a **classical tensor-network simulation**. Nothing in this study involves quantum hardware, and no quantum advantage is claimed.

## 1. Primary endpoint

**MPS is more private than SMOTE, but no more private than the trivial independent-marginal control, and it gives up utility and fidelity.**

**The result:**
- At r = 50, synthetic diabetics from **MPS-jitter** have a median distance to the closest real training diabetic (DCR) of **0.197 ± 0.005**, against **0.083 ± 0.001 for SMOTE**, in standardised units.
- The paired difference is **+0.114 [95% CI 0.111, 0.118]**: t-test p = 6e-14, exact Wilcoxon p = 0.002, MPS higher on **10 of 10** splits.
- **Noise-control sanity check:** S1 holds (uniform noise is the most private on 10 of 10 splits, DCR 0.770). The S2 relative position is ρ = 0.17, so MPS is far from uniform noise.
- **By the preregistered rule, MPS wins the primary privacy endpoint.**

**But this privacy is not specific to MPS:**
- MPS's DCR sits next to the **independent-marginal control** (`ctrl_marginal`, 0.171) and the **Gaussian copula** (0.162).
- Grid MPS (0.179) is close to `ctrl_marginal` as well. About half of the jitter arm's extra distance comes from the jitter itself.
- Membership-inference AUC is about 0.50 for MPS, the copula and both controls, against **0.643 for SMOTE**.

That is what Phase A found: this D32 MPS learns approximately the per-feature marginals. Its privacy is the privacy of a marginal model, not of a dependence-aware one.

**And it comes with worse fidelity and worse utility.** SMOTE outperformed MPS on every fidelity metric and on TSTR PR-AUC and ROC-AUC (§3). **Privacy alone is not a win.**

## 2. Track verdicts (Holm within each track; the wording rule is in `PROTOCOL.md` §6)

| Track | Verdict (MPS vs SMOTE) |
|---|---|
| **E: privacy (primary)** | **MPS outperformed SMOTE**: median DCR at r = 50, +0.114 |
| **E: privacy (secondary, 15 tests)** | **MPS outperformed SMOTE on all 15:** both MPS variants on DCR at r = 30/40/50, DCR p5, the fraction below the real-to-real p5, NNDR, exact matches and \|MIA AUC − 0.5\| |
| **D: fidelity (14 MPS-vs-SMOTE tests)** | **SMOTE outperformed MPS on all 14** (Wasserstein, JS, Pearson and Spearman correlation difference, MMD², discriminator \|AUC − 0.5\|, cluster mixing; both MPS variants) |
| **B: TSTR, XGBoost** | **SMOTE outperformed MPS** on F1, PR-AUC and ROC-AUC, for both MPS variants |
| **B: TSTR, logistic regression** | F1: **statistically equivalent** (no significant difference; not a formal equivalence test). PR-AUC and ROC-AUC: **SMOTE outperformed MPS**, by tiny margins (−0.0009 and −0.0006) |

## 3. Tables

Values are mean ± SD across the 10 split-level means. Differences are treatment − comparator with a 95% t CI. The copula and controls are shown for context; full rows are in `results_tables.md` and `paired_tests.csv`.

### 3.1 Track E: privacy, r = 50

| Generator | Median DCR ↑ | DCR p5 ↑ | Fraction below real-to-real p5 ↓ | Median NNDR ↑ | Exact-match rate ↓ | MIA AUC (0.5 = none) |
|---|---|---|---|---|---|---|
| mps_jitter | **0.197 ± 0.005** | 0.081 ± 0.002 | 0.0005 | 0.836 | 0.0000 | 0.504 ± 0.007 |
| mps_grid | 0.179 ± 0.008 | 0.072 ± 0.013 | 0.0013 | 0.830 | 0.0004 | 0.503 ± 0.010 |
| smote | 0.083 ± 0.001 | 0.008 ± 0.000 | 0.105 | 0.597 | 0.0134 | **0.643 ± 0.006** |
| ctrl_marginal | 0.171 ± 0.007 | 0.071 ± 0.013 | 0.0015 | 0.825 | 0.0005 | 0.503 ± 0.009 |
| gaussian_copula | 0.162 ± 0.001 | 0.017 ± 0.001 | 0.050 | 0.787 | 0.0352 | 0.505 ± 0.006 |
| ctrl_uniform | 0.770 ± 0.033 | 0.191 ± 0.002 | 0.0001 | 0.876 | 0.0000 | 0.503 ± 0.006 |

| Test | Difference [95% CI] | p (t) | Wilcoxon p | Holm p |
|---|---|---|---|---|
| **PRIMARY:** mps_jitter − smote, median DCR at r = 50 | **+0.1141 [+0.1107, +0.1175]** | 5.9e-14 | 0.002 | — |
| mps_grid − smote, median DCR at r = 50 | +0.0954 [+0.0897, +0.1012] | < 1e-9 | 0.002 | < 1e-8 |
| mps_jitter − smote, median DCR at r = 30 / 40 | +0.113 / +0.113 | < 1e-9 | 0.002 | < 1e-8 |
| mps_jitter − smote, \|MIA AUC − 0.5\| | −0.134 [−0.138, −0.130] | < 1e-9 | 0.002 | < 1e-8 |
| mps_jitter − smote, exact-match rate | −0.0134 [−0.0140, −0.0128] | < 1e-9 | 0.002 | < 1e-8 |

SMOTE's MIA AUC of 0.64 means a real training diabetic is closer to some SMOTE row than a test diabetic is, 64% of the time. That is a measurable membership signal, and it is expected from interpolating between real records.

### 3.2 Track D: fidelity, r = 50 (against all training diabetics)

| Generator | Wasserstein/SD ↓ | JS ↓ | \|Δ Pearson\| ↓ | \|Δ Spearman\| ↓ | MMD² ↓ | Discriminator AUC (0.5 best) | Cluster-mix deviation ↓ |
|---|---|---|---|---|---|---|---|
| mps_jitter | 0.074 | 0.191 | 0.028 | 0.034 | 0.0022 | 0.9997 | 0.015 |
| mps_grid | 0.108 | 0.358 | 0.028 | 0.034 | 0.0021 | 1.0000 | 0.015 |
| smote | 0.035 | 0.095 | 0.011 | 0.011 | 0.0007 | 0.985 | 0.006 |
| ctrl_marginal | 0.090 | 0.352 | 0.028 | 0.034 | 0.0012 | 1.0000 | 0.007 |
| **gaussian_copula** | **0.019** | **0.025** | **0.007** | 0.013 | 0.0010 | **0.512** | 0.008 |
| ctrl_uniform | 1.197 | 0.504 | 0.031 | 0.037 | 0.285 | 1.0000 | 0.279 |

- **SMOTE beats MPS-jitter** on every row (Holm p ≤ 0.0013). For example: Wasserstein/SD +0.039 [+0.032, +0.046], |ΔPearson| +0.017 [+0.015, +0.019].
- **MPS's correlation error equals that of the independent-marginal control** (0.028). MPS reproduces almost none of the joint structure.
- **Discriminator caveat:** an AUC of about 1.0 for every grid-valued or jittered arm, and 0.985 for SMOTE, mostly reflects *value-lattice* detectability. Real HbA1c and glucose take only 13 values each. The copula's empirical-quantile sampling mostly lands on real values (AUC 0.51). This metric is therefore dominated by discreteness rather than by distribution shape.
- Unique fraction (descriptive): grid MPS 0.67; jitter, SMOTE and copula about 1.0.

### 3.3 Track B: TSTR (real non-diabetics + 6,786 synthetic diabetics; real training diabetics excluded)

| Generator | XGBoost F1 | XGBoost PR-AUC | XGBoost ROC-AUC | Logistic F1 | Logistic PR-AUC | Logistic ROC-AUC |
|---|---|---|---|---|---|---|
| **TRTR (real data; the ceiling)** | 0.801 ± 0.009 | **0.873 ± 0.006** | **0.975 ± 0.001** | 0.723 | 0.811 | 0.958 |
| mps_jitter | 0.801 ± 0.009 | 0.826 ± 0.008 | 0.951 ± 0.003 | 0.722 | 0.810 | 0.958 |
| mps_grid | **0.554 ± 0.061** | 0.805 ± 0.009 | 0.914 ± 0.008 | 0.722 | 0.810 | 0.958 |
| smote | 0.802 ± 0.009 | 0.856 ± 0.006 | 0.970 ± 0.001 | 0.722 | 0.811 | 0.958 |
| gaussian_copula | 0.801 ± 0.009 | **0.868 ± 0.006** | **0.973 ± 0.001** | 0.722 | 0.811 | 0.958 |
| ctrl_marginal | 0.545 ± 0.069 | 0.803 ± 0.010 | 0.911 ± 0.005 | 0.723 | 0.810 | 0.958 |
| ctrl_uniform | 0.801 ± 0.009 | 0.784 ± 0.009 | 0.893 ± 0.008 | 0.690 | 0.767 | 0.936 |

| Test (XGBoost) | Difference [95% CI] | Holm p | Statement |
|---|---|---|---|
| mps_jitter − smote, F1 | −0.0008 [−0.0012, −0.0003] | 0.028 | SMOTE outperformed MPS (negligible size) |
| mps_jitter − smote, PR-AUC | **−0.030 [−0.033, −0.028]** | < 1e-8 | SMOTE outperformed MPS |
| mps_jitter − smote, ROC-AUC | −0.019 [−0.021, −0.017] | < 1e-8 | SMOTE outperformed MPS |
| mps_grid − smote, F1 | **−0.248 [−0.293, −0.203]** | < 1e-8 | SMOTE outperformed MPS |
| mps_jitter − gaussian_copula, PR-AUC | −0.042 [−0.045, −0.039] | < 1e-8 | gaussian_copula outperformed MPS |
| mps_jitter − ctrl_uniform, PR-AUC | +0.042 [+0.038, +0.046] | < 1e-8 | MPS outperformed ctrl_uniform |
| mps_jitter − ctrl_uniform, F1 | −0.0001 [−0.0015, +0.0014] | 1.0 | statistically equivalent |

**What the TSTR table shows:**
- **F1 at threshold 0.5 does not separate the generators:** even uniform noise reaches F1 0.801. About 67–69% of test diabetics have HbA1c > 6.6 or glucose > 200, values no non-diabetic in the dataset has (non-diabetic maxima: HbA1c 6.6, glucose 200; checked on splits 42, 102 and 7777). Any positives placed there reproduce the threshold rule, which is why recall is about 0.67 for every generator with F1 ≈ 0.80. **Only PR-AUC and ROC-AUC show utility.** There the order is: TRTR 0.873 > copula 0.868 > SMOTE 0.856 > MPS-jitter 0.826 > MPS-grid 0.805 ≈ marginal control 0.803 > uniform 0.784.
- **Grid-valued arms collapse XGBoost recall** (MPS-grid F1 0.554, marginal control 0.545). Their HbA1c and glucose values sit on grid points that never occur in real data, and the trees split at those lattice positions. Jitter removes the artifact (F1 0.801), and logistic regression is unaffected.
- **With logistic regression all generators are within 0.001 of the real-data ceiling,** except uniform noise. The linear model is too simple to benefit from or be hurt by the joint structure.

## 4. Where `ctrl_uniform` and `gaussian_copula` sit

- **`ctrl_uniform`:** the most private by construction (DCR 0.770) and the worst on fidelity (MMD² 0.285) and on ranking utility (XGBoost PR-AUC 0.784). It confirms the orientation of the privacy metrics (S1). Its F1 equalling everyone else's confirms that F1 at 0.5 is not a utility measure here.
- **`gaussian_copula`:** **the best trade-off among the synthetic generators in this study.**
  - Privacy similar to MPS on DCR (0.162) and MIA (0.505), though with more near-copies than MPS (fraction below the real-to-real p5: 0.050; exact matches 3.5%, from its empirical-quantile sampling of discrete features).
  - Fidelity: the best of all generators.
  - TSTR PR-AUC 0.868, against SMOTE's 0.856 and the real ceiling of 0.873.
  - **The copula-vs-SMOTE contrast was not preregistered,** so this is descriptive. MPS-jitter vs copula *was* tested: **the copula outperformed MPS** on all 7 fidelity metrics and on XGBoost and logistic PR-AUC and ROC-AUC (Holm p < 0.02).

## 5. Interpretation

The data show a **privacy-utility trade-off, not an MPS advantage.**
- MPS samples are far from real records because the model does not capture the records' joint structure. Their privacy matches the independent-marginal control, and their fidelity and TSTR utility are below SMOTE's.
- SMOTE is the reverse: higher fidelity and utility, achieved by interpolating near real records (10.5% below the real-to-real p5 distance; MIA AUC 0.64).
- A simple Gaussian copula gets both MPS-level privacy and better-than-SMOTE utility in this setting.
- Together with the earlier findings (Stage B1, the dependency-recovery diagnostic, DF-1), this indicates the **current MPS generator offers no privacy advantage beyond what a marginal model provides.**

## 6. Protocol deviations

- **D1 (logged before any result):** jitter is implemented as level + U(−0.5, 0.5), inside the `rint` quantisation bin, instead of the brief's U(0, 1), which would cross bins.
- **D2 (logged before any metric was examined):** a job-directory bug in the new runner read the incomplete leftover copy of split 1023. It was fixed to follow the reconciliation's mapping, and the **full study was rerun.** The failed attempt is preserved in `attempt1_20261026_failed_job_dir_bug/` and was not analysed.

**No metric, threshold, ratio or endpoint was changed.**

## 7. Limitations

- **One dataset:** the Kaggle diabetes prediction data, of unrecorded provenance. The 10 splits share training rows, so they are not independent datasets.
- **Classical simulation:** the MPS-QCBM is a classical tensor-network model. **No quantum-advantage claim** is made or supported.
- **Membership inference is distance-based only.** No shadow-model or likelihood-ratio attacks were run, so a near-0.5 AUC is not a formal privacy guarantee. DCR and NNDR are heuristic privacy proxies, not differential privacy.
- **Only the canonical D32 / 50-epoch MPS was evaluated.** No improved generator has passed a generator-quality gate (Stage B1, the dependency diagnostic, DF-1).
- **Discriminator AUC and XGBoost F1 are sensitive to value-lattice effects** (§3.2, §3.3).
- **Smoking** is drawn independently for MPS, the copula and the controls, but jointly by SMOTENC. Privacy and fidelity used the 4 continuous features only; TSTR includes smoking.
- **The test sets have been evaluated in earlier studies,** and they are not fresh confirmation data. Here they were used only as evaluation data (classifier test and MIA non-members).
- **NumPy uses Apple Accelerate BLAS on this machine,** which emits spurious "divide by zero / overflow in matmul" warnings. Affected results were checked: they are finite and agree with a BLAS-free `einsum` to 4e-16.

## 8. Reproduction

From the repository root:

```
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; PY=/opt/miniconda3/bin/python
$PY -I experiments/privacy_fidelity_tstr/run_pft.py --output <new dir> --splits 42 --gens 11 --workers 1   # smoke
$PY -I experiments/privacy_fidelity_tstr/run_pft.py --output <new dir> --workers 4                        # full
$PY -I experiments/privacy_fidelity_tstr/analyze_pft.py --dir <that dir>
$PY -m pytest -q -p no:cacheprovider tests/test_privacy_fidelity_tstr.py
```

**Tests:** `tests/test_privacy_fidelity_tstr.py` has 9 passing tests:
- DCR, NNDR, exact matches and MIA on a toy example;
- the leave-one-out threshold;
- jitter staying inside its bin;
- **the SMOTE hash matches the corrected run;**
- **no test rows in any generator** (outputs are identical when the test data are replaced with NaN);
- saved-MPS reproduction;
- the copula's range and correlation;
- the TSTR matrix excludes real diabetics;
- the canonical job mapping.

**Full suite:** 138 passed (`logs/tests_final.txt`).
