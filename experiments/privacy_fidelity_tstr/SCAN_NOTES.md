# Scan Notes: Privacy, Fidelity and TSTR Evaluation (Phase 0)

**Date:** 2026-10-26

**Repository:** `GokulM8/MPS-QCBM-Diabetes-Prediction` (origin), HEAD `f5cee21`.
- The working tree has uncommitted Gate 3 work: 5 modified files, reported in `reports/GENERATOR_AUDIT.md` §6.
- None of the files this study relies on are among them, except `experiments/experiment_B_mps_qcbm/mps_qcbm.py`. That file only gained a `layers != 1` guard, and `sample`, `encode` and `decode` are unchanged. Every saved model has `layers = 1`.

**Nothing listed below was modified.**

## 1. How a split is reproduced

- `prepare_data.load_raw_train_test(seed)` loads `diabetes_prediction_dataset.csv` (100,000 rows), applies `drop_duplicates` (giving 96,146), then a stratified 80/20 `train_test_split(random_state=seed)`.
- **Verified for all 10 C splits:** 76,916 / 19,230 rows, with **6,786 training diabetics and 1,696 test diabetics** on every split.
- Classifier features (`evaluate_downstream_fixed.real_feature_frame`): `HbA1c_level`, `age`, `blood_glucose_level`, `bmi` (raw units), plus `smoking_history` (integer codes 0–5).
- **Dataset precision**, measured from the data: HbA1c 1 decimal, age 2, glucose 0, BMI 2.

## 2. How SMOTE is regenerated exactly

`run_corrected_experiments.run_job` (C mode) calls:
```
evaluator.matched_smote(x_train, y_train, n_add, generator_seed, standardize=True)
```
with `n_add = int(n_min * r / 100)` (2,035 / 2,714 / 3,393).
- SMOTENC, k = 5, with categorical smoking.
- KNN runs on continuous features standardized with a scaler fitted on **all training rows**.
- The rows are inverse-transformed to raw units, then go through `build_augmented`.

**Hash check: PASSED.**
- Regenerated for split 42 / generator 11 and split 7777 / generator 33, at r = 30, 40 and 50.
- The `frame_sha256` of all **6 of 6** rebuilt training matrices equals the stored `train_matrix_sha256`.
- Both stores were checked: `reconciliation/corrected/per_run_results.csv` and the job's own `manifest.json`.

**Discrepancy with the brief:** `reconciliation/corrected/unit_level_results.csv` is aggregated to the **split level** and averages over generator seeds, so its `train_matrix_sha256` is empty (NaN) for SMOTE rows. Per-seed hashes are in `per_run_results.csv` and the manifests, and those were used.

## 3. How MPS samples are drawn and decoded

The runner calls `rce.mps_samples(model, n_add, generator_seed, minmax)`, which does the following:
1. `mps_qcbm.sample(model, n, seed=generator_seed)` draws states with `rng.choice(65536, n, p)` over the normalised `model["probs"]`.
2. The states become bits and then levels via `reshape(n, 4, 4) · (8, 4, 2, 1)`.
3. `decode_levels` gives level/15, then the inverse train-minority MinMax.

The saved files are CSV round-tripped (`%.17g`).

**Reproduction check: PASSED** for both splits above. A fresh draw from `model.pkl` equals the saved `mps_m50.csv` (atol 1e-12), and re-encoding the saved values gives back exactly the drawn levels.

- Draws are prefix-stable across n (tested earlier, in `tests/test_hybrid_smote_mps.py`).
- `model.pkl` is a dict containing `probs`, `cores`, `history` and so on; it loads with `pickle` and needs only numpy.

Other components:
- **Smoking** for MPS and the controls: `evaluator.sample_smoking(raw_train, n, generator_seed)`, i.e. the train-minority marginal.
- **Controls:**
  - `ctrl_uniform`: `uniform_control(n, gen·1000 + r, minmax)`;
  - `ctrl_marginal`: `marginal_control(n, gen·1000 + r + 500, minmax, encoded_minority)`.
- **Saved files:** `synthetic/{mps,ctrl_uniform,ctrl_marginal}_m{30,40,50}.csv` exist for all 10 × 3 jobs (the 10 splits are split across the two C directories). **SMOTE rows are not saved**; they are regenerated as in §2.

## 4. Discrepancies between documentation and code

| # | Documentation | Code or data | Handling |
|---|---|---|---|
| 1 | The README says `evaluate_downstream_fixed.py` "has the unfixed scaling bug: do not use its MPS rows" | The evaluator was repaired on 2026-10-25 (Task 4.5: synthetic rows are placed in the real rows' feature space, plus the range guard and hashes). The corrected-C reconciliation (586 integrity checks) and `reports/GENERATOR_AUDIT.md` F8 verify the repair. **The README statement is stale.** | Used only as `run_corrected_experiments.py` calls it (as instructed) |
| 2 | The brief: hashes are in `unit_level_results.csv` | They are split-level aggregates, with no per-seed hash | Verified against `per_run_results.csv` and the manifests (§2) |
| 3 | The brief: jitter = "level + U(0,1) on the 16-level scale", described as "uniform jitter inside each quantization bin" | `encode` uses `rint(x·15)`, so **level k's bin is [k − 0.5, k + 0.5]**. Adding U(0,1) would move about half of the rows into the neighbouring bin. | Implemented as **level + U(−0.5, 0.5)**, which matches the stated intent, then clipped to [0, 15] and the training-minority range. Logged in `PROTOCOL_DEVIATIONS.md` **before any result.** |
| 4 | The brief's leakage rule: "the test split is used only for classifier evaluation" | The brief's membership-inference design uses **test diabetics as non-members** | Test rows are used **only as evaluation data** (classifier evaluation and the MIA non-member set); nothing is fitted on them. Stated in `PROTOCOL.md`. |
| 5 | `README.md` / `research_report.md` describe the 4-feature MPS | It is a classical tensor-network simulation; nothing runs on quantum hardware | No quantum-advantage claim is made anywhere |
| 6 | The brief: `copulas` or a self-written copula | `copulas` is **not installed** | A short self-written Gaussian copula, documented in `PROTOCOL.md` |
| 7 | The brief: TSTR synthetic count "6,786 on a standard split" | 6,786 on all 10 splits (verified) | `n_tstr = n_min_train` per split |

## 5. Prior findings relevant to interpretation

- **Corrected C:** no MPS-vs-SMOTE difference in downstream F1 (Holm p = 1.0).
- **Ranking metrics barely move under any augmentation:** ROC-AUC 0.9747–0.9750.
- **Phase A** (`headroom.json`): 21% of training diabetics have HbA1c < 6.5 and glucose < 200, and they overlap heavily with non-diabetics.
- **Hybrid pilot:** STOP.
- **The D32 50-epoch MPS used here learns approximately the per-feature marginals** (Phase A, Stage B1, DF-1). Its samples are grid points; 7–13% are duplicates within a set, and none copies a real row.
