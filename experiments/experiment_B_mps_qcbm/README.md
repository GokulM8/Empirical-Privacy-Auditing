# Experiment B: MPS-QCBM synthetic diabetes data

This directory contains a leakage-safe pilot for generating minority-class,
cross-sectional synthetic diabetes records. The generator is a **classical
simulation of an MPS Born machine**, not a quantum-hardware execution and not
a claim of quantum advantage.

## Verified protocol

The source CSV has 100,000 rows and 3,854 duplicates. The frozen Springer
artifacts contain 96,146 unique rows with a stratified 80/20 split (seed 42):
76,916 training rows and 19,230 test rows. The test artifact is loaded and
validated but is never used to fit the generator, scalers, SMOTE, or model
selection.

The generator uses minority training rows only and four continuous features:
`HbA1c_level`, `age`, `blood_glucose_level`, and `bmi`. Each train-only-minority
MinMax-scaled feature is quantized to `b` bits. A tensor-train amplitude model
with bond dimension `D` defines

$$p(x) = |A(x)|^2 / \sum_{x'} |A(x')|^2,$$

and is fitted with smoothed negative log likelihood

$$L = -\sum_x \hat p(x)\log(p(x)+\epsilon).$$

Samples are decoded with the persisted train-only scaler. Smoking history is
sampled only for the downstream comparison from the minority training
categorical distribution; it is not fabricated into the generator's four
continuous-feature output.

## Commands

From the repository root:

```bash
python experiments/experiment_B_mps_qcbm/data_audit.py
pytest -q experiments/experiment_B_mps_qcbm/tests
python experiments/experiment_B_mps_qcbm/train_generator.py
python experiments/experiment_B_mps_qcbm/generate_samples.py
python experiments/experiment_B_mps_qcbm/evaluate_generation.py
python experiments/experiment_B_mps_qcbm/evaluate_downstream.py
python experiments/experiment_B_mps_qcbm/smoke_test.py
python experiments/experiment_B_mps_qcbm/verify_results.py
```

The configured pilot uses bond dimension 4, 4 bits per feature, one MPS
layer, 20 epochs, and augmentation ratios 30%, 40%, and 50%. The implementation
is deterministic for the configured seed. A smaller smoke check is the pytest
command above; it trains a two-epoch 16-state model and checks the frozen split.

The detailed measured-result and readiness assessment is in
`verification_report.md`. The smoke command writes only to
`outputs/smoke_run/` and checks that Experiment 1 outputs are unchanged.

## Outputs

- `outputs/audit_report.csv`: raw and frozen data audit.
- `outputs/mps_model/`: model, training history, scaler, and dataset fingerprint.
- `outputs/synthetic/`: generated continuous minority samples.
- `outputs/generation_evaluation/metrics.csv`: distribution, range, duplicate,
  and correlation checks.
- `outputs/downstream_results/comparison.csv`: original, SMOTE, and MPS-QCBM
  XGBoost metrics on the untouched frozen test set.
- `figures/`: real-versus-generated marginal distribution plots.

**Output provenance (2026-10-25, ledger L23):** `downstream_results/` and
`generation_evaluation/` date from 2026-10-10 (a bond_dim 4 run). `mps_model/`
and `synthetic/` were overwritten on 2026-10-18 by a bond_dim 32 run, so the
tables and the model in this folder do not come from the same run.

**Evaluator status:** `evaluate_downstream.py` is scale-consistent (it fits the
standardizer on raw training rows). `evaluate_downstream_fixed.py` is **not**:
its MPS rows are INVALIDATED (scaling bug, unfixed). See
`../../research_report.md`.

## Status and limitations

Completed: repository/data audit, frozen split verification, train-only
preprocessing, bond-dimension-controlled MPS prototype, reproducible sampling,
quality metrics, plots, downstream pilot, and focused automated tests.

Pending: repeated multi-seed uncertainty estimates, bond-dimension and
resolution ablations, validation-based ratio selection, calibration plots,
formal privacy analysis, and a classical VAE or classical tensor-network
baseline. These are not represented as completed results. The present data is
cross-sectional; no longitudinal progression or clinical utility claim is
made.
