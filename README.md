# Curated source code for “Empirical Privacy Auditing of Synthetic Diabetic Data”

This package contains the principal source files and supporting protocols for the experiments reported in the manuscript. It intentionally excludes unrelated exploratory experiments, obsolete/invalidated runs, large intermediate outputs, logs, model pickles, and the original dataset.

## Included experiment groups

1. **Canonical MPS-QCBM and matched augmentation/utility/fidelity pipeline** — `experiments/experiment_B_mps_qcbm/` and `run_corrected_experiments.py`.
2. **Repaired MPS-QCBM representation and TT-SVD estimator** — `experiments/mps_improvement/tt_svd/`, with shared B1 utilities in `experiments/mps_improvement/stage_b1/`.
3. **Ten-split privacy confirmation** — `experiments/privacy_confirmation_10split/`.
4. **Membership-attack and SHAP confirmation** — `experiments/privacy_confirmation_shap/`.
5. **Fidelity and train-on-synthetic/test-on-real (TSTR) evaluation** — `experiments/privacy_fidelity_tstr/`.
6. **Paper figure-generation scripts** — `paper_figures/`.
7. **Focused tests** — `tests/`.

## Dataset note

The original `diabetes_prediction_dataset.csv` is deliberately not included in this repository. The dataset can be obtained from its original source:

**Source:** [Diabetes Prediction Dataset – Kaggle](https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset/data)

The Kaggle dataset does not specify an open license. Users are responsible for reviewing the dataset's terms and verifying that their intended use and redistribution comply with the applicable conditions.

After obtaining the dataset, place `diabetes_prediction_dataset.csv` in the location expected by the original experiment scripts, or update the configured data path accordingly.

## Environment

Use Python 3.10 or newer. Install dependencies with:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For runs that execute PyTorch and XGBoost in one process, set `OMP_NUM_THREADS=1` as documented in the original repository. Use a fresh output directory: the experiment drivers are designed not to overwrite existing outputs.

## Reproduction entry points

The experiment-specific README/PROTOCOL/RESULTS files are retained alongside the code. Start with those documents before running a pipeline. The main entry points are:

- `experiments/privacy_confirmation_10split/run_pc10.py` — ten-split privacy confirmation.
- `experiments/privacy_confirmation_shap/run_pcs.py` — membership attack and SHAP analysis.
- `experiments/privacy_fidelity_tstr/run_pft.py` — fidelity, privacy-distance and TSTR evaluation.
- `paper_figures/make_all.py` — paper figure generation (requires the corresponding experiment outputs).

This is a curated research-source bundle, not a turnkey reproduction environment: the original dataset and some run-specific output artifacts are intentionally omitted.
