"""Regression tests for the repaired evaluate_downstream_fixed.py and run_corrected_experiments.py.

The pre-repair evaluator put synthetic rows on a different feature scale from the
real rows (identity "standardizer" in frozen mode, standardized synthetic next to
raw real rows in independent mode). These tests fail if that, test leakage into
generator fitting, unmatched augmentation, or stale-output reuse comes back.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import run_corrected_experiments as runner  # noqa: E402
import evaluate_downstream_fixed as evaluator  # noqa: E402  (path added by the runner import)
from prepare_data import CONTINUOUS_FEATURES, fit_standardizer, load_frozen_split, load_raw_train_test  # noqa: E402

HISTORICAL_SYNTHETIC = REPO / "experiment_B_mps_qcbm_multi" / "seed_42" / "experiment_B_mps_qcbm" / "outputs" / "synthetic" / "synthetic_50.csv"


@pytest.fixture(scope="module")
def frozen():
    frozen_train, frozen_test = load_frozen_split()
    raw_train, raw_test = load_raw_train_test(seed=42)
    return frozen_train, frozen_test, raw_train, raw_test


@pytest.fixture(scope="module")
def generated():
    return pd.read_csv(HISTORICAL_SYNTHETIC)


def fake_trainer(counts, shape, *, bond_dim, layers, lr, epochs, seed):
    probs = counts.astype(float) + 1e-6
    probs /= probs.sum()
    return {"probs": probs, "cores": [np.zeros((1, 2, bond_dim))], "bond_dim": bond_dim,
            "history": [{"epoch": 1, "negative_log_likelihood": 9.0}]}


# 1, 3 -- consistent units in both modes; decoded samples are raw clinical units
def test_frozen_mode_places_synthetic_rows_in_frozen_feature_space(frozen, generated):
    frozen_train, _, raw_train, _ = frozen
    scaler = evaluator.fit_raw_standardizer(raw_train, frozen_train)
    x_train = evaluator.real_feature_frame(frozen_train)
    synthetic = evaluator.synthetic_feature_frame(generated, evaluator.sample_smoking(raw_train, len(generated), 1), "frozen", scaler)
    fractions = evaluator.assert_same_feature_space(x_train, synthetic)
    assert max(fractions.values()) == 0.0
    # the frozen split itself is the raw split under that scaler
    assert np.allclose(scaler.transform(raw_train[CONTINUOUS_FEATURES]), frozen_train[CONTINUOUS_FEATURES], atol=1e-9)


def test_independent_mode_keeps_synthetic_rows_raw(frozen, generated):
    _, _, raw_train, _ = frozen
    x_train = evaluator.real_feature_frame(raw_train)
    synthetic = evaluator.synthetic_feature_frame(generated, evaluator.sample_smoking(raw_train, len(generated), 1), "independent")
    assert synthetic[CONTINUOUS_FEATURES].equals(generated[CONTINUOUS_FEATURES])
    assert max(evaluator.assert_same_feature_space(x_train, synthetic).values()) == 0.0


def test_decoded_samples_are_raw_grid_values_inside_minority_range(frozen):
    _, _, raw_train, _ = frozen
    minority = raw_train.loc[raw_train.diabetes.eq(1), CONTINUOUS_FEATURES]
    minmax = runner.fit_minmax_on_minority(raw_train)
    encoded = runner.encode_minority(minority, minmax)
    model = fake_trainer(runner.grid_counts(encoded), (runner.STATES,), bond_dim=2, layers=1, lr=0.0, epochs=1, seed=0)
    frame, levels = runner.mps_samples(model, 500, 3, minmax)
    assert ((levels >= 0) & (levels < 16)).all()
    for column in CONTINUOUS_FEATURES:
        assert frame[column].min() >= minority[column].min() - 1e-9 and frame[column].max() <= minority[column].max() + 1e-9
    step = (minority.max() - minority.min()) / 15
    assert (np.abs(runner.decode_levels(encoded, minmax) - minority.to_numpy()) <= step.to_numpy() / 2 + 1e-9).all().all()


# 2, 6 -- the pre-repair transforms, and any out-of-range rows, are rejected (no clipping)
def test_pre_repair_frozen_transform_is_detected(frozen, generated):
    frozen_train, _, raw_train, _ = frozen
    x_train = evaluator.real_feature_frame(frozen_train)
    identity = fit_standardizer(frozen_train)  # the old evaluator fit on already-standardized rows
    old = pd.DataFrame(identity.transform(generated[CONTINUOUS_FEATURES]), columns=CONTINUOUS_FEATURES)
    old["smoking_history"] = evaluator.sample_smoking(raw_train, len(old), 1)
    with pytest.raises(ValueError, match="outside the real training feature range"):
        evaluator.build_augmented(x_train, frozen_train.diabetes.astype(int), old)


def test_pre_repair_independent_transform_is_detected(frozen, generated):
    _, _, raw_train, _ = frozen
    x_train = evaluator.real_feature_frame(raw_train)
    old = pd.DataFrame(fit_standardizer(raw_train).transform(generated[CONTINUOUS_FEATURES]), columns=CONTINUOUS_FEATURES)
    old["smoking_history"] = evaluator.sample_smoking(raw_train, len(old), 1)
    with pytest.raises(ValueError, match="outside the real training feature range"):
        evaluator.build_augmented(x_train, raw_train.diabetes.astype(int), old)


def test_out_of_range_rows_fail_and_are_not_clipped(frozen, generated):
    _, _, raw_train, _ = frozen
    x_train = evaluator.real_feature_frame(raw_train)
    synthetic = evaluator.synthetic_feature_frame(generated, evaluator.sample_smoking(raw_train, len(generated), 1), "independent")
    synthetic.loc[: int(0.05 * len(synthetic)), "blood_glucose_level"] += 1000
    before = synthetic.copy()
    with pytest.raises(ValueError):
        evaluator.build_augmented(x_train, raw_train.diabetes.astype(int), synthetic)
    assert synthetic.equals(before)


# 4, 5 -- row counts, feature order, labels; matched SMOTE
def test_training_matrix_counts_order_and_labels(frozen, generated):
    _, _, raw_train, _ = frozen
    x_train, y_train = evaluator.real_feature_frame(raw_train), raw_train.diabetes.astype(int)
    synthetic = evaluator.synthetic_feature_frame(generated, evaluator.sample_smoking(raw_train, len(generated), 1), "independent")
    x, y = evaluator.build_augmented(x_train, y_train, synthetic)
    assert list(x.columns) == evaluator.FEATURES
    assert len(x) == len(x_train) + len(generated) and int(y.sum()) == int(y_train.sum()) + len(generated)
    assert (y.iloc[len(x_train):] == 1).all() and y.iloc[:len(x_train)].equals(y_train.reset_index(drop=True))
    assert x["smoking_history"].dtype == np.int64


@pytest.mark.parametrize("standardize", [True, False])
def test_matched_smote_adds_exactly_the_mps_row_count(frozen, standardize):
    frozen_train, _, raw_train, _ = frozen
    source = raw_train if standardize else frozen_train
    x_train, y_train = evaluator.real_feature_frame(source), source.diabetes.astype(int)
    n_add = int(int(y_train.sum()) * 50 / 100)
    assert n_add == 3393
    x, y = evaluator.matched_smote(x_train, y_train, n_add, 7, standardize=standardize)
    assert len(x) - len(x_train) == n_add and int(y.sum()) - int(y_train.sum()) == n_add
    assert x.iloc[:len(x_train)].equals(x_train)
    assert set(x["smoking_history"].unique()) <= set(evaluator.SMOKING_MAPPING.values())


# 7 -- test rows never reach generator fitting; frozen evaluation refuses a generator trained on another split
def test_generator_training_rows_are_disjoint_from_test_rows(frozen):
    _, _, raw_train, raw_test = frozen
    runner.assert_no_test_leakage(raw_train.loc[raw_train.diabetes.eq(1)], raw_test)
    leaked = pd.concat([raw_train.loc[raw_train.diabetes.eq(1)], raw_test.loc[raw_test.diabetes.eq(1)].head(3)])
    with pytest.raises(AssertionError, match="are in the evaluation test set"):
        runner.assert_no_test_leakage(leaked, raw_test)
    other_split, _ = load_raw_train_test(seed=102)
    with pytest.raises(AssertionError):
        runner.assert_no_test_leakage(other_split.loc[other_split.diabetes.eq(1)], raw_test)


def _evaluator_subprocess(tmp_path: Path, seed: int, evaluation_split: str, prefill: bool) -> subprocess.CompletedProcess:
    exp = tmp_path / "exp"
    (exp / "outputs" / "synthetic").mkdir(parents=True)
    (exp / "figures").mkdir()
    (exp / "config.yaml").write_text(json.dumps({"seed": seed, "evaluation_split": evaluation_split,
                                                 "augmentation": {"mps_qcbm_ratios": [30]}}))
    if prefill:
        (exp / "outputs" / "downstream_results").mkdir()
        (exp / "outputs" / "downstream_results" / "comparison.csv").write_text("stale")
    env = {**os.environ, "EXPERIMENT_B_REPO_ROOT": str(REPO), "EXPERIMENT_B_OUTPUT_DIR": str(exp),
           "EXPERIMENT_B_CONFIG": str(exp / "config.yaml"), "OMP_NUM_THREADS": "1"}
    return subprocess.run([sys.executable, str(REPO / "experiments/experiment_B_mps_qcbm/evaluate_downstream_fixed.py")],
                          env=env, capture_output=True, text=True)


def test_frozen_evaluator_refuses_generator_trained_on_another_split(tmp_path):
    result = _evaluator_subprocess(tmp_path, 102, "frozen", prefill=False)
    assert result.returncode != 0 and "overlap the frozen test set" in result.stderr


# 9 -- non-empty outputs are never overwritten or reused
def test_evaluator_refuses_non_empty_output(tmp_path):
    result = _evaluator_subprocess(tmp_path, 42, "frozen", prefill=True)
    assert result.returncode != 0 and "is not empty" in result.stderr
    assert (tmp_path / "exp" / "outputs" / "downstream_results" / "comparison.csv").read_text() == "stale"


def test_runner_refuses_non_empty_output_root_and_existing_job_dir(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    (root / "keep.txt").write_text("x")
    result = subprocess.run([sys.executable, str(REPO / "run_corrected_experiments.py"), "--experiment", "C", "--split-seeds", "42",
                             "--generator-seeds", "1", "--output-root", str(root)], capture_output=True, text=True,
                            env={**os.environ, "OMP_NUM_THREADS": "1"})
    assert result.returncode != 0 and "is not empty" in result.stderr
    (root / "split_42" / "gen_1").mkdir(parents=True)
    with pytest.raises(FileExistsError):
        runner.run_job("C", 42, 1, [30], 1, 2, str(root), trainer=fake_trainer)


# 8, 10 -- reproducible runs; manifests match the classifier's actual inputs
@pytest.mark.parametrize("experiment", ["C", "B"])
def test_job_is_reproducible_and_manifest_matches_inputs(tmp_path, experiment, frozen):
    outcomes = [runner.run_job(experiment, 42, 5, [30], 1, 2, str(tmp_path / f"run{i}"), trainer=fake_trainer) for i in (0, 1)]
    assert all(o["status"] == "ok" for o in outcomes)
    manifests = [json.loads((tmp_path / f"run{i}" / "split_42" / "gen_5" / "manifest.json").read_text()) for i in (0, 1)]
    for method in manifests[0]["conditions"]:
        for key in ("train_matrix_sha256", "train_labels_sha256", "predictions_sha256"):
            assert manifests[0]["conditions"][method][key] == manifests[1]["conditions"][method][key], (method, key)
    job = tmp_path / "run0" / "split_42" / "gen_5"
    manifest = manifests[0]
    assert set(manifest["conditions"]) == {"original", "smote_m30", "mps_m30", "ctrl_uniform_m30", "ctrl_marginal_m30"}
    frozen_train, _, raw_train, _ = frozen
    if experiment == "B":
        x_train = evaluator.real_feature_frame(frozen_train)
        scaler = evaluator.fit_raw_standardizer(raw_train, frozen_train)
    else:
        x_train, scaler = evaluator.real_feature_frame(raw_train), None
    y_train = raw_train.diabetes.astype(int)
    mode = "frozen" if experiment == "B" else "independent"
    for method in ("mps_m30", "ctrl_uniform_m30", "ctrl_marginal_m30"):
        info = manifest["conditions"][method]
        synthetic_path = job / "synthetic" / f"{method}.csv"
        assert evaluator.file_sha256(synthetic_path) == info["synthetic_file_sha256"]
        rebuilt = evaluator.synthetic_feature_frame(pd.read_csv(synthetic_path), evaluator.sample_smoking(raw_train, 2035, 5), mode, scaler)
        x, y = evaluator.build_augmented(x_train, y_train, rebuilt)
        assert evaluator.frame_sha256(x) == info["train_matrix_sha256"] and evaluator.frame_sha256(y) == info["train_labels_sha256"]
        assert info["synthetic_rows"] == 2035 and info["real_rows"] == 76916
    for method, info in manifest["conditions"].items():
        assert evaluator.file_sha256(job / info["predictions_path"]) == info["predictions_sha256"]
    assert manifest["conditions"]["smote_m30"]["synthetic_rows"] == manifest["conditions"]["mps_m30"]["synthetic_rows"] == 2035
    assert evaluator.frame_sha256(x_train) == manifest["conditions"]["original"]["train_matrix_sha256"]


def test_experiment_b_job_refuses_a_non_frozen_split(tmp_path):
    with pytest.raises(ValueError, match="frozen seed-42 split only"):
        runner.run_job("B", 102, 5, [30], 1, 2, str(tmp_path / "r"), trainer=fake_trainer)
