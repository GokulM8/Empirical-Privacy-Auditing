"""Fixed downstream evaluation with per-seed randomness for fair comparison.

Changes from original evaluate_downstream.py:
1. XGBClassifier random_state now uses config seed
2. SMOTE random_state now uses config seed
3. Smoking_history sampling uses config seed
4. SMOTE and MPS add the same number of synthetic minority rows (Task 4.5)

Repair (2026-10-25, Task 4.5): the previous version refit its standardizer on
already-standardized frozen rows (an identity transform) and standardized the
synthetic rows next to raw real rows in independent mode, so every synthetic
row was outside the real feature range. Synthetic rows are now placed in the
feature space of the real training rows, a range guard enforces it, and the
classifier inputs are hashed. Augmentation is matched: every method adds
floor(r * n_minority_train) rows.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.calibration import calibration_curve
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from xgboost import XGBClassifier

from prepare_data import CONTINUOUS_FEATURES, EXPERIMENT_DIR, load_config, load_frozen_split, load_raw_train_test, fit_standardizer

FEATURES = CONTINUOUS_FEATURES + ["smoking_history"]
SMOKING_MAPPING = {"No Info": 0, "current": 1, "ever": 2, "former": 3, "never": 4, "not current": 5}
FROZEN_SPLIT_SEED = 42
MAX_OUT_OF_RANGE_FRACTION = 0.01
AUGMENTATION_DEFINITION = "each method adds floor(r * n_minority_train) synthetic minority rows"


def frame_sha256(frame: pd.DataFrame | pd.Series) -> str:
    """Deterministic hash of column names, values and index."""
    if isinstance(frame, pd.Series):
        frame = frame.to_frame()
    digest = hashlib.sha256(",".join(map(str, frame.columns)).encode())
    digest.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    return digest.hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def real_feature_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Classifier features of real rows, with smoking_history as validated integer codes."""
    result = frame[FEATURES].copy()
    if result["smoking_history"].dtype == object:
        result["smoking_history"] = result["smoking_history"].map(SMOKING_MAPPING)
    if result["smoking_history"].isna().any() or not set(result["smoking_history"].unique()) <= set(SMOKING_MAPPING.values()):
        raise ValueError("smoking_history contains an unknown category")
    result["smoking_history"] = result["smoking_history"].astype(np.int64)
    result[CONTINUOUS_FEATURES] = result[CONTINUOUS_FEATURES].astype(float)
    return result.reset_index(drop=True)


def fit_raw_standardizer(raw_train: pd.DataFrame, frozen_train: pd.DataFrame | None = None) -> StandardScaler:
    """Scaler fit on raw training rows; optionally proven to reproduce the frozen standardized split."""
    scaler = fit_standardizer(raw_train)
    if frozen_train is not None:
        reproduced = scaler.transform(raw_train[CONTINUOUS_FEATURES])
        if len(frozen_train) != len(raw_train) or not np.allclose(reproduced, frozen_train[CONTINUOUS_FEATURES].to_numpy(), rtol=0, atol=1e-9) \
                or not (frozen_train["diabetes"].to_numpy() == raw_train["diabetes"].to_numpy()).all():
            raise ValueError("raw training rows do not reproduce the frozen standardized split row for row")
    return scaler


def sample_smoking(raw_train: pd.DataFrame, n_rows: int, seed: int) -> np.ndarray:
    """smoking_history codes drawn from the minority training marginal (not modelled by the MPS)."""
    codes = raw_train.loc[raw_train.diabetes.eq(1), "smoking_history"].map(SMOKING_MAPPING).to_numpy()
    return np.random.default_rng(seed).choice(codes, n_rows).astype(np.int64)


def synthetic_feature_frame(raw_synthetic: pd.DataFrame, smoking_codes: np.ndarray, mode: str,
                            raw_scaler: StandardScaler | None = None) -> pd.DataFrame:
    """Put raw-unit synthetic rows into the classifier feature space of the real rows."""
    values = raw_synthetic[CONTINUOUS_FEATURES].to_numpy(dtype=float)
    if mode == "frozen":
        if raw_scaler is None:
            raise ValueError("frozen mode needs the scaler fit on raw training rows")
        values = raw_scaler.transform(raw_synthetic[CONTINUOUS_FEATURES])
    elif mode != "independent":
        raise ValueError(f"unsupported evaluation_split: {mode}")
    result = pd.DataFrame(values, columns=CONTINUOUS_FEATURES)
    result["smoking_history"] = np.asarray(smoking_codes, dtype=np.int64)
    return result[FEATURES]


def assert_same_feature_space(real: pd.DataFrame, synthetic: pd.DataFrame, max_fraction: float = MAX_OUT_OF_RANGE_FRACTION) -> dict:
    """Fail if synthetic rows are not on the scale of the real training rows. Nothing is clipped."""
    fractions = {}
    for column in CONTINUOUS_FEATURES:
        low, high = real[column].min(), real[column].max()
        tolerance = 1e-9 * max(1.0, abs(low), abs(high))
        fractions[column] = float(((synthetic[column] < low - tolerance) | (synthetic[column] > high + tolerance)).mean())
    bad = {column: value for column, value in fractions.items() if value > max_fraction}
    if bad:
        raise ValueError(f"synthetic rows outside the real training feature range: {bad}")
    return fractions


def validate_matrix(x: pd.DataFrame, y: pd.Series) -> None:
    if list(x.columns) != FEATURES:
        raise ValueError(f"feature order {list(x.columns)} != {FEATURES}")
    if len(x) != len(y):
        raise ValueError("feature and label row counts differ")
    if not np.isfinite(x[CONTINUOUS_FEATURES].to_numpy(dtype=float)).all():
        raise ValueError("non-finite feature values")
    if x["smoking_history"].dtype != np.int64 or not set(x["smoking_history"].unique()) <= set(SMOKING_MAPPING.values()):
        raise ValueError("smoking_history must be valid integer codes")
    if not set(pd.unique(y)) <= {0, 1}:
        raise ValueError("labels must be 0/1")


def build_augmented(x_train: pd.DataFrame, y_train: pd.Series, synthetic: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Append synthetic minority rows; assert the classifier matrix holds exactly real + synthetic."""
    assert_same_feature_space(x_train, synthetic)
    x = pd.concat([x_train, synthetic], ignore_index=True)
    y = pd.concat([y_train.reset_index(drop=True), pd.Series(np.ones(len(synthetic), dtype=int))], ignore_index=True)
    if len(x) != len(x_train) + len(synthetic) or not x.iloc[len(x_train):].reset_index(drop=True).equals(synthetic.reset_index(drop=True)) \
            or not x.iloc[:len(x_train)].equals(x_train.reset_index(drop=True)):
        raise AssertionError("classifier training matrix does not contain exactly the intended real and synthetic rows")
    validate_matrix(x, y)
    return x, y


def matched_smote(x_train: pd.DataFrame, y_train: pd.Series, n_add: int, seed: int, standardize: bool) -> tuple[pd.DataFrame, pd.Series]:
    """SMOTENC adding exactly n_add minority rows. KNN runs on standardized continuous features
    (fit on training rows); categorical smoking_history keeps valid codes. Independent of MPS."""
    work = x_train.copy()
    scaler = None
    if standardize:
        scaler = StandardScaler().fit(x_train[CONTINUOUS_FEATURES])
        work[CONTINUOUS_FEATURES] = scaler.transform(x_train[CONTINUOUS_FEATURES])
    n_minority = int(y_train.sum())
    sampler = SMOTENC(categorical_features=[FEATURES.index("smoking_history")], k_neighbors=5, random_state=seed,
                      sampling_strategy={1: n_minority + n_add})
    resampled_x, resampled_y = sampler.fit_resample(work, y_train)
    synthetic = resampled_x.iloc[len(work):].reset_index(drop=True)
    if len(synthetic) != n_add or not (resampled_y.iloc[len(work):] == 1).all():
        raise AssertionError(f"SMOTE added {len(synthetic)} rows, expected {n_add}")
    if scaler is not None:
        synthetic[CONTINUOUS_FEATURES] = scaler.inverse_transform(synthetic[CONTINUOUS_FEATURES])
    synthetic["smoking_history"] = synthetic["smoking_history"].astype(np.int64)
    return build_augmented(x_train, y_train, synthetic[FEATURES])


def evaluate(X_train, y_train, X_test, y_test, method: str, seed: int, prediction_path: Path | None = None,
             real_rows: int | None = None) -> dict:
    validate_matrix(X_train, y_train)
    validate_matrix(X_test, y_test)
    started = time.perf_counter()
    model = XGBClassifier(n_estimators=100, random_state=seed, eval_metric="logloss", n_jobs=-1)
    model.fit(X_train, y_train)
    elapsed = time.perf_counter() - started
    scores = model.predict_proba(X_test)[:, 1]
    predictions = (scores >= 0.5).astype(int)
    prediction_sha = None
    if prediction_path is not None:
        pd.DataFrame({"y_true": y_test.to_numpy(), "score": scores, "prediction": predictions}).to_csv(
            prediction_path, index=False
        )
        prediction_sha = file_sha256(prediction_path)
    fraction, mean_predicted = calibration_curve(y_test, scores, n_bins=10, strategy="uniform")
    tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()
    real_rows = len(y_train) if real_rows is None else real_rows
    return {
        "method": method, "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, scores),
        "pr_auc": average_precision_score(y_test, scores),
        "brier_score": brier_score_loss(y_test, scores), "tn": tn, "fp": fp,
        "fn": fn, "tp": tp, "training_time_s": elapsed, "train_rows": len(y_train),
        "real_rows": real_rows, "synthetic_rows": len(y_train) - real_rows,
        "train_positive": int(y_train.sum()), "train_negative": int((y_train == 0).sum()),
        "train_matrix_sha256": frame_sha256(X_train), "train_labels_sha256": frame_sha256(y_train),
        "test_matrix_sha256": frame_sha256(X_test), "predictions_sha256": prediction_sha,
        "classifier_seed": seed,
        "calibration_fraction": json.dumps(fraction.tolist()),
        "calibration_mean_prediction": json.dumps(mean_predicted.tolist()),
    }


def main() -> None:
    config = load_config()
    seed = config["seed"]
    output = EXPERIMENT_DIR / "outputs" / "downstream_results"
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"{output} is not empty; evaluate into a fresh experiment directory")

    split_mode = config.get("evaluation_split", "frozen")
    if split_mode == "independent":
        raw_train, raw_test = load_raw_train_test()
        X_train, X_test = real_feature_frame(raw_train), real_feature_frame(raw_test)
        y_train, y_test = raw_train.diabetes.astype(int), raw_test.diabetes.astype(int)
        raw_scaler = None
    elif split_mode == "frozen":
        # train_generator.py trains on load_raw_train_test(), i.e. the split given by config["seed"].
        if seed != FROZEN_SPLIT_SEED:
            raise ValueError(f"generator was trained on split seed {seed}, but frozen evaluation uses split {FROZEN_SPLIT_SEED}: "
                             "its training rows overlap the frozen test set")
        frozen_train, frozen_test = load_frozen_split()
        raw_train, _ = load_raw_train_test(seed=FROZEN_SPLIT_SEED)
        raw_scaler = fit_raw_standardizer(raw_train, frozen_train)
        X_train, X_test = real_feature_frame(frozen_train), real_feature_frame(frozen_test)
        y_train, y_test = frozen_train.diabetes.astype(int), frozen_test.diabetes.astype(int)
    else:
        raise ValueError(f"unsupported evaluation_split: {split_mode}")
    output.mkdir(parents=True, exist_ok=True)
    save_predictions = bool(config.get("save_predictions", False))
    prediction_dir = output / "predictions"
    if save_predictions:
        prediction_dir.mkdir(parents=True, exist_ok=True)

    def prediction_path(method: str) -> Path | None:
        return prediction_dir / f"{method}.csv" if save_predictions else None

    # Original: no augmentation, per-seed XGBoost random_state
    rows = [evaluate(X_train, y_train, X_test, y_test, "original", seed, prediction_path("original"))]

    n_minority = int(y_train.sum())
    for ratio in config["augmentation"]["mps_qcbm_ratios"]:
        n_add = int(n_minority * float(ratio) / 100)
        # SMOTE: exactly n_add rows, per-seed random_state
        smote_x, smote_y = matched_smote(X_train, y_train, n_add, seed, standardize=split_mode == "independent")
        method = f"smote_m{ratio}"
        rows.append(evaluate(smote_x, smote_y, X_test, y_test, method, seed, prediction_path(method), real_rows=len(X_train)))

        # MPS-QCBM: exactly n_add generated rows in the real rows' feature space
        source = pd.read_csv(EXPERIMENT_DIR / "outputs" / "synthetic" / f"synthetic_{ratio}.csv")
        if len(source) != n_add:
            raise ValueError(f"synthetic_{ratio}.csv has {len(source)} rows, expected {n_add}")
        synthetic = synthetic_feature_frame(source, sample_smoking(raw_train, n_add, seed), split_mode, raw_scaler)
        augmented_x, augmented_y = build_augmented(X_train, y_train, synthetic)
        method = f"mps_m{ratio}"
        rows.append(evaluate(augmented_x, augmented_y, X_test, y_test, method, seed, prediction_path(method), real_rows=len(X_train)))

    for row in rows:
        row["split_seed"] = seed
        row["evaluation_split"] = split_mode
    results = pd.DataFrame(rows)
    results.to_csv(output / "comparison.csv", index=False)

    # Calibration plot
    figure, axis = plt.subplots(figsize=(6, 5))
    for row in rows:
        axis.plot(json.loads(row["calibration_mean_prediction"]), json.loads(row["calibration_fraction"]), marker="o", label=row["method"])
    axis.plot([0, 1], [0, 1], "k--", label="ideal")
    axis.set(xlabel="Mean predicted probability", ylabel="Fraction positive", title="Frozen-test calibration")
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(EXPERIMENT_DIR / "figures" / "downstream_calibration.png", dpi=140)
    plt.close(figure)

    # Performance plot
    performance = results.set_index("method")[["f1", "roc_auc", "pr_auc"]]
    axis = performance.plot(kind="bar", figsize=(8, 5), ylim=(0.7, 1.0), title="Frozen-test downstream performance")
    axis.set_ylabel("Score")
    figure = axis.get_figure()
    figure.tight_layout()
    figure.savefig(EXPERIMENT_DIR / "figures" / "downstream_performance.png", dpi=140)
    plt.close(figure)

    (output / "protocol.json").write_text(json.dumps({
        "test_rows": len(X_test), "features": FEATURES, "test_untouched": True,
        "dataset_fingerprint": __import__("prepare_data").fingerprint(),
        "seed": seed, "evaluation_split": split_mode, "augmentation_definition": AUGMENTATION_DEFINITION,
        "feature_space": "raw units" if split_mode == "independent" else "frozen standardized (scaler fit on raw seed-42 training rows)",
        "smote": "SMOTENC, k=5, categorical smoking_history, exact count target",
    }, indent=2))
    print(f"wrote {output / 'comparison.csv'}")


if __name__ == "__main__":
    main()
