"""Leakage-safe downstream comparison on the frozen Springer split."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.calibration import calibration_curve
import matplotlib.pyplot as plt
from xgboost import XGBClassifier

from prepare_data import CONTINUOUS_FEATURES, EXPERIMENT_DIR, load_config, load_frozen_split, load_raw_train_test, fit_standardizer

FEATURES = CONTINUOUS_FEATURES + ["smoking_history"]


def evaluate(X_train, y_train, X_test, y_test, method: str) -> dict:
    started = time.perf_counter()
    model = XGBClassifier(n_estimators=100, random_state=42, eval_metric="logloss", n_jobs=-1)
    model.fit(X_train, y_train)
    elapsed = time.perf_counter() - started
    scores = model.predict_proba(X_test)[:, 1]
    predictions = (scores >= 0.5).astype(int)
    fraction, mean_predicted = calibration_curve(y_test, scores, n_bins=10, strategy="uniform")
    tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()
    return {
        "method": method, "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, scores),
        "pr_auc": average_precision_score(y_test, scores),
        "brier_score": brier_score_loss(y_test, scores), "tn": tn, "fp": fp,
        "fn": fn, "tp": tp, "training_time_s": elapsed, "train_rows": len(y_train),
        "calibration_fraction": json.dumps(fraction.tolist()),
        "calibration_mean_prediction": json.dumps(mean_predicted.tolist()),
    }


def make_synthetic_processed(ratio: int, raw_train: pd.DataFrame, standardizer) -> pd.DataFrame:
    source = pd.read_csv(EXPERIMENT_DIR / "outputs" / "synthetic" / f"synthetic_{ratio}.csv")
    source[CONTINUOUS_FEATURES] = standardizer.transform(source[CONTINUOUS_FEATURES])
    mapping = {"No Info": 0, "current": 1, "ever": 2, "former": 3, "never": 4, "not current": 5}
    rng = np.random.default_rng(42 + ratio)
    source["smoking_history"] = rng.choice(raw_train.loc[raw_train.diabetes.eq(1), "smoking_history"].map(mapping), len(source))
    return source[FEATURES]


def main() -> None:
    config = load_config()
    frozen_train, frozen_test = load_frozen_split()
    raw_train, _ = load_raw_train_test()
    selected = ["HbA1c_level", "age", "blood_glucose_level", "bmi", "smoking_history"]
    X_train = frozen_train[selected]
    y_train = frozen_train.diabetes.astype(int)
    X_test = frozen_test[selected]
    y_test = frozen_test.diabetes.astype(int)
    rows = [evaluate(X_train, y_train, X_test, y_test, "original")]
    smote_x, smote_y = SMOTE(random_state=42, sampling_strategy=float(config["augmentation"]["smote_ratio"])).fit_resample(X_train, y_train)
    rows.append(evaluate(smote_x, smote_y, X_test, y_test, "smote"))
    standardizer = fit_standardizer(raw_train)
    for ratio in config["augmentation"]["mps_qcbm_ratios"]:
        synthetic = make_synthetic_processed(int(ratio), raw_train, standardizer)
        augmented_x = pd.concat([X_train, synthetic], ignore_index=True)
        augmented_y = pd.concat([y_train, pd.Series(np.ones(len(synthetic), dtype=int))], ignore_index=True)
        rows.append(evaluate(augmented_x, augmented_y, X_test, y_test, f"mps_qcbm_{ratio}"))
    output = EXPERIMENT_DIR / "outputs" / "downstream_results"
    output.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(rows)
    results.to_csv(output / "comparison.csv", index=False)
    figure, axis = plt.subplots(figsize=(6, 5))
    for row in rows:
        axis.plot(json.loads(row["calibration_mean_prediction"]), json.loads(row["calibration_fraction"]), marker="o", label=row["method"])
    axis.plot([0, 1], [0, 1], "k--", label="ideal")
    axis.set(xlabel="Mean predicted probability", ylabel="Fraction positive", title="Frozen-test calibration")
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(EXPERIMENT_DIR / "figures" / "downstream_calibration.png", dpi=140)
    plt.close(figure)
    performance = results.set_index("method")[["f1", "roc_auc", "pr_auc"]]
    axis = performance.plot(kind="bar", figsize=(8, 5), ylim=(0.7, 1.0), title="Frozen-test downstream performance")
    axis.set_ylabel("Score")
    figure = axis.get_figure()
    figure.tight_layout()
    figure.savefig(EXPERIMENT_DIR / "figures" / "downstream_performance.png", dpi=140)
    plt.close(figure)
    (output / "protocol.json").write_text(json.dumps({
        "test_rows": len(frozen_test), "features": FEATURES, "test_untouched": True,
        "dataset_fingerprint": __import__("prepare_data").fingerprint(),
    }, indent=2))
    print(f"wrote {output / 'comparison.csv'}")


if __name__ == "__main__":
    main()
