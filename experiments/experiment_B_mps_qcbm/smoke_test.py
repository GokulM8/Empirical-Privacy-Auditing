"""Isolated end-to-end smoke test for Experiment B.

Run from the repository root with:
python experiments/experiment_B_mps_qcbm/smoke_test.py
"""

from __future__ import annotations

import hashlib
import json
import pickle
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from evaluate_generation import metrics
from mps_qcbm import decode, encode, sample, train_mps
from prepare_data import CONTINUOUS_FEATURES, EXPERIMENT_DIR, fit_minmax_on_minority, load_frozen_split, load_raw_train_test, fit_standardizer

ROOT = EXPERIMENT_DIR.parents[1]
# Written to a fresh directory, never to the tracked historical outputs/smoke_run (reports/GENERATOR_AUDIT.md F17).
# Set SMOKE_OUTPUT_DIR to choose it; it must be absent or empty.
SMOKE_OUTPUT_ENV = "SMOKE_OUTPUT_DIR"


def smoke_output_dir() -> Path:
    import os
    import tempfile
    chosen = os.environ.get(SMOKE_OUTPUT_ENV)
    path = Path(chosen) if chosen else Path(tempfile.mkdtemp(prefix="mps_smoke_"))
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"{path} is not empty; smoke output needs a new directory")
    return path


def _tree_hash(path: Path) -> str:
    digest = hashlib.sha256()
    for item in sorted(path.rglob("*")):
        if item.is_file():
            digest.update(str(item.relative_to(path)).encode())
            digest.update(item.read_bytes())
    return digest.hexdigest()


def main() -> None:
    started = time.perf_counter()
    experiment_a = ROOT / "experiments" / "experiment_A_qcbm" / "results"
    before = _tree_hash(experiment_a)
    frozen_train, frozen_test = load_frozen_split()
    raw_train, _ = load_raw_train_test()
    minority = raw_train.loc[raw_train.diabetes.eq(1), CONTINUOUS_FEATURES]
    scaler = fit_minmax_on_minority(raw_train)
    bits = 2
    encoded = encode(scaler.transform(minority), bits)
    indices = np.zeros(len(encoded), dtype=np.int64)
    for column in encoded.T:
        indices = (indices << bits) | column
    counts = np.bincount(indices, minlength=2 ** (bits * 4))
    model = train_mps(counts, (len(counts),), bond_dim=2, epochs=2, lr=0.02, seed=123)
    smoke_samples = sample(model, 16, seed=456).reshape(16, 4, bits)
    decoded = np.array([decode(row.dot(2 ** np.arange(bits - 1, -1, -1)).reshape(1, 4), bits)[0] for row in smoke_samples])
    generated = pd.DataFrame(scaler.inverse_transform(decoded), columns=CONTINUOUS_FEATURES)
    smoke_output = smoke_output_dir()
    reloaded_path = smoke_output / "model.pkl"
    smoke_output.mkdir(parents=True, exist_ok=True)
    with reloaded_path.open("wb") as handle:
        pickle.dump({**model, "scaler": scaler, "feature_names": CONTINUOUS_FEATURES}, handle)
    with reloaded_path.open("rb") as handle:
        reloaded = pickle.load(handle)
    assert np.array_equal(sample(reloaded, 8, seed=9), sample(reloaded, 8, seed=9))
    quality = metrics(minority, generated)
    assert len(generated) == 16 and np.isfinite(generated.to_numpy()).all()
    # Small downstream run uses only a training subset and the untouched frozen test rows.
    selected = CONTINUOUS_FEATURES + ["smoking_history"]
    train_subset = frozen_train.iloc[:3000][selected]
    target_subset = frozen_train.iloc[:3000].diabetes.astype(int)
    test_frame = frozen_test[selected]
    test_target = frozen_test.diabetes.astype(int)
    classifier = XGBClassifier(n_estimators=5, random_state=123, eval_metric="logloss", n_jobs=1)
    classifier.fit(train_subset, target_subset)
    assert len(test_frame) == len(frozen_test)
    assert classifier.predict_proba(test_frame)[:, 1].shape == (len(frozen_test),)
    after = _tree_hash(experiment_a)
    if before != after:
        raise AssertionError("Experiment 1 results changed during smoke test")
    report = {"elapsed_seconds": time.perf_counter() - started, "frozen_train_rows": len(frozen_train), "frozen_test_rows": len(frozen_test), "generated_rows": len(generated), "quality": quality, "experiment_1_preserved": True, "downstream_test_rows": len(test_frame)}
    (smoke_output / "smoke_report.json").write_text(json.dumps(report, indent=2, default=str))
    generated.to_csv(smoke_output / "synthetic.csv", index=False)
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
