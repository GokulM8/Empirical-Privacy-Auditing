"""Train the Experiment B minority-class MPS generator."""

from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import numpy as np

from mps_qcbm import encode, train_mps
from prepare_data import CONTINUOUS_FEATURES, EXPERIMENT_DIR, fingerprint, fit_minmax_on_minority, load_config, load_raw_train_test


def main() -> None:
    config = load_config()
    train, _ = load_raw_train_test()
    minority = train.loc[train.diabetes.eq(1), CONTINUOUS_FEATURES]
    scaler = fit_minmax_on_minority(train)
    scaled = scaler.transform(minority)
    bits = int(config["mps"]["bits_per_feature"])
    encoded = encode(scaled, bits)
    indices = np.zeros(len(encoded), dtype=np.int64)
    for column in encoded.T:
        indices = (indices << bits) | column
    state_count = 2 ** (bits * len(CONTINUOUS_FEATURES))
    counts = np.bincount(indices, minlength=state_count)
    started = time.perf_counter()
    model = train_mps(
        counts, (state_count,), bond_dim=int(config["mps"]["bond_dim"]),
        layers=int(config["mps"]["layers"]), lr=float(config["mps"]["learning_rate"]),
        epochs=int(config["mps"]["epochs"]), seed=int(config["seed"]),
    )
    model["scaler"] = scaler
    model["feature_names"] = CONTINUOUS_FEATURES
    model["dataset_sha256"] = fingerprint()
    model["training_seconds"] = time.perf_counter() - started
    output = EXPERIMENT_DIR / "outputs" / "mps_model"
    output.mkdir(parents=True, exist_ok=True)
    with (output / "model.pkl").open("wb") as handle:
        pickle.dump(model, handle)
    (output / "training_history.json").write_text(json.dumps(model["history"], indent=2))
    (output / "metadata.json").write_text(json.dumps({
        "dataset_sha256": model["dataset_sha256"], "train_rows": len(train),
        "minority_rows": len(minority), "bits_per_feature": bits,
        "bond_dim": model["bond_dim"], "layers": model["layers"],
        "training_seconds": model["training_seconds"],
    }, indent=2))
    print(f"trained MPS model: {output / 'model.pkl'}")


if __name__ == "__main__":
    main()
