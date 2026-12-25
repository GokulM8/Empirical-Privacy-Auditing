"""Decode MPS samples using the scaler fitted during generator training."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from mps_qcbm import decode, sample
from prepare_data import EXPERIMENT_DIR, load_config


def generate(ratio: float, seed: int | None = None) -> pd.DataFrame:
    model_path = EXPERIMENT_DIR / "outputs" / "mps_model" / "model.pkl"
    with model_path.open("rb") as handle:
        model = pickle.load(handle)
    config = load_config()
    # Ratio is relative to the minority training count, never to test data.
    from prepare_data import load_raw_train_test
    train, _ = load_raw_train_test()
    n_samples = int(train.diabetes.eq(1).sum() * ratio / 100)
    bits = int(config["mps"]["bits_per_feature"])
    encoded_bits = sample(model, n_samples, seed=seed if seed is not None else config["seed"])
    encoded = encoded_bits.reshape(n_samples, 4, bits).dot(2 ** np.arange(bits - 1, -1, -1))
    values = model["scaler"].inverse_transform(decode(encoded, bits))
    return pd.DataFrame(values, columns=model["feature_names"])


def main() -> None:
    output = EXPERIMENT_DIR / "outputs" / "synthetic"
    output.mkdir(parents=True, exist_ok=True)
    config = load_config()
    for ratio in config["augmentation"]["mps_qcbm_ratios"]:
        frame = generate(float(ratio), seed=int(config["seed"]))
        path = output / f"synthetic_{ratio}.csv"
        frame.to_csv(path, index=False)
        print(f"generated {len(frame)} rows: {path}")


if __name__ == "__main__":
    main()
