"""Run small, predefined MPS bond-dimension/resolution pilots.

This runner writes configuration and NLL results only; it does not select a
configuration using the frozen test set.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from mps_qcbm import encode, train_mps
from prepare_data import CONTINUOUS_FEATURES, EXPERIMENT_DIR, fit_minmax_on_minority, load_raw_train_test


def run() -> pd.DataFrame:
    train, _ = load_raw_train_test()
    scaler = fit_minmax_on_minority(train)
    scaled = scaler.transform(train.loc[train.diabetes.eq(1), CONTINUOUS_FEATURES])
    rows = []
    for bits in (2, 4):
        encoded = encode(scaled, bits)
        indices = np.zeros(len(encoded), dtype=np.int64)
        for column in encoded.T:
            indices = (indices << bits) | column
        counts = np.bincount(indices, minlength=2 ** (bits * 4))
        for bond_dim in (2, 4, 8):
            started = time.perf_counter()
            model = train_mps(counts, (len(counts),), bond_dim=bond_dim,
                              epochs=2, lr=0.01, seed=42)
            rows.append({"bits_per_feature": bits, "bond_dim": bond_dim,
                         "final_nll": model["history"][-1]["negative_log_likelihood"],
                         "training_seconds": time.perf_counter() - started})
    return pd.DataFrame(rows)


def main() -> None:
    output = EXPERIMENT_DIR / "outputs" / "ablation"
    output.mkdir(parents=True, exist_ok=True)
    result = run()
    result.to_csv(output / "pilot.csv", index=False)
    (output / "README.txt").write_text("Pilot ablation only; no test-set selection was performed.\n")
    print(f"wrote {output / 'pilot.csv'}")


if __name__ == "__main__":
    main()
