"""Independent quality and plausibility metrics for generated samples."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.distance import jensenshannon
from scipy.stats import wasserstein_distance

from prepare_data import CONTINUOUS_FEATURES, EXPERIMENT_DIR, load_config, load_raw_train_test


def _mmd_rbf(real: pd.DataFrame, generated: pd.DataFrame, seed: int = 42) -> float:
    """Unbiased-ish RBF MMD on a bounded sample; heuristic, not a test statistic."""
    rng = np.random.default_rng(seed)
    n = min(len(real), len(generated), 1000)
    real_values = real.sample(n=n, random_state=seed).to_numpy(dtype=float)
    generated_values = generated.sample(n=n, random_state=seed).to_numpy(dtype=float)
    pooled = np.vstack([real_values, generated_values])
    scale = np.median(np.linalg.norm(pooled[1:] - pooled[:-1], axis=1)) + 1e-12
    def kernel(left, right):
        distances = ((left[:, None, :] - right[None, :, :]) ** 2).sum(axis=2)
        return np.exp(-distances / (2 * scale**2))
    return float(kernel(real_values, real_values).mean() + kernel(generated_values, generated_values).mean() - 2 * kernel(real_values, generated_values).mean())


def metrics(real: pd.DataFrame, generated: pd.DataFrame) -> dict:
    result = {"generated_rows": len(generated), "duplicate_rows": int(generated.duplicated().sum())}
    row_in_range = np.ones(len(generated), dtype=bool)
    for column in CONTINUOUS_FEATURES:
        real_hist, edges = np.histogram(real[column], bins=20)
        generated_hist, _ = np.histogram(generated[column], bins=edges)
        real_hist = (real_hist + 1e-12) / (real_hist.sum() + 20e-12)
        generated_hist = (generated_hist + 1e-12) / (generated_hist.sum() + 20e-12)
        result[f"{column}_js_distance"] = float(jensenshannon(real_hist, generated_hist))
        result[f"{column}_wasserstein"] = float(wasserstein_distance(real[column], generated[column]))
        result[f"{column}_min"] = float(generated[column].min())
        result[f"{column}_max"] = float(generated[column].max())
        lower = real[column].min() - 1e-9 * max(1.0, abs(real[column].min()))
        upper = real[column].max() + 1e-9 * max(1.0, abs(real[column].max()))
        in_range = generated[column].between(lower, upper, inclusive="both")
        row_in_range &= in_range.to_numpy()
        result[f"{column}_within_training_range"] = bool(in_range.all())
    result["mean_abs_correlation_difference"] = float(
        np.abs(real[CONTINUOUS_FEATURES].corr() - generated[CONTINUOUS_FEATURES].corr()).to_numpy().mean()
    )
    result["unique_fraction"] = float(generated.drop_duplicates().shape[0] / max(len(generated), 1))
    result["dataset_range_plausibility_rate"] = float(row_in_range.mean())
    result["plausibility_rule"] = "all four continuous features within minority training min/max"
    standardized_real = (real - real.mean()) / real.std(ddof=0).replace(0, 1)
    standardized_generated = (generated - real.mean()) / real.std(ddof=0).replace(0, 1)
    result["rbf_mmd_squared_standardized"] = _mmd_rbf(standardized_real, standardized_generated)
    return result


def main() -> None:
    config = load_config()
    train, _ = load_raw_train_test()
    real = train.loc[train.diabetes.eq(1), CONTINUOUS_FEATURES]
    output = EXPERIMENT_DIR / "outputs" / "generation_evaluation"
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for ratio in config["augmentation"]["mps_qcbm_ratios"]:
        generated = pd.read_csv(EXPERIMENT_DIR / "outputs" / "synthetic" / f"synthetic_{ratio}.csv")
        row = {"ratio": ratio, **metrics(real, generated)}
        rows.append(row)
        figure, axes = plt.subplots(2, 2, figsize=(10, 7))
        for axis, column in zip(axes.flat, CONTINUOUS_FEATURES):
            axis.hist(real[column], bins=25, density=True, alpha=0.55, label="real minority")
            axis.hist(generated[column], bins=25, density=True, alpha=0.55, label="MPS generated")
            axis.set_title(column)
            axis.legend(fontsize=8)
        figure.tight_layout()
        figure.savefig(EXPERIMENT_DIR / "figures" / f"real_vs_generated_{ratio}.png", dpi=140)
        plt.close(figure)
    pd.DataFrame(rows).to_csv(output / "metrics.csv", index=False)
    (output / "limitations.json").write_text(json.dumps({
        "scope": "cross-sectional plausibility only",
        "clinical_validation": False,
        "privacy_assessment": "basic duplicate/range checks only; not a formal privacy guarantee",
    }, indent=2))
    print(f"wrote {output / 'metrics.csv'}")


if __name__ == "__main__":
    main()
