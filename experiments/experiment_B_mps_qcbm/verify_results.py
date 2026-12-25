"""Verify provenance and recompute the current Experiment B result tables."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from evaluate_generation import metrics
from prepare_data import CONTINUOUS_FEATURES, EXPERIMENT_DIR, fingerprint, load_raw_train_test


def main() -> None:
    train, _ = load_raw_train_test()
    real = train.loc[train.diabetes.eq(1), CONTINUOUS_FEATURES]
    metrics_path = EXPERIMENT_DIR / "outputs" / "generation_evaluation" / "metrics.csv"
    downstream_path = EXPERIMENT_DIR / "outputs" / "downstream_results" / "comparison.csv"
    stored = pd.read_csv(metrics_path)
    recomputed = []
    for ratio in stored["ratio"].astype(int):
        generated = pd.read_csv(EXPERIMENT_DIR / "outputs" / "synthetic" / f"synthetic_{ratio}.csv")
        recomputed.append({"ratio": ratio, **metrics(real, generated)})
    recalculated = pd.DataFrame(recomputed)
    comparable = [column for column in stored.columns if column in recalculated and column != "plausibility_rule"]
    numeric_match = all(
        pd.to_numeric(stored[column], errors="coerce").fillna(-999).round(10).equals(
            pd.to_numeric(recalculated[column], errors="coerce").fillna(-999).round(10)
        ) for column in comparable if column != "ratio"
    )
    metadata = json.loads((EXPERIMENT_DIR / "outputs" / "mps_model" / "metadata.json").read_text())
    downstream = pd.read_csv(downstream_path)
    report = {
        "dataset_sha256": fingerprint(),
        "generator_metadata": metadata,
        "generation_metrics_recomputed": bool(numeric_match),
        "downstream_rows": len(downstream),
        "downstream_methods": downstream["method"].tolist(),
        "downstream_prediction_provenance": "metrics are recomputed by evaluate_downstream.py on frozen test artifact",
        "historical_reference_status": "earlier F1 values are treated as unverified unless reproduced by current output",
        "missing_evidence": ["raw probability predictions were not persisted by the prior evaluator", "no multi-seed uncertainty table"],
    }
    report_path = EXPERIMENT_DIR / "outputs" / "verification_report.json"
    report_path.write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
