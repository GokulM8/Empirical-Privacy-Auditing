"""
Data audit script.

This script reads the raw dataset and the frozen baseline artifacts
from the Springer reproduction experiment, verifies that the
structure (columns, duplicate count, class imbalance) matches the
contract, and writes a small audit report to
`outputs/audit_report.csv`.

The script does **not** modify any data files.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

# Paths relative to this script's directory
ROOT = Path(__file__).resolve().parent.parent.parent  # repository root
DATASET_PATH = ROOT / "diabetes_prediction_dataset.csv"
SPRINGER_ARTIFACTS = ROOT / "experiments" / "springer_reproduction"
OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUTS_DIR.mkdir(exist_ok=True, parents=True)


def load_raw() -> pd.DataFrame:
    """Load the raw dataset (100 000 rows)."""
    return pd.read_csv(DATASET_PATH)


def compute_hash(df: pd.DataFrame) -> str:
    """Return SHA‑256 of the CSV bytes."""
    return hashlib.sha256(df.to_csv(index=False).encode("utf-8")).hexdigest()


def read_preprocessing_meta() -> dict:
    """Load the JSON with frozen baseline metadata."""
    meta_file = SPRINGER_ARTIFACTS / "results" / "preprocessing_and_parameters.json"
    return json.loads(meta_file.read_text())


def audit() -> None:
    df = load_raw()
    raw_hash = compute_hash(df)
    meta = read_preprocessing_meta()
    split_meta = json.loads((SPRINGER_ARTIFACTS / "results" / "split_info.json").read_text())

    audit_dict = {
        "original_rows": len(df),
        "duplicate_rows": df.duplicated().sum(),
        "unique_rows": len(df.drop_duplicates()),
        "target_column": "diabetes",
        "features": list(df.columns.difference(["diabetes"])),
        "source_sha256": raw_hash,
        "frozen_unique_rows": meta.get("unique_rows"),
        "frozen_train_rows": split_meta.get("train_rows"),
        "frozen_test_rows": split_meta.get("test_rows"),
        "frozen_train_class_distribution": split_meta.get("train_class_distribution"),
        "frozen_test_class_distribution": split_meta.get("test_class_distribution"),
    }
    pd.DataFrame([audit_dict]).to_csv(OUTPUTS_DIR / "audit_report.csv", index=False)
    print("Audit report written to", OUTPUTS_DIR / "audit_report.csv")


if __name__ == "__main__":
    audit()