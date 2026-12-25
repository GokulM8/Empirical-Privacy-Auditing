"""Verified data access for Experiment B.

All fitting in this module uses the frozen training partition only. The raw
data is deduplicated before the split, matching the Springer reproduction.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler

ROOT = Path(os.environ.get("EXPERIMENT_B_REPO_ROOT", Path(__file__).resolve().parents[2])).resolve()
EXPERIMENT_DIR = Path(os.environ.get("EXPERIMENT_B_OUTPUT_DIR", Path(__file__).resolve().parent)).resolve()
CONFIG_PATH = Path(os.environ.get("EXPERIMENT_B_CONFIG", EXPERIMENT_DIR / "config.yaml")).resolve()
SPRINGER_DIR = ROOT / "experiments" / "springer_reproduction"
CONTINUOUS_FEATURES = ["HbA1c_level", "age", "blood_glucose_level", "bmi"]
REDUCED_FEATURES = CONTINUOUS_FEATURES + ["smoking_history"]
TARGET = "diabetes"


def load_config() -> dict:
    import yaml
    with CONFIG_PATH.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_frozen_split() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(SPRINGER_DIR / "data" / "train_processed.csv")
    test = pd.read_csv(SPRINGER_DIR / "data" / "test_processed.csv")
    metadata = json.loads((SPRINGER_DIR / "results" / "split_info.json").read_text())
    if len(train) != metadata["train_rows"] or len(test) != metadata["test_rows"]:
        raise ValueError("Frozen split row counts do not match split_info.json")
    train_counts = {str(k): int(v) for k, v in train[TARGET].value_counts().sort_index().items()}
    test_counts = {str(k): int(v) for k, v in test[TARGET].value_counts().sort_index().items()}
    if train_counts != metadata["train_class_distribution"]:
        raise ValueError("Frozen training class distribution does not match metadata")
    if test_counts != metadata["test_class_distribution"]:
        raise ValueError("Frozen test class distribution does not match metadata")
    return train, test


def load_raw_train_test(seed: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    unique = pd.read_csv(ROOT / "diabetes_prediction_dataset.csv").drop_duplicates(ignore_index=True)
    split_seed = load_config()["seed"] if seed is None else seed
    train, test = train_test_split(
        unique, test_size=0.2, stratify=unique[TARGET], random_state=split_seed
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)


def fit_minmax_on_minority(train: pd.DataFrame) -> MinMaxScaler:
    scaler = MinMaxScaler()
    scaler.fit(train.loc[train[TARGET].eq(1), CONTINUOUS_FEATURES])
    return scaler


def fit_standardizer(train: pd.DataFrame) -> StandardScaler:
    scaler = StandardScaler()
    scaler.fit(train[CONTINUOUS_FEATURES])
    return scaler


def fingerprint() -> str:
    return hashlib.sha256((ROOT / "diabetes_prediction_dataset.csv").read_bytes()).hexdigest()