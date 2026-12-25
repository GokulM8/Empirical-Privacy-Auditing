import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1]))

from mps_qcbm import decode, encode, sample, train_mps
from evaluate_generation import metrics
from prepare_data import CONTINUOUS_FEATURES, load_frozen_split, load_raw_train_test


def test_encode_decode_round_trip():
    values = np.array([[0.0, 0.25, 0.5, 1.0]])
    encoded = encode(values, 4)
    assert np.array_equal(encode(decode(encoded, 4), 4), encoded)


def test_probability_normalization_and_reproducible_sampling():
    model = train_mps(np.ones(16), (16,), bond_dim=2, epochs=2, seed=4)
    assert np.isclose(model["probs"].sum(), 1.0)
    assert np.array_equal(sample(model, 20, seed=9), sample(model, 20, seed=9))


def test_frozen_split_contract():
    train, test = load_frozen_split()
    assert len(train) == 76916
    assert len(test) == 19230
    assert train.diabetes.sum() == 6786
    assert test.diabetes.sum() == 1696


def test_saved_generation_schema_and_quality_metrics():
    generated = pd.read_csv(Path(__file__).parents[1] / "outputs" / "synthetic" / "synthetic_30.csv")
    assert generated.columns.tolist() == CONTINUOUS_FEATURES
    assert generated.shape[0] == 2035
    train, _ = load_raw_train_test()
    quality = metrics(train.loc[train.diabetes.eq(1), CONTINUOUS_FEATURES], generated)
    assert quality["dataset_range_plausibility_rate"] == 1.0
    assert 0.0 <= quality["unique_fraction"] <= 1.0


def test_raw_train_test_are_disjoint():
    train, test = load_raw_train_test()
    columns = train.columns.tolist()
    train_keys = set(map(tuple, train[columns].to_numpy()))
    test_keys = set(map(tuple, test[columns].to_numpy()))
    assert train_keys.isdisjoint(test_keys)
