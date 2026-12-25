"""Tests for the post-generation validity filter (experiments/mps_improvement/validity_filter/validity_filter.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments" / "mps_improvement" / "validity_filter"))
import validity_filter as vf  # noqa: E402
from validity_filter import FEATURES, FilterConfig  # noqa: E402


def reference(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"HbA1c_level": rng.uniform(5.7, 9.0, n), "age": rng.uniform(3, 80, n), "blood_glucose_level": rng.uniform(126, 300, n),
                         "bmi": rng.uniform(12, 88, n), "smoking_history": rng.integers(0, 6, n).astype(np.int64)})[FEATURES]


def grid_draw(levels=4, seed_offset=0):
    """A deterministic discrete sampler in the reference range: few distinct values -> many within-set duplicates."""
    def draw(n, seed):
        rng = np.random.default_rng(seed + seed_offset)
        grid = lambda lo, hi: lo + (hi - lo) * rng.integers(0, levels, n) / (levels - 1)  # noqa: E731
        return pd.DataFrame({"HbA1c_level": grid(5.8, 8.9), "age": grid(4, 79), "blood_glucose_level": grid(130, 290),
                             "bmi": grid(13, 87), "smoking_history": rng.integers(0, 6, n).astype(np.int64)})[FEATURES]
    return draw


def test_each_rule_rejects_with_its_reason():
    ref = reference()
    rows = pd.concat([ref.iloc[[0]], ref.iloc[[1]]], ignore_index=True)  # 0: real copy
    rows.loc[1, "age"] = np.nan                                         # 1: non-finite
    extra = pd.DataFrame([{"HbA1c_level": 7.0, "age": 50.0, "blood_glucose_level": 200.0, "bmi": 30.0, "smoking_history": 9},   # schema
                          {"HbA1c_level": 7.0, "age": 500.0, "blood_glucose_level": 200.0, "bmi": 30.0, "smoking_history": 1},  # out of range
                          {"HbA1c_level": 7.0, "age": 50.0, "blood_glucose_level": 200.0, "bmi": 30.0, "smoking_history": 1},   # keep
                          {"HbA1c_level": 7.0, "age": 50.0, "blood_glucose_level": 200.0, "bmi": 30.0, "smoking_history": 1}])  # duplicate
    rows = pd.concat([rows, extra], ignore_index=True)[FEATURES]
    rows["smoking_history"] = rows["smoking_history"].astype(np.int64)
    reasons = vf.classify_rows(rows, ref, FilterConfig()).tolist()
    assert reasons == ["real_copy", "non_finite", "schema", "out_of_range", "", "within_set_duplicate"]


def test_no_clinical_domain_rule_children_are_kept():
    ref = reference()
    child = pd.DataFrame([{"HbA1c_level": 7.0, "age": 5.0, "blood_glucose_level": 200.0, "bmi": 20.0, "smoking_history": 0}])[FEATURES]
    assert vf.classify_rows(child, ref, FilterConfig()).tolist() == [""]


def test_near_copy_rule_is_optional_and_works():
    ref = reference()
    near = ref.iloc[[3]].copy()
    near["bmi"] += 1e-4
    assert vf.classify_rows(near, ref, FilterConfig()).tolist() == [""]
    assert vf.classify_rows(near, ref, FilterConfig(near_copy_sd=0.01)).tolist() == ["near_copy"]


def test_filtered_sample_meets_target_counts_add_up_and_is_deterministic():
    ref = reference()
    draw = grid_draw(levels=4)
    out, report = vf.filtered_sample(draw, 300, 7, ref)
    assert report["status"] == "ok" and len(out) == 300 and report["retained"] == 300
    assert not out.duplicated().any()
    assert report["candidates_generated"] == report["retained"] + sum(report["rejected_by_reason"].values())
    assert report["batches"] > 1 and report["deduplicated"] > 0  # top-ups were needed and are recorded
    again, report2 = vf.filtered_sample(draw, 300, 7, ref)
    assert again.equals(out) and report2 == report


def test_shortfall_is_reported_never_hidden():
    ref = reference()
    out, report = vf.filtered_sample(grid_draw(levels=2), 500, 1, ref, FilterConfig(max_oversampling=3))
    # 2 levels x 4 features x 6 smoking codes = 96 distinct rows at most
    assert report["status"] == "shortfall" and report["shortfall"] == 500 - len(out) > 0
    assert report["candidates_generated"] <= 1500 and len(out) <= 96


def test_disabled_filter_is_a_pass_through():
    ref = reference()
    draw = grid_draw()
    out, report = vf.filtered_sample(draw, 50, 3, ref, FilterConfig(enabled=False))
    assert out.equals(draw(50, 3)) and report["retained"] == 50 and sum(report["rejected_by_reason"].values()) == 0


def test_filter_rejects_wrong_schema_order():
    ref = reference()
    with pytest.raises(ValueError):
        vf.classify_rows(ref[FEATURES[::-1]], ref, FilterConfig())


def test_api_takes_no_test_data():
    import inspect
    for fn in (vf.classify_rows, vf.filtered_sample):
        assert not any("test" in name for name in inspect.signature(fn).parameters)
