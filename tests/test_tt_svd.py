"""Tests for the repaired representation and the TT-SVD MPS Born machine (experiments/mps_improvement/tt_svd)."""

from __future__ import annotations

import inspect
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments" / "mps_improvement" / "tt_svd"))
sys.path.insert(0, str(REPO / "experiments" / "mps_improvement" / "stage_b1"))
import b1_common as c  # noqa: E402
import representation as rp  # noqa: E402
import cv_select as sel  # noqa: E402
import ttsvd as tt  # noqa: E402


@pytest.fixture(scope="module")
def part():
    return c.load_partitions(42)


@pytest.fixture(scope="module")
def rep(part):
    return rp.Representation("new").fit(part["fit"])


# ---------------------------------------------------------------- representation

def test_value_index_round_trip_and_unseen_values(part, rep):
    for f in ("HbA1c_level", "blood_glucose_level"):
        enc = rep.encoders[f]
        assert enc.dim == 13
        x = part["assess"][f].to_numpy(float)
        codes, _ = enc.encode(x)
        assert np.array_equal(enc.decode(codes, np.random.default_rng(0)), x)
        with pytest.raises(ValueError):
            enc.encode(np.array([6.3]))
    with pytest.raises(ValueError):
        rep.encoders["HbA1c_level"].encode(np.array([np.nan]))


def test_quantile_bins_are_training_fitted_and_decode_inside_their_bin(part, rep):
    for f in ("age", "bmi"):
        enc = rep.encoders[f]
        fit = part["fit"][f].to_numpy(float)
        assert enc.edges[0] == fit[~np.isclose(fit, rp.BMI_SPECIAL)].min() if f == "bmi" else enc.edges[0] == fit.min()
        assert enc.dim <= 16
        codes = np.random.default_rng(1).integers(0, enc.dim, 20000)
        vals = enc.decode(codes, np.random.default_rng(2))
        back, oor = enc.encode(vals)
        assert oor == 0 and (back == codes).mean() > 0.99999  # only float ties at an upper edge can differ
        reg = codes < enc.n_regular_bins
        assert ((vals[reg] >= enc.edges[codes[reg]]) & (vals[reg] <= enc.edges[codes[reg] + 1])).all()


def test_bmi_special_value_has_its_own_exact_bin(part, rep):
    enc = rep.encoders["bmi"]
    codes, _ = enc.encode(np.array([27.32, 27.32, 30.0]))
    assert codes[0] == codes[1] == enc.n_regular_bins and codes[2] != enc.n_regular_bins
    assert np.all(enc.decode(np.array([enc.n_regular_bins] * 5), np.random.default_rng(0)) == 27.32)
    assert enc.special_count == int((part["fit"].bmi.round(2) == 27.32).sum())


def test_out_of_range_is_counted_and_missing_raises(rep):
    codes, oor = rep.encoders["age"].encode(np.array([-5.0, 40.0, 500.0]))
    assert oor == 2 and codes[0] == 0 and codes[2] == rep.encoders["age"].n_regular_bins - 1
    with pytest.raises(ValueError):
        rep.encoders["bmi"].encode(np.array([np.nan]))


def test_site_orders_dims_and_seeded_determinism(part):
    new, old = rp.Representation("new").fit(part["fit"]), rp.Representation("old").fit(part["fit"])
    assert new.sites == ["HbA1c_level", "blood_glucose_level", "age", "bmi"] and old.sites[1] == "age"
    assert new.dims[:2] == (13, 13) and sorted(new.dims) == sorted(old.dims)
    lv = new.encode(part["assess"])
    assert lv.shape == (len(part["assess"]), 4) and (lv < np.array(new.dims)).all()
    assert new.decode(lv, 5).equals(new.decode(lv, 5)) and not new.decode(lv, 5).equals(new.decode(lv, 6))


def test_no_unsupported_discrete_values_and_no_whole_row_copies(part, rep):
    m = tt.TTBornMachine("shrink", 0.5, (1, 1, 4)).fit(rep.encode(part["fit"]), rep.dims)
    dec = rep.decode(m.sample(5000, 3), 4)
    for f in ("HbA1c_level", "blood_glucose_level"):
        assert set(np.unique(dec[f])) <= set(part["fit"][f].unique())
    fit_keys = set(map(tuple, part["fit"][rp.CONT].round(6).to_numpy()))
    assert sum(tuple(r) in fit_keys for r in dec.round(6).to_numpy()) == 0  # jittered age makes exact row copies impossible


def test_old_grid_adapter_matches_b1_encoding(part):
    from b1_encoding import GridEncoding
    og = rp.OldGrid("old").fit(part["fit"])
    assert np.array_equal(og.encode(part["assess"]), GridEncoding(part["fit"]).encode(part["assess"]))
    og_new = rp.OldGrid("new").fit(part["fit"])
    assert np.array_equal(og_new.encode(part["assess"]), og.encode(part["assess"])[:, [0, 2, 1, 3]])


# ---------------------------------------------------------------- estimator

def small_levels(seed=0, n=400, dims=(3, 4, 2, 3)):
    rng = np.random.default_rng(seed)
    return np.column_stack([rng.integers(0, d, n) for d in dims]), dims


def test_born_model_is_normalised_nonnegative_and_full_rank_equals_smoothed_target():
    lv, dims = small_levels()
    full = tt.max_ranks(dims)
    m = tt.TTBornMachine("add", 0.5, tuple(full)).fit(lv, dims)
    p_s = tt.smooth(tt.joint_counts(lv, dims), tt.independent_product(lv, dims), "add", 0.5)
    assert np.allclose(m.probs, p_s, atol=1e-12) and (m.probs >= 0).all() and abs(m.flat.sum() - 1) < 1e-12
    assert math.isclose(m.diagnostics["Z_dense"], m.diagnostics["Z_transfer"], rel_tol=1e-10)


def test_rank_one_shrink_one_recovers_the_independent_product_exactly():
    lv, dims = small_levels(1)
    m = tt.TTBornMachine("shrink", 1.0, (1, 1, 1)).fit(lv, dims)
    assert np.allclose(m.probs, tt.independent_product(lv, dims), atol=1e-12)


def test_exact_enumeration_marginals_and_truncation_monotonicity():
    lv, dims = small_levels(2)
    errs = [tt.TTBornMachine("add", 0.1, (r, r, r)).fit(lv, dims).diagnostics["reconstruction_rel_error"] for r in (1, 2, 4, 12)]
    assert all(a >= b - 1e-12 for a, b in zip(errs, errs[1:])) and errs[-1] < 1e-10
    m = tt.TTBornMachine("add", 0.1, (2, 2, 2)).fit(lv, dims)
    brute = tt.contract(m.cores) ** 2
    assert np.allclose(m.probs, brute / brute.sum())
    assert np.allclose(m.marginal((0,)), m.probs.sum(axis=(1, 2, 3)))


def test_rare_and_empty_cells_get_positive_mass_and_nll_is_finite():
    lv, dims = small_levels(3, n=30)
    m = tt.TTBornMachine("add", 0.05, tuple(tt.max_ranks(dims))).fit(lv, dims)
    assert m.flat.min() > 0 and math.isfinite(tt.nll(m, small_levels(4, n=50)[0]))


def test_sampling_is_reproducible_and_matches_probabilities():
    lv, dims = small_levels(5)
    m = tt.TTBornMachine("shrink", 0.5, (2, 2, 2)).fit(lv, dims)
    a, b = m.sample(200000, 9), m.sample(200000, 9)
    assert np.array_equal(a, b)
    freq = tt.joint_counts(a, dims) / len(a)
    assert 0.5 * np.abs(freq - m.probs).sum() < 0.01


def test_degenerate_singular_values_and_numerical_stability():
    dims = (4, 4, 4, 4)
    lv = np.zeros((10, 4), dtype=int)  # one occupied cell: rank-1, many zero singular values
    m = tt.TTBornMachine("add", 1e-6, (8, 8, 8)).fit(lv, dims)
    assert np.isfinite(m.flat).all() and abs(m.flat.sum() - 1) < 1e-12 and m.diagnostics["effective_ranks"][0] >= 1


def test_direct_comparator_records_negativity_and_stays_a_distribution():
    lv, dims = small_levels(6)
    m = tt.TTBornMachine("add", 0.1, (1, 1, 1), kind="direct").fit(lv, dims)
    assert (m.probs >= 0).all() and abs(m.flat.sum() - 1) < 1e-12
    assert {"negative_cells", "negative_mass", "tv_clipped_vs_unclipped_normalised"} <= set(m.diagnostics)


def test_fit_and_selection_take_no_held_out_rows():
    assert list(inspect.signature(tt.TTBornMachine.fit).parameters) == ["self", "levels", "dims"]
    assert "assess" not in inspect.signature(sel.cross_fit_select).parameters
    f = sel.folds(103, 5, 11)
    assert sorted(np.concatenate(f).tolist()) == list(range(103)) and all(not set(a) & set(b) for i, a in enumerate(f) for b in f[i + 1:])


def test_cross_fit_selection_returns_a_finite_refitted_model():
    lv, dims = small_levels(7, n=300)
    out = sel.cross_fit_select(lv, dims, seed=11, choices=(1, 2), smoothing=[("shrink", 0.5), ("shrink", 1.0)])
    assert math.isfinite(out["best"]["cv_nll"]) and out["n_configs"] == 2 * 8
    assert out["model"].diagnostics["ranks_requested"] == list(out["best"]["ranks"])
