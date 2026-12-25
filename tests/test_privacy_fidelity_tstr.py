"""Tests for the privacy / fidelity / TSTR study (experiments/privacy_fidelity_tstr)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments" / "privacy_fidelity_tstr"))
import pft  # noqa: E402

CONT = pft.CONT


@pytest.fixture(scope="module")
def ctx42():
    return pft.split_context(42)


def toy_ctx():
    train = pd.DataFrame([[0, 0, 0, 0], [10, 0, 0, 0], [0, 10, 0, 0], [0, 0, 10, 0]], columns=CONT, dtype=float)
    test = pd.DataFrame([[100, 100, 100, 100]], columns=CONT, dtype=float)
    return {"train_dia": train, "test_dia": test}


class Identity:
    def transform(self, x):
        return np.asarray(x, dtype=float)


def test_dcr_nndr_exact_match_and_mia_on_a_toy_example():
    ctx = toy_ctx()
    syn = pd.DataFrame([[0, 0, 0, 0], [3, 0, 0, 0], [0, 0, 0, 4]], columns=CONT, dtype=float)
    m = pft.privacy_metrics(syn, ctx, Identity(), rr_p5=1.0, members=np.array([0]))
    # nearest real distances: 0, 3, 4 -> median 3; second-nearest: 10, 7, sqrt(116); NNDR 0, 3/7, 4/sqrt(116)
    assert m["dcr_median"] == 3.0 and m["frac_below_rr_p5"] == pytest.approx(1 / 3)
    assert m["nndr_median"] == pytest.approx(4 / np.sqrt(116))
    assert m["exact_match_rate"] == pytest.approx(1 / 3)
    assert m["mia_auc"] == 1.0  # the member (an exact copy) is nearer to the synthetic set than the far non-member


def test_real_to_real_threshold_is_leave_one_out():
    x = np.array([[0.0, 0], [1, 0], [5, 0], [5, 0]])
    d = pft.nn_dist(x, x, k=2)[:, 1]
    assert sorted(d.tolist()) == [0.0, 0.0, 1.0, 1.0]  # duplicates give 0, self-match excluded


def test_jitter_stays_inside_each_quantisation_bin(ctx42):
    levels = np.random.default_rng(0).integers(0, 16, size=(20000, 4))
    v = pft.jitter_levels(levels, 123)
    assert ((v >= levels - 0.5) & (v <= levels + 0.5) & (v >= 0) & (v <= 15)).all()
    assert not np.array_equal(v, levels)
    raw = pft.decode_values(v, ctx42["minmax"])
    back = pft.rce.encode_minority(raw, ctx42["minmax"])
    assert (back == levels).mean() > 0.9999  # only exact bin-edge ties can round differently
    assert (raw.to_numpy() >= ctx42["minmax"].data_min_ - 1e-12).all() and (raw.to_numpy() <= ctx42["minmax"].data_max_ + 1e-12).all()


def test_smote_regeneration_matches_corrected_run_hash(ctx42):
    ref = pd.read_csv(REPO / "reconciliation" / "corrected" / "per_run_results.csv")
    want = ref[ref.experiment.str.startswith("C") & ref.split_seed.eq(42) & ref.generator_seed.eq(11) & ref.method.eq("smote_m50")]
    aug, _ = pft.evaluator.matched_smote(ctx42["x_train"], ctx42["y_train"], 3393, 11, standardize=True)
    assert pft.evaluator.frame_sha256(aug) == want.train_matrix_sha256.iloc[0]
    assert pft.smote_synthetic(ctx42, 3393, 11).equals(aug.iloc[len(ctx42["x_train"]):].reset_index(drop=True))


def test_no_test_rows_are_used_by_any_generator(ctx42):
    copula = pft.GaussianCopula().fit(ctx42["train_dia"])
    normal = pft.ratio_sets(ctx42, 11, 30, copula)
    poisoned = {**ctx42, "x_test": ctx42["x_test"] * np.nan, "y_test": ctx42["y_test"] * 0, "test_dia": ctx42["test_dia"] * np.nan}
    again = pft.ratio_sets(poisoned, 11, 30, pft.GaussianCopula().fit(poisoned["train_dia"]))
    assert all(normal[k].equals(again[k]) for k in normal)
    t1 = pft.tstr_sets(ctx42, 22, copula)
    t2 = pft.tstr_sets(poisoned, 22, copula)
    assert all(t1[k].equals(t2[k]) for k in t1)
    # generator training rows are training diabetics and share no row with the test split
    raw_train, raw_test = pft.rce.load_raw_train_test(seed=42)
    pft.rce.assert_no_test_leakage(raw_train[raw_train.diabetes.eq(1)], raw_test)


def test_saved_mps_files_are_reproduced_and_sets_have_matched_counts(ctx42):
    sets = pft.ratio_sets(ctx42, 11, 50, pft.GaussianCopula().fit(ctx42["train_dia"]))
    assert set(sets) == set(pft.GENERATORS) and {len(s) for s in sets.values()} == {3393}
    g, j = sets["mps_grid"], sets["mps_jitter"]
    assert not np.allclose(g[CONT].to_numpy(), j[CONT].to_numpy())
    assert (pft.rce.encode_minority(j[CONT], ctx42["minmax"]) == pft.rce.encode_minority(g[CONT], ctx42["minmax"])).mean() > 0.999


def test_copula_stays_in_range_and_keeps_correlation(ctx42):
    cop = pft.GaussianCopula().fit(ctx42["train_dia"])
    s = cop.sample(20000, 1)
    real = ctx42["train_dia"]
    assert (s.min() >= real.min() - 1e-9).all() and (s.max() <= real.max() + 1e-9).all()
    assert np.abs(real.corr("spearman").to_numpy() - s.corr("spearman").to_numpy()).max() < 0.05


def test_tstr_matrix_excludes_real_diabetics(ctx42):
    syn = pft.tstr_sets(ctx42, 11, pft.GaussianCopula().fit(ctx42["train_dia"]))["mps_grid"]
    x, y = pft.tstr_matrix(ctx42, syn)
    assert int(y.sum()) == 6786 and int((y == 0).sum()) == int((ctx42["y_train"] == 0).sum())
    real_pos = ctx42["x_train"][ctx42["y_train"].to_numpy() == 1]
    assert not x[y.to_numpy() == 1].reset_index(drop=True).equals(real_pos.reset_index(drop=True))
    assert x.iloc[: int((y == 0).sum())].equals(ctx42["x_train"][ctx42["y_train"].to_numpy() == 0].reset_index(drop=True))


def test_job_dirs_follow_the_reconciliation_mapping():
    for split in pft.SPLITS:
        for gen in pft.GEN_SEEDS:
            d = pft.job_dir(split, gen)
            assert d.parent.parent.name == ("experiment_C_corrected_20261025" if split in {42, 102, 256, 512} else "experiment_C_corrected_20261025_cont")
            assert (d / "manifest.json").exists()
    assert "_cont" in str(pft.job_dir(1023, 22))  # not the incomplete leftover in the first root
