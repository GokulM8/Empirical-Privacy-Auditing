"""Tests for the privacy-confirmation / SHAP study (experiments/privacy_confirmation_shap)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments" / "privacy_confirmation_shap"))
import pcs  # noqa: E402


def test_attack_features_on_a_toy_example_with_known_distances():
    syn = np.array([[float(i), 0.0] for i in range(12)] + [[100.0, 100.0 + k] for k in range(3)])  # a line + far points (KDE non-degenerate)
    rec = np.array([[0.0, 0.0], [0.5, 0.0]])
    f = pcs.attack_features(rec, syn, taus=np.array([0.6, 1.0, 2.5]))
    assert np.allclose(f[0, :4], [0, 1, 4, 9]) and np.allclose(f[1, :4], [0.5, 0.5, 3.5, 8.5])  # no points below 0
    assert f[0, 4:7].tolist() == [1, 2, 3] and f[1, 4:7].tolist() == [2, 2, 4]
    from scipy.stats import gaussian_kde
    assert np.allclose(f[:, 7], gaussian_kde(syn.T, bw_method="scott").logpdf(rec.T))  # log KDE of S at each record


def test_permuted_labels_give_chance_auc_on_random_data():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(1200, 8))
    y = rng.integers(0, 2, 1200)
    r = pcs.run_attack(x, y, seed=11)
    assert abs(r["auc"] - 0.5) < 0.06 and 0 <= r["tpr_at_1pct_fpr"] <= 1
    sep = x.copy()
    sep[:, 0] += 3 * y  # a real signal is detected
    assert pcs.run_attack(sep, y, seed=11)["auc"] > 0.9


def test_tree_shap_sums_to_the_model_margin():
    import xgboost as xgb
    rng = np.random.default_rng(1)
    x = pd.DataFrame(rng.normal(size=(500, 5)), columns=pcs.SHAP_FEATURES)
    y = pd.Series((x.iloc[:, 0] + 0.5 * x.iloc[:, 2] + rng.normal(size=500) > 0).astype(int))
    m = pcs.fit_xgb(x, y, 7)
    contrib, bias = pcs.tree_shap(m, x)
    margin = m.get_booster().predict(xgb.DMatrix(x), output_margin=True)
    assert contrib.shape == (500, 5) and np.allclose(contrib.sum(axis=1) + bias, margin, atol=1e-4)
    e = pcs.shap_endpoints(contrib, contrib)
    assert e["attribution_distance_vs_original"] == 0.0 and e["kendall_tau_vs_original"] == pytest.approx(1.0)


def test_privacy_design_never_reads_test_rows_and_pools_are_disjoint():
    ctx = pcs.b1_context(42)
    assert not {"x_test", "y_test", "test_dia"} & set(ctx)
    members, non = pcs.attack_pools(ctx)
    keys = lambda f: set(map(tuple, f[pcs.CONT].round(9).to_numpy()))  # noqa: E731
    fit_idx = set(ctx["part"]["idx"]["fit"]); stop_idx = set(ctx["part"]["idx"]["stop"])
    assert not fit_idx & stop_idx and len(members) == len(non) == 678
    assert keys(non) == keys(ctx["stop"])


def test_shap_generators_ignore_test_rows():
    ctx = pcs.pft.split_context(42)
    normal = pcs.repaired_sets(42, 11, ctx)
    poisoned = {**ctx, "x_test": ctx["x_test"] * np.nan, "y_test": ctx["y_test"] * 0, "test_dia": ctx["test_dia"] * np.nan}
    again = pcs.repaired_sets(42, 11, poisoned)
    assert normal["aug"].equals(again["aug"]) and normal["tstr"].equals(again["tstr"])


def test_smote_regeneration_matches_the_corrected_run_hash():
    ref = pd.read_csv(REPO / "reconciliation" / "corrected" / "per_run_results.csv")
    want = ref[ref.experiment.str.startswith("C") & ref.split_seed.eq(42) & ref.generator_seed.eq(11) & ref.method.eq("smote_m50")]
    ctx = pcs.pft.split_context(42)
    aug, _ = pcs.pft.evaluator.matched_smote(ctx["x_train"], ctx["y_train"], 3393, 11, standardize=True)
    assert pcs.pft.evaluator.frame_sha256(aug) == want.train_matrix_sha256.iloc[0]


def test_mps_jitter_decode_is_deterministic_and_stays_in_grid_bins():
    ctx = pcs.b1_context(102)
    jit = pcs.rp.OldGrid("old", jitter=True).fit(ctx["part"]["fit"])
    lv = np.random.default_rng(3).integers(0, 16, size=(2000, 4))
    a, b = jit.decode(lv, 5), jit.decode(lv, 5)
    assert a.equals(b)
    assert (ctx["enc"].encode(a) == lv).mean() > 0.999
