"""Tests for the 10-split privacy confirmation (experiments/privacy_confirmation_10split)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments" / "privacy_confirmation_10split"))
import pc10  # noqa: E402


def test_reproduction_of_saved_split42_seed11_values():
    rows = pd.DataFrame(pc10.run_split(42, (11,)))
    base = REPO / "experiments" / "privacy_confirmation_shap"
    old = pd.read_csv(base / "per_run_privacy_attack.csv").merge(pd.read_csv(base / "per_run_privacy_distance.csv"), on=["split_seed", "seed", "method", "n"])
    m = rows.merge(old[old.split_seed.eq(42) & old.seed.eq(11)], on=["split_seed", "seed", "method"], suffixes=("", "_old"))
    assert len(m) == 7
    for c in ("attack_auc", "attack_tpr_at_1pct_fpr", "dcr_median"):
        assert np.abs(m[c] - m[c + "_old"]).max() <= 1e-9


@pytest.mark.parametrize("split", [42, 4096])
def test_member_and_nonmember_pools_do_not_overlap(split):
    ctx = pc10.pcs.b1_context(split)
    idx = ctx["part"]["idx"]
    assert not set(idx["fit"]) & set(idx["stop"]) and not set(idx["fit"]) & set(idx["assess"]) and not set(idx["stop"]) & set(idx["assess"])
    members, non = pc10.pcs.attack_pools(ctx)
    key = lambda f: set(map(tuple, f[pc10.pcs.CONT].round(9).to_numpy()))  # noqa: E731
    assert len(members) == len(non) == 678 and key(non) == key(ctx["stop"])
    assert key(members) <= key(ctx["train_dia"])


def test_no_test_rows_in_any_fit(monkeypatch):
    """The partition helper discards the test split; poisoning it must not change any generator output."""
    import prepare_data
    real = prepare_data.load_raw_train_test

    def poisoned(seed=None):
        train, test = real(seed)
        return train, test.assign(**{c: np.nan for c in test.columns})
    ctx = pc10.pcs.b1_context(512)
    clean, _ = pc10.synthetic_sets(ctx, 11, n=200)
    for mod in [prepare_data, pc10.pcs.c, sys.modules.get("run_df1")]:
        if mod is not None and hasattr(mod, "load_raw_train_test"):
            monkeypatch.setattr(mod, "load_raw_train_test", poisoned)
    ctx_p = pc10.pcs.b1_context(512)
    dirty, _ = pc10.synthetic_sets(ctx_p, 11, n=200)
    assert not {"x_test", "y_test", "test_dia"} & set(ctx_p)
    for k in clean:
        assert clean[k].equals(dirty[k]), k


def test_worst_case_auc_is_elementwise_max():
    a, b = np.array([0.5, 0.61, 0.4]), np.array([0.55, 0.6, 0.4])
    assert np.array_equal(pc10.worst_case_auc(a, b), np.maximum(a, b))
    out = REPO / "experiments" / "privacy_confirmation_10split" / "per_run_privacy.csv"
    if out.exists():
        d = pd.read_csv(out)
        ok = d.mia_auc.notna()
        assert np.allclose(d.worst_case_auc[ok], np.maximum(d.attack_auc[ok], d.mia_auc[ok]))
        assert np.allclose(d.worst_case_auc[~ok], d.attack_auc[~ok])
