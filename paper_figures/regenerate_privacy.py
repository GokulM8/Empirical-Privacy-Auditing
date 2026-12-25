#!/usr/bin/env python3
"""Rule-2 regeneration: per-record values never saved by the 10-split privacy confirmation.

For every split x generator seed of experiments/privacy_confirmation_10split, redraw the synthetic sets with the
unchanged pc10.synthetic_sets (identical seeds) and recompute, with the unchanged pcs / pft functions:
  * per-synthetic-record DCR (distance to the closest training diabetic; pft.privacy_metrics' d1);
  * out-of-fold model-based membership-attack scores (pcs.run_attack's 5-fold XGBoost, identical folds/seeds)
    for the real labels and for the permuted-label run.
Before saving, every regenerated summary (attack AUC, TPR@1%FPR, permuted AUC, median DCR, near-copy rate,
distance-attack AUC) is compared with per_run_privacy.csv; any |difference| > 1e-9 aborts the run.

Split 42 / seed 11 synthetic sets and the generator's training rows are also saved for the illustrative
fidelity figures (C1, C2), with their DCR medians checked the same way.

  OMP_NUM_THREADS=1 /opt/miniconda3/bin/python -I -B paper_figures/regenerate_privacy.py --workers 4
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import argparse
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
TOL = 1e-9


def _setup():
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(REPO / "experiments" / "privacy_confirmation_10split"))
    import pc10  # noqa: F401  (adds the pcs / pft / tt_svd paths)
    return pc10


def oof_scores(features: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
    """pcs.run_attack, line for line, returning the out-of-fold scores instead of only their summary."""
    from sklearn.model_selection import StratifiedKFold
    from xgboost import XGBClassifier
    oof = np.zeros(len(y))
    for train, test in StratifiedKFold(5, shuffle=True, random_state=seed).split(features, y):
        clf = XGBClassifier(n_estimators=100, max_depth=3, random_state=seed, n_jobs=1, eval_metric="logloss")
        clf.fit(features[train], y[train])
        oof[test] = clf.predict_proba(features[test])[:, 1]
    return oof


def per_record(pc10, syn: pd.DataFrame, ctx: dict, seed: int) -> tuple[dict, dict]:
    pcs = pc10.pcs
    pft = pcs.pft
    from sklearn.metrics import roc_auc_score
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import StandardScaler
    cont = pcs.CONT
    # --- distance metrics: identical inputs to pcs.distance_metrics -> pft.privacy_metrics
    pctx = {"train_dia": ctx["train_dia"], "test_dia": ctx["assess"]}
    scaler = pft.standardizer(pctx["train_dia"])
    rr = pft.real_to_real_p5(scaler.transform(pctx["train_dia"].to_numpy(float)))
    members_idx = np.random.default_rng(10_000 + ctx["split"]).choice(len(ctx["train_dia"]), size=len(ctx["assess"]), replace=False)
    summary = pft.privacy_metrics(syn[cont].reset_index(drop=True), pctx, scaler, rr, members_idx)
    real = scaler.transform(ctx["train_dia"][cont].to_numpy(float))
    s = scaler.transform(syn[cont].reset_index(drop=True).to_numpy(float))
    d1 = pft.nn_dist(real, s, k=2)[:, 0]
    # --- model-based attack: identical to pcs.attack_for_set
    members, nonmembers = pcs.attack_pools(ctx)
    sc = StandardScaler().fit(members[cont].to_numpy(float))
    z = lambda f: sc.transform(f[cont].to_numpy(float))  # noqa: E731
    ref = NearestNeighbors(n_neighbors=1).fit(z(ctx["train_dia"])).kneighbors(z(ctx["assess"]))[0][:, 0]
    taus = np.quantile(ref, [0.05, 0.25, 0.50])
    records = np.vstack([z(members), z(nonmembers)])
    y = np.r_[np.ones(len(members)), np.zeros(len(nonmembers))].astype(int)
    feats = pcs.attack_features(records, z(syn), taus)
    oof = oof_scores(feats, y, seed)
    y_perm = np.random.default_rng(30_000 + 100 * ctx["split"] + seed).permutation(y)
    oof_perm = oof_scores(feats, y_perm, seed)
    regen = {"attack_auc": float(roc_auc_score(y, oof)), "attack_tpr_at_1pct_fpr": pcs.tpr_at_fpr(y, oof),
             "perm_auc": float(roc_auc_score(y_perm, oof_perm)), "perm_tpr_at_1pct_fpr": pcs.tpr_at_fpr(y_perm, oof_perm),
             "dcr_median": float(np.median(d1)), "dcr_median_via_pft": summary["dcr_median"],
             "frac_below_rr_p5": float(np.mean(d1 < rr)), "rr_p5_threshold": float(rr), "mia_auc": summary["mia_auc"],
             "exact_match_rate": summary["exact_match_rate"]}
    arrays = {"dcr": d1, "y": y, "oof": oof, "y_perm": y_perm, "oof_perm": oof_perm}
    return regen, arrays


def job(split: int) -> list[dict]:
    pc10 = _setup()
    saved = pd.read_csv(REPO / "experiments/privacy_confirmation_10split/per_run_privacy.csv")
    ctx = pc10.pcs.b1_context(split)
    checks, arrays = [], {}
    for seed in pc10.SEEDS:
        sets, _config = pc10.synthetic_sets(ctx, seed)
        for method, syn in sets.items():
            regen, arr = per_record(pc10, syn, ctx, seed)
            row = saved[(saved.split_seed == split) & (saved.seed == seed) & (saved.method == method)]
            if len(row) != 1:
                raise AssertionError(f"no unique saved row for {split}/{seed}/{method}")
            row = row.iloc[0]
            for key, col in [("attack_auc", "attack_auc"), ("attack_tpr_at_1pct_fpr", "attack_tpr_at_1pct_fpr"), ("perm_auc", "perm_auc"),
                             ("perm_tpr_at_1pct_fpr", "perm_tpr_at_1pct_fpr"), ("dcr_median", "dcr_median"),
                             ("dcr_median_via_pft", "dcr_median"), ("frac_below_rr_p5", "frac_below_rr_p5"),
                             ("rr_p5_threshold", "rr_p5_threshold"), ("exact_match_rate", "exact_match_rate"), ("mia_auc", "mia_auc")]:
                sv = float(row[col])
                if method == "holdout_reference" and col == "mia_auc":
                    continue  # undefined by design (PROTOCOL.md 3): saved as NaN
                diff = abs(regen[key] - sv)
                checks.append({"split_seed": split, "seed": seed, "method": method, "statistic": key, "saved_column": col,
                               "regenerated": regen[key], "saved": sv, "abs_diff": diff, "match": bool(diff <= TOL)})
                if diff > TOL:
                    raise AssertionError(f"MISMATCH split {split} seed {seed} {method} {key}: regenerated {regen[key]!r} vs saved {sv!r}")
            for k, v in arr.items():
                arrays[f"{seed}/{method}/{k}"] = v
            if split == 42 and seed == 11:
                pd.DataFrame(syn[pc10.pcs.CONT]).to_csv(HERE / "regenerated" / f"split42_seed11_{method}.csv", index=False)
        print(f"[regen] split {split} seed {seed} OK", flush=True)
    if split == 42:
        ctx["train_dia"].to_csv(HERE / "regenerated" / "split42_fit_rows_training_diabetics.csv", index=False)
    np.savez_compressed(HERE / "regenerated" / f"privacy_per_record_split{split}.npz", **arrays)
    return checks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--splits", type=int, nargs="*", default=[42, 102, 256, 512, 1023, 2024, 3141, 4096, 5555, 7777])
    a = ap.parse_args()
    (HERE / "regenerated").mkdir(exist_ok=True)
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn"), max_tasks_per_child=1) as pool:
        results = list(pool.map(job, a.splits))
    checks = [c for r in results for c in r]
    out = HERE / "regenerated" / "privacy_regeneration_checks.csv"
    pd.DataFrame(checks).to_csv(out, index=False)
    print(json.dumps({"n_checks": len(checks), "all_match": all(c["match"] for c in checks),
                      "max_abs_diff": max(c["abs_diff"] for c in checks)}, indent=1))


if __name__ == "__main__":
    main()
