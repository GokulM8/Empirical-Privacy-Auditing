"""Shared generation and metric code for the privacy-confirmation / SHAP study (PROTOCOL.md).

Two designs, both reusing existing generators without retraining:
  design B1   (privacy; splits 42, 102, 256 x seeds 11, 22, 33): exactly the tt_svd Gate C privacy design.
              Synthetic sets are regenerated with run_gates.gate_c_job's functions and seeds (deterministic
              cross-fitted TT-SVD selection, seeded sampling); regeneration is verified against the saved per-run
              metrics. Training-data only: fit rows (training diabetics), stop rows (never seen by any generator),
              assess rows (real held-out patients).
  design PFT  (SHAP; 10 corrected-C splits x 3 generator seeds): exactly the privacy_fidelity_tstr sets
              (saved model.pkl / CSVs, regenerated SMOTE), plus the repaired MPS where it exists (splits 42/102/256).
MPS here is a classical tensor-network simulation.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
MI = REPO / "experiments" / "mps_improvement"
for p in (MI / "tt_svd", MI / "stage_b1", MI / "dependency_fidelity", MI / "dependency_recovery", REPO / "experiments" / "privacy_fidelity_tstr"):
    sys.path.insert(0, str(p))
import b1_common as c  # noqa: E402
import cv_select as cs  # noqa: E402
import pft  # noqa: E402
import representation as rp  # noqa: E402
import ttsvd as tt  # noqa: E402

CONT = rp.CONT
B1_SPLITS = (42, 102, 256)
SEEDS = (11, 22, 33)
PRIVACY_METHODS = ("holdout_reference", "repaired_mps", "mps_jitter", "gaussian_copula", "smote", "independent_marginal")
SAVED_NAME = {"repaired_mps": "tt_L3_repaired", "smote": "smote", "gaussian_copula": "gaussian_copula",
              "independent_marginal": "independent_product", "holdout_reference": "holdout_reference_assess_rows"}


# ================================================================ design B1 (privacy)

def b1_context(split: int) -> dict:
    import run_df1 as df1  # noqa: F401
    from b1_encoding import GridEncoding
    from evaluate_downstream_fixed import real_feature_frame
    from prepare_data import load_raw_train_test
    part = c.load_partitions(split)
    enc = GridEncoding(part["fit"])
    raw_train, _test_discarded = load_raw_train_test(seed=split)
    del _test_discarded
    rep = rp.Representation("new").fit(part["fit"])
    return {"split": split, "part": part, "enc": enc, "rep": rep, "fit_new": rep.encode(part["fit"]),
            "df1_ctx": {"part": part, "enc": enc, "fit_lv": enc.encode(part["fit"]), "assess_lv": enc.encode(part["assess"]),
                        "fit_x": real_feature_frame(part["fit"]), "majority_x": real_feature_frame(raw_train[raw_train.diabetes.eq(0)])},
            "train_dia": part["fit"][CONT].astype(float).reset_index(drop=True),
            "assess": part["assess"][CONT].astype(float).reset_index(drop=True),
            "stop": part["stop"][CONT].astype(float).reset_index(drop=True)}


def b1_synthetic_sets(ctx: dict, seed: int, n: int | None = None) -> dict[str, pd.DataFrame]:
    """Synthetic sets of n rows (default |assess| = 1,358) exactly as run_gates.gate_c_job draws them, plus the new
    canonical-MPS-jitter set (R0 levels, jittered inside the grid bins; PROTOCOL.md section 3)."""
    import mps_b1
    import run_df1 as df1
    n = len(ctx["assess"]) if n is None else n
    split, rep = ctx["split"], ctx["rep"]
    l3 = cs.cross_fit_select(ctx["fit_new"], rep.dims, seed)["model"]
    r0 = df1.mps_probs(df1.MPS_ARMS["mps_R0"] / f"s{split}_g{seed}")
    r0_levels = mps_b1.sample_levels(r0, n, seed, 4, 4)
    indep = tt.TTBornMachine("shrink", 1.0, (1, 1, 1)).fit(ctx["fit_new"], rep.dims)
    copula = pft.GaussianCopula().fit(ctx["train_dia"])
    jit = rp.OldGrid("old", jitter=True).fit(ctx["part"]["fit"])
    return {"repaired_mps": rep.decode(l3.sample(n, seed), seed * 1000 + 1),
            "canonical_mps_grid": ctx["enc"].decode(r0_levels),
            "mps_jitter": jit.decode(r0_levels, seed * 1000 + 900),
            "gaussian_copula": copula.sample(n, seed * 1000 + 800),
            "smote": df1.arm_samples("smote", split, seed, n, ctx["df1_ctx"])[1],
            "independent_marginal": rep.decode(indep.sample(n, seed), seed * 1000 + 3),
            "holdout_reference": ctx["assess"]}


def distance_metrics(syn: pd.DataFrame, ctx: dict) -> dict:
    """The tt_svd distance metrics, recomputed with the identical pft.privacy_metrics call and members draw."""
    pctx = {"train_dia": ctx["train_dia"], "test_dia": ctx["assess"]}
    scaler = pft.standardizer(pctx["train_dia"])
    rr = pft.real_to_real_p5(scaler.transform(pctx["train_dia"].to_numpy(float)))
    members = np.random.default_rng(10_000 + ctx["split"]).choice(len(ctx["train_dia"]), size=len(ctx["assess"]), replace=False)
    return pft.privacy_metrics(syn[CONT].reset_index(drop=True), pctx, scaler, rr, members)


# ================================================================ model-based membership-inference attack

def attack_pools(ctx: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Members: |stop| fit rows (default_rng(20_000 + split)); non-members: the stop rows (seen by no generator)."""
    rng = np.random.default_rng(20_000 + ctx["split"])
    idx = rng.choice(len(ctx["train_dia"]), size=len(ctx["stop"]), replace=False)
    return ctx["train_dia"].iloc[np.sort(idx)].reset_index(drop=True), ctx["stop"]


def attack_features(records: np.ndarray, syn: np.ndarray, taus: np.ndarray) -> np.ndarray:
    """Per real record: distances to the 1st/2nd/5th/10th nearest synthetic rows, counts of synthetic rows within each
    tau, and the log Gaussian-KDE density of the synthetic set (Scott's rule) at the record. Inputs are standardised."""
    from scipy.stats import gaussian_kde
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=10).fit(syn)
    d = nn.kneighbors(records)[0]
    counts = [np.array([len(r) for r in nn.radius_neighbors(records, radius=float(t), return_distance=False)]) for t in taus]
    kde = gaussian_kde(syn.T, bw_method="scott")
    logd = kde.logpdf(records.T)
    return np.column_stack([d[:, 0], d[:, 1], d[:, 4], d[:, 9], *counts, logd])


ATTACK_FEATURES = ["d1", "d2", "d5", "d10", "count_tau_p5", "count_tau_p25", "count_tau_p50", "log_kde"]


def tpr_at_fpr(y: np.ndarray, score: np.ndarray, fpr_max: float = 0.01) -> float:
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(y, score)
    return float(tpr[fpr <= fpr_max].max()) if (fpr <= fpr_max).any() else 0.0


def run_attack(features: np.ndarray, y: np.ndarray, seed: int) -> dict:
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from xgboost import XGBClassifier
    oof = np.zeros(len(y))
    for train, test in StratifiedKFold(5, shuffle=True, random_state=seed).split(features, y):
        clf = XGBClassifier(n_estimators=100, max_depth=3, random_state=seed, n_jobs=1, eval_metric="logloss")
        clf.fit(features[train], y[train])
        oof[test] = clf.predict_proba(features[test])[:, 1]
    return {"auc": float(roc_auc_score(y, oof)), "tpr_at_1pct_fpr": tpr_at_fpr(y, oof)}


def attack_for_set(syn: pd.DataFrame, ctx: dict, seed: int) -> dict:
    from sklearn.preprocessing import StandardScaler
    members, nonmembers = attack_pools(ctx)
    scaler = StandardScaler().fit(members[CONT].to_numpy(float))
    z = lambda f: scaler.transform(f[CONT].to_numpy(float))  # noqa: E731
    from sklearn.neighbors import NearestNeighbors
    ref = NearestNeighbors(n_neighbors=1).fit(z(ctx["train_dia"])).kneighbors(z(ctx["assess"]))[0][:, 0]  # holdout reference DCR
    taus = np.quantile(ref, [0.05, 0.25, 0.50])
    records = np.vstack([z(members), z(nonmembers)])
    y = np.r_[np.ones(len(members)), np.zeros(len(nonmembers))].astype(int)
    feats = attack_features(records, z(syn), taus)
    real = run_attack(feats, y, seed)
    perm = run_attack(feats, np.random.default_rng(30_000 + 100 * ctx["split"] + seed).permutation(y), seed)
    return {"attack_auc": real["auc"], "attack_tpr_at_1pct_fpr": real["tpr_at_1pct_fpr"], "perm_auc": perm["auc"],
            "perm_tpr_at_1pct_fpr": perm["tpr_at_1pct_fpr"], "n_members": int(len(members)), "n_nonmembers": int(len(nonmembers)),
            "n_synthetic": int(len(syn)), "tau_p5": float(taus[0]), "tau_p25": float(taus[1]), "tau_p50": float(taus[2])}


# ================================================================ SHAP (design PFT)

SHAP_FEATURES = ["HbA1c_level", "age", "blood_glucose_level", "bmi", "smoking_history"]


def fit_xgb(x: pd.DataFrame, y: pd.Series, seed: int):
    """The evaluate() classifier: XGBoost, 100 trees, logloss, random_state = seed (split seed in C/PFT mode)."""
    from xgboost import XGBClassifier
    return XGBClassifier(n_estimators=100, random_state=seed, eval_metric="logloss", n_jobs=-1).fit(x, y)


def tree_shap(model, x: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Exact path-dependent TreeSHAP (log-odds). Returns (contributions n x 5, bias n); contributions + bias = margin."""
    import xgboost as xgb
    booster = model.get_booster()
    d = xgb.DMatrix(x)
    contrib = booster.predict(d, pred_contribs=True)
    margin = booster.predict(d, output_margin=True)
    if not np.allclose(contrib.sum(axis=1), margin, atol=1e-4):
        raise AssertionError("TreeSHAP contributions do not sum to the model margin")
    return contrib[:, :-1], contrib[:, -1]


def shap_endpoints(contrib: np.ndarray, contrib_orig: np.ndarray) -> dict:
    from scipy.stats import kendalltau
    imp, imp_o = np.abs(contrib).mean(axis=0), np.abs(contrib_orig).mean(axis=0)
    return {**{f"mean_abs_shap_{f}": float(v) for f, v in zip(SHAP_FEATURES, imp)},
            "kendall_tau_vs_original": float(kendalltau(imp, imp_o).statistic),
            "attribution_distance_vs_original": float(np.abs(contrib - contrib_orig).sum(axis=1).mean())}


def repaired_sets(split: int, gen: int, pctx: dict) -> dict[str, pd.DataFrame]:
    """Repaired-MPS augmentation (3,393) and TSTR (6,786) sets from the B1 fit-row TT-SVD model (splits 42/102/256)."""
    part = c.load_partitions(split)
    rep = rp.Representation("new").fit(part["fit"])
    model = cs.cross_fit_select(rep.encode(part["fit"]), rep.dims, gen)["model"]
    aug = pft.with_smoking(rep.decode(model.sample(3393, gen), gen * 1000 + 1), pctx, gen)
    tstr = pft.with_smoking(rep.decode(model.sample(pctx["n_min"], gen * 1000 + 700), gen * 1000 + 701), pctx, gen)
    for s in (aug, tstr):
        pft.evaluator.assert_same_feature_space(pctx["x_train"], s)
    return {"aug": aug, "tstr": tstr}
