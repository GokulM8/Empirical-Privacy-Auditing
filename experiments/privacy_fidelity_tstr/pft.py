"""Privacy / fidelity / TSTR library (PROTOCOL.md). Reuses the corrected pipeline unchanged:
run_corrected_experiments (split loading, MinMax, grid encode/decode, mps_samples, controls) and
evaluate_downstream_fixed (matched_smote, sample_smoking, synthetic_feature_frame, evaluate, guards).
MPS-QCBM here is a classical tensor-network simulation; nothing in this module is quantum.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import run_corrected_experiments as rce  # noqa: E402
from run_corrected_experiments import evaluator  # noqa: E402
from evaluate_generation import metrics as eg_metrics  # noqa: E402

CONT = list(evaluator.CONTINUOUS_FEATURES)
FEATURES = list(evaluator.FEATURES)
PRECISION = {"HbA1c_level": 1, "age": 2, "blood_glucose_level": 0, "bmi": 2}
SPLITS = (42, 102, 256, 512, 1023, 2024, 3141, 4096, 5555, 7777)
GEN_SEEDS = (11, 22, 33)
RATIOS = (30, 40, 50)
GENERATORS = ("mps_grid", "mps_jitter", "smote", "ctrl_uniform", "ctrl_marginal", "gaussian_copula")
C_DIRS = (REPO / "experiments" / "experiment_C_corrected_20261025", REPO / "experiments" / "experiment_C_corrected_20261025_cont")
TSTR_OFFSET = 700


FIRST_ROOT_SPLITS = {42, 102, 256, 512}  # reconciliation/analyze_corrected.py RUNS["C_corrected"]: the first C run was
                                        # interrupted; splits 1023-7777 are canonical in the _cont root (1023 has partial
                                        # leftovers in the first root that the reconciliation does not use)


def job_dir(split: int, gen: int) -> Path:
    """The canonical corrected-C job directory, exactly as the reconciliation assembles C_corrected."""
    root = C_DIRS[0] if split in FIRST_ROOT_SPLITS else C_DIRS[1]
    d = root / f"split_{split}" / f"gen_{gen}"
    if not (d / "model.pkl").exists() or not (d / "manifest.json").exists():
        raise FileNotFoundError(f"canonical corrected-C job missing or incomplete: {d}")
    return d


# ---------------------------------------------------------------- split context (training rows only, except test eval data)

def split_context(split: int) -> dict:
    raw_train, raw_test = rce.load_raw_train_test(seed=split)
    x_train, x_test = evaluator.real_feature_frame(raw_train), evaluator.real_feature_frame(raw_test)
    y_train, y_test = raw_train.diabetes.astype(int), raw_test.diabetes.astype(int)
    train_dia = raw_train.loc[raw_train.diabetes.eq(1)]
    rce.assert_no_test_leakage(train_dia, raw_test)
    minmax = rce.fit_minmax_on_minority(raw_train)
    return {"split": split, "raw_train": raw_train, "x_train": x_train, "y_train": y_train, "x_test": x_test, "y_test": y_test,
            "train_dia": train_dia[CONT].reset_index(drop=True).astype(float),
            "test_dia": raw_test.loc[raw_test.diabetes.eq(1), CONT].reset_index(drop=True).astype(float),
            "minmax": minmax, "encoded_minority": rce.encode_minority(train_dia[CONT], minmax), "n_min": int(y_train.sum())}


# ---------------------------------------------------------------- generators

def jitter_levels(levels: np.ndarray, seed: int) -> np.ndarray:
    """Uniform jitter inside each rint quantisation bin: level + U(-0.5, 0.5), clipped to [0, 15] (PROTOCOL_DEVIATIONS D1)."""
    rng = np.random.default_rng(seed)
    top = 2 ** rce.BITS - 1
    return np.clip(np.asarray(levels, dtype=float) + rng.uniform(-0.5, 0.5, size=np.shape(levels)), 0, top)


def decode_values(values: np.ndarray, minmax) -> pd.DataFrame:
    """Continuous level values (0..15) -> raw units, clipped to the training-minority range."""
    raw = minmax.inverse_transform(np.asarray(values, dtype=float) / (2 ** rce.BITS - 1))
    raw = np.clip(raw, minmax.data_min_, minmax.data_max_)
    return pd.DataFrame(raw, columns=CONT)


class GaussianCopula:
    """Self-written Gaussian copula on continuous features (PROTOCOL.md section 2): normal-score correlation +
    linearly interpolated empirical quantiles. Fitted on training diabetics only."""

    def fit(self, frame: pd.DataFrame) -> "GaussianCopula":
        x = frame[CONT].to_numpy(float)
        n = len(x)
        u = np.column_stack([stats.rankdata(x[:, j]) / (n + 1) for j in range(x.shape[1])])
        self.corr = np.corrcoef(stats.norm.ppf(u).T)
        self.chol = np.linalg.cholesky(self.corr)
        self.sorted = [np.sort(x[:, j]) for j in range(x.shape[1])]
        return self

    def sample(self, n: int, seed: int) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        z = rng.standard_normal((n, len(CONT))) @ self.chol.T
        u = stats.norm.cdf(z)
        cols = [np.quantile(self.sorted[j], u[:, j], method="linear") for j in range(len(CONT))]
        return pd.DataFrame(np.column_stack(cols), columns=CONT)


def smote_synthetic(ctx: dict, n: int, seed: int) -> pd.DataFrame:
    """Exactly the corrected-run SMOTE (matched_smote, standardize=True); returns only the synthetic rows (FEATURES)."""
    aug, _ = evaluator.matched_smote(ctx["x_train"], ctx["y_train"], n, seed, standardize=True)
    return aug.iloc[len(ctx["x_train"]):].reset_index(drop=True)


def with_smoking(cont: pd.DataFrame, ctx: dict, gen: int) -> pd.DataFrame:
    return evaluator.synthetic_feature_frame(cont, evaluator.sample_smoking(ctx["raw_train"], len(cont), gen), "independent")


def ratio_sets(ctx: dict, gen: int, r: int, copula: GaussianCopula) -> dict[str, pd.DataFrame]:
    """The n_r-row sets used for privacy and fidelity (classifier feature space, raw units)."""
    d = job_dir(ctx["split"], gen)
    n = int(ctx["n_min"] * r / 100)
    model = pickle.loads((d / "model.pkl").read_bytes())
    fresh, levels = rce.mps_samples(model, n, gen, ctx["minmax"])
    saved = pd.read_csv(d / "synthetic" / f"mps_m{r}.csv")
    if not np.allclose(fresh.to_numpy(), saved.to_numpy(), rtol=0, atol=1e-12):
        raise AssertionError(f"MPS redraw does not reproduce {d}/synthetic/mps_m{r}.csv")
    sets = {"mps_grid": with_smoking(saved, ctx, gen),
            "mps_jitter": with_smoking(decode_values(jitter_levels(levels, gen * 1000 + r + 900), ctx["minmax"]), ctx, gen),
            "smote": smote_synthetic(ctx, n, gen),
            "ctrl_uniform": with_smoking(pd.read_csv(d / "synthetic" / f"ctrl_uniform_m{r}.csv"), ctx, gen),
            "ctrl_marginal": with_smoking(pd.read_csv(d / "synthetic" / f"ctrl_marginal_m{r}.csv"), ctx, gen),
            "gaussian_copula": with_smoking(copula.sample(n, gen * 1000 + r + 800), ctx, gen)}
    for name, s in sets.items():
        if len(s) != n or list(s.columns) != FEATURES:
            raise AssertionError(f"{name}: {len(s)} rows / columns {list(s.columns)}")
        evaluator.assert_same_feature_space(ctx["x_train"], s)
    return sets


def tstr_sets(ctx: dict, gen: int, copula: GaussianCopula) -> dict[str, pd.DataFrame]:
    """Fresh n_min-row synthetic diabetic sets for TSTR (PROTOCOL.md section 2, TSTR column)."""
    n, s = ctx["n_min"], gen * 1000 + TSTR_OFFSET
    model = pickle.loads((job_dir(ctx["split"], gen) / "model.pkl").read_bytes())
    grid, levels = rce.mps_samples(model, n, s, ctx["minmax"])
    uni, _ = rce.uniform_control(n, s, ctx["minmax"])
    mar, _ = rce.marginal_control(n, s + 500, ctx["minmax"], ctx["encoded_minority"])
    sets = {"mps_grid": with_smoking(grid, ctx, gen),
            "mps_jitter": with_smoking(decode_values(jitter_levels(levels, s + 900), ctx["minmax"]), ctx, gen),
            "smote": smote_synthetic(ctx, n, gen),
            "ctrl_uniform": with_smoking(uni, ctx, gen), "ctrl_marginal": with_smoking(mar, ctx, gen),
            "gaussian_copula": with_smoking(copula.sample(n, s + 800), ctx, gen)}
    for name, x in sets.items():
        if len(x) != n:
            raise AssertionError(f"TSTR {name}: {len(x)} rows")
        evaluator.assert_same_feature_space(ctx["x_train"], x)
    return sets


# ---------------------------------------------------------------- Track E: privacy

def standardizer(train_dia: pd.DataFrame):
    from sklearn.preprocessing import StandardScaler
    return StandardScaler().fit(train_dia[CONT].to_numpy(float))


def nn_dist(reference: np.ndarray, query: np.ndarray, k: int = 1) -> np.ndarray:
    from sklearn.neighbors import NearestNeighbors
    return NearestNeighbors(n_neighbors=k).fit(reference).kneighbors(query)[0]


def real_to_real_p5(real_std: np.ndarray) -> float:
    """5th percentile of leave-one-out nearest-neighbour distances among training diabetics."""
    return float(np.quantile(nn_dist(real_std, real_std, k=2)[:, 1], 0.05))


def exact_match_rate(syn: pd.DataFrame, real: pd.DataFrame) -> float:
    def keys(f):
        return set(map(tuple, np.column_stack([np.round(f[c].to_numpy(float), PRECISION[c]) for c in CONT])))
    real_keys = keys(real)
    rows = np.column_stack([np.round(syn[c].to_numpy(float), PRECISION[c]) for c in CONT])
    return float(np.mean([tuple(r) in real_keys for r in rows]))


def privacy_metrics(syn: pd.DataFrame, ctx: dict, scaler, rr_p5: float, members: np.ndarray) -> dict:
    from sklearn.metrics import roc_auc_score
    real = scaler.transform(ctx["train_dia"][CONT].to_numpy(float))
    s = scaler.transform(syn[CONT].to_numpy(float))
    d = nn_dist(real, s, k=2)
    d1, d2 = d[:, 0], d[:, 1]
    nndr = np.where(d2 > 0, d1 / np.where(d2 > 0, d2, 1), 1.0)
    mem = real[members]
    non = scaler.transform(ctx["test_dia"][CONT].to_numpy(float))
    score = -np.r_[nn_dist(s, mem)[:, 0], nn_dist(s, non)[:, 0]]
    label = np.r_[np.ones(len(mem)), np.zeros(len(non))]
    return {"dcr_median": float(np.median(d1)), "dcr_p5": float(np.quantile(d1, 0.05)), "rr_p5_threshold": rr_p5,
            "frac_below_rr_p5": float(np.mean(d1 < rr_p5)), "nndr_median": float(np.median(nndr)),
            "exact_match_rate": exact_match_rate(syn, ctx["train_dia"]), "mia_auc": float(roc_auc_score(label, score)),
            "n_members": int(len(mem)), "n_nonmembers": int(len(non))}


# ---------------------------------------------------------------- Track D: fidelity

def discriminator_auc(syn_std: np.ndarray, real_std: np.ndarray, seed: int, gen: int) -> float:
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from xgboost import XGBClassifier
    rng = np.random.default_rng(seed)
    r = real_std[rng.choice(len(real_std), size=len(syn_std), replace=False)]
    x, y = np.vstack([syn_std, r]), np.r_[np.ones(len(syn_std)), np.zeros(len(r))]
    clf = XGBClassifier(n_estimators=100, random_state=gen, eval_metric="logloss", n_jobs=1)
    return float(cross_val_score(clf, x, y, cv=StratifiedKFold(5, shuffle=True, random_state=gen), scoring="roc_auc").mean())


def clustering(syn_std: np.ndarray, real_std: np.ndarray, seed: int) -> dict:
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    x = np.vstack([real_std, syn_std])
    is_syn = np.r_[np.zeros(len(real_std)), np.ones(len(syn_std))]
    lab = KMeans(n_clusters=4, random_state=0, n_init=10).fit_predict(x)
    overall = is_syn.mean()
    shares = {f"cluster_{k}_syn_share": float(is_syn[lab == k].mean()) for k in range(4)}
    idx = np.random.default_rng(seed).choice(len(x), size=min(5000, len(x)), replace=False)
    return {"cluster_mix_dev": float(np.mean([abs(v - overall) for v in shares.values()])), "expected_syn_share": float(overall),
            **shares, "silhouette": float(silhouette_score(x[idx], lab[idx]))}


def fidelity_metrics(syn: pd.DataFrame, ctx: dict, scaler, gen: int) -> dict:
    real = ctx["train_dia"][CONT].reset_index(drop=True)
    s = syn[CONT].reset_index(drop=True).astype(float)
    q = eg_metrics(real, s)
    sd = real.std(ddof=0)
    out = {**{f"wasserstein_{c}": q[f"{c}_wasserstein"] for c in CONT}, **{f"js_{c}": q[f"{c}_js_distance"] for c in CONT},
           "wasserstein_std_mean": float(np.mean([q[f"{c}_wasserstein"] / sd[c] for c in CONT])),
           "js_mean": float(np.mean([q[f"{c}_js_distance"] for c in CONT])),
           "corr_diff_pearson": q["mean_abs_correlation_difference"],
           "corr_diff_spearman": float(np.abs(real.corr("spearman") - s.corr("spearman")).to_numpy().mean()),
           "mmd2": q["rbf_mmd_squared_standardized"], "unique_fraction": q["unique_fraction"]}
    rs, ss = scaler.transform(real.to_numpy(float)), scaler.transform(s.to_numpy(float))
    out["discriminator_auc"] = discriminator_auc(ss, rs, 20_000 + 100 * ctx["split"] + gen, gen)
    out.update(clustering(ss, rs, 30_000 + 100 * ctx["split"] + gen))
    return out


# ---------------------------------------------------------------- Track B: TSTR

def tstr_matrix(ctx: dict, synthetic: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """All real training non-diabetics + synthetic diabetics only (real training diabetics excluded)."""
    neg = ctx["x_train"][ctx["y_train"].to_numpy() == 0].reset_index(drop=True)
    evaluator.assert_same_feature_space(ctx["x_train"], synthetic)
    x = pd.concat([neg, synthetic[FEATURES]], ignore_index=True)
    y = pd.Series(np.r_[np.zeros(len(neg), int), np.ones(len(synthetic), int)])
    evaluator.validate_matrix(x, y)
    if int(y.sum()) != len(synthetic) or len(x) != len(neg) + len(synthetic):
        raise AssertionError("TSTR matrix does not contain exactly real negatives + synthetic positives")
    return x, y


def logistic_eval(x, y, x_test, y_test, method: str, seed: int) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, f1_score, precision_score,
                                 recall_score, roc_auc_score)
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, random_state=seed)).fit(x, y)
    p = model.predict_proba(x_test)[:, 1]
    yhat = (p >= 0.5).astype(int)
    return {"method": method, "accuracy": accuracy_score(y_test, yhat), "precision": precision_score(y_test, yhat, zero_division=0),
            "recall": recall_score(y_test, yhat, zero_division=0), "f1": f1_score(y_test, yhat, zero_division=0),
            "roc_auc": roc_auc_score(y_test, p), "pr_auc": average_precision_score(y_test, p), "brier_score": brier_score_loss(y_test, p),
            "train_rows": len(y), "train_positive": int(y.sum())}


def xgb_eval(x, y, ctx: dict, method: str) -> dict:
    row = evaluator.evaluate(x, y, ctx["x_test"], ctx["y_test"], method, ctx["split"])
    for k in ("calibration_fraction", "calibration_mean_prediction"):
        row.pop(k, None)
    return row
