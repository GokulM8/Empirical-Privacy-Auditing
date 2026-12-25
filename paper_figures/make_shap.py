#!/usr/bin/env python3
"""Figures E1-E3: SHAP attributions of the downstream XGBoost classifier (appendix).

  OMP_NUM_THREADS=1 /opt/miniconda3/bin/python -I -B paper_figures/make_shap.py [E1 E2 E3]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import style as S  # noqa: E402

SHAP = f"{S.PCS}/per_run_shap.csv"
PAIRED = f"{S.PCS}/paired_tests.csv"
NPZ = f"{S.PCS}/illustrative_shap_split42_gen11.npz"
FEATS = ["HbA1c_level", "blood_glucose_level", "age", "bmi", "smoking_history"]
NPZ_ORDER = ["HbA1c_level", "age", "blood_glucose_level", "bmi", "smoking_history"]  # pcs.SHAP_FEATURES
SHORT = {"HbA1c_level": "HbA1c", "blood_glucose_level": "Glucose", "age": "Age", "bmi": "BMI", "smoking_history": "Smoking"}
AUG_MODELS = ("original", "+smote", "+repaired_mps", "+mps_jitter", "+gaussian_copula", "+ctrl_marginal")


def split_level(kind_models, cols) -> pd.DataFrame:
    df = S.read_csv(SHAP)
    df = df[df.model.isin(kind_models)]
    return df.groupby(["split_seed", "model"], as_index=False)[cols].mean()


def mcolor(m):
    return S.COLORS["real_only"] if m == "original" else S.color(m)


def mname(m):
    return S.NAMES["real_only"].replace(" (no augmentation)", "") if m == "original" else S.name(m)


def fig_E1():
    C = S.Checks("E1")
    cols = [f"mean_abs_shap_{f}" for f in FEATS]
    sl = split_level(AUG_MODELS, cols)
    fig, ax = plt.subplots(figsize=(S.DOUBLE_W, 3.0))
    w = 0.13
    ns = {}
    for j, m in enumerate(AUG_MODELS):
        sub = sl[sl.model.eq(m)]
        ns[m] = len(sub)
        for i, f in enumerate(FEATS):
            mm, lo, hi = S.ci95(sub[f"mean_abs_shap_{f}"])
            x = i + (j - 2.5) * w
            key = "real_only" if m == "original" else S.canon(m)
            ax.bar(x, mm, w * 0.92, color=mcolor(m), edgecolor=S.EDGE, lw=0.5, hatch=S.HATCH.get(key, ""), zorder=2, label=f"{mname(m)} (n = {len(sub)})" if i == 0 else None)
            ax.errorbar(x, mm, yerr=[[mm - lo], [hi - mm]], color=S.INK if m != "original" else S.MUTED, capsize=1.5, lw=0.8, zorder=3)
            C.add(f"mean |SHAP| {f} {m} (split-level mean)", mm, {"file": SHAP, "column": f"mean_abs_shap_{f}", "where": {"model": m}, "agg": "mean", "groupby_mean": ["split_seed"]}, tol=1e-12)
    ax.set_xticks(range(len(FEATS)), [S.FEATURE_LABEL[f] for f in FEATS])
    ax.set_ylabel("Mean |SHAP| (log-odds; axis from 0)")
    ax.set_ylim(0, None)
    S.light_grid(ax, "y")
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    sub = sl[sl.model.isin(AUG_MODELS)]
    rank = {m: tuple(np.argsort(-sub[sub.model == m][cols].mean().to_numpy())) for m in AUG_MODELS}
    same = len(set(rank.values())) == 1
    ax.set_title(("Feature-importance ranking is identical for the real-only model and every augmented model\n" if same else
                  "Feature-importance ranking differs between models\n") +
                 "Mean over splits ± 95% CI (t); n = splits (repaired MPS-QCBM exists for 3 splits only)", loc="left")
    paths = S.save(fig, "E1", "shap_global_importance")
    C.write()
    return paths, {"same_ranking": same, "n": ns}


def fig_E2():
    C = S.Checks("E2")
    col = "attribution_distance_vs_original"
    fig, axes = plt.subplots(1, 2, figsize=(S.DOUBLE_W, 3.1), sharey=False)
    for ax, (kind, models, letter) in zip(axes, (("augmentation", ("+smote", "+mps_jitter", "+repaired_mps", "+gaussian_copula", "+ctrl_marginal"), "a"),
                                                 ("tstr", ("tstr_smote", "tstr_mps_jitter", "tstr_repaired_mps", "tstr_gaussian_copula", "tstr_ctrl_marginal"), "b"))):
        sl = split_level(models, [col])
        xmax = sl[col].max() * 1.45
        ax.set_xlim(0, xmax)
        for i, m in enumerate(models):
            v = sl[sl.model.eq(m)][col]
            mm, lo, hi = S.ci95(v)
            ax.errorbar(mm, i, xerr=[[mm - lo], [hi - mm]], fmt=S.marker(m), color=S.color(m), mec=S.EDGE, ms=6, capsize=2.5, lw=1.1)
            ax.text((hi if np.isfinite(hi) else mm) + 0.03 * xmax, i, f"{mm:.3f} (n = {len(v)})", fontsize=8, va="center")
            C.add(f"{kind} δ {m}", mm, {"file": SHAP, "column": col, "where": {"model": m}, "agg": "mean", "groupby_mean": ["split_seed"]})
        ax.set_yticks(range(len(models)), [S.name(m) for m in models])
        ax.invert_yaxis()
        ax.set_xlabel("Attribution shift δ from the real-only model\n(Σ over features of mean |ΔSHAP|; lower = closer)")
        S.light_grid(ax, "x")
        r = S.read_csv(PAIRED)
        r = r[(r.family == "S") & (r.treatment == ("+mps_jitter" if kind == "augmentation" else "tstr_mps_jitter")) & (r.metric == f"{col} ({kind})")].iloc[0]
        w = {"family": "S", "treatment": r.treatment, "metric": r.metric}
        for c in ("mean_treatment", "mean_comparator", "p_holm", "statement"):
            C.add(f"{kind} jitter vs smote {c}", getattr(r, c), {"file": PAIRED, "column": c, "where": w})
        stmt = r.statement.replace("SMOTE", "SMOTE-NC").replace("MPS", "MPS-QCBM (jitter)")
        ax.set_title(f"{'Augmentation (real + synthetic)' if kind == 'augmentation' else 'TSTR (synthetic diabetics only)'}\n"
                     f"jitter {r.mean_treatment:.3f} vs SMOTE-NC {r.mean_comparator:.3f} (n = 10 splits):\n{stmt.replace(' MPS-QCBM (jitter)', '')}, Holm p = {S.fmt_p(r.p_holm)}",
                     loc="left", fontweight="normal")
    fig.suptitle("SMOTE-NC shifts the classifier's attributions less than MPS-QCBM (jitter);\nthe repaired MPS-QCBM (3 splits) is statistically equivalent to SMOTE-NC. "
                 "Mean over splits ± 95% CI (t)", x=0.02, ha="left", y=1.16, fontsize=9, fontweight="bold")
    rr = S.read_csv(PAIRED)
    rep = rr[(rr.family == "S") & (rr.treatment.isin(["+repaired_mps", "tstr_repaired_mps"])) & rr.metric.str.startswith(col)]
    assert rep.statement.str.startswith("statistically equivalent").all()
    fig.subplots_adjust(wspace=0.85)
    for ax, letter in zip(axes, "ab"):
        S.panel_label_at_title(fig, ax, letter)
    paths = S.save(fig, "E2", "shap_attribution_shift")
    C.write()
    return paths, {}


def fig_E3():
    C = S.Checks("E3")
    z = np.load(S.REPO / NPZ, allow_pickle=True)
    xv = z["x_test_values"]
    models = ("original", "+smote", "+repaired_mps")
    from matplotlib.colors import LinearSegmentedColormap
    seq = LinearSegmentedColormap.from_list("purple_seq", ["#e9e4f2", "#a08cc8", "#5b3a96", "#2a1252"])
    fig = plt.figure(figsize=(S.DOUBLE_W, 6.0))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1], hspace=0.55, wspace=0.12)
    rng = np.random.default_rng(0)
    order = [NPZ_ORDER.index(f) for f in FEATS]
    shared = None
    sc = None
    for k, m in enumerate(models):
        sv = z[m]
        ax = fig.add_subplot(gs[0, k], sharex=shared)
        shared = shared or ax
        for row, j in enumerate(order):
            vals = xv[:, j]
            ranks = (pd.Series(vals).rank(pct=True)).to_numpy()
            y = row + rng.uniform(-0.32, 0.32, len(vals))
            sc = ax.scatter(sv[:, j], y, c=ranks, cmap=seq, s=1.2, lw=0, rasterized=True, vmin=0, vmax=1)
        ax.axvline(0, color=S.INK, lw=0.6)
        ax.set_yticks(range(len(FEATS)), [SHORT[f] for f in FEATS] if k == 0 else [])
        ax.invert_yaxis()
        ax.set_title(f"{mname(m)}", loc="left", fontweight="normal")
        ax.set_xlabel("SHAP value (log-odds)")
        S.light_grid(ax, "x")
        if k == 0:
            S.panel_label(ax, "a", x=-0.2)
    cb = fig.colorbar(sc, ax=fig.axes, fraction=0.015, pad=0.01, location="right", shrink=0.45, anchor=(0, 1))
    cb.set_label("Feature value\n(percentile rank)", fontsize=8)
    # dependence plots
    sub = gs[1, :].subgridspec(1, 3, wspace=0.45)
    for k, f in enumerate(("HbA1c_level", "blood_glucose_level")):
        ax = fig.add_subplot(sub[0, k])
        j = NPZ_ORDER.index(f)
        for m in models:
            ax.scatter(xv[:, j] + rng.uniform(-0.02, 0.02, len(xv)) * np.ptp(xv[:, j]) * 0.1, z[m][:, j], s=1.5, lw=0, alpha=0.35,
                       color=mcolor(m), rasterized=True, label=mname(m))
        ax.axhline(0, color=S.INK, lw=0.6)
        ax.set_xlabel(S.FEATURE_LABEL[f])
        ax.set_ylabel(f"SHAP value for {SHORT[f]}\n(log-odds)")
        S.light_grid(ax, "both")
        if k == 0:
            S.panel_label(ax, "b", x=-0.2)
            hl = ax.get_legend_handles_labels()
    lax = fig.add_subplot(sub[0, 2])
    lax.set_axis_off()
    leg = lax.legend(*hl, loc="center left", fontsize=8, markerscale=6, title="Model (dependence plots)", title_fontsize=8)
    for h in leg.legend_handles:
        h.set_alpha(1)
    n = len(xv)
    C.add("test rows", n, {"npz": NPZ, "key": "x_test_values"})
    fig.suptitle(f"Per-record SHAP values on all {n:,} test patients: real-only, SMOTE-NC-augmented and MPS-QCBM (repaired)-augmented models\n"
                 "Illustrative, split 42, generator seed 11 (all test rows; small horizontal jitter in (b))", x=0.02, ha="left", y=1.0, fontsize=9, fontweight="bold")
    paths = S.save(fig, "E3", "shap_beeswarm_dependence_split42")
    C.write()
    return paths, {"n_test": n}


FIGS = {"E1": fig_E1, "E2": fig_E2, "E3": fig_E3}

if __name__ == "__main__":
    for k in (sys.argv[1:] or list(FIGS)):
        paths, info = FIGS[k]()
        print(k, info)
