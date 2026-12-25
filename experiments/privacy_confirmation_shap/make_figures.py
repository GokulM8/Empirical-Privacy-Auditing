#!/usr/bin/env python3
"""Figures for RESULTS.md (PNG, 200 dpi, palette validated for colour-vision deficiency). Refuses to overwrite.

  /opt/miniconda3/bin/python -I experiments/privacy_confirmation_shap/make_figures.py --dir experiments/privacy_confirmation_shap
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# categorical slots in fixed order, one per entity; checked with the dataviz validator for CVD separation
SLOTS = ["#0072B2", "#D55E00", "#009E73", "#E69F00", "#CC79A7", "#56B4E9"]  # Okabe–Ito (PROTOCOL.md §5)
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#1f1f1e", "#6b6a64", "#e4e3de"
SEQ = LinearSegmentedColormap.from_list("blue_seq", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
FEATS = ["HbA1c_level", "blood_glucose_level", "age", "bmi", "smoking_history"]
LABEL = {"HbA1c_level": "HbA1c", "blood_glucose_level": "Blood glucose", "age": "Age", "bmi": "BMI", "smoking_history": "Smoking history"}
NPZ_ORDER = ["HbA1c_level", "age", "blood_glucose_level", "bmi", "smoking_history"]  # pcs.SHAP_FEATURES column order
MODELS = ["original", "smote", "repaired_mps", "mps_jitter", "gaussian_copula", "ctrl_marginal"]
NAME = {"original": "Original (real only)", "smote": "SMOTE", "mps_jitter": "MPS-jitter", "repaired_mps": "Repaired MPS",
        "gaussian_copula": "Gaussian copula", "ctrl_marginal": "Independent marginals"}
FIGS = ("shap_mean_abs_grouped_bar.png", "shap_beeswarm_split42.png", "shap_dependence_hba1c_glucose_split42.png")


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def grouped_bar(shp, out):
    sub = shp[shp.split_seed.isin([42, 102, 256])]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True, facecolor=SURFACE)
    for ax, (kind, pre) in zip(axes, (("Augmentation (real + synthetic)", "+"), ("Train on synthetic, test on real", "tstr_"))):
        style(ax)
        x, w = np.arange(len(FEATS)), 0.8 / len(MODELS)
        for i, m in enumerate(MODELS):
            key = "original" if m == "original" else pre + m
            g = sub[sub.model.eq(key)].groupby("split_seed")[[f"mean_abs_shap_{f}" for f in FEATS]].mean()
            mean, sd = g.mean().to_numpy(), g.std(ddof=1).to_numpy()
            ax.bar(x + (i - (len(MODELS) - 1) / 2) * w, mean, w * 0.86, color=SLOTS[i], label=NAME[m], zorder=2)
            ax.errorbar(x + (i - (len(MODELS) - 1) / 2) * w, mean, sd, fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.5, zorder=3)
        ax.set_xticks(x, [LABEL[f] for f in FEATS], color=INK)
        ax.set_title(kind, fontsize=10, color=INK, loc="left")
    axes[0].set_ylabel("Mean |SHAP| (log-odds)", color=INK, fontsize=9)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8, labelcolor=INK, loc="lower center", ncol=len(MODELS), bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Global XGBoost attributions by training data (splits 42/102/256, generator seeds 11/22/33; bars = mean over splits, whiskers = SD)",
                 fontsize=9, color=MUTED, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def beeswarm(npz, out, n=4000):
    rng = np.random.default_rng(0)
    idx = rng.choice(len(npz["x_test_values"]), n, replace=False)
    xv = npz["x_test_values"][idx]
    keys = [("original", "Original (real only)"), ("+smote", "+ SMOTE"), ("+repaired_mps", "+ Repaired MPS")]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharex=True, sharey=True, facecolor=SURFACE)
    for ax, (k, title) in zip(axes, keys):
        style(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, lw=0.6)
        c = npz[k][idx]
        for row, f in enumerate(FEATS[::-1]):
            j = NPZ_ORDER.index(f)
            v, fv = c[:, j], xv[:, j]
            rank = (pd.Series(fv).rank(pct=True)).to_numpy()
            # density-scaled vertical jitter (beeswarm approximation)
            hist, edges = np.histogram(v, bins=60)
            dens = hist[np.clip(np.digitize(v, edges) - 1, 0, 59)] / hist.max()
            y = row + (rng.random(n) - 0.5) * 0.8 * np.sqrt(dens)
            ax.scatter(v, y, c=rank, cmap=SEQ, s=3, lw=0, rasterized=True)
        ax.axvline(0, color=MUTED, lw=0.6)
        ax.set_yticks(range(len(FEATS)), [LABEL[f] for f in FEATS[::-1]], color=INK)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("SHAP value (log-odds of diabetes)", color=INK, fontsize=8)
    sm = plt.cm.ScalarMappable(cmap=SEQ)
    cb = fig.colorbar(sm, ax=axes, fraction=0.015, pad=0.01)
    cb.set_label("Feature value (percentile within test set)", color=MUTED, fontsize=8)
    cb.ax.tick_params(colors=MUTED, labelsize=7)
    fig.suptitle(f"Per-row TreeSHAP on the test set, split 42, generator seed 11 (illustrative; {n} random test rows)", fontsize=9, color=MUTED, x=0.01, ha="left")
    fig.savefig(out, dpi=200, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def dependence(npz, out):
    keys = [("original", "Original (real only)"), ("+smote", "+ SMOTE"), ("+repaired_mps", "+ Repaired MPS")]
    colour = {k: SLOTS[MODELS.index(k.lstrip("+"))] for k, _ in keys}  # same colour per entity as the bar chart
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=SURFACE)
    rng = np.random.default_rng(1)
    for ax, f in zip(axes, ("HbA1c_level", "blood_glucose_level")):
        style(ax)
        j, xv = NPZ_ORDER.index(f), npz["x_test_values"][:, NPZ_ORDER.index(f)]
        span = np.ptp(xv)
        for i, (k, name) in enumerate(keys):
            v = npz[k][:, j]
            sel = rng.choice(len(v), 3000, replace=False)
            ax.scatter(xv[sel] + (rng.random(3000) - 0.5) * span * 0.012, v[sel], s=4, lw=0, alpha=0.25, color=colour[k], rasterized=True)
            med = pd.Series(v).groupby(xv).median()
            ax.plot(med.index, med.values, color=colour[k], lw=2, marker="o", ms=4, label=name,
                    markeredgecolor=SURFACE, markeredgewidth=1)
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.set_xlabel(LABEL[f] + (" (%)" if f == "HbA1c_level" else " (mg/dL)"), color=INK, fontsize=9)
        ax.set_ylabel(f"SHAP value of {LABEL[f]} (log-odds)", color=INK, fontsize=9)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper left")
    fig.suptitle("Dependence of attributions on HbA1c and glucose, split 42, generator seed 11 (illustrative)\nlines = median SHAP per observed value; points = 3,000 random test rows per model",
                 fontsize=9, color=MUTED, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, required=True)
    a = ap.parse_args()
    figdir = a.dir / "figures"
    if any((figdir / f).exists() for f in FIGS):
        raise FileExistsError("refusing to overwrite figures")
    figdir.mkdir(exist_ok=True)
    shp = pd.read_csv(a.dir / "per_run_shap.csv")
    npz = np.load(a.dir / "illustrative_shap_split42_gen11.npz")
    grouped_bar(shp, figdir / FIGS[0])
    beeswarm(npz, figdir / FIGS[1])
    dependence(npz, figdir / FIGS[2])
    print("wrote", [str(figdir / f) for f in FIGS])


if __name__ == "__main__":
    main()
