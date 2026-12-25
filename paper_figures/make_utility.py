#!/usr/bin/env python3
"""Figures B1-B3: utility at matched budget (augmentation) and train-on-synthetic, test-on-real (TSTR).

  OMP_NUM_THREADS=1 /opt/miniconda3/bin/python -I -B paper_figures/make_utility.py [B1 B2 B3]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

import style as S  # noqa: E402

AGG = f"{S.REC}/aggregate_results.csv"
UNIT = f"{S.REC}/unit_level_results.csv"
REC_PAIRED = f"{S.REC}/paired_tests.csv"
PFT_PAIRED = f"{S.PFT}/paired_tests.csv"
PFT_TSTR = f"{S.PFT}/per_run_tstr.csv"
RATIOS = (30, 40, 50)
# The corrected B/C MPS is the canonical D32 generator with grid-valued samples -> "MPS-QCBM (grid)"
B1_METHODS = (("mps", "mps_grid"), ("smote", "smote"), ("ctrl_uniform", "ctrl_uniform"), ("ctrl_marginal", "independent_marginal"))
EXPS = (("C_corrected", "Experiment C: 10 data splits", "split_seed"), ("B_corrected", "Experiment B: split 42, 5 generator seeds", "generator_seed"))


def spec(file, column, where, agg="first", **kw):
    return {"file": file, "column": column, "where": where, "agg": agg, **kw}


# ===================================================================== B1
def fig_B1():
    C = S.Checks("B1")
    unit = S.read_csv(UNIT)
    agg = S.read_csv(AGG)
    fig, axes = plt.subplots(1, 2, figsize=(S.DOUBLE_W, 3.1), sharey=False)
    spreads = []
    for ax, (exp, title, u) in zip(axes, EXPS):
        e = unit[unit.experiment.eq(exp)]
        base = e[e.method.eq("original")].f1
        bm, blo, bhi = S.ci95(base)
        ax.axhspan(blo, bhi, color="#000000", alpha=0.08, lw=0) if np.isfinite(blo) else None
        ax.axhline(bm, color=S.COLORS["real_only"], lw=1.0, label=f"{S.NAMES['real_only']}")
        C.add(f"{exp} original F1 mean", bm, spec(AGG, "f1_mean", {"experiment": exp, "method": "original"}), tol=1e-12)
        by_ratio = {r: [] for r in RATIOS}
        for j, (src, key) in enumerate(B1_METHODS):
            xs, ms, los, his = [], [], [], []
            for r in RATIOS:
                v = e[e.method.eq(f"{src}_m{r}")].f1
                m, lo, hi = S.ci95(v)
                a = agg[(agg.experiment == exp) & (agg.method == f"{src}_m{r}")].iloc[0]
                assert abs(m - a.f1_mean) < 1e-12 and abs(v.std(ddof=1) - a.f1_sd) < 1e-12 and len(v) == a.n_units
                xs.append(r + (j - 1.5) * 1.6)
                ms.append(m), los.append(lo), his.append(hi)
                by_ratio[r].append(m)
            ms, los, his = map(np.array, (ms, los, his))
            ax.errorbar(xs, ms, yerr=[ms - los, his - ms], fmt=S.marker(key) + "-", color=S.color(key), mec=S.EDGE, ms=5.5, capsize=2.5, lw=1.1,
                        label=S.name(key))
        spreads += [max(v) - min(v) for v in by_ratio.values()]
        ax.set_xticks(RATIOS, [f"{r}%" for r in RATIOS])
        ax.set_xlabel("Synthetic minority rows added (% of real minority)")
        ax.set_ylabel("Test F1 (higher = better; axis zoomed)")
        ax.set_title(f"{title}\nmean ± 95% CI (t, n = {len(base)})", loc="left", fontweight="normal")
        S.light_grid(ax, "y")
    S.panel_label(axes[0], "a")
    S.panel_label(axes[1], "b")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.1), fontsize=8, columnspacing=1.0)
    sd = float(agg[(agg.experiment == "C_corrected") & (agg.method == "original")].f1_sd.iloc[0])
    C.add("Experiment C split-to-split SD of F1 (no augmentation)", sd, spec(AGG, "f1_sd", {"experiment": "C_corrected", "method": "original"}), shown_as=f"{sd:.4f}")
    mx = max(spreads)
    fig.suptitle(f"Augmentation methods differ by at most {mx:.4f} F1 at any ratio, smaller than the\nsplit-to-split SD of {sd:.4f}",
                 x=0.02, ha="left", y=1.07, fontsize=9, fontweight="bold")
    fig.subplots_adjust(wspace=0.32)
    assert mx < sd
    paths = S.save(fig, "B1", "augmentation_f1")
    C.write()
    return paths, {"max_spread": mx, "sd": sd}


# ===================================================================== B2
B2_METRICS = (("accuracy", "Accuracy", True), ("precision", "Precision", True), ("recall", "Recall", True), ("f1", "F1", True),
              ("roc_auc", "ROC-AUC", True), ("pr_auc", "PR-AUC", True), ("brier_score", "Brier score", False))


def b2_table() -> pd.DataFrame:
    unit = S.read_csv(UNIT)
    rows = []
    for exp, _t, u in EXPS:
        e = unit[unit.experiment.eq(exp)]
        for r in RATIOS:
            a = e[e.method.eq(f"mps_m{r}")].set_index(u).sort_index()
            b = e[e.method.eq(f"smote_m{r}")].set_index(u).sort_index()
            assert list(a.index) == list(b.index)
            for metric, _lab, _hib in B2_METRICS:
                pc = S.paired_ci(a[metric].to_numpy(float) - b[metric].to_numpy(float))
                rows.append({"experiment": exp, "ratio": r, "metric": metric, **pc})
    t = pd.DataFrame(rows)
    t["p_holm_42"] = S.holm(t.p)
    return t


def fig_B2():
    C = S.Checks("B2")
    t = b2_table()
    assert len(t) == 42
    # match the committed paired tests where they cover a comparison (F1, MPS vs SMOTE)
    rp = S.read_csv(REC_PAIRED)
    covered = 0
    for _, row in t.iterrows():
        w = {"experiment": row.experiment, "treatment": f"mps_m{row.ratio}", "comparator": f"smote_m{row.ratio}", "metric": row.metric}
        hit = rp[(rp.experiment == w["experiment"]) & (rp.treatment == w["treatment"]) & (rp.comparator == w["comparator"]) & (rp.metric == w["metric"])]
        if len(hit):
            covered += 1
            for mine, col in (("mean", "mean_difference"), ("lo", "ci95_low"), ("hi", "ci95_high"), ("p", "p_t")):
                C.add(f"{row.experiment} r{row.ratio} {row.metric} {col}", row[mine], spec(REC_PAIRED, col, w), tol=1e-9)
    n_sig = int((t.p_holm_42 < 0.05).sum())
    assert n_sig == 0, f"{n_sig} Holm-significant MPS-vs-SMOTE cells (expected none)"
    fig, axes = plt.subplots(1, len(B2_METRICS), figsize=(S.DOUBLE_W, 3.3), sharey=True)
    labels = [f"{'C' if e == 'C_corrected' else 'B'} · {r}%" for e, _t, _u in EXPS for r in RATIOS]
    for ax, (metric, lab, hib) in zip(axes, B2_METRICS):
        sub = t[t.metric.eq(metric)]
        for i, (e, _t, _u) in enumerate(EXPS):
            for k, r in enumerate(RATIOS):
                row = sub[(sub.experiment == e) & (sub.ratio == r)].iloc[0]
                y = i * 3.6 + k
                sig = row.p_holm_42 < 0.05
                ax.errorbar(row["mean"], y, xerr=[[row["mean"] - row.lo], [row.hi - row["mean"]]], fmt="o" if e == "C_corrected" else "s",
                            color=S.color("mps_grid"), mec=S.EDGE, mfc=S.color("mps_grid") if not sig else S.INK, ms=4.5, capsize=2, lw=1)
        ax.axvline(0, color=S.INK, lw=0.7)
        lim = max(abs(sub.lo).max(), abs(sub.hi).max()) * 1.15
        ax.set_xlim(-lim, lim)
        ax.set_title(lab + ("" if hib else "\n(lower = better)"), fontsize=8, fontweight="normal")
        ax.tick_params(axis="x", labelsize=8, rotation=90)
        ax.xaxis.set_major_locator(plt.MaxNLocator(3, symmetric=True))
        S.light_grid(ax, "x")
    ys = [i * 3.6 + k for i in range(2) for k in range(3)]
    axes[0].set_yticks(ys, labels)
    axes[0].invert_yaxis()
    axes[0].set_ylabel("Experiment · ratio")
    fig.supxlabel("MPS-QCBM (grid) − SMOTE-NC, mean paired difference with 95% CI (metric units)", fontsize=8, y=-0.08)
    fig.suptitle(f"MPS-QCBM and SMOTE-NC are statistically equivalent on all {len(t)} utility comparisons "
                 f"({n_sig} Holm-significant)\nExperiment C: n = 10 splits (circles); Experiment B: n = 5 generator seeds (squares)",
                 x=0.02, ha="left", y=1.07, fontsize=9, fontweight="bold")
    fig.subplots_adjust(wspace=0.25)
    S.write_text(S.OUT / "derived_B2_paired_differences.csv", t.to_csv(index=False))
    paths = S.save(fig, "B2", "mps_vs_smote_equivalence")
    C.write()
    return paths, {"covered_by_paired_tests": covered, "n_holm_sig": n_sig, "min_p_holm_42": float(t.p_holm_42.min())}


# ===================================================================== B3
B3_GENS = ("mps_jitter", "mps_grid", "smote", "gaussian_copula", "ctrl_marginal", "ctrl_uniform")


def fig_B3():
    C = S.Checks("B3")
    df = S.read_csv(PFT_TSTR)
    sl = df.groupby(["split_seed", "generator", "classifier"], as_index=False)[["pr_auc", "roc_auc"]].mean()
    pp = S.read_csv(PFT_PAIRED)
    fig, axes = plt.subplots(2, 2, figsize=(S.DOUBLE_W, 5.0))
    ny = len(B3_GENS)
    for i, (metric, mlab) in enumerate((("pr_auc", "PR-AUC"), ("roc_auc", "ROC-AUC"))):
        for j, (clf, clab) in enumerate((("xgboost", "XGBoost"), ("logistic", "Logistic regression"))):
            ax = axes[i, j]
            tm, tlo, thi = S.ci95(sl[(sl.generator == "trtr_real") & (sl.classifier == clf)][metric])
            ax.axvspan(tlo, thi, color="#000000", alpha=0.10, lw=0, zorder=1)
            ax.axvline(tm, color=S.COLORS["real_only"], lw=1.0, zorder=4)
            ax.text(tm, -0.75, f"TRTR {tm:.4f}", va="bottom", ha="right", fontsize=8)
            C.add(f"TRTR {clf} {metric}", tm, spec(PFT_TSTR, metric, {"generator": "trtr_real", "classifier": clf}, "mean"), shown_as=f"{tm:.3f}")
            for k, g in enumerate(B3_GENS):
                m, lo, hi = S.ci95(sl[(sl.generator == g) & (sl.classifier == clf)][metric])
                key = S.canon(g)
                ax.barh(k, m, 0.7, color=S.color(key), edgecolor=S.EDGE, lw=0.6, hatch=S.HATCH[key], zorder=2)
                ax.errorbar(m, k, xerr=[[m - lo], [hi - m]], color=S.INK, capsize=2, lw=0.9, zorder=3)
                ax.text(0.02, k, f"{m:.4f}", ha="left", va="center", fontsize=8, zorder=5,
                        bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
                C.add(f"{clf} {metric} {g}", m, spec(PFT_TSTR, metric, {"generator": g, "classifier": clf}, "mean"), shown_as=f"{m:.4f}")
            fam = f"B_tstr_{clf}"
            r = pp[(pp.family == fam) & (pp.treatment == "mps_jitter") & (pp.comparator == "smote") & (pp.metric == metric)].iloc[0]
            C.add(f"{fam} {metric} jitter vs smote p_holm", r.p_holm, spec(PFT_PAIRED, "p_holm", {"family": fam, "treatment": "mps_jitter", "comparator": "smote", "metric": metric}))
            C.add(f"{fam} {metric} jitter vs smote statement", r.statement, spec(PFT_PAIRED, "statement", {"family": fam, "treatment": "mps_jitter", "comparator": "smote", "metric": metric}))
            ax.set_xlim(0, 1.0)
            ax.set_ylim(ny - 0.5, -1.3)
            ax.set_yticks(range(ny), [S.name(g) for g in B3_GENS] if j == 0 else [])
            ax.set_xlabel(f"TSTR {mlab} (axis from 0; higher = more useful)")
            stmt = r.statement.replace("SMOTE", "SMOTE-NC").replace("MPS", "MPS-QCBM (jitter)")
            ax.set_title(f"{clab}\n{stmt}\nHolm p = {S.fmt_p(r.p_holm)}", loc="left", fontweight="normal")
            S.light_grid(ax, "x")
            S.panel_label(ax, "abcd"[2 * i + j], x=-0.02 if j else -0.52, y=1.25)
    best = sl[(sl.classifier == "xgboost") & sl.generator.isin(B3_GENS)].groupby("generator").pr_auc.mean()
    assert best.idxmax() == "gaussian_copula"
    fig.suptitle(f"No generator's synthetic data matches real training data; the Gaussian copula comes closest\n"
                 f"(XGBoost PR-AUC {best.max():.3f}). Mean over 10 splits ± 95% CI (t); line and band = real-data (TRTR) reference",
                 x=0.02, ha="left", y=1.04, fontsize=9, fontweight="bold")
    fig.subplots_adjust(hspace=0.75, wspace=0.12)
    paths = S.save(fig, "B3", "tstr")
    C.write()
    return paths, {}


FIGS = {"B1": fig_B1, "B2": fig_B2, "B3": fig_B3}

if __name__ == "__main__":
    for k in (sys.argv[1:] or list(FIGS)):
        paths, info = FIGS[k]()
        print(k, info)
