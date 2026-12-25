#!/usr/bin/env python3
"""Figures A1-A7: empirical privacy audit. Reads committed results only (plus rule-2 regenerated per-record values).

  OMP_NUM_THREADS=1 /opt/miniconda3/bin/python -I -B paper_figures/make_privacy.py [A1 A2 ...]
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

PER_SPLIT = f"{S.PC10}/per_split_privacy.csv"
PER_RUN = f"{S.PC10}/per_run_privacy.csv"
PAIRED = f"{S.PC10}/paired_tests.csv"
PFT_PRIV = f"{S.PFT}/per_run_privacy.csv"
PFT_PAIRED = f"{S.PFT}/paired_tests.csv"
PFT_TSTR = f"{S.PFT}/per_run_tstr.csv"


def paired_row(file: str, where: dict) -> tuple[pd.Series, dict]:
    df = S.read_csv(file)
    for k, v in where.items():
        df = df[df[k] == v]
    if len(df) != 1:
        raise AssertionError(f"{file} {where}: {len(df)} rows")
    return df.iloc[0], where


def spec(file, column, where, agg="first", **kw):
    return {"file": file, "column": column, "where": where, "agg": agg, **kw}


# ===================================================================== A1
def fig_A1():
    C = S.Checks("A1")
    ps = S.read_csv(PER_SPLIT)
    row, w = paired_row(PAIRED, {"family": "primary", "metric": "model_attack_auc", "treatment": "repaired_mps", "comparator": "smote"})
    splits = list(S.SPLITS)
    mps = ps[ps.method.eq("repaired_mps")].set_index("split_seed").loc[splits, "attack_auc"]
    smo = ps[ps.method.eq("smote")].set_index("split_seed").loc[splits, "attack_auc"]
    n_lower = int((mps < smo).sum())
    n = len(splits)
    # the per-split differences must reproduce the committed paired test exactly
    d = (mps - smo).to_numpy()
    assert abs(d.mean() - row.mean_difference) < 1e-12, "per-split differences do not reproduce paired_tests.csv"
    assert n_lower == int(row.n_units - row.positive_differences)
    perm_rows = ps[ps.method.isin(["repaired_mps", "smote"])]
    perm_mean = float(perm_rows.perm_auc.mean())
    hold_mean = float(ps[ps.method.eq("holdout_reference")].attack_auc.mean())

    fig, ax = plt.subplots(figsize=(S.SINGLE_W, 4.4))
    ypos = np.arange(n)[::-1]
    for y, s in zip(ypos, splits):
        new = s not in S.ORIGINAL_SPLITS
        ax.plot([mps[s], smo[s]], [y, y], color="#b9b8b2", lw=1.0, zorder=1)
        for key, val in (("repaired_mps", mps[s]), ("smote", smo[s])):
            fc = "white" if new else S.color(key)
            ax.scatter(val, y, s=34, marker=S.marker(key), facecolor=fc, edgecolor=S.color(key), linewidth=1.2, zorder=3)
    ax.axvline(0.5, color=S.COLORS["chance"], lw=0.7, ls="-", zorder=0)
    ax.axvline(perm_mean, color=S.COLORS["chance"], lw=1.0, ls=":", zorder=0)
    ax.axvline(hold_mean, color=S.COLORS["holdout_reference"], lw=1.0, ls="--", zorder=0)
    ax.set_yticks(ypos, [str(s) for s in splits])
    ax.set_ylabel("Data split (seed)")
    ax.set_xlabel("Model-based attack AUC (0.5 = chance;\nlower = less disclosure; axis zoomed)")
    S.light_grid(ax, "x")
    # bracket for the 7 splits not used in the earlier 3-split study
    new_y = [y for y, s in zip(ypos, splits) if s not in S.ORIGINAL_SPLITS]
    xb = max(smo.max(), mps.max()) + 0.006
    ax.plot([xb, xb + 0.002, xb + 0.002, xb], [max(new_y) + 0.3, max(new_y) + 0.3, min(new_y) - 0.3, min(new_y) - 0.3], color=S.MUTED, lw=0.8, clip_on=False)
    ax.text(xb + 0.004, np.mean(new_y), "new splits\n(hollow)", fontsize=8, color=S.MUTED, va="center", ha="left")
    lo, hi = min(mps.min(), perm_mean, hold_mean, 0.5) - 0.01, xb + 0.024
    ax.set_xlim(lo, hi)
    ax.set_ylim(-0.7, n - 0.3 + 1.6)
    # annotation: every value read from paired_tests.csv
    C.add("mean difference (MPS - SMOTE)", row.mean_difference, spec(PAIRED, "mean_difference", w), shown_as=S.fmt_signed(row.mean_difference))
    C.add("95% CI low", row.ci95_low, spec(PAIRED, "ci95_low", w), shown_as=S.fmt(row.ci95_low))
    C.add("95% CI high", row.ci95_high, spec(PAIRED, "ci95_high", w), shown_as=S.fmt(row.ci95_high))
    C.add("p (paired t, = Holm p for the single primary)", row.p_t, spec(PAIRED, "p_t", w), shown_as=f"{row.p_t:.1e}")
    C.add("p_holm", row.p_holm, spec(PAIRED, "p_holm", w))
    C.add("splits with lower attack AUC for MPS", n_lower, {"diff": [spec(PAIRED, "n_units", w), spec(PAIRED, "positive_differences", w)]}, shown_as=f"{n_lower}/{n}")
    C.add("n splits", n, spec(PAIRED, "n_units", w))
    C.add("permuted-label mean AUC (MPS+SMOTE runs)", perm_mean, spec(PER_SPLIT, "perm_auc", {"method": ["repaired_mps", "smote"]}, "mean"))
    C.add("holdout reference mean attack AUC", hold_mean, spec(PER_SPLIT, "attack_auc", {"method": "holdout_reference"}, "mean"))
    txt = (f"Δ(MPS − SMOTE) = {S.fmt_signed(row.mean_difference)}\n"
           f"95% CI [{S.fmt(row.ci95_low)}, {S.fmt(row.ci95_high)}]\n"
           f"p = {S.fmt_p(row.p_t)}, {n_lower}/{n} splits")
    ax.text(0.98, 0.985, txt, transform=ax.transAxes, ha="right", va="top", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=S.GRID, lw=0.6))
    handles = [Line2D([], [], marker=S.marker(k), ls="", mfc=S.color(k), mec=S.color(k), ms=6, label=S.name(k)) for k in ("repaired_mps", "smote")]
    handles += [Line2D([], [], color=S.COLORS["holdout_reference"], ls="--", lw=1, label=f"{S.NAMES['holdout_reference']}, mean"),
                Line2D([], [], color=S.COLORS["chance"], ls=":", lw=1, label=f"{S.NAMES['chance']}, mean"),
                Line2D([], [], color=S.COLORS["chance"], ls="-", lw=0.7, label="AUC = 0.5")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(-0.22, -0.2), ncol=2, fontsize=8, handlelength=1.6,
              columnspacing=0.8, labelspacing=0.25)
    word = "all" if n_lower == n else f"{n_lower} of"
    ax.set_title(f"Membership attack does worse against\nMPS-QCBM in {word} {n} splits", loc="left")
    paths = S.save(fig, "A1", "primary_attack_auc_paired")
    C.write()
    return paths


# ===================================================================== A2
A2_ENDPOINTS = [  # (metric in paired_tests, display, lower_is_better)
    ("model_attack_auc", "Model-based attack AUC (primary)", True),
    ("attack_tpr_at_1pct_fpr", "Attack TPR at 1% FPR", True),
    ("mia_auc", "Distance-attack AUC", True),
    ("worst_case_auc", "Worst-case attack AUC", True),
    ("dcr_median", "Median DCR (SD units)", False),
    ("frac_below_rr_p5", "Near-copy rate (DCR < $\\tau_5$)", True),
    ("exact_match_rate", "Exact-copy rate", True),
]


def fig_A2():
    C = S.Checks("A2")
    pt = S.read_csv(PAIRED)
    pt = pt[pt.family.isin(["primary", "secondary"])]
    n_rows = len(A2_ENDPOINTS)
    fig, axes = plt.subplots(n_rows, 1, figsize=(S.DOUBLE_W, 0.62 * n_rows + 0.9), sharex=False)
    n_fav = 0
    for i, (ax, (metric, label, lower_better)) in enumerate(zip(axes, A2_ENDPOINTS)):
        w = {"family": "primary" if metric == "model_attack_auc" else "secondary", "metric": metric,
             "treatment": "repaired_mps", "comparator": "smote"}
        r = pt[(pt.family == w["family"]) & (pt.metric == metric)].iloc[0]
        sign = -1.0 if lower_better else 1.0  # sign-align: right of zero = favours MPS-QCBM
        m, lo, hi = sign * r.mean_difference, sign * (r.ci95_high if lower_better else r.ci95_low), sign * (r.ci95_low if lower_better else r.ci95_high)
        ax.errorbar(m, 0, xerr=[[m - lo], [hi - m]], fmt=S.marker("repaired_mps"), color=S.color("repaired_mps"), ms=6, capsize=3, lw=1.4, zorder=3)
        ax.axvline(0, color=S.INK, lw=0.8)
        span = max(hi, 0) * 1.12
        ax.set_xlim(-0.06 * span, span)
        ax.set_ylim(-0.6, 0.6)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        S.light_grid(ax, "x")
        ax.tick_params(axis="x", labelsize=8, pad=1)
        word = "MPS-QCBM outperformed" if (r.p_holm < 0.05 and m > 0) else ("SMOTE-NC outperformed" if r.p_holm < 0.05 else "statistically equivalent")
        n_fav += int(r.p_holm < 0.05 and m > 0)
        ax.text(-0.02, 0.5, f"{label}\nMPS {S.fmt(r.mean_treatment, 4)} vs SMOTE {S.fmt(r.mean_comparator, 4)}", transform=ax.transAxes,
                ha="right", va="center", fontsize=8)
        ax.text(1.02, 0.5, f"Holm p = {S.fmt_p(r.p_holm)}\n{word}", transform=ax.transAxes, ha="left", va="center", fontsize=8)
        unit = "SD" if metric == "dcr_median" else ("AUC" if "auc" in metric else "rate")
        ax.set_xlabel(f"{'SMOTE − MPS' if lower_better else 'MPS − SMOTE'} ({unit}; right = favours MPS-QCBM)", fontsize=8, labelpad=1)
        for col, v in (("mean_difference", r.mean_difference), ("ci95_low", r.ci95_low), ("ci95_high", r.ci95_high), ("p_holm", r.p_holm),
                       ("mean_treatment", r.mean_treatment), ("mean_comparator", r.mean_comparator)):
            C.add(f"{metric} {col}", v, spec(PAIRED, col, w))
    fig.subplots_adjust(hspace=1.25, left=0.36, right=0.8, top=0.9, bottom=0.08)
    # Panel letters live in their own left gutter (figure coords) so they never overlap the endpoint text.
    for i, ax in enumerate(axes):
        pos = ax.get_position()
        fig.text(0.0, pos.y0 + 0.5 * pos.height, f"({'abcdefg'[i]})", fontsize=9, fontweight="bold", ha="left", va="center")
    fig.suptitle(f"All {n_rows} privacy endpoints favour MPS-QCBM (repaired) over SMOTE-NC ({n_fav}/{n_rows} Holm p < 0.05)\n"
                 "Mean paired difference over 10 splits with 95% CI; each endpoint on its own axis", x=0.02, ha="left", fontsize=9, fontweight="bold")
    assert n_fav == n_rows, "title claims every endpoint favours MPS; not supported by file"
    paths = S.save(fig, "A2", "privacy_endpoints_forest")
    C.write()
    return paths


# ===================================================================== regenerated per-record data
def load_regen(split: int) -> dict:
    p = S.REGEN / f"privacy_per_record_split{split}.npz"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run paper_figures/regenerate_privacy.py first")
    return dict(np.load(p))


def step_tpr_at(fpr, tpr, grid):
    """max TPR over ROC points with FPR <= x (the definition pcs.tpr_at_fpr uses at x = 1%)."""
    idx = np.searchsorted(fpr, grid, side="right") - 1
    cummax = np.maximum.accumulate(tpr)
    return cummax[idx]


A3_METHODS = ("repaired_mps", "smote", "gaussian_copula", "holdout_reference")
PERM_METHODS = ("holdout_reference", "repaired_mps", "smote", "gaussian_copula", "independent_marginal")


def fig_A3():
    from sklearn.metrics import roc_curve
    C = S.Checks("A3")
    grid = np.unique(np.r_[np.logspace(-3, 0, 600), np.linspace(0, 1, 401), 0.01])
    curves = {m: [] for m in (*A3_METHODS, "chance")}
    at1 = {m: [] for m in curves}
    for split in S.SPLITS:
        z = load_regen(split)
        for seed in (11, 22, 33):
            for m in A3_METHODS:
                fpr, tpr, _ = roc_curve(z[f"{seed}/{m}/y"], z[f"{seed}/{m}/oof"])
                curves[m].append(step_tpr_at(fpr, tpr, grid))
            for m in PERM_METHODS:
                fpr, tpr, _ = roc_curve(z[f"{seed}/{m}/y_perm"], z[f"{seed}/{m}/oof_perm"])
                curves["chance"].append(step_tpr_at(fpr, tpr, grid))
    i1 = int(np.where(grid == 0.01)[0][0])
    mean_curve = {m: np.mean(v, axis=0) for m, v in curves.items()}
    # the averaged curve at FPR = 1% equals the mean of the per-run TPR@1%FPR saved in the results
    ps = S.read_csv(PER_SPLIT)
    leg_vals = {}
    for m in A3_METHODS:
        saved = float(ps[ps.method.eq(m)].attack_tpr_at_1pct_fpr.mean())
        assert abs(mean_curve[m][i1] - saved) < 1e-9, (m, mean_curve[m][i1], saved)
        leg_vals[m] = saved
    for m, col in (("repaired_mps", "mean_treatment"), ("smote", "mean_comparator")):
        w = {"family": "secondary", "metric": "attack_tpr_at_1pct_fpr"}
        C.add(f"TPR@1%FPR {m} (legend)", leg_vals[m], spec(PAIRED, col, w), shown_as=f"{100 * leg_vals[m]:.2f}%")
    for m in ("gaussian_copula", "holdout_reference"):
        C.add(f"TPR@1%FPR {m} (legend)", leg_vals[m], spec(PER_SPLIT, "attack_tpr_at_1pct_fpr", {"method": m}, "mean"), shown_as=f"{100 * leg_vals[m]:.2f}%")
    perm_saved = float(S.read_csv(PER_RUN).query("method in @PERM_METHODS", local_dict={"PERM_METHODS": list(PERM_METHODS)}).perm_tpr_at_1pct_fpr.mean())
    assert abs(mean_curve["chance"][i1] - perm_saved) < 1e-9
    C.add("TPR@1%FPR permuted (legend)", perm_saved, spec(PER_RUN, "perm_tpr_at_1pct_fpr", {"method": list(PERM_METHODS)}, "mean"), shown_as=f"{100 * perm_saved:.2f}%")
    leg_vals["chance"] = perm_saved

    fig, axes = plt.subplots(1, 2, figsize=(S.DOUBLE_W, 3.3))
    styles = {"repaired_mps": "-", "smote": "-", "gaussian_copula": "-.", "holdout_reference": "--", "chance": ":"}
    order = ("smote", "repaired_mps", "gaussian_copula", "holdout_reference", "chance")
    for ax, logx in zip(axes, (False, True)):
        for m in order:
            col = S.COLORS["chance"] if m == "chance" else S.color(m)
            lab = f"{S.name(m)} — TPR@1%FPR {100 * leg_vals[m]:.2f}%"
            ax.plot(grid, mean_curve[m], color=col, ls=styles[m], lw=1.4 if m in ("repaired_mps", "smote") else 1.1, label=lab, zorder=3)
        ax.plot([1e-3, 1], [1e-3, 1], color=S.MUTED, lw=0.6, ls="-", zorder=1, label="Diagonal (no information)")
        ax.set_ylabel("True-positive rate (members detected)")
        if logx:
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(1e-3, 1)
            ax.set_ylim(1e-3, 1)
            ax.axvline(0.01, color=S.INK, lw=0.7, ls="-", zorder=0)
            ax.text(0.0105, 1.3e-3, "FPR = 1%", fontsize=8, rotation=90, va="bottom", ha="left")
            ax.set_xlabel("False-positive rate (log scale)")
            ax.set_ylabel("True-positive rate (log scale)")
        else:
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_aspect("equal")
            ax.set_xlabel("False-positive rate")
        S.light_grid(ax, "both")
    S.panel_label(axes[0], "a")
    S.panel_label(axes[1], "b")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8, columnspacing=1.2)
    r = paired_row(PAIRED, {"family": "secondary", "metric": "attack_tpr_at_1pct_fpr"})[0]
    ratio = r.mean_comparator / r.mean_treatment
    fig.suptitle(f"At 1% false positives the attack finds {ratio:.1f}× more members from SMOTE-NC than from MPS-QCBM (repaired)\n"
                 "ROC averaged vertically over 10 splits × 3 generator seeds; lower curve = less disclosure",
                 x=0.02, ha="left", y=1.04, fontsize=9, fontweight="bold")
    C.add("ratio SMOTE/MPS TPR@1%FPR (title)", ratio,
          {"ratio": [spec(PAIRED, "mean_comparator", {"family": "secondary", "metric": "attack_tpr_at_1pct_fpr"}),
                     spec(PAIRED, "mean_treatment", {"family": "secondary", "metric": "attack_tpr_at_1pct_fpr"})]}, shown_as=f"{ratio:.1f}×")
    paths = S.save(fig, "A3", "attack_roc")
    C.write()
    return paths


# ===================================================================== A4
A4_METHODS = ("repaired_mps", "mps_jitter", "mps_grid", "smote", "gaussian_copula", "independent_marginal")
SRC_NAME = {"mps_grid": "canonical_mps_grid"}


def fig_A4():
    C = S.Checks("A4")
    z = load_regen(42)
    seed = 11
    pr = S.read_csv(PER_RUN)
    tau = float(pr[(pr.split_seed == 42) & (pr.seed == seed)].rr_p5_threshold.unique()[0])
    C.add("τ5 near-copy threshold, split 42", tau, spec(PER_RUN, "rr_p5_threshold", {"split_seed": 42, "seed": seed, "method": "smote"}), shown_as=f"{tau:.3f}")
    fig, (a, b) = plt.subplots(1, 2, figsize=(S.DOUBLE_W, 3.2), gridspec_kw={"width_ratios": [1.25, 1]})
    for m in (*A4_METHODS, "holdout_reference"):
        d = np.sort(z[f"{seed}/{SRC_NAME.get(m, m)}/dcr"])
        saved = float(pr[(pr.split_seed == 42) & (pr.seed == seed) & (pr.method == SRC_NAME.get(m, m))].dcr_median.iloc[0])
        assert abs(np.median(d) - saved) < 1e-9
        ecdf = np.arange(1, len(d) + 1) / len(d)
        ls = "--" if m == "holdout_reference" else "-"
        a.step(d, ecdf, where="post", color=S.color(m), ls=ls, lw=1.6 if m in ("repaired_mps", "smote", "holdout_reference") else 1.0,
               label=S.name(m), zorder=3 if m in ("repaired_mps", "smote") else 2)
    a.axvline(tau, color=S.INK, lw=0.7, ls=":")
    a.text(tau * 1.08, 0.5, f"near-copy threshold $\\tau_5$ = {tau:.3f}", fontsize=8, ha="left", va="center", rotation=90)
    a.set_xscale("symlog", linthresh=0.01, linscale=0.4)
    a.set_xlim(0, None)
    a.set_ylim(0, 1)
    a.set_xlabel("DCR to nearest training record (SD units, symlog;\nlarger = farther from real patients)")
    a.set_ylabel("Cumulative fraction of synthetic records")
    a.set_title("Illustrative, split 42 (generator seed 11)", loc="left", fontweight="normal")
    S.light_grid(a, "both")
    a.legend(loc="upper left", bbox_to_anchor=(-0.05, -0.27), ncol=2, fontsize=8, handlelength=1.6, columnspacing=0.8)
    # (b): split-level medians across all 10 splits
    ps = S.read_csv(PER_SPLIT)
    methods10 = [m for m in A4_METHODS if (ps.method == SRC_NAME.get(m, m)).sum() == 10]
    hold = ps[ps.method.eq("holdout_reference")].dcr_median
    hm, hlo, hhi = S.ci95(hold)
    b.axvspan(hlo, hhi, color="#000000", alpha=0.12, lw=0, zorder=0)
    b.axvline(hm, color="#000000", ls="--", lw=1.0, zorder=1, label=f"{S.NAMES['holdout_reference']} (mean, 95% CI band)")
    for i, m in enumerate(methods10):
        v = ps[ps.method.eq(SRC_NAME.get(m, m))].dcr_median
        mm, lo, hi = S.ci95(v)
        b.errorbar(mm, i, xerr=[[mm - lo], [hi - mm]], fmt=S.marker(m), color=S.color(m), mec=S.EDGE if m == "independent_marginal" else S.color(m),
                   ms=6, capsize=3, lw=1.3)
        C.add(f"mean split-level median DCR {m}", mm, spec(PER_SPLIT, "dcr_median", {"method": SRC_NAME.get(m, m)}, "mean"))
    C.add("holdout mean median DCR", hm, spec(PER_SPLIT, "dcr_median", {"method": "holdout_reference"}, "mean"))
    b.set_yticks(range(len(methods10)), [S.name(m) for m in methods10])
    b.invert_yaxis()
    b.set_xlim(0, None)
    b.set_xlabel("Median DCR (SD units; axis from 0;\nlarger = farther from real patients)")
    b.set_title("All 10 splits: mean ± 95% CI (t, n = 10)", loc="left", fontweight="normal")
    b.legend(loc="upper left", bbox_to_anchor=(-0.05, -0.27), fontsize=8)
    S.light_grid(b, "x")
    S.panel_label(a, "a")
    S.panel_label(b, "b", x=-0.62)
    r = paired_row(PAIRED, {"family": "secondary", "metric": "dcr_median"})[0]
    ratio = r.mean_treatment / r.mean_comparator
    C.add("ratio MPS/SMOTE median DCR (title)", ratio, {"ratio": [spec(PAIRED, "mean_treatment", {"family": "secondary", "metric": "dcr_median"}),
                                                              spec(PAIRED, "mean_comparator", {"family": "secondary", "metric": "dcr_median"})]}, shown_as=f"{ratio:.1f}×")
    fig.suptitle(f"MPS-QCBM (repaired) records sit {ratio:.1f}× farther from training patients than SMOTE-NC records (median DCR),\n"
                 "close to the distance of fresh real patients", x=0.02, ha="left", y=1.05, fontsize=9, fontweight="bold")
    fig.subplots_adjust(wspace=0.75)
    paths = S.save(fig, "A4", "dcr")
    C.write()
    return paths


# ===================================================================== A5
A5_METHODS = ("repaired_mps", "smote", "gaussian_copula", "independent_marginal")


def fig_A5():
    C = S.Checks("A5")
    ps = S.read_csv(PER_SPLIT)
    fig, axes = plt.subplots(1, 2, figsize=(S.DOUBLE_W, 2.9))
    hold_vals = {}
    for ax, (col, lab) in zip(axes, (("frac_below_rr_p5", "Near-copy rate (DCR < $\\tau_5$), %"), ("exact_match_rate", "Exact-copy rate, %"))):
        hm, hlo, hhi = S.ci95(ps[ps.method.eq("holdout_reference")][col])
        hold_vals[col] = hm
        for i, m in enumerate(A5_METHODS):
            mm, lo, hi = S.ci95(ps[ps.method.eq(m)][col])
            ax.bar(i, 100 * mm, width=0.7, color=S.color(m), edgecolor=S.EDGE, lw=0.6, hatch=S.HATCH[m], zorder=2)
            ax.errorbar(i, 100 * mm, yerr=[[100 * (mm - lo)], [100 * (hi - mm)]], color=S.INK, capsize=3, lw=1, zorder=3)
            ax.text(i, 100 * hi, f"{100 * mm:.2f}", ha="center", va="bottom", fontsize=8)
            C.add(f"{col} mean {m}", mm, spec(PER_SPLIT, col, {"method": m}, "mean"), shown_as=f"{100 * mm:.2f}%")
        ax.axhspan(100 * hlo, 100 * hhi, color="#000000", alpha=0.10, lw=0, zorder=1)
        ax.axhline(100 * hm, color="#000000", ls="--", lw=1.0, zorder=4)
        ax.text(len(A5_METHODS) - 0.5, 100 * hm, f" natural rate\n (holdout)\n {100 * hm:.2f}", fontsize=8, va="center", ha="left", clip_on=False)
        C.add(f"{col} natural rate (holdout)", hm, spec(PER_SPLIT, col, {"method": "holdout_reference"}, "mean"), shown_as=f"{100 * hm:.2f}%")
        ax.set_ylim(0, None)
        ax.set_xticks(range(len(A5_METHODS)), [S.name(m).replace(" (", "\n(").replace("Independent ", "Independent\n").replace("Gaussian ", "Gaussian\n") for m in A5_METHODS],
                      rotation=30, ha="right", rotation_mode="anchor")
        ax.set_ylabel(lab + "\n(lower = less copying)")
        S.light_grid(ax, "y")
    S.panel_label(axes[0], "a")
    S.panel_label(axes[1], "b")
    smote_near = float(ps[ps.method.eq("smote")].frac_below_rr_p5.mean())
    ratio = smote_near / hold_vals["frac_below_rr_p5"]
    C.add("ratio SMOTE near-copy / natural (title)", ratio,
          {"ratio": [spec(PER_SPLIT, "frac_below_rr_p5", {"method": "smote"}, "mean"), spec(PER_SPLIT, "frac_below_rr_p5", {"method": "holdout_reference"}, "mean")]},
          shown_as=f"{ratio:.1f}×")
    fig.suptitle(f"SMOTE-NC produces near-copies at {ratio:.1f}× the natural rate seen in real held-out patients\n"
                 "Mean over 10 splits ± 95% CI (t, n = 10); dashed line and band = holdout reference mean and 95% CI",
                 x=0.02, ha="left", y=1.06, fontsize=9, fontweight="bold")
    fig.subplots_adjust(wspace=0.55)
    paths = S.save(fig, "A5", "copy_rates")
    C.write()
    return paths


# ===================================================================== A6 (Design A)
A6_METHODS = ("mps_jitter", "mps_grid", "smote", "gaussian_copula", "independent_marginal", "ctrl_uniform")
PFT_NAME = {"independent_marginal": "ctrl_marginal"}


def pft_split_level(file: str, col: str, ratio=50, extra=None) -> pd.DataFrame:
    df = S.read_csv(file)
    if ratio is not None:
        df = df[df.ratio == ratio]
    if extra:
        for k, v in extra.items():
            df = df[df[k] == v]
    return df.groupby(["split_seed", "generator"], as_index=False)[col].mean()


def fig_A6():
    C = S.Checks("A6")
    sl = pft_split_level(PFT_PRIV, "dcr_median")
    w = {"family": "E_primary", "metric": "dcr_median@r50"}
    r = paired_row(PFT_PAIRED, w)[0]
    piv = sl.pivot(index="split_seed", columns="generator", values="dcr_median").loc[list(S.SPLITS)]
    d = piv["mps_jitter"] - piv["smote"]
    assert abs(d.mean() - r.mean_difference) < 1e-12
    n_pos = int((d > 0).sum())
    assert n_pos == int(r.positive_differences)
    fig, (a, b) = plt.subplots(1, 2, figsize=(S.DOUBLE_W, 3.4), gridspec_kw={"width_ratios": [1.15, 1]})
    ypos = np.arange(len(S.SPLITS))[::-1]
    for y, s in zip(ypos, S.SPLITS):
        a.plot([piv.loc[s, "smote"], piv.loc[s, "mps_jitter"]], [y, y], color="#b9b8b2", lw=1, zorder=1)
        for m in ("gaussian_copula", "ctrl_marginal"):
            k = S.canon(m)
            a.scatter(piv.loc[s, m], y, marker=S.marker(k), s=16, facecolor="white", edgecolor=S.color(k) if k != "independent_marginal" else S.EDGE, lw=0.9, zorder=2)
        for m in ("mps_jitter", "smote"):
            a.scatter(piv.loc[s, m], y, marker=S.marker(m), s=32, color=S.color(m), edgecolor=S.EDGE if m == "mps_jitter" else S.color(m), lw=0.6, zorder=3)
    a.set_yticks(ypos, [str(s) for s in S.SPLITS])
    a.set_ylabel("Data split (seed)")
    a.set_xlim(0, None)
    a.set_xlabel("Median DCR (SD units; axis from 0; larger = farther)")
    S.light_grid(a, "x")
    handles = [Line2D([], [], marker=S.marker(m), ls="", mfc=S.color(m), mec=S.EDGE if m == "mps_jitter" else S.color(m), ms=6, label=S.name(m)) for m in ("mps_jitter", "smote")]
    handles += [Line2D([], [], marker=S.marker(k), ls="", mfc="white", mec=S.color(k) if k != "independent_marginal" else S.EDGE, ms=5, label=f"{S.name(k)} (reference)")
                for k in ("gaussian_copula", "independent_marginal")]
    a.legend(handles=handles, loc="upper left", bbox_to_anchor=(-0.05, -0.18), ncol=2, fontsize=8, columnspacing=0.8)
    txt = (f"Δ(MPS − SMOTE) = {S.fmt_signed(r.mean_difference, 3)}\n95% CI [{S.fmt(r.ci95_low, 3)}, {S.fmt(r.ci95_high, 3)}]\n"
           f"Holm p = {S.fmt_p(r.p_holm)}, {n_pos}/{int(r.n_units)} splits")
    a.set_ylim(-0.6, len(S.SPLITS) + 1.6)
    a.text(0.02, 0.99, txt, transform=a.transAxes, fontsize=8, va="top", ha="left", bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=S.GRID, lw=0.6))
    for col in ("mean_difference", "ci95_low", "ci95_high", "p_holm", "n_units", "positive_differences"):
        C.add(f"E_primary {col}", getattr(r, col), spec(PFT_PAIRED, col, w))
    a.set_title("Paired by split (mean of 3 generator seeds)", loc="left", fontweight="normal", pad=14)
    # (b) distance-attack AUC per method
    mia = pft_split_level(PFT_PRIV, "mia_auc")
    for i, m in enumerate(A6_METHODS):
        v = mia[mia.generator.eq(PFT_NAME.get(m, m))].mia_auc
        mm, lo, hi = S.ci95(v)
        b.errorbar(mm, i, xerr=[[mm - lo], [hi - mm]], fmt=S.marker(m), color=S.color(m), mec=S.EDGE, ms=6, capsize=3, lw=1.3)
        b.text(hi + 0.004, i, f"{mm:.3f}", va="center", fontsize=8)
        C.add(f"mean distance-attack AUC {m}", mm, spec(PFT_PRIV, "mia_auc", {"ratio": 50, "generator": PFT_NAME.get(m, m)}, "mean"), shown_as=f"{mm:.3f}")
    b.axvline(0.5, color=S.COLORS["chance"], ls=":", lw=1, label="Chance (AUC = 0.5)")
    b.set_yticks(range(len(A6_METHODS)), [S.name(m) for m in A6_METHODS])
    b.invert_yaxis()
    b.set_xlabel("Distance-attack AUC (0.5 = chance;\nlower = less disclosure; axis zoomed)")
    b.set_title("Mean ± 95% CI (t, n = 10 splits)", loc="left", fontweight="normal", pad=14)
    # "chance" sits just above the axes at x = 0.5, in the gap opened by the title pad (no overlap with the title)
    b.text(0.5, 1.005, "chance", transform=b.get_xaxis_transform(), fontsize=8, color=S.MUTED, ha="center", va="bottom")
    S.light_grid(b, "x")
    m_aucs = {m: float(mia[mia.generator.eq(PFT_NAME.get(m, m))].mia_auc.mean()) for m in A6_METHODS}
    others = [v for k, v in m_aucs.items() if k != "smote"]
    assert m_aucs["smote"] > max(others)
    fig.suptitle(f"Design A (canonical audit, ratio 50%): MPS-QCBM (jitter) records are farther from training patients than SMOTE-NC\n"
                 f"in {n_pos}/{int(r.n_units)} splits; the distance attack is near chance for every non-SMOTE generator "
                 f"({min(others):.3f}–{max(others):.3f}) but reaches {m_aucs['smote']:.3f} for SMOTE-NC",
                 x=0.02, ha="left", y=1.05, fontsize=9, fontweight="bold")
    fig.subplots_adjust(wspace=0.8)
    S.panel_label_at_title(fig, a, "a")
    S.panel_label_at_title(fig, b, "b")
    paths = S.save(fig, "A6", "design_a_audit")
    C.write()
    return paths


# ===================================================================== A7
A7_METHODS = ("mps_jitter", "mps_grid", "smote", "gaussian_copula", "independent_marginal", "ctrl_uniform")


def fig_A7():
    C = S.Checks("A7")
    priv = S.read_csv(PFT_PRIV)
    priv = priv[priv.ratio == 50].assign(mia_auc_dev=lambda d: (d.mia_auc - 0.5).abs())
    px = priv.groupby(["split_seed", "generator"], as_index=False).mia_auc_dev.mean()
    ty = pft_split_level(PFT_TSTR, "pr_auc", ratio=None, extra={"classifier": "xgboost"})
    trtr = ty[ty.generator.eq("trtr_real")].pr_auc
    tm, tlo, thi = S.ci95(trtr)
    fig, ax = plt.subplots(figsize=(S.SINGLE_W + 0.6, 3.4))
    ax.axhspan(tlo, thi, color="#000000", alpha=0.10, lw=0)
    ax.axhline(tm, color="#000000", lw=1.0, label=f"{S.NAMES['trtr']} PR-AUC {tm:.3f}")
    C.add("TRTR PR-AUC (XGBoost) mean", tm, spec(PFT_TSTR, "pr_auc", {"generator": "trtr_real", "classifier": "xgboost"}, "mean"), shown_as=f"{tm:.3f}")
    pts = {}
    for m in A7_METHODS:
        g = PFT_NAME.get(m, m)
        xm, xlo, xhi = S.ci95(px[px.generator.eq(g)].mia_auc_dev)
        ym, ylo, yhi = S.ci95(ty[ty.generator.eq(g)].pr_auc)
        pts[m] = (xm, ym)
        ax.errorbar(xm, ym, xerr=[[xm - xlo], [xhi - xm]], yerr=[[ym - ylo], [yhi - ym]], fmt=S.marker(m), color=S.color(m), mec=S.EDGE, ms=7,
                    capsize=2, lw=1.1, label=S.name(m), zorder=3)
        C.add(f"TSTR PR-AUC mean {m}", ym, spec(PFT_TSTR, "pr_auc", {"generator": g, "classifier": "xgboost"}, "mean"))
    # |AUC - 0.5| is a derived column: check against the committed paired tests where they report it
    for m, col in (("mps_jitter", "mean_treatment"), ("smote", "mean_comparator")):
        C.add(f"|AUC-0.5| mean {m}", pts[m][0], spec(PFT_PAIRED, col, {"family": "E_secondary", "metric": "mia_auc_dev@r50", "treatment": "mps_jitter"}), tol=1e-12)
    C.add("|AUC-0.5| mean mps_grid", pts["mps_grid"][0], spec(PFT_PAIRED, "mean_treatment", {"family": "E_secondary", "metric": "mia_auc_dev@r50", "treatment": "mps_grid"}))
    # caption claims, asserted from the data
    assert pts["smote"][1] > pts["mps_jitter"][1] and pts["smote"][0] > pts["mps_jitter"][0], "SMOTE higher utility and higher disclosure"
    assert pts["gaussian_copula"][1] > pts["mps_jitter"][1] and abs(pts["gaussian_copula"][0] - pts["mps_jitter"][0]) < 0.25 * pts["smote"][0]
    ax.set_xlim(0, None)
    ax.set_xlabel("Distance-attack |AUC − 0.5| (0 = chance;\nlower = less disclosure; axis from 0)")
    ax.set_ylabel("TSTR PR-AUC, XGBoost (higher = more useful;\naxis zoomed)")
    S.light_grid(ax, "both")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8)
    ax.set_title("SMOTE-NC buys utility with disclosure; the Gaussian copula\nmatches MPS-QCBM on disclosure with higher utility",
                 loc="left")
    paths = S.save(fig, "A7", "privacy_utility_tradeoff")
    C.write()
    return paths


FIGS = {"A1": fig_A1, "A2": fig_A2, "A3": fig_A3, "A4": fig_A4, "A5": fig_A5, "A6": fig_A6, "A7": fig_A7}

if __name__ == "__main__":
    for k in (sys.argv[1:] or list(FIGS)):
        for p in FIGS[k]():
            print(p)
