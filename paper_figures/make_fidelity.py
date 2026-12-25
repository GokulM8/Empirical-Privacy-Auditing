#!/usr/bin/env python3
"""Figures C1-C3: fidelity. C1/C2 use the rule-2 regenerated split-42 / seed-11 synthetic sets of the 10-split privacy
confirmation design (all generators fitted to the same training-diabetic fit rows); C3 uses the committed Design A
per-run fidelity metrics.

  OMP_NUM_THREADS=1 /opt/miniconda3/bin/python -I -B paper_figures/make_fidelity.py [C1 C2 C3]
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
from sklearn.neighbors import NearestNeighbors  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

import style as S  # noqa: E402

CONT = ["HbA1c_level", "age", "blood_glucose_level", "bmi"]  # pcs.CONT order
PER_RUN = f"{S.PC10}/per_run_privacy.csv"
FID = f"{S.PFT}/per_run_fidelity.csv"
PFT_PAIRED = f"{S.PFT}/paired_tests.csv"
RG = "paper_figures/regenerated/"
C_METHODS = ("mps_grid", "mps_jitter", "repaired_mps", "smote", "gaussian_copula")
FILE_NAME = {"mps_grid": "canonical_mps_grid"}
LS = {"mps_grid": "-", "mps_jitter": "--", "repaired_mps": "-", "smote": "-", "gaussian_copula": "-."}


def load_sets() -> tuple[pd.DataFrame, dict, list]:
    """Regenerated sets + a check that each reproduces the committed median DCR (pft.privacy_metrics definition)."""
    real = pd.read_csv(S.REGEN / "split42_fit_rows_training_diabetics.csv")[CONT]
    pr = S.read_csv(PER_RUN)
    sc = StandardScaler().fit(real.to_numpy(float))
    nn = NearestNeighbors(n_neighbors=2).fit(sc.transform(real.to_numpy(float)))
    sets, checks = {}, []
    for m in (*C_METHODS, "independent_marginal"):
        f = FILE_NAME.get(m, m)
        syn = pd.read_csv(S.REGEN / f"split42_seed11_{f}.csv")[CONT]
        d = nn.kneighbors(sc.transform(syn.to_numpy(float)))[0][:, 0]
        saved = float(pr[(pr.split_seed == 42) & (pr.seed == 11) & (pr.method == f)].dcr_median.iloc[0])
        diff = abs(float(np.median(d)) - saved)
        checks.append({"what": f"split42 seed11 {f}: median DCR of saved regenerated CSV", "regenerated": float(np.median(d)), "saved": saved,
                       "abs_diff": diff, "source": f"{PER_RUN} dcr_median"})
        assert diff < 1e-9, (m, diff)
        sets[m] = syn
    return real, sets, checks


def fig_C1():
    C = S.Checks("C1")
    real, sets, _ = load_sets()
    feats = (("HbA1c_level", "step"), ("blood_glucose_level", "step"), ("age", "kde"), ("bmi", "kde"))
    fig, axes = plt.subplots(2, 2, figsize=(S.DOUBLE_W, 4.6))
    for ax, (f, kind), letter in zip(axes.ravel(), feats, "abcd"):
        r = real[f].to_numpy(float)
        lo, hi = r.min(), r.max()
        if kind == "step":
            n_real_levels = int(np.unique(r).size)
            bins = np.linspace(lo, hi, 121)
            ax.hist(r, bins=bins, density=True, color="#000000", alpha=0.18, label="Real training diabetics")
            for m in C_METHODS:
                ax.hist(sets[m][f], bins=bins, density=True, histtype="step", color=S.color(m), ls=LS[m], lw=1.1, label=S.name(m))
            C.add(f"{f} distinct real values", n_real_levels, {"file": RG + "split42_fit_rows_training_diabetics.csv", "column": f, "agg": "nunique"})
            ax.set_title(f"{S.FEATURE_LABEL[f]} — real data take {n_real_levels} distinct values", loc="left", fontweight="normal")
            ax.set_ylabel("Density (fine bins, width\n= range / 120)")
        else:
            from scipy.stats import gaussian_kde
            xs = np.linspace(lo, hi, 600)
            ax.fill_between(xs, gaussian_kde(r, "scott")(xs), color="#000000", alpha=0.18, lw=0, label="Real training diabetics")
            for m in C_METHODS:
                v = sets[m][f].to_numpy(float)
                ax.plot(xs, gaussian_kde(v, "scott")(xs), color=S.color(m), ls=LS[m], lw=1.1, label=S.name(m))
            ax.set_ylabel("Density (Gaussian KDE,\nScott bandwidth)")
            ax.set_title(f"{S.FEATURE_LABEL[f]}", loc="left", fontweight="normal")
            if f == "bmi":
                vals, counts = np.unique(r, return_counts=True)
                spike = float(vals[counts.argmax()])
                share = counts.max() / len(r)
                ax.axvline(spike, color=S.INK, lw=0.7, ls=":")
                ax.text(spike + 9, ax.get_ylim()[1] * 0.92, f"BMI {spike:.2f}: {100 * share:.1f}% of real rows\n(imputed value; KDE smooths the spike)",
                        fontsize=8, va="top")
                C.add("BMI spike value", spike, {"file": RG + "split42_fit_rows_training_diabetics.csv", "column": "bmi", "agg": "mode"})
                C.add("BMI spike share", share, {"file": RG + "split42_fit_rows_training_diabetics.csv", "column": "bmi", "agg": "mode_share"})
                assert abs(spike - 27.32) < 1e-9, "expected the BMI spike at 27.32"
        ax.set_xlabel(S.FEATURE_LABEL[f])
        ax.set_ylim(0, None)
        S.panel_label(ax, letter)
    for m in C_METHODS:
        C.add(f"rows {m}", len(sets[m]), {"file": RG + f"split42_seed11_{FILE_NAME.get(m, m)}.csv", "column": "age", "agg": "len"})
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.07), fontsize=8)
    fig.suptitle("Grid-valued MPS-QCBM samples sit on 16 levels per feature; jitter and the repaired representation remove the grid\n"
                 "Illustrative, split 42 (generator seed 11, 1,358 synthetic rows per generator)", x=0.02, ha="left", y=1.04, fontsize=9, fontweight="bold")
    fig.subplots_adjust(hspace=0.6, wspace=0.3)
    paths = S.save(fig, "C1", "marginals_split42")
    C.write()
    return paths


def fig_C2():
    C = S.Checks("C2")
    real, sets, _ = load_sets()
    order = ["HbA1c_level", "blood_glucose_level", "age", "bmi"]
    short = {"HbA1c_level": "HbA1c", "blood_glucose_level": "Glucose", "age": "Age", "bmi": "BMI"}
    rs = real[order].corr("spearman")
    diffs = {m: (sets[m][order].corr("spearman") - rs).abs() for m in C_METHODS}
    vmax = max(float(d.to_numpy().max()) for d in diffs.values())
    fig = plt.figure(figsize=(S.DOUBLE_W, 5.6))
    gs = fig.add_gridspec(2, 6, height_ratios=[1.15, 1.05], hspace=0.55, wspace=0.3)
    from matplotlib.colors import LinearSegmentedColormap
    seq = LinearSegmentedColormap.from_list("blue_seq", ["#f2f6fb", "#9cc3e6", "#3987e5", "#1c5cab", "#0d366b"])
    im = None
    for k, m in enumerate(C_METHODS):
        ax = fig.add_subplot(gs[0, k])
        d = diffs[m].to_numpy().copy()
        d[np.triu_indices(4)] = np.nan  # symmetric: show each pair once
        im = ax.imshow(d, cmap=seq, vmin=0, vmax=vmax)
        for i in range(4):
            for j in range(i):
                ax.text(j, i, f"{d[i, j]:.2f}".lstrip("0"), ha="center", va="center", fontsize=8, color="white" if d[i, j] > 0.55 * vmax else S.INK)
        ax.set_xticks(range(3), [short[f] for f in order[:3]], rotation=90)
        ax.set_yticks(range(1, 4), [short[f] for f in order[1:]] if k == 0 else [])
        ax.set_xlim(-0.5, 2.5)
        ax.set_ylim(3.5, 0.5)
        ax.set_title(S.name(m).replace(" (", "\n("), fontsize=8, fontweight="normal")
        ax.tick_params(length=0)
        for s_ in ax.spines.values():
            s_.set_visible(False)
        if k == 0:
            S.panel_label(ax, "a", x=-0.45, y=1.12)
    cax = fig.add_subplot(gs[0, 5])
    cax.set_axis_off()
    cb = fig.colorbar(im, ax=cax, fraction=0.6, aspect=12)
    cb.set_label("|Spearman ρ real − synthetic|\n(lower = better)", fontsize=8)
    # (b) age-BMI density, real vs each generator
    panels = [("real", real)] + [(m, sets[m]) for m in C_METHODS]
    ext = [real.age.min(), real.age.max(), real.bmi.min(), np.quantile(real.bmi, 0.995)]
    for k, (m, df) in enumerate(panels):
        ax = fig.add_subplot(gs[1, k])
        ax.hexbin(df.age, df.bmi, gridsize=18, extent=ext, cmap=seq, mincnt=1, linewidths=0.1, edgecolors="white")
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
        ttl = f"Real (n = {len(df):,})" if m == "real" else S.name(m).replace(" (", "\n(")
        rho = df[["age", "bmi"]].corr("spearman").iloc[0, 1]
        ax.set_title(f"{ttl}\nρ = {rho:.2f}", fontsize=8, fontweight="normal")
        ax.set_xlabel("Age (y)")
        ax.set_ylabel("BMI (kg/m²)" if k == 0 else "")
        if k:
            ax.set_yticklabels([])
        if k == 0:
            S.panel_label(ax, "b", x=-0.45, y=1.12)
    rho = {m: float(df[["age", "bmi"]].corr("spearman").iloc[0, 1]) for m, df in panels}
    for m in rho:
        fn = "split42_fit_rows_training_diabetics.csv" if m == "real" else f"split42_seed11_{FILE_NAME.get(m, m)}.csv"
        C.add(f"age-BMI Spearman {m}", rho[m], {"file": RG + fn, "column": "age", "column2": "bmi", "agg": "spearman"})
        if m != "real":
            for i, a in enumerate(order):
                for b in order[:i]:
                    C.add(f"|Δρ| {a}~{b} {m}", float(diffs[m].loc[a, b]),
                          {"abs": {"diff": [{"file": RG + fn, "column": a, "column2": b, "agg": "spearman"},
                                    {"file": RG + "split42_fit_rows_training_diabetics.csv", "column": a, "column2": b, "agg": "spearman"}]}}, tol=1e-12)
    C.add("real rows", len(real), {"file": RG + "split42_fit_rows_training_diabetics.csv", "column": "age", "agg": "len"})
    lost = [m for m in C_METHODS if abs(rho[m] - rho["real"]) > 0.5 * abs(rho["real"])]
    kept = [m for m in C_METHODS if m not in lost]
    assert set(lost) == {"mps_grid", "mps_jitter"}, lost
    fig.suptitle(f"Canonical MPS-QCBM samples (grid, jitter) lose the age–BMI dependence (ρ {rho['mps_grid']:.2f} and {rho['mps_jitter']:.2f} vs {rho['real']:.2f} real);\n"
                 f"the repaired MPS-QCBM, SMOTE-NC and the copula keep it ({', '.join(f'{rho[m]:.2f}' for m in kept)})\n"
                 "Illustrative, split 42 (generator seed 11); (a) shared colour scale; (b) hexbin counts, BMI axis clipped at real 99.5th percentile",
                 x=0.02, ha="left", y=1.03, fontsize=9, fontweight="bold")
    paths = S.save(fig, "C2", "dependence_split42")
    C.write()
    return paths


FID_METRICS = (("wasserstein_std_mean", "Wasserstein / SD\n(mean of 4 features)"), ("js_mean", "Jensen–Shannon\ndistance (mean)"),
               ("corr_diff_spearman", "Mean |Δ Spearman ρ|\nover feature pairs"), ("mmd2", "MMD² (RBF,\nstandardised)"), ("discriminator_auc_dev", "Discriminator\n|AUC − 0.5|"))
C3_GENS = ("mps_jitter", "mps_grid", "smote", "gaussian_copula", "ctrl_marginal", "ctrl_uniform")


def fig_C3():
    C = S.Checks("C3")
    fid = S.read_csv(FID).assign(discriminator_auc_dev=lambda d: (d.discriminator_auc - 0.5).abs())
    sl = fid.groupby(["split_seed", "generator"], as_index=False)[[m for m, _ in FID_METRICS]].mean()
    pp = S.read_csv(PFT_PAIRED)
    fig, axes = plt.subplots(1, len(FID_METRICS), figsize=(S.DOUBLE_W, 2.8), sharey=True)
    for k, (ax, (metric, lab)) in enumerate(zip(axes, FID_METRICS)):
        for i, g in enumerate(C3_GENS):
            v = sl[sl.generator.eq(g)][metric]
            m, lo, hi = S.ci95(v)
            key = S.canon(g)
            ax.errorbar(m, i, xerr=[[m - max(lo, 1e-9)], [hi - m]], fmt=S.marker(key), color=S.color(key), mec=S.EDGE, ms=5.5, capsize=2, lw=1)
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_title(f"({'abcde'[k]}) {lab}", fontsize=8, fontweight="normal", loc="left")
        S.light_grid(ax, "x")
        for comp in ("smote", "gaussian_copula"):
            r = pp[(pp.family == "D_fidelity") & (pp.treatment == "mps_jitter") & (pp.comparator == comp) & (pp.metric == metric)]
            if len(r):
                C.add(f"{metric} jitter vs {comp} statement", r.iloc[0].statement,
                      {"file": PFT_PAIRED, "column": "statement", "where": {"family": "D_fidelity", "treatment": "mps_jitter", "comparator": comp, "metric": metric}})
    axes[0].set_yticks(range(len(C3_GENS)), [S.name(g) for g in C3_GENS])
    axes[0].invert_yaxis()
    d = pp[(pp.family == "D_fidelity") & (pp.treatment == "mps_jitter")]
    n_smote = int(d[d.comparator.eq("smote")].statement.str.startswith("SMOTE outperformed").sum())
    n_cop = int(d[d.comparator.eq("gaussian_copula")].statement.str.startswith("gaussian_copula outperformed").sum())
    n_tot = int(d.comparator.eq("smote").sum())
    fig.suptitle(f"SMOTE-NC outperformed MPS-QCBM (jitter) on {n_smote}/{n_tot} fidelity metrics and the Gaussian copula on {n_cop}/{n_tot} (Holm p < 0.05)\n"
                 "Design A, ratio 50%: mean over 10 splits ± 95% CI (t); training diabetics as reference", x=0.02, ha="left", y=1.1, fontsize=9, fontweight="bold")
    fig.supxlabel("Distance to the real training diabetics (log scale; lower = closer to real data)", fontsize=8, y=-0.04)
    fig.subplots_adjust(wspace=0.18)
    paths = S.save(fig, "C3", "fidelity_summary")
    C.write()
    return paths


FIGS = {"C1": fig_C1, "C2": fig_C2, "C3": fig_C3}

if __name__ == "__main__":
    for k in (sys.argv[1:] or list(FIGS)):
        for p in FIGS[k]():
            print(p)
