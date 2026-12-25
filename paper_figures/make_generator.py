#!/usr/bin/env python3
"""Figures D1-D3: the MPS-QCBM generator (a classical tensor-network simulation).

  OMP_NUM_THREADS=1 /opt/miniconda3/bin/python -I -B paper_figures/make_generator.py [D1 D2 D3]
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

import style as S  # noqa: E402

B_ROOT = "experiments/experiment_B_corrected_20261025"
C_ROOTS = ("experiments/experiment_C_corrected_20261025", "experiments/experiment_C_corrected_20261025_cont")
FIRST_ROOT_SPLITS = {42, 102, 256, 512}  # canonical corrected-C job mapping (pft.job_dir / reconciliation)
GATE_A = f"{S.TTS}/gate_A_20261026_evaluation"
GATE_B = f"{S.TTS}/gate_B_20261026"
GATE_C = f"{S.TTS}/gate_C_20261026"
PER_RUN = f"{S.PC10}/per_run_privacy.csv"


def canonical_histories() -> list[dict]:
    runs = []
    for gen in (42, 102, 256, 512, 1023):
        d = S.REPO / B_ROOT / "split_42" / f"gen_{gen}"
        runs.append({"exp": "B", "split": 42, "gen": gen, "dir": d})
    for split in S.SPLITS:
        root = C_ROOTS[0] if split in FIRST_ROOT_SPLITS else C_ROOTS[1]
        for gen in (11, 22, 33):
            runs.append({"exp": "C", "split": split, "gen": gen, "dir": S.REPO / root / f"split_{split}" / f"gen_{gen}"})
    for r in runs:
        h = json.loads((r["dir"] / "training_history.json").read_text())
        r["nll"] = np.array([e["negative_log_likelihood"] for e in h], float)
        man = json.loads((r["dir"] / "manifest.json").read_text())
        r["nll_uniform"] = man["generator"]["nll_uniform"]
        r["nll_last"] = man["generator"]["nll_last"]
        assert abs(r["nll"][-1] - r["nll_last"]) < 1e-9
    return runs


def marginal_nll(split: int) -> float:
    """MLE independent-marginal model on the generator's own training rows (16-level grid per feature):
    NLL per row = sum of the empirical marginal entropies (nats). Computed from the rows; nothing is fitted iteratively."""
    sys.path.insert(0, str(S.REPO / "experiments" / "privacy_fidelity_tstr"))
    import pft  # noqa: E402  (read-only use: split loading + grid encoding of the corrected pipeline)
    enc = pft.split_context(split)["encoded_minority"]
    tot = 0.0
    for col in np.asarray(enc).T:
        p = np.bincount(col.astype(int)) / len(col)
        p = p[p > 0]
        tot += float(-(p * np.log(p)).sum())
    return tot


def fig_D1():
    C = S.Checks("D1")
    runs = canonical_histories()
    marg = {s: marginal_nll(s) for s in S.SPLITS}
    fig, (a, b) = plt.subplots(1, 2, figsize=(S.DOUBLE_W, 3.0), gridspec_kw={"width_ratios": [1.5, 1]})
    L = max(len(r["nll"]) for r in runs)
    mat = np.array([r["nll"] for r in runs])
    ep = np.arange(1, L + 1)
    for r in runs:
        a.plot(ep, r["nll"], color=S.color("mps_grid"), lw=0.5, alpha=0.8)
    a.plot(ep, np.median(mat, axis=0), color=S.color("repaired_mps"), lw=2.0, label=f"Median of {len(runs)} saved models")
    uni = runs[0]["nll_uniform"]
    C.add("uniform NLL (ln 65,536)", uni, {"file": f"{B_ROOT}/split_42/gen_42/manifest.json", "json_path": ["generator", "nll_uniform"]}, shown_as=f"{uni:.2f}")
    assert abs(uni - np.log(65536)) < 1e-6
    a.axhline(uni, color=S.color("ctrl_uniform"), lw=1.2, ls="-", label=f"Uniform model, ln 65,536 = {uni:.2f}")
    mv = np.array(list(marg.values()))
    a.axhspan(mv.min(), mv.max(), color=S.color("independent_marginal"), alpha=0.35, lw=0)
    a.axhline(mv.mean(), color=S.EDGE, lw=1.0, ls="--", label=f"Independent-marginal NLL on the same rows\n(mean {mv.mean():.3f}; band = range over 10 splits)")
    a.set_xlabel("Training epoch")
    a.set_ylabel("Training NLL (nats per row; lower = better fit;\naxis zoomed)")
    a.set_xlim(1, L)
    a.legend(loc="upper left", bbox_to_anchor=(-0.05, -0.2), ncol=2, fontsize=8)
    S.light_grid(a, "y")
    a.set_title("All saved corrected-B/C models (D32, 50 epochs)", loc="left", fontweight="normal")
    # (b) final NLL minus the marginal NLL of the same split
    gap = np.array([r["nll_last"] - marg[r["split"]] for r in runs])
    labels = [f"{r['exp']}" for r in runs]
    xs = np.array([0 if r["exp"] == "B" else 1 for r in runs]) + np.random.default_rng(0).uniform(-0.15, 0.15, len(runs))
    b.scatter(xs, gap, s=16, color=S.color("mps_grid"), edgecolor=S.EDGE, lw=0.5, zorder=3)
    b.axhline(0, color=S.INK, lw=0.8)
    b.set_xticks([0, 1], ["Exp. B\n(n = 5)", "Exp. C\n(n = 30)"])
    b.set_ylabel("Final NLL − marginal NLL (nats;\n> 0 = worse than independence)")
    b.set_xlim(-0.6, 1.6)
    S.light_grid(b, "y")
    n_above = int((gap >= 0).sum())
    b.set_title(f"{n_above}/{len(runs)} models end at or above\nthe marginal-model NLL", loc="left", fontweight="normal")
    S.panel_label(a, "a")
    S.panel_label(b, "b", x=-0.35)
    word = "at or above" if n_above == len(runs) else f"at or above in {n_above}/{len(runs)} cases (otherwise below)"
    fig.suptitle(f"Canonical MPS-QCBM training ends {word} the independent-marginal NLL:\n"
                 f"training does not improve on independent marginals (median gap {S.fmt_signed(float(np.median(gap)), 3)} nats)",
                 x=0.02, ha="left", y=1.07, fontsize=9, fontweight="bold")
    fig.subplots_adjust(wspace=0.45)
    S.write_text(S.OUT / "derived_D1_marginal_nll.json", json.dumps({"marginal_nll_by_split": marg, "final_minus_marginal": dict(zip(
        [f"{r['exp']}_s{r['split']}_g{r['gen']}" for r in runs], gap.tolist()))}, indent=1))
    paths = S.save(fig, "D1", "mps_training")
    C.write()
    return paths, {"n_above": n_above, "n": len(runs), "gap_min": float(gap.min()), "gap_median": float(np.median(gap))}


# ===================================================================== D2
def thresholds() -> dict:
    pa = (S.REPO / "experiments/mps_improvement/dependency_recovery/PREREGISTRATION.json").read_text()
    pb = (S.REPO / f"{S.TTS}/PREREGISTRATION.md").read_text()
    pc = (S.REPO / "experiments/mps_improvement/dependency_fidelity/DF1_PREREGISTRATION.json").read_text()
    return {"A_mean": float(re.search(r"mean of the 9 dependent held-out gains >= ([0-9.]+)", pa).group(1)),
            "A_seed": float(re.search(r"every data seed's mean gain >= ([0-9.]+)", pa).group(1)),
            "B": float(re.search(r"\*\*G4:\*\*.*?Δ ≤ −([0-9.]+)", pb).group(1)),
            "C": float(re.search(r"seed-mean G_dep >= independent seed-mean G_dep \+ ([0-9.]+)", pc).group(1))}


def fig_D2():
    C = S.Checks("D2")
    th = thresholds()
    fig = plt.figure(figsize=(S.DOUBLE_W, 6.6))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.25, 1, 0.9], hspace=1.0, wspace=0.75)
    # (a) CV grid, split 42 / seed 11
    g = S.read_csv(f"{GATE_B}/selection_grids/s42_g11_L3.csv")
    sel = S.read_json(f"{GATE_C}/selected_configs.json")["s42"]["11"]["L3"]
    g["smooth"] = g.method + " " + g.param.astype(str)
    rows = sorted(g.smooth.unique(), key=lambda s: (s.split()[0], float(s.split()[1])))
    cols = list(dict.fromkeys(g.ranks))
    piv = g.pivot(index="smooth", columns="ranks", values="cv_nll").loc[rows, cols]
    best = g.loc[g.cv_nll.idxmin()]
    assert best.method == sel["method"] and float(best.param) == sel["param"] and best.ranks == str(tuple(sel["ranks"]))
    C.add("selected cv_nll (split 42 seed 11)", float(best.cv_nll), {"file": f"{GATE_C}/selected_configs.json", "json_path": ["s42", "11", "L3", "cv_nll"]}, shown_as=f"{best.cv_nll:.3f}")
    ax = fig.add_subplot(gs[0, :])
    im = ax.imshow(piv.to_numpy(), aspect="auto", cmap="Blues_r")
    ax.set_xticks(range(0, len(cols), 4), [c.strip("()").replace(", ", "-") for c in cols][::4], rotation=90, fontsize=8)
    ax.set_yticks(range(len(rows)), [r.replace("add", "add-α").replace("shrink", "shrink λ") for r in rows])
    i, j = rows.index(best.smooth), cols.index(best.ranks)
    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=S.color("smote"), lw=2))
    ax.set_xlabel("TT bond ranks $r_1$-$r_2$-$r_3$ (HbA1c|glucose, glucose|age, age|BMI); 64 columns, $r_3$ fastest, every 4th labelled")
    ax.set_ylabel("Smoothing")
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("5-fold CV held-out NLL\n(nats; lower = better)", fontsize=8)
    ax.set_title(f"Split 42, generator seed 11: selected {sel['method']} {sel['param']}, ranks {'-'.join(map(str, sel['ranks']))} "
                 f"(boxed; CV NLL {best.cv_nll:.3f}, {sel['n_parameters']} parameters)", loc="left", fontweight="normal")
    S.panel_label(ax, "a", x=-0.07, y=1.03)
    # (b) gates
    out_a = S.read_json(f"{GATE_A}/outcome.json")["outcome"]
    out_b = S.read_json(f"{GATE_B}/gate_B_summary.json")["gate_B_verdict"]
    out_c = S.read_json(f"{GATE_C}/gate_C_summary.json")["gate_C_verdict"]
    ga = S.read_csv(f"{GATE_A}/per_run_results.csv")
    ga = ga[(ga.arm == "primary") & (ga.target == "copula")]
    gbj = S.read_json(f"{GATE_B}/gate_B_summary.json")
    gb = pd.DataFrame([{"split": int(k.split("_")[0][1:]), "seed": int(k.split("_")[1][1:]), "gain": -v} for k, v in gbj["per_run_delta"].items()])
    gc = S.read_csv(f"{GATE_C}/df1_per_run.csv").pivot_table(index=["split_seed", "seed"], columns="arm", values="G_dep").reset_index()
    gc["gain"] = gc["mps_tt_L3"] - gc["independent"]
    panels = [
        ("Gate A: planted dependence\n(synthetic target)", ga.rename(columns={"data_seed": "grp"}), "heldout_gain",
         "Held-out NLL gain over\nindependence (nats)", th["A_mean"], f"mean ≥ {th['A_mean']:.3f}", out_a.split("_")[0], f"{GATE_A}/outcome.json", ["outcome"]),
        ("Gate B: real data,\nheld-out NLL", gb.rename(columns={"split": "grp"}), "gain",
         "Held-out NLL gain over\nindependence (nats)", th["B"], f"seed mean ≥ {th['B']:.2f} per split", out_b, f"{GATE_B}/gate_B_summary.json", ["gate_B_verdict"]),
        ("Gate C: real data, age~BMI\ndependence in samples", gc.rename(columns={"split_seed": "grp"}), "gain",
         "G_dep(TT-SVD) − G_dep(indep.)\n(nats)", th["C"], f"split mean ≥ +{th['C']:.2f}", out_c, f"{GATE_C}/gate_C_summary.json", ["gate_C_verdict"]),
    ]
    for k, (title, df, col, ylab, thr, thr_lab, verdict, vfile, vpath) in enumerate(panels):
        ax = fig.add_subplot(gs[1, k])
        grps = sorted(df.grp.unique())
        for gi, gv in enumerate(grps):
            v = df[df.grp == gv][col].to_numpy(float)
            ax.scatter(np.full(len(v), gi) + np.linspace(-0.12, 0.12, len(v)), v, s=18, color=S.color("repaired_mps"), edgecolor=S.EDGE, lw=0.5, zorder=3)
            ax.plot([gi - 0.25, gi + 0.25], [v.mean()] * 2, color=S.INK, lw=1.4, zorder=4)
        ax.axhline(thr, color=S.color("smote"), ls="--", lw=1.1)
        ax.axhline(0, color=S.MUTED, lw=0.6)
        ax.text(len(grps) - 0.5, thr, thr_lab, color=S.INK, fontsize=8, ha="right", va="bottom")
        ax.set_xticks(range(len(grps)), [str(int(x)) for x in grps])
        ax.set_xlabel("data seed" if k == 0 else "split")
        ax.set_ylabel(ylab)
        ax.set_xlim(-0.6, len(grps) - 0.4)
        ax.set_title(f"{title} — {verdict}", loc="left", fontsize=8, fontweight="normal")
        ax.set_ylim(0, max(df[col].max(), thr) * 1.25)
        C.add(f"gate {'ABC'[k]} verdict (as recorded)", verdict if k else out_a, {"file": vfile, "json_path": vpath})
        S.light_grid(ax, "y")
        if k == 0:
            S.panel_label(ax, "b", x=-0.35, y=1.25)
    # (c) selected ranks / parameter counts, 30 audit runs
    pr = S.read_csv(PER_RUN)
    rp = pr[pr.method.eq("repaired_mps")]
    ax = fig.add_subplot(gs[2, :2])
    ranks = sorted(rp.ranks_selected.unique())
    for si, s in enumerate(S.SPLITS):
        sub = rp[rp.split_seed == s].sort_values("seed")
        for q, (_, r) in enumerate(sub.iterrows()):
            ax.scatter(si + (q - 1) * 0.2, r.n_parameters, s=26, marker="o" if r.ranks_selected == ranks[-1] else "s",
                       color=S.color("repaired_mps") if r.ranks_selected == ranks[-1] else S.color("mps_jitter"), edgecolor=S.EDGE, lw=0.5)
    ax.set_xticks(range(len(S.SPLITS)), [str(s) for s in S.SPLITS])
    ax.set_xlabel("Data split (3 generator seeds each)")
    ax.set_ylabel("Parameters (axis from 0)")
    ax.set_ylim(0, rp.n_parameters.max() * 1.3)
    S.light_grid(ax, "y")
    counts = rp.ranks_selected.value_counts()
    params = rp.groupby("ranks_selected").n_parameters.first()
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], ls="", marker="o" if rk == ranks[-1] else "s", mfc=S.color("repaired_mps") if rk == ranks[-1] else S.color("mps_jitter"), mec=S.EDGE, ms=6,
                 label=f"ranks {rk}: {counts[rk]}/{len(rp)} runs, {int(params[rk])} parameters") for rk in ranks]
    ax.legend(handles=hs, loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8)
    for rk in ranks:
        C.add(f"runs with ranks {rk}", int(counts[rk]), {"file": PER_RUN, "column": "ranks_selected", "where": {"method": "repaired_mps", "ranks_selected": rk}, "agg": "count"})
        C.add(f"parameters for ranks {rk}", int(params[rk]), {"file": PER_RUN, "column": "n_parameters", "where": {"method": "repaired_mps", "ranks_selected": rk}, "agg": "max"})
    smooth = rp.smoothing_method.astype(str) + " " + rp.smoothing_param.astype(str)
    ax.set_title(f"Selected configuration in all {len(rp)} 10-split audit runs (smoothing: {', '.join(sorted(smooth.unique()))})", loc="left", fontweight="normal")
    S.panel_label(ax, "c", x=-0.16, y=1.05)
    fig.suptitle("Repaired MPS-QCBM: cross-validated selection and preregistered gates (verdicts exactly as recorded)\n"
                 "The selected models keep bond rank 1 between HbA1c, glucose and age; only age–BMI is coupled",
                 x=0.02, ha="left", y=0.99, fontsize=9, fontweight="bold")
    assert all(rk.startswith("1-1-") for rk in ranks)
    paths = S.save(fig, "D2", "repaired_selection_gates")
    C.write()
    return paths, {"thresholds": th, "verdicts": [out_a, out_b, out_c]}


# ===================================================================== D3
def fig_D3():
    C = S.Checks("D3")
    pr = S.read_csv(PER_RUN)
    rp = pr[pr.method.eq("repaired_mps")]
    dims = [int(x) for x in rp.dims.iloc[0].split("-")]
    assert rp.dims.nunique() == 1
    ranks = rp.ranks_selected.str.split("-", expand=True).astype(int)
    r_lo, r_hi = ranks.min().tolist(), ranks.max().tolist()
    C.add("physical dims", rp.dims.iloc[0], {"file": PER_RUN, "column": "dims", "where": {"method": "repaired_mps", "split_seed": 42, "seed": 11}})
    names = ["HbA1c", "Glucose", "Age", "BMI"]
    sub = ["value index", "value index", "quantile bins", "quantile bins\n+ 27.32 bin"]
    fig, ax = plt.subplots(figsize=(S.DOUBLE_W, 3.0))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.25)
    ax.axis("off")
    xs = [1.4, 3.6, 5.8, 8.0]
    y = 3.2
    ax.text(0.2, 4.1, "Tensor train (matrix product state), site order HbA1c → glucose → age → BMI; bond ranks selected by 5-fold CV",
            fontsize=8, ha="left", va="center")
    for k, (x, n, d, s_) in enumerate(zip(xs, names, dims, sub)):
        ax.add_patch(FancyBboxPatch((x - 0.55, y - 0.36), 1.1, 0.72, boxstyle="round,pad=0.02,rounding_size=0.12", fc=S.color("repaired_mps"), ec=S.EDGE, lw=0.8))
        ax.text(x, y + 0.1, n, ha="center", va="center", color="white", fontsize=9, fontweight="bold")
        ax.text(x, y - 0.18, f"core A$^{{({k + 1})}}$", ha="center", va="center", color="white", fontsize=8)
        ax.plot([x, x], [y - 0.36, y - 0.75], color=S.INK, lw=1.2)
        ax.text(x, y - 0.8, f"d = {d}\n({s_})", ha="center", va="top", fontsize=8)
        if k < 3:
            ax.plot([x + 0.55, xs[k + 1] - 0.55], [y, y], color=S.INK, lw=2.4 if r_hi[k] > 1 else 1.0)
            lab = f"$r_{k + 1}$ = {r_lo[k]}" if r_lo[k] == r_hi[k] else f"$r_{k + 1}$ = {r_lo[k]}–{r_hi[k]}"
            ax.text((x + xs[k + 1]) / 2, y + 0.1, lab, ha="center", va="bottom", fontsize=8)
    ax.text(0.2, 1.45, "Fitting pipeline: closed form (no gradient training); a classical tensor-network simulation", fontsize=8, ha="left", color=S.MUTED)
    steps = ["Smoothed 4-D\nhistogram $\\hat{p}$", "Square root\n$\\psi = \\sqrt{\\hat{p}}$", "TT-SVD,\ntruncate to r", "Born rule\np = ψ², normalise", "Exact sampling,\ndecode values"]
    px = np.linspace(1.0, 9.0, len(steps))
    for k, (x, st) in enumerate(zip(px, steps)):
        ax.add_patch(FancyBboxPatch((x - 0.78, 0.35), 1.56, 0.85, boxstyle="round,pad=0.02,rounding_size=0.08", fc="#f2f6fb", ec=S.color("repaired_mps"), lw=0.9))
        ax.text(x, 0.775, st, ha="center", va="center", fontsize=8)
        if k < len(steps) - 1:
            ax.add_patch(FancyArrowPatch((x + 0.8, 0.775), (px[k + 1] - 0.8, 0.775), arrowstyle="-|>", mutation_scale=9, color=S.INK, lw=0.9))
    ax.set_title("Repaired MPS-QCBM: a Born machine fitted by TT-SVD of the square-root histogram", loc="left")
    paths = S.save(fig, "D3", "repaired_born_machine_schematic")
    C.write()
    return paths, {"dims": dims, "ranks_lo": r_lo, "ranks_hi": r_hi}


FIGS = {"D1": fig_D1, "D2": fig_D2, "D3": fig_D3}

if __name__ == "__main__":
    for k in (sys.argv[1:] or list(FIGS)):
        paths, info = FIGS[k]()
        print(k, info)
