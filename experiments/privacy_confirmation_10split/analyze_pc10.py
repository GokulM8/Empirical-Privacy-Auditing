#!/usr/bin/env python3
"""Primary and secondary tests of PROTOCOL.md, tables and figures/privacy_by_split.png. Refuses to overwrite.

  /opt/miniconda3/bin/python -I experiments/privacy_confirmation_10split/analyze_pc10.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "privacy_confirmation_shap"))
from analyze_pcs import COLUMNS, holm, paired, table, wording  # noqa: E402

sys.path.insert(0, str(HERE))
import pc10  # noqa: E402

OUT = ("per_split_privacy.csv", "paired_tests.csv", "summary.json", "results_tables.md", "figures/privacy_by_split.png")
METRICS = ["attack_auc", "attack_tpr_at_1pct_fpr", "perm_auc", "mia_auc", "worst_case_auc", "dcr_median", "dcr_p5",
           "frac_below_rr_p5", "exact_match_rate", "nndr_median"]
SECONDARY = [("attack_tpr_at_1pct_fpr", -1), ("mia_auc", -1), ("worst_case_auc", -1), ("dcr_median", 1), ("frac_below_rr_p5", -1), ("exact_match_rate", -1)]
LABEL = {"attack_auc": "model attack AUC ↓", "attack_tpr_at_1pct_fpr": "attack TPR@1%FPR ↓", "perm_auc": "permuted-label AUC (chance)",
         "mia_auc": "distance-MIA AUC ↓", "worst_case_auc": "worst-case AUC ↓", "dcr_median": "median DCR ↑", "dcr_p5": "DCR p5 ↑",
         "frac_below_rr_p5": "near-copy rate ↓", "exact_match_rate": "exact-copy rate ↓", "nndr_median": "NNDR ↑"}
NEW_SPLITS = [s for s in pc10.SPLITS if s not in pc10.ORIGINAL_SPLITS]


def family(per_split, splits, tag):
    d = per_split[per_split.split_seed.isin(splits)]
    prim = paired(d, "split_seed", "method", "attack_auc", "repaired_mps", "smote", f"primary{tag}", "model_attack_auc", -1)
    prim["p_holm"] = prim["p_t"]
    wording([prim])
    sec = holm([paired(d, "split_seed", "method", m, "repaired_mps", "smote", f"secondary{tag}", m, s) for m, s in SECONDARY])
    wording(sec)
    for r in [prim, *sec]:
        r["experiment"] = "PC10"
    return prim, sec


def figure(per_split, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, muted, grid, surface = "#1f1f1e", "#6b6a64", "#e4e3de", "#fcfcfb"
    col = {"repaired_mps": "#009E73", "smote": "#D55E00", "holdout": "#0072B2", "chance": "#6b6a64"}  # Okabe–Ito, same entity colours as before
    w = per_split.pivot(index="split_seed", columns="method", values="attack_auc").loc[list(pc10.SPLITS)]
    perm = per_split[per_split.method.isin(["repaired_mps", "smote"])].groupby("split_seed").perm_auc.mean()
    fig, ax = plt.subplots(figsize=(9, 4.6), facecolor=surface)
    ax.set_facecolor(surface)
    x = np.arange(len(w))
    h, c = w["holdout_reference"], perm.loc[w.index]
    ax.axhspan(h.mean() - h.std(ddof=1), h.mean() + h.std(ddof=1), color=col["holdout"], alpha=0.12, lw=0)
    ax.axhline(h.mean(), color=col["holdout"], lw=1.2, ls="--")
    ax.axhspan(c.mean() - c.std(ddof=1), c.mean() + c.std(ddof=1), color=col["chance"], alpha=0.12, lw=0)
    ax.axhline(c.mean(), color=col["chance"], lw=1.2, ls=":")
    for i in x:
        ax.plot([i, i], [w["smote"].iloc[i], w["repaired_mps"].iloc[i]], color=muted, lw=1, zorder=2)
    ax.scatter(x, w["smote"], s=46, color=col["smote"], marker="s", edgecolor=surface, lw=1.2, zorder=3, label="SMOTE")
    ax.scatter(x, w["repaired_mps"], s=50, color=col["repaired_mps"], marker="o", edgecolor=surface, lw=1.2, zorder=3, label="Repaired MPS")
    ax.text(len(x) - 0.45, h.mean() - 0.002, "holdout reference\n(real unseen patients)", color=col["holdout"], fontsize=7.5, va="top")
    ax.text(len(x) - 0.45, c.mean() + 0.002, "permuted-label\nchance level", color=muted, fontsize=7.5, va="bottom")
    ax.set_xticks(x, [f"{s}{'*' if s in pc10.ORIGINAL_SPLITS else ''}" for s in w.index], color=ink, fontsize=8)
    ax.set_xlim(-0.6, len(x) + 1.4)
    ax.set_xlabel("Split seed (* = one of the 3 original splits)", color=ink, fontsize=9)
    ax.set_ylabel("Model-based membership-inference AUC\n(mean of 3 generator seeds)", color=ink, fontsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(grid)
    ax.tick_params(colors=muted, labelsize=8)
    ax.grid(axis="y", color=grid, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, labelcolor=ink, loc="upper left", ncol=2)
    ax.set_title("Per-split attack AUC: repaired MPS vs SMOTE (bands = mean ± SD over the 10 splits)", fontsize=9, color=muted, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=surface)
    plt.close(fig)


def main():
    if any((HERE / f).exists() for f in OUT):
        raise FileExistsError("refusing to overwrite analysis outputs")
    frozen = (HERE / "PROTOCOL.sha256").read_text().split()[0]
    if hashlib.sha256((HERE / "PROTOCOL.md").read_bytes()).hexdigest() != frozen:
        raise SystemExit("PROTOCOL.md changed after freezing")
    runs = pd.read_csv(HERE / "per_run_privacy.csv")
    assert set(runs.split_seed) == set(pc10.SPLITS), "a split is missing"
    per_split = runs.groupby(["split_seed", "method"])[METRICS].mean().reset_index()
    per_split["n_generator_seeds"] = runs.groupby(["split_seed", "method"]).size().to_numpy()
    per_split.to_csv(HERE / "per_split_privacy.csv", index=False)

    prim, sec = family(per_split, pc10.SPLITS, "")
    prim_new, sec_new = family(per_split, NEW_SPLITS, "_new_split_view")
    rows = [prim, *sec, prim_new, *sec_new]
    pd.DataFrame(rows)[COLUMNS].to_csv(HERE / "paired_tests.csv", index=False)

    def brief(r):
        d = np.array([float(x) for x in r["differences"].split(";")])
        return {**{k: r[k] for k in ("mean_treatment", "mean_comparator", "mean_difference", "ci95_low", "ci95_high", "t", "p_t", "cohen_dz",
                                    "wilcoxon_exact_p", "n_units", "statement")}, "splits_favouring_mps": int((d * -1 > 0).sum())}
    confirmed = prim["p_t"] < 0.05 and prim["mean_difference"] < 0
    summary = {"protocol_sha256": frozen, "primary_verdict": "CONFIRMED" if confirmed else "NOT CONFIRMED", "primary": brief(prim),
               "secondary": {r["metric"]: {"mean_difference": r["mean_difference"], "p_holm": r["p_holm"], "statement": r["statement"]} for r in sec},
               "new_split_view_primary": brief(prim_new),
               "new_split_view_secondary": {r["metric"]: {"mean_difference": r["mean_difference"], "p_holm": r["p_holm"], "statement": r["statement"]} for r in sec_new}}
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2, default=float))

    def desc(splits, methods):
        d = per_split[per_split.split_seed.isin(splits)]
        head = "| method | splits | " + " | ".join(LABEL[m] for m in METRICS) + " |"
        out = [head, "|" + "---|" * (len(METRICS) + 2)]
        for meth in methods:
            g = d[d.method.eq(meth)]
            cells = [("n/a" if g[m].isna().all() else f"{g[m].mean():.4f} ± {g[m].std(ddof=1):.4f}") for m in METRICS]
            out.append(f"| {meth} | {len(g)} | " + " | ".join(cells) + " |")
        return "\n".join(out)

    main_methods = ["holdout_reference", "repaired_mps", "smote", "gaussian_copula", "independent_marginal"]
    hp = runs[runs.method.eq("repaired_mps")][["split_seed", "seed", "smoothing_method", "smoothing_param", "ranks_selected", "ranks_used", "dims",
                                                "n_parameters", "normalisation_error", "cv_nll"]]
    md = ["# Generated tables (analyze_pc10.py)", "", "## All methods, 10 splits (mean ± SD over split means)", desc(pc10.SPLITS, main_methods), "",
          "## Canonical MPS (saved R0 cores; splits 42/102/256 only) with the same-split references", desc(pc10.ORIGINAL_SPLITS, main_methods + ["mps_jitter", "canonical_mps_grid"]), "",
          "## New-split view (7 splits)", desc(NEW_SPLITS, main_methods), "",
          "## Primary (10 splits)", table([prim]), "", "## Secondary family (10 splits, Holm)", table(sec), "",
          "## New-split view: primary", table([prim_new]), "", "## New-split view: secondary (Holm)", table(sec_new), "",
          "## Repaired-MPS selected configuration per split × seed", hp.to_markdown(index=False), "",
          "## Configuration counts", hp.groupby(["smoothing_method", "smoothing_param", "ranks_selected", "n_parameters"]).size().rename("runs").reset_index().to_markdown(index=False), "",
          "## Per-split attack AUC", per_split.pivot(index="split_seed", columns="method", values="attack_auc").round(4).to_markdown(), ""]
    (HERE / "results_tables.md").write_text("\n".join(md))
    (HERE / "figures").mkdir(exist_ok=True)
    figure(per_split, HERE / "figures" / "privacy_by_split.png")
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
