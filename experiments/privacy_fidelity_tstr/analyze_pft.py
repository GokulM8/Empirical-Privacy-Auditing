#!/usr/bin/env python3
"""Paired split-level tests for the privacy / fidelity / TSTR study, exactly as fixed in PROTOCOL.md sections 3-6.
Writes paired_tests.csv (same columns as reconciliation/corrected/paired_tests.csv), summary.json and results_tables.md.
Refuses to overwrite them.

  /opt/miniconda3/bin/python -I experiments/privacy_fidelity_tstr/analyze_pft.py --dir experiments/privacy_fidelity_tstr
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
OUT_FILES = ("paired_tests.csv", "summary.json", "results_tables.md")
COLUMNS = ["experiment", "family", "treatment", "comparator", "metric", "unit", "n_units", "mean_treatment", "mean_comparator",
           "mean_difference", "difference_sd", "ci95_low", "ci95_high", "t", "df", "p_t", "cohen_dz", "wilcoxon_exact_p",
           "positive_differences", "differences", "units", "p_holm", "supports_improvement", "supports_worsening"]
# direction: +1 higher is better, -1 lower is better (for *_dev metrics |x - 0.5| is used)
DIRECTION = {"dcr_median": 1, "dcr_p5": 1, "frac_below_rr_p5": -1, "nndr_median": 1, "exact_match_rate": -1, "mia_auc_dev": -1,
             "wasserstein_std_mean": -1, "js_mean": -1, "corr_diff_pearson": -1, "corr_diff_spearman": -1, "mmd2": -1,
             "discriminator_auc_dev": -1, "cluster_mix_dev": -1, "f1": 1, "pr_auc": 1, "roc_auc": 1}
GENS = ["mps_grid", "mps_jitter", "smote", "ctrl_uniform", "ctrl_marginal", "gaussian_copula"]
FIDELITY = ["wasserstein_std_mean", "js_mean", "corr_diff_pearson", "corr_diff_spearman", "mmd2", "discriminator_auc_dev", "cluster_mix_dev"]
TSTR_CONTRASTS = [("mps_jitter", "smote"), ("mps_grid", "smote"), ("mps_jitter", "gaussian_copula"), ("mps_jitter", "ctrl_uniform"),
                  ("mps_grid", "ctrl_uniform"), ("smote", "ctrl_uniform"), ("gaussian_copula", "ctrl_uniform")]


def split_units(frame: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    """Unit = split: average over generator seeds within a split."""
    return frame.groupby(["split_seed", "generator"])[metrics].mean().reset_index()


def paired_row(units: pd.DataFrame, treatment: str, comparator: str, metric: str, family: str, label: str) -> dict:
    a = units[units.generator.eq(treatment)].set_index("split_seed")[metric]
    b = units[units.generator.eq(comparator)].set_index("split_seed")[metric]
    keys = sorted(set(a.index) & set(b.index))
    d = (a.loc[keys] - b.loc[keys]).to_numpy()
    n, sd = len(d), float(d.std(ddof=1))
    if sd > 0:
        t_stat, p = stats.ttest_rel(a.loc[keys], b.loc[keys])
        half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
    else:
        t_stat, p, half = (np.nan, 1.0 if d.mean() == 0 else 0.0, 0.0)
    w = stats.wilcoxon(d, method="exact").pvalue if np.any(d != 0) else np.nan
    return {"experiment": "PFT", "family": family, "treatment": treatment, "comparator": comparator, "metric": label, "unit": "split_seed",
            "n_units": n, "mean_treatment": a.loc[keys].mean(), "mean_comparator": b.loc[keys].mean(), "mean_difference": d.mean(),
            "difference_sd": sd, "ci95_low": d.mean() - half, "ci95_high": d.mean() + half, "t": t_stat, "df": n - 1, "p_t": p,
            "cohen_dz": d.mean() / sd if sd else np.nan, "wilcoxon_exact_p": w, "positive_differences": int((d > 0).sum()),
            "differences": ";".join(f"{x:+.6g}" for x in d), "units": ";".join(map(str, keys)), "_direction": DIRECTION[metric]}


def holm(rows: list[dict]) -> list[dict]:
    ps = np.array([r["p_t"] for r in rows], dtype=float)
    order, running = np.argsort(ps), 0.0
    adj = np.empty_like(ps)
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[idx]))
        adj[idx] = running
    for r, h in zip(rows, adj):
        r["p_holm"] = h
    return rows


def verdicts(rows: list[dict]) -> list[dict]:
    for r in rows:
        favours_treatment = r["mean_difference"] * r["_direction"] > 0
        sig = r["p_holm"] < 0.05
        r["supports_improvement"] = bool(sig and favours_treatment)
        r["supports_worsening"] = bool(sig and not favours_treatment and r["mean_difference"] != 0)
        mps_t, mps_c = r["treatment"].startswith("mps"), r["comparator"].startswith("mps")
        if not sig:
            r["statement"] = "statistically equivalent (no significant difference; no formal equivalence test)"
        elif favours_treatment:
            r["statement"] = f"{'MPS' if mps_t else r['treatment']} outperformed {r['comparator'].upper() if r['comparator'] == 'smote' else r['comparator']}"
        else:
            r["statement"] = f"{r['comparator'].upper() if r['comparator'] == 'smote' else r['comparator']} outperformed {'MPS' if mps_t else r['treatment']}"
    return rows


def track_summary(rows: list[dict], contrasts: list[tuple]) -> str:
    rel = [r for r in rows if (r["treatment"], r["comparator"]) in contrasts]
    mps_wins = [f"{r['treatment']} {r['metric']}" for r in rel if r["supports_improvement"]]
    smote_wins = [f"{r['treatment']} {r['metric']}" for r in rel if r["supports_worsening"]]
    if mps_wins and not smote_wins:
        return "MPS outperformed SMOTE (" + "; ".join(mps_wins) + ")"
    if smote_wins and not mps_wins:
        return "SMOTE outperformed MPS (" + "; ".join(smote_wins) + ")"
    if mps_wins and smote_wins:
        return "mixed: MPS outperformed on " + "; ".join(mps_wins) + " / SMOTE outperformed on " + "; ".join(smote_wins)
    return "statistically equivalent (no Holm-significant MPS-vs-SMOTE difference; not a formal equivalence test)"


def mean_sd_table(units: pd.DataFrame, metrics: list[str], gens: list[str]) -> str:
    lines = ["| generator | " + " | ".join(metrics) + " |", "|---|" + "---|" * len(metrics)]
    for g in gens:
        u = units[units.generator.eq(g)]
        if u.empty:
            continue
        lines.append(f"| {g} | " + " | ".join(f"{u[m].mean():.4f} ± {u[m].std(ddof=1):.4f}" for m in metrics) + " |")
    return "\n".join(lines)


def test_table(rows: list[dict]) -> str:
    lines = ["| family | treatment − comparator | metric | mean T | mean C | diff [95% CI] | p (t) | Wilcoxon p | Holm p | statement |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['family']} | {r['treatment']} − {r['comparator']} | {r['metric']} | {r['mean_treatment']:.4f} | {r['mean_comparator']:.4f} | "
                     f"{r['mean_difference']:+.4f} [{r['ci95_low']:+.4f}, {r['ci95_high']:+.4f}] | {r['p_t']:.3g} | {r['wilcoxon_exact_p']:.3g} | "
                     f"{r['p_holm']:.3g} | {r['statement']} |")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", type=Path, required=True)
    a = p.parse_args()
    if any((a.dir / f).exists() for f in OUT_FILES):
        raise FileExistsError(f"refusing to overwrite analysis outputs in {a.dir}")
    frozen = (HERE / "PROTOCOL.sha256").read_text().split()[0]
    if hashlib.sha256((HERE / "PROTOCOL.md").read_bytes()).hexdigest() != frozen:
        raise SystemExit("PROTOCOL.md changed after freezing")
    priv = pd.read_csv(a.dir / "per_run_privacy.csv").assign(mia_auc_dev=lambda d: (d.mia_auc - 0.5).abs())
    fid = pd.read_csv(a.dir / "per_run_fidelity.csv").assign(discriminator_auc_dev=lambda d: (d.discriminator_auc - 0.5).abs())
    tstr = pd.read_csv(a.dir / "per_run_tstr.csv")
    pm = ["dcr_median", "dcr_p5", "frac_below_rr_p5", "nndr_median", "exact_match_rate", "mia_auc", "mia_auc_dev"]
    pu = {r: split_units(priv[priv.ratio.eq(r)], pm) for r in (30, 40, 50)}

    # ---- primary endpoint
    prim = paired_row(pu[50], "mps_jitter", "smote", "dcr_median", "E_primary", "dcr_median@r50")
    prim["p_holm"] = prim["p_t"]
    verdicts([prim])
    piv = pu[50].pivot(index="split_seed", columns="generator", values="dcr_median")
    s1_count = int((piv.idxmax(axis=1) == "ctrl_uniform").sum())
    rho = float(((piv["mps_jitter"] - piv["smote"]) / (piv["ctrl_uniform"] - piv["smote"])).mean())
    primary_win = bool(prim["p_t"] < 0.05 and prim["mean_difference"] > 0 and s1_count >= 9)

    # ---- secondary families
    fam_e = []
    for t, c in (("mps_jitter", "smote"), ("mps_grid", "smote")):
        for r in (30, 40):
            fam_e.append(paired_row(pu[r], t, c, "dcr_median", "E_secondary", f"dcr_median@r{r}"))
        for m in ("dcr_p5", "frac_below_rr_p5", "nndr_median", "exact_match_rate", "mia_auc_dev"):
            fam_e.append(paired_row(pu[50], t, c, m, "E_secondary", f"{m}@r50"))
    fam_e.append(paired_row(pu[50], "mps_grid", "smote", "dcr_median", "E_secondary", "dcr_median@r50"))
    fu = split_units(fid, FIDELITY + ["unique_fraction", "silhouette", "discriminator_auc"])
    fam_d = [paired_row(fu, t, c, m, "D_fidelity", m) for t, c in (("mps_jitter", "smote"), ("mps_grid", "smote"), ("mps_jitter", "gaussian_copula"))
             for m in FIDELITY]
    fam_b = {}
    tu = {}
    for clf in ("xgboost", "logistic"):
        tu[clf] = split_units(tstr[tstr.classifier.eq(clf)], ["f1", "pr_auc", "roc_auc", "precision", "recall", "brier_score"])
        fam_b[clf] = [paired_row(tu[clf], t, c, m, f"B_tstr_{clf}", m) for t, c in TSTR_CONTRASTS for m in ("f1", "pr_auc", "roc_auc")]
    families = {"E_secondary": fam_e, "D_fidelity": fam_d, "B_tstr_xgboost": fam_b["xgboost"], "B_tstr_logistic": fam_b["logistic"]}
    for rows in families.values():
        verdicts(holm(rows))
    all_rows = [prim] + [r for rows in families.values() for r in rows]
    out = pd.DataFrame(all_rows)
    out[COLUMNS + ["statement"]].to_csv(a.dir / "paired_tests.csv", index=False)

    mps_vs_smote = [("mps_jitter", "smote"), ("mps_grid", "smote")]
    summary = {"protocol_sha256": frozen,
               "primary": {k: prim[k] for k in ("mean_treatment", "mean_comparator", "mean_difference", "ci95_low", "ci95_high", "p_t",
                                                "wilcoxon_exact_p", "cohen_dz", "positive_differences", "statement")},
               "primary_sanity": {"S1_ctrl_uniform_highest_on_splits": s1_count, "S1_required": 9, "S1_holds": s1_count >= 9,
                                  "S2_rho_mean": rho, "S2_next_to_noise": rho >= 0.8},
               "primary_mps_win": primary_win,
               "track_E_secondary": track_summary(fam_e, mps_vs_smote), "track_D": track_summary(fam_d, mps_vs_smote),
               "track_B_xgboost": track_summary(fam_b["xgboost"], mps_vs_smote), "track_B_logistic": track_summary(fam_b["logistic"], mps_vs_smote)}
    (a.dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float))

    trtr = tstr[tstr.generator.eq("trtr_real")].groupby("classifier")[["f1", "pr_auc", "roc_auc", "precision", "recall", "brier_score"]].agg(["mean", "std"])
    md = ["# Results tables (generated by analyze_pft.py)", "", "Unit = split (n = 10); each value = mean ± SD across splits of the split-level mean over generator seeds.", "",
          "## Track E: privacy, r = 50", mean_sd_table(pu[50], pm, GENS), "",
          "## Track E: dcr_median at r = 30 / 40", mean_sd_table(pu[30], ["dcr_median"], GENS), "", mean_sd_table(pu[40], ["dcr_median"], GENS), "",
          "## Track D: fidelity, r = 50", mean_sd_table(fu, FIDELITY + ["unique_fraction", "discriminator_auc", "silhouette"], GENS), "",
          "## Track B: TSTR (XGBoost, threshold 0.5)", mean_sd_table(tu["xgboost"], ["f1", "pr_auc", "roc_auc", "precision", "recall", "brier_score"], GENS), "",
          "## Track B: TSTR (logistic regression)", mean_sd_table(tu["logistic"], ["f1", "pr_auc", "roc_auc", "precision", "recall", "brier_score"], GENS), "",
          "## TRTR reference (real training data)", trtr.round(4).to_markdown(), "",
          "## Primary endpoint", test_table([prim]), "",
          f"Sanity S1: ctrl_uniform has the highest dcr_median on {s1_count}/10 splits (required >= 9). S2: rho = {rho:.3f} (>= 0.8 means next to noise).", ""]
    for name, rows in families.items():
        md += [f"## Family {name} (Holm within family)", test_table(rows), ""]
    (a.dir / "results_tables.md").write_text("\n".join(md))
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
