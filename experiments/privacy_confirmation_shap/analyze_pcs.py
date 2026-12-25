#!/usr/bin/env python3
"""Paired tests and tables for PROTOCOL.md (primary endpoint, families P1, P2, S). Refuses to overwrite outputs.

  /opt/miniconda3/bin/python -I experiments/privacy_confirmation_shap/analyze_pcs.py --dir experiments/privacy_confirmation_shap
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
COLUMNS = ["experiment", "family", "treatment", "comparator", "metric", "unit", "n_units", "mean_treatment", "mean_comparator",
           "mean_difference", "difference_sd", "ci95_low", "ci95_high", "t", "df", "p_t", "cohen_dz", "wilcoxon_exact_p",
           "positive_differences", "differences", "units", "p_holm", "supports_improvement", "supports_worsening", "statement"]
OUT = ("paired_tests.csv", "summary.json", "results_tables.md")
METHODS = ["holdout_reference", "repaired_mps", "mps_jitter", "gaussian_copula", "smote", "independent_marginal", "canonical_mps_grid"]


def paired(frame, unit, method_col, value, treatment, comparator, family, label, direction):
    a = frame[frame[method_col].eq(treatment)].set_index(unit)[value]
    b = frame[frame[method_col].eq(comparator)].set_index(unit)[value]
    keys = sorted(set(a.index) & set(b.index))
    d = (a.loc[keys] - b.loc[keys]).to_numpy(float)
    n, sd = len(d), float(d.std(ddof=1)) if len(d) > 1 else 0.0
    if sd > 0:
        t_stat, p = stats.ttest_rel(a.loc[keys], b.loc[keys])
        half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
    else:
        t_stat, p, half = np.nan, (1.0 if d.mean() == 0 else 0.0), 0.0
    w = stats.wilcoxon(d, method="exact").pvalue if np.any(d != 0) else np.nan
    return {"experiment": "PCS", "family": family, "treatment": treatment, "comparator": comparator, "metric": label, "unit": unit if isinstance(unit, str) else "+".join(unit),
            "n_units": n, "mean_treatment": float(a.loc[keys].mean()), "mean_comparator": float(b.loc[keys].mean()), "mean_difference": float(d.mean()),
            "difference_sd": sd, "ci95_low": float(d.mean() - half), "ci95_high": float(d.mean() + half), "t": t_stat, "df": n - 1, "p_t": float(p),
            "cohen_dz": float(d.mean() / sd) if sd else np.nan, "wilcoxon_exact_p": w, "positive_differences": int((d > 0).sum()),
            "differences": ";".join(f"{x:+.6g}" for x in d), "units": ";".join(map(str, keys)), "_direction": direction}


def holm(rows):
    ps = np.array([r["p_t"] for r in rows])
    order, run = np.argsort(ps), 0.0
    adj = np.empty_like(ps)
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    for r, h in zip(rows, adj):
        r["p_holm"] = float(h)
    return rows


def wording(rows):
    for r in rows:
        fav = r["mean_difference"] * r["_direction"] > 0
        sig = r["p_holm"] < 0.05
        r["supports_improvement"], r["supports_worsening"] = bool(sig and fav), bool(sig and not fav and r["mean_difference"] != 0)
        t = "MPS" if "mps" in r["treatment"] else r["treatment"]
        cmp_ = "SMOTE" if "smote" in r["comparator"] else r["comparator"]
        r["statement"] = (f"{t} outperformed {cmp_}" if sig and fav else f"{cmp_} outperformed {t}" if sig else
                          "statistically equivalent (no significant difference; no formal equivalence test)")
    return rows


def msd(frame, col, by, order):
    g = frame.groupby(by)[col]
    return {k: f"{g.mean()[k]:.4f} ± {g.std(ddof=1)[k]:.4f}" for k in order if k in g.mean().index}


def table(rows):
    out = ["| family | contrast | metric | n | mean T | mean C | diff [95% CI] | p (t) | Wilcoxon p | Holm p | statement |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['family']} | {r['treatment']} − {r['comparator']} | {r['metric']} | {r['n_units']} | {r['mean_treatment']:.4f} | {r['mean_comparator']:.4f} | "
                   f"{r['mean_difference']:+.4f} [{r['ci95_low']:+.4f}, {r['ci95_high']:+.4f}] | {r['p_t']:.3g} | {r['wilcoxon_exact_p']:.3g} | {r['p_holm']:.3g} | {r['statement']} |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, required=True)
    a = ap.parse_args()
    if any((a.dir / f).exists() for f in OUT):
        raise FileExistsError("refusing to overwrite analysis outputs")
    frozen = (HERE / "PROTOCOL.sha256").read_text().split()[0]
    if hashlib.sha256((HERE / "PROTOCOL.md").read_bytes()).hexdigest() != frozen:
        raise SystemExit("PROTOCOL.md changed after freezing")
    dist = pd.read_csv(a.dir / "per_run_privacy_distance.csv").assign(mia_auc_dev=lambda d: (d.mia_auc - 0.5).abs())
    att = pd.read_csv(a.dir / "per_run_privacy_attack.csv")
    shp = pd.read_csv(a.dir / "per_run_shap.csv")
    unit = ["split_seed", "seed"]
    for f in (dist, att):
        f["run"] = f.split_seed.astype(str) + "_" + f.seed.astype(str)

    prim = paired(att, "run", "method", "attack_auc", "repaired_mps", "smote", "primary", "model_attack_auc", -1)
    prim["p_holm"] = prim["p_t"]
    wording([prim])
    split_level = att.groupby(["split_seed", "method"])[["attack_auc"]].mean().reset_index()
    sens = paired(split_level, "split_seed", "method", "attack_auc", "repaired_mps", "smote", "primary_sensitivity_split_level", "model_attack_auc", -1)
    sens["p_holm"] = sens["p_t"]
    wording([sens])

    p1 = [paired(dist, "run", "method", m, "repaired_mps", "smote", "P1", m, d) for m, d in
          (("dcr_median", 1), ("dcr_p5", 1), ("frac_below_rr_p5", -1), ("exact_match_rate", -1), ("mia_auc_dev", -1), ("nndr_median", 1))]
    p2 = [paired(att, "run", "method", "attack_auc", "mps_jitter", "smote", "P2", "model_attack_auc", -1),
          paired(att, "run", "method", "attack_tpr_at_1pct_fpr", "mps_jitter", "smote", "P2", "model_attack_tpr_at_1pct_fpr", -1),
          paired(att, "run", "method", "attack_tpr_at_1pct_fpr", "repaired_mps", "smote", "P2", "model_attack_tpr_at_1pct_fpr", -1)]
    su = shp.groupby(["split_seed", "model"])[["attribution_distance_vs_original", "kendall_tau_vs_original"]].mean().reset_index()
    s_rows = []
    for kind, pre in (("augmentation", "+"), ("tstr", "tstr_")):
        for t in ("mps_jitter", "repaired_mps"):
            for m, d in (("attribution_distance_vs_original", -1), ("kendall_tau_vs_original", 1)):
                s_rows.append(paired(su, "split_seed", "model", m, pre + t, pre + "smote", "S", f"{m} ({kind})", d))
    # split-level P1/P2 sensitivity (descriptive)
    dist_s = dist.groupby(["split_seed", "method"]).mean(numeric_only=True).reset_index()
    att_s = att.groupby(["split_seed", "method"]).mean(numeric_only=True).reset_index()
    sens_rows = [paired(dist_s, "split_seed", "method", m, "repaired_mps", "smote", "P1_sensitivity_split_level", m, d)
                 for m, d in (("dcr_median", 1), ("frac_below_rr_p5", -1), ("mia_auc_dev", -1))] + \
                [paired(att_s, "split_seed", "method", "attack_auc", "mps_jitter", "smote", "P2_sensitivity_split_level", "model_attack_auc", -1)]
    for fam in (p1, p2, s_rows, sens_rows):
        wording(holm(fam))
    rows = [prim, sens] + p1 + p2 + s_rows + sens_rows
    pd.DataFrame(rows)[COLUMNS].to_csv(a.dir / "paired_tests.csv", index=False)

    def fam_verdict(fam):
        imp = [r["metric"] for r in fam if r["supports_improvement"]]
        wor = [r["metric"] for r in fam if r["supports_worsening"]]
        if imp and not wor:
            return "MPS outperformed SMOTE on " + "; ".join(imp) + (f" (not significant: {len(fam) - len(imp)} of {len(fam)})" if len(imp) < len(fam) else "")
        if wor and not imp:
            return "SMOTE outperformed MPS on " + "; ".join(wor)
        if imp and wor:
            return "mixed: MPS on " + "; ".join(imp) + " / SMOTE on " + "; ".join(wor)
        return "statistically equivalent (no Holm-significant difference)"

    summary = {"protocol_sha256": frozen, "primary": {k: prim[k] for k in ("mean_treatment", "mean_comparator", "mean_difference", "ci95_low", "ci95_high", "p_t", "wilcoxon_exact_p", "positive_differences", "n_units", "statement")},
               "primary_split_level_sensitivity": {k: sens[k] for k in ("mean_difference", "ci95_low", "ci95_high", "p_t", "wilcoxon_exact_p", "n_units", "statement")},
               "P1": fam_verdict(p1), "P2": fam_verdict(p2), "S": fam_verdict(s_rows)}
    (a.dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float))

    am = att.groupby("method")[["attack_auc", "attack_tpr_at_1pct_fpr", "perm_auc", "perm_tpr_at_1pct_fpr"]]
    pt = ["| method | median DCR | DCR p5 | near-copy rate | exact-match rate | NNDR | distance-MIA AUC | **model-attack AUC** | attack TPR@1%FPR | permuted-label AUC (chance) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for m in METHODS:
        dm, at = dist[dist.method.eq(m)], att[att.method.eq(m)]
        f = lambda s: f"{s.mean():.4f} ± {s.std(ddof=1):.4f}"  # noqa: E731
        mia = "n/a (these rows are the non-members)" if m == "holdout_reference" else f(dm.mia_auc)
        pt.append(f"| {m} | {f(dm.dcr_median)} | {f(dm.dcr_p5)} | {f(dm.frac_below_rr_p5)} | {f(dm.exact_match_rate)} | {f(dm.nndr_median)} | {mia} | "
                  f"{f(at.attack_auc)} | {f(at.attack_tpr_at_1pct_fpr)} | {f(at.perm_auc)} |")
    imp_cols = [c for c in shp if c.startswith("mean_abs_shap_")]
    g3 = shp[shp.split_seed.isin([42, 102, 256])]
    imp10 = shp.groupby("model")[imp_cols + ["attribution_distance_vs_original", "kendall_tau_vs_original", "test_roc_auc"]].mean()
    imp3 = g3.groupby("model")[imp_cols + ["attribution_distance_vs_original", "kendall_tau_vs_original", "test_roc_auc"]].mean()
    md = ["# Generated tables (analyze_pcs.py)", "", "## Privacy (design B1; 9 runs; mean ± SD)", "\n".join(pt), "",
          "## Primary endpoint", table([prim]), "", "Split-level sensitivity (n = 3):", table([sens]), "",
          "## Family P1", table(p1), "", "## Family P2", table(p2), "", "## Family S", table(s_rows), "",
          "## Split-level sensitivity (descriptive)", table(sens_rows), "",
          "## SHAP global importance and distances (10 splits; +repaired_mps / tstr_repaired_mps rows use 3 splits)", imp10.round(4).to_markdown(), "",
          "## SHAP, splits 42/102/256 only (all models on the same 3 splits)", imp3.round(4).to_markdown(), ""]
    (a.dir / "results_tables.md").write_text("\n".join(md))
    print(json.dumps(summary, indent=1, default=float))
    print("\n".join(pt))


if __name__ == "__main__":
    main()
