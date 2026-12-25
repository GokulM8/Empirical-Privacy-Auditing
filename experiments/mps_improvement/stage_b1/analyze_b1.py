#!/usr/bin/env python3
"""Stage B1 step 8: per-run, per-split and across-split tables, the combination rule and the promotion gate.

All decisions follow PLAN.md and use only the quantities it names:
  retention (section 4)          stop-row NLL of each individual arm against R0 (R4 on the pushed-forward grid NLL)
  gate-candidate choice (sec. 4) lowest mean stop-row NLL among the --gate-pool arms (ties within 0.005 -> smaller D)
  promotion gate (section 7)     assess rows, G1-G8, margin 0.01, applied to that one candidate only
Assess-row numbers for every other arm are descriptive. Writes to a new directory; refuses a non-empty one.

  /opt/miniconda3/bin/python -I experiments/mps_improvement/stage_b1/analyze_b1.py --runs <dir> [<dir> ...] \
      --tests-log <pytest log> --output experiments/mps_improvement/stage_b1/analysis_<date> [--gate-pool C_D16 C_D32 C_D64]
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import b1_common as c  # noqa: E402

FEATURES = c.CONTINUOUS_FEATURES
BOOTSTRAP = 2000
DEFECT_FIXES = {"R2", "R4"}  # PLAN.md section 4, rule 3: documented defects in scope


def load(dirs: list[Path]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    runs, quality, enc, ll = [], [], [], {}
    for d in dirs:
        runs.append(pd.read_csv(d / "runs.csv").assign(source_dir=d.name))
        quality.append(pd.read_csv(d / "synthetic_quality.csv"))
        enc.append(pd.read_csv(d / "encoding_diagnostics.csv").assign(source_dir=d.name))
        for f in (d / "runs").glob("*/*/loglik.npz"):
            arm, key = f.parent.parent.name, f.parent.name
            ll[(arm, int(key.split("_")[0][1:]), int(key.split("_g")[1]))] = dict(np.load(f))
    runs = pd.concat(runs, ignore_index=True)
    if runs.duplicated(["candidate", "split_seed", "generator_seed"]).any():
        raise ValueError("duplicate candidate names across run directories")
    return runs, pd.concat(quality, ignore_index=True), pd.concat(enc, ignore_index=True), ll


def run_checks(runs: pd.DataFrame, quality: pd.DataFrame) -> pd.DataFrame:
    q = quality.set_index(["candidate", "split_seed", "generator_seed", "source"])
    out = runs.copy()
    rows = []
    for _, r in out.iterrows():
        key = (r.candidate, r.split_seed, r.generator_seed)
        mps, ctrl = q.loc[key + ("mps",)], q.loc[key + ("ctrl_marginal_fit_rows",)]
        g6 = {f"g6_tv_{f}": bool(mps[f"tv_levels_vs_assess_{f}"] <= ctrl[f"tv_levels_vs_assess_{f}"] + 0.02) for f in FEATURES}
        g6["g6_corr"] = bool(mps["vs_assess_mean_abs_correlation_difference"] <= ctrl["vs_assess_mean_abs_correlation_difference"] + 0.01)
        g6["g6_copies"] = bool(mps["exact_raw_copies_of_fit_rows"] <= ctrl["exact_raw_copies_of_fit_rows"] + 0.01 * mps["n_synthetic"])
        observed = [r[col] for col in r.index if col.startswith("synthetic_") and col.endswith("_all_observed_values") and not pd.isna(r[col])]
        g6["g6_valid_decoded"] = bool(all(mps[f"vs_fit_{f}_within_training_range"] for f in FEATURES) and r.sampled_invalid_states == 0
                                      and all(bool(v) for v in observed))
        g2 = bool(r.probs_finite and r.cores_finite and r.all_losses_finite and r.all_grads_finite and abs(r.probs_sum_minus_1) <= 1e-9
                  and math.isfinite(r.log_Z_selected))
        g3 = bool(r.selected_epoch >= 1 and r.relative_param_drift >= 0.01 and r.assess_nll <= r.init_assess_nll - 0.01)
        rows.append({"g2_numerically_clean": g2, "g3_learns": g3, **g6, "g6_all": all(g6.values()),
                     "mps_unique_cell_fraction": mps["unique_cell_fraction"], "ctrl_unique_cell_fraction": ctrl["unique_cell_fraction"],
                     "mps_exact_copies": mps["exact_raw_copies_of_fit_rows"], "mps_median_nn_distance": mps["median_nn_distance_to_fit_std"],
                     "mps_near_copy_fraction": mps["near_copy_fraction_nn_lt_0.01sd"], "mps_mean_abs_corr_diff": mps["vs_assess_mean_abs_correlation_difference"],
                     "ctrl_mean_abs_corr_diff": ctrl["vs_assess_mean_abs_correlation_difference"], "mps_mmd": mps["vs_assess_rbf_mmd_squared_standardized"],
                     **{f"mps_tv_{f}": mps[f"tv_levels_vs_assess_{f}"] for f in FEATURES}})
    return pd.concat([out.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def split_summary(table: pd.DataFrame, ll: dict) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(c.PARTITION_SEED)
    for (cand, split), g in table.groupby(["candidate", "split_seed"]):
        diffs = np.mean([-ll[(cand, split, s)]["assess"] + ll[(cand, split, s)]["marginal_assess"] for s in g.generator_seed], axis=0)
        boot = np.array([diffs[rng.integers(0, len(diffs), len(diffs))].mean() for _ in range(BOOTSTRAP)])
        rows.append({"candidate": cand, "split_seed": split, "n_seeds": len(g), "assess_delta_mean": g.assess_minus_marginal.mean(),
                     "assess_delta_seed_sd": g.assess_minus_marginal.std(ddof=1), "assess_delta_min": g.assess_minus_marginal.min(),
                     "assess_delta_max": g.assess_minus_marginal.max(), "assess_delta_row_bootstrap_ci_low": float(np.quantile(boot, 0.025)),
                     "assess_delta_row_bootstrap_ci_high": float(np.quantile(boot, 0.975)), "stop_delta_mean": g.stop_minus_marginal.mean(),
                     "stop_nll_mean": g.stop_nll.mean(), "grid_stop_nll_mean": g.grid_stop_nll.mean(), "assess_nll_mean": g.assess_nll.mean(),
                     "grid_assess_nll_mean": g.grid_assess_nll.mean(), "marginal_assess_nll": g.marginal_assess_nll.iloc[0],
                     "selected_epoch_mean": g.selected_epoch.mean(), "selected_epoch_max": g.selected_epoch.max(),
                     "seconds_mean": g.seconds.mean(), "peak_rss_gb_max": g.peak_rss_gb.max()})
    return pd.DataFrame(rows)


def across_splits(per_split: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cand, g in per_split.groupby("candidate"):
        x = g.assess_delta_mean.to_numpy()
        half = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else math.nan
        rows.append({"candidate": cand, "n_splits": len(x), "assess_delta_mean_of_split_means": x.mean(), "assess_delta_sd_of_split_means": x.std(ddof=1),
                     "t_ci_low_df2_uninformative": x.mean() - half, "t_ci_high_df2_uninformative": x.mean() + half,
                     "splits_with_delta_le_-0.01": int((x <= -c.GATE_MARGIN).sum()), "stop_nll_mean": g.stop_nll_mean.mean()})
    return pd.DataFrame(rows)


def retention(per_split: pd.DataFrame, table: pd.DataFrame) -> dict:
    """PLAN.md section 4 rules 1-3 on stop rows; each individual arm against R0."""
    base = per_split[per_split.candidate.eq("R0")].set_index("split_seed")
    out = {}
    for arm in ("R1", "R2", "R3", "R4"):
        g = per_split[per_split.candidate.eq(arm)].set_index("split_seed")
        if g.empty:
            continue
        metric = "grid_stop_nll_mean" if arm == "R4" else "stop_nll_mean"
        diff = (g[metric] - base[metric]).to_dict()
        valid = bool(table[table.candidate.eq(arm)].g2_numerically_clean.all())
        no_worse = all(d <= 0.01 for d in diff.values())
        improves = sum(d <= -0.01 for d in diff.values()) >= 2
        out[arm] = {"metric": metric, "stop_diff_vs_R0_by_split": diff, "rule1_numerically_valid": valid, "rule2_no_split_worse_than_0.01": no_worse,
                    "rule3_improves_0.01_on_2_of_3": improves, "rule3_documented_defect_fix": arm in DEFECT_FIXES,
                    "retained": bool(valid and no_worse and (improves or arm in DEFECT_FIXES))}
    return out


def gate(table: pd.DataFrame, per_split: pd.DataFrame, enc: pd.DataFrame, pool: list[str], tests: dict) -> dict:
    stop = per_split[per_split.candidate.isin(pool)].groupby("candidate").stop_nll_mean.mean()
    dims = table.drop_duplicates("candidate").set_index("candidate").bond_dim
    order = sorted(stop.index, key=lambda k: (stop[k], dims[k]))
    best = order[0]
    close = [k for k in order if stop[k] - stop[best] <= 0.005]
    chosen = min(close, key=lambda k: dims[k])
    g = table[table.candidate.eq(chosen)]
    s = per_split[per_split.candidate.eq(chosen)]
    encoding = g.cfg_encoding.iloc[0]
    e = enc[enc.encoding.eq(encoding)]
    g7 = bool(e.push_forward_equals_grid_encoding.all() and (encoding != "r4" or (e[["HbA1c_level_reconstruction_max_abs", "blood_glucose_level_reconstruction_max_abs"]] == 0).all().all()))
    checks = {"G1_tests_pass": tests["passed"] and tests["failed"] == 0,
              "G2_numerically_clean_all_runs": bool(g.g2_numerically_clean.all()),
              "G3_learns_all_runs": bool(g.g3_learns.all()),
              "G4_seed_mean_delta_le_-0.01_every_split": bool((s.assess_delta_mean <= -c.GATE_MARGIN).all()),
              "G5_every_run_delta_lt_0": bool((g.assess_minus_marginal < 0).all()),
              "G6_quality_all_runs": bool(g.g6_all.all()),
              "G7_encoding_verified": g7,
              "G8_cost_documented": bool(g.seconds.notna().all() and g.peak_rss_gb.notna().all())}
    return {"pool_stop_nll_mean": stop.to_dict(), "chosen_by_stop_rows": chosen, "chosen_config": {k[4:]: g[k].iloc[0] for k in g if k.startswith("cfg_")},
            "checks": checks, "passed": all(checks.values()),
            "per_split_delta": s.set_index("split_seed").assess_delta_mean.to_dict(), "per_run_delta": {f"s{a}_g{b}": v for (a, b), v in g.set_index(["split_seed", "generator_seed"]).assess_minus_marginal.items()}}


def parse_tests(path: Path) -> dict:
    text = Path(path).read_text()
    passed = re.findall(r"(\d+) passed", text)
    failed = re.findall(r"(\d+) failed", text)
    return {"passed": int(passed[-1]) if passed else 0, "failed": int(failed[-1]) if failed else 0, "log": str(path)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--tests-log", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gate-pool", nargs="*", default=[])
    args = parser.parse_args()
    out = c.ensure_new_output_dir(args.output)
    runs, quality, enc, ll = load(args.runs)
    table = run_checks(runs, quality)
    table.to_csv(out / "b1_results_table.csv", index=False)
    per_split = split_summary(table, ll)
    per_split.to_csv(out / "per_split_summary.csv", index=False)
    across = across_splits(per_split)
    across.to_csv(out / "across_split_summary.csv", index=False)
    tests = parse_tests(args.tests_log)
    result = {"inputs": [str(p) for p in args.runs], "tests": tests, "retention": retention(per_split, table),
              "gate_margin": c.GATE_MARGIN, "bootstrap_resamples": BOOTSTRAP, "bootstrap_seed": c.PARTITION_SEED,
              "note": "development-stage screening on 3 overlapping splits; not independent replication"}
    if args.gate_pool:
        result["gate"] = gate(table, per_split, enc, args.gate_pool, tests)
    c.write_json(out / "analysis.json", result)
    c.write_json(out / "output_sha256.json", {p.name: c.sha256_file(p) for p in sorted(out.iterdir()) if p.is_file() and p.name != "output_sha256.json"})
    pd.set_option("display.width", 250)
    print(per_split[["candidate", "split_seed", "assess_delta_mean", "assess_delta_seed_sd", "assess_delta_row_bootstrap_ci_low",
                     "assess_delta_row_bootstrap_ci_high", "stop_nll_mean", "grid_stop_nll_mean", "selected_epoch_max"]].round(4).to_string(index=False))
    print(json.dumps({k: v for k, v in result.items() if k in ("retention", "gate")}, indent=1, default=str))


if __name__ == "__main__":
    main()
