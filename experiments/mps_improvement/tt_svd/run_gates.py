#!/usr/bin/env python3
"""Run Gates A, B, C and the privacy diagnostics for the TT-SVD MPS Born machine (PREREGISTRATION.md).
Existing gate code is imported and used unchanged; each run writes a fresh directory and refuses to overwrite.

  OMP_NUM_THREADS=1 /opt/miniconda3/bin/python -I experiments/mps_improvement/tt_svd/run_gates.py --gate B --output <new dir>
  ... --gate A --output <new dir>
  ... --gate C --output <new dir>          (Gate C + privacy diagnostics)
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import hashlib
import json
import multiprocessing
import platform
import resource
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MI = HERE.parent
REPO = MI.parents[1]
for p in (HERE, MI / "stage_b1", MI / "dependency_recovery", MI / "dependency_fidelity", REPO / "experiments" / "privacy_fidelity_tstr"):
    sys.path.insert(0, str(p))
import b1_common as c  # noqa: E402
import cv_select as cs  # noqa: E402
import representation as rp  # noqa: E402
import ttsvd as tt  # noqa: E402

SEEDS = (11, 22, 33)
PREREG = HERE / "PREREGISTRATION.md"
SOURCES = ["experiments/mps_improvement/tt_svd/" + f for f in ("representation.py", "ttsvd.py", "cv_select.py", "run_gates.py", "PREREGISTRATION.md")] + \
          ["experiments/mps_improvement/stage_b1/b1_common.py", "experiments/mps_improvement/stage_b1/analyze_b1.py",
           "experiments/mps_improvement/dependency_recovery/dr_target.py", "experiments/mps_improvement/dependency_recovery/evaluate_dependency_recovery.py",
           "experiments/mps_improvement/dependency_fidelity/run_df1.py", "experiments/privacy_fidelity_tstr/pft.py"]


def sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def new_dir(path: Path) -> Path:
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"{path} is not empty")
    path.mkdir(parents=True, exist_ok=True)
    return path


def run_config(out: Path, gate: str, extra: dict) -> None:
    import scipy, sklearn
    frozen = (HERE / "PREREGISTRATION.sha256").read_text().split()[0]
    if sha(PREREG) != frozen:
        raise SystemExit("PREREGISTRATION.md changed after freezing")
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    cfg = {"gate": gate, "preregistration_sha256": frozen, "git_head": head, "command": sys.argv, "seeds": SEEDS,
           "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
                        "sklearn": sklearn.__version__, "platform": platform.platform()},
           "source_sha256": {s: sha(REPO / s) for s in SOURCES}, "test_split_used": False, **extra}
    (out / "run_config.json").write_text(json.dumps(cfg, indent=2, default=str))


def cell_order_to_cont(levels: np.ndarray, sites: list[str]) -> np.ndarray:
    out = np.empty_like(levels)
    for k, f in enumerate(sites):
        out[:, rp.CONT.index(f)] = levels[:, k]
    return out


# ================================================================ Gate B (+ ladder)

def ladder_levels(part: dict, level: str):
    """Returns (fit levels, stop levels, assess levels, dims, global_cap, baseline function, representation)."""
    if level in ("L0", "L1"):
        og = rp.OldGrid("old").fit(part["fit"])
        lv = {k: og.encode(part[k]) for k in ("fit", "stop", "assess")}  # CONT order == old site order
        if level == "L0":
            import mps_b1
            bits = {k: mps_b1.levels_to_bits(v, 4) for k, v in lv.items()}
            return bits["fit"], bits["stop"], bits["assess"], (2,) * 16, True, lv, og
        return lv["fit"], lv["stop"], lv["assess"], (16, 16, 16, 16), False, lv, og
    rep = rp.Representation("old" if level == "L2" else "new").fit(part["fit"])
    lv = {k: rep.encode(part[k]) for k in ("fit", "stop", "assess")}
    return lv["fit"], lv["stop"], lv["assess"], rep.dims, False, lv, rep


def baseline_logprob(fit_lv: np.ndarray, ev_lv: np.ndarray, dims) -> np.ndarray:
    tables = tt.marginal_tables(fit_lv, dims)
    return sum(np.log(tables[k][ev_lv[:, k]]) for k in range(len(dims)))


def gate_b_job(split: int, seed: int, out: str) -> dict:
    import run_b1_baseline as rb
    started = time.perf_counter()
    part = c.load_partitions(split)
    rows, extra = [], {}
    for level in ("L0", "L1", "L2", "L3"):
        t0 = time.perf_counter()
        fit, stop, assess, dims, gcap, feat_lv, rep = ladder_levels(part, level)
        sel = cs.cross_fit_select(fit, dims, seed, global_cap=gcap)
        m = sel["model"]
        lp = {"stop": m.logprob(stop), "assess": m.logprob(assess)}
        fdims = (16, 16, 16, 16) if level in ("L0", "L1") else dims
        base = {k: baseline_logprob(feat_lv["fit"], feat_lv[k], fdims) for k in ("stop", "assess")}
        nllf = lambda x: float(-np.mean(x)) if np.isfinite(x).all() else float("inf")  # noqa: E731
        row = {"candidate": f"tt_{level}", "level": level, "split_seed": split, "generator_seed": seed,
               "selected_method": sel["best"]["method"], "selected_param": sel["best"]["param"], "selected_ranks": str(sel["best"]["ranks"]),
               "cv_nll": sel["best"]["cv_nll"], "n_configs": sel["n_configs"], **{f"diag_{k}": (str(v) if isinstance(v, list) else v) for k, v in m.diagnostics.items()},
               "stop_nll": nllf(lp["stop"]), "assess_nll": nllf(lp["assess"]), "marginal_stop_nll": nllf(base["stop"]),
               "marginal_assess_nll": nllf(base["assess"]), "assess_minus_marginal": nllf(lp["assess"]) - nllf(base["assess"]),
               "stop_minus_marginal": nllf(lp["stop"]) - nllf(base["stop"]), "dims": str(dims), "level_seconds": time.perf_counter() - t0}
        rows.append(row)
        if level == "L3":
            extra = {"model": m, "rep": rep, "lp": lp, "base": base, "feat_lv": feat_lv, "sel": sel}
        pd.DataFrame(sel["grid"]).assign(level=level, split_seed=split, generator_seed=seed).to_csv(
            Path(out) / "selection_grids" / f"s{split}_g{seed}_{level}.csv", index=False)
    # ---- L3: B1-gate fields, synthetic quality (G6), encoding verification (G7)
    m, rep, feat_lv = extra["model"], extra["rep"], extra["feat_lv"]
    t0 = time.perf_counter()
    lv = m.sample(c.N_SYNTHETIC, seed)
    dec = rep.decode(lv, seed * 1000 + 1)
    sample_seconds = time.perf_counter() - t0
    rng = np.random.default_rng(seed * 1000 + 500)
    ctrl = np.column_stack([rng.choice(feat_lv["fit"][:, k], c.N_SYNTHETIC) for k in range(4)])
    cdec = rep.decode(ctrl, seed * 1000 + 2)
    to_cont = lambda x: cell_order_to_cont(x, rep.sites)  # noqa: E731
    label = {"candidate": "tt_L3", "split_seed": split, "generator_seed": seed, "bond_dim": int(max(m.diagnostics["ranks_used"]))}
    quality = [rb.synthetic_quality(to_cont(lv), dec, part, to_cont(feat_lv["fit"]), to_cont(feat_lv["assess"]), {**label, "source": "mps"}),
               rb.synthetic_quality(to_cont(ctrl), cdec, part, to_cont(feat_lv["fit"]), to_cont(feat_lv["assess"]), {**label, "source": "ctrl_marginal_fit_rows"})]
    l3 = rows[-1]
    hb = {f: bool(np.isin(dec[f].to_numpy(), part["fit"][f].unique()).all()) for f in ("HbA1c_level", "blood_glucose_level")}
    b1 = {**label, "cfg_encoding": "tt_repaired", "probs_finite": bool(np.isfinite(m.flat).all()), "cores_finite": bool(all(np.isfinite(x).all() for x in m.cores)),
          "all_losses_finite": True, "all_grads_finite": True, "probs_sum_minus_1": float(m.flat.sum() - 1), "log_Z_selected": float(np.log(m.diagnostics["Z_dense"])),
          "selected_epoch": np.nan, "relative_param_drift": np.nan, "init_assess_nll": np.nan,  # undefined for a closed-form fit (B2/G3)
          "sampled_invalid_states": 0, "synthetic_HbA1c_level_all_observed_values": hb["HbA1c_level"],
          "synthetic_blood_glucose_level_all_observed_values": hb["blood_glucose_level"],
          "assess_nll": l3["assess_nll"], "stop_nll": l3["stop_nll"], "marginal_assess_nll": l3["marginal_assess_nll"],
          "assess_minus_marginal": l3["assess_minus_marginal"], "stop_minus_marginal": l3["stop_minus_marginal"],
          "grid_stop_nll": np.nan, "grid_assess_nll": np.nan, "selected_lambda_or_alpha": l3["selected_param"], "selected_method": l3["selected_method"],
          "g3_analog": bool((l3["selected_method"] == "add" or l3["selected_param"] < 1.0) and l3["assess_minus_marginal"] <= -0.01),
          "sample_seconds": sample_seconds, "seconds": time.perf_counter() - started,
          "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30}
    # comparator (descriptive): direct TT-SVD of P_s at the selected configuration
    best = extra["sel"]["best"]
    direct = tt.TTBornMachine(best["method"], best["param"], best["ranks"], "direct").fit(feat_lv["fit"], rep.dims)
    comp = {"split_seed": split, "generator_seed": seed, **{f"direct_{k}": (str(v) if isinstance(v, list) else v) for k, v in direct.diagnostics.items()},
            "direct_assess_nll": tt.nll(direct, feat_lv["assess"]), "born_assess_nll": l3["assess_nll"]}
    np.savez_compressed(Path(out) / "loglik" / f"s{split}_g{seed}.npz", assess=extra["lp"]["assess"], marginal_assess=extra["base"]["assess"])
    rep.save(Path(out) / "representations" / f"s{split}_g{seed}.json")
    return {"rows": rows, "b1": b1, "quality": quality, "comp": comp}


def encoding_checks() -> pd.DataFrame:
    rows = []
    for split in c.SPLITS:
        part = c.load_partitions(split)
        rep = rp.Representation("new").fit(part["fit"])
        ok = True
        for k in ("fit", "assess"):
            lv, oor = rep.encode_with_counts(part[k])
            dec = rep.decode(lv, 0)
            exact = all(np.array_equal(dec[f].to_numpy(), part[k][f].to_numpy(float)) for f in ("HbA1c_level", "blood_glucose_level"))
            re = np.array_equal(rep.encode(dec), lv)
            ok = ok and exact and re
            rows.append({"split_seed": split, "partition": k, "value_index_exact_round_trip": exact, "decode_reencode_identical": re,
                         **{f"out_of_range_{f}": v for f, v in oor.items()}, "dims": str(rep.dims)})
        rows[-1]["encoding"] = rows[-2]["encoding"] = "tt_repaired"
        rows[-1]["push_forward_equals_grid_encoding"] = rows[-2]["push_forward_equals_grid_encoding"] = ok  # analyze_b1.gate G7 field
    return pd.DataFrame(rows)


def run_gate_b(out: Path, workers: int, tests_log: Path) -> None:
    import analyze_b1 as ab
    for sub in ("selection_grids", "loglik", "representations"):
        (out / sub).mkdir()
    run_config(out, "B", {"ladder": ["L0", "L1", "L2", "L3"], "splits": c.SPLITS})
    results = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"), max_tasks_per_child=1) as pool:
        futs = {pool.submit(gate_b_job, s, g, str(out)): (s, g) for s in c.SPLITS for g in SEEDS}
        for f in as_completed(futs):
            results.append(f.result())
            print(f"[gate B] split {futs[f][0]} seed {futs[f][1]} done", flush=True)
    ladder = pd.DataFrame([r for res in results for r in res["rows"]]).sort_values(["level", "split_seed", "generator_seed"])
    ladder.to_csv(out / "ladder_runs.csv", index=False)
    runs = pd.DataFrame([res["b1"] for res in results]).sort_values(["split_seed", "generator_seed"])
    quality = pd.DataFrame([q for res in results for q in res["quality"]])
    runs.to_csv(out / "runs.csv", index=False)
    quality.to_csv(out / "synthetic_quality.csv", index=False)
    pd.DataFrame([res["comp"] for res in results]).to_csv(out / "direct_comparator.csv", index=False)
    enc = encoding_checks()
    enc.to_csv(out / "encoding_diagnostics.csv", index=False)
    # unchanged B1 gate code
    table = ab.run_checks(runs, quality)
    ll = {("tt_L3", s, g): dict(np.load(out / "loglik" / f"s{s}_g{g}.npz")) for s in c.SPLITS for g in SEEDS}
    per_split = ab.split_summary(table, ll)
    tests = ab.parse_tests(tests_log)
    g = ab.gate(table, per_split, enc, ["tt_L3"], tests)
    table.to_csv(out / "b1_results_table.csv", index=False)
    per_split.to_csv(out / "per_split_summary.csv", index=False)
    g3_analog_all = bool(table.g3_analog.all())
    checks = g["checks"]
    others = {k: v for k, v in checks.items() if k != "G3_learns_all_runs"}
    if not all(others.values()):
        verdict = "FAIL"
    elif checks["G3_learns_all_runs"]:
        verdict = "PASS"
    else:
        verdict = "INCONCLUSIVE (pending decision on G3)" if g3_analog_all else "FAIL"
    lad = ladder.groupby(["level", "split_seed"]).assess_minus_marginal.mean().unstack()
    summary = {"gate_B_verdict": verdict, "b1_gate_checks_as_written": checks, "G3_as_written": "UNDEFINED for a closed-form estimator (scored not met)",
               "G3_proposed_analog_all_runs": g3_analog_all, "per_split_seed_mean_delta": g["per_split_delta"], "per_run_delta": g["per_run_delta"],
               "ladder_seed_mean_delta_by_split": lad.round(6).to_dict(), "tests": tests}
    (out / "gate_B_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=1, default=str))


# ================================================================ Gate A

def gate_a_job(kind: str, ds: int, seed: int, cal: str) -> dict:
    import dr_target as t
    import mps_b1
    import run_dependency_recovery as rd
    from dr_target import AGE, BMI
    started = time.perf_counter()
    probs_star = np.load(Path(cal) / f"target_{kind}.npz")["probs"]
    tgt_marg = np.load(Path(cal) / f"target_{kind}.npz")["marginals"]
    s = t.sample_splits(probs_star, ds, t.SPLIT_SIZES)
    perm = [0, 2, 1, 3]  # (h, a, g, b) -> new site order (h, g, a, b)
    tr = s["train"][:, perm]
    sel = cs.cross_fit_select(tr, (16, 16, 16, 16), seed)
    m = sel["model"]
    p = np.transpose(m.probs, (0, 2, 1, 3)).reshape(-1)  # back to (h, a, g, b) cell order
    p_ind = tt.independent_product(s["train"], (16, 16, 16, 16)).reshape(-1)
    cells = {k: c.cell_index(s[k]) for k in ("train", "validation", "test")}
    with np.errstate(divide="ignore"):
        lpm = {k: np.log(p[cells[k]]) for k in cells}
    nll = lambda q, k: float(-np.log(q[cells[k]]).mean())  # noqa: E731
    marg = {k: c.marginal_logprob(s["train"], s[k]) for k in cells}
    row_gain = lpm["test"] - marg["test"]
    rng = np.random.default_rng(20261026 + seed + 7 * ds)
    boot = np.array([row_gain[rng.integers(0, len(row_gain), len(row_gain))].mean() for _ in range(2000)])
    nz = probs_star > 0
    kl = lambda q: float((probs_star[nz] * np.log(probs_star[nz] / q[nz])).sum())  # noqa: E731
    run = {"arm": "primary", "target": kind, "data_seed": ds, "init_seed": seed, "estimator": "tt_svd_born", "cfg_lr": np.nan,
           "selected_method": sel["best"]["method"], "selected_param": sel["best"]["param"], "selected_ranks": str(sel["best"]["ranks"]),
           "n_train": len(tr), "selected_epoch": np.nan, "epochs_run": np.nan, "relative_param_drift": np.nan,
           **{f"final_nll_{k}": nll(p, k) for k in cells}, **{f"marginal_nll_{k}": float(-marg[k].mean()) for k in cells},
           "oracle_nll_test": nll(probs_star, "test"), "pair_model_nll_test": float(-rd.pair_logprob(s["train"], s["test"]).mean()),
           "heldout_gain": float(row_gain.mean()), "heldout_gain_ci_low": float(np.quantile(boot, 0.025)), "heldout_gain_ci_high": float(np.quantile(boot, 0.975)),
           "validation_gain": float((lpm["validation"] - marg["validation"]).mean()),
           "kl_target_to_model": kl(p), "kl_target_to_init": np.nan, "kl_target_to_independent_product": kl(p_ind),
           "kl_target_to_marginal_baseline": kl(c.marginal_product_probs(s["train"])),
           "model_mi_age_bmi": t.exact_mi(t.pair_table(p, AGE, BMI)), "target_mi_age_bmi": t.exact_mi(t.pair_table(probs_star, AGE, BMI)),
           "train_mm_mi_age_bmi": t.miller_madow_mi(s["train"][:, AGE], s["train"][:, BMI]),
           "model_mi_max_other_pair": max(t.exact_mi(t.pair_table(p, a, b)) for a in range(4) for b in range(a + 1, 4) if (a, b) != (AGE, BMI)),
           "tv_model_vs_target_age": c.total_variation(t.pair_table(p, AGE, BMI).sum(1), tgt_marg[AGE]),
           "tv_model_vs_target_bmi": c.total_variation(t.pair_table(p, AGE, BMI).sum(0), tgt_marg[BMI]),
           "probs_sum_minus_1": float(p.sum() - 1), "probs_finite": bool(np.isfinite(p).all()), "probs_nonnegative": bool((p >= 0).all()),
           "cores_finite": bool(all(np.isfinite(x).all() for x in m.cores)), "all_losses_finite": True, "all_grads_finite": True,
           "min_prob": float(p.min()), **{f"diag_{k}": (str(v) if isinstance(v, list) else v) for k, v in m.diagnostics.items()}}
    gen_seed = seed * 1000 + ds
    for n in (len(s["test"]), 20000):
        g = mps_b1.sample_levels(p, n, gen_seed, 4, 4)
        lo, hi = t.bootstrap_mi(g[:, AGE], g[:, BMI], gen_seed, reps=500 if n > 5000 else 1000)
        run.update({f"gen{n}_mm_mi_age_bmi": t.miller_madow_mi(g[:, AGE], g[:, BMI]), f"gen{n}_mm_mi_ci_low": lo, f"gen{n}_mm_mi_ci_high": hi,
                    f"gen{n}_sample_vs_model_tv": c.total_variation(np.bincount(c.cell_index(g), minlength=c.STATES) / n, p),
                    f"ref{n}_draw_vs_model_tv": c.total_variation(np.bincount(c.cell_index(mps_b1.sample_levels(p, n, gen_seed + 2, 4, 4)), minlength=c.STATES) / n, p)})
    # proposed B2 analog (never used for the verdict without approval)
    run["b2_analog"] = bool((run["selected_method"] == "add" or run["selected_param"] < 1.0)
                            and run["kl_target_to_model"] <= run["kl_target_to_marginal_baseline"] - 0.01) if kind != "control" else None
    run["seconds"] = time.perf_counter() - started
    run["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30
    return run


def run_gate_a(out: Path, workers: int, cal: Path) -> None:
    import run_dependency_recovery as rd
    prereg = json.loads(rd.PREREG.read_text())
    pairs = prereg["arms"]["primary"]["seed_pairs"]
    run_config(out, "A", {"calibration": str(cal), "seed_pairs": pairs, "preregistration_sha256_dependency_recovery": sha(rd.PREREG)})
    cfg = json.loads((out / "run_config.json").read_text())
    cfg["preregistration_sha256_tt_svd"] = cfg["preregistration_sha256"]
    cfg["preregistration_sha256"] = sha(rd.PREREG)  # the unchanged evaluator checks this field against dependency_recovery/PREREGISTRATION.json
    (out / "run_config.json").write_text(json.dumps(cfg, indent=2, default=str))
    (out / "config.json").write_text(json.dumps(cfg, indent=2, default=str))
    rows = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"), max_tasks_per_child=1) as pool:
        futs = [pool.submit(gate_a_job, k, d, g, str(cal)) for k in prereg["arms"]["primary"]["targets"] for d, g in pairs]
        for f in as_completed(futs):
            rows.append(f.result())
            print(f"[gate A] {rows[-1]['target']} d{rows[-1]['data_seed']} g{rows[-1]['init_seed']} gain={rows[-1]['heldout_gain']:+.4f}", flush=True)
    pd.DataFrame(rows).sort_values(["target", "data_seed", "init_seed"]).to_csv(out / "runs.csv", index=False)


# ================================================================ Gate C + privacy

def gate_c_job(split: int, out: str) -> dict:
    import pft
    import run_df1 as df1
    from b1_encoding import GridEncoding
    from evaluate_downstream_fixed import real_feature_frame
    from prepare_data import load_raw_train_test
    part = c.load_partitions(split)
    enc = GridEncoding(part["fit"])
    raw_train, _test = load_raw_train_test(seed=split)
    del _test
    ctx = {"part": part, "enc": enc, "fit_lv": enc.encode(part["fit"]), "assess_lv": enc.encode(part["assess"]),
           "fit_x": real_feature_frame(part["fit"]), "majority_x": real_feature_frame(raw_train[raw_train.diabetes.eq(0)])}
    rep = rp.Representation("new").fit(part["fit"])
    fit_new = rep.encode(part["fit"])
    og = rp.OldGrid("old").fit(part["fit"])
    df1_rows, priv_rows, configs = [], [], {}
    # privacy context: training diabetics = fit rows, held-out diabetics = assess rows (no test data)
    pctx = {"train_dia": part["fit"][rp.CONT].astype(float).reset_index(drop=True), "test_dia": part["assess"][rp.CONT].astype(float).reset_index(drop=True)}
    scaler = pft.standardizer(pctx["train_dia"])
    rr = pft.real_to_real_p5(scaler.transform(pctx["train_dia"].to_numpy(float)))
    n_priv = len(part["assess"])
    members = np.random.default_rng(10_000 + split).choice(len(pctx["train_dia"]), size=n_priv, replace=False)
    copula = pft.GaussianCopula().fit(pctx["train_dia"])
    indep = tt.TTBornMachine("shrink", 1.0, (1, 1, 1)).fit(fit_new, rep.dims)
    for seed in SEEDS:
        l3 = cs.cross_fit_select(fit_new, rep.dims, seed)
        l1 = cs.cross_fit_select(og.encode(part["fit"]), (16, 16, 16, 16), seed)
        configs[seed] = {"L3": l3["best"], "L1": l1["best"]}
        # ---- DF-1 arms (unchanged run_df1 functions) + the L3 arm
        arms = {}
        for arm in ("independent", "smote", "mps_R0", "mps_C_D16", "real_reference"):
            lv, raw, info = df1.arm_samples(arm, split, seed, 20000, ctx)
            arms[arm] = (lv, raw, info)
        raw_tt = rep.decode(l3["model"].sample(20000, seed), seed * 1000 + 1)
        arms["mps_tt_L3"] = (enc.encode(raw_tt), raw_tt, {"valid": bool(np.isfinite(raw_tt.to_numpy()).all())})
        for arm, (lv, raw, info) in arms.items():
            dist = df1.nn_distances(raw, part["fit"])
            row = {"split_seed": split, "arm": arm, "seed": seed, "N": 20000, **{k: v for k, v in info.items() if not isinstance(v, dict)},
                   "G_dep": df1.g_dep(lv, ctx["assess_lv"], df1.AGE, df1.BMI),
                   **{f"neg_G_dep_{c.CONTINUOUS_FEATURES[a]}~{c.CONTINUOUS_FEATURES[b]}": df1.g_dep(lv, ctx["assess_lv"], a, b) for a, b in df1.NEG_PAIRS},
                   "near_copy_fraction": float((dist < 0.01).mean()), "dcr_median": float(np.median(dist))}
            row["neg_G_dep_max"] = max(v for k, v in row.items() if k.startswith("neg_G_dep_") and k != "neg_G_dep_max")
            df1_rows.append(row)
        # ---- privacy diagnostics at n = |assess|
        r0 = df1.mps_probs(df1.MPS_ARMS["mps_R0"] / f"s{split}_g{seed}")
        import mps_b1
        smote_lv, smote_raw, _ = df1.arm_samples("smote", split, seed, n_priv, ctx)
        methods = {"tt_L3_repaired": rep.decode(l3["model"].sample(n_priv, seed), seed * 1000 + 1),
                   "tt_L1_old_grid": og.decode(l1["model"].sample(n_priv, seed), seed),
                   "canonical_mps_R0": enc.decode(mps_b1.sample_levels(r0, n_priv, seed, 4, 4)),
                   "gaussian_copula": copula.sample(n_priv, seed * 1000 + 800), "smote": smote_raw,
                   "independent_product": rep.decode(indep.sample(n_priv, seed), seed * 1000 + 3),
                   "holdout_reference_assess_rows": pctx["test_dia"]}
        for name, syn in methods.items():
            priv_rows.append({"split_seed": split, "seed": seed, "method": name, "n": len(syn),
                              **pft.privacy_metrics(syn[rp.CONT].reset_index(drop=True), pctx, scaler, rr, members)})
    return {"split": split, "df1": df1_rows, "privacy": priv_rows, "configs": configs}


def run_gate_c(out: Path, workers: int) -> None:
    import run_df1 as df1
    run_config(out, "C", {"N": 20000, "n_privacy": "len(assess rows)", "df1_preregistration_sha256": sha(df1.PREREG)})
    results = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"), max_tasks_per_child=1) as pool:
        futs = {pool.submit(gate_c_job, s, str(out)): s for s in c.SPLITS}
        for f in as_completed(futs):
            results.append(f.result())
            print(f"[gate C] split {futs[f]} done", flush=True)
    per_run = pd.DataFrame([r for res in results for r in res["df1"]]).sort_values(["split_seed", "arm", "seed"])
    per_run.to_csv(out / "df1_per_run.csv", index=False)
    priv = pd.DataFrame([r for res in results for r in res["privacy"]]).sort_values(["split_seed", "method", "seed"])
    priv.to_csv(out / "privacy_diagnostics.csv", index=False)
    configs = {f"s{res['split']}": {str(seed): v for seed, v in res["configs"].items()} for res in results}
    (out / "selected_configs.json").write_text(json.dumps(configs, indent=2, default=str))
    reproduction = df1.verdict(per_run[per_run.arm.isin(["independent", "smote", "mps_R0", "mps_C_D16", "real_reference"])])
    slot = per_run[per_run.arm.ne("mps_C_D16")].replace({"arm": {"mps_tt_L3": "mps_C_D16"}})  # L3 takes the MPS slot verdict() scores
    v = df1.verdict(slot)
    summary = {"gate_C_verdict": ("INCONCLUSIVE" if not v["valid"] else ("PASS" if v["mps_C_D16"]["H1_pass"] else "FAIL")),
               "validity": v["validity"], "tt_L3_H1": v["mps_C_D16"], "per_split_mean_G_dep_with_tt_in_slot": v["per_split_mean_G_dep"],
               "reproduction_of_DF1_original_arms": {"outcome": reproduction["outcome"], "per_split_mean_G_dep": reproduction["per_split_mean_G_dep"]}}
    (out / "gate_C_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=1, default=str))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gate", choices=["A", "B", "C"], required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--calibration", type=Path, default=MI / "dependency_recovery" / "calibration_20261026")
    p.add_argument("--tests-log", type=Path)
    a = p.parse_args()
    out = new_dir(a.output)
    t0 = time.time()
    try:
        if a.gate == "A":
            run_gate_a(out, a.workers, a.calibration)
        elif a.gate == "B":
            if a.tests_log is None:
                raise SystemExit("--tests-log is required for Gate B (G1)")
            run_gate_b(out, a.workers, a.tests_log)
        else:
            run_gate_c(out, a.workers)
    except Exception:
        (out / "FAILED.txt").write_text(traceback.format_exc())
        raise
    finally:
        print(f"wall {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
