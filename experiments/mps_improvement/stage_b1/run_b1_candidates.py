#!/usr/bin/env python3
"""Stage B1 steps 3-7: train candidate arms on the B1 partitions and score them (PLAN.md sections 3-5).

Each arm is the baseline plus the fields it overrides. Individual arms (R0 = baseline re-run through the
unified trainer, R1-R4) are predefined; combined and leave-one-out arms are passed as
  --arm NAME:key=value,key=value      e.g. --arm C_D32:init=product,loss=exact,stopping=early,encoding=r4

Fit rows train, stop rows are scored during training (R3 stopping), assess rows are scored only after training
is finished. No classifier, no SMOTE, no test split. One process per run (max_tasks_per_child=1) so peak RSS
is per run; each run writes its own folder as soon as it finishes, so a crash keeps completed runs.

  OMP_NUM_THREADS=1 /opt/miniconda3/bin/python -I experiments/mps_improvement/stage_b1/run_b1_candidates.py \
      --output experiments/mps_improvement/stage_b1/individual_<date> --arms R0 R1 R2 R3 R4 --workers 4
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import math
import multiprocessing
import resource
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import b1_common as c  # noqa: E402
import mps_b1  # noqa: E402
import run_b1_baseline as rb  # noqa: E402
from b1_encoding import GridEncoding, make_encoding  # noqa: E402
from generator_status import LEVELS, generator_status  # noqa: E402

BASE = {"init": "baseline", "loss": "floored", "stopping": "fixed", "encoding": "grid", "bond_dim": 32, "lr": 0.01,
        "epochs": 50, "max_epochs": 1000, "patience": 100, "min_delta": 1e-4, "sigma": 1e-2}
INDIVIDUAL = {"R0": {}, "R1": {"init": "product"}, "R2": {"loss": "exact"}, "R3": {"stopping": "early"}, "R4": {"encoding": "r4"}}
SOURCES = ["experiments/experiment_B_mps_qcbm/mps_qcbm.py", "experiments/experiment_B_mps_qcbm/prepare_data.py",
           "experiments/experiment_B_mps_qcbm/evaluate_generation.py", "experiments/mps_improvement/generator_status.py",
           *[f"experiments/mps_improvement/stage_b1/{f}" for f in ("b1_common.py", "b1_encoding.py", "mps_b1.py", "run_b1_baseline.py", "run_b1_candidates.py")]]


def parse_arm(text: str) -> tuple[str, dict]:
    if text in INDIVIDUAL:
        return text, {**BASE, **INDIVIDUAL[text]}
    name, _, spec = text.partition(":")
    cfg = dict(BASE)
    for item in filter(None, spec.split(",")):
        key, _, value = item.partition("=")
        if key not in BASE:
            raise ValueError(f"unknown field {key}")
        cfg[key] = type(BASE[key])(value)
    return name, cfg


def run_one(job: dict) -> dict:
    torch.set_num_threads(1)
    started = time.perf_counter()
    arm, cfg, split, seed = job["arm"], dict(job["cfg"], seed=job["seed"]), job["split_seed"], job["seed"]
    folder = Path(job["out"]) / "runs" / arm / f"s{split}_g{seed}"
    folder.mkdir(parents=True, exist_ok=False)
    label = {"candidate": arm, "split_seed": split, "generator_seed": seed, "bond_dim": cfg["bond_dim"]}
    try:
        part = c.load_partitions(split)
        enc = make_encoding(cfg["encoding"], part["fit"])
        grid = GridEncoding(part["fit"])
        lv = {k: enc.encode(part[k]) for k in ("fit", "stop", "assess")}
        glv = {k: grid.encode(part[k]) for k in ("stop", "assess")}
        tables = enc.tables(lv["fit"])

        def progress(k, row):
            print(f"[{arm} s{split} g{seed}] epoch {k} train {row['train_nll']:.5f} stop {row['stop_nll']:.5f}", flush=True)

        model = mps_b1.train(cfg, lv["fit"], lv["stop"], tables=tables, valid_levels=enc.valid_levels, progress=progress)
        train_seconds = time.perf_counter() - started
        probs, init_probs, mask = model["probs"], model["init_probs"], model["mask"]
        cells = {k: c.cell_index(lv[k]) for k in ("fit", "stop", "assess")}
        ll = {k: np.log(probs[cells[k]]) for k in cells}
        ll_init = {k: np.log(init_probs[cells[k]]) for k in ("stop", "assess")}
        marg = {k: enc.marginal_logprob(lv["fit"], lv[k]) for k in ("stop", "assess")}
        gmap = enc.grid_cell_map()
        pgrid = np.bincount(gmap, weights=probs, minlength=c.STATES)
        gll = {k: np.log(pgrid[c.cell_index(glv[k])]) for k in ("stop", "assess")}
        valid_probs = probs[mask] if mask is not None else probs
        nll = lambda x: float(-np.mean(x))  # noqa: E731
        status = generator_status({"probs": valid_probs, "history": model["history"], "cores": model["cores"]},
                                  validation_nll=nll(ll["assess"]), marginal_validation_nll=nll(marg["assess"]), margin=c.GATE_MARGIN)
        curve = model["curve"]
        steps = [r for r in curve if "grad_norm" in r]
        run = {**label, **{f"cfg_{k}": v for k, v in cfg.items() if k != "seed"},
               "selected_epoch": model["selected_epoch"], "epochs_run": model["epochs_run"], "stopped_reason": model["stopped_reason"],
               "relative_param_drift": model["relative_param_drift"], "n_valid_states": int(len(valid_probs)),
               "fit_nll": nll(ll["fit"]), "stop_nll": nll(ll["stop"]), "assess_nll": nll(ll["assess"]),
               "init_stop_nll": nll(ll_init["stop"]), "init_assess_nll": nll(ll_init["assess"]),
               "marginal_stop_nll": nll(marg["stop"]), "marginal_assess_nll": nll(marg["assess"]),
               "stop_minus_marginal": nll(ll["stop"]) - nll(marg["stop"]), "assess_minus_marginal": nll(ll["assess"]) - nll(marg["assess"]),
               "grid_stop_nll": nll(gll["stop"]), "grid_assess_nll": nll(gll["assess"]),
               "min_assess_logp": float(ll["assess"].min()), "assess_rows_logp_below_-50": int((ll["assess"] < -50).sum()),
               "probs_sum_minus_1": float(probs.sum() - 1), "probs_finite": bool(np.isfinite(probs).all()),
               "mass_on_invalid_states": float(probs[~mask].sum()) if mask is not None else 0.0,
               "cores_finite": bool(all(np.isfinite(k).all() for k in model["cores"])),
               "all_losses_finite": bool(all(r["loss_finite"] for r in curve)), "all_grads_finite": bool(all(r["grads_finite"] for r in steps)),
               "first_step_frac_grad_above_adam_eps": steps[0]["frac_grad_above_adam_eps"] if steps else None,
               "log_Z_selected": next(r["log_Z"] for r in curve if r["epoch"] == model["selected_epoch"]),
               "escape_epoch": next((r["epoch"] for r in curve if r["train_nll"] < math.log(len(valid_probs)) - 0.01), None),
               "status_highest": status["highest"], **{f"status_{k}": status[k] for k in LEVELS}, "train_seconds": train_seconds}
        features, pairs = rb.model_fidelity(probs, lv["fit"], lv["assess"], label)
        levels = mps_b1.sample_levels(probs, c.N_SYNTHETIC, seed, c.N_FEATURES, c.BITS)
        reference = mps_b1.sample_levels(probs, c.N_SYNTHETIC, seed + 10 ** 6, c.N_FEATURES, c.BITS)
        freq = lambda s: np.bincount(c.cell_index(s), minlength=c.STATES) / len(s)  # noqa: E731
        run["sample_vs_model_tv"] = c.total_variation(freq(levels), probs)
        run["reference_draw_vs_model_tv"] = c.total_variation(freq(reference), probs)
        run["sampled_invalid_states"] = int((~mask[c.cell_index(levels)]).sum()) if mask is not None else 0
        decoded = enc.decode(levels)
        for f, values in getattr(enc, "values", {}).items():
            run[f"synthetic_{f}_all_observed_values"] = bool(np.isin(decoded[f].to_numpy(), values).all())
        rng = np.random.default_rng(seed * 1000 + 500)  # protocol seed rule for the marginal control
        ctrl = np.column_stack([rng.choice(lv["fit"][:, j], c.N_SYNTHETIC) for j in range(c.N_FEATURES)])
        quality = [rb.synthetic_quality(levels, decoded, part, lv["fit"], lv["assess"], {**label, "source": "mps"}),
                   rb.synthetic_quality(ctrl, enc.decode(ctrl), part, lv["fit"], lv["assess"], {**label, "source": "ctrl_marginal_fit_rows"})]
        run["seconds"] = time.perf_counter() - started
        run["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30
        c.write_json(folder / "run.json", run)
        pd.DataFrame([{**label, **r} for r in curve]).to_csv(folder / "curve.csv", index=False)
        pd.DataFrame(features).to_csv(folder / "features.csv", index=False)
        pd.DataFrame(pairs).to_csv(folder / "pairs.csv", index=False)
        pd.DataFrame(quality).to_csv(folder / "quality.csv", index=False)
        np.savez_compressed(folder / "loglik.npz", stop=ll["stop"], assess=ll["assess"], marginal_stop=marg["stop"],
                            marginal_assess=marg["assess"], grid_stop=gll["stop"], grid_assess=gll["assess"],
                            init_assess=ll_init["assess"])
        np.savez_compressed(folder / "selected_cores.npz", **{f"core_{i:02d}": k for i, k in enumerate(model["cores"])})
        print(f"[{arm} s{split} g{seed}] done selected={run['selected_epoch']} assess-marg={run['assess_minus_marginal']:+.4f} "
              f"{run['seconds']:.0f}s {run['peak_rss_gb']:.2f}GB", flush=True)
        return {"status": "ok", **label}
    except Exception:
        (folder / "error.txt").write_text(traceback.format_exc())
        print(f"[{arm} s{split} g{seed}] FAILED\n{traceback.format_exc()}", flush=True)
        return {"status": "failed", **label, "traceback": traceback.format_exc()}


def encoding_diagnostics(arms: dict) -> list[dict]:
    rows = []
    for split in c.SPLITS:
        part = c.load_partitions(split)
        grid = GridEncoding(part["fit"])
        for name in sorted({cfg["encoding"] for cfg in arms.values()}):
            enc = make_encoding(name, part["fit"])
            for k in ("fit", "stop", "assess"):
                lv = enc.encode(part[k])
                back = enc.decode(lv)
                row = {"split_seed": split, "encoding": name, "partition": k, "rows": len(lv),
                       "push_forward_equals_grid_encoding": bool(np.array_equal(enc.to_grid(lv), grid.encode(part[k]))),
                       "valid_states": int(np.prod([enc.n_valid(j) for j in range(c.N_FEATURES)]))}
                for j, f in enumerate(c.CONTINUOUS_FEATURES):
                    err = back[f].to_numpy() - part[k][f].to_numpy(float)
                    row[f"{f}_levels_used"] = int(len(np.unique(lv[:, j])))
                    row[f"{f}_reconstruction_rmse"] = float(np.sqrt(np.mean(err ** 2)))
                    row[f"{f}_reconstruction_max_abs"] = float(np.abs(err).max())
                rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    out = c.ensure_new_output_dir(args.output)
    arms = dict(parse_arm(a) for a in args.arms)
    started = time.time()
    c.write_json(out / "config.json", {"stage": "B1 candidates", "command": sys.argv, "arms": arms, "base": BASE,
                                       "splits": c.SPLITS, "generator_seeds": c.GENERATOR_SEEDS, "partition_seed": c.PARTITION_SEED,
                                       "gate_margin": c.GATE_MARGIN, "n_synthetic": c.N_SYNTHETIC, "workers": args.workers,
                                       "process_isolation": "max_tasks_per_child=1 (spawn)", "test_split_used": False,
                                       "downstream_classifier_used": False, "assess_rows_used_in_training_or_selection": False,
                                       "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")},
                                       "environment": c.environment(), "source_sha256": {s: c.sha256_file(c.REPO / s) for s in SOURCES}})
    pd.DataFrame(encoding_diagnostics(arms)).to_csv(out / "encoding_diagnostics.csv", index=False)
    cost = lambda cfg: (cfg["stopping"] == "early") * 10 + (cfg["loss"] == "floored") * 2 + cfg["bond_dim"] / 64  # noqa: E731
    jobs = sorted(({"arm": a, "cfg": cfg, "split_seed": s, "seed": g, "out": str(out)} for a, cfg in arms.items()
                   for s in c.SPLITS for g in c.GENERATOR_SEEDS), key=lambda j: -cost(j["cfg"]))
    outcomes = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"), max_tasks_per_child=1) as pool:
        for future in as_completed([pool.submit(run_one, j) for j in jobs]):
            outcomes.append(future.result())
    c.write_json(out / "outcomes.json", outcomes)
    tables = {"runs": [], "curve": [], "features": [], "pairs": [], "quality": []}
    for folder in sorted((out / "runs").glob("*/*")):
        if (folder / "run.json").exists():
            tables["runs"].append(json.loads((folder / "run.json").read_text()))
            for name in ("curve", "features", "pairs", "quality"):
                tables[name].append(pd.read_csv(folder / f"{name}.csv"))
    pd.DataFrame(tables["runs"]).sort_values(["candidate", "split_seed", "generator_seed"]).to_csv(out / "runs.csv", index=False)
    for name, fname in (("curve", "learning_curves"), ("features", "feature_fidelity"), ("pairs", "dependency_preservation"), ("quality", "synthetic_quality")):
        if tables[name]:
            pd.concat(tables[name], ignore_index=True).to_csv(out / f"{fname}.csv", index=False)
    failed = [o for o in outcomes if o["status"] != "ok"]
    c.write_json(out / "integrity.json", {"jobs": len(jobs), "succeeded": len(outcomes) - len(failed), "failed": len(failed),
                                          "wall_seconds": time.time() - started})
    c.write_json(out / "output_sha256.json", {str(p.relative_to(out)): c.sha256_file(p) for p in sorted(out.rglob("*"))
                                              if p.is_file() and not p.name.startswith("._") and p.name != "output_sha256.json"})
    print(f"jobs={len(jobs)} failed={len(failed)} wall={time.time() - started:.0f}s", flush=True)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
