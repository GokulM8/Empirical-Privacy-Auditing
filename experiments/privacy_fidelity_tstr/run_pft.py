#!/usr/bin/env python3
"""Run the privacy / fidelity / TSTR study (PROTOCOL.md). One job = one split (all 3 generator seeds + TRTR).
Saved model.pkl files are used as they are (no retraining). Refuses to overwrite any output file.

  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /opt/miniconda3/bin/python -I \
      experiments/privacy_fidelity_tstr/run_pft.py --output experiments/privacy_fidelity_tstr [--splits 42 --gens 11]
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
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pft  # noqa: E402

OUTPUTS = ("run_config.json", "per_run_privacy.csv", "per_run_fidelity.csv", "per_run_tstr.csv", "failed_runs.json")
SOURCES = ["run_corrected_experiments.py", "experiments/experiment_B_mps_qcbm/evaluate_downstream_fixed.py",
           "experiments/experiment_B_mps_qcbm/mps_qcbm.py", "experiments/experiment_B_mps_qcbm/prepare_data.py",
           "experiments/experiment_B_mps_qcbm/evaluate_generation.py", "experiments/privacy_fidelity_tstr/pft.py",
           "experiments/privacy_fidelity_tstr/run_pft.py", "experiments/privacy_fidelity_tstr/PROTOCOL.md",
           "experiments/privacy_fidelity_tstr/PROTOCOL_DEVIATIONS.md"]


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_split(split: int, gens: tuple, parts: str) -> dict:
    started = time.perf_counter()
    try:
        ctx = pft.split_context(split)
        scaler = pft.standardizer(ctx["train_dia"])
        rr_p5 = pft.real_to_real_p5(scaler.transform(ctx["train_dia"][pft.CONT].to_numpy(float)))
        members = np.random.default_rng(10_000 + split).choice(len(ctx["train_dia"]), size=len(ctx["test_dia"]), replace=False)
        copula = pft.GaussianCopula().fit(ctx["train_dia"])
        priv, fid, tstr = [], [], []
        base = {"split_seed": split}
        x, y = ctx["x_train"], ctx["y_train"]
        tstr.append({**base, "generator_seed": np.nan, "generator": "trtr_real", "ratio": np.nan, "classifier": "xgboost",
                     "n_synthetic": 0, **pft.xgb_eval(x, y, ctx, "trtr_real")})
        tstr.append({**base, "generator_seed": np.nan, "generator": "trtr_real", "ratio": np.nan, "classifier": "logistic",
                     "n_synthetic": 0, **pft.logistic_eval(x, y, ctx["x_test"], ctx["y_test"], "trtr_real", split)})
        for gen in gens:
            for r in pft.RATIOS:
                for name, s in pft.ratio_sets(ctx, gen, r, copula).items():
                    row = {**base, "generator_seed": gen, "generator": name, "ratio": r, "n_synthetic": len(s)}
                    priv.append({**row, **pft.privacy_metrics(s, ctx, scaler, rr_p5, members)})
                    if r == 50:
                        fid.append({**row, **pft.fidelity_metrics(s, ctx, scaler, gen)})
            for name, s in pft.tstr_sets(ctx, gen, copula).items():
                xm, ym = pft.tstr_matrix(ctx, s)
                row = {**base, "generator_seed": gen, "generator": name, "ratio": 100, "n_synthetic": len(s),
                       "real_negatives": int((ym == 0).sum()), "real_positives_in_training": 0}
                tstr.append({**row, "classifier": "xgboost", **pft.xgb_eval(xm, ym, ctx, name)})
                tstr.append({**row, "classifier": "logistic", **pft.logistic_eval(xm, ym, ctx["x_test"], ctx["y_test"], name, split)})
        for name, rows in (("privacy", priv), ("fidelity", fid), ("tstr", tstr)):
            pd.DataFrame(rows).to_csv(Path(parts) / f"split_{split}_{name}.csv", index=False)
        print(f"[split {split}] done in {time.perf_counter() - started:.0f}s", flush=True)
        return {"split_seed": split, "status": "ok", "seconds": time.perf_counter() - started}
    except Exception as error:
        print(f"[split {split}] FAILED\n{traceback.format_exc()}", flush=True)
        return {"split_seed": split, "status": "failed", "error": repr(error), "traceback": traceback.format_exc()}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--splits", nargs="+", type=int, default=list(pft.SPLITS))
    p.add_argument("--gens", nargs="+", type=int, default=list(pft.GEN_SEEDS))
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args(argv)
    a.output.mkdir(parents=True, exist_ok=True)
    clash = [f for f in OUTPUTS if (a.output / f).exists()] + (["_parts"] if (a.output / "_parts").exists() else [])
    if clash:
        raise FileExistsError(f"refusing to overwrite {clash} in {a.output}")
    parts = a.output / "_parts"
    parts.mkdir()
    import imblearn, sklearn, scipy, xgboost  # noqa: E401
    head = subprocess.run(["git", "-C", str(pft.REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    config = {"protocol_sha256": sha(HERE / "PROTOCOL.md"), "protocol_sha256_frozen": (HERE / "PROTOCOL.sha256").read_text().split()[0],
              "git_head": head, "command": sys.argv, "splits": a.splits, "generator_seeds": a.gens, "ratios": list(pft.RATIOS),
              "generators": list(pft.GENERATORS), "seed_rules": "see PROTOCOL.md section 2", "workers": a.workers,
              "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
              "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
                           "sklearn": sklearn.__version__, "xgboost": xgboost.__version__, "imblearn": imblearn.__version__,
                           "platform": platform.platform()},
              "source_sha256": {s: sha(pft.REPO / s) for s in SOURCES}, "mps_models_retrained": False,
              "test_rows_use": "classifier evaluation and membership-inference non-members only; never fitted"}
    if config["protocol_sha256"] != config["protocol_sha256_frozen"]:
        raise SystemExit("PROTOCOL.md differs from its frozen hash")
    (a.output / "run_config.json").write_text(json.dumps(config, indent=2))
    started = time.time()
    outcomes = []
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=multiprocessing.get_context("spawn"), max_tasks_per_child=1) as pool:
        for f in as_completed([pool.submit(run_split, s, tuple(a.gens), str(parts)) for s in a.splits]):
            outcomes.append(f.result())
    failed = [o for o in outcomes if o["status"] != "ok"]
    (a.output / "failed_runs.json").write_text(json.dumps(failed, indent=2))
    for name in ("privacy", "fidelity", "tstr"):
        frames = [pd.read_csv(f) for f in sorted(parts.glob(f"split_*_{name}.csv"))]
        if frames:
            pd.concat(frames, ignore_index=True).sort_values(["split_seed", "generator_seed", "generator"], na_position="first") \
                .to_csv(a.output / f"per_run_{name}.csv", index=False)
    config["wall_seconds"] = time.time() - started
    config["outcomes"] = outcomes
    (a.output / "run_config.json").write_text(json.dumps(config, indent=2))
    print(f"splits={len(a.splits)} failed={len(failed)} wall={time.time() - started:.0f}s", flush=True)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
