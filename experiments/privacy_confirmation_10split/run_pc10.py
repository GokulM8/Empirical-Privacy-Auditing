#!/usr/bin/env python3
"""Run PROTOCOL.md: crash-safe per-split part files; refuses to overwrite finished outputs.

  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /opt/miniconda3/bin/python -I \
      experiments/privacy_confirmation_10split/run_pc10.py --mode smoke|full --workers 4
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
import pc10  # noqa: E402

SOURCES = ["experiments/privacy_confirmation_10split/" + f for f in ("pc10.py", "run_pc10.py", "PROTOCOL.md")] + \
          ["experiments/privacy_confirmation_shap/pcs.py", "experiments/privacy_fidelity_tstr/pft.py", "experiments/mps_improvement/tt_svd/ttsvd.py",
           "experiments/mps_improvement/tt_svd/cv_select.py", "experiments/mps_improvement/tt_svd/representation.py",
           "experiments/mps_improvement/stage_b1/b1_common.py", "experiments/mps_improvement/dependency_fidelity/run_df1.py"]


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def job(split: int, seeds: tuple, part: str) -> str:
    rows = pc10.run_split(split, seeds)
    tmp = Path(part + ".tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    tmp.rename(part)  # atomic: a part file exists only when its split finished
    return part


def smoke_checks(df: pd.DataFrame) -> dict:
    rep = df[df.method.eq("repaired_mps")]
    config = ["smoothing_param", "cv_nll", "n_parameters", "normalisation_error", "n_configs"]  # blank by design for non-MPS rows
    num = df.select_dtypes("number").drop(columns=["mia_auc", *config])
    return {"finite": bool(np.isfinite(num.to_numpy(float)).all()), "n_is_1358": bool(df.n.eq(1358).all()),
            "n_parameters_positive": bool((rep.n_parameters > 0).all()), "normalisation_error_lt_1e-9": bool((rep.normalisation_error < 1e-9).all()),
            "methods": sorted(df.method.unique()), "auc_in_0_1": bool(df[["attack_auc", "perm_auc"]].stack().between(0, 1).all())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["smoke", "full"], required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    frozen = (HERE / "PROTOCOL.sha256").read_text().split()[0]
    if sha(HERE / "PROTOCOL.md") != frozen:
        raise SystemExit("PROTOCOL.md changed after freezing")
    out = HERE / ("smoke" if a.mode == "smoke" else ".")
    final = out / ("smoke_privacy.csv" if a.mode == "smoke" else "per_run_privacy.csv")
    if final.exists() or (out / "run_config.json").exists():
        raise FileExistsError(f"refusing to overwrite {final}")
    parts = out / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    plan = [(512, (11,))] if a.mode == "smoke" else [(s, pc10.SEEDS) for s in pc10.SPLITS]
    import scipy, sklearn, xgboost  # noqa: E401
    head = subprocess.run(["git", "-C", str(pc10.REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    cfg = {"protocol_sha256": frozen, "git_head": head, "mode": a.mode, "command": sys.argv, "splits": [p[0] for p in plan], "generator_seeds": list(pc10.SEEDS),
           "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
                        "sklearn": sklearn.__version__, "xgboost": xgboost.__version__, "platform": platform.platform()},
           "env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
           "source_sha256": {s: sha(pc10.REPO / s) for s in SOURCES}, "test_rows_use": "none (loaded by the partition helper and discarded)"}
    started = time.time()
    todo = [(s, seeds, str(parts / f"split_{s}.csv")) for s, seeds in plan if not (parts / f"split_{s}.csv").exists()]
    cfg["parts_reused_from_earlier_attempt"] = [s for s, _ in plan if (parts / f"split_{s}.csv").exists()]
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=multiprocessing.get_context("spawn"), max_tasks_per_child=1) as pool:
        futs = {pool.submit(job, *t): t[0] for t in todo}
        for f in as_completed(futs):
            try:
                print(f"[run] wrote {f.result()}", flush=True)
            except Exception:
                print(f"[run] split {futs[f]} FAILED\n{traceback.format_exc()}", flush=True)
                raise
    df = pd.concat([pd.read_csv(parts / f"split_{s}.csv") for s, _ in plan], ignore_index=True).sort_values(["split_seed", "seed", "method"])
    df.to_csv(final, index=False)
    cfg["wall_seconds"] = time.time() - started
    if a.mode == "smoke":
        cfg["smoke_checks"] = smoke_checks(df)
        print(json.dumps(cfg["smoke_checks"], indent=1))
    (out / "run_config.json").write_text(json.dumps(cfg, indent=2, default=str))
    print(f"wall {cfg['wall_seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
