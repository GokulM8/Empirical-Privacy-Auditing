"""10-split privacy confirmation (PROTOCOL.md): a thin wrapper around privacy_confirmation_shap/pcs.py.

Every synthetic set is drawn with exactly the calls of pcs.b1_synthetic_sets; the only additions are (a) the selected
TT-SVD configuration is returned so it can be recorded, and (b) the canonical-MPS sets (saved Stage B1 R0 cores) are
produced only where those cores exist (splits 42/102/256). MPS here is a classical tensor-network simulation.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "experiments" / "privacy_confirmation_shap"))
import pcs  # noqa: E402

SPLITS = (42, 102, 256, 512, 1023, 2024, 3141, 4096, 5555, 7777)
ORIGINAL_SPLITS = pcs.B1_SPLITS
SEEDS = pcs.SEEDS
METHODS = ("holdout_reference", "repaired_mps", "smote", "gaussian_copula", "independent_marginal", "mps_jitter", "canonical_mps_grid")
R0_METHODS = ("mps_jitter", "canonical_mps_grid")


def r0_available(split: int, seed: int) -> bool:
    import run_df1 as df1
    return (df1.MPS_ARMS["mps_R0"] / f"s{split}_g{seed}" / "selected_cores.npz").exists()


def synthetic_sets(ctx: dict, seed: int, n: int | None = None) -> tuple[dict[str, pd.DataFrame], dict]:
    """pcs.b1_synthetic_sets, call for call, plus the selected configuration of the repaired MPS."""
    import mps_b1
    import run_df1 as df1
    n = len(ctx["assess"]) if n is None else n
    split, rep = ctx["split"], ctx["rep"]
    sel = pcs.cs.cross_fit_select(ctx["fit_new"], rep.dims, seed)
    l3 = sel["model"]
    indep = pcs.tt.TTBornMachine("shrink", 1.0, (1, 1, 1)).fit(ctx["fit_new"], rep.dims)
    copula = pcs.pft.GaussianCopula().fit(ctx["train_dia"])
    sets = {"repaired_mps": rep.decode(l3.sample(n, seed), seed * 1000 + 1)}
    if r0_available(split, seed):
        r0 = df1.mps_probs(df1.MPS_ARMS["mps_R0"] / f"s{split}_g{seed}")
        r0_levels = mps_b1.sample_levels(r0, n, seed, 4, 4)
        jit = pcs.rp.OldGrid("old", jitter=True).fit(ctx["part"]["fit"])
        sets["canonical_mps_grid"] = ctx["enc"].decode(r0_levels)
        sets["mps_jitter"] = jit.decode(r0_levels, seed * 1000 + 900)
    sets.update({"gaussian_copula": copula.sample(n, seed * 1000 + 800),
                 "smote": df1.arm_samples("smote", split, seed, n, ctx["df1_ctx"])[1],
                 "independent_marginal": rep.decode(indep.sample(n, seed), seed * 1000 + 3),
                 "holdout_reference": ctx["assess"]})
    b, d = sel["best"], l3.diagnostics
    config = {"smoothing_method": b["method"], "smoothing_param": b["param"], "ranks_selected": "-".join(map(str, b["ranks"])),
              "ranks_used": "-".join(map(str, d["ranks_used"])), "cv_nll": b["cv_nll"], "n_parameters": d["n_parameters"],
              "normalisation_error": d["normalisation_error"], "dims": "-".join(map(str, rep.dims)), "n_configs": sel["n_configs"]}
    return sets, config


def worst_case_auc(model_auc, distance_auc):
    """Strongest available adversary per run: elementwise max of the model-based and distance-based AUCs."""
    return np.maximum(np.asarray(model_auc, float), np.asarray(distance_auc, float))


def run_split(split: int, seeds=SEEDS) -> list[dict]:
    ctx = pcs.b1_context(split)
    rows = []
    for seed in seeds:
        sets, config = synthetic_sets(ctx, seed)
        for name, syn in sets.items():
            row = {"split_seed": split, "seed": seed, "method": name, "n": len(syn), **pcs.distance_metrics(syn, ctx),
                   **{k: v for k, v in pcs.attack_for_set(syn, ctx, seed).items() if k not in ("n_members", "n_nonmembers")}}
            if name == "holdout_reference":
                row["mia_auc"] = np.nan  # the assess rows are the distance attack's non-members: undefined (PROTOCOL.md 3)
            row["worst_case_auc"] = float(worst_case_auc(row["attack_auc"], row["mia_auc"])) if np.isfinite(row["mia_auc"]) else row["attack_auc"]
            if name == "repaired_mps":
                row.update(config)
            rows.append(row)
        print(f"[10split] split {split} seed {seed} done", flush=True)
    return rows
