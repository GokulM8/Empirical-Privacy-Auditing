#!/usr/bin/env python3
"""Run the privacy-confirmation (design B1) and SHAP (design PFT) computations of PROTOCOL.md.
Writes per_run_privacy_distance.csv, per_run_privacy_attack.csv, per_run_shap.csv, consistency checks and the
illustrative per-row SHAP arrays. Refuses to overwrite any of them.

  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /opt/miniconda3/bin/python -I \
      experiments/privacy_confirmation_shap/run_pcs.py --output experiments/privacy_confirmation_shap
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
import pcs  # noqa: E402

OUTPUTS = ("run_config.json", "per_run_privacy_distance.csv", "per_run_privacy_attack.csv", "per_run_shap.csv",
           "consistency_checks.json", "illustrative_shap_split42_gen11.npz")
SOURCES = ["experiments/privacy_confirmation_shap/" + f for f in ("pcs.py", "run_pcs.py", "PROTOCOL.md")] + \
          ["experiments/privacy_fidelity_tstr/pft.py", "experiments/mps_improvement/tt_svd/ttsvd.py", "experiments/mps_improvement/tt_svd/cv_select.py",
           "experiments/mps_improvement/tt_svd/representation.py", "experiments/mps_improvement/dependency_fidelity/run_df1.py",
           "experiments/experiment_B_mps_qcbm/evaluate_downstream_fixed.py", "run_corrected_experiments.py"]


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------------------------------------------------------------- privacy (design B1)

def privacy_job(split: int) -> dict:
    ctx = pcs.b1_context(split)
    dist, att = [], []
    for seed in pcs.SEEDS:
        sets = pcs.b1_synthetic_sets(ctx, seed)
        for name, syn in sets.items():
            base = {"split_seed": split, "seed": seed, "method": name, "n": len(syn)}
            dist.append({**base, **pcs.distance_metrics(syn, ctx)})
            att.append({**base, **pcs.attack_for_set(syn, ctx, seed)})
        print(f"[privacy] split {split} seed {seed} done", flush=True)
    return {"distance": dist, "attack": att}


# ---------------------------------------------------------------- SHAP (design PFT)

def shap_job(split: int, gen: int) -> dict:
    ctx = pcs.pft.split_context(split)
    x, y, xt = ctx["x_train"], ctx["y_train"], ctx["x_test"]
    orig = pcs.fit_xgb(x, y, split)
    c_orig, _ = pcs.tree_shap(orig, xt)
    copula = pcs.pft.GaussianCopula().fit(ctx["train_dia"])
    aug = {k: v for k, v in pcs.pft.ratio_sets(ctx, gen, 50, copula).items() if k in ("smote", "mps_jitter", "gaussian_copula", "ctrl_marginal")}
    tstr = {k: v for k, v in pcs.pft.tstr_sets(ctx, gen, copula).items() if k in ("smote", "mps_jitter", "gaussian_copula", "ctrl_marginal")}
    if split in pcs.B1_SPLITS:
        rep_sets = pcs.repaired_sets(split, gen, ctx)
        aug["repaired_mps"], tstr["repaired_mps"] = rep_sets["aug"], rep_sets["tstr"]
    rows, keep, checks = [], {}, {}
    p_orig = orig.predict_proba(xt)[:, 1]
    rows.append({"split_seed": split, "generator_seed": gen, "model": "original", "kind": "real", **pcs.shap_endpoints(c_orig, c_orig),
                 "test_roc_auc": float(__import__("sklearn.metrics", fromlist=["roc_auc_score"]).roc_auc_score(ctx["y_test"], p_orig))})
    if split == 42 and gen == 11:
        keep["original"] = c_orig
    from sklearn.metrics import f1_score, roc_auc_score
    for kind, sets in (("augmentation", aug), ("tstr", tstr)):
        for name, syn in sets.items():
            if kind == "augmentation":
                xm, ym = pcs.pft.evaluator.build_augmented(x, y, syn[pcs.pft.FEATURES])
            else:
                xm, ym = pcs.pft.tstr_matrix(ctx, syn)
            m = pcs.fit_xgb(xm, ym, split)
            cm, _ = pcs.tree_shap(m, xt)
            p = m.predict_proba(xt)[:, 1]
            label = f"+{name}" if kind == "augmentation" else f"tstr_{name}"
            rows.append({"split_seed": split, "generator_seed": gen, "model": label, "kind": kind, "generator": name, **pcs.shap_endpoints(cm, c_orig),
                         "test_roc_auc": float(roc_auc_score(ctx["y_test"], p)), "test_f1": float(f1_score(ctx["y_test"], (p >= 0.5).astype(int)))})
            if split == 42 and gen == 11 and kind == "augmentation" and name in ("smote", "repaired_mps"):
                keep[label] = cm
    checks["original_f1"] = float(f1_score(ctx["y_test"], (p_orig >= 0.5).astype(int)))
    out = {"rows": rows, "checks": {(split, gen): checks}}
    if keep:
        keep["x_test_HbA1c_level"] = xt["HbA1c_level"].to_numpy()
        keep["x_test_blood_glucose_level"] = xt["blood_glucose_level"].to_numpy()
        keep["x_test_values"] = xt[pcs.SHAP_FEATURES].to_numpy(float)
        out["keep"] = keep
    print(f"[shap] split {split} gen {gen} done", flush=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--part", choices=["all", "privacy", "shap"], default="all")
    a = p.parse_args()
    if any((a.output / f).exists() for f in OUTPUTS):
        raise FileExistsError(f"refusing to overwrite outputs in {a.output}")
    frozen = (HERE / "PROTOCOL.sha256").read_text().split()[0]
    if sha(HERE / "PROTOCOL.md") != frozen:
        raise SystemExit("PROTOCOL.md changed after freezing")
    import scipy, sklearn, xgboost, shap  # noqa: E401
    head = subprocess.run(["git", "-C", str(pcs.REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    cfg = {"protocol_sha256": frozen, "git_head": head, "command": sys.argv, "privacy_splits": pcs.B1_SPLITS, "seeds": pcs.SEEDS,
           "shap_splits": list(pcs.pft.SPLITS), "shap_generator_seeds": list(pcs.pft.GEN_SEEDS),
           "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
                        "sklearn": sklearn.__version__, "xgboost": xgboost.__version__, "shap": shap.__version__, "platform": platform.platform()},
           "source_sha256": {s: sha(pcs.REPO / s) for s in SOURCES}, "generators_retrained": False,
           "test_rows_use": "SHAP explanation and classifier evaluation only; never fitted or used for any choice; not used by the privacy design",
           "shap_method": "xgboost Booster.predict(pred_contribs=True): exact path-dependent TreeSHAP, no background sample"}
    started = time.time()
    dist, att, shap_rows, checks, keep = [], [], [], {}, {}
    ctxm = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=ctxm, max_tasks_per_child=1) as pool:
        futs = []
        if a.part in ("all", "privacy"):
            futs += [pool.submit(privacy_job, s) for s in pcs.B1_SPLITS]
        if a.part in ("all", "shap"):
            futs += [pool.submit(shap_job, s, g) for s in pcs.pft.SPLITS for g in pcs.pft.GEN_SEEDS]
        for f in as_completed(futs):
            try:
                r = f.result()
            except Exception:
                print(traceback.format_exc(), flush=True)
                raise
            if "distance" in r:
                dist += r["distance"]
                att += r["attack"]
            else:
                shap_rows += r["rows"]
                checks.update({f"s{k[0]}_g{k[1]}": v for k, v in r["checks"].items()})
                keep.update(r.get("keep", {}))
    a.output.mkdir(parents=True, exist_ok=True)
    if dist:
        pd.DataFrame(dist).sort_values(["split_seed", "seed", "method"]).to_csv(a.output / "per_run_privacy_distance.csv", index=False)
        pd.DataFrame(att).sort_values(["split_seed", "seed", "method"]).to_csv(a.output / "per_run_privacy_attack.csv", index=False)
    if shap_rows:
        pd.DataFrame(shap_rows).sort_values(["split_seed", "generator_seed", "model"]).to_csv(a.output / "per_run_shap.csv", index=False)
        np.savez_compressed(a.output / "illustrative_shap_split42_gen11.npz", **keep)
        (a.output / "consistency_checks.json").write_text(json.dumps(checks, indent=2))
    cfg["wall_seconds"] = time.time() - started
    (a.output / "run_config.json").write_text(json.dumps(cfg, indent=2, default=str))
    print(f"wall {cfg['wall_seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
