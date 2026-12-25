#!/usr/bin/env python3
"""Build every paper figure in order and write the provenance files.

  OMP_NUM_THREADS=1 /opt/miniconda3/bin/python -I -B paper_figures/make_all.py [--regenerate]

--regenerate re-runs the rule-2 per-record regeneration (about 7 minutes with 4 workers); without it the
regenerated files in paper_figures/regenerated/ are reused (they are required).
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import pandas as pd  # noqa: E402

import style as S  # noqa: E402


def regeneration_checks() -> dict:
    import make_fidelity
    rows = pd.read_csv(S.REGEN / "privacy_regeneration_checks.csv")
    _, _, csv_checks = make_fidelity.load_sets()
    out = {
        "rule": "regenerated per-record values are accepted only if every regenerated summary equals the saved value within 1e-9",
        "tolerance": 1e-9,
        "privacy_per_record": {
            "script": "paper_figures/regenerate_privacy.py",
            "saved_source": f"{S.PC10}/per_run_privacy.csv",
            "functions": "pc10.synthetic_sets, pcs.attack_pools/attack_features/tpr_at_fpr, pcs.run_attack (replicated to keep OOF scores), "
                         "pft.standardizer/real_to_real_p5/privacy_metrics/nn_dist; identical seeds",
            "n_checks": int(len(rows)), "all_match": bool(rows.match.all()), "max_abs_diff": float(rows.abs_diff.max()),
            "by_statistic": {k: {"n": int(len(g)), "max_abs_diff": float(g.abs_diff.max())} for k, g in rows.groupby("statistic")},
            "checks": rows.to_dict(orient="records"),
        },
        "illustrative_sets_split42_seed11": {"description": "synthetic CSVs used by C1/C2; median DCR recomputed from the saved CSV", "checks": csv_checks},
    }
    S.write_text(S.OUT / "REGENERATION_CHECKS.json", json.dumps(out, indent=1))
    return {"n": out["privacy_per_record"]["n_checks"], "all_match": out["privacy_per_record"]["all_match"],
            "max_abs_diff": out["privacy_per_record"]["max_abs_diff"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regenerate", action="store_true")
    a = ap.parse_args()
    if a.regenerate or not (S.REGEN / "privacy_regeneration_checks.csv").exists():
        subprocess.run([sys.executable, "-I", "-B", str(HERE / "regenerate_privacy.py"), "--workers", "4"], check=True)
    import make_fidelity
    import make_generator
    import make_privacy
    import make_shap
    import make_utility
    for mod in (make_privacy, make_utility, make_fidelity, make_generator, make_shap):
        for fid, fn in mod.FIGS.items():
            fn()
            print(f"[make_all] {fid} done", flush=True)
    print(json.dumps(regeneration_checks()))
    import write_figures_md
    write_figures_md.main()
    print("[make_all] FIGURES.md written", flush=True)


if __name__ == "__main__":
    main()
