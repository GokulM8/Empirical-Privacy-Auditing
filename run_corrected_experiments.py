#!/usr/bin/env python3
"""Corrected Experiments B and C (Task 4.5): matched augmentation, scale-consistent evaluator.

One job = one (split seed, generator seed). Each job trains an MPS-QCBM generator on
that split's minority training rows only (split seed passed explicitly, never taken
from the generator seed), samples matched numbers of rows, builds two no-structure
controls, and evaluates every condition with the repaired
``evaluate_downstream_fixed`` functions. MPS-QCBM and SMOTE stay independent.

  B: frozen seed-42 split, frozen standardized feature space, several generator seeds
  C: several independent splits, raw feature space, several generator seeds per split

The protocol is frozen in experiments/task45_corrected_protocol/PROTOCOL.md.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # XGBoost segfaults next to torch with multithreaded OpenMP
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import hashlib
import json
import pickle
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent
EXP_DIR = REPO_ROOT / "experiments" / "experiment_B_mps_qcbm"
sys.path.insert(0, str(EXP_DIR))
import evaluate_downstream_fixed as evaluator  # noqa: E402
from evaluate_generation import metrics as quality_metrics  # noqa: E402
from mps_qcbm import decode, encode, sample, train_mps  # noqa: E402
from prepare_data import CONTINUOUS_FEATURES, fingerprint, fit_minmax_on_minority, load_frozen_split, load_raw_train_test  # noqa: E402

PROTOCOL = REPO_ROOT / "experiments" / "task45_corrected_protocol" / "PROTOCOL.md"
BITS = 4
STATES = 2 ** (BITS * len(CONTINUOUS_FEATURES))
UNTRAINED_NLL_MARGIN = 0.01
ROW_KEY = ["gender", "age", "hypertension", "heart_disease", "smoking_history", "bmi", "HbA1c_level", "blood_glucose_level", "diabetes"]
SOURCE_FILES = ["run_corrected_experiments.py", "experiments/experiment_B_mps_qcbm/evaluate_downstream_fixed.py",
                "experiments/experiment_B_mps_qcbm/mps_qcbm.py", "experiments/experiment_B_mps_qcbm/prepare_data.py",
                "experiments/experiment_B_mps_qcbm/evaluate_generation.py"]


def encode_minority(minority: pd.DataFrame, scaler) -> np.ndarray:
    return encode(scaler.transform(minority), BITS)


def grid_counts(encoded: np.ndarray) -> np.ndarray:
    indices = np.zeros(len(encoded), dtype=np.int64)
    for column in encoded.T:
        indices = (indices << BITS) | column
    return np.bincount(indices, minlength=STATES)


def decode_levels(levels: np.ndarray, scaler) -> pd.DataFrame:
    return pd.DataFrame(scaler.inverse_transform(decode(levels, BITS)), columns=CONTINUOUS_FEATURES)


def mps_samples(model: dict, n_rows: int, seed: int, scaler) -> tuple[pd.DataFrame, np.ndarray]:
    """Identical to generate_samples.generate(): bits -> grid levels -> raw units."""
    bits = sample(model, n_rows, seed=seed)
    levels = bits.reshape(n_rows, len(CONTINUOUS_FEATURES), BITS).dot(2 ** np.arange(BITS - 1, -1, -1))
    return decode_levels(levels, scaler), levels


def uniform_control(n_rows: int, seed: int, scaler) -> tuple[pd.DataFrame, np.ndarray]:
    """No learned structure: every grid cell equally likely."""
    levels = np.random.default_rng(seed).integers(0, 2 ** BITS, size=(n_rows, len(CONTINUOUS_FEATURES)))
    return decode_levels(levels, scaler), levels


def marginal_control(n_rows: int, seed: int, scaler, encoded_minority: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
    """Per-feature minority-train grid marginals, sampled independently (dependence removed)."""
    rng = np.random.default_rng(seed)
    levels = np.column_stack([rng.choice(encoded_minority[:, j], n_rows) for j in range(encoded_minority.shape[1])])
    return decode_levels(levels, scaler), levels


def grid_diagnostics(levels: np.ndarray, encoded_minority: np.ndarray, generated: pd.DataFrame, minority: pd.DataFrame) -> dict:
    """Grid-level duplicate/coverage diagnostics and rates of clinically questionable combinations."""
    cells = pd.Series([tuple(r) for r in levels])
    real_cells = set(map(tuple, encoded_minority))
    unique = np.unique(levels, axis=0)
    unique_set = set(map(tuple, unique))
    # near-duplicate: a generated cell with another generated cell one level away on exactly one feature
    near = sum(any(cell[:j] + (cell[j] + step,) + cell[j + 1:] in unique_set for j in range(len(cell)) for step in (-1, 1))
               for cell in unique_set)

    def questionable(frame: pd.DataFrame) -> dict:
        return {"age_under_18": float((frame.age < 18).mean()), "bmi_below_15_or_above_60": float(((frame.bmi < 15) | (frame.bmi > 60)).mean()),
                "hba1c_below_6_5_and_glucose_below_200": float(((frame.HbA1c_level < 6.5) & (frame.blood_glucose_level < 200)).mean())}

    return {
        "grid_unique_cells": int(len(unique)), "grid_duplicate_rows": int(cells.duplicated().sum()),
        "grid_unique_fraction": float(len(unique) / max(len(levels), 1)),
        "grid_cells_with_a_one_level_neighbour": int(near),
        "fraction_rows_in_real_occupied_cells": float(cells.map(lambda c: c in real_cells).mean()),
        "real_occupied_cells": len(real_cells),
        "real_occupied_cells_covered": float(len(unique_set & real_cells) / max(len(real_cells), 1)),
        **{f"synthetic_{k}": v for k, v in questionable(generated).items()},
        **{f"real_minority_{k}": v for k, v in questionable(minority).items()},
    }


def model_diagnostics(model: dict, counts: np.ndarray) -> dict:
    probs = np.asarray(model["probs"], dtype=float)
    empirical = counts / counts.sum()
    history = model["history"]
    mask = empirical > 0
    return {"nll_first": history[0]["negative_log_likelihood"], "nll_last": history[-1]["negative_log_likelihood"],
            "nll_uniform": float(np.log(STATES)),
            "untrained_flag": bool(history[-1]["negative_log_likelihood"] > np.log(STATES) - UNTRAINED_NLL_MARGIN),
            "kl_model_vs_uniform": float((probs * np.log(probs * STATES)).sum()),
            "kl_empirical_vs_model": float((empirical[mask] * np.log(empirical[mask] / probs[mask])).sum()),
            "total_variation_empirical_vs_model": float(0.5 * np.abs(empirical - probs).sum()),
            "max_cell_probability": float(probs.max())}


def assert_no_test_leakage(generator_train: pd.DataFrame, test: pd.DataFrame) -> None:
    train_keys = set(map(tuple, generator_train[ROW_KEY].astype(str).to_numpy()))
    test_keys = set(map(tuple, test[ROW_KEY].astype(str).to_numpy()))
    overlap = len(train_keys & test_keys)
    if overlap:
        raise AssertionError(f"{overlap} generator training rows are in the evaluation test set")


def run_job(experiment: str, split_seed: int, generator_seed: int, ratios: list[int], epochs: int, bond_dim: int,
            output_root: str, trainer=train_mps) -> dict:
    started = time.perf_counter()
    job_dir = Path(output_root) / f"split_{split_seed}" / f"gen_{generator_seed}"
    job_dir.mkdir(parents=True, exist_ok=False)
    (job_dir / "predictions").mkdir()
    (job_dir / "synthetic").mkdir()
    raw_train, raw_test = load_raw_train_test(seed=split_seed)
    mode = "frozen" if experiment == "B" else "independent"
    if mode == "frozen":
        if split_seed != evaluator.FROZEN_SPLIT_SEED:
            raise ValueError("Experiment B uses the frozen seed-42 split only")
        frozen_train, frozen_test = load_frozen_split()
        raw_scaler = evaluator.fit_raw_standardizer(raw_train, frozen_train)
        x_train, x_test = evaluator.real_feature_frame(frozen_train), evaluator.real_feature_frame(frozen_test)
        y_train, y_test = frozen_train.diabetes.astype(int), frozen_test.diabetes.astype(int)
    else:
        raw_scaler = None
        x_train, x_test = evaluator.real_feature_frame(raw_train), evaluator.real_feature_frame(raw_test)
        y_train, y_test = raw_train.diabetes.astype(int), raw_test.diabetes.astype(int)
    generator_rows = raw_train.loc[raw_train.diabetes.eq(1)]
    assert_no_test_leakage(generator_rows, raw_test)
    minority = generator_rows[CONTINUOUS_FEATURES]
    minmax = fit_minmax_on_minority(raw_train)
    encoded_minority = encode_minority(minority, minmax)
    counts = grid_counts(encoded_minority)

    generator_started = time.perf_counter()
    model = trainer(counts, (STATES,), bond_dim=bond_dim, layers=1, lr=0.01, epochs=epochs, seed=generator_seed)
    generator_seconds = time.perf_counter() - generator_started
    if model["bond_dim"] != bond_dim:
        raise AssertionError(f"generator reports bond_dim={model['bond_dim']}, expected {bond_dim}")
    with (job_dir / "model.pkl").open("wb") as handle:
        pickle.dump(model, handle)
    (job_dir / "training_history.json").write_text(json.dumps(model["history"]))
    diagnostics = {"generator_seconds": generator_seconds, **model_diagnostics(model, counts)}

    classifier_seed = generator_seed if experiment == "B" else split_seed
    rows, quality_rows, conditions = [], [], {}

    def record(method: str, x, y, ratio: int | None, synthetic_source: str | None):
        prediction_path = job_dir / "predictions" / f"{method}.csv"
        row = evaluator.evaluate(x, y, x_test, y_test, method, classifier_seed, prediction_path, real_rows=len(x_train))
        row.update({"experiment": experiment, "split_seed": split_seed, "generator_seed": generator_seed, "ratio": ratio,
                    "augmentation_seed": generator_seed, "evaluation_split": mode, "synthetic_source": synthetic_source,
                    "achieved_minority_to_majority": float(y.sum() / (y == 0).sum())})
        for key in ("calibration_fraction", "calibration_mean_prediction"):
            row.pop(key)
        rows.append(row)
        conditions[method] = {k: row[k] for k in ("train_rows", "real_rows", "synthetic_rows", "train_positive", "train_negative",
                                                  "train_matrix_sha256", "train_labels_sha256", "test_matrix_sha256", "predictions_sha256")}
        conditions[method]["predictions_path"] = str(prediction_path.relative_to(job_dir))

    record("original", x_train, y_train, None, None)
    n_minority = int(y_train.sum())
    for ratio in ratios:
        n_add = int(n_minority * ratio / 100)
        smoking = evaluator.sample_smoking(raw_train, n_add, generator_seed)
        smote_x, smote_y = evaluator.matched_smote(x_train, y_train, n_add, generator_seed, standardize=mode == "independent")
        record(f"smote_m{ratio}", smote_x, smote_y, ratio, "SMOTENC")
        generators = {
            f"mps_m{ratio}": mps_samples(model, n_add, generator_seed, minmax),
            f"ctrl_uniform_m{ratio}": uniform_control(n_add, generator_seed * 1000 + ratio, minmax),
            f"ctrl_marginal_m{ratio}": marginal_control(n_add, generator_seed * 1000 + ratio + 500, minmax, encoded_minority),
        }
        for method, (generated, levels) in generators.items():
            path = job_dir / "synthetic" / f"{method}.csv"
            generated.to_csv(path, index=False, float_format="%.17g")
            # Train on the saved file itself, so the artifact is exactly the classifier input.
            saved = pd.read_csv(path)
            if not np.allclose(saved.to_numpy(), generated.to_numpy(), rtol=0, atol=1e-12):
                raise AssertionError(f"{path} does not round-trip")
            generated = saved
            synthetic = evaluator.synthetic_feature_frame(generated, smoking, mode, raw_scaler)
            x, y = evaluator.build_augmented(x_train, y_train, synthetic)
            record(method, x, y, ratio, str(path.relative_to(job_dir)))
            conditions[method].update({"synthetic_file_sha256": evaluator.file_sha256(path), "synthetic_frame_sha256": evaluator.frame_sha256(generated),
                                       "fraction_outside_real_range": evaluator.assert_same_feature_space(x_train, synthetic)})
            quality_rows.append({"experiment": experiment, "split_seed": split_seed, "generator_seed": generator_seed, "ratio": ratio,
                                 "source": method.rsplit("_m", 1)[0], **quality_metrics(minority, generated),
                                 **grid_diagnostics(levels, encoded_minority, generated, minority)})

    pd.DataFrame(rows).to_csv(job_dir / "results.csv", index=False)
    pd.DataFrame(quality_rows).to_csv(job_dir / "quality.csv", index=False)
    manifest = {
        "experiment": experiment, "split_seed": split_seed, "generator_seed": generator_seed, "classifier_seed": classifier_seed,
        "smote_seed": generator_seed, "evaluation_split": mode, "ratios": ratios,
        "augmentation_definition": evaluator.AUGMENTATION_DEFINITION, "n_minority_train": n_minority,
        "dataset_sha256": fingerprint(), "split": {"train_rows": len(x_train), "test_rows": len(x_test),
                                                     "train_class_counts": {str(k): int(v) for k, v in y_train.value_counts().sort_index().items()},
                                                     "test_class_counts": {str(k): int(v) for k, v in y_test.value_counts().sort_index().items()}},
        "generator": {"bond_dim": bond_dim, "reported_bond_dim": model["bond_dim"], "epochs": epochs, "layers": 1, "learning_rate": 0.01,
                      "bits_per_feature": BITS, "training_rows": len(minority), "training_rows_sha256": evaluator.frame_sha256(minority.reset_index(drop=True)),
                      "test_overlap_rows": 0, "model_file_sha256": evaluator.file_sha256(job_dir / "model.pkl"), **diagnostics},
        "feature_schema": {c: str(t) for c, t in x_train.dtypes.items()}, "conditions": conditions,
        "job_seconds": time.perf_counter() - started,
    }
    (job_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    return {"split_seed": split_seed, "generator_seed": generator_seed, "status": "ok", "seconds": manifest["job_seconds"],
            "generator_seconds": generator_seconds, "nll_last": diagnostics["nll_last"], "untrained_flag": diagnostics["untrained_flag"]}


def _job(args: tuple) -> dict:
    try:
        return run_job(*args)
    except Exception as error:  # recorded, never silently skipped
        return {"split_seed": args[1], "generator_seed": args[2], "status": "failed", "error": repr(error), "traceback": traceback.format_exc()}


def source_hashes() -> dict:
    return {path: hashlib.sha256((REPO_ROOT / path).read_bytes()).hexdigest() for path in SOURCE_FILES}


def git_head() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", choices=["B", "C"], required=True)
    parser.add_argument("--split-seeds", nargs="+", type=int, required=True)
    parser.add_argument("--generator-seeds", nargs="+", type=int, required=True)
    parser.add_argument("--ratios", nargs="+", type=int, default=[30, 40, 50])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--bond-dim", type=int, default=32)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    if args.output_root.exists() and any(args.output_root.iterdir()):
        raise FileExistsError(f"{args.output_root} is not empty; use a new output root")
    if args.experiment == "B" and args.split_seeds != [evaluator.FROZEN_SPLIT_SEED]:
        raise ValueError("Experiment B uses --split-seeds 42 only")
    args.output_root.mkdir(parents=True, exist_ok=True)
    started = time.time()
    config = {"experiment": args.experiment, "split_seeds": args.split_seeds, "generator_seeds": args.generator_seeds, "ratios": args.ratios,
              "epochs": args.epochs, "bond_dim": args.bond_dim, "workers": args.workers, "command": sys.argv, "git_head": git_head(),
              "protocol_sha256": hashlib.sha256(PROTOCOL.read_bytes()).hexdigest() if PROTOCOL.exists() else None,
              "source_sha256": source_hashes(), "python": sys.version.split()[0], "started_epoch": started,
              "env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}}
    (args.output_root / "run_config.json").write_text(json.dumps(config, indent=2))
    jobs = [(args.experiment, s, g, args.ratios, args.epochs, args.bond_dim, str(args.output_root)) for s in args.split_seeds for g in args.generator_seeds]
    outcomes = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_job, job) for job in jobs]
        for future in as_completed(futures):
            outcome = future.result()
            outcomes.append(outcome)
            print(json.dumps({k: v for k, v in outcome.items() if k != "traceback"}), flush=True)
    failed = [o for o in outcomes if o["status"] != "ok"]
    (args.output_root / "failed_runs.json").write_text(json.dumps(failed, indent=2))
    ok = [o for o in outcomes if o["status"] == "ok"]
    frames = [pd.read_csv(args.output_root / f"split_{o['split_seed']}" / f"gen_{o['generator_seed']}" / "results.csv") for o in ok]
    quality = [pd.read_csv(args.output_root / f"split_{o['split_seed']}" / f"gen_{o['generator_seed']}" / "quality.csv") for o in ok]
    if frames:
        pd.concat(frames, ignore_index=True).sort_values(["split_seed", "generator_seed", "method"]).to_csv(args.output_root / "per_run_results.csv", index=False)
        pd.concat(quality, ignore_index=True).sort_values(["split_seed", "generator_seed", "source", "ratio"]).to_csv(args.output_root / "per_run_quality.csv", index=False)
    (args.output_root / "run_summary.json").write_text(json.dumps({"jobs": len(jobs), "succeeded": len(ok), "failed": len(failed),
                                                                    "wall_seconds": time.time() - started, "outcomes": outcomes}, indent=2))
    print(f"jobs={len(jobs)} succeeded={len(ok)} failed={len(failed)} wall={time.time() - started:.1f}s")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
