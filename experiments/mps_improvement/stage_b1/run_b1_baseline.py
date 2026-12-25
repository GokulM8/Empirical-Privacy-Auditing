#!/usr/bin/env python3
"""Stage B1, step 2: reproduce the baseline MPS-QCBM on the prespecified B1 partitions (see PLAN.md).

Two parts, both on training rows only (each split's test partition is discarded on receipt):

  provenance  replays the Phase A held-out runs exactly (split 42, Phase A 80/20 partition, encoder fitted
              on all minority-train rows, seed 42, D32 and D64) with the unmodified train_mps, and checks the
              instrumented trainer below is bit-identical to train_mps on the same configuration.
  baseline    the unmodified generator (0.1*randn init, floored dense loss, Adam lr 0.01, 50 epochs, D32) on
              the B1 fit rows of splits 42/102/256 with generator seeds 11/22/33, instrumented per epoch, scored on
              the stop and assess rows next to the independent-feature baseline and the dependence references.

No classifier is trained and no candidate change (R1-R4) is used. Writes to a new directory and refuses a
non-empty one. Run with:

  OMP_NUM_THREADS=1 /opt/miniconda3/bin/python -I experiments/mps_improvement/stage_b1/run_b1_baseline.py \
      --output experiments/mps_improvement/stage_b1/baseline_20261025 --workers 3
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import itertools
import math
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import b1_common as c  # noqa: E402
from evaluate_generation import metrics as quality_metrics  # noqa: E402
from generator_status import LEVELS, generator_status, partition_function  # noqa: E402
from mps_qcbm import _amplitudes, _states, sample, train_mps  # noqa: E402
from prepare_data import CONTINUOUS_FEATURES, fit_minmax_on_minority, load_raw_train_test  # noqa: E402

PHASE_A = c.REPO / "experiments" / "mps_improvement" / "phase_a_diagnostics_20261025"
BASELINE = {"init": "0.1 * randn (torch.manual_seed(seed or 0))", "loss": "dense floored NLL: p = (psi^2 + 1e-8) / sum(psi^2 + 1e-8)",
            "optimizer": "Adam lr 0.01, full batch, torch defaults (betas 0.9/0.999, eps 1e-8)", "epochs": 50, "bond_dim": 32,
            "layers": 1, "dtype": "float32", "encoding": "16-level uniform MinMax grid per feature, 4 bits, feature-major qubit order",
            "smoothing": c.SMOOTHING, "stopping": "fixed 50 epochs, final parameters"}
SOURCES = ["experiments/experiment_B_mps_qcbm/mps_qcbm.py", "experiments/experiment_B_mps_qcbm/prepare_data.py",
           "experiments/experiment_B_mps_qcbm/evaluate_generation.py", "experiments/mps_improvement/generator_status.py",
           "experiments/mps_improvement/stage_b1/b1_common.py", "experiments/mps_improvement/stage_b1/run_b1_baseline.py"]


# ---------------------------------------------------------------- trainer

def train_instrumented(counts: np.ndarray, *, bond_dim: int, epochs: int, seed: int, lr: float = 0.01,
                       smoothing: float = c.SMOOTHING, n_features: int = c.N_FEATURES, bits: int = c.BITS,
                       stop_cells: np.ndarray | None = None) -> dict:
    """Operation-for-operation copy of mps_qcbm.train_mps plus per-epoch instrumentation.

    Instrumentation only reads tensors (detached copies, float64 numpy contractions), so the parameter
    trajectory and the returned probs are bit-identical to train_mps (checked in provenance and tests).
    Per-epoch stop-row NLL uses the pre-step probabilities, i.e. the same parameters as that epoch's loss.
    """
    torch.manual_seed(seed or 0)
    sites = n_features * bits
    ranks = [1] + [min(bond_dim, 2 ** min(i + 1, sites - i - 1)) for i in range(sites - 1)] + [1]
    cores = [torch.nn.Parameter(torch.randn(ranks[i], 2, ranks[i + 1]) * 0.1) for i in range(sites)]
    optimizer = torch.optim.Adam(cores, lr=lr)
    state_bits = _states(n_features, bits)
    counts = np.asarray(counts, dtype=float)
    observed = torch.from_numpy(counts / counts.sum()).float()
    initial = [core.detach().clone() for core in cores]
    n_states = 2 ** sites
    history, curve = [], []
    for epoch in range(epochs):
        before = [core.detach().clone() for core in cores]
        optimizer.zero_grad()
        amplitudes = _amplitudes(cores, state_bits)
        probs = amplitudes.square() + smoothing
        probs = probs / probs.sum()
        loss = -(observed * probs.log()).sum()
        loss.backward()
        grads = torch.cat([core.grad.reshape(-1) for core in cores])
        optimizer.step()
        history.append({"epoch": epoch + 1, "negative_log_likelihood": float(loss.detach())})
        p = probs.detach().double().numpy()
        z = partition_function([b.numpy() for b in before])
        curve.append({"epoch": epoch + 1, "train_nll": float(loss.detach()),
                      "stop_nll": float(-np.log(p[stop_cells]).mean()) if stop_cells is not None else None,
                      "Z": z, "floor_ratio": z / (n_states * smoothing), "grad_norm": float(grads.norm()),
                      "grad_abs_max": float(grads.abs().max()), "frac_grad_above_adam_eps": float((grads.abs() > c.ADAM_EPS).float().mean()),
                      "param_step_norm": math.sqrt(sum(float((core.detach() - b).square().sum()) for core, b in zip(cores, before))),
                      "max_cell_prob": float(p.max()), "prob_sum_minus_1": float(p.sum() - 1), "loss_finite": bool(math.isfinite(float(loss.detach()))),
                      "grads_finite": bool(torch.isfinite(grads).all())})
    with torch.no_grad():
        final = _amplitudes(cores, state_bits).square().numpy() + smoothing
    final /= final.sum()
    drift = math.sqrt(sum(float((core.detach() - i).square().sum()) for core, i in zip(cores, initial)))
    init_norm = math.sqrt(sum(float(i.square().sum()) for i in initial))
    return {"probs": final, "cores": [core.detach().numpy() for core in cores], "history": history, "bond_dim": bond_dim,
            "layers": 1, "bits": sites, "n_features": n_features, "curve": curve,
            "Z_init": partition_function([i.numpy() for i in initial]), "Z_final": partition_function([core.detach().numpy() for core in cores]),
            "relative_param_drift": drift / init_norm, "init_param_norm": init_norm}


# ---------------------------------------------------------------- reference models

def tree_logprob(fit: np.ndarray, ev: np.ndarray, edges: list[tuple[int, int]], alpha: float = c.MARGINAL_ALPHA) -> np.ndarray:
    """Per-row log p under a forest of pairwise conditionals (same factorisation as phase_a_dependence.tree_nll).
    Re-implemented here so this script never imports the downstream-evaluation stack."""
    L = c.N_LEVELS
    adjacency = {j: set() for j in range(fit.shape[1])}
    for a, b in edges:
        adjacency[a].add(b); adjacency[b].add(a)
    parent, seen = {}, set()
    for root in range(fit.shape[1]):
        if root in seen:
            continue
        seen.add(root)
        frontier = [root]
        while frontier:
            node = frontier.pop()
            for nb in adjacency[node] - seen:
                parent[nb] = node; seen.add(nb); frontier.append(nb)
    marg = c.marginal_tables(fit, L, alpha)
    logp = np.zeros(len(ev))
    for j in range(fit.shape[1]):
        if j in parent:
            table = np.full((L, L), alpha)
            np.add.at(table, (fit[:, parent[j]], fit[:, j]), 1)
            cond = table / table.sum(1, keepdims=True)
            logp += np.log(cond[ev[:, parent[j]], ev[:, j]])
        else:
            logp += np.log(marg[j][ev[:, j]])
    return logp


def chow_liu_edges(fit: np.ndarray) -> list[tuple[int, int]]:
    def mi(a, b):
        table = np.zeros((c.N_LEVELS, c.N_LEVELS))
        np.add.at(table, (fit[:, a], fit[:, b]), 1)
        return c.mutual_information_from_joint(table)
    order = sorted(((mi(a, b), a, b) for a, b in itertools.combinations(range(fit.shape[1]), 2)), reverse=True)
    component, edges = list(range(fit.shape[1])), []
    for _, a, b in order:
        if component[a] != component[b]:
            old = component[b]
            component = [component[a] if x == old else x for x in component]
            edges.append((a, b))
    return edges


def reference_rows(split: int, fit: np.ndarray, sets: dict[str, np.ndarray], partition: str) -> list[dict]:
    names = CONTINUOUS_FEATURES
    models = {"uniform": None, "independent marginals (add-0.5)": []}
    models.update({f"pair {names[a]}~{names[b]}": [(a, b)] for a, b in itertools.combinations(range(4), 2)})
    cl = chow_liu_edges(fit)
    models["Chow-Liu tree " + ", ".join(f"{names[a]}~{names[b]}" for a, b in cl)] = cl
    rows = []
    for model, edges in models.items():
        row = {"partition": partition, "split_seed": split, "model": model}
        for name, ev in sets.items():
            row[f"{name}_nll"] = c.uniform_nll() if edges is None else float(-tree_logprob(fit, ev, edges).mean())
        rows.append(row)
    return rows


# ---------------------------------------------------------------- diagnostics

def bits_to_levels(bits: np.ndarray) -> np.ndarray:
    return bits.reshape(len(bits), c.N_FEATURES, c.BITS).dot(2 ** np.arange(c.BITS - 1, -1, -1))


def model_fidelity(probs: np.ndarray, fit: np.ndarray, assess: np.ndarray, label: dict) -> tuple[list[dict], list[dict]]:
    joint = probs.reshape([c.N_LEVELS] * c.N_FEATURES)
    feature_rows, pair_rows = [], []
    for j, name in enumerate(CONTINUOUS_FEATURES):
        model_marg = joint.sum(axis=tuple(k for k in range(c.N_FEATURES) if k != j))
        feature_rows.append({**label, "feature": name, "tv_model_vs_fit": c.total_variation(model_marg, c.empirical_marginal(fit, j)),
                             "tv_model_vs_assess": c.total_variation(model_marg, c.empirical_marginal(assess, j)),
                             "tv_fit_vs_assess": c.total_variation(c.empirical_marginal(fit, j), c.empirical_marginal(assess, j)),
                             "model_mass_on_unoccupied_fit_levels": float(model_marg[np.bincount(fit[:, j], minlength=c.N_LEVELS) == 0].sum())})
    for a, b in itertools.combinations(range(c.N_FEATURES), 2):
        pair = joint.sum(axis=tuple(k for k in range(c.N_FEATURES) if k not in (a, b)))
        emp = {}
        for name, rows in (("fit", fit), ("assess", assess)):
            table = np.zeros((c.N_LEVELS, c.N_LEVELS))
            np.add.at(table, (rows[:, a], rows[:, b]), 1)
            emp[name] = c.mutual_information_from_joint(table)
        pair_rows.append({**label, "pair": f"{CONTINUOUS_FEATURES[a]}~{CONTINUOUS_FEATURES[b]}", "mi_model": c.mutual_information_from_joint(pair),
                          "mi_fit_empirical": emp["fit"], "mi_assess_empirical": emp["assess"]})
    return feature_rows, pair_rows


def synthetic_quality(levels: np.ndarray, decoded: pd.DataFrame, part: dict, fit_levels: np.ndarray, assess_levels: np.ndarray, label: dict) -> dict:
    fit_raw = part["fit"][CONTINUOUS_FEATURES].reset_index(drop=True)
    assess_raw = part["assess"][CONTINUOUS_FEATURES].reset_index(drop=True)
    row = {**label, "n_synthetic": len(levels)}
    row["unique_cell_fraction"] = len(np.unique(levels, axis=0)) / len(levels)
    fit_cells = set(c.cell_index(fit_levels))
    row["fraction_in_fit_occupied_cells"] = float(np.isin(c.cell_index(levels), list(fit_cells)).mean())
    row["exact_raw_copies_of_fit_rows"] = int(decoded.round(6).merge(fit_raw.round(6).drop_duplicates(), how="inner").shape[0])
    mu, sd = fit_raw.mean(), fit_raw.std(ddof=0)
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=1).fit(((fit_raw - mu) / sd).to_numpy())
    dist = nn.kneighbors(((decoded - mu) / sd).to_numpy())[0][:, 0]
    row["median_nn_distance_to_fit_std"] = float(np.median(dist))
    row["near_copy_fraction_nn_lt_0.01sd"] = float((dist < 0.01).mean())
    for j, name in enumerate(CONTINUOUS_FEATURES):
        row[f"tv_levels_vs_assess_{name}"] = c.total_variation(c.empirical_marginal(levels, j), c.empirical_marginal(assess_levels, j))
    row.update({f"vs_assess_{k}": v for k, v in quality_metrics(assess_raw, decoded).items() if not isinstance(v, str)})
    row.update({f"vs_fit_{k}": v for k, v in quality_metrics(fit_raw, decoded).items() if k.endswith("within_training_range") or k == "dataset_range_plausibility_rate"})
    return row


# ---------------------------------------------------------------- jobs

def _phase_a_setup():
    """Exactly Phase A's held-out setup: encoder on all minority-train rows, 80/20 cut, permutation order."""
    raw_train, _test_discarded = load_raw_train_test(seed=42)
    del _test_discarded
    minority = raw_train.loc[raw_train.diabetes.eq(1), CONTINUOUS_FEATURES]
    scaler = fit_minmax_on_minority(raw_train)
    from mps_qcbm import encode
    encoded = encode(scaler.transform(minority), c.BITS)
    perm = np.random.default_rng(c.PARTITION_SEED).permutation(len(encoded))
    cut = int(0.8 * len(encoded))
    return encoded[perm[:cut]], encoded[perm[cut:]]


def run_job(job: dict) -> dict:
    torch.set_num_threads(1)
    started = time.perf_counter()
    kind = job["kind"]
    if kind.startswith("provenance"):
        fit, val = _phase_a_setup()
        counts = c.cell_counts(fit)
        if kind == "provenance_train_mps":
            model = train_mps(counts, (c.STATES,), bond_dim=job["bond_dim"], epochs=50, seed=job["seed"])
        else:
            model = train_instrumented(counts, bond_dim=job["bond_dim"], epochs=50, seed=job["seed"])
        probs = np.asarray(model["probs"])
        ev = c.cell_counts(val).astype(float)  # Phase A's formula verbatim (count-weighted, log of the float32 probs)
        return {"job": job, "probs": probs, "validation_nll": float(-(ev * np.log(probs)).sum() / ev.sum()),
                "marginal_validation_nll": float(-c.marginal_logprob(fit, val).mean()), "seconds": time.perf_counter() - started,
                "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30}

    part = c.load_partitions(job["split_seed"])
    scaler = c.fit_grid_scaler(part["fit"])
    enc = {name: c.encode_grid(part[name], scaler)[0] for name in ("fit", "stop", "assess")}
    model = train_instrumented(c.cell_counts(enc["fit"]), bond_dim=job["bond_dim"], epochs=job["epochs"], seed=job["seed"],
                               stop_cells=c.cell_index(enc["stop"]))
    probs = np.asarray(model["probs"]).astype(np.float64)
    loglik = {name: np.log(probs[c.cell_index(enc[name])]) for name in ("fit", "stop", "assess")}
    marg = {name: c.marginal_logprob(enc["fit"], enc[name]) for name in ("stop", "assess")}
    label = {"split_seed": job["split_seed"], "generator_seed": job["seed"], "bond_dim": job["bond_dim"], "candidate": "baseline"}
    curve = model["curve"]
    status = generator_status(model, validation_nll=float(-loglik["assess"].mean()), marginal_validation_nll=float(-marg["assess"].mean()),
                              margin=c.GATE_MARGIN)
    escape = next((h["epoch"] for h in curve if h["train_nll"] < c.uniform_nll() - 0.01), None)
    run = {**label, "epochs": job["epochs"], "selected_epoch": job["epochs"], "Z_init": model["Z_init"], "Z_final": model["Z_final"],
           "floor_ratio_init": model["Z_init"] / (c.STATES * c.SMOOTHING), "relative_param_drift": model["relative_param_drift"],
           "escape_epoch": escape, "train_nll_last": curve[-1]["train_nll"],
           "train_nll_drop_last10": curve[-11]["train_nll"] - curve[-1]["train_nll"] if len(curve) > 10 else None,
           "fit_nll_final": float(-loglik["fit"].mean()), "stop_nll": float(-loglik["stop"].mean()), "assess_nll": float(-loglik["assess"].mean()),
           "marginal_stop_nll": float(-marg["stop"].mean()), "marginal_assess_nll": float(-marg["assess"].mean()),
           "assess_minus_marginal": float(-loglik["assess"].mean() + marg["assess"].mean()),
           "stop_minus_marginal": float(-loglik["stop"].mean() + marg["stop"].mean()),
           "probs_sum_minus_1": float(probs.sum() - 1), "probs_finite": bool(np.isfinite(probs).all()),
           "all_losses_finite": all(h["loss_finite"] for h in curve), "all_grads_finite": all(h["grads_finite"] for h in curve),
           "max_abs_prob_sum_error_during_training": max(abs(h["prob_sum_minus_1"]) for h in curve),
           "status_highest": status["highest"], **{f"status_{k}": status[k] for k in LEVELS}}
    features, pairs = model_fidelity(probs, enc["fit"], enc["assess"], label)
    bits = sample(model, c.N_SYNTHETIC, seed=job["seed"])
    levels = bits_to_levels(bits)
    # sampling consistency: empirical cell frequencies of the drawn sample against the model it came from
    run["sample_vs_model_tv"] = c.total_variation(np.bincount(c.cell_index(levels), minlength=c.STATES) / len(levels), probs)
    rng = np.random.default_rng(job["seed"] * 1000 + 500)  # protocol seed rule for the marginal control
    ctrl = np.column_stack([rng.choice(enc["fit"][:, j], c.N_SYNTHETIC) for j in range(c.N_FEATURES)])
    quality = [synthetic_quality(levels, c.decode_grid(levels, scaler), part, enc["fit"], enc["assess"], {**label, "source": "mps"}),
               synthetic_quality(ctrl, c.decode_grid(ctrl, scaler), part, enc["fit"], enc["assess"], {**label, "source": "ctrl_marginal_fit_rows"})]
    run["seconds"] = time.perf_counter() - started
    run["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30
    return {"job": job, "run": run, "curve": [{**label, **h} for h in curve], "features": features, "pairs": pairs, "quality": quality,
            "loglik": {f"s{job['split_seed']}_g{job['seed']}_D{job['bond_dim']}_{k}": v for k, v in loglik.items() if k != "fit"}}


# ---------------------------------------------------------------- split-level tables (no training)

def split_tables(split: int) -> dict:
    part = c.load_partitions(split)
    scaler = c.fit_grid_scaler(part["fit"])
    enc, clipped = {}, {}
    for name in ("fit", "stop", "assess"):
        enc[name], clipped[name] = c.encode_grid(part[name], scaler)
    partition = {"split_seed": split, "minority_train_rows": len(part["minority"]),
                 **{f"n_{k}": len(v) for k, v in part["idx"].items()}, **{f"sha256_{k}_rows": c.index_hash(v) for k, v in part["idx"].items()},
                 "disjoint": not (set(part["idx"]["fit"]) & set(part["idx"]["stop"]) or set(part["idx"]["fit"]) & set(part["idx"]["assess"])
                                  or set(part["idx"]["stop"]) & set(part["idx"]["assess"])),
                 "covers_all_minority_rows": sum(len(v) for v in part["idx"].values()) == len(part["minority"]),
                 **{f"clipped_entries_{k}": v for k, v in clipped.items()},
                 **{f"scaler_min_{f}": v for f, v in zip(CONTINUOUS_FEATURES, scaler.data_min_)},
                 **{f"scaler_max_{f}": v for f, v in zip(CONTINUOUS_FEATURES, scaler.data_max_)},
                 "test_split_used": False}
    encoding = []
    for j, feature in enumerate(CONTINUOUS_FEATURES):
        raw = part["fit"][feature].to_numpy(float)
        decoded = c.decode_grid(enc["fit"], scaler)[feature].to_numpy()
        values = np.unique(raw)
        scaled = (values - scaler.data_min_[j]) / scaler.data_range_[j]
        level_of = dict(zip(values, np.clip(np.rint(scaled * (c.N_LEVELS - 1)), 0, c.N_LEVELS - 1).astype(int))) if len(values) <= 20 else {}
        merged = {}
        for v, lvl in level_of.items():
            merged.setdefault(lvl, []).append(v)
        p_raw = np.unique(raw, return_counts=True)[1] / len(raw)
        p_lvl = np.bincount(enc["fit"][:, j], minlength=c.N_LEVELS) / len(raw)
        p_lvl = p_lvl[p_lvl > 0]
        err = decoded - raw
        encoding.append({"split_seed": split, "feature": feature, "fit_unique_raw_values": len(values),
                         "assess_values_unseen_in_fit": int((~np.isin(part["assess"][feature].to_numpy(float), values)).sum()),
                         "occupied_levels_fit": int(len(np.unique(enc["fit"][:, j]))), "grid_step": (raw.max() - raw.min()) / (c.N_LEVELS - 1),
                         "merged_value_groups": "; ".join("|".join(f"{v:g}" for v in vs) for vs in merged.values() if len(vs) > 1),
                         "quantization_rmse": float(np.sqrt(np.mean(err ** 2))), "rmse_over_sd": float(np.sqrt(np.mean(err ** 2)) / raw.std()),
                         "decoded_values_never_observed_fraction": float((~np.isin(np.round(decoded, 6), np.round(values, 6))).mean()),
                         "entropy_raw_values_nats": float(-(p_raw * np.log(p_raw)).sum()),
                         "entropy_grid_levels_nats": float(-(p_lvl * np.log(p_lvl)).sum()),
                         "information_lost_by_grid_nats": float(-(p_raw * np.log(p_raw)).sum() + (p_lvl * np.log(p_lvl)).sum())})
    refs = reference_rows(split, enc["fit"], {"stop": enc["stop"], "assess": enc["assess"]}, "B1 fit/stop/assess")
    marg = {name: c.marginal_logprob(enc["fit"], enc[name]) for name in ("stop", "assess")}
    return {"partition": partition, "encoding": encoding, "references": refs,
            "loglik": {f"s{split}_marginal_{k}": v for k, v in marg.items()}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    out = c.ensure_new_output_dir(args.output)
    started = time.time()
    config = {"stage": "B1 step 2: baseline reproduction", "command": sys.argv, "baseline_generator": BASELINE,
              "splits": c.SPLITS, "generator_seeds": c.GENERATOR_SEEDS, "partition_seed": c.PARTITION_SEED,
              "fractions": {"fit": c.FIT_FRACTION, "stop": c.STOP_FRACTION, "assess": 1 - c.FIT_FRACTION - c.STOP_FRACTION},
              "marginal_alpha": c.MARGINAL_ALPHA, "gate_margin": c.GATE_MARGIN, "n_synthetic": c.N_SYNTHETIC,
              "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")}, "workers": args.workers,
              "test_split_used": False, "downstream_classifier_used": False, "environment": c.environment(),
              "source_sha256": {s: c.sha256_file(c.REPO / s) for s in SOURCES}}
    c.write_json(out / "config.json", config)

    splits = [split_tables(s) for s in c.SPLITS]
    pd.DataFrame([s["partition"] for s in splits]).to_csv(out / "partitions.csv", index=False)
    pd.DataFrame([r for s in splits for r in s["encoding"]]).to_csv(out / "encoding_diagnostics.csv", index=False)
    fit_a, val_a = _phase_a_setup()
    refs = [r for s in splits for r in s["references"]] + reference_rows(42, fit_a, {"assess": val_a}, "Phase A 80/20 (provenance)")
    pd.DataFrame(refs).to_csv(out / "reference_models.csv", index=False)

    jobs = [{"kind": "provenance_train_mps", "bond_dim": 64, "seed": 42}, {"kind": "provenance_train_mps", "bond_dim": 32, "seed": 42},
            {"kind": "provenance_instrumented", "bond_dim": 32, "seed": 42}]
    jobs += [{"kind": "baseline", "split_seed": s, "seed": g, "bond_dim": 32, "epochs": 50} for s in c.SPLITS for g in c.GENERATOR_SEEDS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(run_job, jobs))
    for r in results:
        print({k: v for k, v in (r.get("run") or {**r["job"], "validation_nll": r.get("validation_nll")}).items()
               if k in ("kind", "split_seed", "generator_seed", "bond_dim", "assess_nll", "assess_minus_marginal", "validation_nll", "seconds")}, flush=True)

    prov = {r["job"]["kind"] + f"_D{r['job']['bond_dim']}": r for r in results if r["job"]["kind"].startswith("provenance")}
    phase_a = pd.read_csv(PHASE_A / "heldout_likelihood.csv").set_index("model")["validation_nll"]
    phase_a_dep = pd.read_csv(PHASE_A / "dependence_heldout.csv")
    phase_a_dep = phase_a_dep[phase_a_dep.alpha.eq(0.5)].set_index("model")["validation_nll"]
    ref_a = {r["model"]: r["assess_nll"] for r in refs if r["partition"].startswith("Phase A")}
    provenance = {
        "D32_validation_nll": prov["provenance_train_mps_D32"]["validation_nll"], "D32_phase_a": float(phase_a["MPS-QCBM heldout_D32_seed42"]),
        "D64_validation_nll": prov["provenance_train_mps_D64"]["validation_nll"], "D64_phase_a": float(phase_a["MPS-QCBM heldout_D64_seed42"]),
        "marginal_validation_nll": prov["provenance_train_mps_D32"]["marginal_validation_nll"],
        "marginal_phase_a": float(phase_a["independent marginals (add-0.5)"]),
        "instrumented_probs_bit_identical_to_train_mps": bool(np.array_equal(prov["provenance_train_mps_D32"]["probs"], prov["provenance_instrumented_D32"]["probs"])),
        "dependence_references_vs_phase_a_max_abs_diff": max(abs(ref_a[m] - phase_a_dep[m]) for m in phase_a_dep.index if m in ref_a),
        "dependence_references_compared": [m for m in phase_a_dep.index if m in ref_a],
        "seconds": {k: v["seconds"] for k, v in prov.items()}, "peak_rss_gb": {k: v["peak_rss_gb"] for k, v in prov.items()}}
    provenance["reproduced"] = bool(abs(provenance["D32_validation_nll"] - provenance["D32_phase_a"]) < 1e-9
                                    and abs(provenance["D64_validation_nll"] - provenance["D64_phase_a"]) < 1e-9
                                    and abs(provenance["marginal_validation_nll"] - provenance["marginal_phase_a"]) < 1e-10
                                    and provenance["instrumented_probs_bit_identical_to_train_mps"]
                                    and provenance["dependence_references_vs_phase_a_max_abs_diff"] < 1e-10)
    c.write_json(out / "provenance.json", provenance)

    base = [r for r in results if r["job"]["kind"] == "baseline"]
    runs = pd.DataFrame([r["run"] for r in base]).sort_values(["split_seed", "generator_seed"])
    runs.to_csv(out / "baseline_runs.csv", index=False)
    pd.DataFrame([row for r in base for row in r["curve"]]).to_csv(out / "learning_curves.csv", index=False)
    pd.DataFrame([row for r in base for row in r["features"]]).to_csv(out / "feature_fidelity.csv", index=False)
    pd.DataFrame([row for r in base for row in r["pairs"]]).to_csv(out / "dependency_preservation.csv", index=False)
    pd.DataFrame([row for r in base for row in r["quality"]]).to_csv(out / "synthetic_quality.csv", index=False)
    np.savez_compressed(out / "per_row_loglik.npz", **{k: v for r in base for k, v in r["loglik"].items()},
                        **{k: v for s in splits for k, v in s["loglik"].items()})

    split_summary = runs.groupby("split_seed").agg(assess_minus_marginal_mean=("assess_minus_marginal", "mean"),
                                                   assess_minus_marginal_sd=("assess_minus_marginal", "std"),
                                                   assess_nll_mean=("assess_nll", "mean"), marginal_assess_nll=("marginal_assess_nll", "first"),
                                                   escape_epoch_max=("escape_epoch", "max"), seconds_mean=("seconds", "mean")).reset_index()
    split_summary.to_csv(out / "baseline_split_summary.csv", index=False)
    integrity = {"provenance_reproduced": provenance["reproduced"],
                 "partitions_disjoint_and_complete": bool(all(s["partition"]["disjoint"] and s["partition"]["covers_all_minority_rows"] for s in splits)),
                 "all_runs_numerically_clean": bool(runs.status_numerically_clean.all()),
                 "all_losses_and_grads_finite": bool(runs.all_losses_finite.all() and runs.all_grads_finite.all()),
                 "max_abs_prob_sum_error": float(runs.probs_sum_minus_1.abs().max()), "test_split_used": False,
                 "wall_seconds": time.time() - started}
    c.write_json(out / "integrity.json", integrity)
    c.write_json(out / "output_sha256.json", {p.name: c.sha256_file(p) for p in sorted(out.iterdir()) if p.is_file() and not p.name.startswith("._")})
    print(split_summary.to_string(index=False))
    print(integrity)
    if not all(v for k, v in integrity.items() if isinstance(v, bool) and k != "test_split_used"):
        sys.exit(1)


if __name__ == "__main__":
    main()
