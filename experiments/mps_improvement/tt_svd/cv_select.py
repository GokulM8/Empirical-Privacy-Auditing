"""K-fold cross-fitted hyperparameter selection for the TT-SVD Born machine (training rows only).

The preregistered grid (PREREGISTRATION.md): smoothing in SMOOTHING, per-bond ranks in RANK_CHOICES (capped at
the feasible maximum; duplicates after capping removed). Selection = lowest mean held-out-fold NLL over K folds;
exact ties broken by fewer parameters, then by grid order. Infinite fold NLL (a held-out row on a zero-probability
cell) makes a configuration ineligible. The chosen configuration is then refitted on all the given rows.
"""

from __future__ import annotations

import itertools
import math

import numpy as np

from ttsvd import TTBornMachine, max_ranks, nll

SMOOTHING = [("shrink", 0.1), ("shrink", 0.25), ("shrink", 0.5), ("shrink", 0.75), ("shrink", 0.9), ("shrink", 0.95), ("shrink", 1.0),
             ("add", 0.01), ("add", 0.05), ("add", 0.1), ("add", 0.5)]
RANK_CHOICES = (1, 2, 4, 8)
K = 5


def rank_grid(dims: tuple[int, ...], choices=RANK_CHOICES, global_cap: bool = False) -> list[tuple]:
    caps = max_ranks(dims)
    if global_cap:  # binary-site layout: one global maximum rank (per-bond grids are infeasible over 15 bonds)
        grid = [tuple(min(r, m) for m in caps) for r in choices]
    else:
        grid = [tuple(min(r, m) for r, m in zip(combo, caps)) for combo in itertools.product(choices, repeat=len(caps))]
    return list(dict.fromkeys(grid))


def folds(n: int, k: int, seed: int) -> list[np.ndarray]:
    perm = np.random.default_rng(seed).permutation(n)
    return [np.sort(perm[i::k]) for i in range(k)]


def cross_fit_select(levels: np.ndarray, dims: tuple[int, ...], seed: int, *, kind: str = "born", global_cap: bool = False,
                     choices=RANK_CHOICES, smoothing=SMOOTHING, k: int = K) -> dict:
    fold_idx = folds(len(levels), k, seed)
    results = []
    for order, ((method, param), ranks) in enumerate(itertools.product(smoothing, rank_grid(dims, choices, global_cap))):
        scores = []
        for i in range(k):
            hold = fold_idx[i]
            train = np.setdiff1d(np.arange(len(levels)), hold, assume_unique=True)
            m = TTBornMachine(method, param, ranks, kind).fit(levels[train], dims)
            scores.append(nll(m, levels[hold]))
        mean = float(np.mean(scores)) if all(math.isfinite(s) for s in scores) else math.inf
        results.append({"order": order, "method": method, "param": param, "ranks": ranks, "cv_nll": mean,
                        "cv_nll_sd": float(np.std(scores)) if math.isfinite(mean) else math.inf,
                        "n_parameters": m.diagnostics["n_parameters"]})
    eligible = [r for r in results if math.isfinite(r["cv_nll"])]
    if not eligible:
        raise RuntimeError("no configuration has finite cross-fitted NLL")
    best = min(eligible, key=lambda r: (r["cv_nll"], r["n_parameters"], r["order"]))
    model = TTBornMachine(best["method"], best["param"], best["ranks"], kind).fit(levels, dims)
    return {"best": best, "grid": results, "model": model, "n_configs": len(results), "k": k, "fold_seed": seed}
