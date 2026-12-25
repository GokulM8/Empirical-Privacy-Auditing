"""Regularised MPS Born machine by truncated TT-SVD (task Phase 2). Classical tensor-network model; no quantum claim.

Born construction (default):
  1. joint histogram N of the encoded training rows over the site dims (counts, sum n);
  2. smoothing:  "add":    P_s = (N + alpha) / (n + alpha * S)                      (S = number of cells)
                 "shrink": P_s = (1 - lam) * N / n + lam * P_ind,  P_ind = product of add-0.5 marginals fitted on
                           the same rows (the independent-feature baseline); lam = 1 IS the baseline;
  3. A = sqrt(P_s) elementwise;
  4. sequential truncated TT-SVD of A with per-bond ranks r_k (r_k <= min(prod left dims, prod right dims));
  5. P_model = A_tt^2 / Z with Z = sum A_tt^2, enumerated exactly (S <= 65,536 here) and cross-checked by transfer
     contraction. Squares are >= 0, so P_model is always a valid distribution: the Born-machine guarantee.
Guarantees: nonnegativity and exact normalisation (to float64 rounding); with full ranks A_tt = A so P_model = P_s.
Limitations: truncated TT-SVD is quasi-optimal (not the best rank-r Born fit for NLL); P_model can assign ~0 to
cells where the truncated A_tt crosses zero (reported as min probability; it is not floored).
Comparator ("direct"): TT-SVD of P_s itself; negative entries after truncation are clipped to 0 and renormalised
(counts, negative mass and the TV effect are recorded).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np


def joint_counts(levels: np.ndarray, dims: tuple[int, ...]) -> np.ndarray:
    flat = np.ravel_multi_index(np.asarray(levels, dtype=np.int64).T, dims)
    return np.bincount(flat, minlength=int(np.prod(dims))).reshape(dims).astype(float)


def marginal_tables(levels: np.ndarray, dims: tuple[int, ...], alpha: float = 0.5) -> list[np.ndarray]:
    n = len(levels)
    return [(np.bincount(levels[:, k], minlength=d) + alpha) / (n + alpha * d) for k, d in enumerate(dims)]


def independent_product(levels: np.ndarray, dims: tuple[int, ...], alpha: float = 0.5) -> np.ndarray:
    p = np.ones(())
    for t in marginal_tables(levels, dims, alpha):
        p = np.multiply.outer(p, t)
    return p


def smooth(counts: np.ndarray, p_ind: np.ndarray, method: str, param: float) -> np.ndarray:
    n = counts.sum()
    if method == "add":
        p = (counts + param) / (n + param * counts.size)
    elif method == "shrink":
        p = (1 - param) * counts / n + param * p_ind
    else:
        raise ValueError(method)
    return p / p.sum()


def max_ranks(dims: tuple[int, ...]) -> list[int]:
    return [min(int(np.prod(dims[:k + 1])), int(np.prod(dims[k + 1:]))) for k in range(len(dims) - 1)]


def tt_svd(tensor: np.ndarray, ranks: list[int]) -> tuple[list[np.ndarray], dict]:
    """Sequential truncated TT-SVD. Returns cores (r_{k-1}, d_k, r_k) and per-bond discarded singular-value mass."""
    dims = tensor.shape
    if len(ranks) != len(dims) - 1:
        raise ValueError("need one rank per bond")
    cores, discarded, effective = [], [], []
    rest, r_prev = tensor.reshape(1, -1), 1
    for k, d in enumerate(dims[:-1]):
        mat = rest.reshape(r_prev * d, -1)
        u, s, vt = np.linalg.svd(mat, full_matrices=False)
        r = int(min(ranks[k], len(s)))
        tot = float((s ** 2).sum())
        discarded.append(float((s[r:] ** 2).sum() / tot) if tot > 0 else 0.0)
        effective.append(int((s[:r] > 1e-12 * max(s[0], 1e-300)).sum()))
        cores.append(u[:, :r].reshape(r_prev, d, r))
        rest, r_prev = s[:r, None] * vt[:r], r
    cores.append(rest.reshape(r_prev, dims[-1], 1))
    return cores, {"discarded_sv_mass": discarded, "effective_ranks": effective}


def contract(cores: list[np.ndarray]) -> np.ndarray:
    out = cores[0]
    for core in cores[1:]:
        out = np.tensordot(out, core, axes=([out.ndim - 1], [0]))
    return out.reshape([c.shape[1] for c in cores])


def born_partition(cores: list[np.ndarray]) -> float:
    """Z = sum_x A(x)^2 by transfer-matrix contraction (independent of the dense enumeration)."""
    env = np.ones((1, 1))
    for c in cores:
        env = np.einsum("ab,asc,bsd->cd", env, c, c)
    return float(env[0, 0])


@dataclass
class TTBornMachine:
    method: str = "shrink"
    param: float = 0.5
    ranks: tuple = (1, 1, 4)
    kind: str = "born"          # "born" (default) or "direct" (comparator)
    diagnostics: dict = field(default_factory=dict)

    def fit(self, levels: np.ndarray, dims: tuple[int, ...]) -> "TTBornMachine":
        t0 = time.perf_counter()
        self.dims = tuple(dims)
        counts = joint_counts(levels, self.dims)
        p_ind = independent_product(levels, self.dims)
        p_s = smooth(counts, p_ind, self.method, self.param)
        target = np.sqrt(p_s) if self.kind == "born" else p_s
        ranks = [min(r, m) for r, m in zip(self.ranks, max_ranks(self.dims))]
        self.cores, info = tt_svd(target, ranks)
        approx = contract(self.cores)
        if self.kind == "born":
            raw = approx ** 2
            z_dense, z_transfer = float(raw.sum()), born_partition(self.cores)
            probs = raw / z_dense
            neg = {"negative_cells": 0, "negative_mass": 0.0}
            recon = float(np.linalg.norm(approx - target) / np.linalg.norm(target))
        else:
            neg_mask = approx < 0
            neg = {"negative_cells": int(neg_mask.sum()), "negative_mass": float(-approx[neg_mask].sum())}
            clipped = np.where(neg_mask, 0.0, approx)
            z_dense = z_transfer = float(clipped.sum())
            probs = clipped / z_dense
            recon = float(np.linalg.norm(approx - target) / np.linalg.norm(target))
            neg["tv_clipped_vs_unclipped_normalised"] = float(0.5 * np.abs(probs - approx / approx.sum()).sum())
        self.probs = probs
        self.flat = probs.reshape(-1)
        self.diagnostics = {**info, **neg, "ranks_requested": list(self.ranks), "ranks_used": [c.shape[2] for c in self.cores[:-1]],
                            "reconstruction_rel_error": recon, "tv_model_vs_smoothed": float(0.5 * np.abs(probs - p_s).sum()),
                            "Z_dense": z_dense, "Z_transfer": z_transfer,
                            "normalisation_error": float(abs(self.flat.sum() - 1.0)), "min_prob": float(self.flat.min()),
                            "zero_prob_cells": int((self.flat <= 0).sum()), "n_parameters": int(sum(c.size for c in self.cores)),
                            "fit_seconds": time.perf_counter() - t0}
        return self

    def logprob(self, levels: np.ndarray) -> np.ndarray:
        flat = np.ravel_multi_index(np.asarray(levels, dtype=np.int64).T, self.dims)
        with np.errstate(divide="ignore"):
            return np.log(self.flat[flat])

    def sample(self, n: int, seed: int) -> np.ndarray:
        """Exact sampling by enumeration of the normalised tensor."""
        p = self.flat / self.flat.sum()
        idx = np.random.default_rng(seed).choice(len(p), size=n, p=p)
        return np.column_stack(np.unravel_index(idx, self.dims)).astype(np.int64)

    def marginal(self, axes: tuple[int, ...]) -> np.ndarray:
        drop = tuple(k for k in range(len(self.dims)) if k not in axes)
        return self.probs.sum(axis=drop)


def mutual_information(p2: np.ndarray) -> float:
    p2 = p2 / p2.sum()
    a, b = p2.sum(1, keepdims=True), p2.sum(0, keepdims=True)
    nz = p2 > 0
    return float((p2[nz] * np.log(p2[nz] / (a @ b)[nz])).sum())


def nll(model: TTBornMachine, levels: np.ndarray) -> float:
    lp = model.logprob(levels)
    return float(-lp.mean()) if np.isfinite(lp).all() else math.inf
