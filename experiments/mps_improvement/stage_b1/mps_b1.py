"""Stage B1 generator changes R1-R4 as separate, testable pieces (PLAN.md section 3).

The baseline generator (experiments/experiment_B_mps_qcbm/mps_qcbm.py) is not modified. Every change here
is switched by one field of a run configuration, so each arm differs from the baseline in one factor:

  init      "baseline" (0.1*randn, identical RNG use to train_mps) | "product" (R1)
  loss      "floored"  (train_mps dense floored NLL)                | "exact"   (R2)
  stopping  "fixed"    (50 steps, final parameters)                 | "early"   (R3)
  encoding  "grid"     (16-level MinMax grid)                       | "r4"      (R4, built in b1_encoding)

Layout is the baseline's: n_features * bits qubit sites, feature-major, most significant bit first.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from mps_qcbm import _amplitudes, _states

ADAM_EPS = 1e-8


def site_ranks(bond_dim: int, sites: int) -> list[int]:
    """The baseline rank profile used by train_mps."""
    return [1] + [min(bond_dim, 2 ** min(i + 1, sites - i - 1)) for i in range(sites - 1)] + [1]


def baseline_init(bond_dim: int, seed: int | None, sites: int) -> list[torch.Tensor]:
    """Bit-for-bit the train_mps initialisation (same global-seed call and randn order)."""
    torch.manual_seed(seed or 0)
    r = site_ranks(bond_dim, sites)
    return [torch.randn(r[i], 2, r[i + 1]) * 0.1 for i in range(sites)]


# ---------------------------------------------------------------- R1: independent-feature product initialisation

def tt_svd(vector: np.ndarray, bits: int) -> list[np.ndarray]:
    """Exact tensor-train factorisation of a length-2^bits vector (MSB first); ranks are not truncated."""
    cores, rest, r_left = [], np.asarray(vector, dtype=np.float64).reshape(1, -1), 1
    for _ in range(bits - 1):
        mat = rest.reshape(r_left * 2, -1)
        u, s, vt = np.linalg.svd(mat, full_matrices=False)
        cores.append(u.reshape(r_left, 2, -1))
        rest, r_left = s[:, None] * vt, len(s)
    cores.append(rest.reshape(r_left, 2, 1))
    return cores


def product_cores_exact(tables: list[np.ndarray], bits: int) -> list[np.ndarray]:
    """Unpadded MPS with psi(x) = prod_j sqrt(table_j[level_j]); feature blocks joined by rank-1 bonds."""
    return [core for table in tables for core in tt_svd(np.sqrt(np.asarray(table, dtype=np.float64)), bits)]


def product_init(tables: list[np.ndarray], bond_dim: int, seed: int, *, bits: int, sigma: float = 1e-2,
                 dtype=torch.float32) -> list[torch.Tensor]:
    """R1: embed the exact product MPS into the baseline rank profile.

    The exact cores fill the leading block of each core. Every other entry is N(0, sigma^2) from a generator
    seeded with `seed` (exact zero padding is a saddle: padded directions get zero gradient). The result is
    rescaled so Z = 1. With sigma = 0 the distribution equals the product of the tables exactly.
    """
    exact = product_cores_exact(tables, bits)
    sites = len(exact)
    ranks = site_ranks(bond_dim, sites)
    generator = torch.Generator().manual_seed(int(seed))
    cores = []
    for i, block in enumerate(exact):
        a, _, b = block.shape
        if a > ranks[i] or b > ranks[i + 1]:
            raise ValueError(f"bond dimension {bond_dim} cannot hold the product state at site {i}")
        core = torch.randn(ranks[i], 2, ranks[i + 1], generator=generator, dtype=torch.float64) * sigma
        core[:a, :, :b] = torch.from_numpy(block)
        cores.append(core)
    z = math.exp(log_partition(cores, bits=bits).item())
    factor = z ** (-1 / (2 * sites))
    return [(core * factor).to(dtype) for core in cores]


# ---------------------------------------------------------------- R2: exact normalised likelihood

def levels_to_bits(levels: np.ndarray, bits: int) -> np.ndarray:
    levels = np.asarray(levels, dtype=np.int64)
    shifts = np.arange(bits - 1, -1, -1)
    return ((levels[:, :, None] >> shifts) & 1).reshape(len(levels), -1)


def log_abs_amplitudes(cores: list[torch.Tensor], xbits: torch.Tensor) -> torch.Tensor:
    """log|psi(x)| per row, with per-site rescaling so tiny amplitudes never underflow."""
    vec = torch.ones((len(xbits), 1), dtype=cores[0].dtype)
    log_scale = torch.zeros(len(xbits), dtype=cores[0].dtype)
    for site, core in enumerate(cores):
        vec = torch.einsum("ni,nij->nj", vec, core[:, xbits[:, site], :].permute(1, 0, 2))
        norm = vec.norm(dim=1, keepdim=True)
        vec = vec / norm
        log_scale = log_scale + norm[:, 0].log()
    return vec[:, 0].abs().log() + log_scale


def _level_bits(levels: np.ndarray, bits: int) -> np.ndarray:
    return (np.asarray(levels)[:, None] >> np.arange(bits - 1, -1, -1)) & 1


def log_partition(cores: list[torch.Tensor], *, bits: int, valid_levels: list | None = None) -> torch.Tensor:
    """log Z, Z = sum over (valid) states of psi^2, by transfer-matrix contraction with per-step rescaling.

    valid_levels[j] is None (all 2^bits levels allowed) or an array of allowed levels for feature j; for a
    restricted feature the whole 4-site block is contracted over its allowed levels only (exact masking).
    """
    n_features = len(cores) // bits
    valid_levels = valid_levels or [None] * n_features
    env = torch.ones((1, 1), dtype=cores[0].dtype)
    log_z = torch.zeros((), dtype=cores[0].dtype)
    for j in range(n_features):
        block = cores[j * bits:(j + 1) * bits]
        if valid_levels[j] is None:
            for core in block:
                env = torch.einsum("ab,asc,bsd->cd", env, core, core)
                scale = env.norm()
                env, log_z = env / scale, log_z + scale.log()
        else:
            lb = torch.from_numpy(_level_bits(valid_levels[j], bits))
            mats = block[0][:, lb[:, 0], :].permute(1, 0, 2)
            for k in range(1, bits):
                mats = torch.einsum("lab,lbc->lac", mats, block[k][:, lb[:, k], :].permute(1, 0, 2))
            env = torch.einsum("ab,lac,lbd->cd", env, mats, mats)
            scale = env.norm()
            env, log_z = env / scale, log_z + scale.log()
    return log_z + env[0, 0].log()


def exact_nll(cores: list[torch.Tensor], xbits: torch.Tensor, *, bits: int, valid_levels: list | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """R2 loss: -mean log psi(x)^2 + log Z (the model's own normalised likelihood; no floor). Returns (nll, log Z)."""
    log_z = log_partition(cores, bits=bits, valid_levels=valid_levels)
    return -(2 * log_abs_amplitudes(cores, xbits)).mean() + log_z, log_z


# ---------------------------------------------------------------- dense distributions (sampling and diagnostics)

def state_mask(valid_levels: list | None, n_features: int, bits: int) -> np.ndarray | None:
    if valid_levels is None or all(v is None for v in valid_levels):
        return None
    grids = [np.isin(np.arange(2 ** bits), v) if v is not None else np.ones(2 ** bits, bool) for v in valid_levels]
    mask = np.ones(1, bool)
    for g in grids:
        mask = np.outer(mask, g).reshape(-1)
    return mask


def dense_born(cores: list[torch.Tensor], n_features: int, bits: int, chunk: int = 8192) -> np.ndarray:
    """psi(x)^2 for every state in _states order, float64, no gradient."""
    states = _states(n_features, bits).reshape(-1, n_features * bits)
    c64 = [core.detach().double() for core in cores]
    out = np.empty(len(states))
    with torch.no_grad():
        for start in range(0, len(states), chunk):
            out[start:start + chunk] = _amplitudes(c64, states[start:start + chunk]).square().numpy()
    return out


def model_probs(cores, *, loss: str, n_features: int, bits: int, mask: np.ndarray | None, smoothing: float) -> np.ndarray:
    """The distribution a run defines: floored arms (psi^2 + eps) on allowed states; exact arms psi^2 / Z."""
    born = dense_born(cores, n_features, bits)
    probs = born + smoothing if loss == "floored" else born
    if mask is not None:
        probs = np.where(mask, probs, 0.0)
    return probs / probs.sum()


# ---------------------------------------------------------------- R3: validation-based stopping

@dataclass
class EarlyStopper:
    """Prespecified rule (PLAN.md R3): the best checkpoint is the lowest stop NLL seen; patience is reset only by
    an improvement of more than min_delta over the last reset value; stop after `patience` checkpoints without one."""
    patience: int = 100
    min_delta: float = 1e-4
    best_value: float = math.inf
    best_epoch: int = -1
    reference: float = math.inf
    wait: int = 0

    def update(self, epoch: int, value: float) -> tuple[bool, bool]:
        """Return (is_new_best, should_stop)."""
        new_best = value < self.best_value
        if new_best:
            self.best_value, self.best_epoch = value, epoch
        if value < self.reference - self.min_delta:
            self.reference, self.wait = value, 0
        else:
            self.wait += 1
        return new_best, self.wait >= self.patience


# ---------------------------------------------------------------- trainer

def train(cfg: dict, fit_levels: np.ndarray, stop_levels: np.ndarray, *, tables: list[np.ndarray],
          valid_levels: list | None = None, n_features: int = 4, bits: int = 4, smoothing: float = 1e-8,
          progress=None) -> dict:
    """Train one configuration on fit rows; stop rows are only scored. Assess rows are never passed in.

    Checkpoint k is the parameters after k Adam steps. Its stop NLL is computed from the same forward pass
    that produces the step-(k+1) gradient, so stop scoring never changes the trajectory.
    cfg: init, loss, stopping, bond_dim, seed, lr, epochs (fixed) / max_epochs, patience, min_delta, sigma.
    """
    sites = n_features * bits
    floored = cfg["loss"] == "floored"
    if cfg["init"] == "baseline":
        init = baseline_init(cfg["bond_dim"], cfg["seed"], sites)
    else:
        init = product_init(tables, cfg["bond_dim"], cfg["seed"], bits=bits, sigma=cfg.get("sigma", 1e-2))
    dtype = torch.float32 if floored else torch.float64
    cores = [torch.nn.Parameter(core.to(dtype)) for core in init]
    initial = [core.detach().clone() for core in cores]
    optimizer = torch.optim.Adam(cores, lr=cfg["lr"])
    mask = state_mask(valid_levels, n_features, bits)
    stop_cells = _cell_index(stop_levels, bits)
    if floored:
        state_bits = _states(n_features, bits)
        counts = np.bincount(_cell_index(fit_levels, bits), minlength=2 ** sites).astype(float)
        observed = torch.from_numpy(counts / counts.sum()).float()
        valid_idx = None if mask is None else torch.from_numpy(np.flatnonzero(mask))
    else:
        xfit = torch.from_numpy(levels_to_bits(fit_levels, bits))
        xstop = torch.from_numpy(levels_to_bits(stop_levels, bits))
    early = cfg["stopping"] == "early"
    last = cfg["max_epochs"] if early else cfg["epochs"]
    stopper = EarlyStopper(cfg.get("patience", 100), cfg.get("min_delta", 1e-4))
    best = [core.detach().clone() for core in cores]
    curve, stopped_reason = [], "fixed_epochs"
    for k in range(last + 1):
        optimizer.zero_grad()
        if floored:
            if valid_idx is None:  # exactly train_mps
                probs = _amplitudes(cores, state_bits).square() + smoothing
                probs = probs / probs.sum()
                loss = -(observed * probs.log()).sum()
                p64 = probs.detach().double().numpy()
            else:  # R4: floor and normalisation over valid states only (masked states are not in the model)
                probs = _amplitudes(cores, state_bits).square()[valid_idx] + smoothing
                probs = probs / probs.sum()
                loss = -(observed[valid_idx] * probs.log()).sum()
                p64 = np.zeros(2 ** sites)
                p64[valid_idx.numpy()] = probs.detach().double().numpy()
            stop_nll = float(-np.log(p64[stop_cells]).mean())
            log_z = float(np.log(_partition64(cores)))
            prob_sum_err = float(p64.sum() - 1)
        else:
            loss, lz = exact_nll(cores, xfit, bits=bits, valid_levels=valid_levels)
            with torch.no_grad():
                stop_nll = float(-(2 * log_abs_amplitudes(cores, xstop)).mean() + lz)
            log_z, prob_sum_err = float(lz.detach()), None
        row = {"epoch": k, "train_nll": float(loss.detach()), "stop_nll": stop_nll, "log_Z": log_z,
               "floor_ratio": math.exp(log_z) / (2 ** sites * smoothing) if floored else None,
               "prob_sum_minus_1": prob_sum_err, "loss_finite": math.isfinite(float(loss.detach()))}
        new_best, should_stop = stopper.update(k, stop_nll)
        if new_best:
            best = [core.detach().clone() for core in cores]
        if early and should_stop:
            stopped_reason = "patience"
        if k == last or (early and should_stop):
            curve.append(row)
            if early and k == last and not should_stop:
                stopped_reason = "max_epochs"
            break
        loss.backward()
        grads = torch.cat([core.grad.reshape(-1) for core in cores])
        before = [core.detach().clone() for core in cores]
        optimizer.step()
        row.update({"grad_norm": float(grads.norm()), "grad_abs_max": float(grads.abs().max()),
                    "frac_grad_above_adam_eps": float((grads.abs() > ADAM_EPS).double().mean()),
                    "grads_finite": bool(torch.isfinite(grads).all()),
                    "param_step_norm": math.sqrt(sum(float((core.detach() - b).square().sum()) for core, b in zip(cores, before)))})
        curve.append(row)
        if progress and k % 100 == 0:
            progress(k, row)
    selected = stopper.best_epoch if early else curve[-1]["epoch"]
    final = best if early else [core.detach().clone() for core in cores]
    drift = math.sqrt(sum(float((f - i).square().sum()) for f, i in zip(final, initial)))
    init_norm = math.sqrt(sum(float(i.square().sum()) for i in initial))
    probs = model_probs(final, loss=cfg["loss"], n_features=n_features, bits=bits, mask=mask, smoothing=smoothing)
    init_probs = model_probs(initial, loss=cfg["loss"], n_features=n_features, bits=bits, mask=mask, smoothing=smoothing)
    return {"probs": probs, "init_probs": init_probs, "cores": [f.numpy() for f in final], "curve": curve, "selected_epoch": selected,
            "stopped_reason": stopped_reason, "epochs_run": curve[-1]["epoch"], "relative_param_drift": drift / init_norm,
            "history": [{"negative_log_likelihood": r["train_nll"]} for r in curve], "mask": mask}


def _cell_index(levels: np.ndarray, bits: int) -> np.ndarray:
    out = np.zeros(len(levels), dtype=np.int64)
    for column in np.asarray(levels, dtype=np.int64).T:
        out = (out << bits) | column
    return out


def _partition64(cores) -> float:
    env = np.ones((1, 1))
    for core in cores:
        c = core.detach().double().numpy()
        env = np.einsum("ab,asc,bsd->cd", env, c, c)
    return float(env[0, 0])


def sample_levels(probs: np.ndarray, n: int, seed: int, n_features: int, bits: int) -> np.ndarray:
    """Draw states with mps_qcbm.sample's RNG call, returned as feature levels."""
    p = np.asarray(probs, dtype=np.float64)
    if not np.isclose(p.sum(), 1.0, atol=1e-12):
        raise ValueError("probabilities must be normalised")
    idx = np.random.default_rng(seed).choice(len(p), size=n, p=p)
    shifts = np.arange(n_features - 1, -1, -1) * bits
    return (idx[:, None] >> shifts) & (2 ** bits - 1)
