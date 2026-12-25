"""Classical simulation of an MPS Born machine.

The model stores an amplitude tensor train with configurable bond dimension.
It is a quantum-inspired classical simulation, not execution on quantum hardware.
"""

from __future__ import annotations

import numpy as np
import torch

__all__ = ["encode", "decode", "train_mps", "sample", "probabilities"]


def encode(values: np.ndarray, bits_per_feature: int) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("values must be a finite 2-D array")
    levels = 2**bits_per_feature - 1
    return np.clip(np.rint(values * levels), 0, levels).astype(np.int64)


def decode(encoded: np.ndarray, bits_per_feature: int) -> np.ndarray:
    encoded = np.asarray(encoded)
    levels = 2**bits_per_feature - 1
    if encoded.ndim != 2 or ((encoded < 0) | (encoded > levels)).any():
        raise ValueError("encoded values are outside the configured range")
    return encoded.astype(float) / levels


def _states(n_features: int, bits: int) -> torch.Tensor:
    width = n_features * bits
    numbers = torch.arange(2**width, dtype=torch.long)
    return ((numbers[:, None] >> torch.arange(width - 1, -1, -1)) & 1).reshape(-1, n_features, bits)


def _amplitudes(cores: list[torch.Tensor], states: torch.Tensor) -> torch.Tensor:
    states = states.reshape(len(states), -1)
    values = torch.ones((len(states), 1), dtype=cores[0].dtype)
    for site, core in enumerate(cores):
        selected = core[:, states[:, site], :].permute(1, 0, 2)
        values = torch.einsum("ni,nij->nj", values, selected)
    return values[:, 0]


def probabilities(model: dict) -> np.ndarray:
    probs = np.asarray(model["probs"], dtype=float)
    return probs / probs.sum()


def train_mps(
    target_counts: np.ndarray,
    shape: tuple[int, ...],
    *,
    bond_dim: int = 4,
    layers: int = 1,
    lr: float = 0.01,
    epochs: int = 50,
    seed: int | None = None,
    smoothing: float = 1e-8,
) -> dict:
    """Fit an amplitude MPS to a dense encoded histogram by NLL."""
    if len(shape) != 1 or shape[0] < 2 or shape[0] & (shape[0] - 1):
        raise ValueError("shape must contain one power-of-two state dimension")
    if bond_dim < 1 or layers < 1 or epochs < 1:
        raise ValueError("bond_dim, layers and epochs must be positive")
    if layers != 1:
        raise ValueError("layers is not implemented: the MPS has no layer structure; only layers=1 is supported")
    counts = np.asarray(target_counts, dtype=float).reshape(-1)
    if len(counts) != shape[0] or counts.sum() <= 0:
        raise ValueError("target_counts must match shape and contain observations")
    torch.manual_seed(seed or 0)
    bits = int(np.log2(shape[0]))
    n_features = 4 if bits % 4 == 0 else 1
    sites = bits
    ranks = [1] + [min(bond_dim, 2**min(i + 1, sites - i - 1)) for i in range(sites - 1)] + [1]
    cores = [torch.nn.Parameter(torch.randn(ranks[i], 2, ranks[i + 1]) * 0.1) for i in range(sites)]
    optimizer = torch.optim.Adam(cores, lr=lr)
    state_bits = _states(n_features, bits // n_features)
    observed = torch.from_numpy(counts / counts.sum()).float()
    history = []
    for epoch in range(epochs):
        optimizer.zero_grad()
        amplitudes = _amplitudes(cores, state_bits)
        probs = amplitudes.square() + smoothing
        probs = probs / probs.sum()
        loss = -(observed * probs.log()).sum()
        loss.backward()
        optimizer.step()
        history.append({"epoch": epoch + 1, "negative_log_likelihood": float(loss.detach())})
    with torch.no_grad():
        final = _amplitudes(cores, state_bits).square().numpy() + smoothing
    final /= final.sum()
    return {
        "probs": final,
        "cores": [core.detach().numpy() for core in cores],
        "history": history,
        "bond_dim": bond_dim,
        "layers": layers,
        "bits": bits,
        "n_features": n_features,
    }


def sample(model: dict, n_samples: int, *, seed: int | None = None) -> np.ndarray:
    if n_samples < 0:
        raise ValueError("n_samples must be non-negative")
    probs = probabilities(model)
    if len(probs) == 0 or not np.isclose(probs.sum(), 1.0, atol=1e-12):
        raise ValueError("model probabilities must be normalized")
    rng = np.random.default_rng(seed)
    width = int(np.log2(len(probs)))
    indices = rng.choice(len(probs), size=n_samples, p=probs)
    return ((indices[:, None] >> np.arange(width - 1, -1, -1)) & 1).astype(np.int64)
