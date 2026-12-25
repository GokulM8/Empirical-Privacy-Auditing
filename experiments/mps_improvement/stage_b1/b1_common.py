"""Shared, prespecified pieces of Stage B1 (generator-only development; see PLAN.md).

Everything here touches training rows only. For each B1 split the diabetic (minority) rows of
that split's *training* partition are permuted once with PARTITION_SEED and cut into

  fit     first 70%   the only rows any generator or reference model is fitted on
  stop    next 10%    validation rows for early stopping and candidate selection (R3, combination rule)
  assess  last 20%    validation rows for the promotion gate only; for split 42 these are exactly
                      the Phase A validation rows

The test partition returned by load_raw_train_test is discarded on receipt.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "experiments" / "experiment_B_mps_qcbm"))
sys.path.insert(0, str(REPO / "experiments" / "mps_improvement"))
sys.path.insert(0, str(REPO))
from mps_qcbm import encode  # noqa: E402
from prepare_data import CONTINUOUS_FEATURES, TARGET, fingerprint, load_raw_train_test  # noqa: E402
from sklearn.preprocessing import MinMaxScaler  # noqa: E402

SPLITS = (42, 102, 256)            # first three of the frozen protocol's ten split seeds
GENERATOR_SEEDS = (11, 22, 33)     # the corrected-C generator seeds (33 is the known slow-escape seed)
PARTITION_SEED = 20261025          # Phase A's inner-partition seed
FIT_FRACTION, STOP_FRACTION = 0.7, 0.1
BITS = 4
N_LEVELS = 2 ** BITS
N_FEATURES = len(CONTINUOUS_FEATURES)
STATES = 2 ** (BITS * N_FEATURES)
SMOOTHING = 1e-8                   # train_mps default (baseline loss)
ADAM_EPS = 1e-8                    # torch.optim.Adam default
MARGINAL_ALPHA = 0.5               # independent-feature baseline: add-0.5 per-feature level marginals
GATE_MARGIN = 0.01                 # nats/row; generator_status margin, fixed before any B1 run
N_SYNTHETIC = 3393                 # floor(0.5 * 6,786) = protocol Delta_50 on every B1 split


def load_partitions(split_seed: int) -> dict:
    """Minority training rows of one split and its fixed fit/stop/assess cut (test discarded)."""
    raw_train, _test_discarded = load_raw_train_test(seed=split_seed)
    del _test_discarded
    minority = raw_train.loc[raw_train[TARGET].eq(1)].reset_index(drop=True)
    perm = np.random.default_rng(PARTITION_SEED).permutation(len(minority))
    n = len(minority)
    fit_end, stop_end = int(FIT_FRACTION * n), int((FIT_FRACTION + STOP_FRACTION) * n)
    if stop_end != int(0.8 * n):
        raise AssertionError("assess partition must equal the Phase A 80/20 validation cut")
    idx = {"fit": np.sort(perm[:fit_end]), "stop": np.sort(perm[fit_end:stop_end]), "assess": np.sort(perm[stop_end:])}
    return {"split_seed": split_seed, "minority": minority, "idx": idx,
            **{name: minority.iloc[rows].reset_index(drop=True) for name, rows in idx.items()}}


def index_hash(rows: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(rows, dtype=np.int64).tobytes()).hexdigest()


def fit_grid_scaler(fit: pd.DataFrame) -> MinMaxScaler:
    """Baseline encoding scaler, fitted on fit rows only (B1 deviation from the corrected pipeline, which uses
    all minority-train rows; this keeps stop/assess rows out of the encoder)."""
    return MinMaxScaler().fit(fit[CONTINUOUS_FEATURES])


def encode_grid(frame: pd.DataFrame, scaler: MinMaxScaler) -> tuple[np.ndarray, int]:
    """Baseline 16-level uniform grid per feature. Returns levels and the number of genuinely out-of-range
    entries (beyond 1e-9 of [0, 1]; values at the fitted min/max can land a few ulps outside by round-off)."""
    scaled = scaler.transform(frame[CONTINUOUS_FEATURES])
    clipped = int(((scaled < -1e-9) | (scaled > 1 + 1e-9)).sum())
    return encode(np.clip(scaled, 0, 1), BITS), clipped


def decode_grid(levels: np.ndarray, scaler: MinMaxScaler) -> pd.DataFrame:
    return pd.DataFrame(scaler.inverse_transform(levels / (N_LEVELS - 1)), columns=CONTINUOUS_FEATURES)


def cell_index(levels: np.ndarray, bits: int = BITS) -> np.ndarray:
    """Feature-major state index, identical to run_corrected_experiments.grid_counts and mps_qcbm._states."""
    out = np.zeros(len(levels), dtype=np.int64)
    for column in np.asarray(levels, dtype=np.int64).T:
        out = (out << bits) | column
    return out


def cell_counts(levels: np.ndarray, bits: int = BITS) -> np.ndarray:
    return np.bincount(cell_index(levels, bits), minlength=2 ** (bits * levels.shape[1]))


def marginal_tables(fit_levels: np.ndarray, n_levels: int = N_LEVELS, alpha: float = MARGINAL_ALPHA) -> list[np.ndarray]:
    return [(np.bincount(fit_levels[:, j], minlength=n_levels) + alpha) / (len(fit_levels) + alpha * n_levels)
            for j in range(fit_levels.shape[1])]


def marginal_logprob(fit_levels: np.ndarray, eval_levels: np.ndarray, n_levels: int = N_LEVELS,
                     alpha: float = MARGINAL_ALPHA) -> np.ndarray:
    """Per-row log-probability under the independent-feature baseline fitted on fit rows."""
    tables = marginal_tables(fit_levels, n_levels, alpha)
    return sum(np.log(tables[j][eval_levels[:, j]]) for j in range(eval_levels.shape[1]))


def marginal_product_probs(fit_levels: np.ndarray, n_levels: int = N_LEVELS, alpha: float = MARGINAL_ALPHA) -> np.ndarray:
    """Dense joint of the independent-feature baseline in cell_index order."""
    joint = np.ones(1)
    for table in marginal_tables(fit_levels, n_levels, alpha):
        joint = np.outer(joint, table).reshape(-1)
    return joint


def total_variation(p: np.ndarray, q: np.ndarray) -> float:
    return float(0.5 * np.abs(np.asarray(p, float) - np.asarray(q, float)).sum())


def empirical_marginal(levels: np.ndarray, j: int, n_levels: int = N_LEVELS) -> np.ndarray:
    return np.bincount(levels[:, j], minlength=n_levels) / len(levels)


def mutual_information_from_joint(p: np.ndarray) -> float:
    p = np.asarray(p, float) / np.sum(p)
    pa, pb = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
    nz = p > 0
    return float((p[nz] * np.log(p[nz] / (pa @ pb)[nz])).sum())


def ensure_new_output_dir(path: Path) -> Path:
    """Create path, refusing any existing non-empty directory (never overwrite evidence)."""
    path = Path(path)
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f"{path} exists and is not an empty directory; choose a new output directory")
    path.mkdir(parents=True, exist_ok=True)
    return path


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def environment() -> dict:
    import sklearn
    import torch
    try:
        head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        head = None
    return {"python": sys.version.split()[0], "platform": platform.platform(), "numpy": np.__version__, "pandas": pd.__version__,
            "torch": torch.__version__, "sklearn": sklearn.__version__, "git_head": head, "dataset_sha256": fingerprint()}


def write_json(path: Path, payload) -> None:
    Path(path).write_text(json.dumps(payload, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def uniform_nll(states: int = STATES) -> float:
    return math.log(states)
