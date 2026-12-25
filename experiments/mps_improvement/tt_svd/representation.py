"""Repaired feature representation for the MPS Born machine (task Phase 1).

One site per feature. Every map, bin edge and range is fitted on TRAINING diabetics only (the rows passed to
`fit`), persisted with `to_dict`, and never refitted on held-out rows.

  HbA1c, glucose   lossless value index over the sorted observed training values (13 each in this data).
                   Encoding an unseen value raises ValueError (no silent remapping); decoding is exact.
  age, BMI         training quantile bins (default 16 sites levels). BMI = 27.32 (an apparent imputation fill-in;
                   ~18% of diabetics, see reports/MPS_REPRESENTATION_AUDIT.md) gets its own bin, decoded to exactly
                   27.32. Other bins decode by uniform jitter between the bin edges: those values are SYNTHETIC
                   APPROXIMATIONS, not observed values. Whole training rows are never copied.
                   Out-of-range values (outside the training min/max) are assigned to the nearest end bin and
                   COUNTED (returned by encode_with_counts); missing values raise ValueError.
Site orders: "new" = HbA1c, glucose, age, BMI (places the only held-out dependency, age~BMI, on adjacent sites);
             "old" = HbA1c, age, glucose, BMI (the canonical order).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

CONT = ["HbA1c_level", "age", "blood_glucose_level", "bmi"]
ORDERS = {"new": ["HbA1c_level", "blood_glucose_level", "age", "bmi"], "old": ["HbA1c_level", "age", "blood_glucose_level", "bmi"]}
BMI_SPECIAL = 27.32


class ValueIndex:
    kind = "value_index"

    def fit(self, x: np.ndarray) -> "ValueIndex":
        self.values = np.unique(np.asarray(x, dtype=float))
        return self

    @property
    def dim(self) -> int:
        return len(self.values)

    def encode(self, x: np.ndarray) -> tuple[np.ndarray, int]:
        x = np.asarray(x, dtype=float)
        if np.isnan(x).any():
            raise ValueError("missing value")
        idx = np.searchsorted(self.values, x)
        ok = (idx < self.dim) & (self.values[np.minimum(idx, self.dim - 1)] == x)
        if not ok.all():
            raise ValueError(f"{int((~ok).sum())} values not observed in training: {np.unique(x[~ok])[:5]}")
        return idx.astype(np.int64), 0

    def decode(self, codes: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        codes = np.asarray(codes)
        if (codes < 0).any() or (codes >= self.dim).any():
            raise ValueError("invalid code")
        return self.values[codes]

    def to_dict(self) -> dict:
        return {"kind": self.kind, "values": self.values.tolist()}


class QuantileBins:
    """Training quantile bins with an optional exact special value that has its own bin (its code is the last code)."""
    kind = "quantile_bins"

    def __init__(self, n_levels: int = 16, special: float | None = None, decimals: int = 2):
        self.n_levels, self.special, self.decimals = n_levels, special, decimals

    def fit(self, x: np.ndarray) -> "QuantileBins":
        x = np.asarray(x, dtype=float)
        if np.isnan(x).any():
            raise ValueError("missing value in training data")
        self.lo, self.hi = float(x.min()), float(x.max())
        is_special = self._is_special(x)
        regular = x[~is_special]
        n_regular = self.n_levels - (1 if self.special is not None else 0)
        edges = np.unique(np.quantile(regular, np.linspace(0, 1, n_regular + 1)))  # duplicate edges (ties) are merged
        if len(edges) < 2:
            edges = np.array([regular.min(), regular.max() + 1e-9])
        self.edges = edges
        codes = self._regular_codes(regular)
        self.bin_counts = np.bincount(codes, minlength=len(edges) - 1).tolist()
        self.special_count = int(is_special.sum())
        return self

    def _is_special(self, x: np.ndarray) -> np.ndarray:
        if self.special is None:
            return np.zeros(len(x), dtype=bool)
        return np.round(x, self.decimals) == round(self.special, self.decimals)

    def _regular_codes(self, x: np.ndarray) -> np.ndarray:
        return np.clip(np.searchsorted(self.edges[1:-1], x, side="right"), 0, len(self.edges) - 2)

    @property
    def n_regular_bins(self) -> int:
        return len(self.edges) - 1

    @property
    def dim(self) -> int:
        return self.n_regular_bins + (1 if self.special is not None else 0)

    def encode(self, x: np.ndarray) -> tuple[np.ndarray, int]:
        x = np.asarray(x, dtype=float)
        if np.isnan(x).any():
            raise ValueError("missing value")
        out_of_range = int(((x < self.edges[0]) | (x > self.edges[-1])).sum())
        codes = self._regular_codes(np.clip(x, self.edges[0], self.edges[-1]))
        if self.special is not None:
            codes = np.where(self._is_special(x), self.n_regular_bins, codes)
        return codes.astype(np.int64), out_of_range

    def decode(self, codes: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        codes = np.asarray(codes)
        if (codes < 0).any() or (codes >= self.dim).any():
            raise ValueError("invalid code")
        out = np.empty(len(codes))
        reg = codes < self.n_regular_bins
        lo, hi = self.edges[codes[reg]], self.edges[codes[reg] + 1]
        vals = lo + (hi - lo) * rng.random(int(reg.sum()))
        if self.special is not None:  # a regular-bin draw must never round to the special (imputed) value
            bad = np.round(vals, self.decimals) == round(self.special, self.decimals)
            while bad.any():
                vals[bad] = lo[bad] + (hi[bad] - lo[bad]) * rng.random(int(bad.sum()))
                bad = np.round(vals, self.decimals) == round(self.special, self.decimals)
        out[reg] = vals
        out[~reg] = self.special
        return out

    def to_dict(self) -> dict:
        return {"kind": self.kind, "n_levels": self.n_levels, "special": self.special, "edges": self.edges.tolist(),
                "bin_counts": self.bin_counts, "special_count": self.special_count, "range": [self.lo, self.hi]}


@dataclass
class Representation:
    """Per-feature encoders in a chosen site order; levels arrays are (N, 4) in SITE order."""
    order: str = "new"
    n_bins: int = 16
    encoders: dict = field(default_factory=dict)

    def fit(self, frame: pd.DataFrame) -> "Representation":
        self.encoders = {"HbA1c_level": ValueIndex().fit(frame["HbA1c_level"]),
                         "blood_glucose_level": ValueIndex().fit(frame["blood_glucose_level"]),
                         "age": QuantileBins(self.n_bins).fit(frame["age"]),
                         "bmi": QuantileBins(self.n_bins, special=BMI_SPECIAL).fit(frame["bmi"])}
        return self

    @property
    def sites(self) -> list[str]:
        return ORDERS[self.order]

    @property
    def dims(self) -> tuple[int, ...]:
        return tuple(self.encoders[f].dim for f in self.sites)

    def encode_with_counts(self, frame: pd.DataFrame) -> tuple[np.ndarray, dict]:
        cols, counts = [], {}
        for f in self.sites:
            codes, oor = self.encoders[f].encode(frame[f].to_numpy(float))
            cols.append(codes)
            counts[f] = oor
        return np.column_stack(cols), counts

    def encode(self, frame: pd.DataFrame) -> np.ndarray:
        return self.encode_with_counts(frame)[0]

    def decode(self, levels: np.ndarray, seed: int) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        data = {f: self.encoders[f].decode(levels[:, k], rng) for k, f in enumerate(self.sites)}
        return pd.DataFrame(data)[CONT]

    def to_dict(self) -> dict:
        return {"order": self.order, "sites": self.sites, "dims": list(self.dims),
                "encoders": {f: e.to_dict() for f, e in self.encoders.items()}}

    def save(self, path) -> None:
        with open(path, "w") as handle:
            json.dump(self.to_dict(), handle, indent=2)


class OldGrid:
    """The canonical 16-level MinMax grid (b1_encoding.GridEncoding) exposed with the same interface, per-feature sites."""

    def __init__(self, order: str = "old", jitter: bool = False):
        self.order, self.jitter = order, jitter

    def fit(self, frame: pd.DataFrame) -> "OldGrid":
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage_b1"))
        from b1_encoding import GridEncoding
        self.grid = GridEncoding(frame)
        return self

    @property
    def sites(self) -> list[str]:
        return ORDERS[self.order]

    @property
    def dims(self) -> tuple[int, ...]:
        return (16, 16, 16, 16)

    def _perm(self) -> list[int]:
        return [CONT.index(f) for f in self.sites]

    def encode_with_counts(self, frame: pd.DataFrame) -> tuple[np.ndarray, dict]:
        lv = self.grid.encode(frame)  # CONT order
        return lv[:, self._perm()], {}

    def encode(self, frame: pd.DataFrame) -> np.ndarray:
        return self.encode_with_counts(frame)[0]

    def decode(self, levels: np.ndarray, seed: int) -> pd.DataFrame:
        cont_levels = np.empty_like(levels)
        cont_levels[:, self._perm()] = levels
        if not self.jitter:
            return self.grid.decode(cont_levels)
        rng = np.random.default_rng(seed)
        v = np.clip(cont_levels + rng.uniform(-0.5, 0.5, cont_levels.shape), 0, 15)
        raw = self.grid.scaler.inverse_transform(v / 15)
        return pd.DataFrame(np.clip(raw, self.grid.scaler.data_min_, self.grid.scaler.data_max_), columns=CONT)
