"""Stage B1 encodings: the baseline grid and R4 (PLAN.md section 3, R4). Both are fitted on fit rows only.

  grid  every feature on the 16-level MinMax grid (the baseline)
  r4    HbA1c and blood glucose as a value index 0..12 over their 13 observed fit-row values (codes 13-15 are
        invalid and masked out of normalisation and sampling); age and BMI unchanged on the 16-level grid

`to_grid` maps any encoding's levels onto the baseline grid cells exactly, so a model in either encoding can be
scored on the common coarse grid (push-forward NLL). NLLs in different encodings are not on the same scale.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import b1_common as c

VALUE_INDEX_FEATURES = ("HbA1c_level", "blood_glucose_level")


class GridEncoding:
    name = "grid"

    def __init__(self, fit: pd.DataFrame):
        self.scaler = c.fit_grid_scaler(fit)
        self.valid_levels = [None] * c.N_FEATURES

    def encode(self, frame: pd.DataFrame) -> np.ndarray:
        return c.encode_grid(frame, self.scaler)[0]

    def decode(self, levels: np.ndarray) -> pd.DataFrame:
        return c.decode_grid(levels, self.scaler)

    def to_grid(self, levels: np.ndarray) -> np.ndarray:
        return np.asarray(levels)

    def n_valid(self, j: int) -> int:
        return c.N_LEVELS if self.valid_levels[j] is None else len(self.valid_levels[j])

    def tables(self, fit_levels: np.ndarray, alpha: float = c.MARGINAL_ALPHA) -> list[np.ndarray]:
        """Independent-feature baseline in this encoding: add-alpha over the valid levels only, zero elsewhere."""
        out = []
        for j in range(c.N_FEATURES):
            allowed = np.arange(c.N_LEVELS) if self.valid_levels[j] is None else np.asarray(self.valid_levels[j])
            counts = np.bincount(fit_levels[:, j], minlength=c.N_LEVELS).astype(float)
            if counts[np.setdiff1d(np.arange(c.N_LEVELS), allowed)].sum():
                raise ValueError("fit rows use an invalid code")
            table = np.zeros(c.N_LEVELS)
            table[allowed] = (counts[allowed] + alpha) / (len(fit_levels) + alpha * len(allowed))
            out.append(table)
        return out

    def marginal_logprob(self, fit_levels: np.ndarray, eval_levels: np.ndarray) -> np.ndarray:
        tables = self.tables(fit_levels)
        return sum(np.log(tables[j][eval_levels[:, j]]) for j in range(c.N_FEATURES))

    def grid_cell_map(self) -> np.ndarray:
        """Baseline grid cell of every state in this encoding (state order = cell_index order)."""
        levels = np.array(np.unravel_index(np.arange(c.STATES), [c.N_LEVELS] * c.N_FEATURES)).T
        return c.cell_index(self.to_grid(levels))


class R4Encoding(GridEncoding):
    name = "r4"

    def __init__(self, fit: pd.DataFrame):
        super().__init__(fit)
        self.values = {f: np.unique(fit[f].to_numpy(float)) for f in VALUE_INDEX_FEATURES}
        if any(len(v) > c.N_LEVELS for v in self.values.values()):
            raise ValueError("more observed values than 4-bit codes")
        self.columns = {f: c.CONTINUOUS_FEATURES.index(f) for f in VALUE_INDEX_FEATURES}
        self.valid_levels = [np.arange(len(self.values[f])) if f in self.values else None for f in c.CONTINUOUS_FEATURES]

    def encode(self, frame: pd.DataFrame) -> np.ndarray:
        levels = c.encode_grid(frame, self.scaler)[0].copy()
        for f, j in self.columns.items():
            x = frame[f].to_numpy(float)
            idx = np.searchsorted(self.values[f], x)
            ok = (idx < len(self.values[f])) & (self.values[f][np.minimum(idx, len(self.values[f]) - 1)] == x)
            if not ok.all():
                raise ValueError(f"{(~ok).sum()} {f} values not observed in fit rows (integrity failure; PLAN.md R4)")
            levels[:, j] = idx
        return levels

    def decode(self, levels: np.ndarray) -> pd.DataFrame:
        levels = np.asarray(levels)
        out = c.decode_grid(levels, self.scaler)  # age and BMI (HbA1c/glucose columns overwritten below)
        for f, j in self.columns.items():
            if (levels[:, j] >= len(self.values[f])).any() or (levels[:, j] < 0).any():
                raise ValueError(f"invalid {f} code")
            out[f] = self.values[f][levels[:, j]]
        return out

    def to_grid(self, levels: np.ndarray) -> np.ndarray:
        levels = np.asarray(levels).copy()
        for f, j in self.columns.items():
            codes = np.clip(levels[:, j], 0, len(self.values[f]) - 1)  # invalid codes carry zero mass
            scaled = self.values[f][codes] * self.scaler.scale_[j] + self.scaler.min_[j]  # MinMaxScaler.transform's arithmetic
            levels[:, j] = np.clip(np.rint(scaled * (c.N_LEVELS - 1)), 0, c.N_LEVELS - 1).astype(int)
        return levels


def make_encoding(name: str, fit: pd.DataFrame) -> GridEncoding:
    return {"grid": GridEncoding, "r4": R4Encoding}[name](fit)
