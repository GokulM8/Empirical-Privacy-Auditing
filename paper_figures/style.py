"""Shared style, provenance and output helpers for every paper figure.

Every figure script imports this module. It fixes:
  * one colour, marker and display name per method (Okabe-Ito based, as specified for the paper);
  * fonts / sizes (>= 8 pt at print size; single column 3.5 in, double column 7.2 in);
  * output: .pdf (vector), .png (300 dpi) and .svg, written ONLY inside paper_figures/;
  * provenance: every number annotated on a figure is recorded with the file/column it came from
    (FIGURE_CHECKS.json), and the source value is recomputed independently from the file by `source_value`.

MPS-QCBM throughout is a classical tensor-network simulation; nothing here implies a quantum advantage.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

OUT = Path(__file__).resolve().parent          # paper_figures/
REPO = OUT.parent
REGEN = OUT / "regenerated"
CHECKS_FILE = OUT / "FIGURE_CHECKS.json"

SINGLE_W, DOUBLE_W = 3.5, 7.2  # inches
ILLUSTRATIVE_SPLIT = 42

# ------------------------------------------------------------------ methods: one colour / marker / name each
# Canonical method keys; source files use several aliases, mapped by `canon`.
COLORS = {
    "repaired_mps": "#0072B2",
    "mps_jitter": "#56B4E9",
    "mps_grid": "#9BB7D4",
    "smote": "#D55E00",
    "gaussian_copula": "#009E73",
    "independent_marginal": "#999999",
    "ctrl_uniform": "#CCCCCC",
    "holdout_reference": "#000000",
    "chance": "#808080",
    "real_only": "#000000",
}
NAMES = {
    "repaired_mps": "MPS-QCBM (repaired)",
    "mps_jitter": "MPS-QCBM (jitter)",
    "mps_grid": "MPS-QCBM (grid)",
    "smote": "SMOTE-NC",
    "gaussian_copula": "Gaussian copula",
    "independent_marginal": "Independent marginal",
    "ctrl_uniform": "Uniform control",
    "holdout_reference": "Holdout reference (real)",
    "chance": "Chance (permuted labels)",
    "real_only": "Real only (no augmentation)",
    "trtr": "Real data (TRTR)",
}
# Redundant (non-colour) encoding: the light/grey slots are not separable by colour alone under CVD.
MARKERS = {"repaired_mps": "o", "mps_jitter": "s", "mps_grid": "D", "smote": "^", "gaussian_copula": "v",
           "independent_marginal": "P", "ctrl_uniform": "X", "holdout_reference": "*", "real_only": "_"}
HATCH = {"repaired_mps": "", "mps_jitter": "//", "mps_grid": "xx", "smote": "", "gaussian_copula": "..",
         "independent_marginal": "\\\\", "ctrl_uniform": "--", "holdout_reference": "", "real_only": ""}
EDGE = "#333333"  # outline for markers/bars so light fills read against the white surface
INK, MUTED, GRID = "#1f1f1e", "#5f5e58", "#e4e3de"

ALIASES = {
    "repaired_mps": "repaired_mps", "+repaired_mps": "repaired_mps", "tstr_repaired_mps": "repaired_mps", "tt_L3": "repaired_mps",
    "mps_jitter": "mps_jitter", "+mps_jitter": "mps_jitter", "tstr_mps_jitter": "mps_jitter",
    "canonical_mps_grid": "mps_grid", "mps_grid": "mps_grid", "mps": "mps_grid",
    "smote": "smote", "+smote": "smote", "tstr_smote": "smote",
    "gaussian_copula": "gaussian_copula", "+gaussian_copula": "gaussian_copula", "tstr_gaussian_copula": "gaussian_copula",
    "independent_marginal": "independent_marginal", "ctrl_marginal": "independent_marginal", "+ctrl_marginal": "independent_marginal",
    "tstr_ctrl_marginal": "independent_marginal", "independent": "independent_marginal",
    "ctrl_uniform": "ctrl_uniform", "holdout_reference": "holdout_reference",
    "original": "real_only", "trtr_real": "trtr",
}


def canon(key: str) -> str:
    return ALIASES.get(key, key)


def color(key: str) -> str:
    return COLORS[canon(key)]


def name(key: str) -> str:
    return NAMES[canon(key)]


def marker(key: str) -> str:
    return MARKERS.get(canon(key), "o")


FEATURE_LABEL = {"HbA1c_level": "HbA1c (%)", "blood_glucose_level": "Blood glucose (mg/dL)", "age": "Age (years)",
                 "bmi": "BMI (kg/m²)", "smoking_history": "Smoking history"}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "figure.titlesize": 9, "axes.titleweight": "bold",
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "lines.linewidth": 1.2,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False, "axes.grid": False,
    "grid.color": GRID, "grid.linewidth": 0.5, "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "svg.hashsalt": "paper-figures", "path.simplify": False,
})
MIN_FONT_PT = 8


# ------------------------------------------------------------------ statistics
def ci95(values) -> tuple[float, float, float]:
    """Mean and t-based 95% CI (n-1 df) of the values."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    m = float(v.mean())
    if len(v) < 2:
        return m, np.nan, np.nan
    h = float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))
    return m, m - h, m + h


def paired_ci(diffs) -> dict:
    d = np.asarray(diffs, float)
    m, lo, hi = ci95(d)
    t = stats.ttest_1samp(d, 0.0)
    return {"mean": m, "lo": lo, "hi": hi, "p": float(t.pvalue), "n": len(d), "sd": float(d.std(ddof=1))}


def holm(pvals) -> np.ndarray:
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


# ------------------------------------------------------------------ text helpers
def fmt_p(p: float) -> str:
    if p < 1e-3:
        mant, exp = f"{p:.1e}".split("e")
        return f"{mant} × 10$^{{{int(exp)}}}$"
    return f"{p:.3f}" if p >= 0.001 else f"{p:.2g}"


def fmt_signed(x: float, nd: int = 4) -> str:
    return f"{x:+.{nd}f}".replace("-", "−")


def fmt(x: float, nd: int = 4) -> str:
    return f"{x:.{nd}f}".replace("-", "−")


def verdict_word(p_holm: float, mean_diff: float, better_if_lower: bool, a: str = "MPS-QCBM", b: str = "SMOTE-NC") -> str:
    """Paper wording: 'outperformed' only when Holm p < 0.05, otherwise 'statistically equivalent'."""
    if p_holm < 0.05:
        a_better = (mean_diff < 0) if better_if_lower else (mean_diff > 0)
        return f"{a} outperformed {b}" if a_better else f"{b} outperformed {a}"
    return "statistically equivalent"


def panel_label(ax, letter: str, x: float = -0.02, y: float = 1.02) -> None:
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right")


def panel_label_at_title(fig, ax, letter: str, pad_pt: float = 4.0) -> None:
    """Place '(letter)' at the panel's left edge (incl. tick labels), top-aligned with the first line of its title.

    Call after the final subplots_adjust; positions come from the rendered layout, so the letter cannot
    collide with the title, the suptitle or the y tick labels however long they are.
    """
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    x0 = inv.transform((ax.get_tightbbox(r).x0, 0))[0]
    # loc="left"/"right" titles live in separate Text objects; use whichever one actually has text
    title = next((t for t in (ax._left_title, ax.title, ax._right_title) if t.get_text()), ax.title)
    t = title.get_window_extent(r)
    y1 = inv.transform((0, t.y1))[1]
    dx = pad_pt / 72 / fig.get_figwidth()
    fig.text(x0 - dx, y1, f"({letter})", fontsize=9, fontweight="bold", ha="right", va="top")


def light_grid(ax, axis: str = "x") -> None:
    ax.grid(axis=axis, color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)


# ------------------------------------------------------------------ provenance
_CACHE: dict[str, pd.DataFrame] = {}


def read_csv(rel: str) -> pd.DataFrame:
    if rel not in _CACHE:
        _CACHE[rel] = pd.read_csv(REPO / rel, header=0, low_memory=False)
    return _CACHE[rel].copy()


def read_json(rel: str):
    return json.loads((REPO / rel).read_text())


def source_value(spec: dict) -> float:
    """Recompute a number from its source file, independently of any plotting code.

    spec: {"file": repo-relative path, "column": str, "where": {col: value, ...}, "agg": "first|mean|sd|min|max|count|sum"}
       or {"file": ..json, "json_path": [k1, k2, ...]}
       or {"ratio": [spec_num, spec_den]} / {"diff": [spec_a, spec_b]} / {"abs_minus_half": spec}
    """
    if "ratio" in spec:
        a, b = spec["ratio"]
        return source_value(a) / source_value(b)
    if "abs" in spec:
        return abs(source_value(spec["abs"]))
    if "diff" in spec:
        a, b = spec["diff"]
        return source_value(a) - source_value(b)
    if "npz" in spec:
        z = np.load(REPO / spec["npz"], allow_pickle=True)
        return int(len(z[spec["key"]]))
    if "json_path" in spec:
        v = read_json(spec["file"])
        for k in spec["json_path"]:
            v = v[k]
        return v
    df = read_csv(spec["file"])
    for col, val in spec.get("where", {}).items():
        if isinstance(val, list):
            df = df[df[col].isin(val)]
        elif isinstance(val, float) and np.isnan(val):
            df = df[df[col].isna()]
        else:
            df = df[df[col] == val]
    if "groupby_mean" in spec:  # mean within groups first (e.g. per split over seeds), then the outer agg
        df = df.groupby(spec["groupby_mean"], as_index=False)[spec["column"]].mean()
    col = df[spec["column"]]
    agg = spec.get("agg", "first")
    if agg == "first":
        if len(col) != 1:
            raise ValueError(f"spec selects {len(col)} rows, expected 1: {spec}")
        v = col.iloc[0]
        return v.item() if hasattr(v, "item") else v
    if agg == "nunique":
        return int(col.nunique())
    if agg == "mode":
        return float(col.astype(float).value_counts().idxmax())
    if agg == "mode_share":
        return float(col.astype(float).value_counts().max() / len(col))
    if agg == "len":
        return int(len(col))
    if agg == "spearman":
        return float(df[[spec["column"], spec["column2"]]].corr("spearman").iloc[0, 1])
    if agg == "count":
        return int(col.notna().sum())
    if agg == "count_true":
        return int(col.astype(bool).sum())
    return float(getattr(col.astype(float), {"mean": "mean", "sd": "std", "min": "min", "max": "max", "count": "count", "sum": "sum"}[agg])())


class Checks:
    """Collects (figure, label, plotted value, source spec, source value) and merges them into FIGURE_CHECKS.json."""

    def __init__(self, fig_id: str):
        self.fig_id = fig_id
        self.items: list[dict] = []

    def add(self, label: str, plotted, spec: dict, tol: float = 1e-12, shown_as: str | None = None):
        src = source_value(spec)
        if isinstance(src, str) or isinstance(plotted, str) or isinstance(src, bool):
            ok = plotted == src
            diff = None
        else:
            diff = abs(float(plotted) - float(src))
            ok = diff <= tol
        if not ok:
            raise AssertionError(f"{self.fig_id} {label}: plotted {plotted!r} != source {src!r} ({spec})")
        self.items.append({"figure": self.fig_id, "label": label, "plotted": _jsonable(plotted), "source_value": _jsonable(src),
                           "abs_diff": diff, "tolerance": tol, "shown_as": shown_as, "source": spec})
        return plotted

    def write(self):
        data = json.loads(CHECKS_FILE.read_text()) if CHECKS_FILE.exists() else {}
        data[self.fig_id] = self.items
        _write_text(CHECKS_FILE, json.dumps(dict(sorted(data.items())), indent=1, default=_jsonable))


def _jsonable(v):
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


# ------------------------------------------------------------------ output (never outside paper_figures/)
def _inside(path: Path) -> Path:
    p = Path(path).resolve()
    if OUT != p and OUT not in p.parents:
        raise PermissionError(f"refusing to write outside paper_figures/: {p}")
    return p


def _write_text(path: Path, text: str) -> None:
    _inside(path).write_text(text)


def write_text(path: Path, text: str) -> None:
    _write_text(path, text)


def regen_path(name_: str) -> Path:
    REGEN.mkdir(exist_ok=True)
    return _inside(REGEN / name_)


FORMATS = ("pdf", "png", "svg")


def save(fig, fig_id: str, slug: str) -> list[Path]:
    paths = []
    for ext in FORMATS:
        p = _inside(OUT / f"fig_{fig_id}_{slug}.{ext}")
        kw = {"dpi": 300} if ext == "png" else {}
        if ext == "pdf":
            kw["metadata"] = {"CreationDate": None, "Creator": "paper_figures"}
        elif ext == "svg":
            kw["metadata"] = {"Date": None}
        fig.savefig(p, bbox_inches="tight", pad_inches=0.03, **kw)
        paths.append(p)
    _assert_font_sizes(fig, fig_id)
    plt.close(fig)
    return paths


def _assert_font_sizes(fig, fig_id: str) -> None:
    small = [t.get_text() for t in fig.findobj(matplotlib.text.Text) if t.get_text().strip() and t.get_visible() and t.get_fontsize() < MIN_FONT_PT - 1e-9]
    if small:
        raise AssertionError(f"{fig_id}: text below {MIN_FONT_PT} pt: {small[:5]}")


# ------------------------------------------------------------------ common source files
PC10 = "experiments/privacy_confirmation_10split"
PFT = "experiments/privacy_fidelity_tstr"
PCS = "experiments/privacy_confirmation_shap"
REC = "reconciliation/corrected"
TTS = "experiments/mps_improvement/tt_svd"
SPLITS = (42, 102, 256, 512, 1023, 2024, 3141, 4096, 5555, 7777)
ORIGINAL_SPLITS = (42, 102, 256)
