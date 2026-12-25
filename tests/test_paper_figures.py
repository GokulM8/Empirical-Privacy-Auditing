"""Tests for paper_figures/: outputs exist, annotated numbers match their source files, colours are consistent,
and no figure script writes outside paper_figures/.

  OMP_NUM_THREADS=1 /opt/miniconda3/bin/python -m pytest -q -p no:cacheprovider tests/test_paper_figures.py
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
PF = REPO / "paper_figures"
sys.dont_write_bytecode = True
sys.path.insert(0, str(PF))

import style as S  # noqa: E402

FIG_IDS = ["A1", "A2", "A3", "A4", "A5", "A6", "A7", "B1", "B2", "B3", "C1", "C2", "C3", "D1", "D2", "D3", "E1", "E2", "E3"]
SCRIPTS = ["make_privacy.py", "make_utility.py", "make_fidelity.py", "make_generator.py", "make_shap.py", "make_all.py", "regenerate_privacy.py"]
SPEC_COLORS = {  # the paper's fixed palette
    "repaired_mps": "#0072B2", "mps_jitter": "#56B4E9", "mps_grid": "#9BB7D4", "smote": "#D55E00", "gaussian_copula": "#009E73",
    "independent_marginal": "#999999", "ctrl_uniform": "#CCCCCC", "holdout_reference": "#000000",
}
SPEC_NAMES = {"repaired_mps": "MPS-QCBM (repaired)", "mps_jitter": "MPS-QCBM (jitter)", "mps_grid": "MPS-QCBM (grid)", "smote": "SMOTE-NC",
              "gaussian_copula": "Gaussian copula", "independent_marginal": "Independent marginal", "ctrl_uniform": "Uniform control",
              "holdout_reference": "Holdout reference (real)", "chance": "Chance (permuted labels)"}


# ---------------------------------------------------------------- outputs
@pytest.mark.parametrize("fig_id", FIG_IDS)
def test_every_figure_exists_in_three_formats(fig_id):
    for ext in ("pdf", "png", "svg"):
        hits = list(PF.glob(f"fig_{fig_id}_*.{ext}"))
        assert len(hits) == 1, f"{fig_id}.{ext}: {hits}"
        assert hits[0].stat().st_size > 1000


def test_figures_md_has_an_entry_per_figure():
    text = (PF / "FIGURES.md").read_text()
    for fig_id in FIG_IDS:
        assert re.search(rf"^## Fig\. {fig_id}\b", text, re.M), fig_id


def test_png_is_300_dpi():
    from PIL import Image
    for p in PF.glob("fig_*.png"):
        dpi = Image.open(p).info.get("dpi", (0, 0))
        assert round(dpi[0]) == 300, (p.name, dpi)


# ---------------------------------------------------------------- numbers
def _checks() -> dict:
    return json.loads((PF / "FIGURE_CHECKS.json").read_text())


def test_every_figure_has_provenance_checks():
    data = _checks()
    for fig_id in FIG_IDS:
        assert data.get(fig_id), f"no FIGURE_CHECKS entries for {fig_id}"


def test_every_annotated_number_matches_its_source_file():
    S._CACHE.clear()
    n = 0
    for fig_id, items in _checks().items():
        for it in items:
            src = S.source_value(it["source"])  # recomputed here from the file, independently of the plotting run
            if isinstance(src, str) or isinstance(it["plotted"], str) or isinstance(src, bool):
                assert it["plotted"] == src, (fig_id, it["label"])
            else:
                assert abs(float(it["plotted"]) - float(src)) <= it["tolerance"], (fig_id, it["label"], it["plotted"], src)
            n += 1
    assert n > 200


def test_headline_numbers_from_the_brief():
    """The values the brief quotes, read back from the committed files (the file wins if they differ)."""
    pt = pd.read_csv(REPO / S.PC10 / "paired_tests.csv")
    p = pt[(pt.family == "primary") & (pt.metric == "model_attack_auc")].iloc[0]
    assert round(p.mean_difference, 4) == -0.0528 and round(p.ci95_low, 4) == -0.0621 and round(p.ci95_high, 4) == -0.0435
    assert f"{p.p_t:.1e}" == "4.3e-07" and int(p.n_units - p.positive_differences) == 10
    t = pt[(pt.family == "secondary") & (pt.metric == "attack_tpr_at_1pct_fpr")].iloc[0]
    assert f"{100 * t.mean_treatment:.2f}" == "0.94" and f"{100 * t.mean_comparator:.2f}" == "5.14"
    e = pd.read_csv(REPO / S.PFT / "paired_tests.csv")
    e = e[e.family == "E_primary"].iloc[0]
    assert f"{e.mean_difference:.3f}" == "0.114" and f"{e.ci95_low:.3f}" == "0.111" and f"{e.ci95_high:.3f}" == "0.118"


def test_a5_ratio_and_b1_spread_recomputed():
    ps = pd.read_csv(REPO / S.PC10 / "per_split_privacy.csv")
    ratio = ps[ps.method == "smote"].frac_below_rr_p5.mean() / ps[ps.method == "holdout_reference"].frac_below_rr_p5.mean()
    a5 = {i["label"]: i for i in _checks()["A5"]}
    assert abs(a5["ratio SMOTE near-copy / natural (title)"]["plotted"] - ratio) < 1e-12
    u = pd.read_csv(REPO / S.REC / "unit_level_results.csv")
    agg = pd.read_csv(REPO / S.REC / "aggregate_results.csv")
    sd = agg[(agg.experiment == "C_corrected") & (agg.method == "original")].f1_sd.iloc[0]
    spread = max(np.ptp([u[(u.experiment == e) & (u.method == f"{m}_m{r}")].f1.mean() for m in ("mps", "smote", "ctrl_uniform", "ctrl_marginal")])
                 for e in ("B_corrected", "C_corrected") for r in (30, 40, 50))
    assert spread < sd


def test_b2_no_holm_significant_cell_and_matches_paired_tests():
    import make_utility
    t = make_utility.b2_table()
    assert len(t) == 42 and (t.p_holm_42 >= 0.05).all()
    rp = pd.read_csv(REPO / S.REC / "paired_tests.csv")
    for _, r in t[t.metric == "f1"].iterrows():
        hit = rp[(rp.experiment == r.experiment) & (rp.treatment == f"mps_m{r.ratio}") & (rp.comparator == f"smote_m{r.ratio}") & (rp.metric == "f1")].iloc[0]
        assert abs(hit.mean_difference - r["mean"]) < 1e-9 and abs(hit.ci95_low - r.lo) < 1e-9 and abs(hit.ci95_high - r.hi) < 1e-9


def test_regenerated_values_match_saved():
    reg = json.loads((PF / "REGENERATION_CHECKS.json").read_text())
    pr = reg["privacy_per_record"]
    assert pr["all_match"] and pr["n_checks"] == 1650 and pr["max_abs_diff"] <= 1e-9
    for c in reg["illustrative_sets_split42_seed11"]["checks"]:
        assert c["abs_diff"] <= 1e-9
    rows = pd.read_csv(PF / "regenerated" / "privacy_regeneration_checks.csv")
    saved = pd.read_csv(REPO / S.PC10 / "per_run_privacy.csv").set_index(["split_seed", "seed", "method"])
    for _, r in rows.sample(200, random_state=0).iterrows():  # the saved values in the report really are the committed ones
        assert saved.loc[(r.split_seed, r.seed, r.method), r.saved_column] == pytest.approx(r.saved, abs=0, rel=0)


# ---------------------------------------------------------------- colours / names
def test_style_palette_and_names_are_the_paper_spec():
    for k, v in SPEC_COLORS.items():
        assert S.COLORS[k].upper() == v.upper(), k
    for k, v in SPEC_NAMES.items():
        assert S.NAMES[k] == v
    # every alias used in the result files resolves to one colour per method
    for alias, canon in S.ALIASES.items():
        if canon in SPEC_COLORS:
            assert S.color(alias).upper() == SPEC_COLORS[canon].upper()


def test_no_script_hard_codes_a_method_colour():
    method_hex = {v.upper() for k, v in SPEC_COLORS.items() if k != "holdout_reference"}
    for name in SCRIPTS:
        text = (PF / name).read_text()
        found = {h.upper() for h in re.findall(r"#[0-9A-Fa-f]{6}\b", text)}
        assert not (found & method_hex), f"{name} hard-codes {found & method_hex}; use style.color()"
        assert "import style as S" in text or name == "regenerate_privacy.py"


def test_svg_method_colours_only_from_palette():
    """Spot check: each data figure's SVG uses the palette colour of every method it names in its legend."""
    for fig_id, key in (("A1", "repaired_mps"), ("A1", "smote"), ("A3", "gaussian_copula"), ("B3", "mps_grid"), ("C1", "mps_jitter")):
        svg = next(PF.glob(f"fig_{fig_id}_*.svg")).read_text().lower()
        assert SPEC_COLORS[key].lower() in svg, (fig_id, key)


# ---------------------------------------------------------------- write isolation
WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC

AUDIT = r"""
import os, sys, runpy, json
log = []
flags_w = %d
def hook(event, args):
    if event == "open":
        path, mode, flags = args
        w = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (isinstance(flags, int) and flags & flags_w)
        if w and isinstance(path, (str, bytes, os.PathLike)):
            log.append(os.path.abspath(os.fsdecode(path)))
    elif event in ("os.rename", "os.remove", "os.mkdir", "shutil.rmtree", "os.replace"):
        log.append(os.path.abspath(os.fsdecode(args[0])))
sys.addaudithook(hook)
sys.argv = [sys.argv[1]]
try:
    runpy.run_path(sys.argv[0], run_name="__main__")
finally:
    open(os.environ["AUDIT_OUT"], "w").write(json.dumps(log))
""" % WRITE_FLAGS


def test_figure_scripts_write_only_inside_paper_figures():
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "audit.json"
        env = {**os.environ, "OMP_NUM_THREADS": "1", "MPLCONFIGDIR": tmp, "AUDIT_OUT": str(out), "PYTHONDONTWRITEBYTECODE": "1"}
        subprocess.run([sys.executable, "-B", "-c", AUDIT, str(PF / "make_all.py")], cwd=REPO, env=env, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=900)
        paths = json.loads(out.read_text())
        allowed = (str(PF.resolve()), str(Path(tmp).resolve()), os.path.realpath(tempfile.gettempdir()), "/dev/")
        bad = sorted({p for p in paths if not os.path.realpath(p).startswith(allowed) and out.name not in p})
        assert paths, "audit hook recorded nothing"
        assert not bad, f"writes outside paper_figures/: {bad[:10]}"


def test_regeneration_script_writes_only_into_regenerated():
    text = (PF / "regenerate_privacy.py").read_text()
    for call in re.findall(r"\.(?:to_csv|savez_compressed|write_text|open)\(([^,)]*)", text):
        assert "HERE" in call or call.strip() in ("tmp",) or "out" in call, call
