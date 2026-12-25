#!/usr/bin/env python3
"""Write paper_figures/FIGURES.md: hand-written captions + number tables generated from FIGURE_CHECKS.json.

  /opt/miniconda3/bin/python -I -B paper_figures/write_figures_md.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

PC10, PFT, PCS, REC, TTS = S.PC10, S.PFT, S.PCS, S.REC, S.TTS

FIGS = [
    # id, title, placement, sources, caption, derived-number notes
    ("A1", "Membership attack does worse against MPS-QCBM in all 10 splits", "Main text",
     [f"{PC10}/per_split_privacy.csv", f"{PC10}/paired_tests.csv"],
     "Model-based membership-inference attack AUC (5-fold out-of-fold XGBoost on distance, density and neighbour-count "
     "features of each real record relative to the synthetic set; 0.5 = chance, lower = less disclosure) for MPS-QCBM (repaired) "
     "and SMOTE-NC, one row per data split; each point is the mean over 3 generator seeds and lines join the pair from the same split. "
     "Filled markers: the 3 splits of the earlier 3-split study (42, 102, 256); hollow markers: the 7 new splits. "
     "Vertical references: AUC = 0.5 (thin solid), the mean permuted-label AUC of the MPS-QCBM and SMOTE-NC runs (dotted; empirical chance), "
     "and the mean holdout-reference AUC (dashed; attack against fresh real patients who were never used for training). "
     "Annotation: mean paired difference over n = 10 splits with t-based 95% CI and paired-t p (the single primary endpoint, so Holm p = p). "
     "MPS-QCBM had lower attack AUC in 10/10 splits: lower measured disclosure risk than SMOTE-NC. MPS-QCBM sits slightly above the holdout "
     "reference (0.4864) in every split, so its records are not indistinguishable from fresh real patients. The x-axis is zoomed to the data range. "
     "MPS-QCBM is a classical tensor-network simulation.", []),
    ("A2", "All 7 privacy endpoints favour MPS-QCBM (repaired) over SMOTE-NC", "Main text",
     [f"{PC10}/paired_tests.csv"],
     "Effect sizes for the primary and six secondary privacy endpoints of the 10-split confirmation, MPS-QCBM (repaired) vs SMOTE-NC. "
     "Each row is the mean paired difference over n = 10 splits (each split = mean of 3 generator seeds) with its t-based 95% CI, sign-aligned so that "
     "the right of zero always means lower measured disclosure for MPS-QCBM (SMOTE − MPS for AUC/rate endpoints, MPS − SMOTE for median DCR). "
     "Units differ, so every endpoint has its own x-axis, all starting at or below zero. Left: raw means; right: Holm-adjusted p (Holm over the "
     "7 endpoints, as committed) and the wording rule. Endpoints: model-based attack AUC; attack TPR at 1% FPR; distance-based attack AUC; "
     "worst-case AUC (per-run maximum of the two attacks); median distance to closest record (DCR, standardised units); near-copy rate "
     "(share of synthetic records with DCR below τ₅, the 5th percentile of real-to-real leave-one-out distances); exact-copy rate.",
     ["Count 7/7 Holm p < 0.05: number of rows in the plot with p_holm < 0.05 (paired_tests.csv, families primary+secondary)."]),
    ("A3", "At 1% false positives the attack finds 5.5× more members from SMOTE-NC than from MPS-QCBM (repaired)", "Main text",
     [f"{PC10}/per_run_privacy.csv", f"{PC10}/per_split_privacy.csv", f"{PC10}/paired_tests.csv", "paper_figures/regenerated/privacy_per_record_split*.npz"],
     "Membership-attack ROC curves. Out-of-fold attack scores were never saved, so they were regenerated (rule 2) for all 10 splits × 3 generator seeds "
     "with the unchanged study code and seeds; every regenerated AUC and TPR@1%FPR equals the committed value (max |difference| 9.7 × 10⁻¹⁷; "
     "REGENERATION_CHECKS.json). Curves are vertically averaged over the 30 runs using the same step definition as the committed TPR@1%FPR "
     "(maximum TPR at FPR ≤ x), so each curve passes exactly through the committed mean TPR@1%FPR quoted in the legend. (a) linear axes; "
     "(b) log–log axes from 10⁻³ with a vertical line at FPR = 1%. The permuted-label curve pools the permuted-label runs of holdout reference, "
     "MPS-QCBM (repaired), SMOTE-NC, Gaussian copula and independent marginal (150 runs). Lower curves = lower measured disclosure.",
     ["Ratio 5.5× = mean_comparator / mean_treatment of attack_tpr_at_1pct_fpr in paired_tests.csv (recorded in FIGURE_CHECKS.json)."]),
    ("A4", "MPS-QCBM (repaired) records sit 2.0× farther from training patients than SMOTE-NC records", "Main text",
     [f"{PC10}/per_run_privacy.csv", f"{PC10}/per_split_privacy.csv", f"{PC10}/paired_tests.csv", "paper_figures/regenerated/privacy_per_record_split42.npz"],
     "Distance to the closest training record (DCR; Euclidean distance in units standardised on the training diabetics). "
     "(a) Illustrative, split 42, generator seed 11: empirical CDFs of per-record DCR for every generator and for the holdout reference "
     "(1,358 real held-out patients; dashed). Per-record DCRs were regenerated under rule 2; each curve's median equals the committed value "
     "within 1e-9. The dotted line marks τ₅ (near-copy threshold). The x-axis is symmetric-log (linear below 0.01). "
     "(b) All 10 splits: mean of the split-level median DCR with t-based 95% CI (n = 10; CIs are narrower than the markers); dashed line and grey band = holdout-reference "
     "mean and 95% CI. Only methods available at all 10 splits are shown (MPS-QCBM jitter and grid exist for 3 splits only). Larger = farther "
     "from real training patients = lower measured disclosure risk; the axis starts at 0.", []),
    ("A5", "SMOTE-NC produces near-copies at 3.6× the natural rate seen in real held-out patients", "Main text",
     [f"{PC10}/per_split_privacy.csv"],
     "(a) Near-copy rate (share of synthetic records with DCR < τ₅) and (b) exact-copy rate (share of synthetic records equal to a training "
     "record after rounding to the data's recorded precision), mean over n = 10 splits with t-based 95% CI; bars start at 0. The dashed line and grey band "
     "are the holdout reference's mean and 95% CI: the rate at which fresh real patients fall that close to (or coincide with) a training patient, "
     "i.e. the natural rate. SMOTE-NC's near-copy rate is 3.6× the natural rate (17.67% vs 4.96%); MPS-QCBM (repaired) is at 4.38%. "
     "Note that the Gaussian copula's exact-copy rate (2.85%) exceeds SMOTE-NC's (1.21%) and is close to the natural rate (2.57%), because "
     "the copula reuses empirical quantiles of features that take few distinct values; MPS-QCBM (repaired) and the independent marginal are near 0.04%.",
     ["Ratio 3.6× = mean(frac_below_rr_p5, smote) / mean(frac_below_rr_p5, holdout_reference); the brief's 'about 3.5×' is 3.566 in the file."]),
    ("A6", "Design A: MPS-QCBM (jitter) records are farther from training patients than SMOTE-NC in 10/10 splits", "Main text",
     [f"{PFT}/per_run_privacy.csv", f"{PFT}/paired_tests.csv"],
     "Canonical privacy audit (Design A; augmentation ratio 50%, 3,393 synthetic rows per run, 10 splits × 3 generator seeds). "
     "(a) Median DCR per split (mean of 3 generator seeds) for MPS-QCBM (jitter) and SMOTE-NC, paired by split; hollow reference markers show the "
     "Gaussian copula and independent-marginal control. Annotation (from paired_tests.csv, family E_primary): mean difference with t-based 95% CI, "
     "Holm p, and number of splits favouring MPS. The x-axis starts at 0. (b) Distance-based attack AUC (members = training diabetics, "
     "non-members = held-out diabetics) per generator, mean ± t-based 95% CI over n = 10 splits; the dotted line is chance. "
     "MPS-QCBM (jitter) has lower measured disclosure risk than SMOTE-NC, but every non-SMOTE generator, including both simple controls, "
     "is at chance on the distance attack. In this design MPS-QCBM (jitter) is the canonical D32 model's grid samples jittered within their bins; "
     "it is a different MPS-QCBM from the repaired model of A1–A5.", []),
    ("A7", "The privacy–utility trade-off (Design A)", "Main text",
     [f"{PFT}/per_run_privacy.csv", f"{PFT}/per_run_tstr.csv", f"{PFT}/paired_tests.csv"],
     "x: distance-attack |AUC − 0.5| at ratio 50% (0 = chance; lower = less measured disclosure); y: train-on-synthetic, test-on-real (TSTR) "
     "PR-AUC of XGBoost trained on all real non-diabetic training rows plus synthetic diabetics only. Points are means over n = 10 splits "
     "(each split = mean of 3 generator seeds) with t-based 95% CIs on both axes; the horizontal line and band are the real-data (TRTR) "
     "reference mean and 95% CI. Both axes come from the same design (Design A). SMOTE-NC has higher utility and higher disclosure than "
     "MPS-QCBM (jitter). The Gaussian copula sits next to MPS-QCBM on disclosure (|AUC − 0.5| 0.0074 vs 0.0089) but has clearly higher utility "
     "(PR-AUC 0.868 vs 0.826, close to TRTR 0.873). The y-axis is zoomed; the x-axis starts at 0.", []),
    ("B1", "Augmentation methods differ by at most 0.0027 F1 at any ratio, smaller than the split-to-split SD of 0.0088", "Main text",
     [f"{REC}/aggregate_results.csv", f"{REC}/unit_level_results.csv"],
     "Test F1 of XGBoost trained on real data plus synthetic minority rows (30/40/50% of the real minority count) for MPS-QCBM (grid; the corrected "
     "canonical D32 generator), SMOTE-NC, the uniform control and the independent-marginal control; the black line (and grey band in (a)) is the real-only baseline. "
     "(a) Experiment C: mean ± t-based 95% CI over n = 10 data splits. (b) Experiment B: fixed split 42, mean ± 95% CI over n = 5 generator seeds "
     "(the baseline has no seed variation, so it has no band). Markers are offset horizontally for legibility. Both y-axes are zoomed. The split-to-split SD of the "
     "real-only F1 in Experiment C is 0.0088, larger than the largest spread between methods at any ratio (0.0027), so the differences shown "
     "are smaller than the noise between data splits.",
     ["Max spread 0.0027 = max over experiment × ratio of (max − min) of the four methods' mean F1 (unit_level_results.csv, f1); recomputed in tests."]),
    ("B2", "MPS-QCBM and SMOTE-NC are statistically equivalent on all 42 utility comparisons", "Main text",
     [f"{REC}/unit_level_results.csv", f"{REC}/paired_tests.csv"],
     "Mean paired difference MPS-QCBM (grid) − SMOTE-NC with t-based 95% CI for 7 metrics × 3 augmentation ratios × 2 experiments "
     "(C: n = 10 splits, circles; B: n = 5 generator seeds on split 42, squares), recomputed from unit_level_results.csv. Where the committed "
     "paired_tests.csv covers a comparison (F1, 6 cells), the recomputed mean, CI and p match it within 1e-9. Holm adjustment over all 42 "
     "comparisons: no cell is significant (smallest Holm p = 0.70), so every comparison is 'statistically equivalent' (no formal equivalence test). "
     "Brier score: lower is better. Each metric has its own symmetric x-axis around zero. Full table: derived_B2_paired_differences.csv.", []),
    ("B3", "No generator's synthetic data matches real training data in TSTR; the Gaussian copula comes closest", "Main text",
     [f"{PFT}/per_run_tstr.csv", f"{PFT}/paired_tests.csv"],
     "Train-on-synthetic, test-on-real: classifiers trained on all real non-diabetic training rows plus n_min synthetic diabetics (no real "
     "diabetics), evaluated on the real test split. Bars: mean over n = 10 splits (each = mean of 3 generator seeds) with t-based 95% CI; bars start at 0. "
     "Vertical line and band: real-data (TRTR) mean and 95% CI. Panel titles give the committed Holm result for MPS-QCBM (jitter) vs SMOTE-NC. "
     "SMOTE-NC outperformed MPS-QCBM (jitter) on PR-AUC and ROC-AUC under both classifiers; under logistic regression the differences are below 0.001. "
     "The repaired MPS-QCBM has no Design-A TSTR run and is not shown.", []),
    ("C1", "Marginal distributions: grid-valued MPS-QCBM samples sit on 16 levels per feature", "Appendix",
     ["paper_figures/regenerated/split42_*.csv", f"{PC10}/per_run_privacy.csv"],
     "Illustrative, split 42, generator seed 11 (10-split privacy design; 1,358 synthetic rows per generator; real = the 4,750 training diabetics "
     "used to fit every generator). (a) HbA1c and (b) blood glucose, which take 13 distinct real values each, as fine step histograms (120 bins over "
     "the real range), so the 16-level grid of MPS-QCBM (grid) and its in-bin spread under jitter are visible. (c) Age and (d) BMI as Gaussian KDEs "
     "(Scott bandwidth); the dotted line marks the BMI value 27.32 that 17.7% of real rows share (an imputed fill-in value; the KDE smooths the spike). "
     "Synthetic sets were regenerated with the study code (rule 2) and each reproduces its committed median DCR within 1e-9.", []),
    ("C2", "Dependence structure: canonical MPS-QCBM samples lose the age–BMI dependence", "Appendix",
     ["paper_figures/regenerated/split42_*.csv"],
     "Illustrative, split 42, generator seed 11. (a) |Spearman ρ(real) − Spearman ρ(synthetic)| for each feature pair (lower triangle; shared colour "
     "scale). (b) Age–BMI hexbin counts for real training diabetics and each generator (BMI axis clipped at the real 99.5th percentile), with the "
     "age–BMI Spearman ρ in each title. The canonical MPS-QCBM (grid ρ 0.04, jitter ρ 0.03) loses the real negative age–BMI association (−0.19); "
     "MPS-QCBM (repaired), SMOTE-NC and the Gaussian copula keep it (−0.19, −0.17, −0.20).", []),
    ("C3", "Fidelity summary: SMOTE-NC and the Gaussian copula are closer to the real data than MPS-QCBM (jitter)", "Main text",
     [f"{PFT}/per_run_fidelity.csv", f"{PFT}/paired_tests.csv"],
     "Design A, ratio 50%: distance between each generator's synthetic diabetics and the real training diabetics for five fidelity metrics "
     "(Wasserstein distance / feature SD averaged over the 4 continuous features; mean Jensen–Shannon distance; mean |Δ Spearman ρ| over feature pairs; "
     "RBF MMD² on standardised features; |AUC − 0.5| of a 5-fold XGBoost real-vs-synthetic discriminator). Mean over n = 10 splits ± t-based 95% CI "
     "(many CIs are narrower than the markers); log x-axes; lower = closer to real data. The committed Holm tests (family D_fidelity, 7 metrics, including Pearson "
     "correlation difference and cluster-mix deviation, which are not plotted) report SMOTE-NC outperformed MPS-QCBM (jitter) on 7/7 and the Gaussian "
     "copula outperformed MPS-QCBM (jitter) on 7/7.", ["Counts 7/7 = rows of paired_tests.csv family D_fidelity whose statement starts 'SMOTE outperformed' / 'gaussian_copula outperformed'."]),
    ("D1", "Canonical MPS-QCBM training ends at or above the independent-marginal NLL", "Appendix (methods)",
     ["experiments/experiment_B_corrected_20261025/split_42/gen_*/training_history.json", "experiments/experiment_C_corrected_20261025[_cont]/split_*/gen_*/training_history.json",
      "manifest.json of each job"],
     "Training negative log-likelihood (nats per row, 16-level grid, 65,536 states) of all 35 saved corrected models (Experiment B: split 42 × 5 seeds; "
     "Experiment C: 10 splits × 3 seeds, canonical job mapping), thin lines; thick line = median per epoch. Horizontal lines: uniform model "
     "(ln 65,536 = 11.09) and the maximum-likelihood independent-marginal model on the same training rows (sum of empirical marginal entropies; mean 8.507, "
     "band = range over the 10 splits; computed from the encoded training rows, see derived_D1_marginal_nll.json). (b) Final NLL minus the marginal NLL "
     "of the same split: 35/35 models end at or above the marginal-model NLL (median +0.016 nats, minimum +0.0035), i.e. gradient training of the canonical "
     "MPS-QCBM does not improve on independent marginals. The y-axis in (a) is zoomed.",
     ["Marginal NLL 8.507, median gap +0.016, 35/35: derived from the training rows (pft.split_context encoded_minority) and training_history.json; values in derived_D1_marginal_nll.json."]),
    ("D2", "Repaired MPS-QCBM: cross-validated selection and preregistered gates", "Appendix (methods)",
     [f"{TTS}/gate_B_20261026/selection_grids/s42_g11_L3.csv", f"{TTS}/gate_C_20261026/selected_configs.json", f"{TTS}/gate_A_20261026_evaluation/per_run_results.csv",
      f"{TTS}/gate_A_20261026_evaluation/outcome.json", f"{TTS}/gate_B_20261026/gate_B_summary.json", f"{TTS}/gate_C_20261026/df1_per_run.csv",
      f"{TTS}/gate_C_20261026/gate_C_summary.json", f"{TTS}/PREREGISTRATION.md", "experiments/mps_improvement/dependency_recovery/PREREGISTRATION.json",
      "experiments/mps_improvement/dependency_fidelity/DF1_PREREGISTRATION.json", f"{PC10}/per_run_privacy.csv"],
     "(a) 5-fold cross-validated held-out NLL over the 11 smoothing settings × 64 bond-rank configurations for split 42, seed 11; the selected configuration "
     "(add-α 0.01, ranks 1-1-4; boxed) has the lowest CV NLL. (b) Preregistered gates, per run, with each gate's threshold (dashed; parsed from the "
     "preregistration text) and the verdict exactly as recorded: Gate A (planted 0.04-nat age–BMI dependence, synthetic data; held-out NLL gain over "
     "independence, 3 data seeds × 3 init seeds; recorded FAIL_optimization_or_model_limitation, shown as FAIL; the criterion is a mean gain ≥ 0.020); "
     "Gate B (real data, held-out NLL gain = −Δ over the independent model in the same encoding, 3 splits × 3 seeds; recorded FAIL: G4/G5 on gain pass, "
     "the gate fails on G6 synthetic quality and on G3, which is undefined for a closed-form estimator); Gate C (real data, age–BMI dependence "
     "G_dep carried by 20,000 samples minus the independent arm, same seed; recorded PASS). Black horizontal lines = group means. (c) Selected configuration in all 30 "
     "runs of the 10-split audit: smoothing add 0.01 everywhere; ranks 1-1-4 (150 parameters) in 20 runs and 1-1-2 (88 parameters) in 10.",
     ["Thresholds 0.020 / 0.01 / 0.01 parsed by regex from the preregistration files (make_generator.thresholds)."]),
    ("D3", "Schematic of the repaired Born machine", "Main text (methods)",
     [f"{PC10}/per_run_privacy.csv (dims, ranks_selected)"],
     "Repaired MPS-QCBM: a 4-site tensor train (matrix product state) in the order HbA1c → glucose → age → BMI with physical dimensions 13, 13, 15, 16 "
     "(HbA1c and glucose: one index per observed value; age: quantile bins; BMI: quantile bins plus a dedicated bin for the imputed value 27.32). "
     "Bond ranks selected by 5-fold CV across the 30 audit runs: r₁ = 1, r₂ = 1, r₃ = 2–4 (thicker line = coupled bond). Fitting is closed form: "
     "smoothed 4-D histogram → square root → TT-SVD truncated to the selected ranks → Born rule p = ψ² and normalisation → exact sampling and decoding. "
     "This is a classical tensor-network simulation; no quantum hardware or quantum advantage is involved. This is the only non-data figure; its numbers "
     "are read from per_run_privacy.csv.", []),
    ("E1", "SHAP global importance: the ranking is identical for the real-only and every augmented model", "Appendix",
     [f"{PCS}/per_run_shap.csv"],
     "Mean |SHAP| (exact TreeSHAP, log-odds) per feature on the real test split for the XGBoost classifier trained on real data only and on real data "
     "augmented with each generator (ratio 50%). Bars: mean over splits (each split = mean of 3 generator seeds) ± t-based 95% CI; n = 10 splits, except "
     "MPS-QCBM (repaired), which exists for 3 splits; bars start at 0. Regenerated in the shared style from the committed per-run values.", []),
    ("E2", "Attribution shift: SMOTE-NC shifts the classifier's attributions less than MPS-QCBM (jitter)", "Appendix",
     [f"{PCS}/per_run_shap.csv", f"{PCS}/paired_tests.csv"],
     "Attribution shift δ = mean over test rows of Σ_features |SHAP(model) − SHAP(real-only model)|, for (a) augmentation and (b) TSTR models. "
     "Mean over splits ± t-based 95% CI (n per row in the label). Committed Holm results (family S): augmentation, MPS-QCBM (jitter) 1.258 vs SMOTE-NC 1.144, SMOTE-NC "
     "outperformed (Holm p = 5.4 × 10⁻⁵); TSTR, 5.088 vs 2.724, SMOTE-NC outperformed (Holm p = 1.7 × 10⁻¹¹). MPS-QCBM (repaired) vs SMOTE-NC is statistically "
     "equivalent in both (n = 3 splits). The x-axes start at 0.", []),
    ("E3", "Per-record SHAP values (beeswarm and dependence), split 42", "Appendix",
     [f"{PCS}/illustrative_shap_split42_gen11.npz"],
     "Illustrative, split 42, generator seed 11: per-record TreeSHAP values on all 19,230 test patients for the real-only, SMOTE-NC-augmented and "
     "MPS-QCBM (repaired)-augmented XGBoost models. (a) Beeswarm-style strip plots (random vertical jitter), coloured by the feature's percentile rank. "
     "(b) Dependence plots for HbA1c and glucose with the three models overlaid (small horizontal jitter). All points are drawn; scatter layers are "
     "rasterised inside the vector files. The all-split summary is in E1/E2.", []),
]


def main():
    checks = json.loads((S.OUT / "FIGURE_CHECKS.json").read_text())
    lines = ["# Paper figures", "",
             "Generated by `paper_figures/make_all.py` from committed results (plus rule-2 regenerated per-record values, all verified against the "
             "saved summaries; see `REGENERATION_CHECKS.json`). Every annotated number is listed below with its source file and column; "
             "`FIGURE_CHECKS.json` holds the plotted value next to the value recomputed from the file, and `tests/test_paper_figures.py` re-checks them.",
             "", "Conventions: error bars are t-based 95% CIs over the stated n (splits unless stated); 'outperformed' only where Holm p < 0.05, "
             "otherwise 'statistically equivalent'; privacy is reported as measured disclosure risk; MPS-QCBM is a classical tensor-network simulation. "
             "Colours/markers are fixed per method (style.py); the light-blue/grey slots are not colour-blind separable on their own, so each method also has "
             "its own marker shape, line style or hatch.", "",
             "| ID | Title | Placement | Files (pdf/png/svg) |", "|---|---|---|---|"]
    for fid, title, place, _src, _cap, _d in FIGS:
        stem = next(S.OUT.glob(f"fig_{fid}_*.pdf")).stem
        lines.append(f"| {fid} | {title} | {place} | `{stem}` |")
    lines.append("")
    for fid, title, place, src, cap, derived in FIGS:
        stem = next(S.OUT.glob(f"fig_{fid}_*.pdf")).stem
        lines += [f"## Fig. {fid}: {title}", "", f"**Placement:** {place}. **Files:** `{stem}.pdf`, `.png` (300 dpi), `.svg`.", "",
                  f"**Caption.** {cap}", "", "**Source files:** " + "; ".join(f"`{s}`" for s in src), "",
                  "**Numbers on the figure** (plotted value = value recomputed from the source; see FIGURE_CHECKS.json):", "",
                  "| Label | Value | Source (file · column · selection · aggregation) |", "|---|---|---|"]
        for it in checks.get(fid, []):
            v = it["plotted"]
            val = it.get("shown_as") or (f"{v:.6g}" if isinstance(v, float) else str(v))
            lines.append(f"| {it['label']} | {val} | {describe(it['source'])} |")
        for d in derived:
            lines.append(f"| derived | — | {d} |")
        lines.append("")
    S.write_text(S.OUT / "FIGURES.md", "\n".join(lines) + "\n")


def describe(spec: dict) -> str:
    if "ratio" in spec:
        return "ratio of [" + describe(spec["ratio"][0]) + "] / [" + describe(spec["ratio"][1]) + "]"
    if "diff" in spec:
        return "[" + describe(spec["diff"][0]) + "] − [" + describe(spec["diff"][1]) + "]"
    if "abs" in spec:
        return "abs(" + describe(spec["abs"]) + ")"
    if "npz" in spec:
        return f"`{spec['npz']}` · len({spec['key']})"
    if "json_path" in spec:
        return f"`{spec['file']}` · " + ".".join(spec["json_path"])
    where = ", ".join(f"{k}={v}" for k, v in spec.get("where", {}).items())
    col = spec["column"] + (f" & {spec['column2']}" if "column2" in spec else "")
    agg = spec.get("agg", "first") + (" (per-split mean first)" if "groupby_mean" in spec else "")
    return f"`{spec['file']}` · {col} · {where or 'all rows'} · {agg}".replace("|", "\\|")


if __name__ == "__main__":
    main()
