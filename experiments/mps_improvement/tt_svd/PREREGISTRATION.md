# Preregistration: TT-SVD MPS Born Machine with a Repaired Representation

**Frozen:** 2026-10-26, before any gate was run.
- No real-data cross-fit, NLL or gate number had been computed. Only test-suite toy data and *random synthetic levels* (for timing) had been used.
- SHA-256 is recorded in `PREREGISTRATION.sha256`.
- Changes go to `PROTOCOL_DEVIATIONS.md` with a timestamp.

**What the model is:** a classical tensor-network model, called an "MPS Born machine". It has no qubits or circuit, and no quantum-advantage claim is made.

## 1. Hypotheses

- **H-A (estimator):** on the planted 0.04-nat age~BMI target at n = 4,750, the cross-fitted TT-SVD Born machine meets the dependency-recovery PASS rule.
- **H-B (real data, primary):** on the real diabetics of Stage B1 splits 42, 102 and 256, the repaired TT-SVD Born machine (L3) beats the independent-feature baseline in the same encoding by ≥ 0.01 nats per row of held-out NLL **on every split**.
- **H-C (real data):** L3 samples carry the held-out age~BMI dependency per DF-1 H1.

H-B is the decisive one. Its ceiling is set by the data: the add-0.5 age~BMI pair model gains 0.044 / 0.033 / 0.050 on the grid.

## 2. Data roles, splits and seeds

**Gates B and C, and the privacy diagnostics:**
- **Data:** `stage_b1/b1_common.load_partitions(split)` for splits 42, 102 and 256. Minority **training** rows only, cut into fit 4,750 / stop 678 / assess 1,358 (partition seed 20261025).
- **Fit rows:** the *only* rows used to fit encoders, bin edges, maps, the estimator, the independent baseline, the copula and SMOTE anchors. They are also the rows for K = 5 cross-fitting.
- **Stop rows:** **unused.** Selection is done by cross-fitting on the fit rows, so the fitted-model size stays 4,750, as in B1.
- **Assess rows:** used only for gate scoring, as the privacy holdout reference and as membership-inference non-members.
- **The real test split is never read.**
- **Generator seeds:** 11, 22 and 33. Each seed sets the cross-fit fold assignment, the sampling and the jitter (decode seed = seed·1000 + 1). The estimator itself is deterministic.

**Gate A:**
- **Data:** the dependency-recovery datasets (`dependency_recovery/calibration_20261026` targets `copula` and `control`; `dr_target.sample_splits`; sizes 4,750 / 678 / 1,358; data seeds 101, 202 and 303).
- **Seeds:** "init" seeds 11, 22 and 33 are used as the fold seeds; the seed pairs are fully crossed (9 per target).
- **Train rows:** cross-fitting (K = 5) and the final fit.
- **Validation rows:** unused.
- **Test rows (synthetic):** gate scoring only.

## 3. Representation and sites

**L3 (final):** `representation.Representation("new")`, one site per feature, in the order **HbA1c → glucose → age → BMI**.
- **HbA1c and glucose:** lossless value indices (13 each).
- **Age:** 16 training quantile bins, with duplicate edges merged.
- **BMI:** 15 quantile bins plus an exact 27.32 bin.
- **Decoding:** uniform within-bin jitter; a regular-bin draw never rounds to 27.32.

**Gate A:** the planted targets are defined on the 16-level grid, so Gate A uses `OldGrid("new")`, per-feature sites in the new order, with the target and criteria unchanged. It tests the **estimator**, not the representation.

**Controlled ladder (descriptive, Gate B data), one change per step:**
1. **L0:** old grid, 16 **binary** sites, old order. A global rank cap in {1, 2, 4, 8}, because per-bond grids are infeasible over 15 bonds.
2. **L1:** old grid, **per-feature** sites, old order.
3. **L2:** **repaired representation**, old order.
4. **L3:** repaired representation, **new order**.

Each level's gain Δ is measured against the independent baseline **in its own encoding**, since NLLs are not comparable across encodings.

## 4. Estimator and selection grid

- **Born construction:** `ttsvd.TTBornMachine(kind="born")` (√P_s → truncated TT-SVD → A²/Z).
- **Smoothing grid:**
  - shrink λ ∈ {0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0}, where λ = 1 is exactly the independent baseline;
  - add α ∈ {0.01, 0.05, 0.1, 0.5}.
- **Ranks:** per bond ∈ {1, 2, 4, 8}, capped at the feasible maximum (64 combinations for 4 sites).
- **Selection rule:** the lowest mean K = 5 fold-held-out NLL. Ties go to fewer parameters, then grid order. A configuration with any infinite fold NLL is ineligible. The chosen configuration is refitted on all the selection rows. Implemented in `cv_select.cross_fit_select`.
- **Comparator (descriptive only):** `kind="direct"` (TT-SVD of P_s itself) at L3's selected configuration. It reports negative cells and mass, and the TV effect of clipping.
- **Recorded:** effective ranks, discarded singular-value mass, reconstruction error, normalisation error, Z (dense and transfer), parameter count, fit and sampling time.

## 5. Gate criteria (copied unchanged)

**Gate A:** `experiments/mps_improvement/dependency_recovery/PREREGISTRATION.json` (SHA-256 `16e74fcd2db6ca4b30751d31685171c745a9ce127db95278cabb2842812b4480`), criteria A1–A4, B1–B2, C1–C3, D and V, plus its PASS / FAIL / INCONCLUSIVE rule. Evaluated with the unchanged `evaluate_dependency_recovery.py`.

**Gate B:** `stage_b1/PLAN.md` §7, G1–G8, evaluated with `analyze_b1.run_checks`, `split_summary` and `gate` unchanged, applied to the single L3 candidate:
- **G4:** for each of splits 42, 102 and 256, the seed-mean Δ ≤ −0.01 nats in the candidate's own encoding.
- **G5:** every one of the 9 runs has Δ < 0.
- **G6:** synthetic quality no worse than the marginal control in the same encoding (TV + 0.02, |Δcorr| + 0.01, copies + 0.01·n, valid decodes).
- G1 (tests), G2 (numerics), G7 (encoding) and G8 (cost) as written.
- **Never averaged across splits to pass.**

**Gate C:** `dependency_fidelity/DF1_PREREGISTRATION.json` (SHA-256 `3a65b9ca0d17e42c5745e566d080d784dc238fd2d213172f4359a2498c303eea`) validity and H1, evaluated with `run_df1.verdict` unchanged:
- **The L3 arm takes the MPS slot** that `verdict` scores. The R0 arm is computed as in DF-1, as a reproduction check.
- N = 20,000; seeds 11, 22 and 33; the common grid is `GridEncoding(fit rows)`.

**Undefined criteria** (`reports/MPS_REPRESENTATION_AUDIT.md` §4): **Gate A B2** and **Gate B G3** need epochs and parameter drift, which do not exist for a closed-form estimator.
- **As written:** recorded `UNDEFINED`, which the unchanged code scores as not met.
- **Proposed analog** (reported separately, **never used for a verdict without approval**): λ < 1 or additive smoothing (i.e. not the independent endpoint), **and** a KL to the target (Gate A) or held-out NLL (Gate B) that beats the independent product fitted on the same rows by ≥ 0.01.
- **Verdict rule:**
  - A gate that fails other criteria is **FAIL**.
  - A gate that meets every criterion except the undefined one is **INCONCLUSIVE (pending decision on B2/G3)**.

## 6. Privacy diagnostics (reported, not gating)

**Data:** B1 partitions. "Training diabetics" = fit rows; "held-out diabetics" = assess rows.

**Methods,** each drawing **1,358 rows** to match the holdout reference, with seeds 11, 22 and 33:

| Method | Construction |
|---|---|
| **L3 TT-SVD** | Repaired representation, jitter decode |
| **L1 TT-SVD on the old grid** | Grid-point decode, to isolate the decoding effect |
| **Canonical D32 MPS** | Stage B1 R0 saved cores, grid decode |
| **Copula** | `pft.GaussianCopula` on fit rows |
| **SMOTE** | DF-1 SMOTENC arm: fit minority + training majority anchors, synthetic rows only |
| **Independent product** | Add-0.5 marginals in the repaired encoding, jitter decode |
| **Holdout reference** | The assess rows themselves |

**Rules** (identical to `privacy_fidelity_tstr`):
- 4 continuous features standardised on fit rows; smoking ignored.
- Exact copy = all 4 features equal at dataset precision (HbA1c 1, age 2, glucose 0, BMI 2 decimals).
- Near copy = DCR < the 5th percentile of the leave-one-out real-to-real NN distance among fit rows.
- Median and p5 DCR; median NNDR.
- Distance-based membership-inference AUC: 1,358 fit rows (`default_rng(10_000 + split)`) vs the 1,358 assess rows; score = −(distance to the nearest synthetic row).

## 7. Stopping, failure and runtime

- Any exception, non-finite probability, normalisation error > 1e-9, or invalid decode in a gate makes that gate **INCONCLUSIVE**, never PASS.
- **Runtime limit:** 60 minutes wall time in total (estimated at about 15 min on 4 workers). Over the limit: stop and report.
- **Output protection:** a fresh output directory per run; every runner refuses to overwrite.
- No commits.

## 8. Decision rule (copied from the task brief, §10)

| Outcome | Recommendation |
|---|---|
| All three gates PASS **and** privacy stays at or better than the holdout reference | Recommend Phases 5–6. Draft, but do not run, a preregistered Pareto study. |
| Gates pass but privacy falls to copula or SMOTE levels | Report the trade-off; recommend against "beats both" as framed |
| **Gate B FAILS** with the regularised estimator | Conclude that, at this sample size, the data do not support a dependence-learning advantage for any model; recommend stopping the MPS dependence line |
