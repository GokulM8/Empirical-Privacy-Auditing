# Results: Repaired MPS Born Machine (TT-SVD) at the Three Gates, plus Privacy Diagnostics

**Date:** 2026-10-26

**Preregistration:** `PREREGISTRATION.md` (SHA-256 `0b34a153…e633e7`), frozen before any gate ran. No deviations were logged.

**Data:** training data only. The real test split was never read.

| Gate | Wall time | Directory |
|---|---|---|
| A | 181 s | `gate_A_20261026/` (+ `gate_A_20261026_evaluation/`) |
| B | 238 s | `gate_B_20261026/` |
| C + privacy | 169 s | `gate_C_20261026/` |

## 1. Gate verdicts

| Gate | Verdict | Decisive numbers | Source |
|---|---|---|---|
| **A: planted-dependency recovery** (unchanged evaluator) | **FAIL** | Held-out gain +0.012 to +0.018 in **9 of 9** dependent runs (C2 pass), but **model MI 0.005–0.006 against the planted 0.040** (C1 0 of 9; needs 0.020–0.065). Mean gain **0.015** (needs ≥ 0.020). D fails on 3 of 3 data seeds. Controls: no invented MI (≤ 0.0001). B2: UNDEFINED (proposed analog met in 9 of 9). | `gate_A_20261026_evaluation/outcome.json`, `per_run_results.csv` |
| **B: Stage B1 gate** (unchanged `analyze_b1`) | **FAIL as written** | **G4 PASS:** seed-mean Δ **−0.0386 / −0.0325 / −0.0368** (splits 42 / 102 / 256; needs ≤ −0.01). **G5 PASS:** all 9 runs < 0. **G6 FAIL** in 3 of 9 runs (single-feature TV over by 0.0008–0.0026; §4). G1, G2, G7 and G8 pass. G3 UNDEFINED (proposed analog met in 9 of 9). | `gate_B_20261026/gate_B_summary.json`, `b1_results_table.csv` |
| **C: DF-1** (unchanged `run_df1.verdict`) | **PASS** | `G_dep` **0.0407 / 0.0348 / 0.0443** against independent 0.0015 / −0.0026 / 0.0042; margin ≥ 0.01 on every split and every seed above independent. Validity holds. The original DF-1 arms reproduce exactly (max difference 0.0). | `gate_C_20261026/gate_C_summary.json`, `df1_per_run.csv` |

**Per-run Gate B Δ (L3, assess rows):**
- Split 42: −0.0386 (all 3 seeds chose the same configuration).
- Split 102: −0.0309, −0.0356, −0.0309.
- Split 256: −0.0368 (×3).

Seeds vary only the cross-fit folds and the sampling. On splits 42 and 256 every seed selected the same model, so **the 9 runs are not 9 independent model replications.**

**For reference,** an add-0.5 age×BMI pair model in the same encoding gives Δ −0.030 / −0.034 / −0.036. **The TT model matches this obvious pair model; it does not exceed it.**

## 2. Controlled ladder (Gate B data; Δ vs the independent baseline in each level's own encoding; seed means)

| Step | Change | Split 42 | Split 102 | Split 256 |
|---|---|---|---|---|
| L0 | Old grid, **binary sites**, old order | +0.160 | +0.163 | +0.164 |
| L1 | Old grid, **per-feature sites** | −0.025 | −0.020 | −0.023 |
| L2 | **Repaired representation** | −0.031 | −0.022 | −0.027 |
| L3 | **Age–BMI adjacent** (final) | **−0.039** | **−0.032** | **−0.037** |

Each step helps:
- **Per-feature sites:** the largest effect. Binary-site TT-SVD is far *worse* than independence.
- **The representation repair:** −0.002 to −0.007.
- **Adjacency:** a further −0.007 to −0.010.

Source: `gate_B_20261026/ladder_runs.csv`.

## 3. Privacy diagnostics (B1 data: training = fit rows, held-out = assess rows; n = 1,358 per method; 3 splits × 3 seeds; mean)

Rules: 4 continuous features standardised on fit rows. "Near copy" = DCR below the real-to-real leave-one-out 5th percentile. "Exact" = all 4 features equal at dataset precision. Membership inference: 1,358 fit rows vs the assess rows.

| Method | Median DCR | DCR p5 | Near-copy fraction | Median NNDR | Exact-match rate | MIA AUC |
|---|---|---|---|---|---|---|
| **Holdout reference** (real assess rows) | **0.179** | 0.040 | **0.047** | 0.785 | **0.027** | n/a (these rows are the non-members) |
| **TT-SVD L3 (repaired)** | 0.185 | 0.037 | **0.036** | 0.801 | 0.0003 | 0.493 |
| Gaussian copula | 0.185 | 0.032 | 0.048 | 0.788 | 0.028 | 0.496 |
| Independent product (repaired encoding) | 0.192 | 0.043 | 0.030 | 0.801 | 0.0004 | 0.489 |
| TT-SVD L1 (old grid, grid decode) | 0.190 | 0.076 | 0.007 | 0.819 | 0.0000 | 0.503 |
| Canonical D32 MPS (R0, grid decode) | 0.205 | 0.080 | 0.006 | 0.828 | 0.0000 | 0.501 |
| SMOTE | **0.093** | 0.009 | **0.155** | 0.588 | 0.014 | **0.595** |

Source: `gate_C_20261026/privacy_diagnostics.csv`.

**Did the repair change MPS's privacy position? Yes.**
- **Before:** canonical MPS (DCR 0.205) and old-grid TT (0.190) sat *further* from the training patients than fresh real patients do (0.179). That over-dispersion came from grid decoding.
- **After:** the repaired model sits **at the holdout level and at the copula's level** (DCR 0.185). It has **fewer near-copies than both** (3.6% vs 4.7% / 4.8%) and **MIA ≈ 0.49**, i.e. no measurable membership signal.
- **Its near-zero exact-match rate** (0.03% vs the holdout's 2.7%) mostly reflects *jittered* age and BMI values. It is not extra privacy.
- **SMOTE remains the only method below the holdout reference,** with about 3× more near-copies and MIA 0.595.

## 4. Decision under the task's §10 rule

**The rule's conditions:** the first branch needs all three gates to PASS, and they don't (A FAIL, B FAIL as written, C PASS). The third branch reads "Gate B fails with the regularised estimator → conclude the data do not support a dependence-learning advantage → stop."

**How Gate B actually failed:**
- **Gate B's dependence criteria, G4 and G5, PASS clearly.** It fails as written on **G6**, a synthetic-quality check, and on the undefined G3.
- The G6 miss reflects a **real but small marginal distortion** introduced by TT truncation (`FAILURE_ANALYSIS.md` §2). It is not a failure to learn dependence.

**So applying the stop branch literally would draw a conclusion the evidence does not support.** I have not resolved this myself; it needs your decision (§6). What the evidence does support:

1. **Dependence learning is real but limited.** On real data, the repaired MPS learns the one real dependency (age–BMI) about as well as a simple pair model: Δ ≈ −0.03 to −0.04, and DF-1 PASS. **It does not learn more,** and per Phase A there is nothing more to learn. On the smooth planted target it is too conservative: it recovers only 15% of the planted MI.
2. **Privacy is now at the holdout and copula level,** not beyond it. As the audit showed, distance-based privacy has no room for "safer than the copula" while staying faithful.
3. **The "beats both on the trade-off" study is not justified by these results,** whichever way the Gate B question is resolved:
   - the model's dependence capture equals a pair model's, so its expected utility is at best copula-like;
   - its privacy equals the copula's;
   - Gate A shows it under-fits smooth dependence.

   **I recommend against running Phases 5–6 as framed.**

## 5. Limitations

- **3 overlapping B1 splits;** this is development-stage screening. **Seeds do not replicate the model** (§1).
- **Gate A tests the estimator on the 16-level grid** (the planted targets are defined there), not the repaired representation.
- **Undefined criteria:** G3 and B2 are UNDEFINED for a closed-form estimator. Analogs were proposed but not used.
- **Privacy metrics are distance-based heuristics** (DCR, NNDR, distance-based MIA). No shadow-model attack was run, and they offer no differential-privacy guarantee.
- **Jittered age and BMI values are synthetic approximations.** Smoking is not modelled; adding it as a 6-level site is the next experiment if this line continues.
- **Classical simulation:** no quantum-advantage claim.

## 6. Decisions needed from you

1. **How should Gate B's G6 failure be treated?** Options:
   - accept FAIL, and stop under the §10 branch;
   - **or** preregister a separate follow-up that fixes the marginal distortion, for example by marginal recalibration after truncation (an IPF step on the Born tensor), and re-gates with **new** seeds.

   **The current results stay FAIL either way.**
2. **Should the G3/B2 analogs** (λ < 1 and beating the independent product by ≥ 0.01) **be accepted for closed-form estimators?** They do not change any verdict here: A and B fail on other criteria.
3. **The long-term objective's framing:** the copula already sits at the holdout privacy reference, so "lower disclosure risk than the copula" cannot be shown with these metrics without losing fidelity.
