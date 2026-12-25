# Failure Analysis: Gates A and B

**Date:** 2026-10-26

## 1. Gate A FAIL: under-recovery of a smooth planted dependency

**Facts** (`gate_A_20261026/runs.csv`):
- Cross-fitting chose **shrink λ = 0.5** and ranks (1, 1, 2–4) on every copula-target dataset.
- The model's exact age~BMI MI is **0.005–0.006**, against the planted 0.040.
- KL to the target falls from 0.046 (independent) to 0.028–0.029. The proposed B2 analog is met.
- **Held-out gain is +0.012 to +0.018** (C2 9 of 9), against an oracle of 0.040–0.049 and the saturated pair model's 0.015–0.019.
- **The controls stay at MI ≤ 0.0001.**

**Mechanism:** with 4,750 rows over 65,536 grid cells, the selection prefers strong shrinkage plus low rank. λ = 0.5 alone halves the dependency, and the rank-2–4 truncation of √P removes most of the rest.

The estimator is therefore **safe** (no spurious structure) but **conservative**. Its held-out gain equals the saturated pair model's, so this is close to the finite-sample limit of *nonparametric* estimation at this n. Recovering more would need a parametric or smooth prior (for example a kernel-smoothed age×BMI table) rather than more rank.

**Status:**
- **Not a defect:** all numerical checks A1–A4 pass.
- **A genuine FAIL of C1 and of the 0.020 mean-gain bar.**

## 2. Gate B FAIL (G6): marginal distortion from TT truncation

**Facts:**
- G6 fails in 3 of 9 runs, each on one feature: s42 g11 glucose, s42 g33 age, s102 g11 age. The overshoot over "control TV + 0.02" is 0.0008–0.0026.
- Every other G6 component passes in all runs: correlation error is **better** than the marginal control's, exact copies are 0, and decodes are valid.

**Descriptive check, computed after the gate verdict (it changes nothing):**
- **The model's exact (sample-free) age and BMI marginals are 0.011–0.021 TV further from the assess rows** than the fit-row empirical marginals. For example, BMI on split 256: 0.056 against 0.036. HbA1c and glucose are unaffected (within 0.004).
- Simulating 200 sample pairs of 3,393 draws gives P(model TV > control TV + 0.02) of **0.23–0.45 for age and BMI**, and 0.015–0.075 for HbA1c and glucose.
- So **three failures in 9 runs is the expected outcome of a small, real bias plus sampling noise. It is not pure noise.**

**Mechanism:** truncated TT-SVD approximates √P_s in Frobenius norm with no marginal constraint. Compressing the noisy age×BMI block to rank 2–4 moves probability mass between age and BMI levels.

**Candidate remedy, a new experiment needing its own preregistration and new seeds:** recalibrate the Born model's site marginals after truncation (for example an IPF step on the dense Born tensor, then re-compression), and re-gate.

## 3. What did not fail

**Gate B's dependence criteria pass clearly:**
- G4: −0.039 / −0.032 / −0.037, against −0.01 required.
- G5: 9 of 9 runs below 0.

**Gate C (DF-1) passes on every split and seed. Privacy moved to the holdout level** (`RESULTS.md` §3).

The failures concern **fidelity of the marginals** (B) and **completeness of the dependence on a smooth synthetic target** (A). They are not about learning the real held-out dependence.
