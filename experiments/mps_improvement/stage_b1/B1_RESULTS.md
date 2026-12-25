# Stage B1 Results: MPS-QCBM Generator Learning and Representation

**Date:** 2026-10-25

**Design:** development-stage screening on three overlapping training splits (42, 102 and 256). The splits share about 80% of their rows, so this is **not independent replication**. Each split uses three generator seeds (11, 22 and 33). The gate is the one prespecified in `PLAN.md` §7, and it was not changed.

**Scope:** generator only. No downstream classifier, no SMOTE comparison, and no test-split rows were used. Assess rows were scored only after training and never used for training, stopping or selection.

## 1. Answer

**No candidate passed the promotion gate.**

- The prespecified gate candidate is **C_D16**: R1 + R3, floored loss, grid encoding, D = 16. It was chosen on stop rows: the three bond dimensions were within 0.005 nats, so the rule picked the smallest D.
- **Failure 1 (G4):** its held-out NLL is not better than the independent-feature baseline by the required 0.01 nats on every split. Seed-mean Δ is −0.003, −0.001 and +0.006 nats per row.
- **Failure 2 (G3):** 8 of its 9 runs do not improve on their own initialisation by 0.01 nats.
- **Failure 3 (G5):** only 3 of 9 runs have Δ < 0.
- **The fixes did work:** they removed the baseline's failure modes.
  - The baseline is 0.09–0.16 nats *worse* than the marginals.
  - Every combined arm is within ±0.01 of them.
  - The combined models are also the first MPS runs to learn part of the age~BMI dependence.
- **But the gain does not reach held-out data.** On stop rows the combined arms look 0.012–0.015 nats better than the marginals. On untouched assess rows they are 0.000–0.004 nats *worse*. That gap is the optimism created by choosing the stopping epoch on 678 rows.
- **No arm, including the exploratory ones, reaches −0.01 on even one split.**

**Recommendation:**
- A downstream MPS-vs-SMOTE study is **not justified** by this evidence.
- The most informative next step is a cheap generator-only **planted-dependence recovery test** (§8). It would show whether the MPS training procedure can recover a known ~0.04-nat age~BMI dependence from 4,750 rows. That separates "the method cannot learn it" from "the data is too small or noisy for anything to learn it".

## 2. Status of each claim

| Category | Result |
|---|---|
| **Completed and numerically valid** | **All 108 runs**: 9 baseline (step 2) plus 99 candidate runs. Loss, gradients, cores and probabilities are all finite, and \|Σp − 1\| ≤ 1e-9 in float64. 0 failed jobs. |
| **Learned a nontrivial distribution** | 102 of 108 runs (held-out NLL more than 0.01 below uniform). The exceptions are 3 R2 runs, whose held-out NLL is *worse* than uniform, and 3 R4 runs (seed 33), which never left the uniform plateau. |
| **Improved on the independent-feature baseline** | **Not on any split mean.** As isolated runs, 1–2 of 9 per combined arm reach Δ < −0.01 (C_D16: 1, C_D32: 2, C_D64: 1, and 1 in each exploratory arm). None is reproducible across seeds or splits. |
| **Passed the proposed promotion gate** | **None.** The C_D16 gate failed G3, G4 and G5. |
| **Pending or inconclusive** | The downstream study, which was not authorised and is not recommended. The exploratory arms (§6) are descriptive only. The B1 ledger entry is proposed in §9, not written. |

## 3. Baseline (R0) reproduced

Details are in `PLAN.md` §11 and `baseline_20261025/`.

- Phase A replays are bit-identical: D32 8.705479881, D64 8.477457452, marginals 8.472038390.
- R0, run through the unified trainer in `individual_20261025/`, reproduces the step 2 baseline exactly. The per-split Δ is +0.0913 / +0.1580 / +0.1478 in both.
- In the first 50 epochs, R3's training trajectory is identical to R0's. Only the stopping rule differs.

## 4. Individual arms (D32; one factor changed from R0)

### 4.1 Held-out results

Δ = assess NLL − independent-feature assess NLL (same fit rows, same encoding), in nats per row; lower is better.
- **Split columns:** the seed-mean Δ. The interval is a paired row-bootstrap 95% CI over the 1,358 assess rows (2,000 resamples), conditional on the fitted models.
- **Seed SD:** the mean of the three per-split seed SDs.

| Arm | Change | Split 42 | Split 102 | Split 256 | Seed SD | Selected epoch (median) |
|---|---|---|---|---|---|---|
| R0 | none (baseline) | +0.091 [+0.080, +0.103] | +0.158 [+0.145, +0.171] | +0.148 [+0.136, +0.160] | 0.20 | 50 |
| R1 | product initialisation | +0.051 [+0.020, +0.081] | +0.087 [+0.053, +0.120] | +0.099 [+0.063, +0.134] | 0.017 | 50 |
| R2 | exact normalised NLL | +2.221 | +2.536 | +1.738 | 0.78 | 50 |
| R3 | early stopping on stop rows | +0.006 [−0.001, +0.013] | +0.005 [−0.001, +0.012] | +0.012 [+0.004, +0.021] | 0.007 | 87 |
| R4 | lossless HbA1c and glucose | +0.486 | +0.492 | +0.504 | 0.84 | 50 |

Per-seed values for every arm, split and seed are in `analysis_final_20261025/b1_results_table.csv`.

### 4.2 What each arm shows

**R1: product initialisation (verified, but overfits within 50 epochs).**
- **Initial distribution:**
  - At σ = 0 the initial distribution is exactly the marginal product (test, 1e-12).
  - With σ = 1e-2 padding noise, the initial assess NLL is within 6.9e-4 of the marginals. The initial stop NLL is within **1.14e-3**, slightly outside the 1e-3 tolerance set in `PLAN.md` R1. That is reported here, not rounded away.
  - Z = 1, and 99.4% of first-step gradient entries exceed Adam's ε, compared with 0.02–4% for R0.
- **Failure mode:**
  - Adam's first step moves the model away from the product start (train NLL rises at epoch 1).
  - Train NLL then falls 0.15 nats below the start while assess NLL gets 0.05–0.10 worse.
  - The floor-induced stall is gone, and what remains is overfitting.

**R2: exact NLL (correct, but unstable with this initialisation and lr).**
- **Correctness:**
  - The loss equals the dense unfloored NLL to 1e-12.
  - Gradients match finite differences to < 1e-6.
  - The loss stays finite and scale-invariant at Z ≈ 1e-15.
- **Failure mode:**
  - Removing the floor also removes the floor's uniform starting point. Training therefore starts from the spiky random `0.1·randn` distribution (train NLL 13–15).
  - With lr 0.01 on cores of scale 0.1, the trajectory oscillates; for example, train NLL goes 11.48 → 12.41 → 10.21 → 11.87.
  - The models learn large spurious dependence: age~glucose MI 0.19, against 0.016 empirically.
- This is **optimisation instability at the fixed lr, not numerical instability**. Every loss, gradient and probability is finite.
- R2 alone also costs 28 s per run, against 206 s for R0.

**R3: early stopping (the most effective single change).**
- It removes the seed-33 truncation: Δ on split 42 goes from +0.237 to +0.004.
- Runs stop on patience after 168–210 epochs, and the selected epochs are 68–110.
- Δ is still slightly positive. R3 alone learns no dependence (age~BMI MI 0.0001).

**R4: lossless HbA1c and glucose (encoding correct, but seed 33 is stuck).**
- **Encoding:**
  - Round trip is exact: the maximum reconstruction error for HbA1c and glucose is 0 on every partition.
  - Every synthetic value is an observed value.
  - Masked states get zero mass and are never sampled.
  - The push-forward of R4 levels onto the grid equals the grid encoding exactly.
  - The state space is unchanged (2¹⁶), with 43,264 valid states.
- **Seeds 11 and 22:** they learn, and on the common grid they are on par with or better than R0. Split-42 grid NLL is 8.572 against 8.601.
- **Seed 33 never leaves the uniform plateau** (Z ≈ 1e-13 below the floor, drift 1.3%). That stall dominates the seed mean.

### 4.3 Prespecified retention rule (`PLAN.md` §4, stop rows only)

| Arm | Stop NLL vs R0 by split (42 / 102 / 256) | Rule 2 (never worse by > 0.01) | Rule 3 | **Retained** |
|---|---|---|---|---|
| R1 | −0.030 / −0.071 / −0.092 | yes | improves on 3 of 3 | **yes** |
| R2 | +2.10 / +2.34 / +1.57 | no | (defect fix) | **no** |
| R3 | −0.084 / −0.161 / −0.147 | yes | improves on 3 of 3 | **yes** |
| R4 (on the pushed-forward grid) | +0.41 / +0.32 / +0.35 | no | (defect fix) | **no** |

**Combined candidate:** C = R1 + R3, with the floored loss and the grid encoding.

**Leave-one-out ablations:** C − R1 is exactly the R3 arm, and C − R3 is exactly the R1 arm, with identical configurations. They were not rerun. **Interaction:** R1 and R3 help each other strongly. Each alone is +0.005 to +0.099 on assess, while together they are −0.003 to +0.006.

## 5. Combined candidate and the promotion gate

### 5.1 Per split (seed-mean Δ on assess rows, row-bootstrap 95% CI)

| Arm | Split 42 | Split 102 | Split 256 | Mean of split means (SD) | Stop Δ (mean) | Runs with Δ < 0 |
|---|---|---|---|---|---|---|
| **C_D16** (gate candidate) | −0.0032 [−0.021, +0.016] | −0.0007 [−0.007, +0.006] | +0.0064 [−0.001, +0.015] | +0.0008 (0.0050) | −0.0134 | 3 of 9 |
| C_D32 | −0.0093 [−0.026, +0.007] | +0.0041 [+0.001, +0.008] | +0.0060 [−0.007, +0.018] | +0.0003 (0.0083) | −0.0148 | 4 of 9 |
| C_D64 | −0.0045 [−0.021, +0.014] | +0.0104 [+0.005, +0.017] | +0.0057 [−0.012, +0.023] | +0.0039 (0.0076) | −0.0116 | 3 of 9 |

**Reference models** (assess rows, fitted on the same fit rows):

| Reference | Split 42 | Split 102 | Split 256 |
|---|---|---|---|
| Marginals + age~BMI pair | −0.044 | −0.033 | −0.050 |
| Chow–Liu tree | −0.008 | +0.001 | −0.009 |

The across-split t-intervals have df = 2. They are in `across_split_summary.csv` and are uninformative given the overlap between splits; for example, C_D16 gives [−0.012, +0.013].

### 5.2 Choosing the gate candidate (stop rows only)

- Mean stop NLL: C_D16 8.5614, C_D32 8.5600, C_D64 8.5633.
- All three are within 0.005 of the best, so the rule picks the smallest D: **C_D16**.
- C_D32 and C_D64 would also have failed G4: neither has a split at or below −0.01.

### 5.3 C_D16 per run

| Split | Seed | Selected epoch | Relative drift | Initial assess NLL | Assess NLL | Δ | G3 |
|---|---|---|---|---|---|---|---|
| 42 | 11 | 31 | 1.04 | 8.5710 | 8.5638 | −0.0069 | ✗ |
| 42 | 22 | 29 | 1.00 | 8.5711 | 8.5575 | −0.0132 | ✓ |
| 42 | 33 | 43 | 1.29 | 8.5708 | 8.5813 | +0.0105 | ✗ |
| 102 | 11 | 13 | 0.56 | 8.5652 | 8.5690 | +0.0042 | ✗ |
| 102 | 22 | 32 | 1.04 | 8.5651 | 8.5559 | −0.0090 | ✗ |
| 102 | 33 | 7 | 0.36 | 8.5652 | 8.5676 | +0.0027 | ✗ |
| 256 | 11 | 10 | 0.46 | 8.5438 | 8.5478 | +0.0042 | ✗ |
| 256 | 22 | 33 | 1.10 | 8.5437 | 8.5531 | +0.0094 | ✗ |
| 256 | 33 | 10 | 0.48 | 8.5438 | 8.5492 | +0.0056 | ✗ |

### 5.4 Gate checks for C_D16 (`analysis_final_20261025/analysis.json`)

| # | Criterion | Result |
|---|---|---|
| G1 | Tests pass | **pass**: 65/65 (`logs/tests_final.log`) |
| G2 | Normalised and numerically clean | **pass**: all 9 runs |
| G3 | Learns beyond its own initialisation by 0.01 | **FAIL**: 1 of 9 runs |
| G4 | Seed-mean Δ ≤ −0.01 on every split | **FAIL**: −0.003 / −0.001 / +0.006 |
| G5 | Every run has Δ < 0 | **FAIL**: 3 of 9 |
| G6 | Synthetic quality no worse than the marginal control | **pass**: 9 of 9 runs |
| G7 | Encoding verified | **pass** |
| G8 | Cost documented | **pass**: 108 s per run on average, peak 1.55 GB |

**Decision: not promoted.** The gate was not adjusted.

## 6. Exploratory interaction arms (descriptive only, not eligible for the gate)

These arms were added after the retention decision and are outside `PLAN.md`. R2 and R4 had failed alone for reasons that R1 plausibly removes (the random start, and the seed-33 stall). These arms test whether either change helps *in combination*. They do not change the gate decision, and they must not be used to select a configuration after the fact.

| Arm (D32) | Split 42 | Split 102 | Split 256 | Mean | Grid assess NLL (42 / 102 / 256) |
|---|---|---|---|---|---|
| C_D32 (reference) | −0.0093 | +0.0041 | +0.0060 | +0.0003 | 8.5615 / 8.5690 / 8.5497 |
| C + R2 | −0.0044 | −0.0002 | +0.0024 | −0.0007 | 8.5664 / 8.5647 / 8.5460 |
| C + R4 | −0.0039 | +0.0118 | +0.0036 | +0.0038 | 8.5553 / 8.5637 / 8.5355 |
| C + R2 + R4 | −0.0085 | +0.0044 | +0.0035 | −0.0002 | 8.5531 / 8.5624 / 8.5357 |

The C+R2 and C+R2+R4 split means stay within 0.01 of the baseline, and no exploratory arm reaches −0.01 on any split.

**Combined with R1 and R3, both rejected changes become benign:**
- **R2** gives the same held-out NLL at about one tenth of the cost: 52 s per run against 566 s, and 1.1 GB against 2.8 GB.
- **R4** lowers the pushed-forward grid NLL by 0.005–0.014 relative to C_D32. A finer representation therefore does not hurt on the common scale.
- **R4 does not reveal hidden HbA1c or glucose dependence.** In its own encoding Δ is still ≈ 0. This settles Phase A open issue 1.

**Configuration for any follow-up:** if a follow-up generator study is run, C + R2 + R4 is the sensible configuration. It is exact, cheap and lossless, and on held-out NLL it is equivalent to C. This is a design suggestion, not a promotion.

## 7. Diagnostics

### 7.1 Why the combined arms stall at the baseline

**Dependence learned** (mean model MI over the 9 runs; the fit-row empirical MI is 0.070–0.078):

| | age~BMI | age~glucose |
|---|---|---|
| R0 | 0.0000 | 0.0040 |
| R3 | 0.0001 | 0.0023 |
| C_D16 | 0.016 | 0.0053 |
| C_D32 | 0.014 | 0.0064 |
| R1 (50 epochs) | 0.041 | 0.0122 |

- The combined arms learn part of the one real dependence, age~BMI.
- They also fit pairs that hurt held-out likelihood in the Phase A pair tests (age~glucose and HbA1c~age).
- Where early stopping lets age~BMI grow (split 42, MI ≈ 0.03), Δ reaches −0.018. Where it stops at epochs 0–8 (split 102), no dependence is learned and Δ ≈ 0.

**Selection optimism:**

| Arm | Stop Δ | Assess Δ | Gap |
|---|---|---|---|
| C_D16 | −0.013 | +0.001 | 0.014 |
| C_D32 | −0.015 | +0.000 | 0.015 |
| C_D64 | −0.012 | +0.004 | 0.016 |

- The stopping epoch is chosen as the minimum over about 100+ noisy evaluations on 678 rows. The 0.014–0.016 gap between stop Δ and assess Δ is about the size of the effect the gate asks for.
- **This is the key reason a fixed held-out assess set was needed.** A gate on stop rows would have passed falsely, at least on split 42.

**Capacity is not the limit:** D16, D32 and D64 are indistinguishable (stop NLL within 0.0033).

### 7.2 Synthetic quality (3,393 samples per run, against the fit-row marginal control in the same encoding)

| Metric | Result |
|---|---|
| G6 | Passes for all 27 C runs except one C_D64 run |
| Exact copies of fit rows | 0 in every run of every arm |
| Median standardised NN distance (C arms) | 0.195, equal to the control |
| Mean \|Δcorr\| against assess rows (C arms) | 0.033, against 0.040 for the control and 0.042 for R0. This is the one metric where C beats the control. |
| Unique-cell fraction | 0.66, against 0.67 for the control |
| Sampling consistency | Sample-vs-model TV equals the TV of an independent draw from the same model in every arm (for example 0.5081 vs 0.5089) |
| Decoded values | All within the fit-row range. Under R4, every HbA1c and glucose value is an observed value. |

**G6 failures in non-candidate arms:**
- R0: 7 of 9 runs. The HbA1c TV is too large, mainly seed 33, as in Phase A.
- R2: 9 of 9 runs.
- R4: 4 of 9 runs.

### 7.3 Cost (one process per run, 1 thread)

| Arm | Mean wall time per run | Peak RSS |
|---|---|---|
| R0, R1, R4 (dense, 50 epochs) | 206–233 s | 2.9 GB |
| R2 | 28 s | 1.1 GB |
| R3 | 763 s (up to 874 s) | 2.9 GB |
| C_D16 | 108 s | 1.6 GB |
| C_D32 | 566 s | 2.8 GB |
| C_D64 | 1,062 s (up to 1,349 s) | 6.6 GB |
| C + R2 (+R4) | 52–58 s | 1.1 GB |

**Total wall time** was about 3.6 h:
- baseline: 13 min;
- individual arms: 55 min (4 workers);
- combined and exploratory arms: 52 min (4 workers);
- C_D64: 84 min (2 workers, because of memory).

**Deviation from the `PLAN.md` §9 estimate:** the combined step took 136 min, not ≤ 45 min. The retention rule kept the dense floored loss rather than R2, so C_D64 became a dense D64 job. Memory was checked first (6.3 GB measured per process), and the step was run with 2 workers.

## 8. Recommendation for the next stage

1. **Do not start the downstream MPS-vs-SMOTE study.**
   - The screening gate failed, and no arm reaches −0.01 on any split mean.
   - Phase A §4.9 also bounds the available F1 headroom at about 0.002.
   - The evidence does not justify the cost of B2.
2. **The most informative next diagnostic is planted-dependence recovery.** It is generator-only and takes about 15 min with the exact loss.
   - Sample synthetic "minority" sets of 4,750 / 678 / 1,358 rows from a *known* distribution: the fit-row marginals plus the age~BMI pair model. This planted dependence is worth about 0.04 nats.
   - Run C + R2 + R4 and the same gate rule on them.
   - **If the MPS cannot recover a known 0.04-nat dependence at this sample size**, the procedure is the bottleneck: noisy early stopping on 678 rows and an unregularised Adam at lr 0.01. The next generator work would then be a *prespecified* stabilisation, for example cross-fitted stopping epochs, a smaller lr, or L2 regularisation toward the product start.
   - **If it can**, then the real data simply contains too little exploitable dependence (≈ 0.03–0.05 nats) for any 4-feature MPS to beat the marginals reliably. The MPS-vs-SMOTE question would then be settled negatively without a downstream run.
3. **Keep the evaluation design for any follow-up:**
   - a fixed assess partition for the gate, separate from the stopping rows, because selection optimism here was as large as the effect;
   - the 0.01-nat margin;
   - the split-level unit of analysis.
4. **Scope decisions remain yours:**
   - adding gender, hypertension and heart disease;
   - accepting the proposed ledger entries.

## 9. Proposed ledger entries (not written to `reconciliation/conflict_ledger.csv`)

These follow the Phase A proposals L27–L29, which are still unaccepted:
- **L30:** under a prespecified held-out screen on 3 overlapping splits, no MPS-QCBM variant (R1–R4, combinations, D16–D64) beat the independent-feature baseline by 0.01 nats on any split mean. The best arms are within ±0.01.
- **L31:** the floored loss's uniform plateau (R0 seed 33, R4 seed 33) and the fixed 50-epoch truncation account for the baseline's 0.09–0.16-nat deficit. Product initialisation plus validation stopping removes it.
- **L32:** choosing the stopping epoch on 678 rows creates about 0.014 nats of optimism, which is comparable to the gate margin.

## 10. Integrity and protection

- **Data access:**
  - The test split was never used for modelling. It is read in one unit test only, to prove that it shares no rows with the partitions.
  - Assess rows were never passed to the trainer, which has no `assess` argument (tested).
  - Stop rows were used only for stopping, retention and the gate-candidate choice.
- **No downstream classifier or SMOTE code was imported or run in B1.**
- **Preservation:** the frozen protocol, Phase A artifacts, corrected B/C results and historical outputs were not modified.
  - `mps_qcbm.py` is unchanged; its hash is in each `config.json`.
  - Every output directory was new; every runner refuses a non-empty directory.
  - Nothing was committed or deleted. The only removals were my own smoke-test directories in the session scratchpad.
- **Bugs found and fixed before the real runs, both caught by integrity checks:**
  1. The masked floored loss produced 0·log 0 = NaN in the R4 smoke test. The sampling normalisation check stopped the run; the loss is now evaluated over valid states only, with a regression test.
  2. The clip counter included float round-off at the fitted maximum (`PLAN.md` §11.4).
- **Tests:** 65/65 pass (`logs/tests_final.log`):
  - 30 existing;
  - 13 in `tests/test_stage_b1_baseline.py`;
  - 22 in `tests/test_stage_b1_candidates.py`.

## 11. Artifacts (`experiments/mps_improvement/stage_b1/`)

| Path | Contents |
|---|---|
| `PLAN.md` | Prespecified design, gate, and the step 2 baseline (§11) |
| `b1_common.py`, `b1_encoding.py`, `mps_b1.py` | Partitions and references; grid and R4 encodings; R1–R4 and the trainer |
| `run_b1_baseline.py`, `run_b1_candidates.py`, `analyze_b1.py` | Step 2 runner; candidate runner (`--arm NAME:field=value`); analysis, retention and gate |
| `baseline_20261025/` | Step 2 baseline: provenance, partitions, encoding, references, curves, quality, hashes |
| `individual_20261025/` | R0–R4 |
| `combined_20261025/` | C_D16, C_D32 and the X_ exploratory arms |
| `combined_D64_20261025/` | C_D64 |
| Inside each run directory | `config.json` (manifest: configs, source hashes, versions, dataset hash); `runs.csv`; `learning_curves.csv` (train and stop NLL, log Z, gradient and step norms for every epoch); `feature_fidelity.csv`; `dependency_preservation.csv`; `synthetic_quality.csv`; `encoding_diagnostics.csv`; `runs/<arm>/s<split>_g<seed>/` (per-row log-likelihoods, selected cores); `output_sha256.json` |
| `analysis_individual_20261025/` | Retention decision, computed before the combined runs |
| `analysis_final_20261025/` | **`b1_results_table.csv`** (machine-readable, one row per run with all G-checks), `per_split_summary.csv`, `across_split_summary.csv`, `analysis.json` (retention and gate) |
| `logs/` | Run logs, test logs, analysis logs |

**Reproduce the analysis:**
```
/opt/miniconda3/bin/python -I experiments/mps_improvement/stage_b1/analyze_b1.py \
  --runs experiments/mps_improvement/stage_b1/{individual,combined,combined_D64}_20261025 \
  --tests-log experiments/mps_improvement/stage_b1/logs/tests_final.log \
  --output <new dir> --gate-pool C_D16 C_D32 C_D64
```
