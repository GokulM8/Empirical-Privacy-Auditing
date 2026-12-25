# Stage B1 Plan: MPS-QCBM Generator Learning and Representation

**Date:** 2026-10-25
**Status:**
- Steps 1–2 (plan and baseline reproduction; §11) are complete.
- Steps 3–9 were approved and run on 2026-10-25 under the gate exactly as written below.
- **Outcome: no candidate passed.** See `B1_RESULTS.md`.

**Scope:**
- This stage develops the generator only. It uses no downstream classifier, no SMOTE comparison and no test split.
- Its single question: can the MPS-QCBM learn a reproducible minority-class distribution with lower held-out NLL than the independent-feature baseline?

Everything below was fixed **before** any R1–R4 run. The gate in §7 must not be changed after results are seen.

---

## 1. Inputs inspected

| Source | Used for |
|---|---|
| `experiments/mps_improvement/BASELINE_DIAGNOSTIC_REPORT.md` and `phase_a_diagnostics_20261025/*` | Phase A findings 1–7, the partition seed, and the reference NLLs |
| `phase_a_diagnostics.py`, `phase_a_dependence.py`, `generator_status.py` | Replay logic, dependence references, and the status ladder (reused unchanged) |
| `experiments/experiment_B_mps_qcbm/mps_qcbm.py` | Baseline generator. `train_mps` is replayed bit for bit and is never edited. |
| `experiments/experiment_B_mps_qcbm/prepare_data.py`, `run_corrected_experiments.py` | Split loading, encoding, state ordering and the marginal-control seed rule |
| `experiments/task45_corrected_protocol/PROTOCOL.md` | Split seeds (42, 102, 256, … 7777) and generator seeds (11, 22, 33). **Read only; still frozen.** |
| `reconciliation/conflict_ledger.csv`, `CONFLICTS_AND_GAPS.md`, `STATISTICAL_AUDIT.md`, `RESULTS_MASTER_TABLE.csv` | The ledger holds L01–L26. **L27–L29 exist only as proposals in the Phase A report §8. They are not in the ledger and have not been accepted.** B1 does not write to the ledger. |
| `tests/test_generator_status.py` | 8 existing tests. All still pass. |

**Phase A facts that design decisions depend on, checked again before writing this plan:**
- The baseline loss in the code is the floored dense NLL `p = (ψ² + 1e-8) / Σ(ψ² + 1e-8)` over all 2¹⁶ states.
- Initialisation is `0.1·randn` under `torch.manual_seed(seed or 0)`.
- The qubit order is feature-major, MSB first (`_states`).
- `layers` is ignored.
- HbA1c and glucose have exactly the same 13 values in the minority training rows of splits 42, 102 and 256. All 13 appear in every B1 fit partition, and no assess value is unseen.

The numerical findings are re-measured in step 2 (§11), not copied.

## 2. Fixed design

### 2.1 Data and partitions

- **Features:** HbA1c, age, blood glucose and BMI are modelled by the MPS. `smoking_history` keeps its current treatment (an independent minority-train marginal draw) and is outside the NLL. No features are added.
- **Splits:** 42, 102 and 256. These are the first three seeds of the frozen protocol, as proposed in Phase A §7. Only each split's **training** partition is loaded. The test partition is discarded on receipt.
- **Inner partition per split:**
  - The minority training rows are permuted with `default_rng(20261025)`. This is the Phase A seed, and it is the same rule for every split.
  - They are then cut into **fit 70% / stop 10% / assess 20%**. For n = 6,786 that gives 4,750 / 678 / 1,358 rows.
  - `assess` is exactly the Phase A validation set for split 42 (tested).

| Partition | Used for | Never used for |
|---|---|---|
| fit | Fitting every generator, every reference model and every encoder | — |
| stop | Early stopping (R3), choosing which changes to combine, choosing the bond dimension of the gate candidate | The promotion gate |
| assess | The promotion gate and the reported held-out NLL | Any training, stopping or selection decision |

- **Encoder:** the baseline grid's MinMax scaler is fitted on **fit rows only**. This is a deliberate B1 deviation from the corrected pipeline, which fits on all minority-train rows, and it keeps held-out rows out of the encoder. Clipped entries are counted (§11).
- **Generator seeds:** 11, 22 and 33 on every split. Seed 42 is used only for the Phase A provenance replay.
- **Variation:** split variation and seed variation are kept separate. Seeds are never pooled as if they were splits.
- **Known limitation:** the training partitions of different splits overlap (~80% of rows are shared). So the three B1 splits are **not independent samples**, and the training rows of split 42 contain about 80% of the test rows of the other nine protocol splits. This is inherent to repeated random splitting, and it applies equally to the corrected C study. B1 never uses any split's own test rows. Design choices made here are still data-dependent with respect to rows that appear in other splits' test sets, and a future B2 protocol should state this.

### 2.2 Baseline (the reference every candidate changes)

Unmodified `train_mps`:
- D = 32, 1 layer, `0.1·randn` initialisation.
- Floored dense NLL with smoothing 1e-8.
- Adam with lr 0.01, full batch, 50 epochs, float32, 1 thread.
- 16-level uniform MinMax grid with 4 bits per feature.

### 2.3 Independent-feature baseline (the gate's comparator)

- The product of per-feature level marginals with add-0.5 smoothing, fitted on the **same fit rows** and scored on the **same stop and assess rows** as the MPS.
- It is recomputed in each candidate's own encoding: 16 levels for the grid, and 13 valid values for HbA1c and glucose under R4.

Also reported, but not gating:
- uniform;
- the six pair models;
- the Chow–Liu tree.

### 2.4 Primary metric

- **Mean held-out NLL in nats per row on the assess rows; lower is better.**
- The paired quantity is Δ(split, seed) = NLL_MPS − NLL_marginals on the same assess rows.

## 3. Candidates (one primary factor each)

Every candidate is the baseline with exactly one change. Learning rate, optimiser, bond dimension (32), seeds and partitions stay fixed. **lr is not tuned in B1.**

### R1: initialise at the independent-feature product

- **Construction:**
  1. For feature j, take the 16-vector of fit-row add-0.5 marginals m_j.
  2. Reshape √m_j to a 2×2×2×2 tensor in MSB-first bit order. TT-SVD factorises it *exactly* with ranks (2, 4, 2).
  3. Chain the four feature blocks with rank-1 bonds. The result is an MPS whose ψ² equals ∏_j m_j(level_j) exactly, with Z = 1.
  4. Embed it in the baseline rank profile `min(D, 2^min(i+1, 15−i))`. Every needed rank fits.
  5. Fill padded entries with N(0, σ²), σ = 1e-2, drawn from the generator seed. This avoids the zero-gradient saddle that exact zero padding creates.
  6. Rescale to Z = 1.
- **Unchanged:** floored dense loss, 50 epochs.
- **Checks:**
  - At σ = 0, the dense ψ² equals the marginal product to 1e-12, and Z = 1.
  - At σ = 1e-2, the initial fit/stop/assess NLL is within 1e-3 of the marginal product, and Z/floor ≫ 1.
  - Gradients are non-zero on the padded entries.
  - The parameters move.
- **Wording:** "exact" is claimed only for σ = 0. For σ > 0 the measured deviation is reported.
- **Known risk:** Adam's early steps have size ≈ lr regardless of gradient size. lr 0.01 can therefore push the model *away* from the product start. This is measured, not tuned away.

### R2: exact normalised NLL

- **Model:** p_θ(x) = ψ_θ(x)² / Z_θ, with Z_θ = Σ_x ψ_θ(x)² = ⟨1| ∏_i E_i |1⟩ and E_i = Σ_s A_i[s] ⊗ A_i[s].
- **Loss:** NLL(θ) = −(1/N) Σ_n log ψ_θ(x_n)² + log Z_θ.
  - It is evaluated on the fit rows directly. The dense 2¹⁶ enumeration is not used.
  - It runs in float64, with per-site rescaling of the row vectors and the Z environment so that log-scales accumulate without underflow.
- **What the baseline floor actually does:** it is the NLL of a mixture q = (1−w)·p_θ + w·Uniform, with w = Sε/(Z+Sε), and that weight depends on the parameters. When Z ≪ Sε the model *is* uniform (Phase A §4.1). R2 removes this mixture from training. No floor is used when evaluating validation rows either. The smallest per-row log p is reported, and a row with log p < −50 is flagged.
- **Unchanged:** `0.1·randn` initialisation, 50 epochs, Adam lr 0.01.
- **Checks (small float64 models):**
  - Loss equals the dense enumeration with smoothing 0 to 1e-10.
  - Autograd matches central finite differences to relative error < 1e-6.
  - Loss and gradients are finite at Z ≈ 1e-15. This is the D16 failure regime, and the loss is scale-invariant there.
  - Normalisation holds: Σ_x p_θ = 1 by enumeration.

### R3: validation-based stopping

- **Unchanged:** baseline initialisation and the floored loss.
- **Rule:**
  - Stop-row NLL is evaluated every epoch, *including epoch 0*, so that the initialisation can be selected.
  - Best = lowest stop NLL. Patience is reset only by an improvement greater than **1e-4 nats**.
  - **Patience 100 epochs**, **maximum 1,000 epochs**.
  - The best checkpoint is restored. The selected epoch and the full train and stop curves are saved.
- The assess rows are never seen during training.
- **Determinism:** two runs with the same configuration and seed (1 thread) must give identical curves and the same selected epoch.

### R4: lossless HbA1c and glucose representation

- **Encoding:** HbA1c and glucose each become a value index 0…12 over the 13 sorted fit-row values (4 bits). Age and BMI stay on the **existing** 16-level MinMax grid, as the brief requires.
- **State space:** unchanged at 2¹⁶ states and 16 qubit sites.
- **Unused codes:** codes 13–15 are invalid and are masked out of normalisation:
  - Training: probabilities are renormalised over the 13·16·13·16 = 43,264 valid states.
  - Sampling: draws come only from valid states.
- **Decoding:** code k maps to the k-th observed value, so every synthetic HbA1c or glucose value is a real observed value. A stop or assess value not seen in the fit rows would stop the run as an integrity failure. Step 2 found none.
- **Diagnostics:**
  - Reconstruction error, which is zero by construction (tested).
  - Information lost by the grid: H(raw) − H(grid level) on fit rows, reported in §11.
  - Which values the grid merges.
  - Decoded validity and range.
  - Agreement between sampled and model frequencies.
- **Unchanged:** baseline initialisation, floored dense loss (masked), 50 epochs.
- **Comparability:**
  - NLL in a finer encoding is not on the same scale as NLL in a coarser one.
  - R4 is therefore gated against marginals **in the R4 encoding**.
  - For comparison with grid-encoded candidates, the R4 model is also pushed forward exactly onto the baseline grid cells (each value maps to its grid level), and that coarse-grid NLL is reported.
- **Not in B1:** quantile bins or dequantisation for age and BMI (Phase A R4). The brief keeps their representation.

## 4. Combined candidate

**Retention rule:** decided on **stop rows only**, after R1–R4 finish. A change is retained if all three hold:

1. It is numerically valid (§7, G2).
2. On *every* split, its seed-mean stop NLL is no worse than the baseline's by more than 0.01 nats. R4 is judged on the pushed-forward grid NLL.
3. Either it improves the seed-mean stop NLL by ≥ 0.01 on at least 2 of the 3 splits, or it fixes a documented defect without loss. The defects in scope are R2 (floor-induced uniform mixture) and R4 (merged values, values that never occur).

**Interactions:**
- The combined candidate is run along with a **leave-one-out ablation** for each retained change: the combination minus that change.
- This tests whether each change still helps in the presence of the others.
- A full 2⁴ factorial is not run. That would be 16 configurations × 9 runs, and most of them would use the slow dense loss.

**Bond dimension:**
- The combined candidate is run at D ∈ {16, 32, 64}.
- **One** configuration goes to the gate: the D with the lowest seed-and-split mean stop NLL. If two are within 0.005 nats, the smaller D is chosen.
- All other configurations are reported on assess rows for description only.

## 5. Synthetic samples and diagnostics (every run)

- **Samples:**
  - 3,393 samples (Δ₅₀), drawn with `sample(model, n, seed=generator_seed)`.
  - A marginal control drawn from fit-row empirical marginals with the protocol seed rule (generator seed × 1,000 + 500), in the same encoding.
- **Metrics:**
  - Unique-cell fraction.
  - Fraction of samples in fit-occupied cells.
  - Exact raw copies of fit rows.
  - Median standardised nearest-neighbour distance to fit rows, and the fraction below 0.01 SD.
  - Per-feature TV against assess rows.
  - The existing `evaluate_generation.metrics` against assess rows: JS, Wasserstein, MMD and |Δcorr|.
  - The training-range check against fit rows.
- **Model diagnostics:**
  - Model per-feature marginals against fit and assess rows (TV).
  - Pairwise model MI against empirical MI on fit and assess rows.
  - Sample-vs-model TV.
  - Generator status from `generator_status.py`.
- **Training diagnostics:** per-epoch train and stop NLL, Z, floor ratio, gradient norm and max, fraction of gradient entries above Adam's ε, parameter step norm, finite flags, and probability-sum error.
- **Run cost:** wall time and peak RSS per run.

## 6. Statistics

- **Unit of analysis:** the split. Seeds are averaged within a split. The seed SD is reported separately.
- **Per split:**
  - Mean and SD over seeds of Δ.
  - A **paired row-level bootstrap 95% CI** for the seed-mean Δ: 2,000 resamples of assess rows, seed 20261025. This interval is conditional on the fitted models and quantifies assess-set sampling only.
- **Across splits:** mean and SD of the three split means, plus a t-interval with df = 2. That interval is uninformative, and it is labelled that way given the overlap noted in §2.1.
- **No significance test is used as a gate.**

## 7. Promotion gate (prespecified; not to be weakened)

A single gate candidate (§4) is proposed for a future downstream study only if **all** of the following hold:

| # | Criterion | Operational test |
|---|---|---|
| G1 | Implementation tests pass | All B1 tests and the existing suite pass |
| G2 | Normalised and numerically clean | Every run has finite loss, gradients, cores and probabilities, \|Σp − 1\| ≤ 1e-9 (float64) and Z finite and > 0 |
| G3 | Learns rather than staying at its initialisation | In every run: selected epoch ≥ 1, relative parameter drift ≥ 1%, and assess NLL ≤ the run's own initial assess NLL − 0.01 |
| G4 | Beats the independent-feature baseline on every split | For each of splits 42, 102 and 256: seed-mean Δ ≤ −0.01 nats, in the candidate's own encoding |
| G5 | Reproducible across seeds | Every one of the 9 (split, seed) runs has Δ < 0 |
| G6 | No unacceptable loss of synthetic quality | In every run, compared with the marginal control in the same encoding: per-feature TV ≤ control + 0.02; mean \|Δcorr\| ≤ control + 0.01; exact raw copies of fit rows ≤ control + 0.01 × n; zero invalid or out-of-range decoded values |
| G7 | Encoding and decoding verified | Round-trip tests pass; under R4, every synthetic HbA1c and glucose value is an observed value |
| G8 | Cost documented | Wall time and peak RSS recorded per run |

**Notes on the gate:**
- The 0.01-nat margin is the existing `generator_status` margin. For scale:
  - Phase A's age~BMI pair model beat the marginals by 0.049 on split 42.
  - The Chow–Liu tree beat them by 0.017.
  - So G4 is passable only if the MPS captures a real part of the dependence that exists.
- Chow–Liu is reported as a reference but does not gate.
- Passing the gate is screening only. It is not evidence of an advantage over SMOTE.
- **If no candidate passes:** say so, and recommend the most informative next diagnostic. No re-tuning against the assess rows.

## 8. Tests

**Step 2 (done):** `tests/test_stage_b1_baseline.py`, 12 tests:
- partitions are disjoint, complete and deterministic;
- assess = Phase A validation rows;
- **no test-split rows in any partition**. The test split is read in the test only to prove disjointness.
- the encoder is fitted on fit rows only;
- state ordering;
- the marginal baseline is normalised and equals the Phase A function;
- the tree reference reduces to the marginals;
- **the instrumented trainer is bit-identical to `train_mps`**;
- seed determinism;
- output-directory protection;
- bit/level round trip;
- the D32 floor ratio.

**Steps 3–7 (to add with the code):**
- product initialisation (exact at σ = 0, with Z = 1);
- normalisation by enumeration;
- the floor viewed as a mixture, and exact loss = dense loss when the floor is 0;
- analytical vs numerical gradients;
- finite loss and gradients at Z ≈ 1e-15;
- the R4 value-index round trip, with masked states never sampled;
- masked Z = dense sum over valid states;
- sampling consistency;
- the early-stopping rule on scripted curves: patience, min-Δ, and selecting epoch 0;
- best-checkpoint restoration;
- deterministic seeds;
- fit/stop/assess isolation in the trainer, because the assess rows are never passed to it;
- status classification.

## 9. Compute estimates

The figures below were measured on this machine (10 cores, 16 GB, 1 thread per worker).

| Loss | D16 | D32 | D64 |
|---|---|---|---|
| Dense floored (baseline, R1, R3, R4) | — | 2.4 s/epoch, 2.6 GB | 5.7 s/epoch, 5.9 GB |
| Exact R2, float64, 4,750 rows | 0.06 s/epoch, 0.4 GB | 0.30 s/epoch, 0.75 GB | 0.55 s/epoch, 1.5 GB |

The R2 timings were measured while 3 baseline workers were running.

| Step | Runs | Worst-case wall time (4 workers) |
|---|---|---|
| R1 (dense, 50 epochs) | 9 | ~10 min |
| R2 (exact, 50 epochs) | 9 | < 2 min |
| **R3 (dense, up to 1,000 epochs)** | 9 | **≤ 2.5 h** (≤ 40 min per run at full length). This is the only expensive arm. |
| R4 (dense masked, 50 epochs) | 9 | ~10 min |
| Combined at D16/D32/D64, plus ≤ 4 leave-one-out ablations at D32 (exact loss, ≤ 1,000 epochs) | ≤ 63 | ≤ 45 min |
| Analysis and bootstrap | — | < 5 min |

**Total:** about 3.5 h worst case, most likely about 1.5 h, because early stopping should end most runs well before 1,000 epochs. Peak memory with 4 dense D32 workers is about 11 GB. D64 dense is not planned.

**Option for the reviewer:** run R3 alone with a 1,000-epoch maximum as planned, or skip R3 alone with the dense loss and test R3 only on top of R2. The second option cuts about 2 h, but R3 would then not be isolated. The plan is the isolated version.

## 10. Deliverables and layout

```
experiments/mps_improvement/stage_b1/
  PLAN.md                      this file
  b1_common.py                 partitions, encoders, references, guards (done)
  run_b1_baseline.py           step 2 (done)
  baseline_20261025/           step 2 outputs (done; see §11)
  mps_b1.py                    R1-R4 as new, separately testable functions (mps_qcbm.py untouched)
  run_b1_candidates.py         steps 3-7, one new output directory per invocation
  analyze_b1.py                step 8: per-split/seed tables, bootstrap, gate, b1_results_table.csv
  B1_RESULTS.md                step 9
tests/test_stage_b1_baseline.py, tests/test_stage_b1_candidates.py
```

**Protection rules:**
- Every run script refuses a non-empty output directory.
- Nothing outside `stage_b1/` and `tests/` is written.
- Nothing is committed or deleted.

---

## 11. Step 2 results: baseline reproduction

**Run details:**
- Command: `OMP_NUM_THREADS=1 python -I experiments/mps_improvement/stage_b1/run_b1_baseline.py --output experiments/mps_improvement/stage_b1/baseline_20261025 --workers 3`
- Wall time: 769 s.
- Log: `logs/baseline_20261025.log`.
- Hashes: `baseline_20261025/output_sha256.json`.
- Configuration, source hashes and library versions: `config.json`.
- `test_split_used: false` and `downstream_classifier_used: false` are recorded.

### 11.1 Provenance (Phase A reproduced exactly)

| Quantity | Phase A | Replay |
|---|---|---|
| D32, seed 42, validation NLL | 8.705479881022569 | 8.705479881022569 |
| D64, seed 42, validation NLL | 8.477457451715035 | 8.477457451715035 |
| Independent marginals (add-0.5) | 8.4720383902531 | 8.4720383902531 |
| Pair and Chow–Liu references | `dependence_heldout.csv` | max \|diff\| 1.8e-15 |
| Instrumented trainer vs `train_mps` | — | final probs **bit-identical** |

### 11.2 Baseline on the B1 partitions (D32, 50 epochs, fit = 4,750 rows)

Δ = assess NLL − marginal assess NLL, in nats per row; lower is better.

| Split | Seed | Escape epoch | Train NLL drop over last 10 epochs | Assess NLL | Marginals | **Δ** | Stop Δ |
|---|---|---|---|---|---|---|---|
| 42 | 11 | 4 | 0.084 | 8.6011 | 8.5707 | +0.030 | +0.012 |
| 42 | 22 | 6 | 0.019 | 8.5769 | 8.5707 | +0.006 | +0.011 |
| 42 | 33 | 35 | **0.849** | 8.8082 | 8.5707 | +0.237 | +0.215 |
| 102 | 11 | 4 | 0.032 | 8.5751 | 8.5649 | +0.010 | +0.022 |
| 102 | 22 | 6 | 0.021 | 8.5755 | 8.5649 | +0.011 | +0.010 |
| 102 | 33 | 32 | **0.560** | 9.0181 | 8.5649 | +0.453 | +0.446 |
| 256 | 11 | 4 | 0.037 | 8.5659 | 8.5437 | +0.022 | +0.016 |
| 256 | 22 | 6 | 0.024 | 8.5489 | 8.5437 | +0.005 | +0.007 |
| 256 | 33 | 28 | **0.259** | 8.9595 | 8.5437 | +0.416 | +0.414 |

Seed mean Δ (seed SD) by split:
- split 42: **+0.091** (0.127)
- split 102: **+0.158** (0.256)
- split 256: **+0.148** (0.232)

**Reading the table:**
- **Every one of the 9 runs is worse than the independent-feature baseline. No run reaches `beyond_marginals`. All 9 reach `learned_nontrivial`.** This reproduces Phase A findings 2 and 3 on three splits:
  - Seed 33 escapes the uniform plateau only at epochs 28–35 and is still falling steeply at epoch 50.
  - Seeds 11 and 22 end 0.005–0.03 nats above the marginals.
- The initial floor ratio Z/(S·ε) is < 1e-3 for every seed (`floor_ratio_init`), confirming Phase A finding 1 at D32.
- Numerics are clean in every run:
  - all losses and gradients finite;
  - \|Σp − 1\| ≤ 7.8e-8 (float32);
  - relative parameter drift 0.55–0.68.

### 11.3 The MPS learns no dependence

Mean over the 9 runs:

| Pair | Model MI | Fit-row empirical MI | Assess-row empirical MI |
|---|---|---|---|
| age~BMI | **0.0000** | 0.075 | 0.112 |
| age~glucose | 0.0040 | 0.016 | 0.052 |
| others | ≤ 0.002 | 0.007–0.014 | 0.030–0.051 |

Empirical MI on 1,358 assess rows is upward-biased by finite-sample noise, so it is not a target.

**Held-out dependence references.** Assess NLL minus the marginals, fitted on fit rows:

| Model | Split 42 | Split 102 | Split 256 |
|---|---|---|---|
| **Marginals + age~BMI pair** | **−0.044** | **−0.033** | **−0.050** |
| Chow–Liu tree (age~BMI, age~glucose, HbA1c~age) | −0.008 | **+0.001** | −0.009 |
| Every other single pair | +0.007 to +0.027 | +0.010 to +0.019 | +0.012 to +0.027 |

**This matters for review:**
- The gate's G4 margin (−0.01 on every split) is **met only by the age~BMI pair model**, and by nothing else among these references.
- The Chow–Liu tree itself would fail G4 on all three splits.
- **A candidate can pass only by learning the age~BMI dependence while adding almost nothing else.**
- The margin was fixed before these numbers were seen (it is the Phase A `generator_status` margin), and it is **not** changed here.

### 11.4 Encoding (baseline grid, encoder fitted on fit rows)

**HbA1c and glucose:**
- They have 13 values in fit rows on all three splits, and these occupy 10 of the 16 levels.
- The grid merges **HbA1c 5.7|5.8, 6.1|6.2 and 6.5|6.6**, and **glucose 126|130, 145|155 and 159|160**.
- About 0.32 nats of entropy is lost per feature (H(raw) 2.56 → H(level) 2.24).
- 69% of decoded HbA1c values and 76% of decoded glucose values are values that are never observed.
- The 6.5 and 126 thresholds each merge with a value on the same side of the threshold, so the diagnostic cut points stay separable.
- No stop or assess value is unseen in the fit rows, so R4 needs no unseen-value rule on these splits.

**Age and BMI:**
- RMSE/SD is 0.096–0.098 for age and 0.175–0.180 for BMI.
- They are unchanged in B1.

**Out-of-range entries:**
- There are 3 genuine entries in total: 2 BMI values in split 42's assess rows and 1 age value in split 256's assess rows.
- *Correction:* the `clipped_entries_*` columns in `partitions.csv` also count float round-off at the fitted maximum, where x = max transforms to 1 + 1 ulp. Those entries encode to level 15 either way, so levels and NLLs are unaffected.
- `encode_grid` now counts only entries more than 1e-9 outside [0, 1], with a new test. The step 2 outputs were not regenerated.

### 11.5 Synthetic quality (3,393 samples per run)

Compared with the fit-row marginal control:

| | Seeds 11 and 22 | Seed 33 | Marginal control |
|---|---|---|---|
| Unique-cell fraction | 0.656–0.679 | 0.693–0.712 | — |
| HbA1c level TV against assess rows | 0.044–0.083 | 0.19–0.28 | 0.019–0.052 |
| Exact raw copies of fit rows | 0 | 0 | — |
| Median standardised NN distance to fit rows | 0.18–0.21 | 0.18–0.21 | 0.18–0.21 |

- The seed-33 HbA1c TV would fail G6 (control + 0.02).
- The marginal control in the table is a fit-row resample control; seeds 11 and 22 sit close to it.

### 11.6 Two instrumentation fixes for steps 3–7

These are diagnostic only and do not affect any result above.

1. **`sample_vs_model_tv` (0.51–0.57) has no reference.** With 3,393 draws over 65,536 states, a large TV is expected even from the exact model. The candidate runner will report it next to the TV of an independent multinomial draw from the same model, as in Phase A §4.7.
2. **`peak_rss_gb` is the worker process's lifetime maximum.** Two D32 rows show 6.29 GB because they ran in the worker that had just run D64. Candidate runs will use one process per run (`max_tasks_per_child=1`).

### 11.7 Tests

- `tests/test_stage_b1_baseline.py` now has 13 tests: the 12 in §8 plus the clip-count test.
- Full repository suite: **43/43 pass** (14.5 s).

### 11.8 Decisions requested before steps 3–9

1. **Approve the gate as written (§7).** In particular, G4 requires −0.01 on every split. §11.3 shows only a model that captures age~BMI clears it. A plausible outcome is that no candidate passes. That is an acceptable result and would not be a reason to loosen the gate.
2. **R3 arm:** isolated R3 with the dense loss (up to about 2.5 h) as planned, or R3 tested only on top of R2 (saves about 2 h, but R3 is no longer isolated). See §9.
3. **Confirm the B1 deviations:**
   - fit/stop/assess cut at 70/10/20;
   - encoder fitted on fit rows only;
   - splits 42, 102 and 256 with the overlap caveat in §2.1;
   - lr fixed at 0.01, not tuned;
   - R4 changes HbA1c and glucose only.
