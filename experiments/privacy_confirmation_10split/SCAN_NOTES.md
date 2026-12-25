# Scan Notes: 10-Split Privacy Confirmation (Phase 0)

**Date:** 2026-10-26

**Repository state:** HEAD `f5cee21`. The same earlier-gate modifications as before; nothing else is changed.

No metric was computed on any split except original split 42, which was used for the reproduction check below.

## 1. Split seeds

| study | split seeds | generator seeds |
|---|---|---|
| tt_svd Gate C / privacy_confirmation_shap (design B1) | 42, 102, 256 | 11, 22, 33 |
| corrected Experiment C (`privacy_fidelity_tstr/pft.py:SPLITS`) | 42, 102, 256, 512, 1023, 2024, 3141, 4096, 5555, 7777 | 11, 22, 33 |

- The 3 original splits are a subset of the 10.
- Each split seed is the `random_state` of a stratified 80/20 `train_test_split` of the de-duplicated dataset (`experiment_B_mps_qcbm/prepare_data.load_raw_train_test`).
- The splits are separate random partitions of **one** dataset. Their training sets therefore overlap heavily, and they are not independent samples from a population. See the limitations.

## 2. Member / non-member construction (reproducible on any split seed)

The construction is `b1_common.load_partitions(split)`, used through `pcs.b1_context`:
1. Take the training diabetics of the split; the test split is loaded and immediately discarded.
2. Permute them with the fixed `default_rng(20261025)`.
3. Cut them into:
   - **fit** = first 70%;
   - **stop** = next 10%;
   - **assess** = last 20%.

Verified sizes on all 10 splits: fit 4,750 / stop 678 / assess 1,358.

| role | rows |
|---|---|
| Generator training (TT-SVD, copula, SMOTE anchors, representation and encoder fitting) | fit |
| **Model-based attack** members | 678 fit rows, `default_rng(20_000 + split)` |
| Model-based attack non-members | the 678 stop rows, never seen by any generator |
| **Distance-based MIA** members | 1,358 fit rows, `default_rng(10_000 + split)` |
| Distance-based MIA non-members | the 1,358 assess rows |
| **Holdout reference** "synthetic" set | the 1,358 assess rows (real patients outside both attack pools) |
| Synthetic n per generator | 1,358 |

The holdout reference cannot be scored by the distance MIA, because its rows *are* that attack's non-members.

## 3. Generators per split

- **repaired MPS:**
  - `cv_select.cross_fit_select(rep.encode(fit), rep.dims, seed)`: K = 5 cross-fitting on fit rows, 11 smoothing settings × 64 rank tuples = 704 configurations, the frozen tt_svd selection rule;
  - sampled with `sample(n, seed)` and decoded with `seed·1000 + 1`.
  - Selection is deterministic given the fold seed.
- **SMOTE:** `run_df1.arm_samples("smote")` (SMOTENC; fit-row minority anchors plus the split's training majority rows; the synthetic rows only).
- **Gaussian copula:** fit rows; sample seed `seed·1000 + 800`.
- **Independent marginal:** TT ranks (1, 1, 1), shrink λ = 1; decode seed `seed·1000 + 3`.
- **Canonical MPS (grid decode) and canonical MPS-jitter:** Stage B1 R0 saved cores (`stage_b1/individual_20261025/runs/R0/s{split}_g{seed}`).
  - **They exist only for splits 42, 102 and 256.** They do not exist for the 7 other splits (checked).
  - The PFT study's saved MPS-jitter sets for the 10 splits are **not reusable here**. Those generators were fitted on *all* training diabetics, including the stop and assess rows. Under this design the stop rows would then be members of the generator while being labelled non-members, which would invalidate the attack.
  - Training new canonical MPS models is outside the brief ("reusing its saved synthetic sets where they exist"). The canonical MPS comparators are therefore reported on the 3 original splits only, descriptively.

## 4. Reproduction check (original split 42, all 3 seeds, all 7 methods)

`pc10.run_split(42)` regenerates every set with the calls of `pcs.b1_synthetic_sets`. Compared with the saved per-run values in `privacy_confirmation_shap/per_run_privacy_{attack,distance}.csv`, 21 of 21 run × method rows matched.

| metric | max abs diff |
|---|---|
| model attack AUC | 5.6e-17 |
| attack TPR@1%FPR | 9.4e-17 |
| permuted AUC | 5.6e-17 |
| median DCR | 8.3e-17 |
| DCR p5, near-copy, exact-match, NNDR, distance MIA | ≤ 9.9e-17 |

**Result: PASS** (threshold 1e-9). Log: `logs/phase0_reproduction_split42.log`.

The selected configurations (add α = 0.01, ranks 1-1-4, 150 parameters, all seeds) equal `tt_svd/gate_C_20261026/selected_configs.json`. Runtime is about 100 s per split on one worker.
