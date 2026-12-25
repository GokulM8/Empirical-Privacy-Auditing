# Implementation Report: Repaired Representation and TT-SVD MPS Born Machine

**Date:** 2026-10-26

**Code:** all new, in `experiments/mps_improvement/tt_svd/`. No existing implementation file was edited; the canonical estimator (`mps_qcbm.train_mps`) and every gate's code are unchanged.

**What the model is:** a classical tensor-network ("MPS Born machine") model. It is not a circuit and runs on no qubits.

## 1. Representation (`representation.py`)

| Feature | Encoding (fitted on training diabetics only, persisted to JSON) | Decoding |
|---|---|---|
| HbA1c | Lossless value index over the 13 observed training values. **An unseen value raises `ValueError`.** | Exact observed value |
| Glucose | The same (13 values) | Exact |
| Age | Training quantile bins (16 requested). Duplicate edges are merged, giving **15 bins** on the B1 splits. | Uniform jitter between the bin edges. **The values are synthetic approximations, not observed ages.** |
| BMI | 15 quantile bins over non-27.32 values **plus a dedicated 27.32 bin** (17.7–18.3% of training diabetics; an apparent imputation fill-in, interpretation **UNVERIFIED**) | 27.32 decodes exactly. Other bins use uniform jitter; **a jittered value that would round to 27.32 is redrawn.** |

- **Missing values:** raise `ValueError`.
- **Out-of-range values:** assigned to the nearest end bin and **counted** (`encode_with_counts`). On the B1 assess rows: 2 BMI values (split 42) and 1 age value (split 256).
- **Whole training rows are never copied.**
- **Site orders:**
  - `new`: HbA1c → glucose → age → BMI (age and BMI adjacent);
  - `old`: HbA1c → age → glucose → BMI.
- **The old grid remains runnable** through `OldGrid`, a wrapper around `b1_encoding.GridEncoding`.
- **Fitted dimensions (new order):** (13, 13, 15, 16) = 40,560 cells.

**A defect found by the tests, fixed before any gate ran:** jitter in the BMI bin containing 27.32 produced about 0.05% of values that rounded to 27.32, re-encoding as the special bin. The decoder now redraws them.

## 2. Estimator (`ttsvd.py`, `cv_select.py`)

**Born construction:**
1. Smooth: P_s = (N + α)/(n + αS), or (1 − λ)·N/n + λ·P_ind, where P_ind is the add-0.5 independent baseline.
2. Take A = √P_s.
3. Run sequential truncated TT-SVD with **per-bond ranks**.
4. Set P = A_tt²/Z, with Z both enumerated densely and contracted through transfer matrices.
5. Sample exactly by enumeration.

**Guarantees:**
- P ≥ 0, and Σ P = 1 to float64 rounding (measured error ≤ 2.2e-16).
- Full rank reproduces P_s exactly.
- Rank 1 with λ = 1 is exactly the independent baseline.

**Limitations:**
- Truncated TT-SVD minimises the Frobenius error of √P_s, **not** the NLL, and **does not preserve marginals**. This is the cause of the G6 miss (`FAILURE_ANALYSIS.md` §2).
- Truncation can leave cells near zero; the model applies no probability floor.

**Selection:**
- K = 5 cross-fitting on the fit rows only; fold seed = generator seed.
- Grid: 11 smoothing settings × per-bond ranks {1, 2, 4, 8} (64 combinations), i.e. 704 configurations. For binary sites (L0), a global cap {1, 2, 4, 8}.
- Lowest mean fold NLL wins; ties go to fewer parameters.

**Measured cost** (Gate B):

| Level | Parameters | Fit per model | Selection (704 × 5 fits) |
|---|---|---|---|
| L3 | 88–150 | 3.5–6 ms | 15–23 s |
| L1 | 144 | — | 24–37 s |
| L0 (binary) | 424 | — | 4–5 s |

Sampling 3,393 rows takes ≤ 0.011 s; peak RSS is 0.42 GB.

**Selected configurations (Gate B):**

| Level | Selected |
|---|---|
| L3 | `add α = 0.01`, ranks (1, 1, 4) on 7 of 9 runs and (1, 1, 2) on 2 of 9: HbA1c ⊗ glucose ⊗ a low-rank age–BMI block |
| L2 | add 0.01, ranks (1, 2, 2) |
| L1 | shrink 0.5, ranks (1, 2, 2) |
| L0 | shrink 0.1, global cap 4 |

- Discarded singular-value mass at L3 per bond: 0.60 / 0.11 / 0.005.
- Relative reconstruction error against P_s: 0.80. **The truncation acts as the regulariser**; the smoothed histogram itself is very sparse (4,750 rows over 40,560 cells).

**Direct comparator** (TT-SVD of P_s at L3's selected configuration, descriptive):
- **0 negative cells in all 9 runs,** so the clipping step is never triggered (TV effect 0).
- Held-out NLL is 0.000–0.005 nats lower than the Born construction's at the same configuration. Neither was re-selected for this comparison.

## 3. Tests

**`tests/test_tt_svd.py`: 16 tests, all passing:**
- value-index round trip and unseen and missing values;
- training-fitted bins and decoding within each bin;
- the BMI special bin;
- out-of-range counting;
- site orders, dimensions and seeded determinism;
- no unsupported discrete values and no whole-row copies;
- the old-grid adapter equals `GridEncoding`;
- Born normalisation and nonnegativity, and full rank = P_s;
- rank-1 product exactness;
- exact enumeration, marginals and truncation monotonicity;
- rare and empty cells;
- sampling reproducibility and frequencies;
- degenerate singular values;
- direct-comparator negativity accounting;
- no held-out arguments, fold partition, and a refitted selection.

**Full suite before the gates:** 154 passed (`logs/tests_before_gates.txt`).
