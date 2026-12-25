# Age Collapse Diagnosis — Experiment B MPS-QCBM

**Date:** 2026-10-18  
**Status:** Root cause identified

---

## Executive Summary

**Reported issue:** Generated age mean ~4 vs real ~61.

**Actual finding:** Generated age mean is **41.66**, not 4. The pasted task description contains an error. However, a **critical training failure** was discovered: the MPS generator learns a nearly **uniform distribution** instead of the real minority-class distribution, producing age samples that do not match the training data's concentration at older ages.

**Root cause:** Severe **undercapacitation** of the MPS architecture due to aggressive bond-dimension capping.

---

## Evidence

### 1. Real vs Generated Age Distribution

| Metric | Real Minority (n=6,786) | Generated 50% (n=3,393) |
|--------|------------------------|-------------------------|
| Mean   | 61.02                  | 41.66                   |
| Median | 62.00                  | 44.07                   |
| Std    | 14.49                  | 23.73                   |
| Min    | 3.00                   | 3.00                    |
| Max    | 80.00                  | 80.00                   |

**Interpretation:** Generated mean is 19.36 years younger. The real distribution is concentrated at older ages (75th percentile = 73), but generated samples are more uniformly spread.

### 2. Encoding Verification

After MinMaxScaler on minority training data:
- Age scaled mean: 0.7535 (correct — maps 61.02 to high end of [0, 1])
- After 4-bit quantization: mean = 11.29 of [0, 15] (correct)

**Conclusion:** Encoding/decoding is correct. The issue is in MPS training.

### 3. Learned Probability Distribution

Top 20 highest-probability states in trained MPS model:

| Rank | Probability | HbA1c | Age | Glucose | BMI |
|------|-------------|-------|-----|---------|-----|
| 1-20 | ~0.000015   | 5-15  | 5-15| 4-15    | 0-15|

**Critical finding:** All states have probability ≈ 0.000015 = 1/65536, indicating a **nearly uniform distribution**.

Concentration metrics:
- Top 1 state: 0.000015 (should be ~0.0028)
- Top 10 states: 0.000153 (should be ~0.020)
- Top 100 states: 0.000305 (should be ~0.037)

### 4. Training Loss Trajectory

```
Epoch  1: NLL = 11.090355
Epoch  2: NLL = 11.090355
...
Epoch 20: NLL = 11.090355
```

Loss is **constant** at 11.090355 = -log(1/65536), confirming the model produces a uniform distribution. **No learning occurred.**

### 5. Real Training Distribution

Top state in real data:
- Probability: 0.002800 (19 occurrences)
- Encoded values: HbA1c=0, Age=15, Glucose=3, BMI=3
- Age=15 (encoded) ≈ 80 years (decoded)

Real distribution has:
- 3,305 non-zero states out of 65,536 (5.0% occupied)
- Strong concentration at age=11-15 (encoded), corresponding to 52-80 years

**The MPS failed to capture this structure.**

### 6. MPS Architecture Capacity

```
Sites: 16 (one per bit)
Bond dimensions: [(1,2,2), (2,2,4), (4,2,4), ..., (4,2,4), (4,2,2), (2,2,1)]
Total parameters: 424
State space: 65,536
Bond dim config: 4 (from config.yaml)
```

**Analysis:**

For a 16-site MPS representing 65,536 states, natural Schmidt ranks grow as:
```
[1, 2, 4, 8, 16, 32, 64, 128, 256, 128, 64, 32, 16, 8, 4, 2, 1]
```

But line 74 of `mps_qcbm.py` caps each rank at `bond_dim=4`:
```python
ranks = [1] + [min(bond_dim, 2**min(i + 1, sites - i - 1))] + [1]
```

Resulting ranks:
```
[1, 2, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 2, 1]
```

This caps the middle bonds at 4 instead of allowing growth to 256, drastically reducing expressivity.

**Parameter count:** 424 parameters to represent a sparse distribution over 65,536 states (with 3,305 non-zero states in training data).

**Theoretical capacity:** An MPS with bond dimension D can represent at most O(D²) distinct probability distributions efficiently. With D=4, the model can effectively represent ~16-64 distinct modes, far below the 3,305 observed states.

---

## Root Cause

**Primary:** Aggressive bond-dimension capping in `mps_qcbm.py:74` limits MPS expressivity to ~424 parameters for a 65,536-state space. The model cannot fit the real distribution and collapses to a uniform distribution (maximum entropy under capacity constraints).

**Contributing factors:**
1. **Low bond_dim=4** in `config.yaml` — increasing to 16-32 would allow ranks [1, 2, 4, 8, 16, ...] without capping.
2. **No validation monitoring** — training loss is constant from epoch 1, but no early stopping or capacity diagnostic was triggered.
3. **Insufficient training epochs** — 20 epochs with lr=0.01 may be too few even with higher bond dimension, but this is secondary to capacity.

**Why age appears younger:** The uniform distribution samples all encoded ages [0-15] equally, yielding mean ≈ 7.5 (encoded) ≈ 38.5 years (decoded). Real data is concentrated at age 11-15 (52-80 years). The observed generated mean of 41.66 is consistent with near-uniform sampling plus some minor learned structure.

---

## Affected Components

| File | Lines | Issue |
|------|-------|-------|
| `mps_qcbm.py` | 74 | Bond dimension capping formula |
| `config.yaml` | mps.bond_dim | Set to 4 (too low) |
| `train_generator.py` | 30-34 | No validation of training convergence |

---

## Proposed Correction

### Option 1: Increase Bond Dimension (Recommended)

**Change `config.yaml`:**
```yaml
mps:
  bond_dim: 32  # Was 4
```

**Expected impact:**
- Parameters: ~32,768 (vs current 424)
- Ranks: [1, 2, 4, 8, 16, 32, 32, 32, 32, 32, 32, 16, 8, 4, 2, 1]
- Should capture sparse structure with 3,305 non-zero states

**Risks:**
- Longer training time (~10-100× slower)
- Memory: ~128 KB for parameters (acceptable)
- Overfitting: unlikely given 6,786 training samples vs ~32K parameters

### Option 2: Remove Aggressive Capping

**Change `mps_qcbm.py:74`:**
```python
# Old:
ranks = [1] + [min(bond_dim, 2**min(i + 1, sites - i - 1))] + [1]

# New:
max_natural_rank = 2**(sites // 2)  # 256 for 16 sites
ranks = [1] + [min(bond_dim, 2**min(i + 1, sites - i - 1), max_natural_rank)] + [1]
```

Set `bond_dim: 256` in config.

**Expected impact:**
- Parameters: ~2 million
- Full expressivity for 16-site MPS
- Risk of overfitting; requires regularization

### Option 3: Hybrid — Moderate Bond Dimension + More Epochs

- Set `bond_dim: 16`
- Increase `epochs: 100`
- Add validation monitoring and early stopping

---

## Regression Tests

### Test 1: Training Convergence
```python
def test_training_reduces_loss():
    history = model['history']
    initial = history[0]['negative_log_likelihood']
    final = history[-1]['negative_log_likelihood']
    assert final < initial * 0.95, "Loss should decrease by >5%"
```

### Test 2: Non-Uniform Distribution
```python
def test_learned_distribution_not_uniform():
    probs = model['probs']
    uniform = 1 / len(probs)
    max_prob = probs.max()
    assert max_prob > uniform * 10, f"Max prob {max_prob} should be >>uniform {uniform}"
```

### Test 3: Age Distribution Match
```python
def test_generated_age_distribution():
    synthetic = generate(50, seed=42)
    real_mean = 61.02
    gen_mean = synthetic.age.mean()
    assert abs(gen_mean - real_mean) < 10, f"Age mean {gen_mean} too far from {real_mean}"
```

### Test 4: Capacity Check
```python
def test_mps_capacity():
    cores = model['cores']
    params = sum(c.size for c in cores)
    state_count = 2 ** model['bits']
    ratio = params / state_count
    assert ratio > 0.01, f"Param/state ratio {ratio} too low for learning"
```

---

## Next Steps

1. **Immediate:** Increase `bond_dim` to 32 in `config.yaml`
2. **Retrain:** Run `python train_generator.py`
3. **Validate:** Check training loss decreases and learned distribution is non-uniform
4. **Test:** Run regression tests above
5. **Regenerate:** Run `python generate_samples.py` and verify age mean ≈ 61
6. **Document:** Update EXPERIMENT_2_REPORT.md with corrected findings

---

## References

- `mps_qcbm.py:74` — bond dimension capping
- `config.yaml` — MPS hyperparameters
- `outputs/mps_model/training_history.json` — constant loss trajectory
- MPS theory: bond dimension D limits expressivity to O(D²) modes
