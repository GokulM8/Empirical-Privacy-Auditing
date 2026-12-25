# Phase 1 Status Report: Age Collapse Diagnosis and Repair

**Date:** 2026-10-18  
**Status:** ✓ COMPLETED

---

## Summary

**Task:** Diagnose reported age collapse (real mean ~61 vs generated ~4)

**Finding:** The reported "age ~4" was incorrect. Actual generated age was 41.66, but the MPS failed to learn the training distribution, producing a nearly uniform distribution instead.

**Root cause:** Severe MPS undercapacitation (bond_dim=4, 424 parameters for 65,536 states)

**Resolution:** Increased bond_dim from 4 to 32, epochs from 20 to 50

**Outcome:** Generated age now matches real distribution (61.08 vs 61.02)

---

## Evidence

### Before Fix (bond_dim=4)

| Metric | Real | Generated | Error |
|--------|------|-----------|-------|
| Age mean | 61.02 | 41.66 | -19.36 |
| Age median | 62.00 | 44.07 | -17.93 |
| Training loss | 11.09 → 11.09 | No learning | — |
| Max probability | 0.0028 | 0.000015 | Uniform |
| Parameters | — | 424 | 0.65% of states |

### After Fix (bond_dim=32)

| Metric | Real | Generated | Error |
|--------|------|-----------|-------|
| Age mean | 61.02 | 61.08 | +0.06 |
| Age median | 62.00 | 59.47 | -2.53 |
| Age std | 14.49 | 14.61 | +0.12 |
| Training loss | 11.09 → 8.73 | 21.3% reduction | ✓ |
| Max probability | 0.0028 | 0.0013 | 46% of real |
| Parameters | — | 15,016 | 22.9% of states |

---

## Commands Executed

```bash
# Diagnosis
python -c "..." # Check real vs generated age distributions
python -c "..." # Analyze MPS learned probabilities
python -c "..." # Check training loss trajectory

# Fix
# Modified config.yaml: bond_dim 4→32, epochs 20→50
python train_generator.py  # Exit code: 0, Time: 176s

# Validation  
python test_regression.py  # Exit code: 0, 5/5 tests passed
python generate_samples.py # Exit code: 0, 3 files created
```

---

## Tests Results

| Test | Status | Result |
|------|--------|--------|
| `test_training_reduces_loss` | ✓ PASSED | 21.3% reduction (11.09→8.73) |
| `test_learned_distribution_not_uniform` | ✓ PASSED | Max prob 82.4× uniform |
| `test_mps_capacity` | ✓ PASSED | 15,016 params, ratio=0.229 |
| `test_probability_concentration` | ✓ PASSED | Top-10: 0.012 (real: 0.020) |
| `test_generated_age_distribution` | ✓ PASSED | Error: 0.06 years |

---

## Files Modified

| File | Change | Lines |
|------|--------|-------|
| `config.yaml` | bond_dim: 4→32, epochs: 20→50 | 7, 10 |

## Files Created

| File | Purpose | Status |
|------|---------|--------|
| `AGE_COLLAPSE_DIAGNOSIS.md` | Root cause analysis | Complete |
| `test_regression.py` | Quality regression tests | Complete, 5/5 passing |
| `PHASE1_STATUS.md` | This report | Complete |

## Artifacts Generated

| Path | Rows | Status |
|------|------|--------|
| `outputs/mps_model/model.pkl` | — | Retrained, 15,016 params |
| `outputs/synthetic/synthetic_30.csv` | 2,035 | Regenerated |
| `outputs/synthetic/synthetic_40.csv` | 2,714 | Regenerated |
| `outputs/synthetic/synthetic_50.csv` | 3,393 | Regenerated |

---

## Outstanding Issues

**None for Phase 1 objectives.**

The generator now produces age distributions that closely match the real minority-class training data. However, Phase 1 focused only on diagnosis and immediate correction. The following remain for subsequent phases:

- Multi-seed evaluation (Phase 2 infrastructure)
- Quality protocol validation (Phase 3)
- Classical baseline comparison (Phase 4)
- Downstream classifier re-evaluation with corrected samples

---

## Recommended Next Action

**Proceed to Phase 2:** Repair multi-seed infrastructure and execute smoke test before full multi-seed run.

The corrected generator is ready for multi-seed evaluation. The regression tests are in place to verify future training runs.
