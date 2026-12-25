# Experiment 2 Verification Report

Date: 2026-10-10

## Audit outcome

The raw dataset fingerprint is `f233fc470e904201f35310d061cb46ca0a6bc7ca5c3e428b769fb4f87f69929b`.
The verified frozen split is 76,916 training rows and 19,230 test rows, with
6,786 and 1,696 positive rows respectively. The test artifact is loaded from
the Springer reproduction and is not used to fit the generator or scalers.

The current artifacts were present and were regenerated only inside
`experiments/experiment_B_mps_qcbm/`. Experiment 1 output hashes were checked
before and after the smoke test and were unchanged. The workspace is not a Git
checkout, so Git status could not provide a repository diff.

## Model classification

The implementation is a classical tensor-network simulation of an amplitude
MPS Born machine. It stores explicit trainable cores with physical dimension
2 and configurable bond dimension `D`. For a bit string `x`, contracted
amplitude `A(x)` defines `p(x) = |A(x)|^2 / sum_x |A(x)|^2`. Training minimizes
smoothed negative log likelihood against the encoded minority-class histogram.
No quantum hardware or quantum simulator execution occurred, and no quantum
advantage claim is supported.

## Reproduced results

The downstream evaluator recomputed five conditions on the untouched frozen
test set. Current F1 values are:

| Condition | F1 | ROC-AUC | PR-AUC | Brier |
|---|---:|---:|---:|---:|
| Original | 0.8055 | 0.9740 | 0.8702 | 0.0246 |
| SMOTE 40% | 0.8042 | 0.9744 | 0.8718 | 0.0249 |
| MPS-QCBM 30% | 0.8077 | 0.9745 | 0.8726 | 0.0244 |
| MPS-QCBM 40% | 0.8082 | 0.9742 | 0.8714 | 0.0245 |
| MPS-QCBM 50% | 0.8103 | 0.9749 | 0.8742 | 0.0242 |

These are current measured results, not the earlier historical values. The
historical baseline F1 `0.8055`, SMOTE `0.8116`, and MPS-QCBM `0.8044` are not
used as evidence because their prediction provenance is not available in the
current evaluator artifacts.

## Generation-quality outcome

The current corrected quality table is
`outputs/generation_evaluation/metrics.csv`. It computes normalized marginal
Jensen-Shannon distance, Wasserstein distance, correlation difference, a
bounded standardized RBF MMD estimate, duplicate count, unique fraction, and a
row-level dataset-range plausibility rate.

For the 30%, 40%, and 50% samples, the dataset-range plausibility rate is
`1.0`, unique fractions are `0.9862`, `0.9816`, and `0.9773`, and mean
correlation differences are `0.0336`, `0.0279`, and `0.0258`. Marginal JS
distances remain high, approximately 0.41 to 0.57 depending on feature and
ratio, so range validity does not establish distributional fidelity.

The earlier reported 2-3% plausibility result is not reproducible from the
current artifacts. The prior implementation did not persist a formal
row-level plausibility calculation. Recalculation identified floating-point
boundary comparisons around age 3 and 80 as a false-negative mechanism; the
corrected rule uses the observed minority training extrema with a numerical
rounding tolerance. This corrects measurement, not the generator's
statistical quality.

## Smoke test

Command:

```bash
python experiments/experiment_B_mps_qcbm/smoke_test.py
```

Result: passed in 1.44 seconds. It verified frozen split loading, two-epoch
MPS training, sample decoding, saved-model reload, generation metrics, a small
XGBoost downstream fit, and preservation of Experiment 1 outputs.

The focused test suite passes: `5 passed`.

## Readiness gate

Experiment 2 is **not ready** to supply samples for Experiment 3 as a trusted
synthetic-data source. The engineering and leakage gates pass, but the quality
gate does not: marginal distribution distances are large, the RBF MMD is only
a heuristic estimate, and no multi-seed uncertainty analysis or formal privacy
assessment exists. The current samples may be used for exploratory pilot
comparisons only. Before Experiment 3, run multi-seed validation, define an
acceptance threshold on a held-out validation partition, and compare against a
classical generative baseline.
