"""Regression tests for MPS-QCBM training quality."""

import pickle
import numpy as np
from pathlib import Path
from generate_samples import generate

MODEL_PATH = Path(__file__).parent / "outputs" / "mps_model" / "model.pkl"


def test_training_reduces_loss():
    """Verify training loss decreases significantly."""
    with MODEL_PATH.open("rb") as f:
        model = pickle.load(f)

    history = model['history']
    initial = history[0]['negative_log_likelihood']
    final = history[-1]['negative_log_likelihood']
    reduction = (initial - final) / initial

    print(f"Loss reduction: {reduction:.1%} (initial={initial:.4f}, final={final:.4f})")
    assert final < initial * 0.95, f"Loss should decrease by >5%, got {reduction:.1%}"


def test_learned_distribution_not_uniform():
    """Verify learned distribution has structure (not uniform)."""
    with MODEL_PATH.open("rb") as f:
        model = pickle.load(f)

    probs = model['probs']
    uniform = 1 / len(probs)
    max_prob = probs.max()
    ratio = max_prob / uniform

    print(f"Max prob: {max_prob:.6f}, Uniform: {uniform:.6f}, Ratio: {ratio:.1f}x")
    assert ratio > 10, f"Max prob should be >>10x uniform, got {ratio:.1f}x"


def test_generated_age_distribution():
    """Verify generated age mean is close to real minority mean (~61)."""
    synthetic = generate(50, seed=42)
    gen_mean = synthetic.age.mean()
    real_mean = 61.02
    error = abs(gen_mean - real_mean)

    print(f"Generated age mean: {gen_mean:.2f}, Real: {real_mean:.2f}, Error: {error:.2f}")
    assert error < 10, f"Age mean {gen_mean:.2f} too far from {real_mean:.2f}"


def test_mps_capacity():
    """Verify MPS has sufficient parameters relative to state space."""
    with MODEL_PATH.open("rb") as f:
        model = pickle.load(f)

    cores = model['cores']
    params = sum(c.size for c in cores)
    state_count = 2 ** model['bits']
    ratio = params / state_count

    print(f"Parameters: {params:,}, States: {state_count:,}, Ratio: {ratio:.4f}")
    assert ratio > 0.01, f"Param/state ratio {ratio:.4f} too low for learning"


def test_probability_concentration():
    """Verify learned distribution has realistic concentration."""
    with MODEL_PATH.open("rb") as f:
        model = pickle.load(f)

    probs = model['probs']
    sorted_probs = np.sort(probs)[::-1]
    top1 = sorted_probs[0]
    top10 = sorted_probs[:10].sum()
    top100 = sorted_probs[:100].sum()

    print(f"Concentration - Top1: {top1:.6f}, Top10: {top10:.6f}, Top100: {top100:.6f}")
    # Real data has top1=0.0028, top10=0.020, top100=0.037
    assert top10 > 0.005, f"Top-10 concentration {top10:.6f} too low"


if __name__ == "__main__":
    tests = [
        test_training_reduces_loss,
        test_learned_distribution_not_uniform,
        test_mps_capacity,
        test_probability_concentration,
        test_generated_age_distribution,
    ]

    passed = 0
    for test in tests:
        try:
            print(f"\n{test.__name__}:")
            test()
            print("  ✓ PASSED")
            passed += 1
        except AssertionError as e:
            print(f"  ✗ FAILED: {e}")
        except Exception as e:
            print(f"  ✗ ERROR: {e}")

    print(f"\n{passed}/{len(tests)} tests passed")
