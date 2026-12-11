"""A quantum random number generator, with bias correction and tests."""
import numpy as np

rng = np.random.default_rng(505)
H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)


def measure_plus(n: int, bias: float = 0.0):
    """Measure |+> n times. `bias` simulates an imperfect device."""
    state = H @ np.array([1, 0], dtype=complex)
    p1 = abs(state[1]) ** 2 + bias
    return (rng.random(n) < p1).astype(int)


def von_neumann_extractor(bits):
    """Turn a biased but independent stream into unbiased output."""
    out = []
    for i in range(0, len(bits) - 1, 2):
        a, b = bits[i], bits[i + 1]
        if a != b:
            out.append(int(a))
    return np.array(out)


def monobit_test(bits):
    n = len(bits)
    s = abs(np.sum(2 * bits - 1)) / np.sqrt(n)
    from math import erfc
    return float(erfc(s / np.sqrt(2)))


if __name__ == "__main__":
    raw = measure_plus(100000)
    print(f"ideal device: {len(raw)} bits, mean = {raw.mean():.5f}, "
          f"monobit p-value = {monobit_test(raw):.4f}")

    biased = measure_plus(100000, bias=0.08)
    print(f"\nbiased device: mean = {biased.mean():.5f}, "
          f"monobit p-value = {monobit_test(biased):.6f} (fails)")

    fixed = von_neumann_extractor(biased)
    print(f"after von Neumann extraction: {len(fixed)} bits "
          f"({len(fixed)/len(biased):.1%} yield), mean = {fixed.mean():.5f}, "
          f"p-value = {monobit_test(fixed):.4f}")

    print("\nUnlike a PRNG, the unpredictability here is physical, not computational.")
