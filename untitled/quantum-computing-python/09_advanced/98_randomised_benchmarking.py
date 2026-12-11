"""Randomised benchmarking extracts gate error immune to SPAM errors."""
import numpy as np
from scipy.optimize import curve_fit

rng = np.random.default_rng(66)


def rb_survival(sequence_length, error_per_gate, spam_offset=0.02):
    """Average sequence fidelity: A p^m + B, with p set by the gate error."""
    d = 2
    p = 1 - error_per_gate * d / (d - 1)
    A = 0.5 - spam_offset
    B = 0.5 + spam_offset / 2
    ideal = A * p ** sequence_length + B
    return float(np.clip(ideal + rng.normal(0, 0.004), 0, 1))


def model(m, A, p, B):
    return A * p ** m + B


if __name__ == "__main__":
    true_error = 0.002
    lengths = np.array([1, 2, 4, 8, 16, 32, 64, 128, 256, 512])
    data = np.array([np.mean([rb_survival(m, true_error) for _ in range(40)]) for m in lengths])

    print(f"{'length':>8s} {'survival':>10s}")
    for m, f in zip(lengths, data):
        print(f"{m:8d} {f:10.4f} {'#' * int((f - 0.5) * 120)}")

    (A, p, B), _ = curve_fit(model, lengths, data, p0=[0.5, 0.99, 0.5], maxfev=20000)
    d = 2
    err = (1 - p) * (d - 1) / d

    print(f"\nfitted decay p = {p:.6f}")
    print(f"error per Clifford = {err:.6f}")
    print(f"true error         = {true_error:.6f}")
    print(f"relative accuracy  = {abs(err - true_error)/true_error:.1%}")

    print("\nThe fit ignores A and B, which absorb state-preparation and")
    print("measurement errors -- that is why RB is the industry standard.")
