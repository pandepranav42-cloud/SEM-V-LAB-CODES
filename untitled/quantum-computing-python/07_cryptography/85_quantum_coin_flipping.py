"""Quantum coin flipping between two parties who do not trust each other."""
import numpy as np

rng = np.random.default_rng(707)
H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
X = np.array([[0, 1], [1, 0]], dtype=complex)


def honest_round():
    """Both parties contribute randomness; the result is the XOR."""
    alice = int(rng.integers(2))
    state = H @ np.array([1, 0], dtype=complex)
    if alice:
        state = X @ state
    bob_measurement = int(rng.random() < abs(state[1]) ** 2)
    return alice ^ bob_measurement


def cheating_round(bias_attempt: float):
    """Alice tries to force the outcome; Bob's randomness dilutes it."""
    alice = 0 if rng.random() < bias_attempt else int(rng.integers(2))
    bob = int(rng.integers(2))
    return alice ^ bob


if __name__ == "__main__":
    flips = [honest_round() for _ in range(20000)]
    print(f"honest protocol: P(0) = {1 - np.mean(flips):.4f}, P(1) = {np.mean(flips):.4f}")

    print("\nAlice tries to bias the result toward 0:")
    for attempt in [0.0, 0.5, 0.9, 1.0]:
        res = [cheating_round(attempt) for _ in range(20000)]
        print(f"  cheat strength {attempt:.1f} -> P(1) = {np.mean(res):.4f}")

    print("\nBob's independent randomness keeps the XOR fair no matter what Alice does.")
    print("\nTheory: perfect quantum coin flipping is impossible, but Kitaev showed")
    print(f"the best achievable bias is 1/sqrt(2) - 1/2 = {1/np.sqrt(2) - 0.5:.4f},")
    print("which still beats anything possible classically without a trusted party.")
