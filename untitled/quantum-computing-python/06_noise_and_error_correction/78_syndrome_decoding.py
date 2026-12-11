"""Syndrome measurement and lookup-table decoding, with a logical error rate."""
import numpy as np

rng = np.random.default_rng(55)

# 3-qubit bit-flip code: stabilisers Z0Z1 and Z1Z2.
SYNDROME_TO_ERROR = {(0, 0): None, (1, 0): 0, (1, 1): 1, (0, 1): 2}


def measure_syndrome(error_bits):
    s1 = error_bits[0] ^ error_bits[1]
    s2 = error_bits[1] ^ error_bits[2]
    return (s1, s2)


def logical_error_rate(p: float, trials: int = 20000) -> float:
    fails = 0
    for _ in range(trials):
        errors = [int(rng.random() < p) for _ in range(3)]
        guess = SYNDROME_TO_ERROR[measure_syndrome(errors)]
        corrected = errors.copy()
        if guess is not None:
            corrected[guess] ^= 1
        if sum(corrected) != 0:
            fails += 1
    return fails / trials


if __name__ == "__main__":
    print("Syndrome table (stabilisers Z0Z1, Z1Z2):")
    for s, e in SYNDROME_TO_ERROR.items():
        print(f"  syndrome {s} -> error on qubit {e}")

    print(f"\n{'p':>7s} {'logical err':>12s} {'3p^2-2p^3':>12s} {'better?':>9s}")
    for p in [0.5, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01]:
        emp = logical_error_rate(p)
        theory = 3 * p ** 2 - 2 * p ** 3
        print(f"{p:7.3f} {emp:12.5f} {theory:12.5f} {'yes' if emp < p else 'NO':>9s}")

    print("\nBelow the threshold p = 0.5 the code helps; above it, it hurts.")
    print("This crossover is the whole idea behind fault tolerance.")
