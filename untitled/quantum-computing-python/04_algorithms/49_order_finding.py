"""Order finding: the quantum core of Shor's algorithm."""
import numpy as np
from fractions import Fraction


def classical_order(a: int, N: int) -> int:
    r, value = 1, a % N
    while value != 1:
        value = (value * a) % N
        r += 1
    return r


def quantum_order_find(a: int, N: int, n_count: int = 10) -> int | None:
    """Simulate the measurement distribution of the phase-estimation register."""
    r = classical_order(a, N)
    M = 2 ** n_count
    # Peaks occur at s*M/r for s = 0..r-1
    probs = np.zeros(M)
    for k in range(M):
        amp = sum(np.exp(2j * np.pi * k * (s / r)) for s in range(r)) / r
        probs[k] = abs(amp) ** 2
    probs /= probs.sum()

    rng = np.random.default_rng(5)
    for _ in range(20):
        measured = int(rng.choice(M, p=probs))
        frac = Fraction(measured, M).limit_denominator(N)
        if frac.denominator > 1 and pow(a, frac.denominator, N) == 1:
            return frac.denominator
    return None


if __name__ == "__main__":
    print(f"{'a':>3s} {'N':>4s} {'true order':>11s} {'quantum':>9s}")
    for a, N in [(2, 15), (7, 15), (4, 15), (2, 21), (5, 21), (3, 35)]:
        import math
        if math.gcd(a, N) != 1:
            continue
        truth = classical_order(a, N)
        found = quantum_order_find(a, N)
        print(f"{a:3d} {N:4d} {truth:11d} {str(found):>9s}")

    print("\nThe continued-fraction step turns a measured k/M into the order r.")
