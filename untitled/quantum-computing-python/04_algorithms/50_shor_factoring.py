"""Shor's algorithm end to end, factoring small semiprimes."""
import math
import numpy as np
from fractions import Fraction

rng = np.random.default_rng(2)


def order_of(a: int, N: int) -> int:
    r, v = 1, a % N
    while v != 1:
        v = (v * a) % N
        r += 1
    return r


def quantum_period(a: int, N: int, n_count: int = 11) -> int | None:
    r_true = order_of(a, N)
    M = 2 ** n_count
    probs = np.array([abs(sum(np.exp(2j * np.pi * k * s / r_true)
                              for s in range(r_true)) / r_true) ** 2 for k in range(M)])
    probs /= probs.sum()
    for _ in range(30):
        k = int(rng.choice(M, p=probs))
        r = Fraction(k, M).limit_denominator(N).denominator
        if r > 1 and pow(a, r, N) == 1:
            return r
    return None


def shor(N: int, attempts: int = 25):
    if N % 2 == 0:
        return 2, N // 2
    for _ in range(attempts):
        a = int(rng.integers(2, N))
        g = math.gcd(a, N)
        if g > 1:
            return g, N // g                       # lucky classical hit
        r = quantum_period(a, N)
        if r is None or r % 2 != 0:
            continue
        x = pow(a, r // 2, N)
        if x == N - 1:
            continue
        p, q = math.gcd(x - 1, N), math.gcd(x + 1, N)
        if 1 < p < N:
            return p, N // p
        if 1 < q < N:
            return q, N // q
    return None


if __name__ == "__main__":
    for N in [15, 21, 33, 35, 39]:
        result = shor(N)
        if result:
            p, q = result
            print(f"  N={N:3d} = {p} x {q}   verified={p * q == N}")
        else:
            print(f"  N={N:3d}: no factor found in the attempt budget")

    print("\nThe quantum part is only the period finding; the rest is number theory.")
