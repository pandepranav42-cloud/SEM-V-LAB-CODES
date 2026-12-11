"""Grover with M marked items: iterations scale as sqrt(N/M)."""
import numpy as np


def grover_multi(n: int, marked: list[int], iterations: int | None = None):
    N, M = 2 ** n, len(marked)
    if iterations is None:
        iterations = max(1, int(np.floor(np.pi / 4 * np.sqrt(N / M))))

    s = np.ones(N, dtype=complex) / np.sqrt(N)
    state = s.copy()
    for _ in range(iterations):
        for m in marked:
            state[m] *= -1
        state = 2 * np.outer(s, s.conj()) @ state - state
    total = sum(abs(state[m]) ** 2 for m in marked)
    return float(total), iterations


if __name__ == "__main__":
    n = 8
    N = 2 ** n
    print(f"N = {N}\n")
    print(f"{'M':>3s} {'iterations':>11s} {'P(any marked)':>14s} {'speedup vs classical':>22s}")
    for M in [1, 2, 4, 8, 16, 32, 64]:
        marked = list(range(M))
        p, k = grover_multi(n, marked)
        classical = N / (2 * M)
        print(f"{M:3d} {k:11d} {p:14.4f} {classical / max(k,1):21.1f}x")

    print("\nToo many iterations overshoots and the probability falls again:")
    for k in range(1, 30, 3):
        p, _ = grover_multi(n, [0, 1, 2, 3], iterations=k)
        print(f"  k={k:2d}  P={p:.4f} {'#' * int(p * 40)}")
