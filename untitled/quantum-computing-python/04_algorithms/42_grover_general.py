"""Grover search for n qubits with the optimal number of iterations."""
import numpy as np


def hadamard_n(n):
    H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    out = np.array([[1.0 + 0j]])
    for _ in range(n):
        out = np.kron(out, H)
    return out


def grover(n: int, marked: int, iterations: int | None = None):
    N = 2 ** n
    if iterations is None:
        iterations = int(np.floor(np.pi / 4 * np.sqrt(N)))

    state = np.ones(N, dtype=complex) / np.sqrt(N)
    s = state.copy()
    history = []
    for _ in range(iterations):
        state[marked] *= -1                                  # oracle
        state = 2 * np.outer(s, s.conj()) @ state - state    # diffuser
        history.append(float(abs(state[marked]) ** 2))
    return state, history, iterations


if __name__ == "__main__":
    for n in range(2, 9):
        N = 2 ** n
        marked = N // 3
        state, history, k = grover(n, marked)
        p = abs(state[marked]) ** 2
        print(f"n={n} N={N:4d}  iterations={k:3d}  P(marked)={p:.4f}  "
              f"classical avg queries={N/2:6.1f}")

    print("\nSuccess probability per iteration for n=6:")
    _, history, _ = grover(6, 17)
    for i, p in enumerate(history, 1):
        print(f"  iter {i:2d}: {p:.4f} {'#' * int(p * 40)}")
