"""Trotter-Suzuki: simulate exp(-i(A+B)t) with gates for A and B separately."""
import numpy as np
from scipy.linalg import expm

X = np.array([[0, 1], [1, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
A = np.kron(Z, Z)
B = np.kron(X, np.eye(2)) + np.kron(np.eye(2), X)


def exact(t):
    return expm(-1j * (A + B) * t)


def trotter1(t, steps):
    step = expm(-1j * A * t / steps) @ expm(-1j * B * t / steps)
    return np.linalg.matrix_power(step, steps)


def trotter2(t, steps):
    half = expm(-1j * A * t / (2 * steps))
    step = half @ expm(-1j * B * t / steps) @ half
    return np.linalg.matrix_power(step, steps)


def error(U, V):
    return float(np.linalg.norm(U - V, ord=2))


if __name__ == "__main__":
    t = 1.0
    print(f"[A, B] != 0 :", not np.allclose(A @ B, B @ A))
    print(f"so exp(-i(A+B)t) != exp(-iAt)exp(-iBt)\n")

    print(f"{'steps':>6s} {'1st order':>12s} {'2nd order':>12s}")
    for steps in [1, 2, 4, 8, 16, 32, 64]:
        e1 = error(exact(t), trotter1(t, steps))
        e2 = error(exact(t), trotter2(t, steps))
        print(f"{steps:6d} {e1:12.3e} {e2:12.3e}")

    print("\nFirst order error scales as 1/steps, second order as 1/steps^2.")
    r1 = error(exact(t), trotter1(t, 8)) / error(exact(t), trotter1(t, 16))
    r2 = error(exact(t), trotter2(t, 8)) / error(exact(t), trotter2(t, 16))
    print(f"  doubling the steps divides the error by {r1:.1f} and {r2:.1f} respectively.")
