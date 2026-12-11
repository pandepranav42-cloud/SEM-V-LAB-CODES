"""Decide whether a two-qubit pure state factorises into a product."""
import numpy as np


def is_product(state: np.ndarray, tol: float = 1e-9) -> bool:
    """A 2x2 reshaping of the amplitudes has rank 1 exactly when the state factorises."""
    M = state.reshape(2, 2)
    return bool(abs(np.linalg.det(M)) < tol)


def schmidt_rank(state: np.ndarray, tol: float = 1e-9) -> int:
    s = np.linalg.svd(state.reshape(2, 2), compute_uv=False)
    return int(np.sum(s > tol))


def try_factorise(state: np.ndarray):
    U, s, Vh = np.linalg.svd(state.reshape(2, 2))
    if s[1] > 1e-9:
        return None
    return s[0] * U[:, 0], Vh[0, :]


if __name__ == "__main__":
    cases = {
        "|00>": np.array([1, 0, 0, 0], dtype=complex),
        "|+>|0>": np.array([1, 0, 1, 0], dtype=complex) / np.sqrt(2),
        "|+>|+>": np.ones(4, dtype=complex) / 2,
        "Bell Phi+": np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2),
        "Bell Psi-": np.array([0, 1, -1, 0], dtype=complex) / np.sqrt(2),
        "partial": np.array([np.sqrt(0.9), 0, 0, np.sqrt(0.1)], dtype=complex),
    }
    for name, psi in cases.items():
        rank = schmidt_rank(psi)
        verdict = "PRODUCT  " if is_product(psi) else "ENTANGLED"
        print(f"{name:10s} schmidt rank={rank}  {verdict}")

    print("\nFactorising |+>|+>:")
    a, b = try_factorise(cases["|+>|+>"])
    print("  qubit A =", np.round(a.real, 3), " qubit B =", np.round(b.real, 3))
