"""Schmidt decomposition of a bipartite pure state via the SVD."""
import numpy as np


def schmidt(state: np.ndarray, dim_a: int, dim_b: int):
    U, s, Vh = np.linalg.svd(state.reshape(dim_a, dim_b))
    return s, U, Vh


def rebuild(s, U, Vh, dim_a, dim_b) -> np.ndarray:
    out = np.zeros(dim_a * dim_b, dtype=complex)
    for k, coeff in enumerate(s):
        out += coeff * np.kron(U[:, k], Vh[k, :])
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(8)
    dim_a, dim_b = 2, 4

    v = rng.normal(size=dim_a * dim_b) + 1j * rng.normal(size=dim_a * dim_b)
    psi = v / np.linalg.norm(v)

    s, U, Vh = schmidt(psi, dim_a, dim_b)
    print("Schmidt coefficients:", np.round(s, 4))
    print("They square to 1:", np.isclose(np.sum(s ** 2), 1.0))
    print("Schmidt rank:", int(np.sum(s > 1e-9)))

    print("\nReconstruction exact:", np.allclose(rebuild(s, U, Vh, dim_a, dim_b), psi))

    print("\nBoth reduced states share the same spectrum (s^2):")
    rho = np.outer(psi, psi.conj()).reshape(dim_a, dim_b, dim_a, dim_b)
    rho_a = np.trace(rho, axis1=1, axis2=3)
    rho_b = np.trace(rho, axis1=0, axis2=2)
    print("  eig(rho_A) =", np.round(np.sort(np.linalg.eigvalsh(rho_a))[::-1], 4))
    print("  eig(rho_B) =", np.round(np.sort(np.linalg.eigvalsh(rho_b))[::-1][:dim_a], 4))
