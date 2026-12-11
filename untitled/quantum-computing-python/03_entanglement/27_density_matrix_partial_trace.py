"""Density matrices and tracing out a subsystem."""
import numpy as np


def density(state: np.ndarray) -> np.ndarray:
    return np.outer(state, state.conj())


def partial_trace(rho: np.ndarray, keep: int, dims=(2, 2)) -> np.ndarray:
    """Trace out the other subsystem of a bipartite density matrix."""
    d0, d1 = dims
    t = rho.reshape(d0, d1, d0, d1)
    return np.trace(t, axis1=1, axis2=3) if keep == 0 else np.trace(t, axis1=0, axis2=2)


if __name__ == "__main__":
    bell = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    product = np.kron(np.array([1, 1], dtype=complex) / np.sqrt(2),
                      np.array([1, 0], dtype=complex))

    for name, psi in [("Bell Phi+", bell), ("|+>|0>", product)]:
        rho = density(psi)
        rho_a = partial_trace(rho, keep=0)
        print(f"\n{name}")
        print("  full rho is pure:", np.isclose(np.trace(rho @ rho).real, 1.0))
        print("  reduced rho_A =\n", np.round(rho_a.real, 3))
        purity = np.trace(rho_a @ rho_a).real
        print(f"  purity of rho_A = {purity:.3f}",
              "-> maximally mixed" if np.isclose(purity, 0.5) else "-> still pure")

    print("\nEntanglement means the whole is pure while the parts are mixed.")
