"""Concurrence: a closed-form entanglement measure for two qubits."""
import numpy as np

Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
YY = np.kron(Y, Y)


def concurrence_pure(state: np.ndarray) -> float:
    """C = |<psi|(Y(x)Y)|psi*>| for a pure two-qubit state."""
    return float(abs(state.conj() @ (YY @ state.conj()).conj()))


def concurrence(rho: np.ndarray) -> float:
    """Wootters' concurrence for any two-qubit density matrix."""
    rho_tilde = YY @ rho.conj() @ YY
    eigs = np.linalg.eigvals(rho @ rho_tilde).real
    lam = np.sqrt(np.clip(np.sort(eigs)[::-1], 0, None))
    return float(max(0.0, lam[0] - lam[1] - lam[2] - lam[3]))


if __name__ == "__main__":
    states = {
        "|00>": np.array([1, 0, 0, 0], dtype=complex),
        "|+>|+>": np.ones(4, dtype=complex) / 2,
        "Bell Phi+": np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2),
        "Bell Psi-": np.array([0, 1, -1, 0], dtype=complex) / np.sqrt(2),
        "partial 0.9": np.array([np.sqrt(0.9), 0, 0, np.sqrt(0.1)], dtype=complex),
    }
    print(f"{'state':12s} {'C(pure)':>8s} {'C(rho)':>8s}")
    for name, psi in states.items():
        rho = np.outer(psi, psi.conj())
        print(f"{name:12s} {concurrence_pure(psi):8.4f} {concurrence(rho):8.4f}")

    print("\nMixing destroys entanglement -- Werner state p|Phi+><Phi+| + (1-p)I/4:")
    bell = states["Bell Phi+"]
    rho_bell = np.outer(bell, bell.conj())
    for p in [1.0, 0.8, 0.6, 1 / 3, 0.2, 0.0]:
        w = p * rho_bell + (1 - p) * np.eye(4) / 4
        print(f"  p={p:.3f}  C={concurrence(w):.4f}")
    print("  Werner states are separable for p <= 1/3.")
