"""VQE: find the ground-state energy of a two-qubit H2 Hamiltonian."""
import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize

I = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)

# Standard STO-3G H2 at ~0.735 A, mapped to two qubits.
H = (-1.0523 * np.kron(I, I) + 0.3979 * np.kron(I, Z) - 0.3979 * np.kron(Z, I)
     - 0.0113 * np.kron(Z, Z) + 0.1809 * np.kron(X, X))


def ansatz(theta: float) -> np.ndarray:
    """Hartree-Fock reference |01> then an XX entangling rotation."""
    state = np.zeros(4, dtype=complex)
    state[1] = 1.0
    return expm(-1j * theta / 2 * np.kron(X, X)) @ state


def energy(params) -> float:
    psi = ansatz(float(params[0]))
    return float((psi.conj() @ H @ psi).real)


if __name__ == "__main__":
    exact = float(np.linalg.eigvalsh(H)[0])
    print(f"exact ground energy = {exact:.8f} Ha\n")

    print("energy landscape:")
    for t in np.linspace(-np.pi, np.pi, 9):
        e = energy([t])
        print(f"  theta={t:+.3f}  E={e:+.6f} {'#' * int((e + 1.2) * 60)}")

    result = minimize(energy, x0=[0.1], method="BFGS")
    print(f"\nVQE result: theta* = {result.x[0]:+.6f}  E = {result.fun:.8f} Ha")
    print(f"error vs exact diagonalisation = {abs(result.fun - exact):.2e} Ha")
    print(f"chemical accuracy (1.6 mHa) reached: {abs(result.fun - exact) < 1.6e-3}")
