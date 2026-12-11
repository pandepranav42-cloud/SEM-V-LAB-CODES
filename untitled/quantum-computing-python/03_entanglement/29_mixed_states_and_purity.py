"""Pure states, mixed states, and why a density matrix is needed."""
import numpy as np


def purity(rho): return float(np.trace(rho @ rho).real)


def is_valid(rho) -> bool:
    hermitian = np.allclose(rho, rho.conj().T)
    unit_trace = np.isclose(np.trace(rho).real, 1.0)
    positive = np.all(np.linalg.eigvalsh(rho).real > -1e-10)
    return bool(hermitian and unit_trace and positive)


if __name__ == "__main__":
    plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    rho_pure = np.outer(plus, plus.conj())
    rho_mixed = 0.5 * np.eye(2, dtype=complex)

    print("Coherent superposition |+><+|:")
    print(np.round(rho_pure.real, 3), f"  purity={purity(rho_pure):.3f}")
    print("\nClassical 50/50 mixture of |0> and |1>:")
    print(np.round(rho_mixed.real, 3), f"  purity={purity(rho_mixed):.3f}")

    print("\nBoth give P(0)=P(1)=0.5 in the Z basis -- indistinguishable there.")
    H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    print("In the X basis they differ completely:")
    print("  |+><+| ->", np.round(np.diag(H @ rho_pure @ H).real, 3))
    print("  mixture->", np.round(np.diag(H @ rho_mixed @ H).real, 3))
    print("\nThe off-diagonal 'coherences' are what make a state quantum.")

    print("\nValidity checks:", is_valid(rho_pure), is_valid(rho_mixed))
    for p in [0.0, 0.25, 0.5, 0.75, 1.0]:
        rho = p * rho_pure + (1 - p) * rho_mixed
        print(f"  p={p:.2f}  purity={purity(rho):.3f}")
