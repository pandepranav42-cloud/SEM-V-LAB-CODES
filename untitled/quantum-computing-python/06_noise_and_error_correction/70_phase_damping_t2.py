"""Phase damping (dephasing) kills coherence while conserving energy."""
import numpy as np


def phase_damping(rho, lam):
    K0 = np.array([[1, 0], [0, np.sqrt(1 - lam)]], dtype=complex)
    K1 = np.array([[0, 0], [0, np.sqrt(lam)]], dtype=complex)
    return K0 @ rho @ K0.conj().T + K1 @ rho @ K1.conj().T


if __name__ == "__main__":
    plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    rho0 = np.outer(plus, plus.conj())

    print("Dephasing a |+> state:\n")
    print(f"{'step':>5s} {'P(0)':>8s} {'P(1)':>8s} {'|rho01|':>9s} {'purity':>8s}")
    rho = rho0.copy()
    for step in range(7):
        print(f"{step:5d} {rho[0,0].real:8.4f} {rho[1,1].real:8.4f} "
              f"{abs(rho[0,1]):9.4f} {np.trace(rho @ rho).real:8.4f}")
        rho = phase_damping(rho, 0.3)

    print("\nPopulations never move: this channel costs no energy.")
    print("Only the off-diagonal terms decay -- that is pure T2 dephasing.")

    print("\nBasis states are completely immune:")
    for name, r in [("|0>", np.array([[1, 0], [0, 0]], dtype=complex)),
                    ("|1>", np.array([[0, 0], [0, 1]], dtype=complex))]:
        print(f"  {name} unchanged:", np.allclose(phase_damping(r, 0.9), r))

    print("\nRelation to hardware: 1/T2 = 1/(2 T1) + 1/T_phi, so T2 <= 2 T1.")
