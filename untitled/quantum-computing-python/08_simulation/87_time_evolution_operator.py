"""Schrodinger evolution: U(t) = exp(-iHt)."""
import numpy as np
from scipy.linalg import expm

X = np.array([[0, 1], [1, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)


def evolve(H, state, t):
    return expm(-1j * H * t) @ state


if __name__ == "__main__":
    H = 0.5 * X                      # drives Rabi oscillations
    state = np.array([1, 0], dtype=complex)

    print("Rabi oscillation under H = 0.5 X:\n")
    print(f"{'t':>6s} {'P(0)':>8s} {'P(1)':>8s} {'energy':>9s}")
    for t in np.linspace(0, 2 * np.pi, 9):
        s = evolve(H, state, t)
        e = float((s.conj() @ H @ s).real)
        print(f"{t:6.3f} {abs(s[0])**2:8.4f} {abs(s[1])**2:8.4f} {e:9.5f}")

    print("\nEnergy is conserved (H commutes with itself).")
    print("Eigenstates only pick up a phase:")
    evals, evecs = np.linalg.eigh(H)
    g = evecs[:, 0]
    out = evolve(H, g, 1.7)
    print(f"  |<psi(0)|psi(t)>| = {abs(np.vdot(g, out)):.6f}  (stationary state)")

    print("\nU is unitary for every t:",
          all(np.allclose(expm(-1j * H * t) @ expm(-1j * H * t).conj().T, np.eye(2))
              for t in [0.1, 1.0, 5.0]))
