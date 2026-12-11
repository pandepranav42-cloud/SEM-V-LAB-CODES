"""Closed systems evolve unitarily; open systems do not."""
import numpy as np
from scipy.linalg import expm

rng = np.random.default_rng(12)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)


def purity(rho): return float(np.trace(rho @ rho).real)


def unitary_step(rho, U): return U @ rho @ U.conj().T


def random_unitary_ensemble(rho, angle_sigma, samples=4000):
    """Average over an unknown rotation angle -- classical ignorance, not decoherence."""
    out = np.zeros_like(rho)
    for _ in range(samples):
        theta = rng.normal(0, angle_sigma)
        U = expm(-1j * theta / 2 * Z)
        out += U @ rho @ U.conj().T
    return out / samples


if __name__ == "__main__":
    plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    rho = np.outer(plus, plus.conj())
    print(f"start: purity = {purity(rho):.4f}")

    U = expm(-1j * 0.7 / 2 * X)
    evolved = unitary_step(rho, U)
    print(f"after a unitary: purity = {purity(evolved):.4f}  (unchanged -- reversible)")

    print("\nAveraging over an unknown rotation angle destroys purity:")
    for sigma in [0.0, 0.3, 0.6, 1.0, 2.0, 4.0]:
        out = random_unitary_ensemble(rho, sigma)
        print(f"  sigma={sigma:4.1f}  purity={purity(out):.4f}  "
              f"coherence |rho01|={abs(out[0,1]):.4f}")

    print("\nThe diagonal survives; the off-diagonal coherences decay.")
    print("That loss of phase information is decoherence.")
