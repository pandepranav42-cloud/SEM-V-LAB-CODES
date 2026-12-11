"""CHSH: quantum correlations exceed every local hidden-variable theory."""
import numpy as np

rng = np.random.default_rng(2024)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)


def measurement_operator(angle: float) -> np.ndarray:
    return np.cos(angle) * Z + np.sin(angle) * X


def correlation(state: np.ndarray, a: float, b: float) -> float:
    op = np.kron(measurement_operator(a), measurement_operator(b))
    return float((state.conj() @ op @ state).real)


def chsh(state, a0, a1, b0, b1) -> float:
    return (correlation(state, a0, b0) + correlation(state, a0, b1)
            + correlation(state, a1, b0) - correlation(state, a1, b1))


if __name__ == "__main__":
    singlet = np.array([0, 1, -1, 0], dtype=complex) / np.sqrt(2)
    phi_plus = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)

    a0, a1 = 0.0, np.pi / 2
    b0, b1 = np.pi / 4, -np.pi / 4

    s = chsh(phi_plus, a0, a1, b0, b1)
    print(f"CHSH S for the Bell state Phi+ = {s:.4f}")
    print(f"classical (local realism) bound = 2")
    print(f"Tsirelson quantum bound        = {2*np.sqrt(2):.4f}")
    print("Violated:", abs(s) > 2)

    print("\nA separable state can never beat 2:")
    product = np.kron(np.array([1, 1]) / np.sqrt(2), np.array([1, 1]) / np.sqrt(2)).astype(complex)
    print(f"  S(|+>|+>) = {chsh(product, a0, a1, b0, b1):.4f}")

    print("\nScanning Bob's angle:")
    for b in np.linspace(0, np.pi / 2, 7):
        print(f"  b0={np.degrees(b):5.1f}d -> S={chsh(phi_plus, a0, a1, b, b - np.pi/2):+.4f}")
