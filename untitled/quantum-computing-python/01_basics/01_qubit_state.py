"""Qubit states: amplitudes, normalisation and the computational basis."""
import numpy as np

KET0 = np.array([1, 0], dtype=complex)
KET1 = np.array([0, 1], dtype=complex)


def qubit(alpha: complex, beta: complex) -> np.ndarray:
    """Return a normalised qubit alpha|0> + beta|1>."""
    state = np.array([alpha, beta], dtype=complex)
    norm = np.linalg.norm(state)
    if np.isclose(norm, 0.0):
        raise ValueError("zero vector is not a valid quantum state")
    return state / norm


def describe(name: str, state: np.ndarray) -> None:
    a, b = state
    print(f"{name:12s} = ({a.real:+.3f}{a.imag:+.3f}j)|0> + ({b.real:+.3f}{b.imag:+.3f}j)|1>")
    print(f"{'':12s}   P(0)={abs(a)**2:.3f}  P(1)={abs(b)**2:.3f}  norm={np.linalg.norm(state):.6f}")


if __name__ == "__main__":
    describe("|0>", KET0)
    describe("|1>", KET1)
    describe("|+>", qubit(1, 1))
    describe("|->", qubit(1, -1))
    describe("|i>", qubit(1, 1j))
    describe("unnormalised", qubit(3, 4))
