"""Inner products, orthogonality and the fidelity between pure states."""
import numpy as np


def inner(a: np.ndarray, b: np.ndarray) -> complex:
    """<a|b> -- conjugate-linear in the first argument."""
    return np.vdot(a, b)


def fidelity(a: np.ndarray, b: np.ndarray) -> float:
    """|<a|b>|^2 : 1 means identical, 0 means perfectly distinguishable."""
    return float(abs(inner(a, b)) ** 2)


def angle_between(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(abs(inner(a, b)), 0, 1))))


if __name__ == "__main__":
    ket0 = np.array([1, 0], dtype=complex)
    ket1 = np.array([0, 1], dtype=complex)
    plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    keti = np.array([1, 1j], dtype=complex) / np.sqrt(2)

    pairs = [("|0>,|1>", ket0, ket1), ("|0>,|+>", ket0, plus),
             ("|+>,|+>", plus, plus), ("|+>,|i>", plus, keti)]

    for name, a, b in pairs:
        print(f"{name:10s} <a|b>={inner(a,b):+.3f}  F={fidelity(a,b):.3f}  angle={angle_between(a,b):5.1f}d")

    print("\nOrthogonal states are perfectly distinguishable; |0> and |+> are not.")
    print("Fidelity is symmetric:", np.isclose(fidelity(ket0, plus), fidelity(plus, ket0)))
