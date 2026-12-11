"""CNOT: the canonical two-qubit entangling gate."""
import numpy as np

CNOT = np.array([[1, 0, 0, 0],
                 [0, 1, 0, 0],
                 [0, 0, 0, 1],
                 [0, 0, 1, 0]], dtype=complex)
H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
LABELS = ["00", "01", "10", "11"]


def basis(bits: str) -> np.ndarray:
    v = np.zeros(4, dtype=complex)
    v[int(bits, 2)] = 1
    return v


if __name__ == "__main__":
    print("Truth table (control = qubit 0, target = qubit 1):")
    for bits in LABELS:
        out = CNOT @ basis(bits)
        print(f"  |{bits}> -> |{LABELS[int(np.argmax(np.abs(out)))]}>")

    print("\nCNOT is reversible:", np.allclose(CNOT @ CNOT, np.eye(4)))

    # Put the control in superposition and entanglement appears.
    start = np.kron(H @ np.array([1, 0], dtype=complex), np.array([1, 0], dtype=complex))
    bell = CNOT @ start
    print("\nCNOT (H(x)I) |00> =", np.round(bell.real, 3))
    print("  -> (|00> + |11>)/sqrt(2), a Bell state")
    print("  P(00) =", round(abs(bell[0]) ** 2, 3), " P(11) =", round(abs(bell[3]) ** 2, 3))
    print("  The outcomes are perfectly correlated but individually random.")
