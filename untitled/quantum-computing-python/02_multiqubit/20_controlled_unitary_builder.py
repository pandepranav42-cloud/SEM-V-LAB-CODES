"""Turn any single-qubit gate U into a controlled-U on two qubits."""
import numpy as np
from scipy.stats import unitary_group

H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
X = np.array([[0, 1], [1, 0]], dtype=complex)
T = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex)


def controlled(U: np.ndarray) -> np.ndarray:
    """Block-diagonal |0><0| (x) I + |1><1| (x) U."""
    out = np.eye(4, dtype=complex)
    out[2:, 2:] = U
    return out


if __name__ == "__main__":
    CX = controlled(X)
    known_cnot = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    print("controlled(X) == CNOT :", np.allclose(CX, known_cnot))
    print("controlled(Z) == CZ   :", np.allclose(controlled(np.diag([1, -1])), np.diag([1, 1, 1, -1])))

    CT = controlled(T)
    print("\ncontrolled(T) is the CPhase(pi/4) gate used in the QFT:")
    print(np.round(CT, 3))

    rng = np.random.default_rng(1)
    U = unitary_group.rvs(2, random_state=int(rng.integers(1 << 30)))
    CU = controlled(U)
    print("\nFor a random U:")
    print("  controlled-U is unitary:", np.allclose(CU @ CU.conj().T, np.eye(4)))
    print("  control |0> leaves the target untouched:",
          np.allclose(CU[:2, :2], np.eye(2)))
    print("  control |1> applies U exactly:", np.allclose(CU[2:, 2:], U))
