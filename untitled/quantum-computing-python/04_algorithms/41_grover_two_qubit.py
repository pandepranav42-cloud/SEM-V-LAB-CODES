"""Grover search on 2 qubits: one iteration finds the marked item exactly."""
import numpy as np

H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
HH = np.kron(H, H)


def oracle(marked: int) -> np.ndarray:
    U = np.eye(4, dtype=complex)
    U[marked, marked] = -1
    return U


def diffuser() -> np.ndarray:
    """Inversion about the mean: 2|s><s| - I."""
    s = np.ones(4, dtype=complex) / 2
    return 2 * np.outer(s, s.conj()) - np.eye(4)


if __name__ == "__main__":
    for marked in range(4):
        state = HH @ np.array([1, 0, 0, 0], dtype=complex)
        print(f"\nmarked item |{format(marked, '02b')}>")
        print("  after H:      ", np.round(np.abs(state) ** 2, 3))
        state = oracle(marked) @ state
        print("  after oracle: ", np.round(state.real, 3), "(sign flipped)")
        state = diffuser() @ state
        probs = np.abs(state) ** 2
        print("  after diffuse:", np.round(probs, 3))
        print(f"  found |{format(int(np.argmax(probs)), '02b')}> with p={probs.max():.3f}")
