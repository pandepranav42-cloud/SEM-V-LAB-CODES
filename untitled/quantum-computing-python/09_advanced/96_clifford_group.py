"""Generating the single-qubit Clifford group from H and S."""
import numpy as np
from itertools import product

H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
S = np.array([[1, 0], [0, 1j]], dtype=complex)
PAULIS = {"X": np.array([[0, 1], [1, 0]], dtype=complex),
          "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
          "Z": np.array([[1, 0], [0, -1]], dtype=complex)}


def canonical(U: np.ndarray) -> tuple:
    """Strip the global phase so group elements compare correctly."""
    idx = int(np.argmax(np.abs(U.reshape(-1)) > 1e-9))
    phase = np.angle(U.reshape(-1)[idx])
    V = U * np.exp(-1j * phase)
    return tuple(np.round(V.reshape(-1), 6))


def generate(max_len=8):
    found = {canonical(np.eye(2, dtype=complex)): ""}
    frontier = [(np.eye(2, dtype=complex), "")]
    for _ in range(max_len):
        new = []
        for U, word in frontier:
            for name, G in (("H", H), ("S", S)):
                V = G @ U
                key = canonical(V)
                if key not in found:
                    found[key] = word + name
                    new.append((V, word + name))
        frontier = new
        if not frontier:
            break
    return found


def normalises_paulis(U) -> bool:
    for P in PAULIS.values():
        conj = U @ P @ U.conj().T
        if not any(np.allclose(conj, s * Q) for Q in PAULIS.values() for s in (1, -1)):
            return False
    return True


if __name__ == "__main__":
    group = generate()
    print(f"single-qubit Clifford group order (mod global phase): {len(group)}")
    print("expected 24\n")

    print("shortest words for a few elements:")
    for key, word in list(group.items())[:8]:
        print(f"  {word or 'I':8s}")

    sample = [np.eye(2), H, S, H @ S, S @ H @ S]
    print("\nevery Clifford maps Paulis to Paulis:")
    for i, U in enumerate(sample):
        print(f"  element {i}: {normalises_paulis(np.asarray(U, dtype=complex))}")

    print("\nThat normalising property is exactly what makes stabiliser")
    print("simulation efficient -- and why T (not a Clifford) is the hard gate.")
