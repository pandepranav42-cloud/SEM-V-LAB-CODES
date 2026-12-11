"""SWAP exchanges two qubits and costs exactly three CNOTs."""
import numpy as np

SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
CNOT_01 = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
CNOT_10 = np.array([[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]], dtype=complex)


def random_two_qubit_state(rng) -> np.ndarray:
    v = rng.normal(size=4) + 1j * rng.normal(size=4)
    return v / np.linalg.norm(v)


if __name__ == "__main__":
    print("SWAP from three alternating CNOTs:",
          np.allclose(CNOT_01 @ CNOT_10 @ CNOT_01, SWAP))

    print("\nAction on basis states:")
    for i, bits in enumerate(["00", "01", "10", "11"]):
        out = SWAP @ np.eye(4, dtype=complex)[i]
        print(f"  |{bits}> -> |{format(int(np.argmax(np.abs(out))), '02b')}>")

    rng = np.random.default_rng(5)
    psi = random_two_qubit_state(rng)
    swapped = SWAP @ psi
    reshaped = psi.reshape(2, 2).T.reshape(4)
    print("\nSWAP really transposes the two tensor factors:", np.allclose(swapped, reshaped))

    print("SWAP^2 == I :", np.allclose(SWAP @ SWAP, np.eye(4)))
    print("SWAP cannot create entanglement from a product state (it only relabels).")
