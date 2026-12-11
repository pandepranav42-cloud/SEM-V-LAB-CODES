"""Superdense coding: send two classical bits by transmitting one qubit."""
import numpy as np

I = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)

ENCODING = {(0, 0): I, (0, 1): X, (1, 0): Z, (1, 1): Z @ X}


def shared_bell() -> np.ndarray:
    return CNOT @ np.kron(H @ np.array([1, 0], dtype=complex), np.array([1, 0], dtype=complex))


def send(bits) -> np.ndarray:
    state = shared_bell()
    return np.kron(ENCODING[bits], I) @ state       # Alice touches only her qubit


def decode(state: np.ndarray):
    out = np.kron(H, I) @ (CNOT @ state)
    idx = int(np.argmax(np.abs(out) ** 2))
    return (idx >> 1) & 1, idx & 1


if __name__ == "__main__":
    print("Alice applies one of four gates to HER qubit, then mails it to Bob.\n")
    for bits in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        received = decode(send(bits))
        print(f"  sent {bits} -> gate {'I,X,Z,ZX'.split(',')[bits[0]*2+bits[1]]:2s} -> Bob decodes {received}  ok={received == bits}")

    print("\nOne qubit carried two bits -- but only because the Bell pair")
    print("was shared in advance. No information travels faster than light.")
