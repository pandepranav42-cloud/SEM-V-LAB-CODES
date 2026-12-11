"""The Pauli gates X, Y, Z and their algebra."""
import numpy as np

I = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)


def commutator(A, B):
    return A @ B - B @ A


def anticommutator(A, B):
    return A @ B + B @ A


if __name__ == "__main__":
    ket0 = np.array([1, 0], dtype=complex)
    print("X|0> =", (X @ ket0).real, " (bit flip)")
    print("Z|+> =", (Z @ (np.array([1, 1], dtype=complex) / np.sqrt(2))).real, " (phase flip)")

    print("\nEach Pauli squares to the identity:")
    for name, P in [("X", X), ("Y", Y), ("Z", Z)]:
        print(f"  {name}^2 == I :", np.allclose(P @ P, I))

    print("\nXY = iZ :", np.allclose(X @ Y, 1j * Z))
    print("[X, Y] = 2iZ :", np.allclose(commutator(X, Y), 2j * Z))
    print("{X, Y} = 0  :", np.allclose(anticommutator(X, Y), np.zeros((2, 2))))

    print("\nAll Paulis are Hermitian and unitary:")
    for name, P in [("X", X), ("Y", Y), ("Z", Z)]:
        print(f"  {name}: hermitian={np.allclose(P, P.conj().T)} unitary={np.allclose(P @ P.conj().T, I)}")
