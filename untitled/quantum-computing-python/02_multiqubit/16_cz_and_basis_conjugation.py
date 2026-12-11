"""CZ is CNOT viewed in a rotated basis, and it is symmetric in its qubits."""
import numpy as np

H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
CZ = np.diag([1, 1, 1, -1]).astype(complex)
CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
CNOT_REVERSED = np.array([[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]], dtype=complex)


if __name__ == "__main__":
    IH = np.kron(np.eye(2), H)
    print("CZ = (I(x)H) CNOT (I(x)H) :", np.allclose(IH @ CNOT @ IH, CZ))

    print("\nCZ is symmetric under swapping control and target:")
    HI = np.kron(H, np.eye(2))
    print("  (H(x)I) CZ (H(x)I) == reversed CNOT :", np.allclose(HI @ CZ @ HI, CNOT_REVERSED))

    print("\nCZ only ever adds a minus sign to |11>:")
    for i, bits in enumerate(["00", "01", "10", "11"]):
        v = np.zeros(4, dtype=complex); v[i] = 1
        print(f"  CZ|{bits}> = {np.real_if_close(CZ @ v).real.astype(int)}")

    print("\nCZ is diagonal, so it commutes with Z-type gates:")
    ZI = np.kron(np.diag([1, -1]).astype(complex), np.eye(2))
    print("  [CZ, Z(x)I] == 0 :", np.allclose(CZ @ ZI, ZI @ CZ))
