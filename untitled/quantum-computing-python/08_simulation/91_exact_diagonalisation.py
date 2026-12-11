"""Exact diagonalisation: the benchmark every quantum simulator is judged against."""
import numpy as np
import time

Z = np.array([[1, 0], [0, -1]], dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)


def op_on(gate, site, n):
    out = np.array([[1.0 + 0j]])
    for k in range(n):
        out = np.kron(out, gate if k == site else np.eye(2))
    return out


def build_hamiltonian(n):
    H = np.zeros((2 ** n, 2 ** n), dtype=complex)
    for i in range(n - 1):
        H -= op_on(Z, i, n) @ op_on(Z, i + 1, n)
    for i in range(n):
        H -= 0.8 * op_on(X, i, n)
    return H


if __name__ == "__main__":
    print(f"{'n':>3s} {'dim':>7s} {'memory (MB)':>12s} {'time (s)':>9s} {'E0':>12s}")
    for n in range(2, 11):
        H = build_hamiltonian(n)
        mem = H.nbytes / 1e6
        t0 = time.perf_counter()
        e0 = float(np.linalg.eigvalsh(H)[0])
        dt = time.perf_counter() - t0
        print(f"{n:3d} {2**n:7d} {mem:12.2f} {dt:9.4f} {e0:12.6f}")

    print("\nMemory grows as 4^n for the matrix and 2^n for a state vector.")
    for n in [20, 30, 40, 50]:
        print(f"  n={n}: a state vector alone needs {2**n * 16 / 1e9:,.1f} GB")
    print("\nThat wall at roughly 50 qubits is why quantum hardware matters.")
