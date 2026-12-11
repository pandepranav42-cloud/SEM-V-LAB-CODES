"""Build the QFT from Hadamards and controlled phase rotations, then invert it."""
import numpy as np

H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)


def embed(gate, target, n):
    ops = [np.eye(2, dtype=complex)] * n
    ops[target] = gate
    out = ops[0]
    for op in ops[1:]:
        out = np.kron(out, op)
    return out


def controlled_phase(control, target, angle, n):
    dim = 2 ** n
    diag = np.ones(dim, dtype=complex)
    for i in range(dim):
        cb = (i >> (n - 1 - control)) & 1
        tb = (i >> (n - 1 - target)) & 1
        if cb and tb:
            diag[i] = np.exp(1j * angle)
    return np.diag(diag)


def swap_all(n):
    dim = 2 ** n
    U = np.zeros((dim, dim), dtype=complex)
    for i in range(dim):
        bits = format(i, f"0{n}b")[::-1]
        U[int(bits, 2), i] = 1
    return U


def qft_circuit(n: int) -> np.ndarray:
    U = np.eye(2 ** n, dtype=complex)
    for j in range(n):
        U = embed(H, j, n) @ U
        for k in range(j + 1, n):
            U = controlled_phase(k, j, np.pi / 2 ** (k - j), n) @ U
    return swap_all(n) @ U


def qft_matrix(n):
    N = 2 ** n
    j, k = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    return np.exp(2j * np.pi / N) ** (j * k) / np.sqrt(N)


if __name__ == "__main__":
    for n in (2, 3, 4):
        built = qft_circuit(n)
        gates = n + n * (n - 1) // 2
        print(f"n={n}: circuit matches QFT matrix = {np.allclose(built, qft_matrix(n))}  "
              f"({gates} gates vs {4**n} matrix entries)")

    n = 3
    F = qft_circuit(n)
    F_inv = F.conj().T
    print("\nInverse QFT undoes the QFT:", np.allclose(F_inv @ F, np.eye(2 ** n)))
