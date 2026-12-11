"""Apply a small gate to chosen qubits inside a larger register."""
import numpy as np


def embed_single(gate: np.ndarray, target: int, n: int) -> np.ndarray:
    """Place a 1-qubit gate on `target` within an n-qubit register."""
    ops = [np.eye(2, dtype=complex)] * n
    ops[target] = gate
    out = ops[0]
    for op in ops[1:]:
        out = np.kron(out, op)
    return out


def embed_cnot(control: int, target: int, n: int) -> np.ndarray:
    """Build a CNOT between arbitrary (possibly distant) qubits."""
    dim = 2 ** n
    U = np.zeros((dim, dim), dtype=complex)
    for i in range(dim):
        bits = [(i >> (n - 1 - k)) & 1 for k in range(n)]
        if bits[control]:
            bits[target] ^= 1
        j = sum(b << (n - 1 - k) for k, b in enumerate(bits))
        U[j, i] = 1
    return U


if __name__ == "__main__":
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    n = 4

    op = embed_single(X, target=2, n=n)
    print(f"X on qubit 2 of {n}: matrix is {op.shape[0]}x{op.shape[1]}, unitary =",
          np.allclose(op @ op.conj().T, np.eye(2 ** n)))

    start = np.zeros(2 ** n, dtype=complex); start[0] = 1
    out = op @ start
    print("  |0000> ->", f"|{format(int(np.argmax(np.abs(out))), f'0{n}b')}>")

    cx = embed_cnot(control=0, target=3, n=n)
    v = np.zeros(2 ** n, dtype=complex); v[int("1000", 2)] = 1
    print("\nCNOT(0 -> 3): |1000> ->",
          f"|{format(int(np.argmax(np.abs(cx @ v))), f'0{n}b')}>")
    print("  unitary:", np.allclose(cx @ cx.conj().T, np.eye(2 ** n)))
