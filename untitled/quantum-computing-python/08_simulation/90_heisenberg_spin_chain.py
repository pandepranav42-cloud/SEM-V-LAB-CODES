"""The Heisenberg model: an isotropic spin chain with conserved magnetisation."""
import numpy as np

X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)


def op_on(gate, site, n):
    out = np.array([[1.0 + 0j]])
    for k in range(n):
        out = np.kron(out, gate if k == site else np.eye(2))
    return out


def heisenberg(n, J=1.0):
    dim = 2 ** n
    H = np.zeros((dim, dim), dtype=complex)
    for i in range(n - 1):
        for P in (X, Y, Z):
            H += J * (op_on(P, i, n) @ op_on(P, i + 1, n))
    return H


def total_sz(n):
    return sum(op_on(Z, i, n) for i in range(n)) / 2


if __name__ == "__main__":
    for n in (2, 4, 6):
        H = heisenberg(n)
        vals, vecs = np.linalg.eigh(H)
        Sz = total_sz(n)
        gs = vecs[:, 0]
        sz = float((gs.conj() @ Sz @ gs).real)
        print(f"n={n}: E0 = {vals[0]:+.6f}  E0/n = {vals[0]/n:+.6f}  "
              f"<Sz> = {sz:+.4f}  degeneracy = {int(np.sum(np.isclose(vals, vals[0])))}")

    n = 4
    H = heisenberg(n)
    Sz = total_sz(n)
    print(f"\nTotal Sz is conserved: [H, Sz] = 0 ->",
          np.allclose(H @ Sz, Sz @ H))

    vals, vecs = np.linalg.eigh(H)
    print("\nlowest levels and their Sz sector:")
    for k in range(6):
        v = vecs[:, k]
        print(f"  E={vals[k]:+.4f}  Sz={float((v.conj() @ Sz @ v).real):+.2f}")

    print("\nThe antiferromagnetic ground state is a total-spin singlet.")
