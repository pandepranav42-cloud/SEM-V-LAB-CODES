"""The transverse-field Ising model and its quantum phase transition."""
import numpy as np

X = np.array([[0, 1], [1, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)


def op_on(gate, site, n):
    out = np.array([[1.0 + 0j]])
    for k in range(n):
        out = np.kron(out, gate if k == site else np.eye(2))
    return out


def tfim_hamiltonian(n, J=1.0, h=1.0, periodic=True):
    dim = 2 ** n
    H = np.zeros((dim, dim), dtype=complex)
    pairs = [(i, i + 1) for i in range(n - 1)] + ([(n - 1, 0)] if periodic and n > 2 else [])
    for i, j in pairs:
        H -= J * (op_on(Z, i, n) @ op_on(Z, j, n))
    for i in range(n):
        H -= h * op_on(X, i, n)
    return H


def magnetisation_z(state, n):
    return float(np.mean([ (state.conj() @ op_on(Z, i, n) @ state).real for i in range(n)]))


if __name__ == "__main__":
    n = 6
    print(f"{n}-site transverse-field Ising chain, J = 1\n")
    print(f"{'h':>6s} {'E0/n':>10s} {'gap':>9s} {'<|Mz|>':>9s} {'phase':>12s}")
    for h in [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]:
        H = tfim_hamiltonian(n, h=h)
        vals, vecs = np.linalg.eigh(H)
        gs = vecs[:, 0]
        probs = np.abs(gs) ** 2
        mz = sum(probs[i] * abs(sum(1 if (i >> k) & 1 else -1 for k in range(n)) / n)
                 for i in range(2 ** n))
        phase = "ordered" if h < 1.0 else ("critical" if np.isclose(h, 1.0) else "disordered")
        print(f"{h:6.2f} {vals[0]/n:10.5f} {vals[1]-vals[0]:9.5f} {mz:9.4f} {phase:>12s}")

    print("\nThe gap closes near h/J = 1: the quantum critical point.")
