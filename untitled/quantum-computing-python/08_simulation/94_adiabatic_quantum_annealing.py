"""Adiabatic evolution: drag the ground state from an easy H to a hard one."""
import numpy as np
from scipy.linalg import expm

X = np.array([[0, 1], [1, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)


def op_on(gate, site, n):
    out = np.array([[1.0 + 0j]])
    for k in range(n):
        out = np.kron(out, gate if k == site else np.eye(2))
    return out


def problem_hamiltonian(n):
    """Ising cost whose ground state encodes an optimisation answer."""
    H = np.zeros((2 ** n, 2 ** n), dtype=complex)
    for i in range(n - 1):
        H += op_on(Z, i, n) @ op_on(Z, i + 1, n)
    H += 0.5 * op_on(Z, 0, n)
    return H


def driver_hamiltonian(n):
    return -sum(op_on(X, i, n) for i in range(n))


def anneal(n, total_time, steps=400):
    Hd, Hp = driver_hamiltonian(n), problem_hamiltonian(n)
    state = np.ones(2 ** n, dtype=complex) / np.sqrt(2 ** n)   # ground state of Hd
    dt = total_time / steps
    for k in range(steps):
        s = (k + 0.5) / steps
        H = (1 - s) * Hd + s * Hp
        state = expm(-1j * H * dt) @ state
    target = np.linalg.eigh(Hp)[1][:, 0]
    return float(abs(np.vdot(target, state)) ** 2)


if __name__ == "__main__":
    n = 4
    Hp = problem_hamiltonian(n)
    vals = np.linalg.eigvalsh(Hp)
    print(f"problem ground energy = {vals[0]:.4f}, gap to first excited = {vals[1]-vals[0]:.4f}\n")

    print(f"{'anneal time':>12s} {'success probability':>21s}")
    for T in [0.5, 1, 2, 5, 10, 25, 50]:
        print(f"{T:12.1f} {anneal(n, T):21.4f}")

    print("\nThe adiabatic theorem: go slowly compared to 1/gap^2 and you stay")
    print("in the ground state. Rushing produces diabatic transitions and errors.")
