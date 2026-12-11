"""Teleport an unknown qubit using one Bell pair and two classical bits."""
import numpy as np

rng = np.random.default_rng(99)
H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)


def embed(gate, target, n=3):
    ops = [np.eye(2, dtype=complex)] * n
    ops[target] = gate
    out = ops[0]
    for op in ops[1:]:
        out = np.kron(out, op)
    return out


def cnot(control, target, n=3):
    dim = 2 ** n
    U = np.zeros((dim, dim), dtype=complex)
    for i in range(dim):
        bits = [(i >> (n - 1 - k)) & 1 for k in range(n)]
        if bits[control]:
            bits[target] ^= 1
        U[sum(b << (n - 1 - k) for k, b in enumerate(bits)), i] = 1
    return U


def teleport(psi: np.ndarray):
    state = np.kron(psi, np.array([1, 0, 0, 0], dtype=complex))
    state = embed(H, 1) @ state           # make the Bell pair on qubits 1,2
    state = cnot(1, 2) @ state
    state = cnot(0, 1) @ state            # Alice's Bell measurement
    state = embed(H, 0) @ state

    t = state.reshape(2, 2, 2)
    probs = np.array([[np.sum(np.abs(t[a, b]) ** 2) for b in range(2)] for a in range(2)])
    flat = int(rng.choice(4, p=probs.reshape(-1) / probs.sum()))
    m0, m1 = divmod(flat, 2)

    bob = t[m0, m1] / np.linalg.norm(t[m0, m1])
    if m1:
        bob = X @ bob
    if m0:
        bob = Z @ bob
    return (m0, m1), bob


if __name__ == "__main__":
    for trial in range(5):
        v = rng.normal(size=2) + 1j * rng.normal(size=2)
        psi = v / np.linalg.norm(v)
        (m0, m1), bob = teleport(psi)
        fid = abs(np.vdot(psi, bob)) ** 2
        print(f"trial {trial}: classical bits=({m0},{m1})  fidelity={fid:.10f}")
    print("\nFidelity is always 1: the state moved without ever being measured or copied.")
