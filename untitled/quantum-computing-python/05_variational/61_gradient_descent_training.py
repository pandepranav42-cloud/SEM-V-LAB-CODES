"""Train a circuit by plain gradient descent using parameter-shift gradients."""
import numpy as np
from scipy.linalg import expm

Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
H_OBS = 0.6 * np.kron(Z, Z) + 0.4 * np.kron(X, np.eye(2))
CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)


def ry(t): return expm(-1j * t / 2 * Y)


def circuit(params) -> np.ndarray:
    state = np.zeros(4, dtype=complex); state[0] = 1
    state = np.kron(ry(params[0]), ry(params[1])) @ state
    state = CNOT @ state
    state = np.kron(ry(params[2]), ry(params[3])) @ state
    return state


def cost(params) -> float:
    psi = circuit(params)
    return float((psi.conj() @ H_OBS @ psi).real)


def gradient(params) -> np.ndarray:
    g = np.zeros_like(params)
    for i in range(len(params)):
        plus, minus = params.copy(), params.copy()
        plus[i] += np.pi / 2
        minus[i] -= np.pi / 2
        g[i] = (cost(plus) - cost(minus)) / 2
    return g


if __name__ == "__main__":
    exact = float(np.linalg.eigvalsh(H_OBS)[0])
    rng = np.random.default_rng(10)
    params = rng.uniform(0, 2 * np.pi, 4)

    print(f"exact minimum = {exact:.6f}\n")
    lr = 0.4
    for step in range(61):
        if step % 10 == 0:
            print(f"  step {step:3d}  cost = {cost(params):+.6f}  |grad| = {np.linalg.norm(gradient(params)):.4f}")
        params = params - lr * gradient(params)

    print(f"\nfinal cost = {cost(params):.6f}   error = {abs(cost(params) - exact):.2e}")
