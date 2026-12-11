"""SPSA: a 2-evaluation-per-step optimiser built for noisy quantum hardware."""
import numpy as np
from scipy.linalg import expm

rng = np.random.default_rng(21)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
H_OBS = np.kron(Z, Z) + 0.5 * np.kron(Z, np.eye(2))
CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)


def ry(t): return expm(-1j * t / 2 * Y)


def noisy_cost(params, shot_noise=0.02) -> float:
    state = np.zeros(4, dtype=complex); state[0] = 1
    state = np.kron(ry(params[0]), ry(params[1])) @ state
    state = CNOT @ state
    state = np.kron(ry(params[2]), ry(params[3])) @ state
    clean = float((state.conj() @ H_OBS @ state).real)
    return clean + rng.normal(0, shot_noise)


def spsa(cost, dim, iterations=300, a=0.2, c=0.1):
    theta = rng.uniform(0, 2 * np.pi, dim)
    history = []
    for k in range(1, iterations + 1):
        ak, ck = a / k ** 0.602, c / k ** 0.101
        delta = rng.choice([-1, 1], size=dim)       # one random direction
        g = (cost(theta + ck * delta) - cost(theta - ck * delta)) / (2 * ck) * delta
        theta = theta - ak * g
        history.append(cost(theta))
    return theta, history


if __name__ == "__main__":
    exact = float(np.linalg.eigvalsh(H_OBS)[0])
    theta, history = spsa(noisy_cost, dim=4)

    print(f"exact minimum = {exact:.4f}")
    print(f"SPSA result   = {noisy_cost(theta, 0.0):.4f}\n")
    print("convergence:")
    for i in range(0, 300, 30):
        print(f"  iter {i:3d}  cost ~ {np.mean(history[i:i+30]):+.4f}")

    print("\nSPSA uses 2 circuit evaluations per step regardless of parameter count,")
    print("versus 2*n for the parameter-shift rule -- decisive for large models.")
