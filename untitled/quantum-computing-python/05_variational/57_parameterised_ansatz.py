"""A parameterised circuit: the trainable model of variational algorithms."""
import numpy as np
from scipy.linalg import expm

X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)


def ry(t): return expm(-1j * t / 2 * Y)
def rx(t): return expm(-1j * t / 2 * X)


def ansatz(params: np.ndarray, layers: int = 2) -> np.ndarray:
    """Two qubits, `layers` blocks of (Ry, Ry, CNOT). 2 params per layer."""
    state = np.zeros(4, dtype=complex)
    state[0] = 1
    idx = 0
    for _ in range(layers):
        state = np.kron(ry(params[idx]), ry(params[idx + 1])) @ state
        state = CNOT @ state
        idx += 2
    return state


def n_params(layers: int) -> int:
    return 2 * layers


if __name__ == "__main__":
    rng = np.random.default_rng(6)
    for layers in (1, 2, 3):
        p = rng.uniform(0, 2 * np.pi, n_params(layers))
        state = ansatz(p, layers)
        print(f"layers={layers} params={len(p)}  normalised={np.isclose(np.linalg.norm(state), 1)}")
        print(f"  probabilities = {np.round(np.abs(state) ** 2, 3)}")

    print("\nSweeping one parameter changes the output smoothly:")
    base = np.zeros(4)
    for t in np.linspace(0, np.pi, 6):
        st = ansatz(np.array([t, 0.0, 0.0, 0.0]), layers=2)
        print(f"  theta0={t:4.2f}  P(00)={abs(st[0])**2:.3f}  P(11)={abs(st[3])**2:.3f}")
