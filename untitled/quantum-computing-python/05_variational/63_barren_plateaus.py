"""Barren plateaus: gradients vanish exponentially as circuits get wider."""
import numpy as np
from scipy.linalg import expm
from scipy.stats import unitary_group

rng = np.random.default_rng(3)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)


def observable(n: int) -> np.ndarray:
    out = Z
    for _ in range(n - 1):
        out = np.kron(out, np.eye(2))
    return out


def random_layer(n: int) -> np.ndarray:
    return unitary_group.rvs(2 ** n, random_state=int(rng.integers(1 << 30)))


def gradient_sample(n: int, depth: int) -> float:
    """d<Z>/dtheta for one Ry parameter buried in a deep random circuit."""
    obs = observable(n)
    before = np.eye(2 ** n, dtype=complex)
    for _ in range(depth):
        before = random_layer(n) @ before
    after = np.eye(2 ** n, dtype=complex)
    for _ in range(depth):
        after = random_layer(n) @ after

    gen = np.kron(Y, np.eye(2 ** (n - 1)))

    def value(theta):
        state = np.zeros(2 ** n, dtype=complex); state[0] = 1
        state = after @ expm(-1j * theta / 2 * gen) @ before @ state
        return float((state.conj() @ obs @ state).real)

    return (value(np.pi / 2) - value(-np.pi / 2)) / 2


if __name__ == "__main__":
    print(f"{'qubits':>7s} {'var(gradient)':>15s} {'typical |grad|':>16s}")
    for n in range(2, 8):
        grads = [gradient_sample(n, depth=3) for _ in range(120)]
        var = float(np.var(grads))
        print(f"{n:7d} {var:15.3e} {np.sqrt(var):16.3e}")

    print("\nVariance falls roughly like 1/2^n: the landscape becomes flat,")
    print("and gradient-based training stalls. Mitigations: shallow or structured")
    print("ansatze, local cost functions, and smart initialisation.")
