"""Any single-qubit unitary decomposes into three Euler rotations."""
import numpy as np
from scipy.linalg import expm
from scipy.stats import unitary_group

Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)


def rz(t): return expm(-1j * t / 2 * Z)
def ry(t): return expm(-1j * t / 2 * Y)


def zyz_decompose(U: np.ndarray):
    """Return (alpha, beta, gamma, delta) with U = e^{i a} Rz(b) Ry(g) Rz(d)."""
    det = np.linalg.det(U)
    alpha = np.angle(det) / 2
    V = U * np.exp(-1j * alpha)          # now det(V) = 1, so V is in SU(2)
    beta_plus_delta = 2 * np.angle(V[1, 1])
    beta_minus_delta = 2 * np.angle(V[1, 0]) if abs(V[1, 0]) > 1e-12 else 0.0
    beta = (beta_plus_delta + beta_minus_delta) / 2
    delta = (beta_plus_delta - beta_minus_delta) / 2
    gamma = 2 * np.arctan2(abs(V[1, 0]), abs(V[0, 0]))
    return alpha, beta, gamma, delta


def rebuild(alpha, beta, gamma, delta):
    return np.exp(1j * alpha) * rz(beta) @ ry(gamma) @ rz(delta)


if __name__ == "__main__":
    rng = np.random.default_rng(3)
    for trial in range(4):
        U = unitary_group.rvs(2, random_state=rng.integers(1 << 30))
        a, b, g, d = zyz_decompose(U)
        ok = np.allclose(rebuild(a, b, g, d), U, atol=1e-8)
        print(f"trial {trial}:  alpha={a:+.3f} beta={b:+.3f} gamma={g:+.3f} delta={d:+.3f}   exact={ok}")
