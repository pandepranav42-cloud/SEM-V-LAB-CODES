"""Map a pure qubit state onto Bloch sphere angles and Cartesian coordinates."""
import numpy as np

X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)


def bloch_vector(state: np.ndarray) -> np.ndarray:
    """Expectation values (<X>, <Y>, <Z>) -- a point on the unit sphere."""
    state = state / np.linalg.norm(state)
    return np.array([np.vdot(state, P @ state).real for P in (X, Y, Z)])


def angles(state: np.ndarray) -> tuple[float, float]:
    """Return (theta, phi) with |psi> = cos(theta/2)|0> + e^{i phi} sin(theta/2)|1>."""
    x, y, z = bloch_vector(state)
    theta = np.arccos(np.clip(z, -1.0, 1.0))
    phi = np.arctan2(y, x)
    return theta, phi


if __name__ == "__main__":
    states = {
        "|0>": np.array([1, 0], dtype=complex),
        "|1>": np.array([0, 1], dtype=complex),
        "|+>": np.array([1, 1], dtype=complex) / np.sqrt(2),
        "|->": np.array([1, -1], dtype=complex) / np.sqrt(2),
        "|+i>": np.array([1, 1j], dtype=complex) / np.sqrt(2),
    }
    for name, psi in states.items():
        v = bloch_vector(psi)
        th, ph = angles(psi)
        print(f"{name:5s} bloch=({v[0]:+.2f},{v[1]:+.2f},{v[2]:+.2f})  "
              f"theta={np.degrees(th):6.1f}d  phi={np.degrees(ph):7.1f}d  |r|={np.linalg.norm(v):.3f}")
