"""Tracking observables over time, including a two-level revival."""
import numpy as np
from scipy.linalg import expm

X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)


def expectation(state, op):
    return float((state.conj() @ op @ state).real)


if __name__ == "__main__":
    # Detuned driven qubit: H = (delta/2) Z + (omega/2) X
    delta, omega = 1.0, 2.0
    H = delta / 2 * Z + omega / 2 * X
    rabi = np.sqrt(delta ** 2 + omega ** 2)
    print(f"detuning={delta} drive={omega}  generalised Rabi frequency = {rabi:.4f}")
    print(f"max transfer probability = {omega**2 / rabi**2:.4f}\n")

    state0 = np.array([1, 0], dtype=complex)
    print(f"{'t':>6s} {'<X>':>8s} {'<Y>':>8s} {'<Z>':>8s} {'|r|':>7s}")
    for t in np.linspace(0, 2 * np.pi / rabi, 9):
        s = expm(-1j * H * t) @ state0
        x, y, z = (expectation(s, op) for op in (X, Y, Z))
        print(f"{t:6.3f} {x:8.4f} {y:8.4f} {z:8.4f} {np.sqrt(x*x+y*y+z*z):7.4f}")

    print("\nThe Bloch vector keeps unit length: closed-system evolution is a rotation.")
    period = 2 * np.pi / rabi
    s = expm(-1j * H * period) @ state0
    print(f"after one full period |<psi(0)|psi(T)>| = {abs(np.vdot(state0, s)):.6f}")
