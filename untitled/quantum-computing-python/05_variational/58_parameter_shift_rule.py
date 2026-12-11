"""Exact analytic gradients of a quantum circuit via the parameter-shift rule."""
import numpy as np
from scipy.linalg import expm

Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)


def ry(t): return expm(-1j * t / 2 * Y)


def circuit_expectation(theta: float) -> float:
    state = ry(theta) @ np.array([1, 0], dtype=complex)
    return float((state.conj() @ Z @ state).real)


def parameter_shift(theta: float) -> float:
    """df/dtheta = [f(theta + pi/2) - f(theta - pi/2)] / 2 -- exact, not approximate."""
    return (circuit_expectation(theta + np.pi / 2)
            - circuit_expectation(theta - np.pi / 2)) / 2


def finite_difference(theta: float, eps: float = 1e-5) -> float:
    return (circuit_expectation(theta + eps) - circuit_expectation(theta - eps)) / (2 * eps)


def analytic(theta: float) -> float:
    return -np.sin(theta)        # since <Z> = cos(theta)


if __name__ == "__main__":
    print(f"{'theta':>7s} {'<Z>':>9s} {'shift rule':>12s} {'finite diff':>12s} {'exact':>9s}")
    for theta in np.linspace(0, 2 * np.pi, 9):
        print(f"{theta:7.3f} {circuit_expectation(theta):9.5f} "
              f"{parameter_shift(theta):12.5f} {finite_difference(theta):12.5f} {analytic(theta):9.5f}")

    errs = [abs(parameter_shift(t) - analytic(t)) for t in np.linspace(0, 2 * np.pi, 50)]
    print(f"\nmax error of the shift rule: {max(errs):.2e}  (exact up to float precision)")
    print("It works on real hardware because it only needs circuit evaluations.")
