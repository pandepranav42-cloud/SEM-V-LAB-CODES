"""Grover as a rotation in a 2D plane: the geometry behind sqrt(N)."""
import numpy as np


def exact_probability(N: int, k: int) -> float:
    """After k iterations P(marked) = sin^2((2k+1) theta), sin(theta) = 1/sqrt(N)."""
    theta = np.arcsin(1 / np.sqrt(N))
    return float(np.sin((2 * k + 1) * theta) ** 2)


def simulate(N: int, k: int) -> float:
    s = np.ones(N) / np.sqrt(N)
    state = s.copy()
    for _ in range(k):
        state[0] *= -1
        state = 2 * np.dot(s, state) * s - state
    return float(state[0] ** 2)


if __name__ == "__main__":
    N = 256
    theta = np.arcsin(1 / np.sqrt(N))
    print(f"N={N}  theta = {np.degrees(theta):.3f} deg per half-rotation")
    print(f"optimal k = floor(pi/(4 theta)) = {int(np.floor(np.pi / (4 * theta)))}\n")

    print(f"{'k':>4s} {'formula':>10s} {'simulated':>10s} {'angle':>10s}")
    for k in range(0, 20, 2):
        ang = np.degrees((2 * k + 1) * theta)
        print(f"{k:4d} {exact_probability(N, k):10.4f} {simulate(N, k):10.4f} {ang:9.1f}d")

    print("\nEach iteration rotates the state by 2*theta toward the marked axis.")
    print("Reaching 90 degrees takes ~pi/4*sqrt(N) steps -- the quadratic speedup.")
