"""Generalised amplitude amplification from an arbitrary starting state."""
import numpy as np


def amplify(initial: np.ndarray, good: list[int], iterations: int):
    """Q = -A S_0 A^{-1} S_good, implemented directly on the state vector."""
    state = initial.copy()
    history = [float(sum(abs(state[g]) ** 2 for g in good))]
    for _ in range(iterations):
        for g in good:
            state[g] *= -1                                    # mark
        proj = np.vdot(initial, state)
        state = 2 * proj * initial - state                    # reflect about |initial>
        history.append(float(sum(abs(state[g]) ** 2 for g in good)))
    return state, history


if __name__ == "__main__":
    rng = np.random.default_rng(13)
    N = 64
    weights = rng.random(N) + 0.1
    initial = (np.sqrt(weights) / np.linalg.norm(np.sqrt(weights))).astype(complex)

    good = [5, 21]
    a0 = sum(abs(initial[g]) ** 2 for g in good)
    theta = np.arcsin(np.sqrt(a0))
    optimal = int(round((np.pi / 2 - theta) / (2 * theta)))

    print(f"initial success amplitude a = {a0:.4f}")
    print(f"optimal iterations ~ {optimal}\n")

    _, history = amplify(initial, good, iterations=optimal + 4)
    for i, p in enumerate(history):
        star = " <-- optimal" if i == optimal else ""
        print(f"  iter {i:2d}: P(good) = {p:.4f} {'#' * int(p * 40)}{star}")

    print("\nWorks for ANY preparation A, not just a uniform superposition.")
