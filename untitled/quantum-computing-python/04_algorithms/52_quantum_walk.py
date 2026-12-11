"""Discrete-time quantum walk on a line spreads ballistically, not diffusively."""
import numpy as np

H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)


def quantum_walk(steps: int):
    size = 2 * steps + 1
    state = np.zeros((size, 2), dtype=complex)
    state[steps, 0] = 1 / np.sqrt(2)
    state[steps, 1] = 1j / np.sqrt(2)          # symmetric initial coin

    for _ in range(steps):
        state = state @ H.T                     # flip the coin
        shifted = np.zeros_like(state)
        shifted[:-1, 0] = state[1:, 0]          # coin |0> moves left
        shifted[1:, 1] = state[:-1, 1]          # coin |1> moves right
        state = shifted
    return np.sum(np.abs(state) ** 2, axis=1)


def classical_walk(steps: int):
    p = np.zeros(2 * steps + 1)
    p[steps] = 1.0
    for _ in range(steps):
        p = 0.5 * (np.roll(p, 1) + np.roll(p, -1))
    return p


if __name__ == "__main__":
    steps = 60
    q, c = quantum_walk(steps), classical_walk(steps)
    pos = np.arange(-steps, steps + 1)

    sd_q = np.sqrt(np.sum(q * pos ** 2))
    sd_c = np.sqrt(np.sum(c * pos ** 2))
    print(f"after {steps} steps")
    print(f"  quantum  spread = {sd_q:6.2f}   (grows like t)")
    print(f"  classical spread = {sd_c:6.2f}   (grows like sqrt(t))")
    print(f"  ratio = {sd_q / sd_c:.2f}x\n")

    print("quantum distribution (every 8th site, note the twin peaks at the edges):")
    for i in range(0, len(pos), 8):
        print(f"  x={pos[i]:+4d}  {'#' * int(q[i] * 400)}")
