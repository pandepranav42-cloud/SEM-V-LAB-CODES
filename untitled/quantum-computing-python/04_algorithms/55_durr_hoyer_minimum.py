"""Durr-Hoyer: find the minimum of an unsorted list with O(sqrt(N)) queries."""
import numpy as np

rng = np.random.default_rng(77)


def grover_below_threshold(values: np.ndarray, threshold: float):
    """One Grover round marking every index whose value beats the threshold."""
    N = len(values)
    marked = [i for i, v in enumerate(values) if v < threshold]
    if not marked:
        return None
    k = max(1, int(np.floor(np.pi / 4 * np.sqrt(N / len(marked)))))
    s = np.ones(N, dtype=complex) / np.sqrt(N)
    state = s.copy()
    for _ in range(k):
        for m in marked:
            state[m] *= -1
        state = 2 * np.outer(s, s.conj()) @ state - state
    probs = np.abs(state) ** 2
    return int(rng.choice(N, p=probs / probs.sum())), k


def durr_hoyer(values: np.ndarray, rounds: int = 12):
    best = int(rng.integers(len(values)))
    queries = 1
    for _ in range(rounds):
        out = grover_below_threshold(values, values[best])
        if out is None:
            break
        candidate, k = out
        queries += k
        if values[candidate] < values[best]:
            best = candidate
    return best, queries


if __name__ == "__main__":
    for N in [64, 256, 1024]:
        values = rng.permutation(N).astype(float)
        idx, queries = durr_hoyer(values)
        true_idx = int(np.argmin(values))
        print(f"N={N:5d}  found index {idx:4d} (value {values[idx]:6.1f})  "
              f"true min {values[true_idx]:6.1f}  correct={idx == true_idx}  "
              f"queries~{queries}  sqrt(N)={np.sqrt(N):.0f}")

    print("\nClassical minimum finding needs N-1 comparisons; this needs O(sqrt(N)).")
