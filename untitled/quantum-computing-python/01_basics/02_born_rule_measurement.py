"""The Born rule: probabilities are squared magnitudes of amplitudes."""
import numpy as np

rng = np.random.default_rng(7)


def probabilities(state: np.ndarray) -> np.ndarray:
    return np.abs(state) ** 2


def measure(state: np.ndarray, shots: int = 10000) -> dict[int, int]:
    probs = probabilities(state)
    outcomes = rng.choice(len(state), size=shots, p=probs)
    values, counts = np.unique(outcomes, return_counts=True)
    return dict(zip(values.tolist(), counts.tolist()))


def collapse(state: np.ndarray, outcome: int) -> np.ndarray:
    """State after observing `outcome` (projective measurement)."""
    projected = np.zeros_like(state)
    projected[outcome] = state[outcome]
    return projected / np.linalg.norm(projected)


if __name__ == "__main__":
    psi = np.array([np.sqrt(0.3), np.sqrt(0.7)], dtype=complex)
    print("theoretical P:", np.round(probabilities(psi), 4))

    counts = measure(psi)
    total = sum(counts.values())
    print("empirical  P:", {k: round(v / total, 4) for k, v in sorted(counts.items())})

    print("after measuring 1:", collapse(psi, 1).real)
