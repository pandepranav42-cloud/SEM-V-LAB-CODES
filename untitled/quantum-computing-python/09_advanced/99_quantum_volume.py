"""Quantum volume: a single number combining width, depth and fidelity."""
import numpy as np
from scipy.stats import unitary_group

rng = np.random.default_rng(88)


def heavy_output_probability(n: int, error_rate: float, trials: int = 60) -> float:
    """Fraction of samples landing above the median ideal probability."""
    successes = []
    for _ in range(trials):
        U = unitary_group.rvs(2 ** n, random_state=int(rng.integers(1 << 30)))
        state = U[:, 0]
        ideal = np.abs(state) ** 2
        median = float(np.median(ideal))
        heavy = ideal >= median

        depth = n                                   # square circuit
        fidelity = (1 - error_rate) ** (n * depth)
        noisy = fidelity * ideal + (1 - fidelity) / 2 ** n
        successes.append(float(np.sum(noisy[heavy])))
    return float(np.mean(successes))


if __name__ == "__main__":
    print("A model circuit passes if the heavy output probability exceeds 2/3.\n")
    print(f"{'error/gate':>11s} {'n':>3s} {'HOP':>7s} {'pass':>6s} {'QV':>8s}")
    for error_rate in [0.05, 0.02, 0.01, 0.005, 0.001]:
        largest = 0
        for n in range(2, 9):
            hop = heavy_output_probability(n, error_rate)
            ok = hop > 2 / 3
            if ok:
                largest = n
            print(f"{error_rate:11.3f} {n:3d} {hop:7.4f} {str(ok):>6s} "
                  f"{2**largest if largest else 0:8d}")
        print(f"  -> quantum volume = {2**largest if largest else 0}\n")

    print("QV doubles only when BOTH qubit count and fidelity improve,")
    print("which is why it resists the 'more qubits is better' headline.")
