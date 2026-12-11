"""Quantum counting estimates HOW MANY solutions exist, without finding them."""
import numpy as np


def count_solutions(N: int, M: int, precision_bits: int = 8):
    """Phase estimation on the Grover operator gives theta, hence M."""
    theta = 2 * np.arcsin(np.sqrt(M / N))       # Grover rotation angle
    phi = theta / (2 * np.pi)

    P = 2 ** precision_bits
    amps = np.array([np.exp(2j * np.pi * phi * k) for k in range(P)]) / np.sqrt(P)
    j, k = np.meshgrid(np.arange(P), np.arange(P), indexing="ij")
    qft_dag = (np.exp(2j * np.pi / P) ** (j * k) / np.sqrt(P)).conj().T
    probs = np.abs(qft_dag @ amps) ** 2

    measured = int(np.argmax(probs))
    theta_est = 2 * np.pi * measured / P
    return N * np.sin(theta_est / 2) ** 2, float(probs[measured])


if __name__ == "__main__":
    N = 256
    print(f"Searching a space of N={N} items.\n")
    print(f"{'true M':>7s} {'estimated M':>13s} {'confidence':>11s}")
    for M in [1, 2, 4, 8, 16, 32, 64]:
        est, conf = count_solutions(N, M)
        print(f"{M:7d} {est:13.2f} {conf:11.3f}")

    print("\nUses:  decide if a solution exists at all (M > 0?)")
    print("       choose the right number of Grover iterations when M is unknown")
