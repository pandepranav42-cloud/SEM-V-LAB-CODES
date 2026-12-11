"""The quantum Fourier transform as a unitary matrix."""
import numpy as np


def qft_matrix(n: int) -> np.ndarray:
    N = 2 ** n
    omega = np.exp(2j * np.pi / N)
    j, k = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    return omega ** (j * k) / np.sqrt(N)


if __name__ == "__main__":
    n = 3
    F = qft_matrix(n)
    N = 2 ** n

    print(f"QFT on {n} qubits is a {N}x{N} unitary")
    print("  unitary:", np.allclose(F @ F.conj().T, np.eye(N)))

    e0 = np.zeros(N, dtype=complex); e0[0] = 1
    print("\nQFT|0> = uniform superposition:", np.allclose(F @ e0, np.ones(N) / np.sqrt(N)))

    print("\nQFT maps a periodic state to a peaked one:")
    period = 2
    v = np.array([1.0 if x % period == 0 else 0.0 for x in range(N)], dtype=complex)
    v /= np.linalg.norm(v)
    out = F @ v
    for i, amp in enumerate(out):
        p = abs(amp) ** 2
        if p > 1e-9:
            print(f"  |{format(i, f'0{n}b')}>  p={p:.3f} {'#' * int(p * 40)}")
    print("  peaks appear at multiples of N/period =", N // period)

    print("\nClassical FFT needs O(N log N) ops; QFT needs O(log^2 N) gates.")
