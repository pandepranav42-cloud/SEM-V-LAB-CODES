"""Quantum phase estimation reads an eigenvalue into a counting register."""
import numpy as np


def qft_dagger(n):
    N = 2 ** n
    j, k = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    return (np.exp(2j * np.pi / N) ** (j * k) / np.sqrt(N)).conj().T


def phase_estimation(phi: float, counting_qubits: int):
    """Estimate phi in U|psi> = e^{2 pi i phi}|psi> using `counting_qubits` bits."""
    N = 2 ** counting_qubits
    # After the controlled powers, the counting register holds sum_k e^{2 pi i phi k}|k>
    register = np.array([np.exp(2j * np.pi * phi * k) for k in range(N)], dtype=complex) / np.sqrt(N)
    register = qft_dagger(counting_qubits) @ register
    probs = np.abs(register) ** 2
    best = int(np.argmax(probs))
    return best / N, float(probs[best]), probs


if __name__ == "__main__":
    print("Estimating phi with increasing register size (true phi = 0.375 = 3/8):\n")
    for m in range(2, 8):
        est, p, _ = phase_estimation(0.375, m)
        print(f"  {m} counting qubits -> phi ~ {est:.5f}  (p={p:.3f}, resolution 1/{2**m})")

    print("\nA phase that is not a dyadic rational spreads over nearby outcomes:")
    est, p, probs = phase_estimation(1 / 3, 5)
    print(f"  true 1/3 = 0.3333 -> best estimate {est:.4f} with p={p:.3f}")
    top = np.argsort(probs)[::-1][:4]
    for idx in top:
        print(f"    {idx}/32 = {idx/32:.4f}  p={probs[idx]:.3f}")
