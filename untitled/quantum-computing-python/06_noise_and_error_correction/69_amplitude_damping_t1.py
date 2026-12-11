"""Amplitude damping models energy loss -- the T1 relaxation process."""
import numpy as np


def amplitude_damping(rho, gamma):
    K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
    return K0 @ rho @ K0.conj().T + K1 @ rho @ K1.conj().T


if __name__ == "__main__":
    excited = np.array([[0, 0], [0, 1]], dtype=complex)

    T1 = 50.0          # microseconds
    dt = 5.0
    print(f"T1 = {T1} us, step = {dt} us\n")
    print(f"{'t (us)':>7s} {'P(excited)':>12s} {'exp(-t/T1)':>12s}")
    rho = excited.copy()
    for step in range(9):
        t = step * dt
        print(f"{t:7.1f} {rho[1,1].real:12.4f} {np.exp(-t / T1):12.4f}")
        rho = amplitude_damping(rho, 1 - np.exp(-dt / T1))

    print("\nThe ground state is a fixed point -- damping only flows |1> -> |0>:")
    ground = np.array([[1, 0], [0, 0]], dtype=complex)
    print("  unchanged:", np.allclose(amplitude_damping(ground, 0.5), ground))

    print("\nSuperpositions lose coherence at half the population rate:")
    plus = np.outer([1, 1], [1, 1]) / 2
    rho = plus.astype(complex)
    for step in range(4):
        print(f"  step {step}: population={rho[1,1].real:.4f}  coherence={abs(rho[0,1]):.4f}")
        rho = amplitude_damping(rho, 0.2)
