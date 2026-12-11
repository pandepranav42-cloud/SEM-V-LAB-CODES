"""Imaginary time evolution cools any state into the ground state."""
import numpy as np
from scipy.linalg import expm

rng = np.random.default_rng(14)


def random_hamiltonian(dim, seed=0):
    r = np.random.default_rng(seed)
    A = r.normal(size=(dim, dim)) + 1j * r.normal(size=(dim, dim))
    return (A + A.conj().T) / 2


def imaginary_time_step(H, state, dtau):
    out = expm(-H * dtau) @ state
    return out / np.linalg.norm(out)


if __name__ == "__main__":
    dim = 8
    H = random_hamiltonian(dim, seed=3)
    exact = np.linalg.eigvalsh(H)
    print(f"exact ground energy = {exact[0]:.8f}")
    print(f"first excited       = {exact[1]:.8f}")
    print(f"gap                 = {exact[1] - exact[0]:.8f}\n")

    v = rng.normal(size=dim) + 1j * rng.normal(size=dim)
    state = v / np.linalg.norm(v)

    dtau = 0.1
    print(f"{'tau':>7s} {'energy':>14s} {'error':>12s}")
    for step in range(0, 121):
        if step % 15 == 0:
            e = float((state.conj() @ H @ state).real)
            print(f"{step * dtau:7.2f} {e:14.8f} {abs(e - exact[0]):12.3e}")
        state = imaginary_time_step(H, state, dtau)

    print("\nexp(-H tau) suppresses every eigenstate by e^{-E tau},")
    print("so the lowest energy component survives -- convergence is")
    print("exponential in the gap: error ~ e^{-(E1-E0) tau}.")
