"""Measure how much of Hilbert space an ansatz can actually reach."""
import numpy as np
from scipy.linalg import expm

rng = np.random.default_rng(15)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)


def ry(t): return expm(-1j * t / 2 * Y)


def shallow(params):
    s = np.zeros(4, dtype=complex); s[0] = 1
    return np.kron(ry(params[0]), ry(params[1])) @ s          # no entanglement


def entangling(params):
    s = np.zeros(4, dtype=complex); s[0] = 1
    s = np.kron(ry(params[0]), ry(params[1])) @ s
    s = CNOT @ s
    return np.kron(ry(params[2]), ry(params[3])) @ s


def haar_fidelity_histogram(sampler, n_params, samples=4000, bins=12):
    fids = []
    for _ in range(samples):
        a = sampler(rng.uniform(0, 2 * np.pi, n_params))
        b = sampler(rng.uniform(0, 2 * np.pi, n_params))
        fids.append(abs(np.vdot(a, b)) ** 2)
    hist, edges = np.histogram(fids, bins=bins, range=(0, 1), density=True)
    return hist, edges, float(np.mean(fids))


if __name__ == "__main__":
    # For Haar-random states in dimension d, P(F) = (d-1)(1-F)^{d-2}.
    d = 4
    for name, sampler, k in [("product only", shallow, 2), ("with CNOT", entangling, 4)]:
        hist, edges, mean_f = haar_fidelity_histogram(sampler, k)
        centres = (edges[:-1] + edges[1:]) / 2
        haar = (d - 1) * (1 - centres) ** (d - 2)
        kl = float(np.sum(np.where(hist > 0, hist * np.log(hist / np.maximum(haar, 1e-12)), 0)) * np.diff(edges)[0])
        print(f"{name:14s} mean fidelity={mean_f:.4f}  KL from Haar={kl:+.4f}")

    print(f"\nHaar reference mean fidelity for d={d}: {1/d:.4f}")
    print("Lower KL means the ansatz covers Hilbert space more uniformly.")
    print("Entangling gates are what buy that coverage.")
