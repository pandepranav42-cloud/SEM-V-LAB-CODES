"""The depolarising channel shrinks the Bloch vector uniformly."""
import numpy as np

X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)


def depolarise(rho, p):
    """With probability p the state is replaced by the maximally mixed state."""
    return (1 - p) * rho + p * np.eye(2) / 2


def bloch(rho):
    return np.array([np.trace(rho @ P).real for P in (X, Y, Z)])


if __name__ == "__main__":
    psi = np.array([np.cos(0.4), np.sin(0.4) * np.exp(1j * 0.9)], dtype=complex)
    rho = np.outer(psi, psi.conj())
    r0 = bloch(rho)
    print(f"initial Bloch vector = {np.round(r0, 3)}  length = {np.linalg.norm(r0):.4f}\n")

    print(f"{'p':>5s} {'|r|':>8s} {'purity':>8s} {'fidelity':>9s}")
    for p in [0, 0.1, 0.25, 0.5, 0.75, 1.0]:
        out = depolarise(rho, p)
        r = bloch(out)
        fid = float((psi.conj() @ out @ psi).real)
        print(f"{p:5.2f} {np.linalg.norm(r):8.4f} {np.trace(out @ out).real:8.4f} {fid:9.4f}")

    print("\nThe Bloch vector shrinks by exactly (1-p); direction is untouched.")
    print("At p=1 every input maps to the centre of the sphere -- all information gone.")

    print("\nRepeated application compounds:")
    rho_n = rho.copy()
    for n in range(1, 6):
        rho_n = depolarise(rho_n, 0.2)
        print(f"  after {n} rounds of p=0.2: |r| = {np.linalg.norm(bloch(rho_n)):.4f} "
              f"(predicted {0.8**n:.4f})")
