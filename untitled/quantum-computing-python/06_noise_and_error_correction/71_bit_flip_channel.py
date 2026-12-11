"""The bit-flip channel and how fidelity decays with repeated exposure."""
import numpy as np

X = np.array([[0, 1], [1, 0]], dtype=complex)


def bit_flip(rho, p):
    return (1 - p) * rho + p * (X @ rho @ X)


def fidelity_pure(psi, rho):
    return float((psi.conj() @ rho @ psi).real)


if __name__ == "__main__":
    ket0 = np.array([1, 0], dtype=complex)
    rho0 = np.outer(ket0, ket0.conj())

    p = 0.1
    print(f"single-round flip probability p = {p}\n")
    print(f"{'rounds':>7s} {'P(0)':>8s} {'fidelity':>9s} {'theory':>9s}")
    rho = rho0.copy()
    for n in range(9):
        theory = (1 + (1 - 2 * p) ** n) / 2
        print(f"{n:7d} {rho[0,0].real:8.4f} {fidelity_pure(ket0, rho):9.4f} {theory:9.4f}")
        rho = bit_flip(rho, p)

    print("\nThe state converges to the 50/50 mixture, never past it.")

    print("\n|+> is an eigenstate of X, so it is immune to bit flips:")
    plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    rp = np.outer(plus, plus.conj())
    print("  unchanged:", np.allclose(bit_flip(rp, 0.4), rp))
    print("\nThis is why error-correcting codes must protect against X and Z both.")
