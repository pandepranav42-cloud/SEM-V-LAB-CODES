"""Energy as an expectation value, and how it is measured on hardware."""
import numpy as np

I = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
PAULI = {"I": I, "X": X, "Y": Y, "Z": Z}


def pauli_string(label: str) -> np.ndarray:
    out = np.array([[1.0 + 0j]])
    for ch in label:
        out = np.kron(out, PAULI[ch])
    return out


def hamiltonian(terms: dict[str, float]) -> np.ndarray:
    return sum(coeff * pauli_string(label) for label, coeff in terms.items())


def expectation(state: np.ndarray, H: np.ndarray) -> float:
    return float((state.conj() @ H @ state).real)


if __name__ == "__main__":
    terms = {"ZZ": 1.0, "XI": 0.5, "IX": 0.5, "YY": -0.3}
    H = hamiltonian(terms)
    print("H =", " + ".join(f"{c}*{p}" for p, c in terms.items()))
    print("Hermitian:", np.allclose(H, H.conj().T))

    eigvals, eigvecs = np.linalg.eigh(H)
    print(f"\nexact ground energy = {eigvals[0]:.6f}")

    rng = np.random.default_rng(4)
    print("\nrandom states always sit above the ground state:")
    for _ in range(5):
        v = rng.normal(size=4) + 1j * rng.normal(size=4)
        v /= np.linalg.norm(v)
        print(f"  <H> = {expectation(v, H):+.4f}")

    print("\nTerm by term on the ground state (this is what a device measures):")
    gs = eigvecs[:, 0]
    total = 0.0
    for label, coeff in terms.items():
        e = expectation(gs, pauli_string(label))
        total += coeff * e
        print(f"  <{label}> = {e:+.4f}  contributes {coeff * e:+.4f}")
    print(f"  sum = {total:.6f}  matches eigenvalue = {np.isclose(total, eigvals[0])}")
