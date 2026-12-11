"""GHZ and W: two inequivalent kinds of three-qubit entanglement."""
import numpy as np


def basis(bits: str) -> np.ndarray:
    v = np.zeros(8, dtype=complex)
    v[int(bits, 2)] = 1
    return v


GHZ = (basis("000") + basis("111")) / np.sqrt(2)
W = (basis("001") + basis("010") + basis("100")) / np.sqrt(3)


def reduced_two_qubit(state: np.ndarray, traced_out: int) -> np.ndarray:
    rho = np.outer(state, state.conj()).reshape(2, 2, 2, 2, 2, 2)
    return np.trace(rho, axis1=traced_out, axis2=traced_out + 3).reshape(4, 4)


def purity(rho): return float(np.trace(rho @ rho).real)


def concurrence(rho) -> float:
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    YY = np.kron(Y, Y)
    eigs = np.linalg.eigvals(rho @ (YY @ rho.conj() @ YY)).real
    lam = np.sqrt(np.clip(np.sort(eigs)[::-1], 0, None))
    return float(max(0.0, lam[0] - lam[1] - lam[2] - lam[3]))


if __name__ == "__main__":
    for name, psi in [("GHZ", GHZ), ("W", W)]:
        rho_ab = reduced_two_qubit(psi, traced_out=2)
        print(f"{name}:")
        print(f"  purity of the remaining pair = {purity(rho_ab):.3f}")
        print(f"  concurrence of the pair      = {concurrence(rho_ab):.3f}")
        print(f"  -> losing one qubit leaves "
              f"{'a separable mixture (all entanglement destroyed)' if concurrence(rho_ab) < 1e-6 else 'the pair still entangled'}")

    print("\nGHZ is fragile but maximally correlated; W is robust to particle loss.")
    print("No sequence of local operations can convert one into the other.")
