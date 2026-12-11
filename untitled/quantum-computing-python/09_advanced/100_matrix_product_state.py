"""Matrix product states: simulate many qubits when entanglement stays low."""
import numpy as np


def state_to_mps(state: np.ndarray, n: int, max_bond: int | None = None):
    """Successive SVDs turn a state vector into a chain of tensors."""
    tensors = []
    remaining = state.reshape(1, -1)
    bond = 1
    for site in range(n - 1):
        remaining = remaining.reshape(bond * 2, -1)
        U, s, Vh = np.linalg.svd(remaining, full_matrices=False)
        keep = len(s) if max_bond is None else min(max_bond, len(s))
        U, s, Vh = U[:, :keep], s[:keep], Vh[:keep]
        tensors.append(U.reshape(bond, 2, keep))
        remaining = np.diag(s) @ Vh
        bond = keep
    tensors.append(remaining.reshape(bond, 2, 1))
    return tensors


def mps_to_state(tensors):
    out = tensors[0]
    for t in tensors[1:]:
        out = np.tensordot(out, t, axes=([-1], [0]))
    return out.reshape(-1)


def max_bond_dimension(tensors):
    return max(t.shape[0] for t in tensors)


if __name__ == "__main__":
    n = 10

    product = np.zeros(2 ** n, dtype=complex); product[0] = 1
    ghz = np.zeros(2 ** n, dtype=complex); ghz[0] = ghz[-1] = 1 / np.sqrt(2)
    rng = np.random.default_rng(9)
    haar = rng.normal(size=2 ** n) + 1j * rng.normal(size=2 ** n)
    haar /= np.linalg.norm(haar)

    print(f"{'state':10s} {'max bond':>9s} {'params':>9s} {'vs 2^n':>9s} {'exact?':>7s}")
    for name, psi in [("product", product), ("GHZ", ghz), ("random", haar)]:
        mps = state_to_mps(psi, n)
        params = sum(t.size for t in mps)
        exact = np.allclose(mps_to_state(mps), psi)
        print(f"{name:10s} {max_bond_dimension(mps):9d} {params:9d} {2**n:9d} {str(exact):>7s}")

    print("\nTruncating the bond dimension is the approximation that makes")
    print("MPS useful -- cheap for low-entanglement states, hopeless for random ones:")
    for chi in [1, 2, 4, 8, 16]:
        approx = mps_to_state(state_to_mps(haar, n, max_bond=chi))
        approx /= np.linalg.norm(approx)
        print(f"  bond {chi:3d}: fidelity with a random state = {abs(np.vdot(haar, approx))**2:.4f}")
