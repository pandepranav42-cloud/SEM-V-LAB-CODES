"""Measuring in the X and Y bases by rotating into the computational basis."""
import numpy as np

rng = np.random.default_rng(11)
H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
S_DAG = np.array([[1, 0], [0, -1j]], dtype=complex)

BASIS_ROTATION = {"Z": np.eye(2, dtype=complex), "X": H, "Y": H @ S_DAG}


def sample(state: np.ndarray, basis: str, shots: int = 20000) -> dict[str, float]:
    rotated = BASIS_ROTATION[basis] @ state
    p = np.abs(rotated) ** 2
    draws = rng.choice(2, size=shots, p=p / p.sum())
    return {"0": float(np.mean(draws == 0)), "1": float(np.mean(draws == 1))}


if __name__ == "__main__":
    states = {
        "|0>": np.array([1, 0], dtype=complex),
        "|+>": np.array([1, 1], dtype=complex) / np.sqrt(2),
        "|+i>": np.array([1, 1j], dtype=complex) / np.sqrt(2),
    }
    print(f"{'state':6s} {'basis':6s} {'P(0)':>7s} {'P(1)':>7s}   interpretation")
    for name, psi in states.items():
        for basis in ("Z", "X", "Y"):
            r = sample(psi, basis)
            tag = "DEFINITE" if max(r.values()) > 0.98 else "random"
            print(f"{name:6s} {basis:6s} {r['0']:7.3f} {r['1']:7.3f}   {tag}")
        print()
    print("Each state is sharp in exactly one basis and maximally uncertain in the others.")
