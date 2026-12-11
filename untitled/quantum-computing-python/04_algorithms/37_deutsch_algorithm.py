"""Deutsch's algorithm: constant or balanced in a single oracle query."""
import numpy as np

H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
HH = np.kron(H, H)

ORACLES = {
    "constant-0": lambda x: 0,
    "constant-1": lambda x: 1,
    "identity":   lambda x: x,
    "negation":   lambda x: 1 - x,
}


def oracle_matrix(f) -> np.ndarray:
    """U_f |x,y> = |x, y xor f(x)>."""
    U = np.zeros((4, 4), dtype=complex)
    for x in (0, 1):
        for y in (0, 1):
            U[(x << 1) | (y ^ f(x)), (x << 1) | y] = 1
    return U


def deutsch(f) -> str:
    state = np.kron(np.array([1, 0], dtype=complex), np.array([0, 1], dtype=complex))
    state = HH @ state
    state = oracle_matrix(f) @ state
    state = np.kron(H, np.eye(2)) @ state
    p_zero = abs(state[0]) ** 2 + abs(state[1]) ** 2
    return "constant" if p_zero > 0.5 else "balanced"


if __name__ == "__main__":
    print("Classically you need 2 queries; Deutsch needs 1.\n")
    for name, f in ORACLES.items():
        truth = "constant" if f(0) == f(1) else "balanced"
        result = deutsch(f)
        print(f"  f = {name:11s} truth={truth:9s} algorithm={result:9s} ok={truth == result}")
