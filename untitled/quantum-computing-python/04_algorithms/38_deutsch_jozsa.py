"""Deutsch-Jozsa: one query decides constant vs balanced on n bits."""
import numpy as np

H1 = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)


def hadamard_n(n: int) -> np.ndarray:
    out = np.array([[1.0 + 0j]])
    for _ in range(n):
        out = np.kron(out, H1)
    return out


def phase_oracle(f, n: int) -> np.ndarray:
    """Diagonal oracle with entries (-1)^{f(x)} -- no ancilla needed."""
    return np.diag([(-1.0) ** f(x) for x in range(2 ** n)]).astype(complex)


def deutsch_jozsa(f, n: int) -> str:
    state = np.zeros(2 ** n, dtype=complex)
    state[0] = 1
    Hn = hadamard_n(n)
    state = Hn @ state
    state = phase_oracle(f, n) @ state
    state = Hn @ state
    return "constant" if abs(state[0]) ** 2 > 0.5 else "balanced"


if __name__ == "__main__":
    n = 4
    tests = {
        "always 0": lambda x: 0,
        "always 1": lambda x: 1,
        "parity": lambda x: bin(x).count("1") % 2,
        "first bit": lambda x: (x >> (n - 1)) & 1,
    }
    print(f"n = {n}  (classical worst case: {2**(n-1)+1} queries, quantum: 1)\n")
    for name, f in tests.items():
        values = [f(x) for x in range(2 ** n)]
        truth = "constant" if len(set(values)) == 1 else "balanced"
        got = deutsch_jozsa(f, n)
        print(f"  {name:10s} truth={truth:9s} algorithm={got:9s} ok={truth == got}")
