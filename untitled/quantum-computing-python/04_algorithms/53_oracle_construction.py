"""Two ways to encode a boolean function: bit-flip oracle vs phase oracle."""
import numpy as np


def bit_oracle(f, n: int) -> np.ndarray:
    """U|x>|y> = |x>|y xor f(x)> on n+1 qubits."""
    dim = 2 ** (n + 1)
    U = np.zeros((dim, dim), dtype=complex)
    for x in range(2 ** n):
        for y in (0, 1):
            U[(x << 1) | (y ^ f(x)), (x << 1) | y] = 1
    return U


def phase_oracle(f, n: int) -> np.ndarray:
    """U|x> = (-1)^{f(x)}|x> on n qubits."""
    return np.diag([(-1.0) ** f(x) for x in range(2 ** n)]).astype(complex)


if __name__ == "__main__":
    n = 3
    f = lambda x: 1 if x in (2, 5) else 0

    Ub, Up = bit_oracle(f, n), phase_oracle(f, n)
    print("bit oracle   :", Ub.shape, "unitary =", np.allclose(Ub @ Ub.conj().T, np.eye(Ub.shape[0])))
    print("phase oracle :", Up.shape, "unitary =", np.allclose(Up @ Up.conj().T, np.eye(Up.shape[0])))

    print("\nPhase kickback: feeding |-> into the bit oracle produces the phase oracle.")
    minus = np.array([1, -1], dtype=complex) / np.sqrt(2)
    ok = True
    for x in range(2 ** n):
        inp = np.zeros(2 ** n, dtype=complex); inp[x] = 1
        out = Ub @ np.kron(inp, minus)
        expected = np.kron(((-1.0) ** f(x)) * inp, minus)
        ok &= np.allclose(out, expected)
    print("  verified for all inputs:", ok)

    print("\nMarked items:", [x for x in range(2 ** n) if f(x)])
    print("Phase oracle diagonal:", np.diag(Up).real.astype(int))
