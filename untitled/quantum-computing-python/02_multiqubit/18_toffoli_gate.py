"""The Toffoli (CCX) gate makes reversible classical computation possible."""
import numpy as np
from itertools import product

N = 3
DIM = 2 ** N


def toffoli() -> np.ndarray:
    U = np.zeros((DIM, DIM), dtype=complex)
    for i in range(DIM):
        a, b, c = (i >> 2) & 1, (i >> 1) & 1, i & 1
        c_out = c ^ (a & b)          # flip target iff both controls are 1
        j = (a << 2) | (b << 1) | c_out
        U[j, i] = 1
    return U


if __name__ == "__main__":
    CCX = toffoli()
    print("Truth table  (a b c) -> (a b c xor ab):")
    for a, b, c in product([0, 1], repeat=3):
        i = (a << 2) | (b << 1) | c
        j = int(np.argmax(np.abs(CCX @ np.eye(DIM, dtype=complex)[i])))
        print(f"  {a}{b}{c} -> {format(j, '03b')}")

    print("\nUnitary:", np.allclose(CCX @ CCX.conj().T, np.eye(DIM)))
    print("Self-inverse:", np.allclose(CCX @ CCX, np.eye(DIM)))

    print("\nToffoli computes a reversible AND when the target starts at |0>:")
    for a, b in product([0, 1], repeat=2):
        i = (a << 2) | (b << 1) | 0
        j = int(np.argmax(np.abs(CCX @ np.eye(DIM, dtype=complex)[i])))
        print(f"  AND({a},{b}) = {j & 1}")
    print("\nThis is why quantum circuits can run any classical boolean function.")
