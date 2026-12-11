"""The Fredkin (CSWAP) gate: a controlled exchange that conserves bit count."""
import numpy as np
from itertools import product

N = 3
DIM = 2 ** N


def fredkin() -> np.ndarray:
    U = np.zeros((DIM, DIM), dtype=complex)
    for i in range(DIM):
        c, a, b = (i >> 2) & 1, (i >> 1) & 1, i & 1
        a_out, b_out = (b, a) if c else (a, b)
        U[(c << 2) | (a_out << 1) | b_out, i] = 1
    return U


if __name__ == "__main__":
    CSWAP = fredkin()
    print("Truth table (control, a, b):")
    for c, a, b in product([0, 1], repeat=3):
        i = (c << 2) | (a << 1) | b
        j = int(np.argmax(np.abs(CSWAP @ np.eye(DIM, dtype=complex)[i])))
        print(f"  {c}{a}{b} -> {format(j, '03b')}")

    print("\nSelf-inverse:", np.allclose(CSWAP @ CSWAP, np.eye(DIM)))

    print("\nFredkin is conservative: the number of 1s never changes.")
    for i in range(DIM):
        j = int(np.argmax(np.abs(CSWAP @ np.eye(DIM, dtype=complex)[i])))
        assert bin(i).count("1") == bin(j).count("1")
    print("  verified for all", DIM, "basis states")

    print("\nIt is also universal for classical reversible logic, like Toffoli.")
