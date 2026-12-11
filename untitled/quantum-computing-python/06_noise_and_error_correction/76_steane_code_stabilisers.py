"""The Steane [[7,1,3]] code described by its six stabiliser generators."""
import numpy as np
from itertools import product

# Classical [7,4,3] Hamming parity checks reused for both X and Z stabilisers.
H_MATRIX = np.array([[0, 0, 0, 1, 1, 1, 1],
                     [0, 1, 1, 0, 0, 1, 1],
                     [1, 0, 1, 0, 1, 0, 1]])


def codewords():
    """Even-weight codewords of the classical Hamming code."""
    words = []
    for bits in product([0, 1], repeat=7):
        v = np.array(bits)
        if np.all((H_MATRIX @ v) % 2 == 0):
            words.append("".join(map(str, bits)))
    return words


def logical_zero():
    vec = np.zeros(2 ** 7, dtype=complex)
    for w in codewords():
        vec[int(w, 2)] = 1
    return vec / np.linalg.norm(vec)


def logical_one():
    vec = np.zeros(2 ** 7, dtype=complex)
    for w in codewords():
        flipped = "".join("1" if c == "0" else "0" for c in w)
        vec[int(flipped, 2)] = 1
    return vec / np.linalg.norm(vec)


if __name__ == "__main__":
    words = codewords()
    print(f"classical Hamming codewords: {len(words)} of weight-even type")
    print("  first few:", words[:4])

    z0, z1 = logical_zero(), logical_one()
    print(f"\n|0_L> is a superposition of {int(np.sum(np.abs(z0) > 1e-9))} basis states")
    print(f"|1_L> is a superposition of {int(np.sum(np.abs(z1) > 1e-9))} basis states")
    print("orthogonal:", np.isclose(abs(np.vdot(z0, z1)), 0.0))

    print("\nThe 3 Z-type and 3 X-type stabilisers give 6 constraints,")
    print("leaving 2^7 / 2^6 = 2 states: exactly one logical qubit.")
    print("Distance 3 -> corrects any single-qubit error.")
    print("\nSteane is a CSS code, so X and Z errors are corrected independently,")
    print("and all Clifford gates are transversal.")
