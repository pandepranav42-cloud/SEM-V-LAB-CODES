"""The phase-flip code: the bit-flip code conjugated by Hadamards."""
import numpy as np

H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)


def hadamard3():
    return np.kron(np.kron(H, H), H)


def encode(alpha, beta):
    """alpha|+++> + beta|---> protects against Z errors."""
    base = np.zeros(8, dtype=complex)
    base[0b000] = alpha
    base[0b111] = beta
    return hadamard3() @ base


def apply_z(state, qubit, n=3):
    out = state.copy()
    for i in range(len(state)):
        if (i >> (n - 1 - qubit)) & 1:
            out[i] *= -1
    return out


def syndrome(state):
    """Rotate to the X basis, then read parities exactly as in the bit-flip code."""
    rotated = hadamard3() @ state
    support = [i for i, a in enumerate(rotated) if abs(a) > 1e-9]
    bits = [(support[0] >> (2 - q)) & 1 for q in range(3)]
    return bits[0] ^ bits[1], bits[1] ^ bits[2]


TABLE = {(0, 0): None, (1, 0): 0, (1, 1): 1, (0, 1): 2}

if __name__ == "__main__":
    alpha, beta = np.sqrt(0.4), np.sqrt(0.6)
    clean = encode(alpha, beta)
    print(f"logical state: {alpha:.3f}|+++> + {beta:.3f}|--->\n")

    for err in [None, 0, 1, 2]:
        state = clean.copy() if err is None else apply_z(clean.copy(), err)
        s = syndrome(state)
        guess = TABLE[s]
        fixed = state if guess is None else apply_z(state, guess)
        print(f"  Z error on qubit {str(err):4s} -> syndrome {s} -> fix {str(guess):4s} "
              f"-> recovered = {np.allclose(fixed, clean)}")

    print("\nA bit flip is invisible to this code -- it only sees phase errors.")
    print("Concatenating both codes gives the 9-qubit Shor code.")
