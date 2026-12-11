"""The 3-qubit repetition code corrects any single bit flip."""
import numpy as np

rng = np.random.default_rng(23)


def encode(alpha, beta):
    """alpha|0> + beta|1>  ->  alpha|000> + beta|111>."""
    state = np.zeros(8, dtype=complex)
    state[0b000] = alpha
    state[0b111] = beta
    return state


def apply_x(state, qubit, n=3):
    out = np.zeros_like(state)
    for i, amp in enumerate(state):
        out[i ^ (1 << (n - 1 - qubit))] += amp
    return out


def syndrome(state, n=3):
    """Parity of qubits (0,1) and (1,2) -- reveals the error, not the data."""
    support = [i for i, a in enumerate(state) if abs(a) > 1e-9]
    bits = [[(i >> (n - 1 - q)) & 1 for q in range(n)] for i in support]
    s1 = bits[0][0] ^ bits[0][1]
    s2 = bits[0][1] ^ bits[0][2]
    return s1, s2


SYNDROME_TABLE = {(0, 0): None, (1, 0): 0, (1, 1): 1, (0, 1): 2}

if __name__ == "__main__":
    alpha, beta = np.sqrt(0.3), np.sqrt(0.7)
    clean = encode(alpha, beta)
    print(f"logical state: {alpha:.3f}|000> + {beta:.3f}|111>\n")

    for err in [None, 0, 1, 2]:
        state = clean.copy() if err is None else apply_x(clean.copy(), err)
        s = syndrome(state)
        guess = SYNDROME_TABLE[s]
        fixed = state if guess is None else apply_x(state, guess)
        print(f"  error on qubit {str(err):4s} -> syndrome {s} -> correct qubit {str(guess):4s} "
              f"-> recovered = {np.allclose(fixed, clean)}")

    print("\nTwo simultaneous flips defeat it (as expected for distance 3):")
    broken = apply_x(apply_x(clean.copy(), 0), 1)
    s = syndrome(broken)
    fixed = apply_x(broken, SYNDROME_TABLE[s])
    print(f"  syndrome {s} -> recovered = {np.allclose(fixed, clean)}")
