"""BB84: establish a shared secret key using conjugate bases."""
import numpy as np

rng = np.random.default_rng(101)


def bb84(n_bits: int = 2000):
    alice_bits = rng.integers(0, 2, n_bits)
    alice_bases = rng.integers(0, 2, n_bits)      # 0 = Z basis, 1 = X basis
    bob_bases = rng.integers(0, 2, n_bits)

    bob_bits = np.where(alice_bases == bob_bases,
                        alice_bits,                       # same basis -> perfect match
                        rng.integers(0, 2, n_bits))       # different -> random

    kept = alice_bases == bob_bases                       # public basis reconciliation
    return alice_bits[kept], bob_bits[kept], float(kept.mean())


if __name__ == "__main__":
    a_key, b_key, keep_rate = bb84()
    print(f"qubits sent          : 2000")
    print(f"bases matched        : {len(a_key)} ({keep_rate:.1%} -- expected 50%)")
    print(f"keys identical       : {np.array_equal(a_key, b_key)}")
    print(f"error rate           : {np.mean(a_key != b_key):.4f}")
    print(f"\nfinal key (first 40 bits): {''.join(map(str, a_key[:40]))}")

    print("\nWhy it is secure:")
    print("  - Alice picks a random basis Bob cannot predict")
    print("  - measuring in the wrong basis randomises the result")
    print("  - bases are announced only AFTER transmission")
    print("  - an eavesdropper must guess, and guessing leaves detectable errors")
