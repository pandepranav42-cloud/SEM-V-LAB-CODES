"""B92: quantum key distribution using only two non-orthogonal states."""
import numpy as np

rng = np.random.default_rng(404)
KET0 = np.array([1, 0], dtype=complex)
PLUS = np.array([1, 1], dtype=complex) / np.sqrt(2)


def run(n=20000):
    alice_bits = rng.integers(0, 2, n)
    sent = [KET0 if b == 0 else PLUS for b in alice_bits]

    # Bob measures with a POVM that can only ever give a conclusive "not that one".
    bob_choice = rng.integers(0, 2, n)
    conclusive, bob_bits = [], []
    for state, choice in zip(sent, bob_choice):
        # choice 0 -> project onto |->, which is orthogonal to |+>
        # choice 1 -> project onto |1>, which is orthogonal to |0>
        proj = (np.array([1, -1], dtype=complex) / np.sqrt(2)) if choice == 0 else np.array([0, 1], dtype=complex)
        p = abs(np.vdot(proj, state)) ** 2
        hit = rng.random() < p
        conclusive.append(hit)
        bob_bits.append(0 if choice == 0 else 1)

    conclusive = np.array(conclusive)
    bob_bits = np.array(bob_bits)
    return alice_bits[conclusive], bob_bits[conclusive], float(conclusive.mean())


if __name__ == "__main__":
    a, b, rate = run()
    print(f"conclusive detections: {len(a)} of 20000 ({rate:.1%})")
    print(f"keys agree           : {np.array_equal(a, b)}")
    print(f"error rate           : {np.mean(a != b):.4f}")
    print(f"\nkey sample: {''.join(map(str, a[:40]))}")

    print("\nB92 needs only two states instead of BB84's four.")
    print("The cost is a lower key rate: most detections are inconclusive.")
    print(f"  overlap |<0|+>|^2 = {abs(np.vdot(KET0, PLUS))**2:.3f} sets the limit.")
