"""E91: key distribution whose security rests on a Bell inequality."""
import numpy as np

rng = np.random.default_rng(303)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
SINGLET = np.array([0, 1, -1, 0], dtype=complex) / np.sqrt(2)


def measurement(angle):
    return np.cos(angle) * Z + np.sin(angle) * X


def correlation(a_angle, b_angle):
    op = np.kron(measurement(a_angle), measurement(b_angle))
    return float((SINGLET.conj() @ op @ SINGLET).real)


if __name__ == "__main__":
    alice_angles = [0, np.pi / 4, np.pi / 2]
    bob_angles = [np.pi / 4, np.pi / 2, 3 * np.pi / 4]

    print("Key generation uses the aligned settings (perfect anti-correlation):")
    for a, b in [(np.pi / 4, np.pi / 4), (np.pi / 2, np.pi / 2)]:
        print(f"  a={np.degrees(a):5.1f}d b={np.degrees(b):5.1f}d  E = {correlation(a, b):+.4f}")

    print("\nSecurity check uses the mismatched settings to compute CHSH:")
    a0, a1 = 0.0, np.pi / 2
    b0, b1 = np.pi / 4, -np.pi / 4
    S = (correlation(a0, b0) + correlation(a0, b1)
         + correlation(a1, b0) - correlation(a1, b1))
    print(f"  S = {S:+.4f}   |S| > 2 required, Tsirelson max = {2*np.sqrt(2):.4f}")
    print(f"  Bell violation present: {abs(S) > 2}")

    print("\nIf an eavesdropper entangles with the pair, the state becomes mixed")
    print("and S drops below 2 -- the protocol detects it without trusting the hardware.")
    for p in [1.0, 0.8, 0.7, 0.6, 0.5]:
        print(f"  purity fraction p={p:.1f} -> S ~ {p * 2 * np.sqrt(2):+.4f} "
              f"{'(secure)' if p * 2 * np.sqrt(2) > 2 else '(ABORT)'}")
