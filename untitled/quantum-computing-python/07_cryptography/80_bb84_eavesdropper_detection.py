"""Intercept-resend attack on BB84 and how it is caught."""
import numpy as np

rng = np.random.default_rng(202)


def run(n_bits=4000, eve_fraction=0.0):
    a_bits = rng.integers(0, 2, n_bits)
    a_bases = rng.integers(0, 2, n_bits)
    b_bases = rng.integers(0, 2, n_bits)

    attacked = rng.random(n_bits) < eve_fraction
    e_bases = rng.integers(0, 2, n_bits)

    # Eve measures; if her basis is wrong she randomises and resends a wrong state.
    after_eve = np.where(attacked & (e_bases != a_bases), rng.integers(0, 2, n_bits), a_bits)

    same_basis = a_bases == b_bases
    eve_disturbed = attacked & (e_bases != a_bases)
    b_bits = np.where(same_basis,
                      np.where(eve_disturbed, rng.integers(0, 2, n_bits), after_eve),
                      rng.integers(0, 2, n_bits))

    ak, bk = a_bits[same_basis], b_bits[same_basis]
    return float(np.mean(ak != bk)), len(ak)


if __name__ == "__main__":
    print("Comparing a public sample of the sifted key reveals the attack.\n")
    print(f"{'Eve intercepts':>15s} {'QBER':>8s} {'verdict':>22s}")
    for frac in [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]:
        qber, n = run(eve_fraction=frac)
        verdict = "secure" if qber < 0.05 else "ABORT - eavesdropper"
        print(f"{frac:14.0%} {qber:8.4f} {verdict:>22s}")

    print("\nFull interception gives QBER ~ 25%:")
    print("  Eve picks the wrong basis half the time;")
    print("  when she does, Bob's result is wrong half the time -> 0.5 * 0.5 = 0.25")
    print("\nNo attack can extract information without disturbing the states.")
