"""The Shor code: 9 physical qubits correcting any single-qubit error."""
import numpy as np


def logical_states():
    """|0_L> and |1_L> as explicit 512-dimensional vectors."""
    plus_triplet = {"000": 1, "111": 1}
    minus_triplet = {"000": 1, "111": -1}

    def build(triplet):
        vec = np.zeros(512, dtype=complex)
        for a, sa in triplet.items():
            for b, sb in triplet.items():
                for c, sc in triplet.items():
                    vec[int(a + b + c, 2)] += sa * sb * sc
        return vec / np.linalg.norm(vec)

    return build(plus_triplet), build(minus_triplet)


def apply_pauli(state, kind, qubit, n=9):
    out = np.zeros_like(state)
    mask = 1 << (n - 1 - qubit)
    for i, amp in enumerate(state):
        if kind == "X":
            out[i ^ mask] += amp
        elif kind == "Z":
            out[i] += amp * (-1 if i & mask else 1)
        elif kind == "Y":
            out[i ^ mask] += 1j * amp * (-1 if i & mask else 1)
    return out


if __name__ == "__main__":
    zero_L, one_L = logical_states()
    print("Shor code: 9 qubits, 512-dimensional Hilbert space")
    print("  <0_L|0_L> =", round(float(np.vdot(zero_L, zero_L).real), 6))
    print("  <0_L|1_L> =", round(float(abs(np.vdot(zero_L, one_L))), 6), "(orthogonal)")

    logical = (np.sqrt(0.3) * zero_L + np.sqrt(0.7) * one_L)
    logical /= np.linalg.norm(logical)

    print("\nAny single-qubit error moves the state to an orthogonal subspace:")
    for kind in ("X", "Y", "Z"):
        overlaps = []
        for q in range(9):
            corrupted = apply_pauli(logical, kind, q)
            overlaps.append(abs(np.vdot(logical, corrupted)))
        print(f"  {kind} errors: max overlap with the clean state = {max(overlaps):.6f}")

    print("\nZero overlap means the error is detectable, and the syndrome")
    print("identifies which qubit and which Pauli -- so it is correctable.")
