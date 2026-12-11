"""Why no unitary can copy an unknown quantum state."""
import numpy as np

H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)


def attempt_clone(state: np.ndarray) -> np.ndarray:
    """CNOT copies basis states -- the obvious 'cloning' attempt."""
    return CNOT @ np.kron(state, np.array([1, 0], dtype=complex))


if __name__ == "__main__":
    print("CNOT does copy computational basis states:")
    for bits, label in [((1, 0), "|0>"), ((0, 1), "|1>")]:
        psi = np.array(bits, dtype=complex)
        out = attempt_clone(psi)
        want = np.kron(psi, psi)
        print(f"  {label}: cloned correctly = {np.allclose(out, want)}")

    print("\nBut it fails on a superposition:")
    plus = H @ np.array([1, 0], dtype=complex)
    out = attempt_clone(plus)
    want = np.kron(plus, plus)
    print("  got      ", np.round(out.real, 3), "  (this is a Bell state)")
    print("  wanted   ", np.round(want.real, 3), "  (|+>|+>)")
    print("  equal?   ", np.allclose(out, want))

    print("\nThe proof in one line: a cloner U must satisfy")
    print("  <a|b> = <a|b>^2   for all states, which forces <a|b> in {0, 1}.")
    for ov in [0.0, 0.25, 0.5, 1 / np.sqrt(2), 1.0]:
        print(f"  <a|b>={ov:.4f} -> consistent: {np.isclose(ov, ov**2)}")
    print("\nSo only mutually orthogonal (or identical) states can be copied.")
