"""Composing systems with the Kronecker (tensor) product."""
import numpy as np

KET0 = np.array([1, 0], dtype=complex)
KET1 = np.array([0, 1], dtype=complex)
H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
X = np.array([[0, 1], [1, 0]], dtype=complex)


def kron_all(*items):
    out = items[0]
    for item in items[1:]:
        out = np.kron(out, item)
    return out


if __name__ == "__main__":
    print("State spaces multiply, they do not add:")
    for n in range(1, 6):
        print(f"  {n} qubits -> dimension {2**n}")

    psi = kron_all(KET0, KET1, KET0)
    print("\n|010> as a vector of length", len(psi), "with a 1 at index", int(np.argmax(psi.real)))

    both_plus = kron_all(H @ KET0, H @ KET0)
    print("(H|0>) (x) (H|0>) =", np.round(both_plus.real, 3), " -- all four outcomes equally likely")

    # Operators tensor too: acting on qubit 0 only.
    op = np.kron(X, np.eye(2))
    print("\n(X (x) I)|00> = |10> :", np.allclose(op @ kron_all(KET0, KET0), kron_all(KET1, KET0)))
    print("Mixed-product rule (A(x)B)(C(x)D) = AC (x) BD :",
          np.allclose(np.kron(X, H) @ np.kron(H, X), np.kron(X @ H, H @ X)))
