"""The four maximally entangled two-qubit Bell states."""
import numpy as np

H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)


def prepare(b0: int, b1: int) -> np.ndarray:
    """Bell state from two classical bits: apply X/Z then H, CNOT."""
    q0 = np.array([1, 0], dtype=complex)
    q1 = np.array([1, 0], dtype=complex)
    if b1:
        q1 = X @ q1
    if b0:
        q0 = X @ q0
    state = np.kron(H @ q0, q1)
    return CNOT @ state


NAMES = {(0, 0): "Phi+", (0, 1): "Psi+", (1, 0): "Phi-", (1, 1): "Psi-"}

if __name__ == "__main__":
    bells = {}
    for bits, name in NAMES.items():
        psi = prepare(*bits)
        bells[name] = psi
        terms = " ".join(f"{a.real:+.3f}|{format(i,'02b')}>"
                         for i, a in enumerate(psi) if abs(a) > 1e-9)
        print(f"{name:5s} = {terms}")

    print("\nThe four Bell states form an orthonormal basis:")
    mat = np.array(list(bells.values()))
    print("  gram matrix is identity:", np.allclose(mat @ mat.conj().T, np.eye(4)))

    print("\nEach is maximally entangled: measuring one qubit gives 50/50,")
    print("but the two outcomes are perfectly correlated (or anti-correlated).")
