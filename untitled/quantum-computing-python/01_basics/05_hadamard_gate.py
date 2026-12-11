"""The Hadamard gate creates and destroys superposition."""
import numpy as np

H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
KET0 = np.array([1, 0], dtype=complex)
KET1 = np.array([0, 1], dtype=complex)


def show(label: str, state: np.ndarray) -> None:
    probs = np.abs(state) ** 2
    print(f"{label:18s} amplitudes={np.round(state, 3)}  P={np.round(probs, 3)}")


if __name__ == "__main__":
    show("|0>", KET0)
    show("H|0> = |+>", H @ KET0)
    show("H|1> = |->", H @ KET1)

    # H is its own inverse: applying it twice returns the original state.
    show("HH|0> = |0>", H @ (H @ KET0))
    print("\nH^2 == I :", np.allclose(H @ H, np.eye(2)))

    # Interference: the |1> amplitudes cancel exactly.
    plus = H @ KET0
    back = H @ plus
    print("Destructive interference removes |1>:", np.isclose(abs(back[1]) ** 2, 0.0))
