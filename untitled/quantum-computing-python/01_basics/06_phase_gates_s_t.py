"""Phase gates S and T: rotations about the Z axis that leave |0> alone."""
import numpy as np

H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
S = np.array([[1, 0], [0, 1j]], dtype=complex)
T = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)


def phase_of(state: np.ndarray) -> float:
    """Relative phase between the |1> and |0> amplitudes, in degrees."""
    return np.degrees(np.angle(state[1]) - np.angle(state[0]))


if __name__ == "__main__":
    plus = H @ np.array([1, 0], dtype=complex)
    print(f"|+>      relative phase = {phase_of(plus):6.1f} deg")
    print(f"S|+>     relative phase = {phase_of(S @ plus):6.1f} deg")
    print(f"T|+>     relative phase = {phase_of(T @ plus):6.1f} deg")
    print(f"TT|+>    relative phase = {phase_of(T @ T @ plus):6.1f} deg  (== S)")

    print("\nT^2 == S :", np.allclose(T @ T, S))
    print("S^2 == Z :", np.allclose(S @ S, Z))
    print("T^8 == I :", np.allclose(np.linalg.matrix_power(T, 8), np.eye(2)))
    print("\nPhase gates never change measurement probabilities in the Z basis:")
    print("  P(|+>) =", np.round(np.abs(plus) ** 2, 3), " P(T|+>) =", np.round(np.abs(T @ plus) ** 2, 3))
