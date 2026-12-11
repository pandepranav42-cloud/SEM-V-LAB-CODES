"""{H, T, CNOT} is universal: search short H/T words to approximate a target."""
import numpy as np
from itertools import product

H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
T = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex)


def distance(U: np.ndarray, V: np.ndarray) -> float:
    """Operator distance that ignores global phase."""
    overlap = np.trace(U.conj().T @ V) / 2
    return float(np.sqrt(max(0.0, 1 - abs(overlap) ** 2)))


def search(target: np.ndarray, max_len: int = 10):
    best, best_word = 1e9, ""
    for length in range(1, max_len + 1):
        for word in product("HT", repeat=length):
            M = np.eye(2, dtype=complex)
            for ch in word:
                M = (H if ch == "H" else T) @ M
            d = distance(M, target)
            if d < best:
                best, best_word = d, "".join(word)
        if best < 1e-9:
            break
    return best_word, best


if __name__ == "__main__":
    targets = {
        "S  = T^2": T @ T,
        "Z  = T^4": np.linalg.matrix_power(T, 4),
        "X  = HZH": H @ np.linalg.matrix_power(T, 4) @ H,
    }
    for name, target in targets.items():
        word, err = search(target, max_len=7)
        print(f"{name:10s} approximated by '{word}'  error={err:.2e}")

    print("\nAdding CNOT to {H, T} gives a universal set for all n-qubit unitaries.")
    print("Solovay-Kitaev guarantees length O(log^c(1/eps)) for accuracy eps.")
