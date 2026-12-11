"""Any physical channel can be written with Kraus operators."""
import numpy as np


def apply_channel(rho: np.ndarray, kraus: list[np.ndarray]) -> np.ndarray:
    return sum(K @ rho @ K.conj().T for K in kraus)


def is_cptp(kraus: list[np.ndarray], dim: int = 2) -> bool:
    """Completeness: sum_k K_k^dag K_k = I guarantees trace preservation."""
    total = sum(K.conj().T @ K for K in kraus)
    return bool(np.allclose(total, np.eye(dim)))


X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)


def bit_flip(p): return [np.sqrt(1 - p) * np.eye(2), np.sqrt(p) * X]
def depolarising(p): return [np.sqrt(1 - 3 * p / 4) * np.eye(2),
                             np.sqrt(p / 4) * X, np.sqrt(p / 4) * Y, np.sqrt(p / 4) * Z]
def amplitude_damping(g): return [np.array([[1, 0], [0, np.sqrt(1 - g)]], dtype=complex),
                                  np.array([[0, np.sqrt(g)], [0, 0]], dtype=complex)]


if __name__ == "__main__":
    plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    rho = np.outer(plus, plus.conj())

    channels = {"bit flip p=0.2": bit_flip(0.2),
                "depolarising p=0.3": depolarising(0.3),
                "amplitude damping g=0.4": amplitude_damping(0.4)}

    for name, kraus in channels.items():
        out = apply_channel(rho, kraus)
        print(f"{name}")
        print(f"  valid CPTP map: {is_cptp(kraus)}")
        print(f"  trace preserved: {np.isclose(np.trace(out).real, 1.0)}")
        print(f"  purity {np.trace(rho @ rho).real:.3f} -> {np.trace(out @ out).real:.3f}")
        print(f"  rho =\n{np.round(out, 3)}\n")
