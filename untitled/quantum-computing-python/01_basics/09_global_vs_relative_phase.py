"""Global phase is unobservable; relative phase is physically real."""
import numpy as np

H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)


def probs(state, basis=None):
    if basis is not None:
        state = basis @ state
    return np.round(np.abs(state) ** 2, 4)


if __name__ == "__main__":
    plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    minus = np.array([1, -1], dtype=complex) / np.sqrt(2)

    # A global phase multiplies the whole vector.
    globally_shifted = np.exp(1j * 1.234) * plus
    print("GLOBAL phase e^{i*1.234}|+>")
    print("  Z-basis probs identical:", probs(plus), "vs", probs(globally_shifted))
    print("  X-basis probs identical:", probs(plus, H), "vs", probs(globally_shifted, H))
    print("  -> no measurement can ever distinguish these two states")

    # A relative phase multiplies only one amplitude.
    print("\nRELATIVE phase: |+> vs |-> (sign on the |1> amplitude only)")
    print("  Z-basis probs identical:", probs(plus), "vs", probs(minus))
    print("  X-basis probs DIFFER   :", probs(plus, H), "vs", probs(minus, H))
    print("  -> measuring in the X basis separates them perfectly")

    print("\nDensity matrices make this unambiguous:")
    rho_a = np.outer(plus, plus.conj())
    rho_b = np.outer(globally_shifted, globally_shifted.conj())
    print("  rho(|+>) == rho(e^{i phi}|+>) :", np.allclose(rho_a, rho_b))
