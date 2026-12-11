"""Indexing conventions: which bitstring corresponds to which vector entry."""
import numpy as np


def label(index: int, n: int) -> str:
    return format(index, f"0{n}b")


def state_from_bitstring(bits: str) -> np.ndarray:
    n = len(bits)
    vec = np.zeros(2 ** n, dtype=complex)
    vec[int(bits, 2)] = 1.0
    return vec


def pretty(state: np.ndarray, tol: float = 1e-9) -> str:
    n = int(np.log2(len(state)))
    terms = [f"{amp:+.3f}|{label(i, n)}>" for i, amp in enumerate(state) if abs(amp) > tol]
    return " ".join(terms) if terms else "0"


if __name__ == "__main__":
    n = 3
    print(f"{n} qubits, {2**n} basis states (qubit 0 is the leftmost / most significant bit):")
    for i in range(2 ** n):
        print(f"  index {i} -> |{label(i, n)}>")

    print("\n|101> ->", pretty(state_from_bitstring("101")))

    ghz = (state_from_bitstring("000") + state_from_bitstring("111")) / np.sqrt(2)
    print("GHZ     ->", pretty(ghz))

    uniform = np.ones(2 ** n, dtype=complex) / np.sqrt(2 ** n)
    print("uniform ->", pretty(uniform))
