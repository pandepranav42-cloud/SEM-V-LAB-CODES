"""Two ways to say how different two quantum states are."""
import numpy as np
from scipy.linalg import sqrtm


def trace_distance(rho, sigma) -> float:
    diff = rho - sigma
    return float(0.5 * np.sum(np.abs(np.linalg.eigvalsh(diff))))


def fidelity(rho, sigma) -> float:
    s = sqrtm(rho)
    inner = sqrtm(s @ sigma @ s)
    return float(np.real(np.trace(inner)) ** 2)


if __name__ == "__main__":
    ket0 = np.outer([1, 0], [1, 0]).astype(complex)
    ket1 = np.outer([0, 1], [0, 1]).astype(complex)
    plus = np.outer([1, 1], [1, 1]).astype(complex) / 2
    mixed = np.eye(2, dtype=complex) / 2

    pairs = [("|0> vs |0>", ket0, ket0), ("|0> vs |1>", ket0, ket1),
             ("|0> vs |+>", ket0, plus), ("|0> vs I/2", ket0, mixed),
             ("|+> vs I/2", plus, mixed)]

    print(f"{'pair':14s} {'trace dist':>11s} {'fidelity':>10s} {'distinguishable':>16s}")
    for name, a, b in pairs:
        td, f = trace_distance(a, b), fidelity(a, b)
        print(f"{name:14s} {td:11.4f} {f:10.4f} {0.5 + td/2:15.1%}")

    print("\nTrace distance = the best possible single-shot guessing advantage.")
    print("Fidelity = 1 means identical; 0 means perfectly distinguishable.")

    print("\nThey bound each other: 1 - sqrt(F) <= D <= sqrt(1 - F)")
    for name, a, b in pairs:
        td, f = trace_distance(a, b), fidelity(a, b)
        lo, hi = 1 - np.sqrt(f), np.sqrt(max(0.0, 1 - f))
        print(f"  {name:14s} {lo:.4f} <= {td:.4f} <= {hi:.4f}  ok={lo - 1e-9 <= td <= hi + 1e-9}")
