"""Apply Grover search to a 3-SAT instance."""
import numpy as np

CLAUSES = [(0, 1, -2), (-0 - 1, 1, 2), (0, -1, 2), (-1, -2, 0)]


def make_formula(n_vars: int):
    """(x0 OR x1 OR NOT x2) AND (NOT x0 OR x1) AND (x0 OR NOT x1 OR x2)."""
    def evaluate(assignment: int) -> int:
        bits = [(assignment >> (n_vars - 1 - i)) & 1 for i in range(n_vars)]
        c1 = bits[0] or bits[1] or (not bits[2])
        c2 = (not bits[0]) or bits[1]
        c3 = bits[0] or (not bits[1]) or bits[2]
        return int(bool(c1 and c2 and c3))
    return evaluate


def grover_search(f, n: int):
    N = 2 ** n
    solutions = [x for x in range(N) if f(x)]
    if not solutions:
        return None, 0.0, 0
    k = max(1, int(np.floor(np.pi / 4 * np.sqrt(N / len(solutions)))))

    s = np.ones(N, dtype=complex) / np.sqrt(N)
    state = s.copy()
    for _ in range(k):
        for x in solutions:
            state[x] *= -1
        state = 2 * np.outer(s, s.conj()) @ state - state
    probs = np.abs(state) ** 2
    return int(np.argmax(probs)), float(sum(probs[x] for x in solutions)), k


if __name__ == "__main__":
    n = 3
    f = make_formula(n)
    truth = [x for x in range(2 ** n) if f(x)]
    print("Satisfying assignments (brute force):",
          [format(x, f"0{n}b") for x in truth], "\n")

    best, p, k = grover_search(f, n)
    print(f"Grover used {k} iteration(s)")
    print(f"  most likely outcome = |{format(best, f'0{n}b')}|  satisfies = {bool(f(best))}")
    print(f"  total probability on satisfying assignments = {p:.4f}")
    print(f"\nClassical brute force checks up to {2**n} assignments;")
    print(f"Grover needs about sqrt({2**n}/{len(truth)}) = {np.sqrt(2**n/len(truth)):.1f}.")
