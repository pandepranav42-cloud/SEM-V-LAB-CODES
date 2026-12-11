"""Bernstein-Vazirani recovers a hidden bitstring in one query."""
import numpy as np

H1 = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)


def hadamard_n(n):
    out = np.array([[1.0 + 0j]])
    for _ in range(n):
        out = np.kron(out, H1)
    return out


def bernstein_vazirani(secret: str) -> str:
    n = len(secret)
    s = int(secret, 2)
    f = lambda x: bin(x & s).count("1") % 2        # f(x) = s . x  (mod 2)

    state = np.zeros(2 ** n, dtype=complex)
    state[0] = 1
    Hn = hadamard_n(n)
    state = Hn @ state
    state = np.diag([(-1.0) ** f(x) for x in range(2 ** n)]) @ state
    state = Hn @ state
    return format(int(np.argmax(np.abs(state) ** 2)), f"0{n}b")


if __name__ == "__main__":
    print("Classically: n queries (one per bit). Quantum: exactly 1.\n")
    for secret in ["1011", "0000", "1111", "101010", "11001100"]:
        found = bernstein_vazirani(secret)
        print(f"  hidden s = {secret:9s} recovered = {found:9s} queries=1  ok={found == secret}")
