"""Simon's algorithm finds a hidden XOR period with exponential speedup."""
import numpy as np

rng = np.random.default_rng(31)


def simon_sample(s: int, n: int) -> int:
    """One run returns a random y satisfying y . s = 0 (mod 2)."""
    while True:
        y = int(rng.integers(0, 2 ** n))
        if bin(y & s).count("1") % 2 == 0:
            return y


def solve_mod2(rows, n: int):
    """Gaussian elimination over GF(2); return the non-trivial null vector."""
    rows = [r for r in rows if r]
    pivots = {}
    for r in rows:
        cur = r
        for bit, prow in pivots.items():
            if cur >> bit & 1:
                cur ^= prow
        if cur:
            pivots[cur.bit_length() - 1] = cur
    for cand in range(1, 2 ** n):
        if all(bin(cand & row).count("1") % 2 == 0 for row in pivots.values()):
            return cand
    return 0


if __name__ == "__main__":
    for secret_bits in ["110", "1011", "10110"]:
        n = len(secret_bits)
        s = int(secret_bits, 2)
        samples = [simon_sample(s, n) for _ in range(4 * n)]
        found = solve_mod2(samples, n)
        print(f"  hidden s={secret_bits:6s} recovered={format(found, f'0{n}b'):6s} "
              f"measurements={len(samples)}  ok={found == s}")

    print("\nClassical: ~2^(n/2) queries. Quantum: O(n) queries plus linear algebra.")
