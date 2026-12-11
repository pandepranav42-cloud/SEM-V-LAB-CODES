"""A CHP-style stabiliser simulator: Clifford circuits in polynomial time."""
import numpy as np


class StabiliserSim:
    """Tracks n stabiliser generators as binary (x|z|phase) rows."""

    def __init__(self, n: int):
        self.n = n
        self.x = np.zeros((n, n), dtype=np.int8)
        self.z = np.eye(n, dtype=np.int8)        # start in |0...0>, stabilised by Z_i
        self.r = np.zeros(n, dtype=np.int8)

    def hadamard(self, q):
        self.r ^= (self.x[:, q] & self.z[:, q])
        self.x[:, q], self.z[:, q] = self.z[:, q].copy(), self.x[:, q].copy()

    def phase(self, q):
        self.r ^= (self.x[:, q] & self.z[:, q])
        self.z[:, q] ^= self.x[:, q]

    def cnot(self, c, t):
        self.r ^= self.x[:, c] & self.z[:, t] & (self.x[:, t] ^ self.z[:, c] ^ 1)
        self.x[:, t] ^= self.x[:, c]
        self.z[:, c] ^= self.z[:, t]

    def generators(self):
        out = []
        for i in range(self.n):
            s = "-" if self.r[i] else "+"
            for q in range(self.n):
                xq, zq = self.x[i, q], self.z[i, q]
                s += "I" if not xq and not zq else ("X" if xq and not zq else ("Z" if zq and not xq else "Y"))
            out.append(s)
        return out


if __name__ == "__main__":
    sim = StabiliserSim(3)
    print("initial |000> stabilisers:", sim.generators())

    sim.hadamard(0)
    sim.cnot(0, 1)
    sim.cnot(1, 2)
    print("after GHZ circuit        :", sim.generators())

    print("\nMemory used grows as n^2 bits, not 2^n complex amplitudes:")
    for n in [10, 50, 100, 1000]:
        tableau = 2 * n * n / 8 / 1024
        vector = 2 ** n * 16
        print(f"  n={n:4d}: tableau {tableau:10.1f} KB   state vector {vector:.2e} bytes")

    print("\nGottesman-Knill: H, S and CNOT circuits are classically easy.")
    print("Quantum advantage needs non-Clifford gates such as T.")
