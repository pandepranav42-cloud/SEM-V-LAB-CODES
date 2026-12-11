"""A compact state-vector simulator that applies a list of gate instructions."""
import numpy as np

GATES = {
    "I": np.eye(2, dtype=complex),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
    "H": np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2),
    "S": np.array([[1, 0], [0, 1j]], dtype=complex),
    "T": np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex),
}


class Simulator:
    def __init__(self, n: int):
        self.n = n
        self.state = np.zeros(2 ** n, dtype=complex)
        self.state[0] = 1.0

    def apply(self, name: str, target: int):
        g = GATES[name]
        t = self.state.reshape([2] * self.n)
        t = np.moveaxis(t, target, 0).reshape(2, -1)
        t = (g @ t).reshape([2] * self.n)
        self.state = np.moveaxis(t, 0, target).reshape(-1)
        return self

    def cnot(self, control: int, target: int):
        t = self.state.reshape([2] * self.n)
        t = np.moveaxis(t, [control, target], [0, 1]).copy()
        t[1] = t[1][::-1]            # flip the target axis where control == 1
        self.state = np.moveaxis(t, [0, 1], [control, target]).reshape(-1)
        return self

    def probabilities(self):
        return {format(i, f"0{self.n}b"): float(abs(a) ** 2)
                for i, a in enumerate(self.state) if abs(a) ** 2 > 1e-12}


if __name__ == "__main__":
    sim = Simulator(3)
    sim.apply("H", 0).cnot(0, 1).cnot(1, 2)      # build a GHZ state
    print("GHZ circuit  H(0), CNOT(0,1), CNOT(1,2)")
    for k, v in sim.probabilities().items():
        print(f"  |{k}>  p={v:.3f}")

    sim2 = Simulator(2)
    sim2.apply("H", 0).apply("H", 1).apply("Z", 1).apply("H", 1)
    print("\nH,H then Z,H on qubit 1:")
    for k, v in sim2.probabilities().items():
        print(f"  |{k}>  p={v:.3f}")
