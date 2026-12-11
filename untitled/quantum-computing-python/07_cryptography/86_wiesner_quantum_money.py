"""Wiesner's quantum money: unforgeable because of the no-cloning theorem."""
import numpy as np

rng = np.random.default_rng(808)
STATES = {
    (0, 0): np.array([1, 0], dtype=complex),                       # |0>
    (0, 1): np.array([0, 1], dtype=complex),                       # |1>
    (1, 0): np.array([1, 1], dtype=complex) / np.sqrt(2),          # |+>
    (1, 1): np.array([1, -1], dtype=complex) / np.sqrt(2),         # |->
}


def mint(n_qubits=40):
    bases = rng.integers(0, 2, n_qubits)
    bits = rng.integers(0, 2, n_qubits)
    return bases, bits


def verify(bases, bits, presented_states) -> bool:
    for basis, bit, state in zip(bases, bits, presented_states):
        correct = STATES[(basis, bit)]
        if rng.random() > abs(np.vdot(correct, state)) ** 2:
            return False
    return True


def counterfeit(bases, bits):
    """The forger does not know the bases, so must guess one per qubit."""
    forged = []
    for basis, bit in zip(bases, bits):
        guess = int(rng.integers(2))
        measured = bit if guess == basis else int(rng.integers(2))
        forged.append(STATES[(guess, measured)])
    return forged


if __name__ == "__main__":
    bases, bits = mint()
    genuine = [STATES[(b, v)] for b, v in zip(bases, bits)]

    accepted = sum(verify(bases, bits, genuine) for _ in range(200))
    print(f"genuine notes accepted: {accepted}/200")

    forged_ok = sum(verify(bases, bits, counterfeit(bases, bits)) for _ in range(200))
    print(f"forged  notes accepted: {forged_ok}/200")

    print(f"\nPer-qubit chance a forgery survives = 3/4")
    for n in [10, 20, 40, 80]:
        print(f"  {n:3d} qubits -> forgery success = {0.75**n:.3e}")

    print("\nThe bank keeps the secret bases; the holder cannot copy the note")
    print("because measuring an unknown state in the wrong basis destroys it.")
