"""Measure only some qubits and renormalise the rest."""
import numpy as np

rng = np.random.default_rng(19)


def measure_qubit(state: np.ndarray, qubit: int, n: int):
    """Measure one qubit; return (outcome, probability, post-measurement state)."""
    tensor = state.reshape([2] * n)
    probs = []
    for value in (0, 1):
        sl = [slice(None)] * n
        sl[qubit] = value
        probs.append(float(np.sum(np.abs(tensor[tuple(sl)]) ** 2)))

    outcome = int(rng.choice(2, p=np.array(probs) / sum(probs)))
    keep = np.zeros_like(tensor)
    sl = [slice(None)] * n
    sl[qubit] = outcome
    keep[tuple(sl)] = tensor[tuple(sl)]
    collapsed = keep.reshape(-1)
    return outcome, probs[outcome], collapsed / np.linalg.norm(collapsed)


if __name__ == "__main__":
    n = 3
    ghz = np.zeros(2 ** n, dtype=complex)
    ghz[0] = ghz[-1] = 1 / np.sqrt(2)

    print("GHZ = (|000> + |111>)/sqrt(2)")
    outcome, p, after = measure_qubit(ghz, qubit=0, n=n)
    print(f"measured qubit 0 -> {outcome} with probability {p:.3f}")
    nonzero = [format(i, f"0{n}b") for i, a in enumerate(after) if abs(a) > 1e-9]
    print("remaining state has support on:", nonzero)
    print("-> measuring ONE qubit instantly determined ALL three.")

    print("\nSame experiment on a product state |+++>:")
    plus = np.ones(2 ** n, dtype=complex) / np.sqrt(2 ** n)
    outcome, p, after = measure_qubit(plus, qubit=0, n=n)
    nonzero = [format(i, f"0{n}b") for i, a in enumerate(after) if abs(a) > 1e-9]
    print(f"measured qubit 0 -> {outcome} (p={p:.3f}); others still free:", len(nonzero), "terms")
