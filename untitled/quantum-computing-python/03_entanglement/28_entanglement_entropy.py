"""Von Neumann entropy of the reduced state quantifies entanglement."""
import numpy as np


def partial_trace_a(rho: np.ndarray) -> np.ndarray:
    return np.trace(rho.reshape(2, 2, 2, 2), axis1=1, axis2=3)


def von_neumann_entropy(rho: np.ndarray) -> float:
    vals = np.linalg.eigvalsh(rho).real
    vals = vals[vals > 1e-12]
    return float(-np.sum(vals * np.log2(vals)))


def entanglement_entropy(state: np.ndarray) -> float:
    return von_neumann_entropy(partial_trace_a(np.outer(state, state.conj())))


if __name__ == "__main__":
    print("A state cos(t)|00> + sin(t)|11> swept from product to maximally entangled:\n")
    print(f"{'theta':>8s} {'amplitudes':>22s} {'S(rho_A)':>10s}")
    for frac in np.linspace(0, 0.5, 9):
        t = frac * np.pi
        psi = np.array([np.cos(t), 0, 0, np.sin(t)], dtype=complex)
        if np.linalg.norm(psi) < 1e-12:
            continue
        psi /= np.linalg.norm(psi)
        S = entanglement_entropy(psi)
        bar = "#" * int(round(S * 30))
        print(f"{np.degrees(t):7.1f}d  ({np.cos(t):.3f}, {np.sin(t):.3f})      {S:7.4f} {bar}")

    print("\nS = 0 for product states, S = 1 bit for a Bell state (the maximum for 2 qubits).")
