"""Magic states: how a T gate is injected into a Clifford-only machine."""
import numpy as np

H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
S = np.array([[1, 0], [0, 1j]], dtype=complex)
T = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)


def t_state():
    """|A> = T|+> -- the magic resource that cannot be made by Cliffords."""
    return T @ (H @ np.array([1, 0], dtype=complex))


def bloch(state):
    rho = np.outer(state, state.conj())
    return np.array([np.trace(rho @ P).real for P in (X, np.array([[0, -1j], [1j, 0]]), Z)])


def stabiliser_octahedron_distance(state):
    """Distance from the Clifford-reachable octahedron (|x|+|y|+|z| <= 1)."""
    return float(np.sum(np.abs(bloch(state))) - 1)


if __name__ == "__main__":
    magic = t_state()
    print("magic state |A> = T|+>")
    print(f"  Bloch vector = {np.round(bloch(magic), 4)}")
    print(f"  L1 norm = {np.sum(np.abs(bloch(magic))):.4f}  (> 1 means outside the octahedron)")
    print(f"  magic measure = {stabiliser_octahedron_distance(magic):.4f}\n")

    print("stabiliser states all sit at the octahedron vertices:")
    for name, st in [("|0>", np.array([1, 0], dtype=complex)),
                     ("|+>", H @ np.array([1, 0], dtype=complex)),
                     ("|+i>", S @ H @ np.array([1, 0], dtype=complex))]:
        print(f"  {name:5s} L1 = {np.sum(np.abs(bloch(st))):.4f}  magic = {stabiliser_octahedron_distance(st):+.4f}")

    print("\nGate teleportation injects the T gate using only Cliffords plus |A>.")
    print("Distillation turns many noisy magic states into one clean one:")
    for p_in in [0.1, 0.05, 0.02, 0.01]:
        p_out = 35 * p_in ** 3           # 15-to-1 distillation scaling
        print(f"  input error {p_in:.3f} -> output error {p_out:.2e}  "
              f"(improvement {p_in/p_out:.0f}x)")
    print("\nMagic state factories dominate the cost of fault-tolerant machines.")
