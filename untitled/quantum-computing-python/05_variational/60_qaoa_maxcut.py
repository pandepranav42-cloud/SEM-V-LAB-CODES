"""QAOA for MaxCut on a small graph."""
import numpy as np
from scipy.optimize import minimize

EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)]
N = 4
DIM = 2 ** N


def cut_value(bits: int) -> int:
    return sum(1 for u, v in EDGES
               if ((bits >> (N - 1 - u)) & 1) != ((bits >> (N - 1 - v)) & 1))


COSTS = np.array([cut_value(i) for i in range(DIM)], dtype=float)


def qaoa_state(params, p: int) -> np.ndarray:
    gammas, betas = params[:p], params[p:]
    state = np.ones(DIM, dtype=complex) / np.sqrt(DIM)
    for layer in range(p):
        state = np.exp(-1j * gammas[layer] * COSTS) * state      # cost unitary
        for q in range(N):                                        # mixer: X on each qubit
            t = state.reshape([2] * N)
            t = np.moveaxis(t, q, 0)
            a, b = t[0].copy(), t[1].copy()
            c, s = np.cos(betas[layer]), -1j * np.sin(betas[layer])
            t[0], t[1] = c * a + s * b, s * a + c * b
            state = np.moveaxis(t, 0, q).reshape(-1)
    return state


def objective(params, p):
    probs = np.abs(qaoa_state(params, p) ** 2)
    return -float(np.sum(probs * COSTS))


if __name__ == "__main__":
    best = COSTS.max()
    print(f"graph edges {EDGES}")
    print(f"optimal cut (brute force) = {best:.0f}")
    print(f"random guessing average   = {COSTS.mean():.3f}\n")

    rng = np.random.default_rng(1)
    for p in (1, 2, 3):
        res = min((minimize(objective, rng.uniform(0, np.pi, 2 * p), args=(p,), method="COBYLA")
                   for _ in range(6)), key=lambda r: r.fun)
        probs = np.abs(qaoa_state(res.x, p)) ** 2
        print(f"p={p}:  <cut> = {-res.fun:.4f}   ratio = {-res.fun / best:.4f}   "
              f"P(optimal) = {probs[COSTS == best].sum():.4f}")

    print("\nDeeper circuits approach the true optimum (p -> inf is exact).")
