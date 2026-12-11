"""A tiny variational quantum classifier trained on a 2D dataset."""
import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize

rng = np.random.default_rng(0)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
ZI = np.kron(Z, np.eye(2))


def ry(t): return expm(-1j * t / 2 * Y)


def feature_map(x):
    """Angle encoding: each feature becomes a rotation angle."""
    s = np.zeros(4, dtype=complex); s[0] = 1
    return np.kron(ry(np.pi * x[0]), ry(np.pi * x[1])) @ s


def model(x, params):
    s = CNOT @ feature_map(x)
    s = np.kron(ry(params[0]), ry(params[1])) @ s
    s = CNOT @ s
    s = np.kron(ry(params[2]), ry(params[3])) @ s
    return float((s.conj() @ ZI @ s).real)


def make_data(n=80):
    X = rng.uniform(-1, 1, size=(n, 2))
    y = np.where(X[:, 0] * X[:, 1] > 0, 1, -1)       # XOR-like, not linearly separable
    return X, y


def loss(params, X, y):
    preds = np.array([model(x, params) for x in X])
    return float(np.mean((preds - y) ** 2))


if __name__ == "__main__":
    X, y = make_data()
    split = 60
    Xtr, ytr, Xte, yte = X[:split], y[:split], X[split:], y[split:]

    p0 = rng.uniform(0, 2 * np.pi, 4)
    print(f"initial training loss = {loss(p0, Xtr, ytr):.4f}")

    res = minimize(loss, p0, args=(Xtr, ytr), method="COBYLA", options={"maxiter": 600})
    acc_tr = np.mean(np.sign([model(x, res.x) for x in Xtr]) == ytr)
    acc_te = np.mean(np.sign([model(x, res.x) for x in Xte]) == yte)

    print(f"final   training loss = {res.fun:.4f}")
    print(f"train accuracy = {acc_tr:.3f}")
    print(f"test  accuracy = {acc_te:.3f}  (baseline for random guessing = 0.5)")
    print("\nThe entangling layer lets 4 parameters separate a non-linear dataset.")
