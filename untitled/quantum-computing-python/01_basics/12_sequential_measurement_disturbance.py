"""Non-commuting observables: measurement order changes the outcome."""
import numpy as np

rng = np.random.default_rng(42)
H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)


def measure_z(state):
    p = np.abs(state) ** 2
    out = rng.choice(2, p=p / p.sum())
    collapsed = np.zeros(2, dtype=complex)
    collapsed[out] = 1.0
    return out, collapsed


def measure_x(state):
    out, collapsed_z = measure_z(H @ state)   # rotate, measure, rotate back
    return out, H @ collapsed_z


if __name__ == "__main__":
    trials = 20000

    # Z then Z again: the second measurement always repeats the first.
    agree = 0
    for _ in range(trials):
        first, s = measure_z(np.array([1, 1], dtype=complex) / np.sqrt(2))
        second, _ = measure_z(s)
        agree += (first == second)
    print(f"Z then Z   : repeat rate = {agree/trials:.3f}  (measurement is repeatable)")

    # Z, then X, then Z: the X measurement destroys the Z information.
    agree = 0
    for _ in range(trials):
        first, s = measure_z(np.array([1, 1], dtype=complex) / np.sqrt(2))
        _, s = measure_x(s)
        third, _ = measure_z(s)
        agree += (first == third)
    print(f"Z then X then Z: repeat rate = {agree/trials:.3f}  (information destroyed)")
    print("\n[X, Z] != 0, so the observables cannot be sharp at the same time.")
