"""Encrypting a qubit perfectly with two classical key bits."""
import numpy as np

rng = np.random.default_rng(606)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)


def encrypt(rho, a, b):
    U = np.linalg.matrix_power(X, a) @ np.linalg.matrix_power(Z, b)
    return U @ rho @ U.conj().T


def decrypt(rho, a, b):
    U = np.linalg.matrix_power(Z, b) @ np.linalg.matrix_power(X, a)
    return U @ rho @ U.conj().T


if __name__ == "__main__":
    psi = np.array([np.cos(0.6), np.sin(0.6) * np.exp(1j * 1.1)], dtype=complex)
    rho = np.outer(psi, psi.conj())
    print("original rho =\n", np.round(rho, 3))

    a, b = int(rng.integers(2)), int(rng.integers(2))
    enc = encrypt(rho, a, b)
    dec = decrypt(enc, a, b)
    print(f"\nkey = ({a},{b})")
    print("decryption exact:", np.allclose(dec, rho))

    print("\nAveraged over an unknown key, the ciphertext is maximally mixed:")
    avg = sum(encrypt(rho, i, j) for i in (0, 1) for j in (0, 1)) / 4
    print(np.round(avg, 6))
    print("equals I/2:", np.allclose(avg, np.eye(2) / 2))

    print("\nAn interceptor without the key sees I/2 for EVERY input state,")
    print("so the ciphertext carries exactly zero information.")
    print("2 classical bits per qubit is provably optimal.")
