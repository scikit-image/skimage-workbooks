"""Compare two starts of a restarted Lanczos bidiagonalization, in NumPy.

Usage: python thick_start.py thick_start.json

`from_left` starts from A @ x, with a random x, as PROPACK does. B is lower
bidiagonal. `from_right` starts from a random right vector, as in Stoll (2012).
B is upper bidiagonal. Both use a thick restart and full reorthogonalization.
The workbook on_propack_thick_restart.md reads the JSON file. This is not the
code of PROPACK.
"""
import json
import sys
from pathlib import Path

import numpy as np

EPS = np.finfo(float).eps
K, SIZE, RESTARTS = 3, 30, 300


def num_keep(theta, converged):
    """Return the number of vectors to keep, as `dnum_keep` in the branch."""
    d = len(theta)
    limit = min((3 * d + 2 * converged) // 5, d - 2)
    q = np.arange(K, limit + 1)
    gap = np.maximum(theta[d - 1 - q]**2 - theta[d - K]**2, 0)
    return int(q[np.argmax((d - q) * np.sqrt(gap))])


def normalized(x, basis, norm, rng):
    """Remove `basis` from x; return the vector with length 1, and its length.

    If only rounding errors remain, return a random vector, and 0.
    """
    for _ in range(2):
        x = x - basis @ (basis.T @ x)
    length = np.linalg.norm(x)
    if length > np.sqrt(len(x)) * EPS * norm:
        return x / length, length
    x = rng.standard_normal(len(x))
    for _ in range(3):
        x = x - basis @ (basis.T @ x)
        x /= np.linalg.norm(x)
    return x, 0.


def from_left(A, rng):
    """Return u, s and vt for the K smallest values, or None."""
    (m, n), norm = A.shape, np.linalg.norm(A, 2)
    U, V = np.zeros((m, SIZE + 1)), np.zeros((n, SIZE))
    B, q = np.zeros((SIZE + 1, SIZE)), 0
    u = A @ rng.standard_normal(n)
    U[:, 0] = u / np.linalg.norm(u)
    for _ in range(RESTARTS):
        for j in range(q, SIZE):
            V[:, j], B[j, j] = normalized(A.T @ U[:, j], V[:, :j], norm, rng)
            U[:, j + 1], B[j + 1, j] = normalized(
                A @ V[:, j], U[:, :j + 1], norm, rng)
        residual = A.T @ U[:, -1]
        for _ in range(2):
            residual = residual - V @ (V.T @ residual)
        P, s, Qt = np.linalg.svd(B)
        bounds = np.linalg.norm(residual) * np.abs(P[-1, SIZE - K:SIZE])
        converged = int((bounds <= 16 * EPS * norm).sum())
        if converged == K:
            return U @ P[:, SIZE - K:SIZE], s[-K:], Qt[-K:] @ V.T
        q = num_keep(s, converged)
        P = P[:, -q - 1:]
        H = np.linalg.qr(np.c_[P[-1], np.eye(q + 1)[:, :q]])[0]
        H = np.roll(H, -1, axis=1)
        U[:, :q + 1], V[:, :q] = U @ P @ H, V @ Qt[-q:].T
        B[:] = 0
        B[:q + 1, :q] = H[:q].T * s[-q:]
    return None


def from_right(A, rng):
    """Return u, s and vt for the K smallest values, or None."""
    if A.shape[0] < A.shape[1]:  # Then A has a null space at any rank.
        found = from_right(A.T, rng)
        return found and (found[2].T, found[1], found[0].T)
    (m, n), norm = A.shape, np.linalg.norm(A, 2)
    U, V = np.zeros((m, SIZE)), np.zeros((n, SIZE + 1))
    B, q = np.zeros((SIZE, SIZE)), 0
    v = rng.standard_normal(n)
    V[:, 0] = v / np.linalg.norm(v)
    for _ in range(RESTARTS):
        for j in range(q, SIZE):
            U[:, j], B[j, j] = normalized(A @ V[:, j], U[:, :j], norm, rng)
            V[:, j + 1], beta = normalized(
                A.T @ U[:, j], V[:, :j + 1], norm, rng)
            if j + 1 < SIZE:
                B[j, j + 1] = beta
        P, s, Qt = np.linalg.svd(B)
        bounds = beta * np.abs(P[-1, -K:])
        converged = int((bounds <= 16 * EPS * norm).sum())
        if converged == K:
            return U @ P[:, -K:], s[-K:], Qt[-K:] @ V[:, :-1].T
        q = num_keep(s, converged)
        U[:, :q], V[:, :q] = U @ P[:, -q:], V[:, :-1] @ Qt[-q:].T
        V[:, q] = V[:, -1]
        B[:] = 0
        B[range(q), range(q)] = s[-q:]
        B[:q, q] = beta * P[-1, -q:]
    return None


def matrix(shape, sigma, rng):
    U, V = (np.linalg.qr(rng.standard_normal((size, len(sigma))))[0]
            for size in shape)
    return U * sigma @ V.T


def count(method, shape, zeros):
    """Count the results for 20 matrices with 100 values, some of them 0."""
    counts = {'right': 0, 'wrong': 0, 'error': 0}
    sigma = np.arange(1., 101) / 100
    sigma[:zeros] = 0
    for seed in range(20):
        rng = np.random.default_rng(seed)
        A = matrix(shape, sigma, rng)
        found = method(A, rng)
        if found is None:
            counts['error'] += 1
            continue
        u, s, vt = found
        error = max(np.abs(s - sigma[:K][::-1]).max(),
                    np.abs(A @ vt.T - u * s).max(),
                    *(np.abs(x @ x.T - np.eye(K)).max() for x in (u.T, vt)))
        counts['right' if error < 1e-8 else 'wrong'] += 1
    return counts


if __name__ == '__main__':
    cases = [((100, 100), 0), ((100, 100), 1), ((160, 100), 1), ((100, 160), 1),
             ((100, 100), 2), ((100, 100), 10)]
    results = [{'rows': shape[0], 'columns': shape[1], 'zeros': zeros,
                'from the left': count(from_left, shape, zeros),
                'from the right': count(from_right, shape, zeros)}
               for shape, zeros in cases]
    Path(sys.argv[1]).write_text(json.dumps(results, indent=1) + '\n')
