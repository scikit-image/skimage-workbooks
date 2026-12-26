"""Compare `svds` with the dense SVD, for the workbook on_propack_algorithm.md.

Usage: python algorithm_compare.py LABEL SOLVER WHICH DTYPE OUTPUT.json

A result is *wrong* if a value, a residual or a dot product has an error above
the tolerance, and there is no error message. The counts go to the JSON file.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import diags_array, eye_array, kron
from scipy.sparse.linalg import LinearOperator, svds

SEEDS = range(8)
KS = 1, 3, 5


def matrices(dtype, seed):
    """Yield the name and the array of each matrix."""
    rng = np.random.default_rng(seed)
    is_complex = np.issubdtype(dtype, np.complexfloating)

    def random(*shape):
        A = rng.standard_normal(shape)
        return A + 1j * rng.standard_normal(shape) if is_complex else A

    yield 'random, 100 x 100', random(100, 100)
    yield 'random, 150 x 80', random(150, 80)
    yield 'random, 80 x 150', random(80, 150)
    yield 'random, 12 x 8', random(12, 8)
    yield 'rank 3, 60 x 50', random(60, 3) @ random(3, 50)
    n = 12
    T = diags_array([-1.3, 2, -0.7], offsets=[-1, 0, 1], shape=(n, n))
    I = eye_array(n)
    yield 'convection-diffusion, 144 x 144', (kron(T, I) + kron(I, T)).toarray()


def largest_error(A, u, s, vt, expected):
    """Return the largest error in the triplets, relative to the norm of A."""
    v, one, norm = vt.conj().T, np.eye(len(s)), np.linalg.norm(A, 2)
    return max(np.abs(s - expected).max() / norm,
               np.linalg.norm(A @ v - u * s) / norm,
               np.abs(u.conj().T @ u - one).max(),
               np.abs(v.conj().T @ v - one).max())


def compare(solver, which, dtype):
    """Return the counts for each kind of matrix."""
    tol = 1e-4 if np.finfo(dtype).eps > 1e-10 else 1e-8
    counts = {}
    for seed in SEEDS:
        for name, A in matrices(dtype, seed):
            if which == 'SM' and name.startswith('rank 3'):
                continue  # A smallest value of 0 is a known limit.
            A = A.astype(dtype)
            true = np.linalg.svd(A, compute_uv=False)
            for k in KS:
                row = counts.setdefault(name, dict.fromkeys(
                    ('searches', 'wrong', 'error', 'products'), 0))
                products = 0

                def product(x, B=A):
                    nonlocal products
                    products += 1
                    return B @ x.ravel()

                operator = LinearOperator(
                    A.shape, product, dtype=dtype,
                    rmatvec=lambda x: product(x, A.conj().T))
                row['searches'] += 1
                try:
                    u, s, vt = svds(operator, k, which=which, solver=solver,
                                    rng=np.random.default_rng(seed))
                except Exception:  # LinAlgError, or ArpackNoConvergence.
                    row['error'] += 1
                else:
                    order = np.argsort(-s)
                    expected = true[:k] if which == 'LM' else true[-k:]
                    error = largest_error(A, u[:, order], s[order], vt[order],
                                          expected)
                    row['wrong'] += not error < tol
                row['products'] += products
    return counts


if __name__ == '__main__':
    label, solver, which, dtype, path = sys.argv[1:]
    result = compare(solver, which, np.dtype(dtype).type)
    path = Path(path)
    saved = json.loads(path.read_text()) if path.exists() else {}
    saved.setdefault(label, {}).setdefault(which, {})[dtype] = result
    path.write_text(json.dumps(saved, indent=1) + '\n')
