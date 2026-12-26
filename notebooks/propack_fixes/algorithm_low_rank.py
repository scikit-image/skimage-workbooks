"""Search for the largest values of low-rank matrices, for the workbook
on_propack_algorithm.md.

Usage: python algorithm_low_rank.py LABEL SOLVER algorithm_low_rank.json

The script uses `svds` with the default `maxiter` and with 200. The counts go
to the JSON file, under LABEL. A result has a *wrong value* if a value has an
error above 1e-6, relative to the norm of the matrix. It has *wrong vectors*
if the values are right, but a residual or a dot product has such an error.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import svds

TOL = 1e-6
SHAPES = (60, 50), (300, 250), (1000, 600)


def matrix(shape, sigma, seed):
    """Return a matrix with these singular values, and 0 for the others."""
    rng = np.random.default_rng(seed)
    U, V = (np.linalg.qr(rng.standard_normal((size, len(sigma))))[0]
            for size in shape)
    return (U * sigma) @ V.T


def search(A, true, solver, maxiter, seed):
    """Return the kind of result, the values, and the worst dot product."""
    k, norm = len(true), true[0]
    try:
        u, s, vt = svds(A, k, solver=solver, maxiter=maxiter,
                        rng=np.random.default_rng(seed))
    except Exception:  # LinAlgError, or ArpackNoConvergence.
        return 'error', None, None
    order = np.argsort(-s)
    u, s, vt = u[:, order], s[order], vt[order]
    dots = max(np.abs(x @ x.T - np.eye(k)).max() for x in (u.T, vt))
    if np.abs(s - true).max() > TOL * norm:
        kind = 'wrong value'
    elif max(np.abs(A @ vt.T - u * s).max() / norm, dots) > TOL:
        kind = 'wrong vectors'
    else:
        kind = 'right'
    return kind, s.tolist(), float(dots)


def count(solver):
    """Return the counts for each `maxiter`, and for small and large k."""
    counts = {}
    for shape in SHAPES:
        for rank in 1, 3, 10, 20, min(50, shape[1] - 10):
            for sigma in np.linspace(20, 1, rank), np.geomspace(20, 0.02, rank):
                for seed in range(10):
                    A = matrix(shape, sigma, seed)
                    for k in 1, 4, rank, rank + 2:
                        true = np.r_[sigma, np.zeros(4)][:k]
                        for maxiter in None, 200:
                            row = counts.setdefault(
                                str(maxiter or 'default'), {}).setdefault(
                                'k > rank' if k > rank else 'k <= rank',
                                dict.fromkeys(('searches', 'right', 'wrong value',
                                               'wrong vectors', 'error'), 0))
                            row['searches'] += 1
                            row[search(A, true, solver, maxiter, seed)[0]] += 1
    return counts


def examples(solver):
    """Return two results: k smaller than the rank, and k larger."""
    results = {}
    for name, sigma, k, seed in (
            ('k < rank', np.linspace(20, 1, 20), 4, 9),
            ('k > rank', np.linspace(20, 1, 10), 12, 5)):
        true = np.r_[sigma, np.zeros(4)][:k]
        kind, s, dots = search(matrix((60, 50), sigma, seed), true, solver, 200, seed)
        results[name] = {'kind': kind, 'values': s, 'dots': dots,
                         'true': true.tolist()}
    return results


if __name__ == '__main__':
    label, solver, path = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    saved = json.loads(path.read_text()) if path.exists() else {}
    saved[label] = {'counts': count(solver), 'examples': examples(solver)}
    path.write_text(json.dumps(saved, indent=1) + '\n')
