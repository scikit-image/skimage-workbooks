"""Run cases from the papers on the SciPy that runs this script.

Usage: python rerun.py LABEL rerun.json FOLDER

The script adds its results to the JSON file, under LABEL. FOLDER has
well1850.mtx.gz and illc1850.mtx.gz, from
https://math.nist.gov/pub/MatrixMarket2/Harwell-Boeing/lsq/

SciPy must have basis.patch. Without it, the basis is smaller than in the
papers.
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sparse
from scipy.io import mmread
from scipy.sparse.linalg import LinearOperator
from scipy.sparse.linalg._svdp import _svdp


def clustered(s):
    """Return the diagonal matrix of equation 22 in Kokiopoulou et al."""
    values = np.r_[1 + np.arange(10) * 10.**-s, np.arange(2., 101)][:100]
    return sparse.diags_array(values).tocsr()


def conditioned(s):
    """Return a dense matrix with condition number 10**s (section 8.2)."""
    rng = np.random.default_rng(s)
    left, right = (np.linalg.qr(rng.standard_normal((100, 100)))[0]
                   for _ in range(2))
    return left * np.linspace(1, 10.**s, 100) @ right


def grcar(n):
    """Return the Grcar matrix: -1 below the diagonal, 1 on four diagonals."""
    return sparse.diags_array(
        [-np.ones(n - 1)] + [np.ones(n - j) for j in range(4)],
        offsets=[-1, 0, 1, 2, 3]).tocsr()


def cases(folder):
    """Yield (name, matrix, which, k, basis size, shifts, tolerance)."""
    well, illc = (sparse.csr_array(mmread(gzip.open(
        Path(folder) / f'{name}.mtx.gz'))) for name in
        ('well1850', 'illc1850'))
    yield 'well1850, smallest 1', well, 'SM', 1, 15, 12, 1e-6
    yield 'well1850, smallest 2', well, 'SM', 2, 15, 12, 1e-6
    yield 'illc1850, smallest 1', illc, 'SM', 1, 50, 30, 1e-8
    yield 'well1850, smallest 1, keep 1', well, 'SM', 1, 15, 14, 1e-6
    for s in (1, 2, 3, 4):
        yield f'clustered, s = {s}', clustered(s), 'SM', 1, 20, 10, 1e-8
    for s in (4, 5, 6, 7):
        yield f'condition 1e{s}', conditioned(s), 'SM', 1, 20, 10, 1e-12
    yield 'grcar 1000, smallest 1', grcar(1000), 'SM', 1, 40, 10, 1e-6
    tol = 16 * np.finfo(float).eps
    yield 'well1850, largest 100', well, 'LM', 100, 200, 100, tol
    yield 'illc1850, largest 100', illc, 'LM', 100, 200, 100, tol


def run(A, which, k, basis, shifts, tol):
    """Return the result of one case, compared with the dense SVD."""
    dense = A if isinstance(A, np.ndarray) else A.toarray()
    true = np.sort(np.linalg.svd(dense, compute_uv=False))
    true = true[:k] if which == 'SM' else true[-k:]
    count = 0

    def product(matrix):
        def multiply(x):
            nonlocal count
            count += 1
            return matrix @ x
        return multiply

    operator = LinearOperator(A.shape, matvec=product(A),
                              rmatvec=product(A.T), dtype=float)
    try:
        _, values, _, _ = _svdp(
            operator, k, which=which, irl_mode=True, kmax=basis,
            shifts=shifts, tol=tol, maxiter=1000,
            rng=np.random.default_rng(0))
        error = float((abs(np.sort(values) - true) / true).max())
    except np.linalg.LinAlgError:
        error = None
    # One product estimates the norm. A restart makes `shifts` pairs again.
    restarts = (count - 1 - 2 * basis) / (2 * shifts)
    return {'relative error': error, 'restarts': round(restarts)}


if __name__ == '__main__':
    label, path, folder = sys.argv[1:]
    path = Path(path)
    results = json.loads(path.read_text()) if path.exists() else {}
    results[label] = {name: run(*case) for name, *case in cases(folder)}
    path.write_text(json.dumps(results, indent=1) + '\n')
