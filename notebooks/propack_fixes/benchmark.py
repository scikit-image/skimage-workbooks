"""Time `svds` in the SciPy that runs this script.

Usage: python benchmark.py LABEL timings.json [SOLVER] [--no-corpus]

The script adds its results to the JSON file, under LABEL. If LABEL is there
already, it keeps the shorter of the two times. It uses one thread. Do not run
other work at the same time.
"""
import json
import os
import sys
import time
from pathlib import Path

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS'):
    os.environ[name] = '1'  # Before the import of NumPy.

import numpy as np
import scipy.sparse as sparse
from scipy.sparse.linalg import LinearOperator, svds

import measure


def random_sparse(n, per_row, seed):
    """Return an n by n matrix with about `per_row` entries in each row."""
    return sparse.random_array((n, n), density=per_row / n, rng=seed,
                               format='csr')


def decaying(n, per_row):
    """Scale the columns, so that the largest singular values are apart."""
    scale = sparse.diags_array(np.exp(-np.arange(n) / 40))
    return (random_sparse(n, per_row, 1) @ scale).tocsr()


def near_diagonal(diagonal, noise):
    """Return a diagonal matrix plus a small random sparse matrix."""
    n = len(diagonal)
    return (sparse.diags_array(diagonal)
            + noise * random_sparse(n, 5, 2)).tocsr()


def four_small(n):
    """Return a matrix with 4 small singular values, far from the others."""
    return near_diagonal(np.r_[.1, .2, .3, .4, np.linspace(1, 2, n - 4)], 1e-3)


def dense(*shape):
    return np.random.default_rng(3).standard_normal(shape)


# Name: (which, k, maxiter for PROPACK, function that makes the matrix).
CASES = {
    'LM, 2000, 20 per row': ('LM', 6, None, lambda: decaying(2000, 20)),
    'LM, 20000, 20 per row': ('LM', 6, None, lambda: decaying(20000, 20)),
    'LM, 20000, 200 per row': ('LM', 6, None, lambda: decaying(20000, 200)),
    'LM, 2000, slow': ('LM', 6, 400, lambda: random_sparse(2000, 20, 1)),
    'SM, 30 x 40 dense, no restart': ('SM', 4, None, lambda: dense(30, 40)),
    'SM, 60 x 60 dense': ('SM', 3, None, lambda: dense(60, 60)),
    'SM, 20000, 5 per row': ('SM', 4, None, lambda: four_small(20000)),
    'SM, 2000, slow': ('SM', 4, 200, lambda: near_diagonal(
        np.linspace(.01, 2, 2000), 1e-4)),
}


def solve(A, **kwargs):
    """Return (seconds, singular values, or None after an error)."""
    start = time.perf_counter()
    try:
        values = np.sort(svds(A, rng=0, **kwargs)[1])
    except np.linalg.LinAlgError:
        values = None
    return time.perf_counter() - start, values


def shortest(A, budget, **kwargs):
    """Repeat until `budget` seconds pass; return (shortest time, values)."""
    seconds, values = solve(A, **kwargs)
    times = [seconds]
    while sum(times) < budget:
        times.append(solve(A, **kwargs)[0])
    return min(times), values


def products(A, **kwargs):
    """Count the products with `A` and its transpose."""
    count = 0
    transpose = A.T.tocsr() if sparse.issparse(A) else A.T

    def times(matrix):
        def product(x):
            nonlocal count
            count += 1
            return matrix @ x
        return product

    solve(LinearOperator(A.shape, matvec=times(A), rmatvec=times(transpose),
                         dtype=A.dtype), **kwargs)
    return count


def reference(A, k, which):
    """Return the true values: dense SVD, or ARPACK for a large matrix."""
    if max(A.shape) > 2000:
        return solve(A, k=k, which=which, solver='arpack')[1]
    full = np.linalg.svd(A.toarray() if sparse.issparse(A) else A,
                         compute_uv=False)[::-1]
    return full[:k] if which == 'SM' else full[-k:]


def run_case(solver, which, k, maxiter, make):
    A = make()
    kwargs = {'k': k, 'which': which, 'solver': solver}
    if solver == 'propack':  # `maxiter` has another meaning for ARPACK.
        kwargs['maxiter'] = maxiter
    seconds, values = shortest(A, .4, **kwargs)
    right = values is not None and bool(np.allclose(
        values, reference(A, k, which), rtol=1e-6, atol=0))
    return {'ms': seconds * 1e3, 'products': products(A, **kwargs),
            'right': right}


def corpus_times(solver, n=120):
    """Time the first `n` matrices of `measure.restart_corpus`."""
    return [shortest(A, .06, k=k, which='SM', solver=solver)[0] * 1e3
            for _, A, k in measure.restart_corpus(n)]


def main(label, path, solver='propack', corpus=True):
    path = Path(path)
    results = json.loads(path.read_text()) if path.exists() else {}
    old = results.get(label)
    new = {'cases': {name: run_case(solver, *case)
                     for name, case in CASES.items()}}
    if corpus:
        new['corpus ms'] = corpus_times(solver)
    if old:
        for name, case in new['cases'].items():
            case['ms'] = min(case['ms'], old['cases'][name]['ms'])
        if corpus and 'corpus ms' in old:
            new['corpus ms'] = [min(pair) for pair in zip(
                new['corpus ms'], old['corpus ms'])]
    results[label] = {**(old or {}), **new}
    path.write_text(json.dumps(results, indent=1) + '\n')


if __name__ == '__main__':
    options = [arg for arg in sys.argv[1:] if arg != '--no-corpus']
    main(*options, corpus='--no-corpus' not in sys.argv)
