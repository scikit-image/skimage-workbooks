"""Demonstrations of the changes to the PROPACK pull request scipy#27415.

Usage: python thick_demos.py LABEL thick_demos.json [DEMO ...]

The script runs the demonstrations with the SciPy that runs this script, and
adds the results to the JSON file, under LABEL. The workbook
on_propack_thick_restart.md reads that file. Some of the demonstrations are in
algorithm_demos.py.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import svds

import algorithm_demos as shared
from algorithm_collection import laplacian

TOL = 1e-8


def orthogonal(n, rng):
    return np.linalg.qr(rng.standard_normal((n, n)))[0]


def search(A, k, seed, true, **options):
    """Return the kind of result, the values, and the worst dot product."""
    try:
        u, s, vt = svds(A, k, solver='propack', rng=np.random.default_rng(seed),
                        **options)
    except np.linalg.LinAlgError:
        return 'error', None, None
    order = np.argsort(-s)
    u, s, vt = u[:, order], s[order], vt[order]
    dots = shared.worst_dot(u, vt)
    if np.abs(s - true).max() > TOL * true[0]:
        kind = 'wrong value'
    elif max(np.abs(A @ vt.T - u * s).max(), dots) > TOL * max(1, true[0]):
        kind = 'wrong vectors'
    else:
        kind = 'right'
    return kind, s.tolist(), dots


def repeated_largest():
    """Search for the 5 largest of values with 1 to 5 copies, default options."""
    results = {}
    for copies, count in (1, 40), (2, 20), (3, 13), (4, 10), (5, 8):
        sigma = np.repeat(np.linspace(1, 0.05, count), copies)
        n = len(sigma)
        counts = {'right': 0, 'wrong value': 0, 'wrong vectors': 0, 'error': 0}
        for seed in range(100):
            rng = np.random.default_rng(seed)
            A = orthogonal(n, rng) * sigma @ orthogonal(n, rng)
            counts[search(A, 5, seed, sigma[:5])[0]] += 1
        results[str(copies)] = counts
    return results


def repeated_example():
    """Return one of these results, for 4 copies."""
    sigma, seed = np.repeat(np.linspace(1, 0.05, 10), 4), 37
    rng = np.random.default_rng(seed)
    A = orthogonal(40, rng) * sigma @ orthogonal(40, rng)
    kind, s, dots = search(A, 5, seed, sigma[:5])
    return {'kind': kind, 'values': s, 'dots': dots}


def five_copies():
    """Return the 5 largest values for 5 copies of each value; they are all 1."""
    sigma = np.repeat(np.linspace(1, 0.05, 8), 5)
    found = []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        A = orthogonal(40, rng) * sigma @ orthogonal(40, rng)
        found.append(search(A, 5, seed, sigma[:5])[1])
    return found


def laplacian_copies():
    """Count results for the 6 smallest values of a Laplacian on a grid."""
    A = laplacian(20)
    true = np.linalg.svd(A.toarray(), compute_uv=False)[-6:]
    kinds = [search(A, 6, seed, true, which='SM', maxiter=200)[0]
             for seed in range(20)]
    return {kind: kinds.count(kind) for kind in sorted(set(kinds))}


def vectors_after_restart():
    """Return the worst dot product for each of 20 matrices."""
    dots = []
    for seed in range(20):
        A = np.random.default_rng(seed).standard_normal((100, 100))
        A /= np.linalg.norm(A, 2)
        true = np.linalg.svd(A, compute_uv=False)[-5:]
        dots.append(search(A, 5, seed, true, which='SM', maxiter=40)[2])
    return dots


def smallest_of_1000():
    """Count products and errors for 1000 evenly spaced values, k = 1 to 8."""
    results = {}
    for k in range(1, 9):
        A, calls = shared.counted(np.arange(1, 1001) / 50)
        s = shared.values(A, k, which='SM')
        results[str(k)] = [len(calls), 'error' if isinstance(s, str) else
                           'right' if np.allclose(s, np.arange(1, k + 1) / 50,
                                                  rtol=0, atol=1e-7) else 'wrong']
    return results


def smallest_default():
    """Count products for the smallest of n evenly spaced values, k = 1, default options."""
    results = {}
    for n in range(100, 501, 100):
        A, calls = shared.counted(np.arange(1, n + 1) / n)
        s = shared.values(A, 1, which='SM')
        results[str(n)] = [len(calls), 'error' if isinstance(s, str) else
                           'right' if np.allclose(s, 1 / n, rtol=0, atol=1e-7) else 'wrong']
    return results


DEMOS = {demo.__name__: demo for demo in (
    repeated_largest, repeated_example, five_copies, laplacian_copies,
    vectors_after_restart, smallest_of_1000, smallest_default,
    shared.repeated_values, shared.small_subspace, shared.last_column,
    shared.very_low_rank, shared.isolated_largest,
    shared.split_matrix, shared.single_precision, shared.second_pass,
    shared.random_searches)}


if __name__ == '__main__':
    label, path = sys.argv[1], Path(sys.argv[2])
    results = {name: DEMOS[name]() for name in sys.argv[3:] or DEMOS}
    saved = json.loads(path.read_text()) if path.exists() else {}
    saved.setdefault(label, {}).update(results)
    path.write_text(json.dumps(saved, indent=1) + '\n')
