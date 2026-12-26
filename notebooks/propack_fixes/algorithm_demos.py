"""Demonstrations of the changes to the PROPACK algorithm in SciPy.

Usage: python algorithm_demos.py LABEL algorithm_demos.json [DEMO ...]

The script runs the demonstrations in `DEMOS` with the SciPy that runs this
script, and adds the results to the JSON file, under LABEL. The workbook
on_propack_algorithm.md reads that file.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_array, diags_array
from scipy.sparse.linalg import LinearOperator, svds
from scipy.sparse.linalg._svdp import _svdp


def values(A, k, seed=0, **kwargs):
    """Return singular values from `svds`, smallest first, or the error."""
    try:
        s = svds(A, k, solver='propack', return_singular_vectors=False,
                 rng=np.random.default_rng(seed), **kwargs)
    except np.linalg.LinAlgError as error:
        return str(error)
    return np.sort(s).tolist()


def worst_dot(u, vt):
    """Return the largest error in the dot products of the singular vectors."""
    return max(float(np.abs(x @ x.conj().T - np.eye(len(x))).max())
               for x in (u.T, vt))


def random_matrix(shape, dtype, seed):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal(shape)
    if np.issubdtype(dtype, np.complexfloating):
        A = A + 1j * rng.standard_normal(shape)
    return A.astype(dtype)


def counted(sigma):
    """Return a diagonal operator, and a list with one item for each product."""
    calls = []

    def product(x):
        calls.append(1)
        return sigma * x.ravel()

    n = len(sigma)
    return LinearOperator((n, n), product, rmatvec=product, dtype=float), calls


def smallest_of_100():
    """Return the 3 smallest singular values of diag(1, 2, ..., 100)."""
    return values(np.diag(np.arange(1., 101)), 3, which='SM')


def restart_limit():
    """Ask for too much from a small subspace."""
    return values(np.diag(np.geomspace(1, 1000, 200)), 1, which='SM', maxiter=4)


def complex_smallest():
    """Count wrong results and errors for 20 complex matrices."""
    counts = {'wrong': 0, 'error': 0}
    for seed in range(20):
        A = random_matrix((60, 60), complex, seed)
        s = values(A, 3, which='SM')
        true = np.linalg.svd(A, compute_uv=False)[-3:][::-1]
        if isinstance(s, str):
            counts['error'] += 1
        elif np.abs(s - true).max() > 1e-8 * np.linalg.norm(A, 2):
            counts['wrong'] += 1
    return counts


# A tall matrix with singular values 3, 2 and 1.
TALL = np.linalg.qr(random_matrix((6, 3), float, 0))[0] * [3., 2, 1]


def tall_smallest():
    """Return the smallest singular value of a tall matrix; it is 1."""
    return values(TALL, 1, which='SM')


def tall_all():
    """Return all the singular values of a tall matrix: 1, 2 and 3."""
    return values(TALL, 3, which='LM')


def low_rank_vectors():
    """Ask for 5 triplets of matrices of rank 3; return the worst dot product."""
    worst = 0
    for seed in range(20):
        A = random_matrix((25, 3), float, seed) @ random_matrix((3, 30), float, seed)
        u, _, vt, _ = _svdp(A, 5, irl_mode=False, kmax=25,
                            rng=np.random.default_rng(seed))
        worst = max(worst, worst_dot(u, vt))
    return worst


def restarted_vectors():
    """Return the worst dot product for the smallest values, for 140 matrices."""
    dots = []
    for seed in range(140):
        A = random_matrix((80, 80), float, seed)
        try:
            u, _, vt = svds(A, 5, which='SM', solver='propack',
                            rng=np.random.default_rng(seed))
        except np.linalg.LinAlgError:
            continue
        dots.append(worst_dot(u, vt))
    return {'converged': len(dots), 'worst': max(dots),
            'above 1e-10': int(np.sum(np.array(dots) > 1e-10))}


def split_matrix():
    """Start from the three largest singular vectors of diag(1, ..., 40)."""
    v0 = np.zeros(40)
    v0[-3:] = 1
    return values(np.diag(np.arange(1., 41)), 2, which='SM', maxiter=20, v0=v0)


def products():
    """Count the products for smallest values that are close together."""
    counts = {}
    for k in (1, 4, 5):
        A, calls = counted(np.arange(1, 1001) / 50)
        s = values(A, k, which='SM')
        right = (not isinstance(s, str)
                 and np.allclose(s, np.arange(1, k + 1) / 50, rtol=0, atol=1e-7))
        counts[str(k)] = [len(calls), 'right' if right else
                          'error' if isinstance(s, str) else 'wrong']
    return counts


def repeated_values():
    """Count the results that miss a copy of a repeated value, of 40."""
    sigma = np.linspace(1, 20, 200)
    sigma[1], sigma[3] = sigma[0], sigma[2]
    counts = {'wrong': 0, 'error': 0}
    for seed in range(40):
        s = values(np.diag(sigma), 4, seed, which='SM')
        if isinstance(s, str):
            counts['error'] += 1
        elif np.abs(s - sigma[:4]).max() > 1e-7:
            counts['wrong'] += 1
    return counts


def small_subspace():
    """Count wrong results and errors with room for only 6 vectors, k = 3."""
    counts = {'wrong': 0, 'error': 0}
    for seed in range(40):
        A = random_matrix((60, 60), np.float32, seed)
        s = values(A, 3, seed, which='SM', maxiter=6)
        true = np.linalg.svd(A.astype(float), compute_uv=False)
        if isinstance(s, str):
            counts['error'] += 1
        elif np.abs(s - true[-3:][::-1]).max() > 1e-4 * true[0]:
            counts['wrong'] += 1
    return counts


def small_coupling():
    """Return the largest residual if B has a small element, in units of eps."""
    n, eps = 20_000, np.finfo(float).eps
    diagonal, below = np.zeros(n), np.zeros(n - 1)
    diagonal[:10] = np.linspace(1, 0.6, 10)
    below[:9] = [0.3, 0.3, n * eps / 5] + [0.3] * 6
    A = csr_array(diags_array([diagonal, below], offsets=[0, -1]))
    u, s, vt = svds(A, 3, solver='propack', v0=np.eye(1, n)[0],
                    rng=np.random.default_rng(0), maxiter=20)
    return float(np.linalg.norm(A @ vt.T - u * s, axis=0).max() / eps)


def single_precision():
    """Count wrong results and errors for 150 matrices in float32."""
    counts = {'wrong': 0, 'error': 0}
    for seed in range(150):
        A = random_matrix((60, 60), np.float32, seed)
        s = values(A, 1 + seed % 5, which='SM')
        true = np.linalg.svd(A.astype(float), compute_uv=False)[::-1]
        if isinstance(s, str):
            counts['error'] += 1
        elif np.abs(s - true[:len(s)]).max() > 1e-4 * true[-1]:
            counts['wrong'] += 1
    return counts


DEMOS = {demo.__name__: demo for demo in (
    smallest_of_100, restart_limit, complex_smallest, tall_smallest, tall_all,
    low_rank_vectors, restarted_vectors, split_matrix, products,
    repeated_values, small_subspace, small_coupling, single_precision)}


if __name__ == '__main__':
    label, path = sys.argv[1], Path(sys.argv[2])
    results = {name: DEMOS[name]() for name in sys.argv[3:] or DEMOS}
    saved = json.loads(path.read_text()) if path.exists() else {}
    saved.setdefault(label, {}).update(results)
    path.write_text(json.dumps(saved, indent=1) + '\n')
