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


def wide_smallest():
    """Return the smallest singular value of a wide matrix; it is 1."""
    return values(TALL.T, 1, which='SM')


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
    """Start from a few singular vectors of diag(1, ..., 40); return 3 values."""
    results = {}
    for name, start in ('38, 39, 40', slice(-3, None)), ('1, 2', slice(0, 2)):
        v0 = np.zeros(40)
        v0[start] = 1
        results[name] = values(np.diag(np.arange(1., 41)), 3, which='SM',
                               maxiter=20, v0=v0)
    return results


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


def singular(shape, sigma, seed, diagonal=False):
    """Return a matrix with these singular values, and 0 for the others."""
    m, n = shape
    k = len(sigma)
    if diagonal:
        A = np.zeros(shape)
        A[range(k), range(k)] = sigma
        return A
    rng = np.random.default_rng(seed)
    U, V = (np.linalg.qr(rng.standard_normal((size, k)))[0] for size in shape)
    return (U * sigma) @ V.T


def count_triplets(searches):
    """Count wrong results and errors. `searches` has A, k, which, options."""
    counts = {'searches': 0, 'wrong': 0, 'error': 0}
    for seed, A, k, which, options in searches:
        counts['searches'] += 1
        true = np.linalg.svd(A, compute_uv=False)
        true = true[:k] if which == 'LM' else true[-k:]
        try:
            u, s, vt, _ = _svdp(A, k, which=which, irl_mode=which == 'SM',
                                rng=np.random.default_rng(seed), **options)
        except np.linalg.LinAlgError:
            counts['error'] += 1
            continue
        worst = max(np.abs(s - true).max(), np.abs(A @ vt.T - u * s).max(),
                    worst_dot(u, vt))
        counts['wrong'] += bool(worst > 1e-8 * np.linalg.norm(A, 2))
    return counts


def second_pass():
    """Ask for the 4 largest values of 640 matrices of rank 10 and 20."""
    return count_triplets(
        (seed, singular((40, 40), np.linspace(20, 1, rank), seed, diagonal),
         4, 'LM', dict(kmax=kmax))
        for rank in (10, 20) for diagonal in (False, True)
        for kmax in (30, 40) for seed in range(80))


def last_column():
    """Ask for the 4 smallest values, one of them 0, from a complete V."""
    return count_triplets(
        (seed, singular(shape, np.arange(39., 0, -1), seed, diagonal),
         4, 'SM', dict(kmax=40))
        for shape in ((40, 40), (60, 40), (40, 60))
        for diagonal in (False, True) for seed in range(20))


def very_low_rank():
    """Ask for 5 smallest and largest values of matrices of rank 1, 2 and 4."""
    return count_triplets(
        (seed, singular((30, 20), np.arange(rank, 0., -1), seed, diagonal),
         5, which, dict(kmax=20))
        for which in ('SM', 'LM') for rank in (1, 2, 4)
        for diagonal in (False, True) for seed in range(20))


def isolated_largest():
    """Search diag(1, ..., 199, 1000); return products, and the result."""
    results = []
    for seed in range(3):
        sigma = np.arange(1., 201)
        sigma[-1] = 1000
        A, calls = counted(sigma)
        s = values(A, 3, seed, which='SM', maxiter=60)
        right = not isinstance(s, str) and np.allclose(s, [1, 2, 3], atol=1e-5)
        results.append([len(calls), 'right' if right else
                        'error' if isinstance(s, str) else 'wrong'])
    return results


def isolated_largest_single():
    """Return the 3 smallest values of the same matrix, in float32."""
    A = np.diag(np.r_[1:200, 1000]).astype(np.float32)
    return [values(A, 3, seed, which='SM', maxiter=60) for seed in range(3)]


def random_searches():
    """Count the results of 4000 searches with random options.

    The matrices have few rows and columns, and full or low rank. The values
    are spaced evenly, graded, all equal, in equal pairs, or equal except one.
    A result is wrong if an error is above 10 * sqrt(eps).
    """
    dtypes = np.float32, np.float64, np.complex64, np.complex128
    counts = {}
    for seed in range(4000):
        rng = np.random.default_rng(seed)
        dtype = dtypes[rng.integers(4)]
        shape = rng.integers(12, 70, 2)
        full = int(min(shape))
        rank = full if rng.random() < 0.3 else int(rng.integers(1, full))
        sigma = [np.linspace(20, 1, rank), np.geomspace(1, 1e-3, rank),
                 np.full(rank, 3.), 1 + np.arange(rank) // 2,
                 np.r_[1000, np.ones(rank - 1)]][rng.integers(5)]
        U, V = (np.linalg.qr(random_matrix((size, rank), dtype, seed + i))[0]
                for i, size in enumerate(shape))
        A = ((U * sigma) @ V.conj().T).astype(dtype)
        k = int(rng.integers(1, full // 2))
        kmax = int(rng.integers(k, full + 1))
        which = 'LM' if rng.random() < 0.5 else 'SM'
        true = np.r_[np.sort(sigma)[::-1], np.zeros(full - rank)]
        true = true[:k] if which == 'LM' else true[-k:]
        kind = f'{which}, ' + (
            'a wanted value is 0' if true[-1] == 0 else
            'repeated values' if len(set(sigma)) < rank else 'distinct values')
        row = counts.setdefault(kind, {'searches': 0, 'wrong': 0, 'error': 0})
        row['searches'] += 1
        try:
            u, s, vt, _ = _svdp(A, k, which=which, irl_mode=which == 'SM',
                                kmax=kmax, maxiter=60, rng=rng)
        except np.linalg.LinAlgError:
            row['error'] += 1
            continue
        worst = max(np.abs(s - true).max() / sigma.max(), worst_dot(u, vt),
                    np.abs(A @ vt.conj().T - u * s).max() / sigma.max())
        row['wrong'] += not worst < 10 * np.finfo(dtype).eps**0.5
    return dict(sorted(counts.items()))


DEMOS = {demo.__name__: demo for demo in (
    smallest_of_100, restart_limit, complex_smallest, tall_smallest,
    wide_smallest, tall_all,
    low_rank_vectors, restarted_vectors, split_matrix, products,
    repeated_values, small_subspace, small_coupling, single_precision,
    second_pass, last_column, very_low_rank, isolated_largest,
    isolated_largest_single, random_searches)}


if __name__ == '__main__':
    label, path = sys.argv[1], Path(sys.argv[2])
    results = {name: DEMOS[name]() for name in sys.argv[3:] or DEMOS}
    saved = json.loads(path.read_text()) if path.exists() else {}
    saved.setdefault(label, {}).update(results)
    path.write_text(json.dumps(saved, indent=1) + '\n')
