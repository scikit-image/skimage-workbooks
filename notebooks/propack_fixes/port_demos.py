"""Small demonstrations of the errors in the C port of PROPACK.

Usage: python port_demos.py LABEL port_demos.json

The script runs each demonstration in `DEMOS` with the SciPy that runs this
script, and adds the results to the JSON file, under LABEL. The workbook
on_propack_port.md uses this module too.
"""
import contextlib
import json
import sys
from pathlib import Path

import numpy as np
import scipy.sparse.linalg._svdp as wrapper
from scipy.sparse.linalg import LinearOperator

EPS = np.finfo(float).eps


def worst_dot(vectors):
    """Return the largest error in the dot products of the rows."""
    return float(np.abs(vectors @ vectors.conj().T - np.eye(len(vectors))).max())


def orthonormal(m, n, rng):
    """Return a random m by n matrix with orthonormal columns."""
    return np.linalg.qr(rng.standard_normal((m, n)))[0]


class LongArrays:
    """Stand-in for NumPy in the wrapper, to count entries written too far.

    The floating point array has 1000 extra entries. The integer array holds
    ranges that end in the extra part, as old memory can.
    """

    extra = 1000

    def __getattr__(self, name):
        return getattr(np, name)

    def empty(self, size, dtype=float):
        if size == 1:  # Dummy arguments.
            return np.zeros(size, dtype)
        if np.issubdtype(dtype, np.integer):
            iwork = np.full(size + 9, 10**9, dtype=dtype)
            n = (size + 7) // 2 * 2
            iwork[:n:2], iwork[1:n:2] = 0, self.size
            return iwork
        self.size = size
        self.work = np.zeros(size + self.extra, dtype)
        return self.work


def entries_past_end(A, **kwargs):
    """Return the number of entries that a call writes past the end."""
    wrapper.np = arrays = LongArrays()
    try:
        with contextlib.suppress(np.linalg.LinAlgError):
            wrapper._svdp(A, 1, rng=np.random.default_rng(0), **kwargs)
    finally:
        wrapper.np = np
    return int(np.count_nonzero(arrays.work[arrays.size:]))


def restart_past_end():
    """Restart with a subspace of 2 vectors; count the entries past the end."""
    A = np.random.default_rng(0).standard_normal((10, 10))
    return entries_past_end(A, which='SM', kmax=2)


def unset_list_past_end():
    """Use the list before it is set; count the entries past the end."""
    return entries_past_end(np.diag(np.arange(1., 31)), kmax=6,
                            v0=np.eye(30)[-1])


def single_columns():
    """Use many lists of single columns; return the largest dot product."""
    n, delta = 100, np.sqrt(EPS)
    rng = np.random.default_rng(0)
    U, V = orthonormal(n, n, rng), orthonormal(n, n, rng)
    A = (U * np.logspace(0, -2, n)) @ V.T
    u, _, vt, _ = wrapper._svdp(A, 20, irl_mode=False, kmax=n, delta=delta,
                                eta=0.99 * delta, rng=rng)
    return max(worst_dot(u.T), worst_dot(vt))


def first_column():
    """Correct the second vector with `cgs`; return the largest dot product."""
    rng = np.random.default_rng(0)
    U, V = orthonormal(50, 2, rng), orthonormal(50, 2, rng)
    A = (U * [3, 1]) @ V.T
    u, _, vt, _ = wrapper._svdp(A, 2, irl_mode=False, kmax=10, delta=0,
                                elr=False, cgs=True, rng=rng,
                                v0=U @ [1, 3 * np.sqrt(EPS)])
    return max(worst_dot(u.T), worst_dot(vt))


def rank_one():
    """Return two singular values of a matrix of rank 1; the second is 0."""
    A = np.outer(np.arange(1., 33), np.arange(1., 33))
    s = wrapper._svdp(A, 2, irl_mode=False, rng=np.random.default_rng(0))[1]
    return (s / s[0]).tolist()


def large_entries():
    """Restart with a new vector; return the largest relative error."""
    worst = 0
    for seed in range(12):
        rng = np.random.default_rng(seed)
        A = 1e15 * (rng.integers(-3, 4, (30, 2)) @ rng.integers(-3, 4, (2, 30)))
        expected = np.linalg.svd(A, compute_uv=False)[:3]
        s = wrapper._svdp(A, 3, kmax=6, rng=rng)[1]
        worst = max(worst, np.abs(s - expected).max() / expected[0])
    return float(worst)


def start_from_singular_vector():
    """Return the largest singular value; the correct value is 30."""
    v0 = np.zeros(30)
    v0[-1] = 1
    A = np.diag(np.arange(1., 31))
    return float(wrapper._svdp(A, 1, kmax=6, v0=v0,
                               rng=np.random.default_rng(0))[1][0])


def subspace_size(shifts):
    """Return the number of vectors in the subspace; `kmax` asks for 20."""
    A = np.random.default_rng(0).standard_normal((30, 30))
    count = 0

    def matvec(x):
        nonlocal count
        count += 1
        return A @ x

    operator = LinearOperator(A.shape, matvec, rmatvec=lambda x: A.T @ x,
                              dtype=float)
    with contextlib.suppress(np.linalg.LinAlgError):
        wrapper._svdp(operator, 2, kmax=20, shifts=shifts, maxiter=1,
                      rng=np.random.default_rng(0))
    return count


def subspace_sizes():
    """Return the size of the subspace for four values of `shifts`."""
    return {str(shifts): subspace_size(shifts) for shifts in (None, 1, 5, 10)}


DEMOS = {demo.__name__: demo for demo in (
    restart_past_end, unset_list_past_end, single_columns, first_column,
    rank_one, large_entries, start_from_singular_vector, subspace_sizes)}


if __name__ == '__main__':
    label, path = sys.argv[1], Path(sys.argv[2])
    results = json.loads(path.read_text()) if path.exists() else {}
    results[label] = {name: demo() for name, demo in DEMOS.items()}
    path.write_text(json.dumps(results, indent=1) + '\n')
