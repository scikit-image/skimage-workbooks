"""Measure `svds(..., solver='propack')` in the SciPy that runs this script.

Usage: python measure.py LABEL results.json [GROUP ...]

The script adds its counts to the JSON file, under LABEL. GROUP is one or more
of the names in `GROUPS`; the default is all of them. The workbooks
on_propack_crash.md and on_propack_smallest.md use this module too.
"""
import collections
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import scipy
from scipy.sparse.linalg import svds

# The usual effect of a crash; Windows gives 0xC0000005.
CRASH_SCRIPT = """
import numpy as np
from scipy.sparse.linalg import svds

A = np.random.default_rng(0).standard_normal((4, 4))
for i in range(100):  # Usually crashes on the first call.
    svds(A, k=1, solver='propack', which='SM', maxiter=1, rng=i)
"""


def run(code):
    """Run `code` in a new Python process; return the completed process."""
    return subprocess.run([sys.executable, '-B', '-c', code],
                          capture_output=True, text=True, timeout=120)


def outcome(process):
    """Classify a completed process from `run`."""
    if process.returncode not in (0, 1):
        return 'crash'
    if process.returncode == 0:
        return 'no error'
    return process.stderr.strip().splitlines()[-1].split(':')[0].split('.')[-1]


def corpus(n=900, dtype=float, part=0, parts=1):
    """Yield (shape name, matrix, k): random matrices, 2 to 59 on a side.

    With `parts`, yield one matrix in every `parts`, starting at `part`.
    """
    for i in range(part, n, parts):
        rng = np.random.default_rng([7, i])
        name = ('tall', 'square', 'wide')[i % 3]
        limits = (25, 60) if i % 2 else (2, 12)
        short, long = sorted(int(v) for v in rng.integers(*limits, size=2))
        long += long == short
        shape = {'tall': (long, short), 'wide': (short, long),
                 'square': (short, short)}[name]
        k = int(rng.integers(1, min(short, 4) + 1))
        A = rng.standard_normal(shape)
        if np.issubdtype(dtype, np.complexfloating):
            A = A + 1j * rng.standard_normal(shape)
        yield name, A.astype(dtype), k


def restart_corpus(n=1200, dtypes=(float, complex), part=0, parts=1):
    """Yield (type name, matrix, k): square matrices that need a restart.

    `k` is 2 to 5, and the matrices have 10k + 1 to 89 rows. The data types
    take turns.
    """
    for i in range(part, n, parts):
        rng = np.random.default_rng([99, i])
        k = int(rng.integers(2, 6))
        size = int(rng.integers(10 * k + 1, 90))
        A = rng.standard_normal((size, size))
        yield from as_type(A, k, dtypes[i % len(dtypes)], rng)


def decay_corpus(n=900, dtypes=(float, complex, np.float32), part=0, parts=1):
    """Yield (type name, matrix, k): the singular values are exp(-c i).

    The matrices have 100 to 299 rows and columns, `k` is 2 to 8, and `c` is
    0.02 to 1.
    """
    for i in range(part, n, parts):
        rng = np.random.default_rng([99, i])
        k = int(rng.integers(2, 9))
        M, N = rng.integers(100, 300, size=2)
        short = min(M, N)
        U = np.linalg.qr(rng.standard_normal((M, short)))[0]
        V = np.linalg.qr(rng.standard_normal((N, short)))[0]
        A = (U * np.exp(-rng.uniform(.02, 1.) * np.arange(short))) @ V.T
        yield from as_type(A, k, dtypes[i % len(dtypes)], rng)


def low_rank_corpus(n=600, part=0, parts=1):
    """Yield (group name, matrix, k): real matrices of rank 1 to 4.

    The matrices have 10 to 59 rows and columns. `k` is the rank, or larger by
    1 or 2, in turn.
    """
    for i in range(part, n, parts):
        rng = np.random.default_rng([11, i])
        rank = int(rng.integers(1, 5))
        M, N = rng.integers(10, 60, size=2)
        A = rng.standard_normal((M, rank)) @ rng.standard_normal((rank, N))
        yield f'k = rank + {i % 3}', A, rank + i % 3


def as_type(A, k, dtype, rng):
    """Yield (type name, `A` as `dtype`, k), with random phases if complex."""
    if np.issubdtype(dtype, np.complexfloating):
        A = A * np.exp(1j * rng.uniform(0, 6.28, A.shape))
    yield np.dtype(dtype).name, A.astype(dtype), k


def classify(A, k, which='SM', maxiter=None, solver='propack'):
    """Compare `svds` with the dense SVD of `A`.

    Return 'right', 'LinAlgError', 'wrong: zero' (a value is exactly 0),
    'wrong: other', or 'wrong vectors' (the values are right).
    """
    tol = np.linalg.norm(A) * np.sqrt(np.finfo(A.dtype).eps) * 10
    true = np.sort(np.linalg.svd(A, compute_uv=False))
    true = true[:k] if which == 'SM' else true[-k:]
    try:
        u, s, vh = svds(A, k=k, which=which, maxiter=maxiter, solver=solver,
                        rng=0)
    except np.linalg.LinAlgError:
        return 'LinAlgError'
    if not np.allclose(np.sort(s), true, rtol=0, atol=tol):
        return 'wrong: zero' if (s == 0).any() else 'wrong: other'
    good = (np.allclose(A @ vh.conj().T, u * s, rtol=0, atol=tol)
            and np.allclose(A.conj().T @ u, vh.conj().T * s, rtol=0, atol=tol)
            and np.allclose(vh @ vh.conj().T, np.eye(k), atol=1e-3)
            and np.allclose(u.conj().T @ u, np.eye(k), atol=1e-3))
    return 'right' if good else 'wrong vectors'


def tabulate(which='SM', full=False, dtype=float, solver='propack', n=900,
             part=0, parts=1):
    """Count results by group. `full` sets `maxiter` to at most min(M, N)."""
    counts = collections.defaultdict(collections.Counter)
    for name, A, k in corpus(n, dtype, part, parts):
        small = min(A.shape)
        size = 'min(M, N) <= 10k' if small <= 10 * k else 'min(M, N) > 10k'
        maxiter = min(10 * k, small) if full else None
        counts[f'{name}, {size}'][classify(A, k, which, maxiter, solver)] += 1
    return {group: dict(counts[group]) for group in sorted(counts)}


def tabulate_types(matrices, which='SM', **kwargs):
    """Count results by data type, for `restart_corpus` or `decay_corpus`."""
    counts = collections.defaultdict(collections.Counter)
    for name, A, k in matrices(**kwargs):
        counts[name][classify(A, k, which)] += 1
    return {name: dict(counts[name]) for name in sorted(counts)}


def merge(tables):
    """Add up tables from `tabulate`."""
    total = collections.defaultdict(collections.Counter)
    for table in tables:
        for group, counts in table.items():
            total[group].update(counts)
    return {group: dict(total[group]) for group in sorted(total)}


GROUPS = {
    'small': {
        'SM': {},
        'SM, float32': {'dtype': np.float32, 'n': 300},
        'SM, complex64': {'dtype': np.complex64, 'n': 300},
        'SM, complex128': {'dtype': np.complex128, 'n': 300},
        'SM, maxiter <= min(M, N)': {'full': True},
        'LM': {'which': 'LM'},
        'LM, maxiter <= min(M, N)': {'which': 'LM', 'full': True},
    },
    'decay': {'LM, decay': {'matrices': decay_corpus, 'which': 'LM'}},
    'low rank': {'LM, low rank': {'matrices': low_rank_corpus,
                                  'which': 'LM'}},
    'restart': {
        'SM, restart, 64-bit': {'matrices': restart_corpus},
        'SM, restart, 32-bit': {'matrices': restart_corpus,
                                'dtypes': (np.float32, np.complex64)},
    },
}
TABLES = {name: kwargs for group in GROUPS.values()
          for name, kwargs in group.items()}


def part_of(name, part, parts):
    """Run one part of a table in a new process."""
    command = [sys.executable, '-B', __file__, '--part', name, part, parts]
    process = subprocess.run([str(c) for c in command], capture_output=True,
                             text=True, check=True)
    # LAPACK can print its own messages here too.
    line = [s for s in process.stdout.splitlines() if s.startswith('{')][0]
    return json.loads(line)


def main(label, path, *groups, workers=6, parts=12):
    names = [name for group in groups or GROUPS for name in GROUPS[group]]
    crash = collections.Counter(outcome(run(CRASH_SCRIPT)) for _ in range(10))
    entry = {'scipy': scipy.__version__, 'crash script': dict(crash)}
    with ThreadPoolExecutor(workers) as pool:
        jobs = {name: [pool.submit(part_of, name, p, parts)
                       for p in range(parts)] for name in names}
        for name, futures in jobs.items():
            entry[name] = merge(f.result() for f in futures)
    path = Path(path)
    results = json.loads(path.read_text()) if path.exists() else {}
    results[label] = {**results.get(label, {}), **entry}
    path.write_text(json.dumps(results, indent=1) + '\n')


if __name__ == '__main__':
    if sys.argv[1] == '--part':
        name, part, parts = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
        count = tabulate_types if 'matrices' in TABLES[name] else tabulate
        print(json.dumps(count(**TABLES[name], part=part, parts=parts)))
    else:
        main(*sys.argv[1:])
