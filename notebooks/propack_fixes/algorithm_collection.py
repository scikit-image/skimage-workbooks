"""Test `svds` on published matrices, for the workbook on_propack_algorithm.md.

Usage:
    python algorithm_collection.py download FOLDER
    python algorithm_collection.py run LABEL SOLVER WHICH MAXITER FOLDER \
        OUTPUT.jsonl [NUMBER]
    python algorithm_collection.py join algorithm_collection.json FILE.jsonl ...

`run` uses `svds` for one matrix or for all of them. WHICH is `SM`, `LM` or
`SM,LM`. MAXITER is `default` or a number. The other options have their default
values.
A result is *wrong* if a value, a residual or a dot product has an error above
1e-6, and there is no error message. The values and the residuals are relative
to the norm of the matrix.
"""
import json
import subprocess
import sys
import tarfile
from io import BytesIO
from pathlib import Path

import numpy as np
import scipy
from scipy.sparse import (csr_array, diags_array, eye_array, issparse, kron,
                          random_array)
from scipy.sparse.linalg import LinearOperator, svds

TOL = 1e-6
SEEDS = 0, 1
KS = 1, 6
SUITESPARSE = 'https://suitesparse-collection-website.herokuapp.com/MM/'
STC = 'https://raw.githubusercontent.com/oamarques/STCollection/master/DATA/'
NPZ = ('https://raw.githubusercontent.com/scipy/scipy/v1.18.0/scipy/sparse/'
       'linalg/tests/propack_test_data.npz')
GROUPS = {
    'HB': 'illc1033 jagmesh8 jpwh_991 lshp3025 nos3 plat1919 well1033 well1850 '
          'west0479 young1c',
    'Bai': 'dw2048 dwg961b pde2961 qc324', 'FIDAP': 'ex4',
    'JGD_BIBD': 'bibd_9_5 bibd_13_6', 'NYPA': 'Maragal_2 Maragal_3',
    'vanHeukelum': 'cage8'}
BIDIAGONAL = ('16_smallsv 20_graded 40_graded Kimura_429 bug316_gesdd bug414 '
              'gg_30_1D-5 glued_09b glued_09c glued_09d')


def download(folder):
    """Get the files of the matrices from collections, with `curl`."""
    urls = [f'{SUITESPARSE}{group}/{name}.tar.gz'
            for group, names in GROUPS.items() for name in names.split()]
    urls += [f'{STC}B_{name}.dat' for name in BIDIAGONAL.split()] + [NPZ]
    folder.mkdir(parents=True, exist_ok=True)
    for url in urls:
        path = folder / url.rsplit('/', 1)[1]
        if not path.exists():
            subprocess.run(['curl', '--fail', '--silent', '--show-error',
                            '--location', '--output', path, url], check=True)


def suitesparse(folder, name):
    with tarfile.open(folder / f'{name}.tar.gz') as archive:
        text = archive.extractfile(f'{name}/{name}.mtx').read()
    return csr_array(scipy.io.mmread(BytesIO(text)))


def bidiagonal(folder, name):
    data = np.loadtxt(folder / f'B_{name}.dat', skiprows=1, ndmin=2)
    return bands([data[:, 1], data[:-1, 2]], [0, 1], len(data))


def bands(diagonals, offsets, n):
    return csr_array(diags_array(diagonals, offsets=offsets, shape=(n, n)))


def orthogonal(n, rng):
    return np.linalg.qr(rng.standard_normal((n, n)))[0]


def ill_conditioned(power):
    rng = np.random.default_rng(0)
    return (orthogonal(100, rng) * np.linspace(1, 10.**power, 100)
            @ orthogonal(100, rng))


def equal_columns(n):
    A = np.random.default_rng(0).standard_normal((n, n))
    A[:, 0] = A[:, 9]
    return A


def repeated_ends():
    n, rng = 800, np.random.default_rng(0)
    sigma = np.r_[1, 1, .95, np.linspace(.9, .15, n - 6), .1, 1e-4, 1e-4]
    return orthogonal(n, rng) * sigma @ orthogonal(n, rng)


def laplacian(n):
    T, one = bands([-np.ones(n - 1), 2 * np.ones(n), -np.ones(n - 1)],
                   [-1, 0, 1], n), eye_array(n)
    return csr_array(kron(T, one) + kron(one, T))


def grcar(n):
    return bands([-np.ones(n - 1)] + [np.ones(n - i) for i in range(4)],
                 [-1, 0, 1, 2, 3], n)


def pseudospectrum(n, z):
    rng = np.random.default_rng(0)
    noise = random_array((n, n), density=10 / n, rng=rng,
                         data_sampler=rng.standard_normal)
    A = bands([3 * np.exp(-np.arange(n) / 10), .5 * np.ones(n - 1)], [0, 1], n)
    return csr_array(A + .1 * noise - z * eye_array(n))


def clement(n):
    k = np.arange(1., n)
    return bands([k[::-1], k], [-1, 1], n)


def matrices(folder):
    """Return the name of each matrix, and a function that makes it."""
    found = {}
    for s in 1, 2, 4, 6:
        found[f'clustered values, 1e-{s}'] = lambda s=s: csr_array(
            diags_array(np.r_[1 + np.arange(10) * 10.**-s, 2:101]))
    for s in 4, 7, 9, 12:
        found[f'ill-conditioned, 1e{s}'] = lambda s=s: ill_conditioned(s)
    found |= {
        'Grcar, 300': lambda: grcar(300), 'Grcar, 1000': lambda: grcar(1000),
        'two equal columns': lambda: equal_columns(200),
        'diagonal, 1 to 500': lambda: csr_array(diags_array(np.arange(1., 501))),
        'eight tiny values': lambda: csr_array(diags_array(np.r_[
            1e-10, 2e-10, 5e-10, 1e-9, 3e-9, 1e-8, 1e-6, 1e-4, 1:1001])),
        'repeated ends': repeated_ends,
        'Lauchli': lambda: csr_array(np.vstack(
            [np.ones((1, 200)), 1e-2 * np.eye(200)])),
        'Laplacian, 20 x 20 grid': lambda: laplacian(20),
        'pseudospectrum, 1': lambda: pseudospectrum(500, 1),
        'pseudospectrum, 1 + 0.5i': lambda: pseudospectrum(500, 1 + .5j),
        'pseudospectrum, 3.5': lambda: pseudospectrum(500, 3.5),
        'Clement': lambda: clement(300),
        'Hilbert': lambda: scipy.linalg.hilbert(50)}
    for name, key in ('illc1850', 'A_real'), ('mhd1280b', 'A_complex'):
        found[name] = lambda key=key: csr_array(np.load(
            folder / NPZ.rsplit('/', 1)[1], allow_pickle=True)[key].item())
    for names in GROUPS.values():
        for name in names.split():
            found[name] = lambda name=name: suitesparse(folder, name)
    for name in BIDIAGONAL.split():
        found[f'B_{name}'] = lambda name=name: bidiagonal(folder, name)
    return found


def dense_values(A, folder, name):
    """Return the singular values, and keep them for the next run."""
    path = folder / f'values_{name.replace(" ", "_")}.npy'
    if not path.exists():
        np.save(path, np.linalg.svd(A.toarray() if issparse(A) else A,
                                    compute_uv=False))
    return np.load(path)


def search(A, sigma, solver, maxiter, which, k, seed):
    """Return the kind of result, and the number of products."""
    products, AH = 0, A.conj().T

    def product(x, B=A):
        nonlocal products
        products += 1
        return B @ x.ravel()

    operator = LinearOperator(A.shape, product, dtype=A.dtype,
                              rmatvec=lambda x: product(x, AH))
    try:
        u, s, vt = svds(operator, k, which=which, solver=solver,
                        maxiter=maxiter, rng=np.random.default_rng(seed))
    except Exception:  # LinAlgError, or ArpackNoConvergence.
        return 'error', products
    order = np.argsort(-s)
    u, s, v = u[:, order], s[order], vt[order].conj().T
    expected = sigma[:k] if which == 'LM' else sigma[-k:]
    error = max(np.abs(s - expected).max() / sigma[0],
                np.linalg.norm(A @ v - u * s, axis=0).max() / sigma[0],
                np.abs(u.conj().T @ u - np.eye(k)).max(),
                np.abs(v.conj().T @ v - np.eye(k)).max())
    return 'right' if error < TOL else 'wrong', products


def run(label, solver, whiches, maxiter, folder, output, *numbers):
    folder = Path(folder)
    maxiter = None if maxiter == 'default' else int(maxiter)
    found = matrices(folder)
    for number in numbers or range(len(found)):
        name = list(found)[int(number)]
        A = found[name]()
        sigma = dense_values(A, folder, name)
        for which in whiches.split(','):
            for k in KS:
                for seed in SEEDS:
                    kind, products = search(A, sigma, solver, maxiter,
                                            which, k, seed)
                    row = dict(build=label, matrix=name, shape=A.shape,
                               zeros=int((sigma < 1e-13 * sigma[0]).sum()),
                               which=which, k=k, seed=seed, result=kind,
                               products=products)
                    with open(output, 'a') as file:
                        file.write(json.dumps(row) + '\n')


def join(output, *paths):
    rows = [line.strip() for path in paths
            for line in Path(path).read_text().splitlines()]
    Path(output).write_text('[\n' + ',\n'.join(sorted(rows)) + '\n]\n')


if __name__ == '__main__':
    command, *args = sys.argv[1:]
    if command == 'download':
        download(Path(args[0]))
    elif command == 'run':
        run(*args)
    else:
        join(*args)
