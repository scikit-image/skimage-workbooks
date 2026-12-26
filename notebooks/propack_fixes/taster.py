"""Show the faults that the PROPACK port fixes remove, one short call for each.

Usage: python taster.py

Each call runs in a new process, because some of them stop Python. The calls
to `svds` use the public interface. The calls to `_svdp` use its private
wrapper, with options that `svds` does not have.
"""
import subprocess
import sys

import scipy

SETUP = """
import numpy as np
from scipy.sparse.linalg import svds
from scipy.sparse.linalg._svdp import _svdp
np.set_printoptions(precision=6, suppress=True)
"""

CASES = {
    'crash at a restart (correct: 1)': """
A = np.diag(np.arange(1., 9))
print(svds(A, k=1, which='SM', maxiter=2, solver='propack', rng=0)[1])
""",
    'matrix of rank 1 (correct: 0, 11440)': """
x = np.arange(1., 33)
print(svds(np.outer(x, x), k=2, solver='propack', rng=0)[1])
""",
    'start from a singular vector (correct: 30)': """
A = np.diag(np.arange(1., 31))
print(svds(A, k=1, v0=np.eye(30)[-1], solver='propack', rng=0)[1])
""",
    'k larger than the rank, smallest (correct: an error)': """
A = np.zeros((30, 30))
A[0, 0] = 1
print(svds(A, k=3, which='SM', maxiter=4, solver='propack', rng=0)[1])
""",
    'reorthogonalization, _svdp (correct: 1, 0.954548, 0.911163)': """
rng = np.random.default_rng(0)
U, V = (np.linalg.qr(rng.standard_normal((100, 100)))[0] for _ in range(2))
A = (U * np.logspace(0, -2, 100)) @ V.T
delta = 2**-26
print(_svdp(A, 20, irl_mode=False, kmax=100, delta=delta, eta=.99 * delta,
            rng=rng)[1][:3])
""",
    'subspace with `shifts`, _svdp (correct: two equal rows)': """
A = np.random.default_rng(0).random((70, 70))
s = _svdp(A, 10, which='SM', kmax=70, shifts=32,
          rng=np.random.default_rng(0))[1]
print(np.sort(s)[:3], np.linalg.svd(A)[1][::-1][:3], sep='\\n')
""",
}


def run(code):
    """Run `code` in a new process; return its output, or how it stopped."""
    process = subprocess.run([sys.executable, '-c', SETUP + code],
                             capture_output=True, text=True, timeout=120)
    if process.returncode == 0:
        return process.stdout.strip()
    if process.returncode == 1:
        return process.stderr.strip().splitlines()[-1]
    return f'PYTHON STOPS, return code {process.returncode}'


if __name__ == '__main__':
    print('SciPy', scipy.__version__)
    for name, code in CASES.items():
        print(f'\n{name}\n' + '\n'.join(
            '    ' + line for line in run(code).splitlines()))
