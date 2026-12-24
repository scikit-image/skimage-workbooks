"""Record two results that depend on the BLAS library.

Usage: python blas_results.py LABEL blas_results.json

The script adds the results of the SciPy that runs it to the JSON file, under
LABEL. The workbook on_propack_smallest.md uses this module too.
"""
import json
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy.sparse.linalg import svds

sys.path.insert(0, str(Path(__file__).parent))
import measure

EARLY_END = """
import numpy as np
from scipy.sparse.linalg import svds

A = np.zeros((30, 30))
A[0, 0] = 1
print(svds(A, k=3, solver='propack', which='SM', maxiter=4, rng=0)[1])
"""


def worst_dot(solver):
    """Return the largest dot product between two left or right vectors.

    The matrix is number 606 of `measure.decay_corpus`.
    """
    _, A, k = next(measure.decay_corpus(part=606))
    u, _, vh = svds(A, k=k, solver=solver, rng=0)
    return max(np.abs(x - np.eye(k)).max() for x in (u.T @ u, vh @ vh.T))


def main(label, path):
    process = measure.run(EARLY_END)
    message = [line.strip() for line in process.stderr.splitlines()
               if 'LinAlgError' in line or 'illegal' in line or 'BLAS' in line]
    entry = {
        'scipy': scipy.__version__,
        'dots': {name: worst_dot(name) for name in ('propack', 'arpack')},
        'early end': {'return code': process.returncode,
                      'message': message[-1] if message else ''},
    }
    path = Path(path)
    results = json.loads(path.read_text()) if path.exists() else {}
    results[label] = entry
    path.write_text(json.dumps(results, indent=1) + '\n')


if __name__ == '__main__':
    main(*sys.argv[1:])
