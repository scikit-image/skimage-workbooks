---
title: 'On wrong smallest singular values from `svds` with `solver="propack"`'
date: '2026-12-24'
bibliography:
  - ../library.bib
  - ../scipy.bib
kernelspec:
  display_name: Python 3 (ipykernel)
  language: python
  name: python3
---

:::{related}
https://github.com/scipy/scipy/pull/14433 | Adds PROPACK to SciPy; its description says that PROPACK "seems to have trouble with extreme values of `shifts`", and it adds a test of the smallest values that is marked as an expected failure ([](#sec-small-reports))
https://github.com/scipy/scipy/pull/23531 | Rewrites PROPACK in C; [](#sec-small-fortran) shows that ten of the thirteen faults in this notebook are older
https://github.com/scipy/scipy/issues/16330 | Open issue on the tolerance of `svds`; it does not report wrong results from PROPACK
https://github.com/scipy/scipy/issues/26823 | Open issue on `eigsh`, which can miss eigenvalues that are exactly 0; a different solver and a different fault
https://github.com/scipy/scipy/issues/13902 | Closed issue on `svds` solvers that disagree, from before SciPy had PROPACK
:::

:::{changelog}
2026-12-26 | claude-code:claude-opus-5-6 | Time the full second patch for SciPy, against SciPy without it and ARPACK
2026-12-24 | claude-code:claude-opus-5-6 | Create workbook
:::

`scipy.sparse.linalg.svds` finds a few singular values of a matrix. With
`solver='propack'` and `which='SM'`, it must return the smallest ones. It often
returns 0, or another wrong value, and gives no error. This notebook finds six
faults that cause this. It finds four more that make the singular vectors
inaccurate, or that give wrong results in single precision. One more spoils the
vectors if $k$ is larger than the rank of the matrix, one can stop Python, and
one makes the subspace too small. It tests a fix for each, and compares the fixes with the published
algorithm.

The same solver can also crash. [](on_propack_crash.md) covers that problem,
which has a different cause.

$M$ and $N$ are the numbers of rows and columns of the matrix $A$, and $k$ is
the number of singular values to find. A *tall* matrix has $M > N$. A *wide*
matrix has $M < N$.

## Setup

```{code-cell} ipython3
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
```

```{code-cell} ipython3
# The function under test, and the module that calls the compiled code.
import scipy.sparse.linalg._svdp as wrapper
from scipy.sparse.linalg import svds

# Test scripts, shared with the other PROPACK notebook.
from propack_fixes import blas_results, measure
```

```{code-cell} ipython3
print('SciPy', scipy.__version__, '| NumPy', np.__version__)
```

```{code-cell} ipython3
# Slots 1 and 2 of the reference categorical palette.
C_NOW, C_FIXED = '#eb6834', '#2a78d6'
INK, MUTED = '#0b0b0b', '#52514e'
plt.rcParams.update({'figure.dpi': 110, 'font.size': 9, 'axes.titlesize': 9,
                     'axes.titlecolor': MUTED, 'figure.facecolor': 'white',
                     'axes.spines.top': False, 'axes.spines.right': False})
```

## The problem

Take a random matrix with 30 rows and 20 columns. Ask each solver for the
smallest singular value:

```{code-cell} ipython3
A = np.random.default_rng(0).standard_normal((30, 20))
true_smallest = np.linalg.svd(A, compute_uv=False)[-1]
found = {solver: svds(A, k=1, which='SM', solver=solver, rng=0,
                      return_singular_vectors=False)[0]
         for solver in ('arpack', 'propack')}
# The text below depends on this.
assert np.isclose(found['arpack'], true_smallest) and found['propack'] == 0
print('numpy.linalg.svd:', true_smallest)
print('svds, ARPACK    :', found['arpack'])
print('svds, PROPACK   :', found['propack'])
```

PROPACK gives 0, which would mean that the matrix is singular. It is not. There
is no error and no warning.

### How often

`measure.corpus` makes random matrices with 2 to 59 rows and columns, and $k$
from 1 to 4. A third are tall, a third are square, and a third are wide. Compare
`svds` with the dense SVD from NumPy for 60 of them, with default options:

```{code-cell} ipython3
def count(solver, n=60):
    """Classify `svds` on the corpus; ARPACK does not allow k = min(M, N)."""
    results = [measure.classify(A, k, solver=solver)
               for _, A, k in measure.corpus(n) if k < min(A.shape)]
    return pd.Series(results).value_counts()


counts = pd.DataFrame({'PROPACK': count('propack'),
                       'ARPACK': count('arpack')}).fillna(0).astype(int)
# The text below depends on this.
assert counts.loc['right', 'ARPACK'] == counts['ARPACK'].sum()
assert counts.loc['right', 'PROPACK'] < counts['PROPACK'].sum() / 2
counts
```

"Right" means that the values agree with the dense SVD. ARPACK is right for all
of these matrices. PROPACK is right for less than half.

[`measure.py`](propack_fixes/measure.py) did the same test with PROPACK for 900
matrices, in a build of the SciPy `main` branch. These are the
[saved results](propack_fixes/results.json):

```{code-cell} ipython3
saved = json.loads(Path('propack_fixes/results.json').read_text())


def show(table):
    """Return one table from the saved results as a data frame."""
    return pd.DataFrame(table).T.fillna(0).astype(int).rename_axis('matrices')


now = show(saved['main']['SM'])
# The text below depends on this.
assert now.to_numpy().sum() == 900 and now['right'].sum() == 321
large = now[now.index.str.contains('>')]
assert large['right'].sum() == 0 and large.to_numpy().sum() == 333
assert now.loc['tall, min(M, N) <= 10k', 'right'] == 0
now
```

The results fall into groups:

- If $\min(M, N) > 10k$, all 333 results are wrong. The default `maxiter` is
  $10k$, so this is every matrix that is larger than the default subspace.
- If $\min(M, N) \le 10k$, all the tall matrices are wrong, some of the square
  ones are wrong, and most of the wide ones are right.

## How PROPACK finds singular values

### Lanczos bidiagonalization

PROPACK builds two sets of orthonormal vectors, one pair at each step. They are
the columns of $U$ and $V$. At step $d$ they satisfy

$$
A V_d = U_{d+1} B_d
$$

where $B_d$ has $d + 1$ rows and $d$ columns, and is zero except on the diagonal
and just below it [@larsen1998lanczos_bidiagonalization]. The number $d$ is the *dimension* of the
Krylov subspace. `svds` calls its limit `maxiter`.

The singular values of the small matrix $B_d$ are the *Ritz values*. The large
Ritz values approach the large singular values of $A$ quickly. The small ones
are slow [@kokiopoulou2004computing_smallest].

(sec-small-restart)=

### Restart and shifts

If the answer is not accurate enough when $d$ reaches its limit, PROPACK
restarts. It keeps $k$ vector pairs, and builds the others again. It must first
choose a better starting vector.

The method applies $p = d - k$ *shifts* $\mu_1, \dots, \mu_p$
[@sorensen1992implicit_application]. The new starting vector is

$$
u_\text{new} \propto \prod_{i=1}^{p} (A A^\top - \mu_i^2 I) \, u_\text{old}
$$

Write $u_\text{old}$ as a sum of singular vectors of $A$. The part along the
vector with singular value $\sigma$ is multiplied by

$$
f(\sigma) = \prod_{i=1}^{p} (\sigma^2 - \mu_i^2)
$$

A shift removes the singular vectors whose $\sigma$ is near $\mu_i$. To find the
smallest values, the shifts must be the *large* Ritz values.

## A model in Python

This section writes the algorithm in NumPy, with a switch for each fix. The
model keeps all the vectors orthogonal at each step. PROPACK saves time here,
and corrects them only when needed ([](#sec-small-vectors)).

```{code-cell} ipython3
EPS = np.finfo(float).eps


def next_vector(x, Q, scale, retry, last):
    """Make `x` orthogonal to `Q`; return (length, unit vector, found).

    If nothing is left, try a random vector from `retry`. At the last step,
    do not try: return a zero vector, as PROPACK does.
    """
    def orthogonal(x):
        for _ in range(2):  # Twice, for accuracy.
            x = x - Q @ (Q.conj().T @ x)
        return x, np.linalg.norm(x)

    x, length = orthogonal(x)
    if length > scale:
        return length, x / length, True
    if last:
        return 0, 0 * x, True
    x, length = orthogonal(retry())
    if length > scale:
        return 0, x / length, True
    return 0, 0 * x, False


def extend(A, U, V, B, start, d, rng):
    """Extend the basis to `d` pairs; return (pairs found, no more exist)."""
    M, N = A.shape
    scale = np.linalg.norm(A) * max(M, N) * EPS
    for j in range(start, d):
        last = j == d - 1
        v = A.conj().T @ U[:, j]
        if j > 0:
            v = v - B[j, j - 1] * V[:, j - 1]
        B[j, j], V[:, j], found = next_vector(
            v, V[:, :j], scale, lambda: A.conj().T @ rng.random(M), last)
        if not found:
            return j, True
        u = A @ V[:, j] - B[j, j] * U[:, j]
        B[j + 1, j], U[:, j + 1], found = next_vector(
            u, U[:, :j + 1], scale, lambda: A @ rng.random(N), last)
        if not found:
            return j + 1, True
    return d, False
```

A shift is a series of rotations of $B$. The same rotations, collected in $P$
and $Q$, update $U$ and $V$:

```{code-cell} ipython3
def rotation(x, y):
    """Return the 2 by 2 rotation that turns (x, y) into (r, 0)."""
    r = np.hypot(x, y)
    c, s = (x / r, y / r) if r else (1, 0)
    return np.array([[c, -s], [s, c]])


def apply_shift(B, P, Q, shift, size):
    """Apply one shift to the first `size` columns of `B`, in place."""
    x, y = B[0, 0]**2 - shift**2, B[1, 0] * B[0, 0]
    for j in range(size):
        pair = [j, j + 1]
        G = rotation(x, y)
        B[pair] = G.T @ B[pair]
        P[:, pair] = P[:, pair] @ G
        if j < size - 1:
            G = rotation(B[j, j], B[j, j + 1])
            B[:, pair] = B[:, pair] @ G
            Q[:, pair] = Q[:, pair] @ G
            x, y = B[j + 1, j], B[j + 2, j]


def refine(values, bounds, complete):
    """Reduce the error bound of each Ritz value that is far from the others."""
    for i in range(len(values) - (not complete)):
        gap = min((abs(values[i] - values[j]) - max(bounds[i], bounds[j])
                   for j in (i - 1, i + 1) if 0 <= j < len(values)), default=0)
        if gap > bounds[i]:
            bounds[i] *= bounds[i] / gap
    return bounds
```

`smallest` is the main loop. Each `in fixes` is a place where PROPACK has one of
the first six faults. The next section takes them in turn:

```{code-cell} ipython3
FIXES = ['error', 'shifts', 'subspace', 'last row', 'bound', 'transpose']


def smallest(A, k, fixes=(), max_restarts=80, log=None):
    """Model of PROPACK for `which='SM'`; `log` collects Ritz values."""
    M, N = A.shape
    rng = np.random.default_rng(0)
    d = min(10 * k, M + 1, N + 1)
    if 'subspace' in fixes:
        d = min(d, M, N)
    U = np.zeros((M, d + 1), A.dtype)
    V = np.zeros((N, d), A.dtype)
    B = np.zeros((d + 1, d))
    u = rng.random(M)
    U[:, 0] = u / np.linalg.norm(u)
    start = 0
    for _ in range(max_restarts):
        d, finished = extend(A, U, V, B, start, d, rng)
        start = k

        # The Ritz values, and a bound for the error of each.
        short_side = M if 'last row' in fixes else min(M, N)
        small = B[:d + 1, :d].copy()
        if d == short_side:
            small[d] = 0
        left, ritz, _ = np.linalg.svd(small)
        bounds = np.abs(small[d, d - 1] * left[d, :d])
        if 'bound' in fixes and d == N:
            bounds[:] = 0
        bounds = refine(ritz, bounds, d == min(M, N))
        if log is not None:
            log.append(ritz[-1])
        if (bounds[-k:] <= 16 * EPS * ritz[0]).all():
            return ritz[-k:]
        if finished:
            break

        # Choose the shifts. The ones that are not set stay 0.
        shifts = np.zeros(d)
        limit = ritz[d - k - 1]
        for i in range(d - k if 'shifts' in fixes else min(k, d)):
            far = ritz[i] - bounds[i] - limit > 1e-3 * limit
            shifts[i] = ritz[i] if far else ritz[0]

        # Apply the shifts, then keep k pairs.
        P, Q = np.eye(d + 1), np.eye(d)
        for i in range(d - k):
            apply_shift(B[:d + 1, :d], P, Q, shifts[i], d - i)
        B[:] = np.tril(np.triu(B, -1))
        if np.iscomplexobj(A) and 'transpose' not in fixes:
            P, Q = P.T, Q.T
        U[:, :k + 1] = U[:, :d + 1] @ P[:, :k + 1]
        V[:, :k] = V[:, :d] @ Q[:, :k]
    if 'error' in fixes:
        raise np.linalg.LinAlgError('no convergence')
    return np.zeros(k)
```

The model stops after 80 restarts. PROPACK stops after 1000.

### Check the model

Compare the model, with no fixes, with SciPy. A result is right, wrong with a
value of exactly 0, or wrong with another value:

```{code-cell} ipython3
def classify_model(A, k, fixes):
    """Compare the model with the dense SVD, as `measure.classify` does."""
    true = np.linalg.svd(A, compute_uv=False)[-k:]
    try:
        values = smallest(A, k, fixes)
    except np.linalg.LinAlgError:
        return 'LinAlgError'
    if np.allclose(values, true, rtol=0, atol=1e-7 * np.linalg.norm(A)):
        return 'right'
    return 'wrong: zero' if (values == 0).any() else 'wrong: other'
```

```{code-cell} ipython3
real = [(A, k) for _, A, k in measure.corpus(36)]
in_model = pd.Series([classify_model(A, k, ()) for A, k in real], name='model')
in_scipy = pd.Series([measure.classify(A, k) for A, k in real], name='SciPy')
same = (in_model == in_scipy).sum()
# The text below depends on this.
assert same >= 0.8 * len(real)
print(f'same result: {same} of {len(real)}')
pd.crosstab(in_model, in_scipy)
```

The results agree for most of the matrices. These are the ones that differ:

```{code-cell} ipython3
differ = pd.DataFrame({'shape': [A.shape for A, _ in real],
                       'k': [k for _, k in real],
                       'model': in_model, 'SciPy': in_scipy}
                      )[in_model != in_scipy]
# The text below depends on this.
square = differ['shape'].map(lambda shape: shape[0] == shape[1])
assert (differ.loc[square, 'model'] == 'right').all()
assert differ.loc[~square, ['model', 'SciPy']].map(
    lambda result: result.startswith('wrong')).all(axis=None)
differ
```

For the square matrices, the model is right and SciPy is wrong. For the others,
both are wrong, with different values. This notebook does not find the reason
for these differences. The model and PROPACK make different rounding errors.

## Six faults that give wrong values

### No error (`error`)

PROPACK's own documentation says that `INFO = -1` means that the singular values
"did not converge". The SciPy wrapper raises `LinAlgError` if it gets a negative
value. The code for the restart method (`lansvd_irl.c`) never sets one.

When the loop ends with no result, the wrapper returns the array that it made
for the result, unchanged. Show this: replace `np.zeros` in the wrapper with a
function that fills its arrays with -7 if they are short enough to be the
result:

```{code-cell} ipython3
class FilledZeros:
    """Stand-in for NumPy in the wrapper; marks the array of results."""

    def __getattr__(self, name):
        return getattr(np, name)

    def zeros(self, shape, **kwargs):
        out = np.zeros(shape, **kwargs)
        if np.ndim(shape) == 0:  # Only the results have one dimension.
            out[:] = -7
        return out


wrapper.np = FilledZeros()
try:
    unchanged = svds(A, k=1, which='SM', solver='propack', rng=0,
                     return_singular_vectors=False)
finally:
    wrapper.np = np
# The text below depends on this.
assert unchanged[0] == -7
unchanged
```

(sec-small-shifts)=

### Too few shifts (`shifts`)

The restart needs $d - k$ shifts. The code sets $k$ of them:

```c
for (i = 0; i < k; i++)
```

The loop for the largest values sets the correct number,
`for (i = dim - 1; i >= k; i--)`. The shifts that are not set stay 0. With the
default options and a large matrix, $d = 10k$, so $k$ shifts are correct and
$8k$ are 0.

A shift of 0 removes the singular vectors with the smallest $\sigma$. Those are
the ones to find. Plot $f(\sigma)$ after the first restart for a matrix with
singular values 1, 2, ..., 30 and $k = 1$. The left panel uses the shifts that
PROPACK sets, and the correct ones. The right panel shows the smallest Ritz
value at each restart in the model:

```{code-cell} ipython3
rng = np.random.default_rng(0)
known = np.arange(1, 31)
left, _ = np.linalg.qr(rng.standard_normal((40, 30)))
right, _ = np.linalg.qr(rng.standard_normal((30, 30)))
known_matrix = left * known @ right.T

logs = {'too few shifts': [], 'all shifts': []}
smallest(known_matrix, 1, [], max_restarts=60, log=logs['too few shifts'])
smallest(known_matrix, 1, ['shifts'], max_restarts=60, log=logs['all shifts'])

# The Ritz values before the first restart, from the same starting vector.
d = 10
U, V, B = np.zeros((40, d + 1)), np.zeros((30, d)), np.zeros((d + 1, d))
u = np.random.default_rng(0).random(40)
U[:, 0] = u / np.linalg.norm(u)
extend(known_matrix, U, V, B, 0, d, rng)
ritz = np.linalg.svd(B, compute_uv=False)
all_shifts = ritz[:d - 1]
few_shifts = np.where(np.arange(d - 1) < 1, ritz[:d - 1], 0)


def log_factor(shifts):
    """Return log10 |f| at each singular value; the largest becomes 0."""
    f = np.abs(np.prod(known[:, None]**2 - shifts**2.0, axis=1))
    return np.log10(f / f.max())
```

```{code-cell} ipython3
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(8, 3))
for shifts, name, color, marker in [
        (few_shifts, 'too few shifts', C_NOW, 'o'),
        (all_shifts, 'all shifts', C_FIXED, 's')]:
    ax.plot(known, log_factor(shifts), marker=marker, ms=4, lw=1.5,
            color=color, label=name)
    ax2.plot(logs[name], marker=marker, ms=3, lw=1.5, color=color, label=name)
ax.set(xlabel=r'singular value $\sigma$', ylabel=r'$\log_{10} |f(\sigma)|$',
       title='What one restart keeps')
ax2.axhline(1, color=MUTED, lw=1, ls=':')
ax2.annotate('true value', (59, 1), xytext=(0, 4), ha='right', color=MUTED,
             textcoords='offset points')
ax2.set(xlabel='restart', ylabel='smallest Ritz value', ylim=(0, None),
        title='Progress to the smallest singular value')
ax2.legend(frameon=False)
fig.tight_layout()
```

```{code-cell} ipython3
few, full = log_factor(few_shifts), log_factor(all_shifts)
# The text below depends on this.
assert few[0] < -15 and full[0] > -1
assert np.isclose(logs['all shifts'][-1], 1)
assert min(logs['too few shifts']) > 1.5
print('log10 |f(1)|, too few shifts:', few[0].round(1))
print('log10 |f(1)|, all shifts    :', full[0].round(1))
print('smallest Ritz value found, too few shifts:',
      min(logs['too few shifts']))
```

One restart with too few shifts reduces the wanted vector by more than 15
orders of magnitude, compared with the vector that it keeps best. The loop
cannot recover, and the Ritz value stays away from 1.

The code is right if $d - k \le k$, so that there are no more shifts than kept
vectors. [](#sec-small-rerun) shows that some published tests have this property,
and do not find the fault.

The fix is `i < dim - k`. This is also the published method: with $d = k + p$,
the shifts are the $p$ largest Ritz values [@kokiopoulou2004computing_smallest].

A talk by the author of PROPACK suggests a reason for the zeros. For the largest
values, it replaces a bad shift with 0 [@larsen2001combining_implicit]. That is safe
there, because 0 is far from the wanted values. For the smallest values, 0 is
the worst choice. All the tests in the talk are for the largest values.

(sec-small-subspace)=

### A subspace that is too large (`subspace`)

The limit for $d$ is $\min(10k, M + 1, N + 1)$. But $V$ has $N$ rows, so it has
at most $N$ orthogonal columns, and $U$ has at most $M$. In a tall matrix, step
$N + 1$ finds no new vector. The code then puts 0 on the diagonal of $B$, and
$B$ gets a singular value that $A$ does not have:

```{code-cell} ipython3
tall = np.random.default_rng(1).standard_normal((9, 4))
true = np.linalg.svd(tall, compute_uv=False)
larger, exact = (smallest(tall, 1, ['error', 'shifts', *more])
                 for more in ([], ['subspace', 'last row']))
from_scipy = svds(tall, k=1, which='SM', solver='propack', rng=0,
                  return_singular_vectors=False)
# The text below depends on this.
assert np.isclose(larger, 0) and np.isclose(from_scipy, 0)
assert np.isclose(exact, true[-1])
print('true smallest value    :', true[-1])
print('SciPy                  :', from_scipy)
print('model, d up to N + 1   :', larger)
print('model, d up to N, and the next fix:', exact)
```

The fix is a limit of $\min(10k, M, N)$.

### The last row of $B$ (`last row`)

$B$ has one more row than columns. In a wide or square matrix, when $d = M$,
the last row is 0, because $U$ can have no more columns. The code then ignores
that row.

The code uses the test $d = \min(M, N)$. For a tall matrix this is true at
$d = N$, where $U$ can still have more columns. The code ignores a row that is
not 0:

```{code-cell} ipython3
U, V, B = np.zeros((9, 5)), np.zeros((4, 4)), np.zeros((5, 4))
U[:, 0] = 1 / 3
extend(tall, U, V, B, 0, 4, np.random.default_rng(0))
with_row = np.linalg.svd(B, compute_uv=False)
without_row = np.linalg.svd(B[:4], compute_uv=False)
# The text below depends on this.
assert np.allclose(with_row, true) and not np.allclose(without_row, true)
pd.DataFrame({'A': true, 'B': with_row, 'B without its last row': without_row})
```

The fix is the test $d = M$. The same test is in the code for the singular
vectors, and in the code for the largest values
([](#sec-small-largest)).

### The error bound for a complete basis (`bound`)

When $d = N$, the columns of $V$ are a complete basis, and the values of $B$ are
exact, as the last table shows. The error bound does not know this, and is not
0. With the first four fixes, the code can then restart with nothing to improve,
until it gives up:

```{code-cell} ipython3
try:
    smallest(tall, 4, ['error', 'shifts', 'subspace', 'last row'])
    message = 'no error'
except np.linalg.LinAlgError as error:
    message = str(error)
with_bound = smallest(tall, 4, FIXES)
# The text below depends on this.
assert message == 'no convergence' and np.allclose(with_bound, true)
print('without this fix:', message)
print('with this fix   :', with_bound)
```

In the model, a restart that is not needed can also give a wrong value of 0
([](#sec-small-each)). The fix sets the bounds to 0 when $d = N$.

(sec-small-transpose)=

### The wrong product for complex matrices (`transpose`)

After the shifts, PROPACK multiplies $U$ by $P$ and $V$ by $Q$. For a complex
matrix, it uses its own function to multiply a complex matrix by a real one.
The function has an argument that says whether to transpose the second matrix.
It ignores the argument, and always transposes:

```c
(void)transb;  // Unused parameter
...
// Always compute C = A * B^T
```

The restart asks for no transpose, so it gets the wrong product. The new columns
of $U$ and $V$ no longer match $B$, and are not orthogonal. The code that
calculates singular vectors asks for a transpose, and is right.

The fix is to use the argument.

(sec-small-each)=

## What each fix does

Add the fixes one at a time in the model, for 36 real matrices and 36 complex
ones:

```{code-cell} ipython3
cplx = [(A, k) for _, A, k in measure.corpus(36, complex)]


def tally(matrices, fixes):
    """Count the results of the model."""
    return pd.Series([classify_model(A, k, fixes)
                      for A, k in matrices]).value_counts()


steps = {'none': []}
for i, name in enumerate(FIXES, 1):
    steps[f'+ {name}'] = FIXES[:i]
progress = pd.concat({
    kind: pd.DataFrame({step: tally(matrices, fixes)
                        for step, fixes in steps.items()}).T
    for kind, matrices in [('real', real), ('complex', cplx)]
}).fillna(0).astype(int)
# The text below depends on this.
assert progress.loc[('real', '+ bound'), 'right'] == len(real)
assert progress.loc[('complex', '+ bound'), 'right'] < len(cplx)
assert progress.loc[('complex', '+ transpose'), 'right'] == len(cplx)
progress
```

The first five fixes make all the real matrices right. The complex ones need
the sixth.

Now take away one fix at a time, from the full set:

```{code-cell} ipython3
without = pd.DataFrame({
    f'without {name}': tally(cplx, [fix for fix in FIXES if fix != name])
    for name in FIXES}).T.reindex(
        columns=['right', 'wrong: zero', 'wrong: other', 'LinAlgError']
    ).fillna(0).astype(int)
# The text below depends on this.
assert (without['right'].drop('without error') < len(cplx)).all()
assert without.loc['without error', 'right'] == len(cplx)
without
```

Without any one of the last five fixes, some results are not right. Without
`error`, all of these are right, because each search ends with a result. That fix
matters when a search does not converge.

(sec-small-build)=

## The fixes in SciPy

[This patch](propack_fixes/smallest.patch) makes the six changes in the C code
and the Python wrapper, for all four data types. `measure.py` tested a build of
SciPy `main` with this patch and the [crash patch](propack_fixes/crash.patch).
The crash patch alone does not change these counts.

```{code-cell} ipython3
fixed = saved['main + both patches']
assert saved['main + crash.patch']['SM'] == saved['main']['SM']


def total(table):
    """Add up the groups of one table."""
    return show(table).sum()


names = {'SM': 'float64', 'SM, float32': 'float32',
         'SM, complex64': 'complex64', 'SM, complex128': 'complex128'}
builds = {'before': saved['main'], 'after': fixed}
in_build = pd.concat({
    label: pd.DataFrame({build: total(results[name])
                         for build, results in builds.items()}).T
    for name, label in names.items()}).fillna(0).astype(int)
# The text below depends on this.
after = in_build.xs('after', level=1)
assert (after['wrong: zero'] + after['wrong: other'] == 0).all()
assert after['wrong vectors'].sum() == 3 and after['LinAlgError'].sum() == 2
in_build
```

After the patch, no call for these matrices returns a wrong singular value. Two
calls of 1800 raise `LinAlgError`. Three calls give the right values, but
singular vectors that are less accurate than the test allows.
[](#sec-small-vectors) finds the reason for those three.

SciPy's own tests for PROPACK and `svds` ran on the same build. That run is not
part of this notebook:

- 580 tests pass.
- `test_shifts_accuracy`, marked as an expected failure since 2021, now passes.
- `test_shifts` with `shifts=0` fails for two data types. With no shifts, a
  restart changes nothing. The search does not converge, and the patched code
  says so with `LinAlgError`. The test expects no error. It does not check the
  values.

(sec-small-largest)=

### The largest values with the last row fault

The test for the last row is also in the code for the largest values. It gives
wrong values there too, if the caller sets `maxiter` to exactly $N$ for a tall
matrix:

```{code-cell} ipython3
largest = svds(tall, k=1, which='LM', solver='propack', maxiter=4, rng=0,
               return_singular_vectors=False)
default = svds(tall, k=1, which='LM', solver='propack', rng=0,
               return_singular_vectors=False)
# The text below depends on this.
assert np.isclose(default, true[0]) and not np.isclose(largest, true[0])
print('true largest value:', true[0])
print('default maxiter   :', default)
print('maxiter=4         :', largest)
```

```{code-cell} ipython3
largest_table = pd.concat({
    name: pd.DataFrame({build: total(results[name])
                        for build, results in builds.items()}).T
    for name in ['LM', 'LM, maxiter <= min(M, N)']}).fillna(0).astype(int)
# The text below depends on this.
assert saved['main']['LM'] == fixed['LM']
wrong = ['wrong: other', 'wrong vectors']
assert largest_table.loc['LM', wrong].to_numpy().sum() == 0
assert largest_table.loc[('LM, maxiter <= min(M, N)', 'after'),
                         wrong].sum() == 0
largest_table
```

With the default `maxiter`, all these results are right or give an error. The
patch does not change those counts. With `maxiter` of at most $\min(M, N)$, the
patch removes all the wrong results.

(sec-small-vectors)=

## Four faults that spoil the vectors

### A larger test

`measure.restart_corpus` makes 1200 square matrices that are all larger than the
default subspace. $k$ is 2 to 5, and there are $10k + 1$ to 89 rows. Half are
real and half are complex. Test the build with the two patches again:

```{code-cell} ipython3
def restarts(label):
    """Count the results of one build for `restart_corpus`."""
    return pd.DataFrame({bits: total(saved[label][f'SM, restart, {bits}'])
                         for bits in ('64-bit', '32-bit')}).T


two = restarts('main + both patches').fillna(0).astype(int)
wrong = ['wrong: zero', 'wrong: other', 'wrong vectors']
# The text below depends on this.
assert (two.sum(axis=1) == 1200).all()
assert two.loc['64-bit', wrong].sum() == 38
assert two.loc['64-bit', 'wrong: other'] == 7
assert two.loc['32-bit', wrong].sum() == 53
two
```

In 64-bit precision, 38 results of 1200 are wrong with no error, and 7 of those
have wrong singular values. In 32-bit precision, 53 are wrong, and most of these
have a value of 0. The first six fixes are not enough.

### How PROPACK keeps the vectors orthogonal

In exact arithmetic, each new vector is orthogonal to all the earlier ones.
Rounding errors spoil this as the steps continue. To correct a vector at each
step is slow. PROPACK calculates an *estimate* of the largest dot product
between the new unit vector and the earlier ones, and does not look at the
vectors [@larsen1998lanczos_bidiagonalization]. When the estimate is more than
$\delta = \sqrt{\epsilon}$, about $1.5 \times 10^{-8}$, PROPACK corrects the
vector. This is *partial reorthogonalization*. The $\delta$ is SciPy's default;
Larsen's report uses $\sqrt{\epsilon / d}$, and his later talk uses
$\sqrt{\epsilon / (2d + 1)}$ [@larsen2001combining_implicit]. Both are smaller.

The estimate is a recurrence. It uses the numbers in $B$, and it is only valid
if $A V = U B$ is true to rounding error. If the estimate is too low, PROPACK can
calculate false singular values [@larsen1998lanczos_bidiagonalization].

(sec-small-ranges)=

### Columns that are not corrected (`ranges`)

PROPACK corrects the new vector against some of the earlier columns. It gives
them as a list of ranges, each with a first and a last column. The next entry
is an end marker. Compare the loops in Fortran and in C:

```fortran
do while (p.le.k .and. p.gt.0 .and. p.le.q)
```

```c
while ((start <= k) && ((start < end) || ((start == 0) && (end == 0) && (idx == 0))))
```

Fortran accepts a range of one column, where `p` equals `q`. C accepts it only
for column 0. These are copies of the two loops, with columns counted from 0:

```{code-cell} ipython3
def columns_fortran(ranges, k):
    """Return the columns that the Fortran loop corrects against."""
    done = []
    for start, end in ranges:
        if not (start <= k and start <= end):
            break
        done += range(start, end + 1)
    return done


def columns_c(ranges, k):
    """Return the columns that the C loop corrects against."""
    done = []
    for i, (start, end) in enumerate(ranges):
        if not (start <= k and (start < end or (start == end == i == 0))):
            break
        done += range(start, end + 1)
    return done


# Correct against column 2, and columns 5 to 7. The end marker is 10.
ranges = [(2, 2), (5, 7), (10, 10)]
in_fortran, in_c = columns_fortran(ranges, 9), columns_c(ranges, 9)
# The text below depends on this.
assert in_fortran == [2, 5, 6, 7] and in_c == []
print('Fortran:', in_fortran)
print('C      :', in_c)
```

The C loop stops at the first range of one column. It does not use that range,
or any range after it. The code then resets the estimate for all of the columns
in the list, as if the correction was complete.

The test `start < end` hides two other errors, so it must not change alone:

- At a restart, the code calls this function with `k0`, but the last column is
  `k0 - 1`. With `start <= end`, the end marker becomes a range, and the new
  vector is corrected against itself.
- PROPACK fills the list with 0 before it starts. In Fortran, columns start at 1,
  and the test `p.gt.0` stops the loop at a 0. The list is empty. In C, 0 is the
  first column, so a list of zeros is a range that repeats.

PROPACK can use the list before it writes one, if it must replace a vector in the
first steps. This is the C loop with only `start <= end`, for such a list:

```{code-cell} ipython3
def columns_half_fixed(ranges, k):
    """Return the columns for a C loop that has only `start <= end`."""
    done = []
    for start, end in ranges:
        if not (start <= k and start <= end):
            return done, 'stops'
        done += range(start, end + 1)
    return done, 'reads past the end of the list'


def columns_fixed(ranges, k):
    """Return the columns for the C loop with the full fix."""
    done = []
    for start, end in ranges:
        if not (0 <= start <= k and start <= end):
            return done, 'stops'
        done += range(start, end + 1)
    return done, 'reads past the end of the list'


zeros, unset = [(0, 0)] * 5, [(-1, -1)] * 5
# The text below depends on this.
assert columns_half_fixed(zeros, 3) == ([0] * 5,
                                        'reads past the end of the list')
assert columns_fixed(unset, 3) == ([], 'stops')
assert columns_fixed(ranges, 9) == (in_fortran, 'stops')
print('filled with 0, only `start <= end`:', columns_half_fixed(zeros, 3))
print('filled with -1, full fix          :', columns_fixed(unset, 3))
```

A build with only `start <= end` and `k0 - 1` crashed for a diagonal matrix, with
a singular vector as the starting vector. That run is not part of this notebook.

The fix has four parts:

- The loops test `start >= 0`, `start <= k` and `start <= end`. This includes the
  loops for the option `cgs`, which now have `start < k`.
- The code fills the list with -1, not 0.
- `dset_mu`, which reads the same list, stops at a negative entry.
- The call at a restart passes `k0 - 1`.

This fault can affect the default `which='LM'`, which does not restart. This is
one matrix from `measure.decay_corpus`, whose singular values decrease
exponentially. The table gives the largest dot product between two left or right
vectors. The value for PROPACK depends on rounding error, and so on the computer
and its BLAS (the library for matrix products). The first two columns are
[saved results](propack_fixes/blas_results.json) from
[`blas_results.py`](propack_fixes/blas_results.py) on a Mac: one with the BLAS
from Apple (Accelerate), and one with PROPACK built with OpenBLAS. The last column is from the
SciPy in this notebook:

```{code-cell} ipython3
by_blas = json.loads(Path('propack_fixes/blas_results.json').read_text())
dots = pd.DataFrame({f'{name} (saved)': entry['dots']
                     for name, entry in by_blas.items()})
# The text below depends on this.
assert (dots.loc['propack'] > 50 * np.sqrt(EPS)).all()
assert (dots.loc['arpack'] < 1e-14).all()
dots['this SciPy'] = [blas_results.worst_dot(solver) for solver in dots.index]
print('target', np.sqrt(EPS))
dots
```

In the saved results, the vectors from PROPACK are more than 50 times further
from orthogonal than $\delta$. On another computer, the same matrix can give a
value near $\delta$. In 900 of these matrices, the SciPy `main` branch has one
result with inaccurate vectors. This count is from one computer, and it can also
change with rounding error. The fix removes the inaccurate result:

```{code-cell} ipython3
decay = pd.DataFrame({
    name: total(saved[label]['LM, decay'])
    for name, label in [('before', 'main'),
                        ('+ ranges', 'two patches + ranges')]
}).T.fillna(0).astype(int)
# The text below depends on this.
assert saved['main']['LM, decay'] == saved['main + both patches']['LM, decay']
assert decay['wrong vectors'].tolist() == [1, 0]
decay
```

(sec-small-estimate)=

### An estimate that starts too low (`estimate`)

After a restart, PROPACK sets the estimate for the columns that it keeps to
about $10^{-15}$. It then continues the recurrence. But $A V = U B$ is no
longer true to rounding error, because PROPACK does not correct each vector.

One of the three matrices from the first test shows this. A build with
[extra print statements](propack_fixes/trace.patch) recorded, at each step, the
estimate and the true value for the new column of $U$. This build does not have
the `estimate` fix: apply all the patches, and remove `doption[0] = 0.0` from
`dlansvd_irl`. The [record](propack_fixes/trace.json) also has the largest column
norm of $A V - U B$ after each restart, divided by the largest Ritz value:

```{code-cell} ipython3
record = json.loads(Path('propack_fixes/trace.json').read_text())
trace = pd.DataFrame(record['steps'], columns=record['columns'])
ratio = trace['true'] / trace['estimate']
first = trace['cycle'] == 0
# The text below depends on this.
assert ratio[first][2:].max() < 0.1
assert ratio[~first].max() > 1e7
assert trace.loc[first, 'true'].max() < 1e-9
assert trace.loc[~first, 'true'].max() > 1e-4
assert min(record['residuals']) > 1e-11 and max(record['residuals']) > 1e-7
print('A V - U B after each restart:', record['residuals'])
print('largest true / estimate, before the first restart:', ratio[first].max())
print('largest true / estimate, after it                :', ratio[~first].max())
```

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(8, 3))
for cycle, rows in trace.groupby('cycle'):
    label = {} if cycle else {'label': 'estimate'}
    ax.plot(rows.index, rows['estimate'], lw=1.5, color=C_FIXED, **label)
    label = {} if cycle else {'label': 'true value'}
    ax.plot(rows.index, rows['true'], lw=1.5, color=C_NOW, **label)
    if cycle:
        ax.axvline(rows.index[0] - .5, color=MUTED, lw=.6)
ax.axhline(np.sqrt(EPS), color=INK, lw=1, ls=':')
ax.annotate(r'$\delta$', (len(trace), np.sqrt(EPS)), xytext=(3, 0),
            textcoords='offset points', va='center', color=INK)
ax.set(yscale='log', ylim=(1e-16, 1e2), xlim=(0, len(trace)), xlabel='step',
       ylabel='largest dot product',
       title='Vertical lines are restarts. Estimates above 1 are possible.')
ax.legend(frameon=False, ncols=2, loc='upper right')
fig.tight_layout()
```

Before the first restart, the estimate becomes larger than the true value within
a few steps, which is safe. After a restart it can be more than $10^7$ times too
small. The true value then goes far above $\delta$, and PROPACK does not
correct the vector in time.

The test for convergence uses only $B$, so it does not see this. The code
reports success.

The fix is to correct each vector against all the others after the first
restart. A separate experiment kept partial reorthogonalization, but gave the
recurrence the true size of $A V - U B$. That also kept the vectors orthogonal,
for the two matrices that it tried. It is not part of this notebook. It needs
extra products with $A$.

[](#sec-small-performance) measures the cost of the fix.

(sec-small-published)=

### The published method is not enough

PROPACK's author knew that a restart can spoil the vectors. His talk gives a
method that costs less than the fix above [@larsen2001combining_implicit]. After each
restart, correct the last column of $U$ and the last column of $V$ against the
other columns. Then continue with partial reorthogonalization. A later paper uses
the same method [@kokiopoulou2004computing_smallest].

PROPACK does only half of this. `dlanbpro` corrects the last column of $U$. No
code corrects the last column of $V$, in Fortran or in C.

[This patch](propack_fixes/published.patch) goes on top of the other three. It
replaces the `estimate` fix with the full method, and uses the $\delta$ from the
talk. [A second patch](propack_fixes/all_columns.patch) goes on top of that one.
It corrects all the columns that PROPACK keeps, not only the last ones. Test both
on the matrices of `measure.restart_corpus`, and the published method with
SciPy's $\delta$ too:

```{code-cell} ipython3
methods = {'no estimate fix': 'three patches, no estimate',
           'published method': 'published method, delta of SciPy',
           'published method, smaller delta':
               'published method, delta of the talk',
           'all kept columns, smaller delta':
               'all kept columns, delta of the talk',
           'estimate fix': 'main + three patches'}
published = pd.DataFrame({
    name: restarts(label).loc['64-bit'] for name, label in methods.items()
}).T.fillna(0).astype(int)
# The text below depends on this.
assert published['right'].tolist() == [1179, 1170, 1191, 1190, 1200]
published
```

No method here except the `estimate` fix removes the wrong results. With SciPy's
$\delta$, the published method gives 30 wrong results of 1200. There are 21
without it. With the smaller $\delta$, 9 are wrong. To correct all the columns
that PROPACK keeps does not help: 10 are wrong.

Extra print statements recorded the largest dot product of two columns, at the
start and at the end of the steps between two restarts. The
[record](propack_fixes/restart_loss.json) is for the 600 real matrices. It lists
the first time that each matrix had a dot product above $10^{-7}$. This is the
[patch](propack_fixes/restart_loss.patch) for the published method with the
smaller $\delta$:

```{code-cell} ipython3
loss = json.loads(Path('propack_fixes/restart_loss.json').read_text())
rows = {}
for name, label in list(methods.items())[1:]:
    entry = loss[label]
    lost = pd.DataFrame(entry['lost'], columns=entry['columns'])
    rows[name] = {'matrices with a loss': len(lost),
                  'and a wrong result': (lost['result'] != 'right').sum(),
                  'restarts before it, at least': lost['extension'].min(),
                  'largest at start': lost['at start'].max(),
                  'largest at end': lost['at end'].max()}
losses = pd.DataFrame(rows).T
# The text below depends on this.
assert losses['matrices with a loss'].tolist() == [119, 51, 70, 0]
assert losses['and a wrong result'].tolist() == [20, 4, 7, 0]
assert (losses['restarts before it, at least'].dropna() >= 1).all()
assert losses['largest at start'].max() < np.sqrt(EPS)
losses
```

The columns are good at the start: every dot product is below SciPy's $\delta$.
They become bad in the steps that follow, and only after a restart. So the
columns that PROPACK keeps are not the cause. The cause is the estimate, which
still starts too low. With the `estimate` fix, which does not use the estimate
after a restart, there is no loss.

When the columns are already bad, the published method cannot repair them. With
SciPy's $\delta$, the last column of $V$ was still bad after its correction at
some restarts. At each of them, the other columns were bad too:

```{code-cell} ipython3
entry = loss['published method, delta of SciPy']
# The text below depends on this.
assert entry['bad last column'] == entry['bad last column, others bad'] == 15
print('restarts                              :', entry['restarts'])
print('last column of V bad after correction :', entry['bad last column'])
print('and another column of V bad           :',
      entry['bad last column, others bad'])
```

To subtract the projection on each column removes the overlap only if those
columns are orthogonal to each other.

[](#sec-small-published-cost) compares the times. The talk says that the method
was enough in practice, and that there is no proof. Its tests are for the
largest values.

### A new vector that is corrected against itself (`new vector`)

A restart can leave a vector of exactly 0. PROPACK then makes a random vector,
and corrects it against the columns that it keeps. The code passes `k0`, but the
last column is `k0 - 1`. Column `k0` is the new vector. It has not been scaled
to length 1, so the correction makes it grow:

```{code-cell} ipython3
new = 5 * np.ones(4)  # Length 10.
corrected = new - (new @ new) * new
# The text below depends on this.
assert np.isclose(np.linalg.norm(corrected), 990)
print('length before:', np.linalg.norm(new))
print('length after :', np.linalg.norm(corrected))
```

The large length goes into $B$. The fix is `k0 - 1`.

The function that makes the new vector has a second error. In Fortran, its
argument is the number of earlier columns, and the test `j.ge.1` means "at least
one". In C, the argument is the index of the last column, but the test is still
`j >= 1`. If there is one earlier column, the index is 0, and the function does
not correct the vector. The fix is `j >= 0`. The first calls, which have no
earlier columns, must then pass -1.

This does not need a restart. A vector of 0 also occurs if $k$ is larger than the
rank of $A$. So the fault gives wrong values for the default `which='LM'` too.
This matrix has rank 1:

```{code-cell} ipython3
x = np.arange(1., 33)
rank_1 = np.outer(x, x)
two_largest = np.sort(svds(rank_1, k=2, solver='propack', rng=0)[1])
# The text below depends on this.
assert np.isclose(two_largest[1], x @ x) and two_largest[0] > 1000
print('true   :', np.array([0, x @ x]))
print('PROPACK:', two_largest)
```

The second value must be 0. A build with this fix gives $2 \times 10^{-13}$.
That run is not part of this notebook.

### An estimate of the size of $A$ that overflows (`norm`)

At a restart, the code estimates the norm of $A$ from $B$. It divides by the
largest entry so far, to prevent overflow:

```c
amax = fmax(amax, fmax(B[j], B[j + ldb]));
```

The entries can be negative after a restart, and the code does not use their
absolute values. These are values from a restart in single precision:

```{code-cell} ipython3
alpha, beta = np.float32(-12), np.float32(3.2e-30)


def norm_term(largest):
    """Return one term of the estimate, as the code calculates it."""
    with np.errstate(over='ignore'):
        return largest * np.sqrt((alpha / largest)**2 + (beta / largest)**2)


as_now = norm_term(max(np.float32(0), alpha, beta))
with_abs = norm_term(max(abs(alpha), abs(beta)))
# The text below depends on this.
assert np.isinf(as_now) and np.isclose(with_abs, 12)
print('now                 :', as_now)
print('with absolute values:', with_abs)
```

If the estimate is infinite, PROPACK finds that every new vector is too small to
use, and puts 0 in $B$. The fix is to use absolute values.

The published estimate is the largest absolute column sum of $B^\top B$
[@larsen1998lanczos_bidiagonalization]. The code adds products of entries, such as
$\alpha_j \beta_j$, with their signs. A negative product makes the estimate too
small. [This patch](propack_fixes/norm_terms.patch) uses the absolute values of
the products too. It changes no count in this notebook, but it makes the code
agree with the formula. It goes on top of `deflation.patch`.

(sec-small-invariant)=

### A subspace that ends too early (`invariant`)

If PROPACK cannot make a new vector, the subspace is complete, and the search
stops. Its size $d$ can then be less than $k$. For the smallest values, the code
reads the last $k$ of the $d$ values:

```c
i = dim - *neig;
```

This index is negative if $d < k$. The code reads entries before the start of the
array, and can count more values than there are. It then gives BLAS sizes that do
not agree. Some BLAS libraries stop the process. This is a matrix of rank 1:

```{code-cell} ipython3
print(blas_results.EARLY_END)
early_end = pd.DataFrame({name: entry['early end']
                          for name, entry in by_blas.items()}).T
# The text below depends on this.
assert early_end.loc['Accelerate', 'return code'] == 255
assert 'BLAS error' in early_end.loc['Accelerate', 'message']
assert 'LinAlgError' in early_end.loc['OpenBLAS', 'message']
early_end.style.set_properties(**{'text-align': 'left'})
```

These are saved results from the same two builds. The BLAS from Apple stops
Python, and there is no exception to catch. With OpenBLAS, `svds` raises
`LinAlgError`. The call sets `maxiter=4` so that each run with the BLAS from Apple
gives the same result. In a separate test without it, 34 of 40 runs stopped, and
6 raised `LinAlgError`.

The Fortran code has the same index. The fix is to start at 0 if the index is
negative. The call then raises `LinAlgError`, with the message "An invariant
subspace of dimension 1 was found".

The `new vector` fix makes this fault easier to reach. Without that fix, PROPACK
often accepts a wrong vector, and continues. So the two fixes must go together,
and `vectors.patch` has both. For some matrices with a rank less than $k$, `svds`
then raises `LinAlgError` where it returned wrong values before.

(sec-small-four)=

### The four fixes in SciPy

[This patch](propack_fixes/vectors.patch) goes on top of the other two. It has the
four fixes, and the `invariant` fix. Add the four one at a time to the build with
the two patches. The builds from "+ new vector" also have the `invariant` fix:

```{code-cell} ipython3
added = {'two patches': 'main + both patches',
         '+ ranges': 'two patches + ranges',
         '+ estimate': 'two patches + ranges, estimate',
         '+ new vector': 'two patches + ranges, estimate, new vector',
         '+ norm': 'main + three patches',
         'estimate, no other': 'two patches + estimate only'}
adding = pd.concat({name: restarts(label) for name, label in added.items()}
                   ).fillna(0).astype(int).swaplevel().sort_index(
                       level=0, ascending=False, sort_remaining=False)
double, single = adding.loc['64-bit'], adding.loc['32-bit']
# The text below depends on this.
assert double.loc['+ ranges', wrong].sum() == 21
assert (double.loc[['+ estimate', '+ new vector', '+ norm',
                    'estimate, no other'], 'right'] == 1200).all()
assert single.loc['+ norm', wrong].sum() == 11
assert single.loc['+ norm', 'wrong: zero'] == 0
assert single.loc['+ norm', 'LinAlgError'] == 68
assert single.loc['two patches', 'LinAlgError'] == 28
assert abs(single['right'] - single.loc['two patches', 'right']).max() < 12
adding
```

In 64-bit precision, the `ranges` fix reduces the wrong results from 38 to 21.
The `estimate` fix removes all of them, with or without the `ranges` fix.

In 32-bit precision, the number of right results changes little. The fixes
replace most of the wrong results with an error. All the false zeros are gone.
11 wrong results stay.

The three matrices from the first test are now right:

```{code-cell} ipython3
three = saved['main + three patches']
final = pd.DataFrame({label: total(three[name])
                      for name, label in names.items()}).T.fillna(0).astype(int)
# The text below depends on this.
assert final['right'].sum() == 1798 and final['LinAlgError'].sum() == 2
assert set(final.columns) == {'right', 'LinAlgError'}
final
```

SciPy's own tests ran on this build too. The results are the same as in
[](#sec-small-build): the same two tests fail. The `subspace` fix must not go in
without the `last row` and `bound` fixes: without `bound`, two cases of
`test_thin_hilbert` fail. The crash patch with the `ranges`, `new vector`,
`invariant` and `basis` fixes, and no others, passes all the tests. These runs are
not part of this notebook.

(sec-small-deflation)=

## Old ranges after a deflation (`deflation`)

If $A$ has rank $r$, the Lanczos steps find a complete basis after about $r$
steps. The next vector is 0, except for rounding error. PROPACK then puts a new
random vector in its place, and continues. This is a deflation.

After a deflation, PROPACK always corrects the next vector. But it uses the
ranges of columns from the last normal correction. It does not correct against
the columns that came later. For most columns this does no harm, because the
next vector is also only rounding error, and PROPACK replaces it. It does not
replace the last column. PROPACK scales the rounding error there to length 1,
and it is not orthogonal to the other columns of $V$.

Only the vectors for singular values of 0 are wrong. The values are right, and
so is $A v = \sigma u$, because $A v$ is 0 for all these vectors.

[This patch](propack_fixes/deflation.patch) goes on top of `vectors.patch`. It
corrects against all the columns after a deflation. It also limits the subspace
to $\min(M, N)$ columns for `which='LM'`. `smallest.patch` has that limit only
for `which='SM'`. Without it, $V$ can have more columns than rows, and one column
is 0.

`measure.low_rank_corpus` makes 600 matrices of rank 1 to 4. Test them with the
default `which='LM'`:

```{code-cell} ipython3
builds = {'crash patch only': 'main + crash.patch',
          'three patches': 'main + three patches',
          'four patches': 'main + four patches'}
low_rank = pd.concat({
    name: pd.DataFrame(saved[label]['LM, low rank']).T
    for name, label in builds.items()}).fillna(0).astype(int).swaplevel(
        ).sort_index(level=0, sort_remaining=False)
# The text below depends on this.
beyond = low_rank.drop('k = rank + 0', level=0)
assert (low_rank.loc['k = rank + 0', 'right'] == 200).all()
assert low_rank.loc[('k = rank + 2', 'three patches'), 'wrong vectors'] == 57
four = beyond.xs('four patches', level=1)
assert four['right'].tolist() == [198, 200] and four['LinAlgError'].sum() == 2
three_patches = beyond.xs('three patches', level=1)
assert three_patches['LinAlgError'].sum() == 37
for name in ['SM, restart, 64-bit', 'SM, restart, 32-bit', 'LM, decay']:
    assert (saved['main + four patches'][name]
            == saved['main + three patches'][name]
            == saved['all patches'][name])
assert (saved['all patches']['LM, low rank']
        == saved['main + four patches']['LM, low rank'])
low_rank
```

The patch removes all the wrong results, and 35 of the 37 errors. It does not
change the counts for the other matrices in this notebook. SciPy's own tests
give the same results as with three patches. That run is not part of this
notebook.

### Values of 0 with `which='SM'`

There is a related limit that no patch here removes. If $A$ is singular, its
smallest singular value is 0, and the vector $v$ for it has $A v = 0$. PROPACK
makes each column of $V$ from $A^\top u$. That is always orthogonal to $v$:

$$
v^\top (A^\top u) = (A v)^\top u = 0
$$

```{code-cell} ipython3
rng = np.random.default_rng(0)
left, sigma, right_t = np.linalg.svd(rng.standard_normal((40, 40)))
sigma[-1] = 0
singular = (left * sigma) @ right_t
column = singular.T @ rng.standard_normal(40)
overlap = abs(right_t[-1] @ column) / np.linalg.norm(column)
# The text below depends on this.
assert overlap < 1e-14
print('overlap of A^T u with the vector for 0:', overlap)
```

So PROPACK can find this value only from a deflation or from rounding error. If
it finds neither, it returns the next values, with no error. This is a limit of
the algorithm. It is not a fault in the code.

(sec-small-basis)=

## A subspace that is smaller than requested (`basis`)

`svds` calls a private function, `_svdp`. That function has an argument for the
size of the subspace, `kmax`, and one for the number of shifts, `shifts`. The
Fortran version used a subspace of `kmax` vectors. The C version uses this:

```c
dim = (CBLAS_INT)(shifts + neig);
```

`neig` is $k$. By default, `shifts` is $\mathrm{kmax} - k$, and the two versions
agree. If a caller gives a smaller `shifts`, the C version uses a smaller
subspace than `kmax`, and keeps only $k$ vectors at each restart. `svds` does not
give `shifts`, so its results do not change.

[This patch](propack_fixes/basis.patch) uses `kmax` again. It does not depend on
the other patches. The next section needs it.

(sec-small-sources)=

## The fixes and the published algorithm

Three sources describe the algorithm: Larsen's report, with its MATLAB code
[@larsen1998lanczos_bidiagonalization]; his talk on restarts [@larsen2001combining_implicit]; and a paper on
the smallest values [@kokiopoulou2004computing_smallest]. This table does not include
`ranges`, `new vector` and `basis`, which are errors in the change from Fortran
to C, or `invariant`, which is an index outside an array:

| Fix | What the sources say |
| --- | --- |
| `error` | the MATLAB code gives a warning if the search does not converge; the talk says "else fail" |
| `shifts` | the talk applies all $p$ shifts; the paper uses the $p$ largest Ritz values |
| `subspace` | the MATLAB code limits the subspace to $\min(M, N)$ |
| `last row` | $B$ has one more row than columns, and the MATLAB code always uses it |
| `bound` | the bound for each value has the factor $\alpha_{d+1}$ (equation 3.27 of the report) |
| `transpose` | the new vectors are $U P$ and $V Q$, with no transpose (talk) |
| `norm` | the estimate uses the 1-norm of $B^\top B$, with care to prevent overflow (report) |
| `deflation` | after a deflation, the MATLAB code sets the ranges to all the columns |
| `estimate` | **different**: the talk corrects only the last columns after a restart |

No source states the `bound` fix. It follows from the equation: if $d = N$, no
vector is orthogonal to all the columns of $V$, so $\alpha_{d+1} = 0$.

The `estimate` fix does more than the published method, because
[that method is not enough](#sec-small-published).

With all the fixes, SciPy still differs from the sources in these ways:

- The published $\delta$ is smaller, as [](#sec-small-published) says.
- `svds` keeps $k$ vectors at a restart. The paper recommends at least $2k$.
- PROPACK uses Ritz values as shifts. The paper tests these and *harmonic* Ritz
  values, and prefers the harmonic ones.
- The published correction of the last column of $V$ after a restart is still
  missing. The `estimate` fix corrects the vectors that come after it.

(sec-small-rerun)=

### Published tests

[`rerun.py`](propack_fixes/rerun.py) runs tests from the paper and the talk, with
the same subspace size and number of shifts. The matrices `well1850` and
`illc1850` are from the
[Matrix Market](https://math.nist.gov/pub/MatrixMarket2/Harwell-Boeing/lsq/). The
first column has the crash and `basis` patches. The second has all the patches,
but not the `estimate` fix. These are the
[saved numbers](propack_fixes/rerun.json) of restarts, with the published numbers:

```{code-cell} ipython3
rerun = json.loads(Path('propack_fixes/rerun.json').read_text())
columns = {'before': 'main + crash, basis',
           'no estimate fix': 'all patches, no estimate',
           'all fixes': 'all patches'}


def from_rerun(field):
    """Return one field of the saved cases, with a column for each build."""
    return pd.DataFrame({name: {case: entry[field] for case, entry
                                in rerun[label].items()}
                         for name, label in columns.items()})


restart_counts, errors = from_rerun('restarts'), from_rerun('relative error')
accurate = errors < 1e-5
published_counts = {'well1850, smallest 1': 106, 'well1850, smallest 2': 118,
                    'well1850, largest 100': 3, 'illc1850, largest 100': 2}
comparison = restart_counts.astype(str).where(accurate, 'wrong')
comparison['published'] = pd.Series(published_counts).astype(str)
# The text below depends on this.
assert accurate[['no estimate fix', 'all fixes']].all(axis=None)
assert accurate.index[~accurate['before']].tolist() == [
    'well1850, smallest 1', 'well1850, smallest 2', 'illc1850, smallest 1',
    'well1850, smallest 1, keep 1']
assert restart_counts.loc[list(published_counts), 'all fixes'].tolist() == [
    109, 118, 4, 2]
assert restart_counts.loc['well1850, smallest 1, keep 1', 'all fixes'] == 307
comparison.fillna('')
```

With the fixes, all the results are right. The numbers of restarts are close to
the published ones. The agreement for the smallest values is not exact evidence,
because the published counts use harmonic Ritz values as shifts, and another test
for convergence. The starting vectors are different too.

Before the fixes, the results are wrong where there are more shifts than kept
vectors. This is the `shifts` fault. The other tests for the smallest values have
as many shifts as kept vectors, or fewer, and they are right.

The row "keep 1" is not from the paper. It uses the same subspace size as the
first row, but keeps 1 vector, as `svds` does. The first row keeps 3. To keep 1
takes 307 restarts, and to keep 3 takes 109.

(sec-small-performance)=

## Performance

(sec-small-now)=

### The second patch for SciPy

The fixes in this notebook are early versions. [](on_propack_algorithm.md) describes the final set, the *second patch*,
with 17 changes. This section times that patch. *Before* is SciPy with the first patch only, and *after* has both.
[`benchmark.py`](propack_fixes/benchmark.py) ran three times for each build and for ARPACK, in turn, on one Mac (ARM) with one thread.
The table has the shortest time, in milliseconds, and the number of products with $A$ and $A^\top$:

```{code-cell} ipython3
timings = json.loads(Path('propack_fixes/timings.json').read_text())
NOW = {'before': 'before, now', 'after': 'after, now', 'ARPACK': 'ARPACK, now'}


def now(field):
    """Return one field of the saved cases, for the second patch."""
    return pd.DataFrame({name: {case: row[field] for case, row
                                in timings[label]['cases'].items()}
                         for name, label in NOW.items()})


now_ms, now_products, now_right = (now(f) for f in ('ms', 'products', 'right'))
pd.concat({'ms': now_ms.round(2), 'products': now_products}, axis=1)
```

The names give `which`, the size, and the number of entries per row of a sparse
matrix. "Slow" means that the wanted values are close to others. Those two cases
have a larger `maxiter` for PROPACK: 400 for `LM`, and 200 for `SM`.
All the results are right, except the last three from *before*.

The next table has ratios of these times. The last row is the median for 120 small matrices, from
`measure.restart_corpus`, with `which='SM'`:

```{code-cell} ipython3
now_corpus = pd.DataFrame({name: timings[label]['corpus ms']
                           for name, label in NOW.items()})
now_ratio = pd.DataFrame({
    'before / after': now_ms['before'] / now_ms['after'],
    'ARPACK / after': now_ms['ARPACK'] / now_ms['after']})
now_ratio.loc['corpus, median'] = [
    (now_corpus[name] / now_corpus['after']).median() for name in ('before', 'ARPACK')]
now_ratio.round(2)
```

```{code-cell} ipython3
# The text below depends on this.
now_largest = now_ms.index.str.startswith('LM')
now_wrong = ['SM, 60 x 60 dense', 'SM, 20000, 5 per row', 'SM, 2000, slow']
assert now_right[['after', 'ARPACK']].all(axis=None)
assert now_right.index[~now_right['before']].tolist() == now_wrong
speed, arpack = now_ratio['before / after'], now_ratio['ARPACK / after']
assert speed.iloc[:4].between(.98, 1.03).all()
assert (now_products['before'] == now_products['after'])[now_largest].all()
assert speed[now_wrong].min() > 20 and speed[now_wrong].max() > 400
assert arpack.iloc[:4].between(1.5, 1.95).all()
assert .85 < arpack['SM, 20000, 5 per row'] < .95
assert arpack.drop('SM, 20000, 5 per row').iloc[4:].min() > 6
assert (now_corpus['ARPACK'] / now_corpus['after']).min() > 4
```

- **The largest values: no change in speed.** The number of products is the same, and the times agree to within 3%.
- **The smallest values: more than 20 times faster**, if PROPACK must restart. In one case it is more than 400 times
  faster. *Before* uses all of its 1000 restarts, and its result is then wrong.
- **PROPACK is faster than ARPACK in all the cases except one.** For the largest values, ARPACK takes 1.5 to 1.9 times as long.
  For the smallest values, it takes more than 6 times as long in three of the four cases, and more than 4 times as long for each matrix in the corpus. For the sparse matrix
  with 20000 rows, ARPACK takes about 11% less time.

The matrices in the corpus have fewer than 90 rows. Their times do not predict the times for large matrices.
These cases need few restarts, or have a large enough `maxiter`. [The other notebook](#sec-alg-collection) has matrices
where PROPACK does not converge with the default options.

### The early fixes

The rest of this section is about the early versions of the fixes. [`benchmark.py`](propack_fixes/benchmark.py) timed `svds` in three builds of
SciPy: `main`, `main` with two patches (`crash.patch` and `smallest.patch`), and
`main` with all three. It also timed ARPACK. Each run used one thread on one
Mac (ARM). Each time is the shortest of several, except that slow calls ran once
or twice. These are the [saved times](propack_fixes/timings.json), in
milliseconds:

```{code-cell} ipython3
BUILDS = ['main', 'two patches', 'three patches', 'ARPACK']


def from_cases(field):
    """Return one field of the saved cases, with a column for each build."""
    return pd.DataFrame({build: {name: case[field] for name, case
                                 in timings[build]['cases'].items()}
                         for build in BUILDS})


ms, products, right = (from_cases(f) for f in ('ms', 'products', 'right'))
is_largest = ms.index.str.startswith('LM')
restarted = ['SM, 60 x 60 dense', 'SM, 20000, 5 per row', 'SM, 2000, slow']
# The text below depends on this.
assert right.drop(columns='main').all(axis=None)
assert right.index[~right['main']].tolist() == restarted
ms.round(2)
```

The names give `which`, the size, and the number of entries per row of a sparse
matrix. "Slow" means that the wanted values are close to others. Those two cases
have a larger `maxiter` for PROPACK: 400 for `LM`, and 200 for `SM`.

All the results are right, except the last three from `main`. "Right" means that
the values agree with the dense SVD, or with ARPACK for the matrices with 20000
rows. This is the number of products with $A$ and $A^\top$:

```{code-cell} ipython3
products
```

### The largest values

```{code-cell} ipython3
change = ms['three patches'] / ms['main']
# The text below depends on this.
assert change[is_largest].between(.95, 1.02).all()
assert (products['main'] == products['three patches'])[is_largest].all()
change[is_largest].round(3)
```

The patches do not make the default `which='LM'` slower. The number of products
is the same, and the times agree to within 5%.

### The smallest values

When PROPACK must restart, `main` is much slower than the patched builds, and its
result is wrong:

```{code-cell} ipython3
gain = (ms['main'] / ms['three patches'])[restarted]
# The text below depends on this.
assert gain.min() > 4 and gain.max() > 400
# A restart builds d - k pairs again, with 2 products for each pair.
per_restart = 2 * (np.array([30, 40, 200]) - np.array([3, 4, 4]))
restarts_in_main = products.loc[restarted, 'main'] / per_restart
assert restarts_in_main.between(1000, 1020).all()
gain.round(1)
```

The number of products in `main` is that of 1000 restarts, which is the limit.
`main` then stops, with no error. The patched builds stop when they find the
values.

### The cost of the `estimate` fix

`vectors.patch` corrects each vector against all the others after a restart.
Compare three patches with two, for the three cases above and for the first 120
matrices of `measure.restart_corpus`:

```{code-cell} ipython3
cost = (ms['three patches'] / ms['two patches'])[restarted]
corpus_ms = pd.DataFrame({build: timings[build]['corpus ms']
                          for build in BUILDS[1:]})
corpus_cost = corpus_ms['three patches'] / corpus_ms['two patches']
# The text below depends on this.
assert len(corpus_ms) == 120 and 1.05 < corpus_cost.median() < 1.1
assert 1.25 < corpus_cost.quantile(.9) < 1.3
assert 1.9 < cost['SM, 2000, slow'] < 2.1
assert cost.drop('SM, 2000, slow').between(1.1, 1.2).all()
slow_products = products.loc['SM, 2000, slow']
assert slow_products['three patches'] < slow_products['two patches']
print(cost.round(2).to_string())
print('corpus:', corpus_cost.quantile([.1, .5, .9]).round(2).to_dict())
```

The median cost for the corpus is about 8%, and nine matrices in ten cost less
than 30% more. The cost grows with the subspace. With `maxiter=200`, the call
takes twice as long, although it needs fewer products. The extra time is
therefore not in the products. The likely cause is the correction of the
vectors: the work for full reorthogonalization grows as the square of the number
of steps [@larsen1998lanczos_bidiagonalization].

(sec-small-published-cost)=

### The published method is faster, but not safe

[](#sec-small-published) shows that the published method still gives some wrong
results. These are its times, with the smaller $\delta$, divided by those of the
`estimate` fix. All the builds here ran again, in one session:

```{code-cell} ipython3
session = {name: timings[name] for name in
           ['published method', 'all kept columns',
            'estimate fix, same session']}
case_ms = pd.DataFrame({name: {case: entry['cases'][case]['ms']
                               for case in ms.index}
                        for name, entry in session.items()})
matrix_ms = pd.DataFrame({name: entry['corpus ms']
                          for name, entry in session.items()})
relative = pd.concat([case_ms.loc[restarted], matrix_ms]).div(
    pd.concat([case_ms.loc[restarted], matrix_ms])[
        'estimate fix, same session'], axis=0).iloc[:, :2]
relative = pd.concat([relative.loc[restarted],
                      relative.iloc[3:].median().to_frame('corpus, median').T])
# The text below depends on this.
quick = relative['published method']
assert .38 < quick['SM, 2000, slow'] < .42
assert quick.drop('SM, 2000, slow').between(.87, .93).all()
assert all(entry['cases'][case]['right'] for entry in session.values()
           for case in ms.index)
relative.round(2)
```

In the slow case, the published method takes 40% of the time. In the others, it
saves about 10%. It gives the right values for all the cases in this table. But
9 of the 1200 matrices in the correctness test are wrong, with no error. A wrong
result with no error costs more than the time. The `estimate` fix is the better
choice.

A faster fix must give the recurrence a better start after a restart. Correction
of the kept columns alone is not enough.

### Compared with ARPACK

```{code-cell} ipython3
against = (ms['ARPACK'] / ms['three patches']).rename('ARPACK / three patches')
corpus_against = (corpus_ms['ARPACK'] / corpus_ms['three patches'])
# The text below depends on this.
assert against[is_largest].between(1.5, 2).all()
assert against['SM, 20000, 5 per row'] < 1 and against['SM, 2000, slow'] > 1.2
assert corpus_against.min() > 2.5
print(against.round(2).to_string())
print('corpus, median:', corpus_against.median().round(2))
```

With all the fixes, PROPACK is 1.5 to 2 times faster than ARPACK for the largest
values in these cases. For the smallest values, ARPACK is slightly faster for
the matrix with 20000 rows, and slower for the others. The matrices in the
corpus have fewer than 90 rows, so their times do not predict the times for
large matrices.

(sec-small-fortran)=

## Ten of the faults are older than the C code

SciPy 1.17.0 replaced the Fortran PROPACK with C. The
[last Fortran version](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/double/dlansvd_irl.F#L326)
that SciPy used has nine of the thirteen faults in its source:

| Fault | Fortran source |
| --- | --- |
| `error` | `info` is set to 0 and to `dim`, never to -1 (`dlansvd_irl.F`) |
| `shifts` | `do i=1,k` (`dlansvd_irl.F`) |
| `last row` | `dim.eq.min(m,n)` (`dlansvd_irl.F`, `dritzvec.F`) |
| `bound` | no test for `dim.eq.n` (`dlansvd_irl.F`) |
| `transpose` | `zdgemm` has the argument `transb`, and does not use it (`zgemm_ovwr.F`) |
| `estimate` | `dset_mu(k0,...,epsn2)` after a restart (`dlanbpro.F`) |
| `norm` | `amax = max(amax,B(j,1),B(j,2))` (`dlanbpro.F`) |
| `deflation` | new ranges only if `.not. force_reorth` (`dlanbpro.F`) |
| `invariant` | `i = dim-neig+1`, with no lower limit (`dlansvd_irl.F`) |

The tenth, `subspace`, is the limit `min(m + 1, n + 1, kmax)` in SciPy's Python
wrapper.

The rewrite caused the other three: `ranges`, `new vector` and `basis`. In the
Fortran version, the interface got the subspace size from the shape of an array,
which has room for `kmax` vectors. For the other two, Fortran counts
columns from 1, so the number of columns is also the last column. C counts from
0, so the last column is one less. Also, 0 is not a column in Fortran, so it can
mean "no column". In C it cannot. [The crash](#sec-crash-rewrite) has the same
cause.

This notebook compares the source code. It does not run the Fortran.

(sec-small-reports)=

## Earlier reports

A search of the SciPy and PROPACK issues on 2026-12-24 found no report of this
problem, open or closed. The search used the words PROPACK, `svds`, `SM`,
smallest, wrong, shifts, `irl`, complex, and the function names.

There were signs of it:

- The [2021 pull request that added
  PROPACK](https://github.com/scipy/scipy/pull/14433) says that PROPACK "seems
  to have trouble with extreme values of `shifts`".
- The same pull request added `test_shifts_accuracy`. A comment there says that
  two choices of shifts do not agree for `which='SM'`, but do agree for
  `which='LM'`. The test is marked as an expected failure, with no reason and
  no issue number.

## What not to do

**Do not add only the error.** With that fix alone, the model raises
`LinAlgError` in place of some wrong values. It still returns wrong values for
the others:

```{code-cell} ipython3
only_error = progress.loc[('real', '+ error')]
assert only_error['LinAlgError'] > 0
assert only_error['wrong: zero'] + only_error['wrong: other'] > 0
only_error
```

**Do not treat 0 as a sign of failure.** 0 is a correct answer for a singular
matrix, and some wrong values are not 0.

## Get the right answer now

Use ARPACK, which was right for every matrix in the first test. If you need
PROPACK, the group that works is a wide matrix with a full subspace. Transpose a
tall matrix, and set `maxiter` to $\min(M, N)$:

```{code-cell} ipython3
workaround = pd.Series(
    [measure.classify(A if A.shape[0] <= A.shape[1] else A.T, k,
                      maxiter=min(A.shape))
     for _, A, k in measure.corpus(120)]).value_counts()
# The text below depends on this.
assert workaround.to_dict() == {'right': 120}
workaround
```

This keeps $\min(M, N)$ vectors in memory, so it does not suit a large matrix.

## Summary

| Fault | Effect | Matrices | Fix |
| --- | --- | --- | --- |
| `error` | failure is silent, and the result is 0 | larger than the subspace | set `info = -1` |
| `shifts` | restarts remove the wanted vectors | larger than the subspace | `i < dim - k` |
| `subspace` | $B$ gets a false 0 | tall, some square | limit $\min(M, N)$ |
| `last row` | a needed row is ignored | tall, $d = N$ | test $d = M$ |
| `bound` | exact values are not accepted | tall, $d = N$ | bound 0 at $d = N$ |
| `transpose` | restarts spoil the vectors | complex | use the argument |
| `ranges` | some corrections are not done | any | `start <= end`, `k0 - 1`, and -1 for an empty list |
| `estimate` | corrections are too late after a restart | larger than the subspace | correct each vector after a restart |
| `new vector` | a vector grows without limit | larger than the subspace, or $k$ larger than the rank | `k0 - 1`, and `j >= 0` |
| `norm` | overflow, then a false 0 | larger than the subspace; seen in 32-bit | absolute values |
| `deflation` | vectors for 0 are not orthogonal | $k$ larger than the rank | correct against all columns |
| `invariant` | Python can stop | rank less than $k$ | start at 0 |
| `basis` | the subspace is too small | none from `svds`; only with `shifts` in `_svdp` | use `kmax` |

"Larger than the subspace" means $\min(M, N)$ larger than `maxiter`, which is
$10k$ by default.

## Limits

- The matrices for the smallest values are random and dense, with at most 89
  rows or columns. Convergence can be much slower for other matrices.
- The larger test has square matrices only.
- With all the fixes, `which='SM'` can still miss a value of 0 for a singular
  matrix, with no error. In a separate run, this gave wrong values for 474 of 800
  singular matrices. The low-rank matrices in the test are real, with rank 1 to
  4.
- The test of the published method uses this notebook's own code for it. The
  talk does not give the code.
- The record of dot products is for real matrices. It does not include the steps
  after the last restart. One matrix with a wrong result has no loss in the
  record for that reason, or for one that this notebook does not find.
- The model keeps full orthogonality. It shows only the first six faults.
- The published tests use one starting vector for each case.
- With all the fixes, 11 of 1200 matrices in 32-bit precision still give a
  wrong result with no error. This notebook does not find the reason.
- Some searches do not converge to the default tolerance, and raise
  `LinAlgError`. This includes 68 of the 1200 matrices in 32-bit precision.
- The trace is for one real matrix, and for $U$ only.
- The times are for one computer, one thread, and matrices made for the test.
  They do not include complex or single precision matrices of a large size.
- The patched build was tested on macOS (ARM) only.
- The notebook does not run a SciPy older than 1.17.
