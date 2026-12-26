---
title: 'On the PROPACK algorithm in SciPy: a guided reading of the second patch'
date: '2026-12-26'
bibliography:
  - ../library.bib
  - ../scipy.bib
kernelspec:
  display_name: Python 3 (ipykernel)
  language: python
  name: python3
---

:::{related}
https://github.com/scipy/scipy/pull/27400 | The first patch: errors from the change to C, in [](on_propack_port.md); the patch in this notebook follows it
https://github.com/scipy/scipy/pull/14433 | Adds PROPACK to SciPy, with the limit that [change 4](#sec-alg-4) corrects
https://github.com/scipy/PROPACK | The Fortran code, as SciPy used it; it has the same errors
:::

:::{changelog}
2026-12-26 | claude-code:claude-opus-5-6 | Create workbook
:::

`scipy.sparse.linalg.svds(..., solver='propack')` finds a few singular values of a
matrix with PROPACK. A first patch corrected errors that came with the change from
Fortran to C. This notebook is about [a second patch](propack_fixes/algorithm.patch). It
corrects errors that are older than the C code, and replaces some steps of the method.

[The first part](#sec-alg-case) gives the case for the patch. The rest reads the patch,
one change at a time. *Before* means SciPy with the first patch only.

```{code-cell} ipython3
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy.sparse.linalg import svds
```

```{code-cell} ipython3
# Slots 1 and 2 of the reference categorical palette.
C_NOW, C_FIXED = '#eb6834', '#2a78d6'
INK, MUTED = '#0b0b0b', '#52514e'
plt.rcParams.update({'figure.dpi': 110, 'font.size': 9, 'axes.titlesize': 9,
                     'axes.titlecolor': MUTED, 'figure.facecolor': 'white',
                     'axes.spines.top': False, 'axes.spines.right': False})
```

```{code-cell} ipython3
# Results from separate builds of SciPy; the last section describes them.
fixes = Path('propack_fixes')
compare, demos, tests, sources = (
    json.loads((fixes / f'algorithm_{name}.json').read_text())
    for name in ('compare', 'demos', 'tests', 'sources'))
```

+++

(sec-alg-case)=

## The case for the patch

+++

### One example

The singular values of this matrix are 1, 2, ..., 100. Ask for the three smallest, with
the SciPy that runs this notebook:

```{code-cell} ipython3
A = np.diag(np.arange(1., 101))
s = svds(A, 3, which='SM', solver='propack', return_singular_vectors=False,
         rng=np.random.default_rng(0))
print(f'SciPy {scipy.__version__}:', s)
```

The builds with and without the patch give:

```{code-cell} ipython3
pd.DataFrame({build: np.round(demos[build]['smallest_of_100'], 6)
              for build in ('before', 'after')},
             index=['smallest', 'second', 'third']).T
```

Before the patch, all three values are 0. There is no error and no warning.

+++

(sec-alg-often)=

### How often

The next table has 480 searches for the smallest values (`which='SM'`), and 576 for the
largest (`which='LM'`). They use five or six kinds of matrix, four data types, eight random
seeds, and $k = 1, 3, 5$. Each result is compared with the dense SVD. A result is *wrong* if
it has a large error and no error message. *Products* is the average number of products
with $A$ or its transpose in one search.

```{code-cell} ipython3
def counts(build, which):
    """Return the counts for each kind of matrix, for all the data types."""
    frames = [pd.DataFrame(rows).T for rows in compare[build][which].values()]
    return sum(frames[1:], frames[0])


rows = {}
for which in ('SM', 'LM'):
    for matrix in counts('after', which).index:
        for build in ('before', 'after', 'ARPACK'):
            row = counts(build, which).loc[matrix]
            rows[which, matrix, build] = {
                'wrong': row['wrong'], 'error message': row['error'],
                'products': row['products'] // row['searches']}
table = pd.DataFrame(rows).T.unstack().swaplevel(axis=1)
columns = pd.MultiIndex.from_product([('before', 'after', 'ARPACK'),
                                      ('wrong', 'error message', 'products')])
table[columns].loc[['SM', 'LM']]
```

Each row has 96 searches.

- **The smallest values are not usable before the patch.** 479 of the 480 results are
  wrong, and none has an error message. After the patch, none is wrong.
- **The search is also slow before the patch.** It uses about 54,000 products for each of
  the four larger kinds of matrix, because it restarts until it reaches its limit. After
  the patch it uses 220 to 660. ARPACK, the default solver, uses 350 to 2000.
- **The largest values have one fault.** For matrices of rank 3, 12 of 96
  results are wrong before the patch, and none after it.

The error messages for `LM` are the same before and after the patch. [](#sec-alg-limits)
comes back to them.

+++

### Why these changes are correct

There are 13 changes. The evidence is of three kinds:

1. **Changes 1 to 6 are errors in the code.** The code does not do what the method, or the
   code itself, says. For example, a loop stops too early, and a function does not use
   one of its arguments.
2. **Changes 7 to 12 bring the code to published methods.** Each one has a source, which
   the text gives. [](#sec-alg-own) lists what does not come from a source.
3. **Change 13 is a norm that needs absolute values.** It has no test.

Each change has a demonstration, except change 13. A separate build of SciPy has the full
patch *without* that one change. If the demonstration fails there, the patch needs the
change. The same builds ran SciPy's PROPACK tests:

```{code-cell} ipython3
changes = {'shifts': '1: too few shifts', 'transpose': '2: transpose not used',
           'error': '3: no error', 'subspace': '4: subspace too large',
           'last row': '5: last row of B', 'bound': '6: bound for a complete subspace',
           'deflation': '7: after a random vector', 'estimate': '8: after a restart',
           'split': '9: B in two parts', 'keep k': '10: how many vectors to keep',
           'refine': '11: smaller error bounds', 'limit': '12: what counts as zero',
           'norm': '13: absolute values'}


def failed(build):
    """Return the number of test cases that fail in one build."""
    return sum(result.get('failed', 0) for result in tests[build].values())


builds = {'before': 'before the patch', **changes, 'after': 'the full patch'}
pd.DataFrame({'failed test cases': {name: failed(build)
                                    for build, name in builds.items()}}
             ).rename_axis('left out')
```

+++

### Why one patch

The faults of the smallest values hide each other. Change 1 makes the search find the
right vectors. Change 3 makes it say when it does not. For complex matrices, change 2 is
necessary too. Change 5 needs change 6, or the search never accepts its result. A patch
with only some of the changes still gives wrong results, or searches that fail.

+++

(sec-alg-own)=

### Choices that have no source

- **The size of "almost 0"** in [change 12](#sec-alg-12). The papers say that it must be
  close to the rounding error, and do not give the constant.
- **One more vector than the paper** in [change 10](#sec-alg-10), for a small subspace.
- **The new start** in [change 9](#sec-alg-9). The papers describe the problem. The sum of
  vectors that solves it here is a choice of this patch.

+++

## Background

[The first notebook](on_propack_port.md) explains Lanczos bidiagonalization, the
estimates of orthogonality, and [the list of columns](#sec-port-list) for a correction. This
section adds what the second patch needs.

$A$ has $M$ rows and $N$ columns. PROPACK builds orthogonal columns $U$ and $V$, and a small
matrix $B$, so that

$$
A V_d = U_{d+1} B_d
$$

$d$ is the number of columns of $V$. $U$ has one more, and $B$ has $d + 1$ rows and $d$
columns. $B$ is zero except on its diagonal ($\alpha$), and just below it ($\beta$). The
singular values of $B$ are the *Ritz values*. They are the estimates of the singular values
of $A$.

+++

(sec-alg-steps)=

### The steps of a search with restarts

`svds` limits $d$ to `maxiter`, which is $10k$ by default. For the smallest values, this is
often not enough. PROPACK then restarts: it keeps a part of the subspace, and builds the
rest again [@sorensen1992implicit_application]. The numbers are the changes in this notebook.

```{mermaid}
flowchart TD
    size["Choose the size of the subspace (4)"] --> extend
    extend["Extend U, V and B to d columns (7, 12, 13)"] --> ritz["Ritz values and their error bounds (5, 6, 11)"]
    ritz --> test{"Are all k values accurate?"}
    test -->|yes| done["Calculate the vectors (5)"]
    test -->|"no, after 1000 restarts"| error["Raise an error (3)"]
    test -->|no| split{"Is B in two parts?"}
    split -->|"yes (9)"| new["Start again from one vector"]
    split -->|no| keep["Choose how many columns to keep (10)"]
    keep --> shift["Apply the shifts (1, 2)"]
    shift --> full["Correct against all columns from now on (8)"]
    new --> extend
    full --> extend
```

The search for the largest values with `svds` does not restart. It makes the subspace
larger until the values are accurate, or $d$ reaches its limit. Changes 5, 6, 7, 12 and 13
apply there too.

+++

(sec-alg-shifts)=

### Shifts

A restart that keeps $q$ columns applies $d - q$ *shifts* $\mu_i$. The effect on the
starting vector is a multiplication. The part along the singular vector for the singular
value $\sigma$ is multiplied by

$$
f(\sigma) = \prod_{i=1}^{d-q} (\sigma^2 - \mu_i^2)
$$

A shift removes the parts with $\sigma$ near $\mu_i$. So the shifts must be the Ritz values
that are *not* wanted. For the smallest singular values, those are the largest.

+++

### The errors are in PROPACK 2.1

The Fortran lines below come from [the last version that SciPy
used](https://github.com/scipy/PROPACK/tree/8a6b20767d74fe560d616d51e83e35b01bce6861). They are
[the same in the version of 2005](https://github.com/scipy/PROPACK/commit/8cee9afd7634d379359fc454169e3c4d28e95384).
The C code says the same. The one exception is change 4, in SciPy's
Python code.

PROPACK has a copy of each routine for each data type. The text reads the `float64` copy.
Change 2 is only in the complex copies. In the code below, `-` is a line that the patch
removes, `+` is a line that it adds, and `...` stands for text that does not change. Links
go to the code before the patch.

+++

## Restarts that lose the wanted vectors

+++

(sec-alg-1)=

### Change 1: too few shifts

**Fortran**, [`dlansvd_irl.F`, line 321](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/double/dlansvd_irl.F#L321):

```fortran
do i=1,k
```

**The patch**, [`lansvd_irl.c`, line 412](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lansvd_irl.c#L412):

```diff
-                for (i = 0; i < k; i++)
+                for (i = 0; i < dim - k; i++)
```

**Slowly.** In this routine, `k` is the number of columns to keep, and `dim` is $d$. So the
code needs `dim - k` shifts. It sets the array of shifts to 0, and this loop puts the
largest Ritz values in it. But the loop runs `k` times. With $d = 30$ and `k` $= 3$:

| | Shifts to apply | Set by the loop | Left at 0 |
| --- | :---: | :---: | :---: |
| before | 27 | 3 | **24** |
| after | 27 | 27 | 0 |

A shift of 0 multiplies each part by $\sigma^2$. This is smallest for the smallest
$\sigma$. So the 24 zeros remove the vectors that the search must find.

The next figure shows $f$ for the matrix in the first example. The cell builds a subspace
with 30 columns, and takes the shifts from its Ritz values:

```{code-cell} ipython3
def bidiagonalize(A, d, rng):
    """Return B after `d` steps, with full orthogonalization."""
    U, V, B = np.zeros((len(A), d + 1)), np.zeros((len(A), d)), np.zeros((d + 1, d))
    u = rng.random(len(A))
    U[:, 0] = u / np.linalg.norm(u)
    for j in range(d):
        v = A.T @ U[:, j]
        for _ in range(2):  # Twice, for accuracy.
            v = v - V[:, :j] @ (V[:, :j].T @ v)
        B[j, j] = np.linalg.norm(v)
        V[:, j] = v / B[j, j]
        u = A @ V[:, j]
        for _ in range(2):
            u = u - U[:, :j + 1] @ (U[:, :j + 1].T @ u)
        B[j + 1, j] = np.linalg.norm(u)
        U[:, j + 1] = u / B[j + 1, j]
    return B


def log_factor(sigma, shifts):
    """Return log10 of |f(sigma)|, relative to its largest value."""
    with np.errstate(divide='ignore'):
        logs = np.log10(np.abs(sigma[:, None]**2 - shifts**2)).sum(axis=1)
    return logs - logs.max()


d, k = 30, 3
sigma = np.arange(1., 101)
ritz = np.linalg.svd(bidiagonalize(np.diag(sigma), d, np.random.default_rng(0)),
                     compute_uv=False)
all_shifts = ritz[:d - k]
few_shifts = np.zeros(d - k)
few_shifts[:k] = ritz[:k]
few, right = log_factor(sigma, few_shifts), log_factor(sigma, all_shifts)

fig, ax = plt.subplots(figsize=(6.4, 3))
ax.plot(sigma, few, 'o-', ms=3, lw=1, color=C_NOW)
ax.plot(sigma, right, 'o-', ms=3, lw=1, color=C_FIXED)
ax.text(12, -48, 'before: 3 shifts and 24 zeros', color=INK)
ax.text(62, -20, 'after: 27 shifts', color=INK)
ax.set(xlabel=r'singular value $\sigma$', ylabel=r'$\log_{10}\,|f(\sigma)|$, relative',
       title='What one restart does to each part of the starting vector')
plt.show()
```

```{code-cell} ipython3
# The text below depends on this.
assert few.argmin() == 0 and few[0] < -80
assert right.argmax() == 0 and (right[:3] > -0.1).all() and right[49:].max() < -5
```

Before the patch, a restart multiplies the wanted part, at $\sigma = 1$, by less than
$10^{-80}$ relative to the largest. After it, the three wanted parts are the largest. The
parts at $\sigma \ge 50$ are more than $10^5$ times smaller.

**What goes wrong.** The search loses the smallest values again at each restart. With the
full patch except this change, 51 of 150 results in `float32` are wrong, and 33 more end
with an error message. It is not all of them, because [change 10](#sec-alg-10) keeps more
columns, and then this loop is longer.

:::{admonition} Tests
:class: tip

`test_smallest_after_restart` compares the smallest values with the known ones, for three
shapes and four data types. All 12 cases fail before the patch. Without this change, 34
cases of 7 tests change their result. One of them is
`test_smallest_exact_zero`, which is an expected failure and then passes.
:::

:::{dropdown} The same change in the other data types

| Type | Fortran lines | C lines |
| --- | --- | --- |
| `float32` | `slansvd_irl.F` [321](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/single/slansvd_irl.F#L321) | `lansvd_irl.c` [178](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lansvd_irl.c#L178) |
| `complex64` | `clansvd_irl.F` [324](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex8/clansvd_irl.F#L324) | `lansvd_irl.c` [644](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lansvd_irl.c#L644) |
| `complex128` | `zlansvd_irl.F` [323](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex16/zlansvd_irl.F#L323) | `lansvd_irl.c` [879](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lansvd_irl.c#L879) |
:::

+++

(sec-alg-2)=

### Change 2: the transpose that is not used

The shifts are rotations. PROPACK collects them in two small matrices, and multiplies $U$
and $V$ by them. $U$ and $V$ are complex if $A$ is, but the small matrices are real. BLAS has
no routine for this product, so PROPACK has its own. The argument `transb` says whether to
use the small matrix, or its transpose.

**Fortran**, [`zgemm_ovwr.F`, line 57](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex16/zgemm_ovwr.F#L57):

```fortran
C(i,j) = C(i,j) + A(i,l)*B(j,l)
```

**The patch**, [`gemm_overwrite.c`, line 396](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/gemm_overwrite.c#L396):

```diff
-    (void)transb;  // Unused parameter
-            double b_val = B[j + l * ldb];
+            double b_val = transb ? B[j + l * ldb] : B[l + j * ldb];
```

**Slowly.** The sum is over `l`. In a product $A B$, the second factor is `B(l,j)`. The code
has `B(j,l)`, which is the transpose. It always uses it. The C code even says that the
parameter is not used.

The final step of a search asks for the transpose, and gets the right product. A restart
asks for the matrix itself, and gets the wrong one.

**What goes wrong.** After one restart, $U$, $V$ and $B$ do not belong together. With the full
patch except this change, all of 20 complex matrices give wrong values, with no error
message. With this change, all are right.

:::{admonition} Tests
:class: tip

25 cases fail without this change. All of them are complex.
:::

:::{dropdown} The same change in the other data types

| Type | Fortran lines | C lines |
| --- | --- | --- |
| `complex64` | `cgemm_ovwr.F` [57](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex8/cgemm_ovwr.F#L57) | `gemm_overwrite.c` [301](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/gemm_overwrite.c#L301) |
:::

+++

(sec-alg-3)=

### Change 3: no error at the restart limit

**Fortran**, [`dlansvd_irl.F`](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/double/dlansvd_irl.F#L200), lines [200](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/double/dlansvd_irl.F#L200) and [300](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/double/dlansvd_irl.F#L300). These are the only lines
that set the result code:

```fortran
info = 0
info = dim
```

**The patch**, `lansvd_irl.c`, after the main loop:

```diff
+    // Not enough triplets converged within the allowed restarts
+    if ((*info == 0) && (nconv < *neig)) { *info = -1; }
```

**Slowly.** `info` has three meanings. 0 is success. A positive number is the size of an
invariant subspace. $-1$ says that the values did not converge. The routine without
restarts [sets $-1$](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/double/dlansvd.F#L256). The routine with restarts never does. The loop ends after
1000 restarts, and the code reports success.

The Python function makes the array for the values with zeros. If no value converges,
nothing is written there. **This is where the zeros in the first example come from.**

**The message.** Python turns $-1$ into a `LinAlgError`. The message gave only `kmax`, the
size of the subspace. It is the option `maxiter` of `svds`. The patch adds the restarts, and
says what to try:

```diff
+        limit = f"kmax={kmax} iterations"
+        if irl_mode:
+            limit += f" and {maxiter} restarts"
...
+            f"k={k} singular triplets did not converge within {limit}. "
+            "In `svds`, try a larger `maxiter`, or `solver='arpack'`.")
```

**What goes wrong.** A search in a subspace that is too small gives `[0.]`, for a matrix
with the smallest value 1. After the patch it raises the error.

:::{admonition} Tests
:class: tip

- `test_restart_limit_raises` allows one restart, and expects the error.
- `test_not_converged_message` compares the complete message.
- `test_shifts` had a case with 0 shifts. A restart then changes nothing. The test now
  expects the error there.
:::

:::{dropdown} The same change in the other data types

| Type | Fortran lines | C lines |
| --- | --- | --- |
| `float32` | `slansvd_irl.F` [200](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/single/slansvd_irl.F#L200), [300](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/single/slansvd_irl.F#L300) | `lansvd_irl.c` [67](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lansvd_irl.c#L67), [154](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lansvd_irl.c#L154) |
| `complex64` | `clansvd_irl.F` [203](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex8/clansvd_irl.F#L203), [303](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex8/clansvd_irl.F#L303) | `lansvd_irl.c` [539](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lansvd_irl.c#L539), [620](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lansvd_irl.c#L620) |
| `complex128` | `zlansvd_irl.F` [202](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex16/zlansvd_irl.F#L202), [302](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex16/zlansvd_irl.F#L302) | `lansvd_irl.c` [771](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lansvd_irl.c#L771), [855](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lansvd_irl.c#L855) |
:::

+++

## A complete subspace

For a small matrix, the subspace can become complete: $V$ has $N$ columns, or $U$ has $M$. The
values are then exact. The next three changes are about this case. They use a matrix with 6
rows and 3 columns, and the singular values 3, 2 and 1.

+++

(sec-alg-4)=

### Change 4: a subspace that is too large

**The patch**, [`_svdp.py`, line 188](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_svdp.py#L188):

```diff
-    kmax = min(m + 1, n + 1, kmax)
+    # guard against too large kmax: there are at most min(m, n) orthogonal
+    # singular vectors on each side
+    kmax = min(m, n, kmax)
```

**Slowly.** $V$ has `kmax` columns with $N$ elements each. There are at most $N$ orthogonal
columns of that length. The old limit allows $N + 1$. The last one cannot be orthogonal, so
PROPACK gives it a length of 0. $B$ then has an extra singular value of 0.

**What goes wrong.** For the matrix with 3 columns, $V$ gets 4. The smallest value is 0
in place of 1. The largest values are not affected.

:::{admonition} Tests
:class: tip

`test_complete_subspace` asks for 1 to 4 values of tall, square and wide matrices with 4
columns or rows. One of its parameters makes `kmax` larger than the matrix. 14 cases fail
without this change.
:::

+++

(sec-alg-5)=

### Change 5: the last row of $B$

**Fortran**, [`dlansvd_irl.F`, line 224](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/double/dlansvd_irl.F#L224):

```fortran
call dbdqr((dim.eq.min(m,n)),'N',dim,work(ialpha1),
```

**The patch**, [`lansvd_irl.c`, line 323](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lansvd_irl.c#L323), with the same change in
[`lansvd.c`](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lansvd.c#L224) and [`ritzvec.c`](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/ritzvec.c#L75):

```diff
-        dbdqr((dim == int_min(m, n)), 0, dim, ...
+        dbdqr((dim == m), 0, dim, ...
```

**Slowly.** `dbdqr` is the first step to the singular values of $B$. Its first argument is
`ignorelast`: the last row is 0, so do not read it. When is that true? $B$ has $d + 1$ rows,
one for each column of $U$. If $d = M$, $U$ cannot have a column $d + 1$, and the row is 0.

The code also ignores the row if $d = N$. For a tall matrix, $N < M$, and $U$ still has room for
one more column:

| Matrix | $d$ | Is the last row 0? | Before | After |
| --- | :---: | :---: | --- | --- |
| wide or square | $M$ | yes | ignored | ignored |
| tall | $N$ | **no** | **ignored** | used |

**What goes wrong.** With the full patch except this change, the three values are 0.228,
1.412 and 2.9996, in place of 1, 2 and 3.

:::{admonition} Tests
:class: tip

40 cases fail without this change: 36 of `test_complete_subspace`, and all of
`test_thin_hilbert`, which is older.
:::

:::{dropdown} The same change in the other data types

| Type | Fortran lines | C lines |
| --- | --- | --- |
| `float32` | `slansvd_irl.F` [224](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/single/slansvd_irl.F#L224); `slansvd.F` [196](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/single/slansvd.F#L196); `sritzvec.F` [116](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/single/sritzvec.F#L116) | `lansvd_irl.c` [87](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lansvd_irl.c#L87); `lansvd.c` [81](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lansvd.c#L81); `ritzvec.c` [29](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/ritzvec.c#L29) |
| `complex64` | `clansvd_irl.F` [227](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex8/clansvd_irl.F#L227); `clansvd.F` [207](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex8/clansvd.F#L207); `critzvec.F` [111](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex8/critzvec.F#L111) | `lansvd_irl.c` [558](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lansvd_irl.c#L558); `lansvd.c` [370](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lansvd.c#L370); `ritzvec.c` [122](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/ritzvec.c#L122) |
| `complex128` | `zlansvd_irl.F` [226](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex16/zlansvd_irl.F#L226); `zlansvd.F` [206](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex16/zlansvd.F#L206); `zritzvec.F` [110](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex16/zritzvec.F#L110) | `lansvd_irl.c` [790](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lansvd_irl.c#L790); `lansvd.c` [516](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lansvd.c#L516); `ritzvec.c` [172](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/ritzvec.c#L172) |
:::

+++

(sec-alg-6)=

### Change 6: the error bound for a complete subspace

**Fortran**, [`dlansvd_irl.F`, line 238](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/double/dlansvd_irl.F#L238):

```fortran
work(ibnd+i-1) = abs(rnorm*work(ibnd+i-1))
```

**The patch**, [`lansvd_irl.c`, line 339](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lansvd_irl.c#L339), and
[`lansvd.c`](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lansvd.c#L238):

```diff
-            work[ibnd + i] = fabs(rnorm * work[ibnd + i]);
+            work[ibnd + i] = (dim == n) ? 0.0 : fabs(rnorm * work[ibnd + i]);
```

**Slowly.** The bound for a Ritz value has two factors. `rnorm` is the length of the last
new column. The other is the last element of a singular vector of $B$. The bound says how
much of the answer can be outside the subspace.

If $d = N$, $V$ has $N$ columns of length $N$. Nothing is outside it. $V$ is then an orthogonal
matrix, so $A = U B V^\top$, and $B$ has exactly the singular values of $A$. The bound is 0.

`rnorm` does not show this. For a tall matrix, there is a last column of $U$, and its length
is not 0. It is the element in the last row of $B$, from [change 5](#sec-alg-5).

**What goes wrong.** After change 5, the values are right, but the search does not accept
them. The subspace cannot grow. Without this change, the search for all three values ends
with the error of change 3.

:::{admonition} Tests
:class: tip

The same 40 cases fail as for change 5.
:::

:::{dropdown} The same change in the other data types

| Type | Fortran lines | C lines |
| --- | --- | --- |
| `float32` | `slansvd_irl.F` [238](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/single/slansvd_irl.F#L238); `slansvd.F` [208](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/single/slansvd.F#L208) | `lansvd_irl.c` [105](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lansvd_irl.c#L105); `lansvd.c` [95](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lansvd.c#L95) |
| `complex64` | `clansvd_irl.F` [241](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex8/clansvd_irl.F#L241); `clansvd.F` [219](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex8/clansvd.F#L219) | `lansvd_irl.c` [572](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lansvd_irl.c#L572); `lansvd.c` [384](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lansvd.c#L384) |
| `complex128` | `zlansvd_irl.F` [240](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex16/zlansvd_irl.F#L240); `zlansvd.F` [218](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex16/zlansvd.F#L218) | `lansvd_irl.c` [806](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lansvd_irl.c#L806); `lansvd.c` [530](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lansvd.c#L530) |
:::

+++

## Vectors that are not orthogonal

PROPACK corrects a new column only if its estimates say so, and only against the columns
that need it. This is *partial reorthogonalization* [@larsen1998lanczos_bidiagonalization]. The estimates are
not valid in two situations.

+++

(sec-alg-7)=

### Change 7: the column after a random one

If a new column has a length of almost 0, PROPACK puts a random vector in its place. This is
*deflation*. The next column must then have a correction.

**Fortran**, [`dlanbpro.F`, line 354](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/double/dlanbpro.F#L354) and [again for $U$](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/double/dlanbpro.F#L477):

```fortran
else if (.not. force_reorth) then
```

**The patch**, `lanbpro.c`, lines [708](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L708) and [814](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L814):

```diff
+                deflated = 1;
...
-            if ((full_reorth) || (eta == 0.0))
+            if ((full_reorth) || (eta == 0.0) || deflated)
...
+            deflated = 0;
```

**Slowly.** Before a correction, the code makes [the list of columns](#sec-port-list):

| Situation | The list |
| --- | --- |
| full correction | all the columns |
| the estimates ask for it | the columns with large estimates |
| `force_reorth` | **the list from the last correction** |

`force_reorth` normally follows a correction. PROPACK corrects two columns in succession, and
the same list is right for both. After a random vector, `force_reorth` is on too. But then
the old list says nothing about the new column. There may even be no old list.

The patch adds one flag. If the last new vector was random, the correction uses all the
columns. Larsen says the same [@larsen1998lanczos_bidiagonalization, p. 64].

**What goes wrong.** Take matrices of rank 3, and ask for 5 values. The largest error in the
dot products of the singular vectors is 0.32. After the patch it is $3 \times 10^{-15}$.
This is also the fault for [the largest values](#sec-alg-often). Without this change, 19 of
the 96 results for rank 3 are wrong there. With it, none is.

:::{admonition} Tests
:class: tip

`test_new_vector_orthogonal_to_all` has 20 matrices of rank 3 for each data type. All four
cases fail without this change.
:::

:::{dropdown} The same change in the other data types

| Type | Fortran lines | C lines |
| --- | --- | --- |
| `float32` | `slanbpro.F` [355](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/single/slanbpro.F#L355), [478](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/single/slanbpro.F#L478) | `lanbpro.c` [321](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L321), [428](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L428) |
| `complex64` | `clanbpro.F` [371](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex8/clanbpro.F#L371), [499](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex8/clanbpro.F#L499) | `lanbpro.c` [1095](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L1095), [1198](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L1198) |
| `complex128` | `zlanbpro.F` [371](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex16/zlanbpro.F#L371), [500](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex16/zlanbpro.F#L500) | `lanbpro.c` [1480](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L1480), [1583](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L1583) |
:::

+++

(sec-alg-8)=

### Change 8: the columns after a restart

**Fortran**, [`dlanbpro.F`, lines 248 and 249](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/double/dlanbpro.F#L248), sets the estimates after a
restart:

```fortran
call dset_mu(k0,work(imu),iwork(iidx),epsn2)
call dset_mu(k0,work(inu),iwork(iidx),epsn2)
```

**The patch**, `lansvd_irl.c`, at the end of each restart
([after line 469](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lansvd_irl.c#L469)):

```diff
+            // Use full reorthogonalization from now on. After a restart, A * V = U * B is not
+            // true to working precision, so the mu and nu recurrences in lanbpro estimate too
+            // small a loss of orthogonality. Hernandez, Roman and Tomas (2008, section 3) also
+            // found this necessary.
+            doption[0] = 0.0;
```

**Slowly.** The first option is `delta`. PROPACK corrects a column when its estimate is larger
than `delta`. With `delta` $= 0$, it corrects each column, against all the earlier ones.

The estimates come from a formula, not from dot products. The formula assumes that
$A V = U B$ is exact, except for the rounding error of one step. A restart multiplies $U$, $V$
and $B$ by many rotations, and each adds a rounding error. After that, the estimates are too
small. [The other notebook](#sec-small-estimate) follows them step by step.

@hernandez2008robust_efficient also use full reorthogonalization in a method with restarts.

**What goes wrong.** For 140 random matrices with 80 rows and columns, look at the 5
smallest singular vectors. Without this change, 67 matrices have an error above $10^{-10}$ in
the dot products. The largest error is 0.84. With this change, it is $7 \times 10^{-12}$.

:::{admonition} Tests
:class: tip

`test_orthogonal_after_restart` uses ten random matrices with 100 rows and columns, for
`float64` and for `complex128`. The limit for the dot products is $10^5$ times the
machine precision, which is $2.2 \times 10^{-11}$. Both cases fail without this change.
:::

:::{admonition} The cost
:class: note

A correction against all the columns does more work, but it needs no products with $A$. The
other notebook [measures the time](#sec-small-performance).
:::

+++

## Steps of the method

+++

(sec-alg-9)=

### Change 9: a matrix $B$ in two parts

This situation follows a random vector too. The column had a length of 0, so PROPACK puts 0
in $B$.

**The patch**, `lansvd_irl.c`, before the shifts. The Fortran code has no such test:

```diff
+            if ((which == 0) && dis_split(dim, &work[ialpha], &work[ibeta], eps * anorm))
+            {
...
+                dsum_smallest((dim == m), dim, *neig, &work[ialpha1], &work[ibeta1], &work[ip], &work[iq],
+                              &work[iwrk], &work[ibnd]);
+                dgemm_ovwr_left(0, m, 1, dim + 1, 1.0, U, ldu, &work[ibnd], dim + 1, &work[iwrk], lwrk);
...
+                kold = 0;  // Keep no columns
```

**Slowly.** A 0 on one of the two diagonals cuts $B$ into two blocks. Here $\times$ is any
number:

$$
B = \begin{bmatrix}
\times &        &        &        \\
\times & \times &        &        \\
       & \mathbf{0} & \times &        \\
       &        & \times & \times \\
       &        &        & \times
\end{bmatrix}
$$

A restart moves the wanted part of the subspace into the first columns. It uses a chain of
rotations, each on two neighbors. The chain stops at the 0 [@sorensen1992implicit_application, remark 3;
@lehoucq1996deflation_techniques, section 4.3]. If the wanted vectors are in the second block, they never
get to the front. Each restart then removes them.

The patch does two things:

1. `dis_split` looks for an element that is almost 0.
2. If there is one, `dsum_smallest` adds the vectors that are now the best estimates. The
   search starts again from this one vector, with no other columns.

A restart with ideal shifts also starts from a combination of the wanted vectors
[@morgan1996restarting_arnoldi]. The sum is one such combination.

**What goes wrong.** Take the diagonal matrix with 1, 2, ..., 40, and start from the vectors
for 38, 39 and 40. The subspace is soon complete, so PROPACK adds a random vector. The two
smallest values are in the second block. Without this change, the search does not converge in
1000 restarts. With it, the values are 1 and 2.

:::{admonition} Tests
:class: tip

`test_restart_after_new_vector` does this calculation. All four cases fail without this
change.
:::

+++

(sec-alg-10)=

### Change 10: how many columns to keep

**Fortran**, [`dlansvd_irl.F`, line 171](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/double/dlansvd_irl.F#L171), where `p` is the number of
shifts. SciPy asks for $d - k$ shifts, so a restart keeps only the $k$ wanted vectors:

```fortran
k = dim-p
```

**The patch**, `_svdp.py` and [`lansvd_irl.c`](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lansvd_irl.c#L277):

```diff
-            shifts = kmax - k
+            # -1 tells PROPACK to choose the number of shifts at each restart
+            shifts = -1 if which == 'SM' else kmax - k
...
+            if (p < 0)
+            {
+                k = dnum_keep(dim, *neig, nconv, &work[ialpha1]);
+                kold = k;
+            }
```

**Slowly.** There is a balance:

- A restart that keeps **more** columns has better information. Each later step then reduces
  the error more.
- But there are **fewer** steps before the next restart.

@wu2000thickrestart_lanczos turn this into a formula. Keep $q$ columns. Then $d - q$ steps follow, and each
reduces the error by a factor that depends on $e^{-\sqrt{\gamma}}$, where

$$
\gamma = \frac{\theta_\text{next}^2 - \theta_\text{wanted}^2}{\theta_\text{largest}^2 - \theta_\text{wanted}^2}
$$

$\theta_\text{wanted}$ is the largest of the wanted Ritz values. $\theta_\text{next}$ is the
smallest one that is *not* kept. If more are kept, $\theta_\text{next}$ is farther away, and
$\gamma$ is larger. The best $q$ makes this product largest:

$$
\xi = (d - q) \sqrt{\gamma}
$$

This is the strategy "maximize $\xi$" in section 4 of that paper. @morgan1996restarting_arnoldi
explains the estimate, with a similar $\gamma$. The denominator of $\gamma$ is the same for
each $q$, so the code leaves it out:

```{code-cell} ipython3
def num_keep(theta, wanted_count, converged=0):
    """Return the number of columns to keep, as `dnum_keep` in the patch does."""
    d = len(theta)
    theta = theta / theta[0]  # Largest first.
    wanted = theta[d - wanted_count]
    paper_limit = (3 * d + 2 * converged) // 5
    limit = min(max(wanted_count + 1, paper_limit), d - 2)
    keep, best = wanted_count, 0
    for q in range(wanted_count, limit + 1):
        xi = (d - q) * np.sqrt(theta[d - 1 - q]**2 - wanted**2)
        if xi > best:
            keep, best = q, xi
    return keep
```

The figure shows $\xi$ at the first restart for $k = 4$. The matrix has 1000 singular
values, 0.02 apart:

```{code-cell} ipython3
d, k = 40, 4
sigma = np.arange(1, 1001) / 50
theta = np.linalg.svd(bidiagonalize(np.diag(sigma), d, np.random.default_rng(0)),
                      compute_uv=False)
q = np.arange(k, 3 * d // 5 + 1)
gamma = ((theta[d - 1 - q]**2 - theta[d - k]**2)
         / (theta[0]**2 - theta[d - k]**2))
xi = (d - q) * np.sqrt(gamma)
chosen = num_keep(theta, k)

fig, ax = plt.subplots(figsize=(6.4, 3))
ax.plot(q, xi, 'o-', ms=4, lw=1, color=C_FIXED)
ax.plot(k, xi[0], 'o', ms=8, color=C_NOW)
ax.plot(chosen, xi[chosen - k], 'o', ms=8, color=C_FIXED)
ax.annotate(f'before: keep {k}', (k, xi[0]), xytext=(10, -3),
            textcoords='offset points', color=INK)
ax.annotate(f'after: keep {chosen}', (chosen, xi[chosen - k]), xytext=(0, 9),
            textcoords='offset points', ha='center', color=INK)
ax.set(xticks=range(k, q[-1] + 1, 4), xlabel='columns to keep, $q$', ylabel=r'$\xi$', ylim=(0, 1.15 * xi.max()),
       title='The expected gain of one restart')
plt.show()
```

```{code-cell} ipython3
# The text depends on this.
assert chosen == k + np.argmax(xi) and k < chosen < q[-1]
assert xi[0] < 0.5 * xi.max()
```

**One difference from the paper.** The paper does not let $q$ be larger than
$\max(k, (3d + 2c)/5)$, where $c$ is the number of values that have converged. For a small
subspace, this limit is $k$. With $d = 6$ and $k = 3$ it is 3. The patch allows $k + 1$. A
restart that keeps only the wanted vectors can lose one of them, and then finds it again
and again.

```{code-cell} ipython3
small = np.linspace(6, 1, 6)
print('kept, with d = 6 and k = 3:', num_keep(small, 3))
assert num_keep(small, 3) == 4 and (3 * 6) // 5 == 3
```

**What goes wrong.** The matrix in the figure needs this many products:

```{code-cell} ipython3
pd.DataFrame({name: {f'k = {k}': '{}, {}'.format(*demos[build]['products'][k])
                     for k in '45'}
              for name, build in {'keep k': 'keep k', 'keep 2k': 'keep 2k',
                                  'the patch': 'after'}.items()})
```

*error* means that the search did not converge. In another demonstration, with $d = 6$ and
$k = 3$ in `float32`, 14 of 40 searches do not converge if a restart keeps $k$ vectors. With the
limit in the paper, 7 do not. With the patch, all do.

A caller of the private function `_svdp` can still give `shifts`. The patch then uses that
number.

:::{admonition} Tests
:class: tip

- `test_smallest_restart_size` counts the products for the matrix in the figure.
- `test_smallest_default_shifts` has a case with $d = 6$ and $k = 3$. One case of this test
  is the only one that fails with the limit in the paper.
- `test_smallest_explicit_shifts` counts the products if `shifts` has a value.
- `test_shifts_minus_one_raises` checks that $-1$ is not a value for users.
:::

:::{dropdown} The same change in the other data types

| Type | Fortran lines | C lines |
| --- | --- | --- |
| `float32` | `slansvd_irl.F` [171](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/single/slansvd_irl.F#L171) | `lansvd_irl.c` [40](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lansvd_irl.c#L40) |
| `complex64` | `clansvd_irl.F` [174](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex8/clansvd_irl.F#L174) | `lansvd_irl.c` [512](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lansvd_irl.c#L512) |
| `complex128` | `zlansvd_irl.F` [173](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex16/zlansvd_irl.F#L173) | `lansvd_irl.c` [744](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lansvd_irl.c#L744) |
:::

+++

(sec-alg-11)=

### Change 11: error bounds that are too small

**Fortran**, [`dlansvd_irl.F`, line 246](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/double/dlansvd_irl.F#L246):

```fortran
call drefinebounds(min(m,n),dim,work(ialpha1),work(ibnd),
```

**The patch**, [`lansvd_irl.c`, line 345](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lansvd_irl.c#L345):

```diff
-        if (which == 0)  // which == 'S' (smallest)
+        if (which != 0)
         {
-            drefinebounds(int_min(m, n), dim, &work[ialpha1], &work[ibnd], epsn * anorm, eps34);
-        } else {  // which == 'L' (largest)
             drefinebounds(int_min(m, n), int_min(dim, *neig), &work[ialpha1], &work[ibnd], epsn * anorm, eps34);
```

**Slowly.** `drefinebounds` makes the error bounds smaller. If a Ritz value has the bound $b$,
and the nearest other singular value is at a distance $g$, a better bound is about $b^2 / g$. This
is the *gap theorem*. For $b = 10^{-8}$ and $g = 1$, the new bound is $10^{-16}$.

The theorem needs the distance to every singular value of $A$. The code has only the Ritz
values. A singular value that the search has *not found yet* is not among them.

A repeated value is the clear case. In exact arithmetic, the method finds only one copy. The
second appears later, from rounding errors. Until then, the code sees a large distance
where the true distance is 0. It makes the bound very small, and stops too early.

So the patch does not use the theorem for the smallest values. It tests the bounds
themselves, as @baglama2005augmented_implicitly do in their equation 2.13. The largest values keep the
old bounds.

**What goes wrong.** The matrix has 200 singular values. The first and second are the same, and
so are the third and fourth. Ask for 4. With the old bounds, 40 of 40 searches miss a copy, with no
error message. With the patch, none does.

:::{warning}
The patch makes this fault less common. It does not remove it. If the second copy
appears very late, the search can still miss it.
:::

:::{admonition} Tests
:class: tip

`test_smallest_repeated` does this calculation for two sizes and four data types. 5 of the 8
cases fail without this change.
:::

:::{dropdown} The same change in the other data types

| Type | Fortran lines | C lines |
| --- | --- | --- |
| `float32` | `slansvd_irl.F` [246](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/single/slansvd_irl.F#L246) | `lansvd_irl.c` [111](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lansvd_irl.c#L111) |
| `complex64` | `clansvd_irl.F` [249](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex8/clansvd_irl.F#L249) | `lansvd_irl.c` [577](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lansvd_irl.c#L577) |
| `complex128` | `zlansvd_irl.F` [248](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex16/zlansvd_irl.F#L248) | `lansvd_irl.c` [812](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lansvd_irl.c#L812) |
:::

+++

(sec-alg-12)=

### Change 12: what counts as 0

**Fortran**, [`dlanbpro.F`, line 372](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/double/dlanbpro.F#L372):

```fortran
if (alpha .lt. anorm*epsn .and. j.lt.k) then
```

**The patch**, `lanbpro.c`, lines [725](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L725) and [842](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L842):

```diff
-    const double epsn = (double)int_max(m, n) * eps;
...
-        if ((alpha < anorm * epsn) && (j < *k - 1))
+        if ((alpha < anorm * epsn2) && (j < *k - 1))
```

**Slowly.** This is the test for a length of almost 0. If it is true, PROPACK writes 0 in $B$,
and uses a random vector. `anorm` is the size of $A$. The two limits, relative to it, with
$n = \max(M, N)$ and $\varepsilon = 2^{-53}$:

| | Limit | For $n = 20{,}000$ |
| --- | :---: | :---: |
| before, `epsn` | $n \varepsilon$ | $2.2 \times 10^{-12}$ |
| after, `epsn2` | $\sqrt{n}\, \varepsilon$ | $1.6 \times 10^{-14}$ |

To write 0 in place of a number changes the problem. The search then finds the singular values of
a matrix that differs from $A$ by that number [@lehoucq1996deflation_techniques, section 4]. So the limit
must be close to the rounding error, and not much larger.

Larsen gives the limit as $O(\varepsilon \lVert A \rVert)$, without the constant
[@larsen1998lanczos_bidiagonalization, p. 42]. The factor $\sqrt{n}$ is a choice of this patch. @li2025backward_error find
a bound with the same factor for the total rounding error of the method.

**What goes wrong.** The matrix has 20,000 rows, and one element of $B$ is $8.9 \times 10^{-13}$. That is
below the old limit, and much larger than the rounding error. Before the patch, the largest
residual $\lVert A v - \sigma u \rVert$ is 2652 times the machine precision, $2 \varepsilon$.
After it, it is 5 times.

:::{admonition} Tests
:class: tip

`test_small_coupling_kept` does this calculation, with and without restarts. All 8 cases fail
without this change.
:::

:::{dropdown} The same change in the other data types

| Type | Fortran lines | C lines |
| --- | --- | --- |
| `float32` | `slanbpro.F` [373](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/single/slanbpro.F#L373), [504](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/single/slanbpro.F#L504) | `lanbpro.c` [339](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L339), [455](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L455) |
| `complex64` | `clanbpro.F` [389](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex8/clanbpro.F#L389), [525](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex8/clanbpro.F#L525) | `lanbpro.c` [1113](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L1113), [1226](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L1226) |
| `complex128` | `zlanbpro.F` [389](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex16/zlanbpro.F#L389), [526](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex16/zlanbpro.F#L526) | `lanbpro.c` [1498](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L1498), [1611](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L1611) |
:::

+++

## An estimate of size

+++

(sec-alg-13)=

### Change 13: a norm needs absolute values

PROPACK does not know the size of $A$. It estimates it from $B$, as the 1-norm of $B^\top B$. The
1-norm is the largest sum of the *absolute values* in a column.

**Fortran**, [`dlanbpro.F`, line 258](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/double/dlanbpro.F#L258):

```fortran
amax = max(amax,B(j,1),B(j,2))
```

**The patch**, [`lanbpro.c`, line 627](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L627), and five more lines:

```diff
-            amax = fmax(amax, fmax(B[j], B[j + ldb]));
+            amax = fmax(amax, fmax(fabs(B[j]), fabs(B[j + ldb])));
```

**Slowly.** The elements of $B$ are lengths, so they are positive. The code depends on this.
But the rotations of a restart can make them negative. The maximum then ignores a large
negative element, and the sums can cancel. The code also divides by `amax`, so a wrong
maximum can give very large numbers.

**What goes wrong.** With the full patch except this change, no demonstration here fails. Before
the other changes, the fault had an effect: [the other notebook](#sec-small-four) has the
case. The other changes seem to hide it. The argument for this change is the definition of
the norm.

:::{admonition} Tests
:class: tip

No test fails without this change.
:::

:::{dropdown} The same change in the other data types

| Type | Fortran lines | C lines |
| --- | --- | --- |
| `float32` | `slanbpro.F` [259](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/single/slanbpro.F#L259) | `lanbpro.c` [239](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L239) |
| `complex64` | `clanbpro.F` [268](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex8/clanbpro.F#L268) | `lanbpro.c` [1018](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L1018) |
| `complex128` | `zlanbpro.F` [267](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex16/zlanbpro.F#L267) | `lanbpro.c` [1403](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L1403) |
:::

+++

## Summary

| | Change | Effect if it is left out | Source | Tests |
| :---: | --- | --- | --- | --- |
| [1](#sec-alg-1) | `dim - k` shifts | wrong values, or no convergence | the method | `smallest_after_restart` |
| [2](#sec-alg-2) | use `transb` | wrong values for complex matrices | the code itself | `smallest_after_restart` |
| [3](#sec-alg-3) | `info = -1` | zeros, with no error | the routine without restarts | `restart_limit_raises`, `not_converged_message` |
| [4](#sec-alg-4) | `min(m, n, kmax)` | a false 0 | at most $N$ orthogonal columns | `complete_subspace` |
| [5](#sec-alg-5) | `dim == m` | wrong values for tall matrices | the shape of $B$ | `complete_subspace` |
| [6](#sec-alg-6) | bound 0 for `dim == n` | exact values are not accepted | $A = U B V^\top$ | `complete_subspace` |
| [7](#sec-alg-7) | `deflated` | vectors not orthogonal | [@larsen1998lanczos_bidiagonalization] | `new_vector_orthogonal_to_all` |
| [8](#sec-alg-8) | `delta` 0 after a restart | vectors not orthogonal | [@hernandez2008robust_efficient] | `orthogonal_after_restart` |
| [9](#sec-alg-9) | new start if $B$ is split | no convergence | [@sorensen1992implicit_application; @lehoucq1996deflation_techniques] | `restart_after_new_vector` |
| [10](#sec-alg-10) | choose how many to keep | slow, or no convergence | [@wu2000thickrestart_lanczos] | `smallest_restart_size`, `smallest_default_shifts` |
| [11](#sec-alg-11) | bounds without the gap theorem | misses repeated values | [@baglama2005augmented_implicitly] | `smallest_repeated` |
| [12](#sec-alg-12) | limit of $\sqrt{n}\,\varepsilon$ | large residuals for large matrices | [@lehoucq1996deflation_techniques; @larsen1998lanczos_bidiagonalization] | `small_coupling_kept` |
| [13](#sec-alg-13) | absolute values | none seen | the definition of a norm | none |

+++

(sec-alg-limits)=

## What the patch does not solve

- **A singular value of exactly 0.** The first right vector is $A^\top u$. It has no part along
  the vectors for 0, and neither have the later ones. The search misses the 0, and returns
  the next values with no error. A search that starts from a random *right* vector does not
  have this problem [@goldenberg2019golubkahan_davidson]. `test_smallest_exact_zero` records it as an expected
  failure.
- **Repeated values** can still be missed, as [change 11](#sec-alg-11) says.
- **Some searches for the smallest values do not converge.** For the matrix in
  [change 10](#sec-alg-10) with $k = 1$, the default subspace has 10 columns. The search ends
  with the error message, after 11,049 products.
- **The largest values often need a larger `maxiter`.** In [the comparison](#sec-alg-often), 230
  of the 576 searches end with an error message, before and after the patch. The default limit
  is $10k$ columns, and there are no restarts. This is a separate problem.
- **Some calls now raise an error** where they gave a result. That result had not converged.

+++

(sec-alg-check)=

## Check the numbers

The saved results come from builds of SciPy: before the patch, after it, and with the full patch
except for one change. Two scripts made them:
[`algorithm_compare.py`](propack_fixes/algorithm_compare.py) for the comparison, and
[`algorithm_demos.py`](propack_fixes/algorithm_demos.py) for the demonstrations.
[`algorithm_sources.py`](propack_fixes/algorithm_sources.py) found the lines for the links. The
tests are in [a separate patch](propack_fixes/algorithm_tests.patch). This cell checks the text:

```{code-cell} ipython3
:tags: [hide-input]

before, after = demos['before'], demos['after']

# The comparison.
total = {(build, which): counts(build, which).sum()
         for build in compare for which in compare[build]}
assert total['before', 'SM'][['searches', 'wrong', 'error']].tolist() == [480, 479, 0]
assert total['after', 'SM'][['wrong', 'error']].tolist() == [0, 0]
assert total['before', 'LM'][['searches', 'wrong', 'error']].tolist() == [576, 12, 230]
assert total['after', 'LM'][['wrong', 'error']].tolist() == [0, 230]
assert counts('before', 'LM')['wrong']['rank 3, 60 x 50'] == 12
assert counts('deflation', 'LM')['wrong']['rank 3, 60 x 50'] == 19
assert (counts('before', 'LM')['error'] == counts('after', 'LM')['error']).all()
for build, low, high in (('before', 53_000, 55_000), ('after', 220, 660),
                         ('ARPACK', 350, 2000)):
    frame = counts(build, 'SM').drop('random, 12 x 8')
    assert (frame['products'] / frame['searches']).between(low, high).all()

# The demonstrations: before, after, and with one change left out.
assert before['smallest_of_100'] == [0, 0, 0]
assert np.allclose(after['smallest_of_100'], [1, 2, 3])
assert demos['shifts']['single_precision'] == {'wrong': 51, 'error': 33}
assert demos['transpose']['complex_smallest'] == {'wrong': 20, 'error': 0}
assert after['complex_smallest'] == after['single_precision'] == {'wrong': 0, 'error': 0}
assert before['restart_limit'] == demos['error']['restart_limit'] == [0]
assert 'and 1000 restarts' in after['restart_limit']
assert demos['subspace']['tall_smallest'] == [0]
assert np.allclose(demos['subspace']['tall_all'], [1, 2, 3])
assert np.allclose(demos['last row']['tall_all'], [0.228, 1.412, 2.9996], atol=5e-4)
assert 'did not converge' in demos['bound']['tall_all']
assert np.allclose(after['tall_all'], [1, 2, 3])
assert round(demos['deflation']['low_rank_vectors'], 2) == 0.32
assert after['low_rank_vectors'] < 4e-15
assert demos['estimate']['restarted_vectors']['above 1e-10'] == 67
assert round(demos['estimate']['restarted_vectors']['worst'], 2) == 0.84
assert after['restarted_vectors']['converged'] == 140
assert after['restarted_vectors']['worst'] < 7e-12
assert 'did not converge' in demos['split']['split_matrix']
assert np.allclose(after['split_matrix'], [1, 2])
assert [demos[build]['small_subspace']['error']
        for build in ('keep k', 'paper limit', 'after')] == [14, 7, 0]
assert after['products']['1'] == [11049, 'error']
assert demos['refine']['repeated_values'] == {'wrong': 40, 'error': 0}
assert after['repeated_values'] == {'wrong': 0, 'error': 0}
assert round(demos['limit']['small_coupling']) == 2652
assert round(after['small_coupling']) == 5
assert np.isclose(20_000 * 2**-53, 2.2e-12, rtol=0.02)
assert np.isclose(20_000**0.5 * 2**-53, 1.6e-14, rtol=0.02)
assert np.isclose(20_000 * 2**-52 / 5, 8.9e-13, rtol=0.01)
# Without change 13, only the number of products can differ.
assert all(demos['norm'][name] == after[name] for name in after)

# The tests that fail if one change is left out.
failures = {build: {name: result['failed'] for name, result in results.items()
                    if result.get('failed')} for build, results in tests.items()}
assert failures['before']['test_smallest_after_restart'] == 12
assert len(failures['shifts']) == 7 and failed('shifts') == 34
assert failures['shifts']['test_smallest_exact_zero'] == 1
assert failed('transpose') == 25
assert {'test_restart_limit_raises', 'test_not_converged_message',
        'test_shifts'} < set(failures['error'])
assert failures['subspace'] == {'test_complete_subspace': 14}
assert failures['last row'] == failures['bound'] == {
    'test_thin_hilbert': 4, 'test_complete_subspace': 36}
assert failures['deflation']['test_new_vector_orthogonal_to_all'] == 4
assert failures['estimate'] == {'test_orthogonal_after_restart': 2}
assert round(1e5 * np.finfo(float).eps, 12) == 2.2e-11
assert failures['split'] == {'test_restart_after_new_vector': 4}
assert {'test_smallest_restart_size',
        'test_smallest_default_shifts'} < set(failures['keep k'])
assert failures['paper limit'] == {'test_smallest_default_shifts': 1}
assert failures['refine'] == {'test_smallest_repeated': 5}
assert failures['limit'] == {'test_small_coupling_kept': 8}
assert failures['norm'] == failures['after'] == {}

# The Fortran lines are the same in the version of 2005.
assert all(line['in 2005'] for lines in sources['fortran'].values()
           for line in lines.values())

print('passed with the full patch:',
      sum(result.get('passed', 0) for result in tests['after'].values()))
```

+++

## Limits

- The matrices in [the comparison](#sec-alg-often) have at most 150 rows or columns. For `SM`,
  none is singular, and none has repeated values by design.
- The demonstrations show that each change is necessary for some matrix. They do not show how
  common such matrices are.
- The Fortran code was compared as source. It was not run.
- The builds were tested on macOS (ARM), with the BLAS from Apple. The full patch also passes
  the tests with OpenBLAS on the same computer. The saved results do not include that run.
- The patch and its line numbers are for [SciPy at commit
  4fa2f48b10](https://github.com/scipy/scipy/commit/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0).
  They can change in review.
