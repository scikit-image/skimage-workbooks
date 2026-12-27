---
title: 'On the PROPACK thick restart in SciPy: five more changes'
date: '2026-12-27'
bibliography:
  - ../library.bib
  - ../scipy.bib
kernelspec:
  display_name: Python 3 (ipykernel)
  language: python
  name: python3
---

:::{related}
https://github.com/scipy/scipy/pull/27415 | The pull request that this notebook starts from; it is open
https://github.com/scipy/scipy/pull/27433 | An earlier, closed patch for the same faults, in [](on_propack_algorithm.md); [](#sec-thick-dropped) compares the two
https://github.com/scipy/scipy/pull/27400 | The first patch, now in SciPy: errors from the change to C, in [](on_propack_port.md)
:::

:::{changelog}
2026-12-27 | claude-code:claude-opus-5-6 | Create workbook
:::

`scipy.sparse.linalg.svds(..., solver='propack')` finds a few singular values of a matrix
with PROPACK. The pull request [scipy#27415](https://github.com/scipy/scipy/pull/27415)
corrects most of the wrong results for the smallest values. This notebook is about [five
changes on top of it](propack_fixes/thick.patch). They make the search for the smallest
values faster, and they correct faults that remain.

*Main* is SciPy without #27415. *#27415* is that pull request, at commit `0d19fc722f`. *The
branch* is #27415 with the five changes. `SM` and `LM` are the values of the option `which`:
the smallest and the largest singular values.

```{code-cell} ipython3
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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
collection, compare, demos, low_rank, tests, timings, trace = (
    json.loads((fixes / f'thick_{name}.json').read_text())
    for name in ('collection', 'compare', 'demos', 'low_rank', 'tests',
                 'timings', 'trace'))
# The results for main, for #27433 and for ARPACK are from the earlier notebook.
old_collection, old_compare = (
    json.loads((fixes / f'algorithm_{name}.json').read_text())
    for name in ('collection', 'compare'))
```

+++

(sec-thick-why)=

## Why more changes help

+++

The five changes, in the order of this notebook:

| | Change | What it gives |
| :---: | --- | --- |
| [1](#sec-thick-1) | Choose how many vectors a restart keeps, and vary the number | The search for the smallest values is faster, and converges more often |
| [2](#sec-thick-2) | Do not make the error bounds smaller with the gap theorem, for `SM` | Change 1 does not miss copies of repeated values |
| [3](#sec-thick-3) | Correct against all vectors after a restart | The singular vectors are orthogonal |
| [4](#sec-thick-4) | Correct against all vectors if one correction was not enough | No wrong vectors for repeated values, for `LM` too |
| [5](#sec-thick-5) | Use a random vector itself if its product with $A$ gives nothing new | Right vectors for singular values of 0, and no error for a very low rank |

+++

(sec-thick-collection)=

### Published matrices

The first test is the one from [the earlier notebook](#sec-alg-collection). It has 53 matrices
from published sources, and many are difficult by design. Each matrix has four searches: $k = 1$
and $k = 6$, each with two random seeds. That is 212 searches in each row below. A result is
*right* if all its values, residuals and dot products have an error of less than $10^{-6}$. It is
*wrong* if one of them is larger, and there is no error message.

`maxiter` is the largest number of columns that PROPACK builds. The default is $10k$.

```{code-cell} ipython3
NAMES = {'before': 'main', 'after': '#27433'}
old = pd.DataFrame(old_collection)
old['build'] = old['build'].replace(
    NAMES | {f'{old}, maxiter 200': f'{new}, maxiter 200' for old, new in NAMES.items()})
collection = pd.concat([old, pd.DataFrame(collection)], ignore_index=True)
KINDS = ['right', 'wrong', 'error']
ROWS = ['main', '#27415', 'the branch', 'ARPACK',
        'main, maxiter 200', '#27415, maxiter 200', 'the branch, maxiter 200']


def outcome_counts(which, builds=ROWS):
    """Return the number of results of each kind, for each build."""
    rows = collection[collection['which'] == which]
    found = pd.crosstab(rows['build'], rows['result'])
    return found.reindex(index=[build for build in builds if build in found.index],
                         columns=KINDS, fill_value=0)


fig, ax = plt.subplots(figsize=(6.6, 2.5))
found = outcome_counts('SM')
left = np.zeros(len(found))
for kind, color in zip(KINDS, (C_FIXED, C_NOW, '#c3c2b7')):
    bars = ax.barh(found.index, found[kind], left=left, height=0.62,
                   color=color, edgecolor='white', lw=1.5, label=kind)
    ax.bar_label(bars, [n if n > 7 else '' for n in found[kind]],
                 label_type='center', fontsize=8,
                 color=INK if kind == 'error' else 'white')
    left += found[kind].to_numpy()
ax.invert_yaxis()
ax.spines[['bottom', 'left']].set_visible(False)
ax.tick_params(length=0, labelbottom=False)
ax.set_title("The smallest values, which='SM'", loc='left')
ax.legend(['right', 'wrong, no message', 'error message'], ncols=3, frameon=False,
          loc='lower right', bbox_to_anchor=(1, 1.08))
fig.tight_layout()
plt.show()
```

```{code-cell} ipython3
pd.concat({which: outcome_counts(which) for which in ('SM', 'LM')}).rename(
    columns={'error': 'error message'})
```

- **#27415 is a large improvement on main.** 170 of the 212 results for `SM` are wrong on main, and 8 in #27415.
- **The branch gives 53 more right results** than #27415 with the default options: 153 and 100. With `maxiter=200`,
  it gives 30 more: 196 and 166.
- **No right result is lost.** Each search for `SM` that is right in #27415 is right in the branch too.
- **Four error messages become wrong results.** Two are for `Maragal_3`, which has 247 singular values of 0. Two are for
  `two equal columns`, which has one.
- **All 8 wrong results of the branch for `SM`** are for matrices with a singular value of 0. [](#sec-thick-limits) comes back to them.
- **The counts for `LM` are the same** in the two builds.

+++

(sec-thick-ordinary)=

### Ordinary matrices

These matrices are small, and not difficult by design. There are 576 searches: six kinds of matrix, four
data types, eight random seeds, and $k = 1, 3, 5$, with the default options. *Products* is the average
number of products with $A$ or its transpose in one search.

```{code-cell} ipython3
def counts(source, build, which):
    """Return the counts for each kind of matrix, for all the data types."""
    frames = [pd.DataFrame(rows).T for rows in source[build][which].values()]
    return sum(frames[1:], frames[0])


results = {'main': counts(old_compare, 'before', 'SM'),
           '#27415': counts(compare, '#27415', 'SM'),
           'the branch': counts(compare, 'the branch', 'SM'),
           'ARPACK': counts(old_compare, 'ARPACK', 'SM')}
pd.concat({build: pd.DataFrame({
    'wrong': frame['wrong'], 'error message': frame['error'],
    'products': frame['products'] // frame['searches']})
    for build, frame in results.items()}, axis=1)
```

Each row has 96 searches.

- **#27415 has no wrong result.** On main, 532 of the 576 are wrong.
- **The branch also has no error message.** #27415 has 17, all for the square random matrices.
- **The branch uses fewer products.** The total is 169,398 for the branch, and 764,556 for #27415.

+++

(sec-thick-time)=

### Time

A correction against all vectors costs time, but it needs no products with $A$. So fewer products do not
always mean less time. The next table has times for one thread on one computer:

```{code-cell} ipython3
builds = ['#27415', 'the branch', 'ARPACK']
pd.DataFrame({(build, name): {case: row[key] for case, row in timings[build]['cases'].items()}
              for build in builds
              for name, key in (('ms', 'ms'), ('products', 'products'))}).round(1)
```

```{code-cell} ipython3
small = {build: np.array(timings[build]['corpus ms']) for build in builds}
speedup = small['#27415'] / small['the branch']
print(f'{len(speedup)} small matrices, smallest values')
print(f'time of #27415 / time of the branch: median {np.median(speedup):.1f}, '
      f'from {speedup.min():.1f} to {speedup.max():.1f}')
```

All the results in the table are right.

- **The search for the smallest values is faster if it restarts.** The branch is about 3 times faster for the dense matrix with
  60 rows, and 2.6 times faster for the slow case with 2000 rows. It is faster for each of the 120 small matrices.
- **The slow case uses 5 times fewer products**, but the time does not fall as much. The corrections against all vectors take
  the rest. If a product with $A$ is slow, the gain is nearer to 5.
- **The times for `LM` do not change**, and neither do those for `SM` without a restart.

+++

(sec-thick-largest)=

### The largest values

`which='LM'` is the default of `svds`. For matrices without repeated values, the branch
and #27415 give the same number of right results, wrong results and errors for `LM`, in each test of this
notebook.

They are different for repeated values. The next test has matrices with 39 or 40 rows and columns. The singular values
go from 1 to 0.05, and each one occurs 1 to 5 times. Ask for the 5 largest, with the default
options. There are 100 matrices in each row. The limit for an error is $10^{-8}$ here:

```{code-cell} ipython3
def repeated_counts(builds):
    """Return the counts of the test with repeated values."""
    return pd.concat({name: pd.DataFrame(demos[build]['repeated_largest']).T.rename(
        columns={'error': 'error message'}) for name, build in builds.items()},
        axis=1).rename_axis('copies')


repeated_counts({'#27415': '#27415', 'the branch': 'the branch'})
```

- **With four copies, 30 of 100 searches fail in #27415.** 16 of them give singular vectors that are not orthogonal, 1 gives a
  wrong value, and 13 end with an error message. In the branch, all 100 are right.
- **With five copies, most results are wrong in both.** The search misses one or more copies of the largest
  value. This is a limit of the method, and [](#sec-thick-limits) comes back to it.

The errors in the vectors are small, but much larger than rounding errors. This is one of the matrices with four copies:

```{code-cell} ipython3
pd.DataFrame({build: {'largest error in the dot products':
                      '{:.0e}'.format(demos[build]['repeated_example']['dots'])}
              for build in ('#27415', 'the branch')})
```

+++

(sec-thick-tests)=

### Each change is necessary

There is one build of SciPy for each change, with the other four changes and *without* that one. The table counts the test cases
in the branch's `test_propack.py` that fail in each build:

```{code-cell} ipython3
changes = {'keep': '1: how many vectors to keep', 'vary': '1, only the variation',
           'refine': '2: the gap theorem',
           'restart': '3: after a restart', 'second': '4: the second correction',
           'product': '5: a random vector'}
pd.DataFrame({'failed test cases': {
    name: sum(tests[build].values()) for build, name in
    ({'#27415': 'all five'} | changes | {'the branch': 'none'}).items()}}
    ).rename_axis('left out')
```

+++

## Background

[The first notebook](on_propack_port.md) explains Lanczos bidiagonalization, and the estimates
of orthogonality. This section adds the restart.

$A$ has $M$ rows and $N$ columns. PROPACK builds orthogonal columns $U$ and $V$, and a small
matrix $B$, so that

$$
A V_d = U_{d+1} B_d
$$

$d$ is the number of columns of $V$. $B$ has $d + 1$ rows and $d$ columns. It is zero except on
its diagonal ($\alpha$), and just below it ($\beta$). The singular values of $B$ are the *Ritz
values* $\theta_i$. They are the estimates of the singular values of $A$.

```{code-cell} ipython3
def extend(A, U, V, B, start):
    """Fill the columns of U, V and B from `start`, with full orthogonalization."""
    for j in range(start, V.shape[1]):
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


def lanczos(A, d, rng):
    """Return U, V and B after `d` steps."""
    m, n = A.shape
    U, V, B = np.zeros((m, d + 1)), np.zeros((n, d)), np.zeros((d + 1, d))
    u = rng.random(m)
    U[:, 0] = u / np.linalg.norm(u)
    extend(A, U, V, B, 0)
    return U, V, B
```

+++

(sec-thick-restart)=

### The thick restart

`svds` limits $d$ to `maxiter`. For the smallest values, this is often not enough. PROPACK then *restarts*:
it keeps a part of the subspace, and builds the rest again.

Main does this with rotations: one sweep over $B$ for each vector that it removes. #27415 replaces the
sweeps by a *thick restart* [@stoll2012krylovschur_approach]. It uses the singular value decomposition of $B_d$. Let $\Sigma$
have the $q$ singular values to keep, and let the columns of $Q$ and $P$ be their right and left singular vectors. Then

$$
A (V_d Q) = (U_{d+1} P) \Sigma
$$

The next step must be able to continue from the last left vector. In the Lanczos process, $A^\top$ times an *earlier* column of $U$
gives nothing outside $V$. Only the last column gives a new direction. After the change to $U_{d+1} P$, all the
columns give a part of the new direction.

The restart corrects this in two steps. It adds one more column to $P$: the vector $p$ with $p^\top B_d = 0$. It then
multiplies by an orthogonal matrix $H$, which moves the whole part of the new direction to the last column:

```{code-cell} ipython3
def thick_restart(U, V, B, q):
    """Keep the `q` smallest singular values of B."""
    P, s, Qt = np.linalg.svd(B)  # The last column of P is the vector p.
    P, s, Q = P[:, -q - 1:], s[-q:], Qt[-q:].T
    # The first column of H is parallel to the last row of P. Move it to the end.
    H = np.linalg.qr(np.c_[P[-1], np.eye(q + 1)[:, :q]])[0]
    H = np.roll(H, -1, axis=1)
    return U @ P @ H, V @ Q, H[:q].T * s


A = np.diag(np.arange(1., 101))
U, V, B = lanczos(A, 30, np.random.default_rng(0))
U_new, V_new, B_new = thick_restart(U, V, B, 5)
ritz = np.linalg.svd(B, compute_uv=False)
pd.DataFrame({'5 smallest Ritz values': ritz[-5:],
              'after the restart': np.linalg.svd(B_new, compute_uv=False)}).round(6)
```

The next cell checks the relation between $A$, $U$, $V$ and $B$. It then measures the part of $A^\top u$ outside $V$, for each column $u$ of
the new $U$:

```{code-cell} ipython3
print('error in A V = U B: {:.0e}'.format(np.abs(A @ V_new - U_new @ B_new).max()))
outside = A.T @ U_new
outside = np.linalg.norm(outside - V_new @ (V_new.T @ outside), axis=0)
print('part outside V, earlier columns: {:.0e}'.format(outside[:-1].max()))
print('part outside V, last column: {:.1f}'.format(outside[-1]))
assert np.abs(A @ V_new - U_new @ B_new).max() < 1e-12
assert outside[:-1].max() < 1e-12 and outside[-1] > 1
assert np.allclose(ritz[-5:], np.linalg.svd(B_new, compute_uv=False))
```

`B_new` is not bidiagonal. #27415 chooses the orthogonal matrices so that it is. The rest of PROPACK can then use it without change.

+++

(sec-thick-corrected)=

### What #27415 corrects

| Fault on main | In #27415 |
| --- | --- |
| A restart uses too few shifts, and loses the smallest values | The thick restart has no shifts |
| The wrong product for complex matrices | Corrected |
| No error if the search does not converge | `LinAlgError` |
| The last row of $B$ is ignored for some shapes, and exact values are not accepted | Corrected |
| Rounding errors become a new column | Uses the limit $\sqrt{n}\,\varepsilon$, and corrects a short column against all others |
| `tol` is relative to the largest value for `SM` | Relative to each value |

[The earlier notebook](on_propack_algorithm.md) explains the first five.

In the code below, `-` is a line that the branch removes, `+` is a line that it adds, and `...` stands
for text that does not change. PROPACK has a copy of each routine for each data type. The text reads the `float64` copy. Links go to the
code of #27415.

+++

## The changes

+++

(sec-thick-1)=

### Change 1: how many vectors to keep

[`_svdp.py`, line 225](https://github.com/scipy/scipy/blob/0d19fc722f1c2c692b525075e9f4a8de7435beac/scipy/sparse/linalg/_svdp.py#L225), and
[`lansvd_irl.c`, line 518](https://github.com/scipy/scipy/blob/0d19fc722f1c2c692b525075e9f4a8de7435beac/scipy/sparse/linalg/_propack/PROPACK/src/lansvd_irl.c#L518):

```diff
-            shifts = kmax - k
+            # -1 tells PROPACK to choose the number at each restart
+            shifts = -1 if which == 'SM' else kmax - k
...
+            if (p < 0)
+            {
+                k = dnum_keep(dim, *neig, nconv, &work[ialpha1], iter);
+                kold = k;
+            }
```

**Slowly.** `shifts` is the number of vectors to remove at a restart. #27415 removes $d - k$, so it keeps the $k$
wanted vectors and no others. There is a balance:

- A restart that keeps **more** vectors has better information. Each later step then reduces the
  error more.
- But there are **fewer** steps before the next restart.

@wu2000thickrestart_lanczos give a formula, for the thick restart. Keep $q$ vectors. Then $d - q$ steps follow, and
each reduces the error by a factor that depends on $e^{-\sqrt{\gamma}}$, where

$$
\gamma = \frac{\theta_\text{next}^2 - \theta_\text{wanted}^2}{\theta_\text{largest}^2 - \theta_\text{wanted}^2}
$$

$\theta_\text{wanted}$ is the largest of the wanted Ritz values. $\theta_\text{next}$ is the smallest one that
is *not* kept. If more are kept, $\theta_\text{next}$ is farther away, and $\gamma$ is larger. The best $q$ makes
this product largest:

$$
\xi = (d - q) \sqrt{\gamma}
$$

This is the strategy "maximize $\xi$" in section 4 of that paper. The upper limit for $q$ is from the paper too: it is $(3d + 2c)/5$, where
$c$ is the number of values that have converged. The denominator of $\gamma$ is the same for each $q$, so the
code leaves it out:

```{code-cell} ipython3
def best_keep(theta, wanted_count, converged=0):
    """Return the number of vectors to keep that gives the largest xi."""
    d = len(theta)
    theta = theta / theta[0]  # Largest first.
    wanted = theta[d - wanted_count]
    limit = min((3 * d + 2 * converged) // 5, d - 2)
    keep, best = wanted_count, 0
    for q in range(wanted_count, limit + 1):
        xi = (d - q) * np.sqrt(theta[d - 1 - q]**2 - wanted**2)
        if xi > best:
            keep, best = q, xi
    return keep
```

The figure shows $\xi$ at the first restart for $k = 4$. The matrix has 1000 singular values, 0.02
apart:

```{code-cell} ipython3
d, k = 40, 4
sigma = np.arange(1, 1001) / 50
theta = np.linalg.svd(lanczos(np.diag(sigma), d, np.random.default_rng(0))[2],
                      compute_uv=False)
q = np.arange(k, 3 * d // 5 + 1)
gamma = ((theta[d - 1 - q]**2 - theta[d - k]**2)
         / (theta[0]**2 - theta[d - k]**2))
xi = (d - q) * np.sqrt(gamma)
chosen = best_keep(theta, k)

fig, ax = plt.subplots(figsize=(6.4, 3))
ax.plot(q, xi, 'o-', ms=4, lw=1, color=C_FIXED)
ax.plot(k, xi[0], 'o', ms=8, color=C_NOW)
ax.plot(chosen, xi[chosen - k], 'o', ms=8, color=C_FIXED)
ax.annotate(f'#27415: keep {k}', (k, xi[0]), xytext=(10, -3),
            textcoords='offset points', color=INK)
ax.annotate(f'the branch: keep {chosen}', (chosen, xi[chosen - k]), xytext=(0, 9),
            textcoords='offset points', ha='center', color=INK)
ax.set(xticks=range(k, q[-1] + 1, 4), xlabel='vectors to keep, $q$', ylabel=r'$\xi$',
       ylim=(0, 1.15 * xi.max()), title='The expected gain of one restart')
plt.show()
```

```{code-cell} ipython3
# The text depends on this.
assert chosen == k + np.argmax(xi) and k < chosen < q[-1]
assert xi[0] < 0.5 * xi.max()
```

**What goes wrong.** #27415 needs many more products for this matrix. For $k \le 4$, it reaches the limit of 1000
restarts, and gives an error message. The next cell has the products for each $k$, with the default options:

```{code-cell} ipython3
def products_table(builds):
    """Return the products and the result for the matrix in the figure."""
    return pd.DataFrame({name: {f'k = {k}': '{:,} ({})'.format(*row) for k, row in
                                demos[build]['smallest_of_1000'].items()}
                         for name, build in builds.items()})


products_table({'#27415': '#27415', 'without change 1': 'keep',
                'the branch': 'the branch'})
```

The branch still fails for $k = 1$. The default `maxiter` is $10k$, so the subspace has only 10 columns.

One large singular value has a similar effect. For the values 1, 2, ..., 199 and 1000, with `maxiter=60` and $k = 3$, #27415 needs about 4000 products,
and the branch about 840.

+++

(sec-thick-vary)=

### Change 1, second part: vary the number

[`dnum_keep`](propack_fixes/thick.patch) does not always return the best $q$:

```diff
+    if (iter % 16 == 15) { keep = (neig + keep) / 2; }  // Break a possible cycle
+    return keep;
```

`iter` is the number of earlier restarts, `neig` is $k$, and `keep` is the best $q$. So every 16th restart keeps only half of
the *extra* vectors, those that are not wanted.

**Slowly.** The formula for $\xi$ looks at one restart. It does not show what happens if the same choice
comes back many times. The next cell does 400 restarts, for the values $1/300, 2/300, \ldots, 1$. It asks for the smallest, with 10 columns:

```{code-cell} ipython3
def search(A, d, k, choose, restarts, rng):
    """Return the Ritz values before each restart."""
    U, V, B = lanczos(A, d, rng)
    found = []
    for i in range(restarts):
        theta = np.linalg.svd(B, compute_uv=False)
        found.append(theta)
        q = choose(theta, k, i)
        U_new, V_new, B_new = thick_restart(U, V, B, q)
        U[:, :q + 1], V[:, :q], B[:] = U_new, V_new, 0
        B[:q + 1, :q] = B_new
        extend(A, U, V, B, q)
    return np.array(found)


def fixed(theta, k, i):
    return best_keep(theta, k)


def varied(theta, k, i):
    """Return the number of vectors to keep, as `dnum_keep` in the branch does."""
    keep = best_keep(theta, k)
    return (k + keep) // 2 if i % 16 == 15 else keep


A = np.diag(np.arange(1, 301) / 300)
paths = {rule.__name__: search(A, 10, 1, rule, 400, np.random.default_rng(0))
         for rule in (fixed, varied)}
```

A restart removes the largest Ritz values. These are the four largest, before four consecutive restarts with the best $q$ each
time:

```{code-cell} ipython3
removed = pd.DataFrame(paths['fixed'][200:204, :4],
                       index=[f'restart {i}' for i in range(200, 204)],
                       columns=['largest', 'second', 'third', 'fourth'])
removed.round(3)
```

The search is in a *cycle*. Restarts 200 and 202 remove almost the same values, and so do 201 and 203. To remove a Ritz
value $\theta$ is to multiply the start vector by $A A^\top - \theta^2$. This makes the parts for singular values near $\theta$ small,
and changes others less. With the same $\theta$ again and again, the search always reduces the same parts.

A different $q$ breaks the cycle:

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(6.4, 3))
for name, color, place in (('fixed', C_NOW, (250, 1)), ('varied', C_FIXED, (225, 1e-7))):
    error = np.abs(paths[name][:, -1] * 300 - 1)
    ax.semilogy(error, lw=2, color=color)
    ax.text(*place, {'fixed': 'the best $q$ each time',
                     'varied': 'every 16th restart\nkeeps fewer'}[name], color=INK)
ax.set(xlabel='restarts', ylim=(1e-15, 100),
       title='Relative error of the smallest Ritz value')
plt.show()
```

```{code-cell} ipython3
# The text depends on this.
steps = paths['fixed'][200:204, :4]
assert np.abs(steps[2:] - steps[:2]).max() < 1e-3 < 0.05 < np.abs(steps[1] - steps[0]).max()
last = {name: abs(path[-1, -1] * 300 - 1) for name, path in paths.items()}
assert last['fixed'] > 0.005 and last['varied'] < 1e-12
```

This fault is known for the Lanczos method. The two papers below are about eigenvalues of a symmetric matrix, and use the unwanted Ritz values
as shifts. That is the same as a thick restart [@wu2000thickrestart_lanczos].

- @calvetti1994implicitly_restarted, section 3, describe slow convergence for the smallest eigenvalues: the large ones "reappear as shifts in
  almost every iteration".
- @breuer2016new_filtering, section 2, calls this *stagnation* of the unwanted Ritz values, and connects it with a small subspace. It is "often
  periodic": the values are much closer to those of two restarts before than to those of the last one.

Both papers replace some of the shifts by other numbers, which are not Ritz values. A thick restart has no shifts to replace, but it can change $q$.

Restarted methods for linear equations have similar cycles. @baker2009simple_strategy prove it for GMRES with a symmetric matrix, if the restart
parameter never increases. They vary that parameter to disrupt "this repetitiveness". @faber2023forsythe_conjecture give the history for the conjugate
gradient method, from a conjecture of Forsythe in 1968.

**What goes wrong.** This matters for a small subspace. The next table has the products of PROPACK for the smallest of the values
$1/n, 2/n, \ldots, 1$, with the default options:

```{code-cell} ipython3
def default_table(builds):
    """Return the products and the result for n evenly spaced values, k = 1."""
    return pd.DataFrame({name: {f'n = {n}': '{:,} ({})'.format(*row) for n, row in
                                demos[build]['smallest_default'].items()}
                         for name, build in builds.items()})


default_table({'without the variation': 'vary', 'the branch': 'the branch'})
```

The variation also gives 17 more right results for the published matrices:

```{code-cell} ipython3
outcome_counts('SM', ['without the variation', 'the branch'])
```

**Why 16.** No theory gives this number. The next table has the total products of two tests, for other choices. The first test is the
table above, and the second is the matrix with 1000 values, for $k = 1$ to $8$:

```{code-cell} ipython3
def total_row(build):
    """Return the total products and the number of errors of two tests."""
    row = {}
    for title, demo in ('n values', 'smallest_default'), ('1000 values', 'smallest_of_1000'):
        products, kinds = zip(*demos[build][demo].values())
        row |= {(title, 'products'): sum(products), (title, 'errors'): kinds.count('error')}
    return row


periods = pd.DataFrame({name: total_row(build) for name, build in
                        ({'never': 'vary'} | {str(n): f'every {n}' for n in (2, 4, 8)}
                         | {'16': 'the branch', '32': 'every 32', '64': 'every 64'}
                         ).items()}).T.rename_axis('keep fewer every')
periods
```

8, 16 and 32 give similar totals. With 2, 4 or 64, one or two of the five matrices in the first test fail.

:::{admonition} Tests
:class: tip

- `test_smallest_varied_restart_size` asks for the smallest of 200, 300 and 400 values, with 10 columns. 10 of its 12 cases fail
  without the variation.
- `test_smallest_restart_size` counts the products for a matrix like the one in the figure.
- `test_smallest_random` has searches that do not converge without this change.
- `test_smallest_explicit_shifts` checks that a caller of the private function `_svdp` can still give
  `shifts`.
:::

+++

(sec-thick-2)=

### Change 2: error bounds that are too small

[`lansvd_irl.c`, line 464](https://github.com/scipy/scipy/blob/0d19fc722f1c2c692b525075e9f4a8de7435beac/scipy/sparse/linalg/_propack/PROPACK/src/lansvd_irl.c#L464):

```diff
-        if (which == 0)  // which == 'S' (smallest)
+        if (which != 0)
         {
-            drefinebounds(int_min(m, n), dim, &work[ialpha1], &work[ibnd], epsn * anorm, eps34);
-        } else {  // which == 'L' (largest)
             drefinebounds(int_min(m, n), int_min(dim, *neig), &work[ialpha1], &work[ibnd], epsn * anorm, eps34);
```

**Slowly.** Each Ritz value has an error bound $b$. `drefinebounds` makes it smaller. If the nearest other
singular value is at a distance $g$, a better bound is about $b^2 / g$. This is the *gap theorem*. For $b =
10^{-8}$ and $g = 1$, the new bound is $10^{-16}$.

The theorem needs the distance to every singular value of $A$. The code has only the Ritz values. A singular value that
the search has *not found yet* is not among them.

A repeated value is the clear case. In exact arithmetic, the method finds only one copy. The second appears later, from
rounding errors. Until then, the code sees a large distance where the true distance is 0.

The next matrix has the singular values 0.1, 0.1, 0.2 and 0.3, and 196 values from 1 to 2. The figure follows the second-smallest
Ritz value, without restarts. Its true value is 0.1:

```{code-cell} ipython3
sigma = np.r_[.1, .1, .2, .3, np.linspace(1, 2, 196)]
B = lanczos(np.diag(sigma), 80, np.random.default_rng(0))[2]
size = np.arange(10, 81)
second, bound, refined = np.zeros((3, len(size)))
for i, d in enumerate(size):
    _, s, Qt = np.linalg.svd(B[:d, :d])
    s, bounds = s[::-1], B[d, d - 1] * np.abs(Qt[::-1, -1])
    second[i], bound[i] = s[1], bounds[1]
    gap = min(s[1] - s[0], s[2] - s[1]) - bounds[:3].max()
    refined[i] = bound[i]**2 / gap if gap > bound[i] else bound[i]
limit = 16 * np.finfo(float).eps * sigma.max()  # The limit in the C code.
appears = size[np.argmax(second < 0.11)]

fig, ax = plt.subplots(figsize=(6.4, 3.2))
ax.axvspan(appears, size[-1], color='#c3c2b7', alpha=0.35, lw=0)
ax.semilogy(size, bound, lw=2, color=C_FIXED)
ax.semilogy(size, refined, lw=2, color=C_NOW)
ax.axhline(limit, color=MUTED, lw=1, ls='--')
ax.text(10, limit * 2, 'limit', color=INK)
ax.text(33.5, 1e-7, 'bound $b$', color=INK)
ax.text(23, 1e-11, '$b^2/g$', color=INK)
ax.text(appears + 1, 1e-24, 'the second copy\nof 0.1 is there', color=INK)
ax.set(xlabel='columns of $V$', ylim=(1e-34, 10),
       title='The search stops when the bound is below the limit')
plt.show()
```

```{code-cell} ipython3
stops = {name: size[np.argmax(values < limit)]
         for name, values in {'b': bound, 'b^2 / g': refined}.items()}
print('below the limit at:', {name: int(value) for name, value in stops.items()})
print('the second copy appears at:', appears)
assert stops['b^2 / g'] + 10 < stops['b'] < appears
```

Both bounds are too small before the second copy appears. For $b$, this starts later. So the patch makes the fault less common, but does not remove
it. The largest values keep the old bounds.

@baglama2005augmented_implicitly also test the bounds themselves, in their equation 2.13. So does
@stoll2012krylovschur_approach, in section 5: the test there is the length of the residual, without the gap theorem.

**What goes wrong.** This change is for the branch. In #27415 the search is slow, and the second copy has time to
appear. With change 1 the search is faster, and stops too early. The next matrix has 200 singular values from 1 to 20. The first and second are the same, and so are the third and fourth.
Ask for 4, with 40 random starts:

```{code-cell} ipython3
def outcomes(demo, builds):
    """Return the counts of one demonstration, for several builds."""
    return pd.DataFrame({name: demos[build][demo] for name, build in builds.items()}
                        ).T.rename(columns={'error': 'error message'})


outcomes('repeated_values', {
    '#27415': '#27415', 'without change 1': 'keep',
    'without change 2': 'refine', 'the branch': 'the branch'})
```

:::{admonition} Tests
:class: tip

`test_smallest_repeated` does this calculation for two sizes and four data types. 5 of the 8 cases fail without this
change.
:::

+++

(sec-thick-3)=

### Change 3: the vectors after a restart

[`lansvd_irl.c`, before line 518](https://github.com/scipy/scipy/blob/0d19fc722f1c2c692b525075e9f4a8de7435beac/scipy/sparse/linalg/_propack/PROPACK/src/lansvd_irl.c#L518):

```diff
+            // After a restart, the relation A * V = U * B has larger rounding errors than [sdcz]lanbpro
+            // assumes, so its estimates of the loss of orthogonality are too small. From now on, use full
+            // reorthogonalization (delta = 0). ...
+            doption[0] = 0.0;
```

**Slowly.** Rounding errors make a new vector less orthogonal to the earlier ones. PROPACK estimates the loss, and corrects a vector
when its estimate is larger than `delta`. The first option is `delta`. With `delta` $= 0$, PROPACK corrects each vector, against
all the earlier ones.

The estimates come from a formula, not from dot products. The formula assumes that $A V = U B$ is exact, except for the
rounding error of one step. A restart multiplies $U$, $V$ and $B$ by other matrices, and this adds more rounding errors. After that,
the estimates are too small. [The other notebook](#sec-small-estimate) follows them step by step, for the restart on main.

#27415 makes `delta` five times smaller for a search with restarts. This helps, but the estimates are still too
small. @hernandez2008robust_efficient and @stoll2012krylovschur_approach also combine restarts with full reorthogonalization, but of only
one of $U$ and $V$. Section 6 of the second paper gives the reason that the cost is acceptable: a search with restarts has few vectors.

**What goes wrong.** Take 20 random matrices with 100 rows and columns. Ask for the 5 smallest values, with `maxiter=40`. Each
point is one matrix:

```{code-cell} ipython3
builds = {'#27415': '#27415', 'without\nchange 3': 'restart', 'the branch': 'the branch'}
fig, ax = plt.subplots(figsize=(6.4, 2.6))
spread = np.linspace(-0.25, 0.25, 20)
for row, build in enumerate(builds.values()):
    ax.semilogx(demos[build]['vectors_after_restart'], row + spread, 'o', ms=5,
                color=C_FIXED if build == 'the branch' else C_NOW, mec='white', mew=0.5)
ax.axvline(np.finfo(float).eps, color=MUTED, lw=1, ls='--')
ax.text(np.finfo(float).eps * 1.2, -0.42, 'machine precision', color=INK, fontsize=8)
ax.set(yticks=range(3), yticklabels=builds, ylim=(2.5, -0.6),
       xlabel='largest error in the dot products of the singular vectors')
ax.tick_params(axis='y', length=0)
fig.tight_layout()
plt.show()
```

The errors for #27415 are at most $1.5 \times 10^{-11}$. For most uses, that is accurate. The change is necessary because change 1 keeps more
vectors: without change 3, the errors are up to $2 \times 10^{-8}$.

In a harder case, most results are outside the limit without change 3. The matrix is the Laplacian on a grid of 20 by 20 points, which has
repeated values. Ask for the 6 smallest with `maxiter=200`, from 20 random starts. The limit for an error is $10^{-8}$:

```{code-cell} ipython3
pd.DataFrame({name.replace('\n', ' '): demos[build]['laplacian_copies']
              for name, build in builds.items()}).T.fillna(0).astype(int)
```

:::{admonition} Tests
:class: tip

`test_orthogonal_after_restart` uses ten random matrices. The limit for the dot products is $10^4$ times the machine
precision. Both of its cases fail without this change.
:::

+++

(sec-thick-4)=

### Change 4: a second correction that needs more vectors

[`lanbpro.c`, line 721](https://github.com/scipy/scipy/blob/0d19fc722f1c2c692b525075e9f4a8de7435beac/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L721), for $V$. The line for $U$ has `mumax`:

```diff
-            if ((full_reorth) || (reorth_all) || (eta == 0.0))
+            if ((full_reorth) || (reorth_all) || (eta == 0.0) || (force_reorth && (numax > delta)))
```

**Slowly.** `numax` is the largest estimate for the new column of $V$. A correction starts when it is larger than
`delta`. PROPACK then corrects the *next* vector too, against the same columns. This is the second pass.

@simon1984lanczos_algorithm, section 7, gives the reason for two passes: the loss of orthogonality of a new vector depends on the two vectors
before it. The second pass can use the same columns only if the estimates for the other columns stay small. A short new vector breaks
this. The formula for the estimates divides by its length, so all the estimates can become large in one step.

#27415 has a rule for this case: `reorth_all` corrects a very short vector against all columns. The limit for its length is $\varepsilon / \delta$, relative
to the norm of $A$. That is $1.5 \times 10^{-8}$ for the default `delta`. The rule does not see a vector that is short, but not that short.

The next table follows one search of [the test with four copies](#sec-thick-largest), without change 4. It
has one row for each correction. *Estimate* is `numax` or `mumax`. *Error* is the largest dot product with the
earlier columns, after scaling to length 1:

```{code-cell} ipython3
def corrections(build, first, last):
    """Return the corrections between two steps of one search."""
    rows = pd.DataFrame(trace[build])
    rows = rows[rows['step'].between(first, last)]
    return pd.DataFrame({
        'vector': rows['matrix'] + rows['step'].astype(str),
        'length': rows['length'].map('{:.0e}'.format),
        'estimate': rows['estimate'].map('{:.0e}'.format),
        'pass': np.where(rows['second_pass'], 'second', 'first'),
        'columns': (rows['corrected'].astype(str) + ' of '
                    + rows['earlier'].astype(str)),
        'error before': rows['before'].map('{:.0e}'.format),
        'error after': rows['after'].map('{:.0e}'.format),
    }).set_index('vector')


corrections('second', 10, 25)
```

- At `U10`, the length is $5 \times 10^{-11}$. The rule in #27415 sees it, and the correction uses all 10 columns.
- At `U20`, the length is $3 \times 10^{-5}$. The rule does not see it. The estimate is $3 \times 10^{-4}$, which is far above `delta`, $1.5 \times 10^{-8}$. But this is a second
  pass, so it uses the one column of the first pass. The error stays at $5 \times 10^{-6}$.
- `U21` is short too. Its error is 0.07 before the correction, and $8 \times 10^{-7}$ after it.

With change 4, the second pass uses all the columns if the estimate is still too large:

```{code-cell} ipython3
corrections('full', 10, 25)
```

**What goes wrong.** The singular vectors are not orthogonal, and there is no error message. This is the table for four copies of each
value, with one more build:

```{code-cell} ipython3
repeated_counts({'without change 4': 'second', 'the branch': 'the branch'}).loc[['4']]
```

:::{admonition} Tests
:class: tip

All four cases of `test_largest_repeated` fail without this change.
:::

+++

(sec-thick-5)=

### Change 5: a product that gives no new vector

[`lanbpro.c`, after line 746](https://github.com/scipy/scipy/blob/0d19fc722f1c2c692b525075e9f4a8de7435beac/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L746), for $V$. There is a similar line for $U$:

```diff
             dgetu0(1, m, n, j - 1, 3, &V[j * ldv], &alpha, V, ldv, aprod, ...
+            // The vector is A^T * x, for a random x, so it is in the range of A^T. If V already spans that
+            // range, then use x itself, which has a part in the null space of A. ...
+            if (alpha == 0.0)
+            {
+                dgetu0(1, n, n, j - 1, 3, &V[j * ldv], &alpha, V, ldv, NULL, ...
+            }
```

**Slowly.** If a new vector has a length of almost 0, PROPACK puts a random vector in its place. `dgetu0` makes a random $x$,
multiplies it by $A^\top$, and removes the parts along the columns of $V$. The product is always in the
range of $A^\top$. If $V$ already has all the vectors of that range, nothing is left.

The missing vectors are in the null space of $A$, and their singular values are 0. Change 5 adds a second call. `NULL` in place
of `aprod` means no product: `dgetu0` uses $x$ itself. A random $x$ has a part in the null space:

```{code-cell} ipython3
rng = np.random.default_rng(0)
A = rng.standard_normal((30, 2)) @ rng.standard_normal((2, 20))  # Rank 2.
V = np.linalg.svd(A)[2][:2].T  # The range of the transpose.


def remaining(x):
    """Return the part of x that is left after removing V, relative to x."""
    return np.linalg.norm(x - V @ (V.T @ x)) / np.linalg.norm(x)


product, plain = remaining(A.T @ rng.standard_normal(30)), remaining(rng.standard_normal(20))
print(f'left of A^T x: {product:.0e}, left of x: {plain:.2f}')
assert product < 1e-14 and plain > 0.5
```

@barlow2013reorthogonalization_golubkahanlanczos, section 3.1, also continues from a vector that is not a product. The product is still
the first choice, as in the original code.

**What goes wrong.** There are two cases.

If the rank is very low, the search stops too early, with the message `An invariant subspace of dimension 2 was found`. This
test asks for 5 values of matrices of rank 1, 2 and 4:

```{code-cell} ipython3
outcomes('very_low_rank', {'#27415': '#27415', 'without change 5': 'product',
                           'the branch': 'the branch'})
```

If only the last column of $V$ is missing, the result is wrong with no message. This test asks for the 4 smallest
values of matrices with one singular value of 0. `maxiter` is the number of columns, so $V$ becomes complete:

```{code-cell} ipython3
outcomes('last_column', {'#27415': '#27415', 'without change 5': 'product',
                         'the branch': 'the branch'})
```

:::{admonition} Tests
:class: tip

- `test_k_larger_than_very_low_rank` has matrices of rank 1, 2 and 4, for `SM` and `LM`.
- `test_smallest_zero_complete_subspace` has the second case.
- Two tests of #27415 expect the message about the invariant subspace. The branch changes them to
  expect the right result.
:::

+++

### Smaller changes

- **The error message** gives the limits and some advice, in terms of the options of `svds`:
  `k=1 singular triplets did not converge within kmax=4 iterations and 1000 restarts. In 'svds', try a larger 'maxiter', or
  solver='arpack'.`
- **The documentation of `svds`** says that a larger `maxiter` can be necessary.
- **The docstring of `_svdp`** gives the right shapes of the results, and the new default for `shifts`.

+++

(sec-thick-order)=

## How the changes depend on each other

Changes 1, 2 and 3 belong together. Change 1 makes the search faster. Without change 2, it then misses repeated values. Without change 3, the
vectors are less accurate than those of #27415.

Changes 4 and 5 are independent of the others. Each of them corrects a fault of #27415 that change 1 does not
touch. They can be a separate patch. One build has #27415 with only these two. It gives the same results as the branch in the
demonstrations of changes 4 and 5:

```{code-cell} ipython3
pd.concat([outcomes(demo, {f'{text}: {name}': build for name, build in
                           {'#27415': '#27415', '#27415 with 4 and 5': '4 and 5'}.items()})
           for demo, text in (('very_low_rank', 'very low rank'),
                              ('last_column', 'last column'))])
```

+++

(sec-thick-dropped)=

## The changes that are not necessary

[The earlier patch](on_propack_algorithm.md) has 17 changes for the restart on main. The thick restart makes some of them unnecessary. #27415
has others:

| Change in the earlier patch | On top of #27415 |
| --- | --- |
| [1](#sec-alg-1), [2](#sec-alg-2), [3](#sec-alg-3), [5](#sec-alg-5), [6](#sec-alg-6), [16](#sec-alg-16) | #27415 has them, or does not need them |
| [4](#sec-alg-4): at most $\min(M, N)$ columns | Not included. In a separate build it saved a few products, and changed no result |
| [7](#sec-alg-7): correct the vector after a random one against all columns | Not included. In a separate build it changed no result |
| [8](#sec-alg-8), [9](#sec-alg-9), [14](#sec-alg-14), [15](#sec-alg-15) | Changes 4, 3, 1 and 2 of the branch |
| [10](#sec-alg-10), [11](#sec-alg-11): a vector that no product gives | One change, 5 |
| [12](#sec-alg-12): start again if $B$ is in two parts | Not necessary: the thick restart does not depend on rotations that go through $B$ |
| [13](#sec-alg-13): discard unwanted values that have converged | Not necessary: a thick restart keeps only the values that it selects |
| [17](#sec-alg-17): absolute values in a norm | Not necessary: after a thick restart, all the elements of $B$ are positive or 0 |

The demonstrations of changes 12 and 13 give right results in the branch. The first starts from a few
singular vectors of $\operatorname{diag}(1, \ldots, 40)$:

```{code-cell} ipython3
pd.DataFrame({(build, f'start from {start}'): np.round(values, 8)
              for build in ('#27415', 'the branch')
              for start, values in demos[build]['split_matrix'].items()},
             index=['smallest', 'second', 'third']).T
```

The branch uses the paper's limit for the number of vectors to keep. The earlier patch allowed $k + 1$ vectors, for a very small
subspace. In the branch, that exception gives no gain. These are the totals of the 4000 searches in [](#sec-thick-limits):

```{code-cell} ipython3
def random_totals(build):
    """Return the total counts of the 4000 random searches."""
    return pd.DataFrame(demos[build]['random_searches']).T.sum()


pd.DataFrame({'with the exception': random_totals('k + 1'),
              'the branch': random_totals('the branch')}).T.rename(
                  columns={'error': 'error message'})
```

+++

(sec-thick-compare)=

### Comparison with the earlier patch

An earlier version of the branch did not vary the number of vectors. It lost 11 right results of the earlier patch, #27433. These are
the published matrices again, for `SM`:

```{code-cell} ipython3
outcome_counts('SM', ['#27433', 'without the variation', 'the branch',
                      '#27433, maxiter 200', 'the branch, maxiter 200'])
```

- **The variation corrects this.** The branch loses no right result of #27433. It gives 6 more with the default options, and 4 more
  with `maxiter=200`.
- **For ordinary matrices, the branch uses 9% more products**: 169,398, and 154,784 for #27433. Without the variation it is 47% more.

**The cause is the choice of shifts.** #27433 restarts with shifts, as main does. The usual shifts are the unwanted Ritz values, and these
*exact* shifts are the same as a thick restart [@wu2000thickrestart_lanczos]. But PROPACK has a rule from before the change to C: if a Ritz value
is not clearly separate from the wanted ones, the shift is the *largest* Ritz value in its place. This also varies the restarts.

One more build has #27433 without that rule, so all its shifts are exact. It then behaves as the branch without the variation:

```{code-cell} ipython3
default_table({'#27433': '#27433', '#27433, exact shifts': '#27433, exact shifts',
               'without the variation': 'vary', 'the branch': 'the branch'})
```

The products are the same in the second and third columns, for each $n$. For these matrices, the branch still needs more products than #27433.

+++

## Summary

| | Change | Effect if it is left out | Source | Tests |
| :---: | --- | --- | --- | --- |
| [1](#sec-thick-1) | choose how many vectors to keep | slow, or no convergence, for `SM` | [@wu2000thickrestart_lanczos] | `smallest_restart_size`, `smallest_random` |
| [1](#sec-thick-vary) | vary the number | no convergence in a small subspace | the fault: [@calvetti1994implicitly_restarted; @breuer2016new_filtering]; a similar remedy: [@baker2009simple_strategy] | `smallest_varied_restart_size` |
| [2](#sec-thick-2) | bounds without the gap theorem | misses repeated values | [@baglama2005augmented_implicitly; @stoll2012krylovschur_approach] | `smallest_repeated` |
| [3](#sec-thick-3) | `delta` 0 after a restart | vectors less accurate, or wrong | [@hernandez2008robust_efficient; @stoll2012krylovschur_approach] | `orthogonal_after_restart` |
| [4](#sec-thick-4) | second pass with all columns, if necessary | wrong vectors for repeated values | [@simon1984lanczos_algorithm] | `largest_repeated` |
| [5](#sec-thick-5) | $x$ if a product gives nothing | error for very low rank; wrong vectors for the value 0 | [@barlow2013reorthogonalization_golubkahanlanczos] | `k_larger_than_very_low_rank`, `smallest_zero_complete_subspace` |

The paper for change 4 gives the reason for the second pass. The test for a case where it needs more columns is a choice of
this branch. The variation is also a choice of this branch. Two of its papers describe the fault, but have another remedy. The third is about
another method, and has another rule.

+++

(sec-thick-limits)=

## What the branch does not solve

- **A singular value of exactly 0** can still be missed, with no error message. [](#sec-thick-start) has a possible
  remedy. The next table has 4000 small matrices with random
  shapes, data types, $k$ and `maxiter`. Most of them have repeated values or low rank, by design:

```{code-cell} ipython3
pd.concat({build: pd.DataFrame(demos[build]['random_searches']).T.rename(
               columns={'error': 'error message'})
           for build in ('#27415', 'the branch')}, axis=1)
```

- If the values are distinct and not 0, no result is wrong in either build.
- For `SM` with a wanted value of 0, **the branch has 22 more wrong results than #27415**, and 28 fewer error messages. Each
  build misses the 0 in more than a third of these searches. The branch converges more often, and it can converge to the next
  values.
- **Repeated values** can still be missed. The searches with five copies in [](#sec-thick-largest) are an example, and
  [change 2](#sec-thick-2) says why.
- **A very small subspace** is still a problem for `SM`. With the default `maxiter`, $k = 1$ has 10 columns. The branch
  gives an error message for $k = 1$ in the example of [change 1](#sec-thick-1).
- **The number 16 comes from measurements**, on the matrices of this notebook and some others. Another set of matrices can have a
  different best number.
- **The largest values often need a larger `maxiter`.** That search does not restart. Both builds have 121 error
  messages in the 212 searches with the default options, and 12 with `maxiter=200`.
- **The tests ran on one computer**, a Mac with an ARM processor. SciPy's own checks have not run on the branch.
- **#27415 is not merged.** It can change.

+++

(sec-thick-start)=

### A start from the right

PROPACK starts from a left vector. Each right vector then comes from a product with $A^\top$, so it has no part in the null space of
$A$. The search cannot find the right vector for a value of 0, except from rounding errors or from [change 5](#sec-thick-5).

@stoll2012krylovschur_approach uses the other form of the bidiagonalization. It starts from a *right* vector, and $B$ is
square, with its second diagonal above the first. A random right vector has a part in the null space of $A$, and the later steps keep it. The
paper does not discuss values of 0. @goldenberg2019golubkahan_davidson say that methods that build
their subspace from a right vector and $A^\top A$ "are often able to find real zero singular values".

[A prototype in NumPy](propack_fixes/thick_start.py) compares the two starts. It is not the code of PROPACK. Both searches have a thick restart, full
reorthogonalization, and the rule of change 1 without the variation. They ask for the 3 smallest values, with 30 columns. Each row has 20 random
matrices with 100 singular values:

```{code-cell} ipython3
starts = json.loads((fixes / 'thick_start.json').read_text())
sides = ['from the left', 'from the right']
pd.DataFrame([{'shape': '{rows} x {columns}'.format(**row), 'values of 0': row['zeros'],
               **{f'right, {side}': row[side]['right'] for side in sides},
               **{f'wrong, {side}': row[side]['wrong'] for side in sides}}
              for row in starts]).set_index(['shape', 'values of 0'])
```

- **With one value of 0, the start from the right finds it in all 60 searches.** The start from the left finds it in none.
- **With more than one, the start from the right is not enough.** In exact arithmetic, the method finds one copy of a
  repeated value, and 0 is then a repeated value. Of the 40 searches in the last two rows, 5 are right.

This is a larger change than the five in this notebook. $B$ has another shape, so the restart, the error bounds and the
calculation of the vectors must change. A matrix with more columns than rows always has a null space, so the search must use its
transpose. The branch does not include this.

+++

(sec-thick-check)=

## Check the numbers

The saved results come from builds of SciPy: #27415, the branch, and the branch without each change. The
scripts are [`thick_demos.py`](propack_fixes/thick_demos.py) for the demonstrations,
[`algorithm_collection.py`](propack_fixes/algorithm_collection.py) for the published matrices,
[`algorithm_compare.py`](propack_fixes/algorithm_compare.py) for the ordinary ones,
[`algorithm_low_rank.py`](propack_fixes/algorithm_low_rank.py) for those of low rank, and
[`benchmark.py`](propack_fixes/benchmark.py) for the times. A build with [extra print
statements](propack_fixes/thick_trace.patch) gave the corrections in [change 4](#sec-thick-4). The tests are
in [a separate patch](propack_fixes/thick_tests.patch). This cell checks the text:

```{code-cell} ipython3
:tags: [hide-input]

base, branch = demos['#27415'], demos['the branch']


def tally(build, which):
    """Return the numbers of right, wrong and error results."""
    return outcome_counts(which, [build]).loc[build].tolist()


# The published matrices.
assert collection['matrix'].nunique() == 53
assert (collection.groupby(['build', 'which']).size() == 212).all()
assert tally('main', 'SM') == [40, 170, 2]
assert tally('#27415', 'SM') == [100, 8, 104]
assert tally('the branch', 'SM') == [153, 8, 51]
assert tally('without the variation', 'SM') == [136, 6, 70]
assert tally('#27433', 'SM') == [147, 8, 57]
assert tally('ARPACK', 'SM') == [142, 4, 66]
assert tally('#27415, maxiter 200', 'SM') == [166, 12, 34]
assert tally('the branch, maxiter 200', 'SM') == [196, 2, 14]
assert tally('#27433, maxiter 200', 'SM') == [192, 2, 18]
assert tally('#27415', 'LM') == tally('the branch', 'LM') == [90, 1, 121]
assert (tally('#27415, maxiter 200', 'LM') == tally('the branch, maxiter 200', 'LM')
        == [197, 3, 12])
wide = collection[collection['which'] == 'SM'].pivot(
    index=['matrix', 'k', 'seed'], columns='build', values='result')


def lost(first, second):
    """Return the number of right results of the first build that the second loses."""
    return ((wide[first] == 'right') & (wide[second] != 'right')).sum()


for budget in '', ', maxiter 200':
    for build in '#27415', '#27433':
        assert lost(build + budget, 'the branch' + budget) == 0
assert lost('#27433', 'without the variation') == 11
worse = wide[(wide['#27415'] == 'error') & (wide['the branch'] == 'wrong')]
assert worse.index.get_level_values('matrix').value_counts().to_dict() == {
    'Maragal_3': 2, 'two equal columns': 2}
zeros = collection.groupby('matrix')['zeros'].first()
assert zeros['Maragal_3'] == 247 and zeros['two equal columns'] == 1
wrong = collection[(collection['build'] == 'the branch') & (collection['which'] == 'SM')
                   & (collection['result'] == 'wrong')]
assert (wrong['zeros'] > 0).all() and len(wrong) == 8

# Ordinary matrices, and low rank.
total = {name: frame.sum() for name, frame in results.items()}
assert all(frame['searches'] == 576 for frame in total.values())
assert total['main']['wrong'] == 532
assert total['#27415'][['wrong', 'error', 'products']].tolist() == [0, 17, 764_556]
assert total['the branch'][['wrong', 'error', 'products']].tolist() == [0, 0, 169_398]
earlier = counts(old_compare, 'after', 'SM')['products'].sum()
unvaried = counts(compare, 'vary', 'SM')['products'].sum()
assert earlier == 154_784 and round(169_398 / earlier, 2) == 1.09
assert round(unvaried / earlier, 2) == 1.47
assert results['#27415']['error']['random, 100 x 100'] == 17
assert counts(compare, '#27415', 'LM').equals(counts(compare, 'the branch', 'LM'))
assert low_rank['#27415']['counts'] == low_rank['the branch']['counts']

# The demonstrations.
four = base['repeated_largest']['4']
assert four == {'right': 70, 'wrong value': 1, 'wrong vectors': 16, 'error': 13}
assert branch['repeated_largest']['4']['right'] == 100
assert demos['second']['repeated_largest'] == base['repeated_largest']
assert all(build['repeated_largest']['5']['wrong value'] > 70 for build in (base, branch))
fives = np.array(branch['five_copies'])
missed = np.abs(fives[:, 4] - 1) > 0.1
assert missed.sum() > 10 and (fives[missed, 4] < 0.9).all()
assert base['repeated_example']['dots'] > 1e-5 > 1e-9 > branch['repeated_example']['dots']
assert [row[1] for row in base['smallest_of_1000'].values()] == ['error'] * 4 + ['right'] * 4
assert [row[1] for row in branch['smallest_of_1000'].values()] == ['error'] + ['right'] * 7
assert all(3900 < n < 4300 for n, _ in base['isolated_largest'])
assert all(820 < n < 850 for n, _ in branch['isolated_largest'])
assert demos['refine']['repeated_values'] == {'wrong': 39, 'error': 0}
assert (base['repeated_values'] == demos['keep']['repeated_values']
        == branch['repeated_values'] == {'wrong': 0, 'error': 0})
worst = {name: max(demos[name]['vectors_after_restart'])
         for name in ('#27415', 'restart', 'the branch')}
assert worst['#27415'] < 1.5e-11 and 1e-8 < worst['restart'] < 2.5e-8
assert worst['the branch'] < 3e-14
assert branch['laplacian_copies'] == {'right': 20}
assert base['laplacian_copies']['right'] == 19
assert demos['restart']['laplacian_copies']['right'] == 2
steps = {row['matrix'] + str(row['step']): row for row in trace['second']}
assert steps['U10']['corrected'] == steps['U10']['earlier'] == 10 and steps['U10']['short']
assert steps['U20']['corrected'] == 1 and not steps['U20']['short']
assert steps['U20']['after'] > 4e-6 and steps['U21']['after'] > 8e-7
for build in base, demos['product']:
    assert build['very_low_rank'] == {'searches': 240, 'wrong': 0, 'error': 120}
    assert build['last_column'] == {'searches': 120, 'wrong': 60, 'error': 0}
assert branch['very_low_rank']['error'] == branch['last_column']['wrong'] == 0
alone = demos['4 and 5']
assert all(alone[name] == branch[name]
           for name in ('repeated_largest', 'very_low_rank', 'last_column'))
assert all(np.allclose(found, [1, 2, 3]) for build in (base, branch)
           for found in build['split_matrix'].values())
searches = {name: demos[name]['random_searches'] for name in ('#27415', 'the branch')}
for rows in searches.values():
    assert sum(row['searches'] for row in rows.values()) == 4000
    assert rows['LM, distinct values']['wrong'] == rows['SM, distinct values']['wrong'] == 0
zero = [rows['SM, a wanted value is 0'] for rows in searches.values()]
assert [row['wrong'] for row in zero] == [533, 555]
assert [row['error'] for row in zero] == [168, 140] and 533 / zero[0]['searches'] > 1 / 3

exception, plain_limit = random_totals('k + 1'), random_totals('the branch')
assert exception['wrong'] > plain_limit['wrong']
assert exception['error'] < plain_limit['error']
assert exception[['wrong', 'error']].sum() > plain_limit[['wrong', 'error']].sum()

# The times.
cases = {build: timings[build]['cases'] for build in ('#27415', 'the branch', 'ARPACK')}
assert all(row['right'] for rows in cases.values() for row in rows.values())
gain = {case: row['ms'] / cases['the branch'][case]['ms']
        for case, row in cases['#27415'].items()}
assert 3 < gain['SM, 60 x 60 dense'] < 3.3
assert round(gain['SM, 2000, slow'], 1) == 2.6
assert all(abs(value - 1) < 0.02 for case, value in gain.items()
           if case not in ('SM, 60 x 60 dense', 'SM, 2000, slow'))
slow = [cases[build]['SM, 2000, slow']['products'] for build in ('#27415', 'the branch')]
assert round(slow[0] / slow[1]) == 5 and speedup.min() > 1

# The tests.
failed = {name: sum(row.values()) for name, row in tests.items()}
assert failed == {'#27415': 164, 'the branch': 0, 'keep': 21, 'vary': 10, 'refine': 5, 'restart': 2,
                  'second': 4, 'product': 136}
assert tests['refine'] == {'test_smallest_repeated': 5}

assert tests['vary'] == {'test_smallest_varied_restart_size': 10}

# The variation.
grid = {name: demos[name]['smallest_default'] for name in
        ('#27433', '#27433, exact shifts', 'vary', 'the branch')}
assert grid['#27433, exact shifts'] == grid['vary']
assert [row[1] for row in grid['vary'].values()] == ['right'] + ['error'] * 4
assert all(row[1] == 'right' for row in grid['the branch'].values())
assert all(grid['the branch'][n][0] > grid['#27433'][n][0] for n in grid['vary'])
similar = periods.xs('products', axis=1, level=1).loc[['8', '16', '32']]
assert (similar < 1.1 * similar.loc['16']).all(axis=None)
assert periods['n values', 'errors'].tolist() == [4, 2, 2, 0, 0, 0, 1]

# The two starts.
found = {(row['rows'], row['columns'], row['zeros']):
         [row[side]['right'] for side in sides] for row in starts}
assert all(sum(row[side].values()) == 20 for row in starts for side in sides)
assert found[100, 100, 0] == [20, 20]
assert [pair for (_, _, zeros), pair in found.items() if zeros == 1] == [[0, 20]] * 3
assert found[100, 100, 2] == [0, 0] and found[100, 100, 10] == [0, 5]
print('The numbers in the text are right.')
```
