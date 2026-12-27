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
https://github.com/rmlarsen/propack | The current version of PROPACK, from its author; [](#sec-alg-versions) compares it
:::

:::{changelog}
2026-12-26 | claude-code:claude-opus-5-6 | Give the times for the full patch
2026-12-26 | claude-code:claude-opus-5-6 | Explain and measure the improvements for the largest values of low-rank matrices, and correct the summary of that case
2026-12-26 | claude-code:claude-opus-5-6 | Assess the use of PROPACK before and after the patch, on 53 published matrices; add changes 8, 10, 11 and 13, and give the later changes new numbers
2026-12-26 | claude-code:claude-opus-5-6 | Create workbook
:::

`scipy.sparse.linalg.svds(..., solver='propack')` finds a few singular values of a
matrix with PROPACK. A first patch corrected errors that came with the change from
Fortran to C. This notebook is about [a second patch](propack_fixes/algorithm.patch). It
corrects errors that are older than the C code, and replaces some steps of the method.

*Before* means SciPy with the first patch only. *After* means SciPy with both patches.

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
compare, demos, tests, sources, collection, low_rank = (
    json.loads((fixes / f'algorithm_{name}.json').read_text())
    for name in ('compare', 'demos', 'tests', 'sources', 'collection', 'low_rank'))
```

+++

(sec-alg-usable)=

## Is PROPACK usable?

+++

| Task | Before the patch | After the patch |
| --- | --- | --- |
| The smallest values, `which='SM'` | **No.** Most results are wrong, with no error message | **Yes**, with the two limits below. It is as reliable as ARPACK in the test below, and often uses fewer products |
| The largest values, `which='LM'`, default options | **Poor.** More than half of the searches in the test end with an error message | **The same**, but the results for matrices of [low rank](#sec-alg-lowrank) are now right |
| The largest values, with `maxiter=200` | **Mostly.** If $k$ is larger than the rank of $A$, about 1 in 7 searches gives a wrong result or an error message. For smaller $k$, this is [rare](#sec-alg-lowrank) | **Yes** |

There are two limits after the patch. PROPACK can miss a singular value that is exactly 0, and it can miss
a copy of a repeated value. It gives no error message then.

`maxiter` is the largest number of columns that PROPACK builds. The default is $10k$, for $k$
singular values. This is often too small for `LM`, because that search does not restart.

+++

(sec-alg-collection)=

### The test

The test uses 53 matrices from published sources: the SuiteSparse
collection, a collection of test problems for LAPACK, SciPy's own test data, and examples in papers.
[The script](propack_fixes/algorithm_collection.py) has the list. Many of them are difficult, by design. For each matrix there are four searches for `SM` and four for `LM`:
$k = 1$ and $k = 6$, each with two random seeds. That is 212 searches in each row below.

A result is *right* if all its values, residuals and dot products have an error of less than $10^{-6}$.
It is *wrong* if one of them is larger, and there is no error message. ARPACK is the default solver
of `svds`.

```{code-cell} ipython3
collection = pd.DataFrame(collection)
KINDS = ['right', 'wrong', 'error']
ROWS = ['before', 'after', 'before, maxiter 200', 'after, maxiter 200', 'ARPACK']


def outcome_counts(which, rows=collection):
    """Return the number of results of each kind, for each build."""
    rows = rows[rows['which'] == which]
    found = pd.crosstab(rows['build'], rows['result'])
    return found.reindex(index=[row for row in ROWS if row in found.index],
                         columns=KINDS, fill_value=0)


fig, axes = plt.subplots(2, 1, figsize=(6.6, 4), sharex=True,
                         height_ratios=[4, 5])
for ax, which, title in zip(axes, ('SM', 'LM'), ('smallest', 'largest')):
    found = outcome_counts(which)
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
    ax.set_title(f"The {title} values, which='{which}'", loc='left')
axes[0].legend(['right', 'wrong, no message', 'error message'], ncols=3, frameon=False,
               loc='lower right', bbox_to_anchor=(1, 1.12))
fig.tight_layout()
plt.show()
```

```{code-cell} ipython3
pd.concat({which: outcome_counts(which) for which in ('SM', 'LM')}).rename(
    columns={'error': 'error message'})
```

+++

### The smallest values

- **Before the patch**, 170 of the 212 results are wrong, 2 have an error message, and 40 are right.
- **After it**, 8 are wrong, 57 have an error message, and 147 are right.
- **ARPACK** gives 4 wrong results, 66 errors and 142 right results.
- **With `maxiter=200`**, 192 of the 212 results are right, 18 have an error message, and 2 are wrong.

The 8 wrong results are from three matrices. Each of these has a singular value of 0,
which PROPACK can miss: [](#sec-alg-limits) says why. The 4 wrong results of ARPACK are from one of the same matrices.

PROPACK and ARPACK both give the right result in 129 of the searches. For these searches, the next cell
compares the number of products with $A$ or its transpose:

```{code-cell} ipython3
def product_ratio(which):
    """Return products of ARPACK / products of PROPACK, if both are right."""
    rows = collection[collection['which'] == which]
    wide = rows.pivot(index=['matrix', 'k', 'seed'], columns='build',
                      values=['result', 'products'])
    both = (wide['result'][['after', 'ARPACK']] == 'right').all(axis=1)
    products = wide['products'][both].astype(float)
    return products['ARPACK'] / products['after']


ratio = product_ratio('SM')
print(f'both right: {len(ratio)} searches')
print(f'PROPACK uses fewer products in {(ratio > 1).sum()}')
print(f'median of ARPACK / PROPACK: {ratio.median():.1f}')
```

The number of products is not the time. PROPACK also corrects each new column against all the
others after a restart. [The other notebook](#sec-small-now) measures the time, for eight cases and 120 small matrices. The patch does not make
the search for the largest values slower. For the smallest values, PROPACK after the patch is faster than ARPACK in three of the four
cases, and about 13% slower in the other.

+++

### The largest values

- **The patch changes nothing here with the default options**: 90 of the 212 results are right, 121 have an error message, and 1 is wrong, before and after it.
- **ARPACK** gives 209 right results. It restarts, and PROPACK does not.
- **A larger `maxiter` is the remedy.** With `maxiter=200`, 197 of the 212 results are right, 12 have an error message, and 3 are wrong. This is the same before and after the patch.

The wrong results are from two matrices with largest values that are equal, or almost equal.

These matrices do not show the fault that the patch corrects for `LM`. It needs a matrix of low rank.

+++

(sec-alg-lowrank)=

### The largest values of matrices of low rank

`which='LM'` is the default of `svds`. The patch corrects this search for matrices of low rank.

The next matrix has 60 rows, 50 columns and rank 20. Its singular values are 20, 19, ..., 1. Ask for the four largest, with `maxiter=200`:

```{code-cell} ipython3
def example(name):
    """Return the values of one search, before and after the patch."""
    rows = {'true': low_rank['after']['examples'][name]['true']}
    rows |= {build: low_rank[build]['examples'][name]['values']
             for build in ('before', 'after')}
    return pd.DataFrame(rows).T.round(3)


example('k < rank')
```

**Before the patch, the third value is false.** $A$ has no singular value near 18.587. The value 17 is missing. There is no error
message.

In a second example, the rank is 10, and the search asks for 12 values. The values are right before the patch, but
the singular vectors are not orthogonal:

```{code-cell} ipython3
pd.DataFrame({'largest error in the dot products': {
    build: '{:.1e}'.format(low_rank[build]['examples']['k > rank']['dots'])
    for build in ('before', 'after', 'ARPACK')}})
```

+++

#### Where the fault comes from

PROPACK adds one column to $V$ and one to $U$ in each step. In exact arithmetic, a new column is orthogonal to the earlier ones.
For a matrix of rank 20, there are only 20 such columns in the range of $A^\top$. The new column 21 has a length of 0, and only rounding errors remain.
PROPACK then scales it to length 1, and this makes the errors large too.

The next cell builds the columns for the first matrix. It measures each new column before any
correction against the earlier ones, except the last:

```{code-cell} ipython3
def new_columns(A, count, rng):
    """Return the length of each new column of V, and its largest dot product
    with the earlier columns, after scaling it to length 1."""
    m, n = A.shape
    U, V = np.zeros((m, count + 1)), np.zeros((n, count))
    u = A @ rng.standard_normal(n)
    U[:, 0] = u / np.linalg.norm(u)
    lengths, dots = [], []
    for j in range(count):
        v = A.T @ U[:, j]
        if j:
            v -= V[:, j - 1] * (V[:, j - 1] @ v)
        lengths.append(np.linalg.norm(v))
        dots.append(np.abs(V[:, :j].T @ v).max(initial=0) / lengths[-1])
        for _ in range(2):  # Full correction, twice.
            v -= V[:, :j] @ (V[:, :j].T @ v)
        V[:, j] = v / np.linalg.norm(v)
        u = A @ V[:, j]
        for _ in range(2):
            u -= U[:, :j + 1] @ (U[:, :j + 1].T @ u)
        U[:, j + 1] = u / np.linalg.norm(u)
    return np.array(lengths), np.array(dots)


rank, rng = 20, np.random.default_rng(9)
left, right_vectors = (np.linalg.qr(rng.standard_normal((size, rank)))[0]
                       for size in (60, 50))
low = (left * np.linspace(20, 1, rank)) @ right_vectors.T
lengths, dots = new_columns(low, rank + 1, rng)
lengths = lengths / 20  # Relative to the norm of the matrix.

fig, ax = plt.subplots(figsize=(6.4, 3))
column = np.arange(1, rank + 2)
ax.semilogy(column, lengths, 'o-', ms=4, lw=1, color=C_FIXED)
ax.semilogy(column[1:], dots[1:], 'o-', ms=4, lw=1, color=C_NOW)
ax.text(2, 2e-2, 'length, relative to $A$', color=INK)
ax.text(2, 5e-15, 'largest dot product with the earlier columns', color=INK)
ax.set(xticks=[1, 5, 10, 15, 20, 21], xticklabels=[1, 5, 10, 15, '', 21],
       xlabel='new column of $V$', title='A matrix of rank 20: column 21 is only rounding error')
plt.show()
```

```{code-cell} ipython3
# The text depends on this.
assert dots[:rank].max() < 1e-14 and dots[rank] > 0.1
assert lengths[:rank].min() > 0.1 and lengths[rank] < 1e-14
```

Up to column 20, the dot products are below $10^{-14}$. At column 21, one of them is above 0.1. The loss is complete in one step.

PROPACK must correct such a column against *all* the earlier ones. Before the patch, its second pass used the list of columns
from the first pass. [Change 8](#sec-alg-8) explains this, and corrects it. If the correction leaves a part of an
earlier vector, the subspace has two columns with the same vector in them. The result can then have a false value,
or vectors that are not orthogonal.

+++

#### How often

The next test has 1200 searches for each `maxiter`. The matrices have 60 to 1000 rows, and ranks from 1 to 50. The singular
values are evenly spaced or graded. $k$ is 1, 4, the rank, or the rank plus 2. In the last case, the extra values are 0.
A result has *wrong vectors* if the values are right and the vectors are not.
[A script](propack_fixes/algorithm_low_rank.py) made the counts:

```{code-cell} ipython3
def low_rank_counts(builds):
    """Return the counts for each `maxiter` and size of k."""
    return pd.concat({(f'maxiter {limit}', kind): pd.DataFrame({
        name: low_rank[build]['counts'][limit][kind]
        for name, build in builds.items()}).T.rename(
            columns={'error': 'error message'})
        for limit in ('default', '200') for kind in ('k <= rank', 'k > rank')})


low_rank_counts({'before the patch': 'before', 'after the patch': 'after',
                 'ARPACK': 'ARPACK'})
```

- **After the patch, no result is wrong.** Before it, 39 of the 1200 are wrong with each `maxiter`.
- **If $k$ is larger than the rank, the patch also removes the error messages.** Before it, 48 of 420 searches
  give one with the default `maxiter`, and 24 with 200. After it, none does.
- **If $k$ is not larger than the rank, the default `maxiter` is still too small for some searches.** 107 of 780 end with an error
  message after the patch. With `maxiter=200`, none does.
- **A larger `maxiter` is not a remedy for the wrong results.** It lets the number of columns grow past the rank,
  and the fault is there.
- **ARPACK gives the right result in all the searches.**

+++

#### Which change does it

One build has the old code with *only* [change 8](#sec-alg-8). Another has the full patch *without* change 8:

```{code-cell} ipython3
low_rank_counts({'before the patch': 'before', 'only change 8': 'only 8',
                 'without change 8': 'second pass', 'the full patch': 'after'})
```

- **Change 8 alone removes all the wrong results.** With `maxiter=200`, it removes all the error messages too.
- **[Change 10](#sec-alg-10) removes the other error messages.** With the default `maxiter` and $k$ larger than the rank, 24 searches
  give an error message if it is left out.
- If any other single change is left out, all the counts are the same as for the full patch.

Two more faults affect matrices of low rank. They are in other tests:

- **A very low rank.** For a rank of 1, 2 or 4, PROPACK can stop with the message `An invariant subspace of dimension 2 was found`.
  [Change 11](#sec-alg-11) corrects this.
- **Random shapes, data types and `maxiter`.** In [the random searches](#sec-alg-random) for `LM` where a wanted value
  is 0, 253 of 289 end with an error message before the patch, and 2 are wrong. After it, all are right.

+++

(sec-alg-random)=

### What is still wrong after the patch

The next test has 4000 small matrices, with random shapes, data types, $k$ and `maxiter`. Most of them have
repeated values or low rank, by design. The table counts the results:

```{code-cell} ipython3
pd.concat({name: pd.DataFrame(demos[build]['random_searches']).T.rename(
               columns={'error': 'error message'})
           for name, build in {'before the patch': 'before', 'after the patch': 'after'}.items()},
          axis=1)
```

If the values are distinct and not 0, no result is wrong after the patch. Before it, 208 of 904 are. All the
wrong results that remain have a wanted value of 0, or repeated values.

Many searches here end with an error message, because `maxiter` is random and often too small.

+++

### When to use it

Without the patch, do not use `solver='propack'` with `which='SM'`.

With the patch:

- For the smallest values, PROPACK is a good alternative to ARPACK if a product with $A$ is slow. If it
  raises the error, use a larger `maxiter`.
- For the largest values, set `maxiter` to 200 or more, or use ARPACK.
- If $A$ can have a singular value of 0, or repeated values, do not depend on PROPACK to find all of them.
  [](#sec-alg-limits) says why.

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

### Ordinary matrices

The matrices in [the first test](#sec-alg-collection) are hard on purpose. The next table has small matrices
that are not: 576 searches for the smallest values, and 576 for the largest. They use six kinds of
matrix, four data types, eight random seeds, and $k = 1, 3, 5$, with the default options.
*Products* is the average number of products with $A$ or its transpose in one search.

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

- **The smallest values are not usable before the patch.** 532 of the 576 results are
  wrong, and none has an error message. After the patch, all are right.
- **The search is also slow before the patch.** It uses about 54,000 products for each of
  the four larger kinds of matrix with full rank, because it restarts until it reaches its limit. After
  the patch it uses 220 to 660. ARPACK uses 350 to 2000.
- **The largest values have one fault.** For matrices of rank 3, 12 of 96
  results are wrong before the patch, and none after it.
- **Matrices of rank 3** have 47 singular values of 0. PROPACK finds them after the patch. ARPACK raises an error in 24 of 96 searches.

The error messages for `LM` are the same before and after the patch. [](#sec-alg-limits)
comes back to them.

+++

### Why these changes are correct

There are 17 changes. The evidence is of three kinds:

1. **Changes 1 to 6 are errors in the code.** The code does not do what the method, or the
   code itself, says. For example, a loop stops too early, and a function does not use
   one of its arguments.
2. **Changes 7 to 16 bring the code to published methods.** Each one has a source, which
   the text gives. [](#sec-alg-own) lists what does not come from a source.
3. **Change 17 is a norm that needs absolute values.** The definition of the norm says so.

Each change has a demonstration, except [change 7](#sec-alg-7). A separate build of SciPy has the full
patch *without* that one change. If the demonstration fails there, the patch needs the
change. The same builds ran SciPy's PROPACK tests:

```{code-cell} ipython3
changes = {'shifts': '1: too few shifts', 'transpose': '2: transpose not used',
           'error': '3: no error', 'subspace': '4: subspace too large',
           'last row': '5: last row of B', 'bound': '6: bound for a complete subspace',
           'deflation': '7: after a random vector', 'second pass': '8: second pass',
           'estimate': '9: after a restart', 'last column': '10: last column',
           'fallback': '11: no new vector from a product', 'split': '12: B in two parts',
           'purge': '13: only unwanted values', 'keep k': '14: how many vectors to keep',
           'refine': '15: smaller error bounds', 'limit': '16: what counts as zero',
           'norm': '17: absolute values'}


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

The search for the largest values has the same problem. For matrices of rank 10 and 20,
a patch without [change 8](#sec-alg-8) gives 76 of 640 wrong results.

+++

(sec-alg-own)=

### Choices that have no source

- **The size of "almost 0"** in [change 16](#sec-alg-16). The papers say that it must be
  close to the rounding error, and do not give the constant.
- **When the second pass uses all the columns**, in [change 8](#sec-alg-8). The paper gives the assumption
  behind the second pass. The test for a case where it is not true is a choice of this patch.
- **One more vector than the paper** in [change 14](#sec-alg-14), for a small subspace.
- **The new start** in [change 12](#sec-alg-12). The papers describe the problem. The sum of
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
    extend["Extend U, V and B to d columns (7, 8, 10, 11, 16, 17)"] --> ritz["Ritz values and their error bounds (5, 6, 15)"]
    ritz --> test{"Are all k values accurate?"}
    test -->|yes| done["Calculate the vectors (5)"]
    test -->|"no, after 1000 restarts"| error["Raise an error (3)"]
    test -->|no| split{"Is B in two parts?"}
    split -->|yes| wanted{"Is a wanted value in the first part?"}
    wanted -->|"yes (12)"| new["Start again from one vector"]
    wanted -->|"no (13)"| discard["Discard the first part"]
    split -->|no| keep["Choose how many columns to keep (14)"]
    keep --> shift["Apply the shifts (1, 2)"]
    shift --> full["Correct against all columns from now on (9)"]
    new --> extend
    discard --> extend
    full --> extend
```

The search for the largest values with `svds` does not restart. It makes the subspace
larger until the values are accurate, or $d$ reaches its limit. Changes 5 to 8, 10, 11, 16 and 17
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

(sec-alg-versions)=

### The errors are in PROPACK 2.1

The Fortran lines below come from [the last version that SciPy
used](https://github.com/scipy/PROPACK/tree/8a6b20767d74fe560d616d51e83e35b01bce6861). They are
[the same in the version of 2005](https://github.com/scipy/PROPACK/commit/8cee9afd7634d379359fc454169e3c4d28e95384).
The C code says the same. The one exception is change 4, in SciPy's
Python code.

The author of PROPACK has a newer version, 2.2, in [another
repository](https://github.com/rmlarsen/propack/tree/1323a0c53040e49afbbf18efd7f618c5bc779313). SciPy never used it. It has some of
the same corrections, made independently:

| Change | Version 2.2, `float64` |
| --- | --- |
| [1](#sec-alg-1), too few shifts | corrected: [`do i=1,dim-k`](https://github.com/rmlarsen/propack/blob/1323a0c53040e49afbbf18efd7f618c5bc779313/double/dlansvd_irl.F#L312) |
| [2](#sec-alg-2), transpose | corrected: [`dgemm` gets `transb`](https://github.com/rmlarsen/propack/blob/1323a0c53040e49afbbf18efd7f618c5bc779313/complex16/zgemm_ovwr.F#L40) |
| [3](#sec-alg-3), no error | in part: [`info = -nconv`](https://github.com/rmlarsen/propack/blob/1323a0c53040e49afbbf18efd7f618c5bc779313/double/dlansvd_irl.F#L426) is still 0 if nothing converges |
| [16](#sec-alg-16), what counts as 0 | corrected in the same way: [`anorm*epsn2`](https://github.com/rmlarsen/propack/blob/1323a0c53040e49afbbf18efd7f618c5bc779313/double/dlanbpro.F#L396) |
| [5](#sec-alg-5), [6](#sec-alg-6), [15](#sec-alg-15), [17](#sec-alg-17) | not corrected: the lines for [5](https://github.com/rmlarsen/propack/blob/1323a0c53040e49afbbf18efd7f618c5bc779313/double/dlansvd_irl.F#L222), [6](https://github.com/rmlarsen/propack/blob/1323a0c53040e49afbbf18efd7f618c5bc779313/double/dlansvd_irl.F#L251), [15](https://github.com/rmlarsen/propack/blob/1323a0c53040e49afbbf18efd7f618c5bc779313/double/dlansvd_irl.F#L258) and [17](https://github.com/rmlarsen/propack/blob/1323a0c53040e49afbbf18efd7f618c5bc779313/double/dlanbpro.F#L283) are as in 2.1 |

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
full patch except this change, 44 of 150 results in `float32` are wrong, and 45 more end
with an error message. It is not all of them, because [change 14](#sec-alg-14) keeps more
columns, and then this loop is longer.

:::{admonition} Tests
:class: tip

`test_smallest_after_restart` compares the smallest values with the known ones, for three
shapes and four data types. All 12 cases fail before the patch. Without this change, 46 cases of 9 tests change
their result. Two of them are cases of `test_smallest_exact_zero`, which is an expected failure and then passes.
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

32 cases fail without this change. All of them are complex.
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

**Slowly.** `kmax` is the largest number of columns of $V$. $B$ has one singular value for each of them. But $A$
has only $\min(M, N)$ singular values. The old limit allows one column too many, so $B$ can have an extra value. That
value is 0, and it is not a value of $A$. A search for the smallest values can return it.

**What goes wrong.** Before the patch, the smallest value of the tall matrix is 0 in place of 1. Its transpose,
a wide matrix, gives the right value. With the full patch except this change, it is the opposite: the tall matrix is right, and the
wide matrix gives 0. The largest values are not affected.

:::{admonition} Tests
:class: tip

`test_complete_subspace` asks for 1 to 4 values of tall, square and wide matrices with 4
columns or rows. One of its parameters makes `kmax` larger than the matrix. 20 cases
fail without this change: 8 of this test, and 12 of `test_svdp`, which is older.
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
that need it. This is *partial reorthogonalization* [@larsen1998lanczos_bidiagonalization]. In three
situations, this method selects too few columns.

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
+            if (full_reorth || (eta == 0.0) || deflated || (force_reorth && (numax > delta)))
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

The patch adds a flag, `deflated`. If the last new vector was random, the correction uses all the
columns. Larsen says the same [@larsen1998lanczos_bidiagonalization, p. 64]. The last condition in the new line is
[change 8](#sec-alg-8).

**What goes wrong.** Take matrices of rank 3, and ask for 5 values. The largest error in the
dot products of the singular vectors is 0.32 before the patch. After it, it is $4 \times 10^{-15}$.

The largest values of matrices of rank 3 [in the table](#sec-alg-often) are wrong 12 times before the patch. This
change and [change 8](#sec-alg-8) each correct them: with only one of the two, none is wrong.

**With change 8, this change has no measured effect.** If only this change is left out, all the demonstrations here
give the same counts, except [the 4000 random searches](#sec-alg-random). There, 573 results are wrong with this change, and
579 without it. That is too small a difference to be evidence. The reason to keep this change is the rule that Larsen gives. It does not depend on an estimate.

:::{admonition} Tests
:class: tip

`test_new_vector_orthogonal_to_all` has 20 matrices of rank 3 for each data type. Two of the four
cases fail before the patch. No case fails if only this change is left out.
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

### Change 8: a second pass that needs more columns

**Fortran**: the same line as [change 7](#sec-alg-7).

**The patch**, for $V$. The line for $U$ has `mumax`:

```diff
-            if ((full_reorth) || (eta == 0.0))
+            if (full_reorth || (eta == 0.0) || deflated || (force_reorth && (numax > delta)))
```

**Slowly.** `numax` is the largest estimate for the new column of $V$. A correction starts when
it is larger than `delta`. PROPACK then corrects the *next* column too, against the same columns. This
is the second pass.

The second pass can use the same list only if orthogonality is lost slowly. Then the columns
with large estimates are the same ones, one step later [@simon1984lanczos_algorithm, section 7]. A very small $\alpha$ or
$\beta$ breaks this. The formula for the estimates divides by it, so all the estimates can
become large in one step. This happens when the number of columns reaches the rank of $A$.

After the first pass, the estimates for the corrected columns are small. If an estimate is
too large *again* at the second pass, the old list is not enough. The patch then uses all the
columns.

**What goes wrong.** Take matrices with 40 rows and columns, and rank 10 or 20. Ask for the 4
largest values. PROPACK returns values that $A$ does not have, such as 19.99 as well as 20:

```{code-cell} ipython3
def outcomes(demo, builds):
    """Return the counts of one demonstration, for several builds."""
    return pd.DataFrame({name: demos[build][demo] for name, build in builds.items()}
                        ).T.rename(columns={'error': 'error message'})


outcomes('second_pass', {'before the patch': 'before',
                         'without change 7': 'deflation',
                         'without change 8': 'second pass', 'the patch': 'after'})
```

:::{admonition} Tests
:class: tip

`test_largest_low_rank` has 40 matrices of each rank. 6 cases of three tests fail without this change, and 3 of them are
of this test.
:::

+++

(sec-alg-9)=

### Change 9: the columns after a restart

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
smallest singular vectors. Without this change, 64 matrices have an error above $10^{-10}$ in
the dot products. The largest error is 0.93. With this change, it is $7 \times 10^{-12}$.

:::{admonition} Tests
:class: tip

`test_orthogonal_after_restart` uses ten random matrices with 100 rows and columns, for
`float64` and for `complex128`. The limit for the dot products is $10^5$ times the
machine precision, which is $2.2 \times 10^{-11}$. Both cases fail without this change.
:::

:::{admonition} The cost
:class: note

A correction against all the columns does more work, but it needs no products with $A$. The
other notebook [measures the time](#sec-small-now).
:::

+++

## Vectors that the products cannot give

[](#sec-alg-7) says that PROPACK puts a random vector in place of a column with a length of almost
0. PROPACK makes that vector as a product: $A^\top x$ for $V$, and $A x$ for $U$, with a random $x$. The
next two changes are for the cases where this does not give a usable column.

+++

(sec-alg-10)=

### Change 10: the last column

**Fortran**, [`dlanbpro.F`, line 372](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/double/dlanbpro.F#L372):

```fortran
if (alpha .lt. anorm*epsn .and. j.lt.k) then
```

**The patch**, `lanbpro.c`, lines [725](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L725) and [842](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L842). The first new line has [change 16](#sec-alg-16) too:

```diff
-        if ((alpha < anorm * epsn) && (j < *k - 1))
+        const int last = (j == *k - 1);
+        if (alpha < anorm * epsn2)
...
-        if ((beta < anorm * epsn) && (j < *k - 1))
+        if ((beta < anorm * epsn2) && (j < m - 1))
```

**Slowly.** `j.lt.k` leaves out the last column. PROPACK does not look for a small length
there, because no later column needs it. But the *result* needs it. The singular vectors are
combinations of all the columns.

If the length is only rounding error, the column has no useful direction. PROPACK then scales
it to length 1, so it is not orthogonal to the others. Or its length is 0, and it stays a column
of zeros. The patch puts a random vector there, and makes it orthogonal.

For the last column, this vector is $x$ itself, not a product. No later column depends on
it. For $U$, the limit is now $M$ columns: if there are $M$ already, there is no other vector.

**What goes wrong.** Take 120 matrices with one singular value of 0, and `kmax` $= \min(M, N)$. $V$ or
$U$ is then complete. The search must find the 0. Without this change it often gives a
singular vector that is wrong:

```{code-cell} ipython3
outcomes('last_column', {'before the patch': 'before',
                         'without change 10': 'last column', 'the patch': 'after'})
```

:::{admonition} Tests
:class: tip

- `test_smallest_zero_right_vector` is about the last column of $V$.
- `test_smallest_zero_left_vector` is about the last column of $U$.
- `test_more_values_than_rank_small_kmax` asks for 5 values of matrices of rank 3. The old code
  raised an error, because a small coefficient of the last column did not go away.

36 cases of five tests fail without this change.
:::

:::{dropdown} The same change in the other data types

| Type | Fortran lines | C lines |
| --- | --- | --- |
| `float32` | `slanbpro.F` [373](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/single/slanbpro.F#L373), [504](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/single/slanbpro.F#L504) | `lanbpro.c` [339](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L339), [455](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L455) |
| `complex64` | `clanbpro.F` [389](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex8/clanbpro.F#L389), [525](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex8/clanbpro.F#L525) | `lanbpro.c` [1113](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L1113), [1226](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L1226) |
| `complex128` | `zlanbpro.F` [389](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex16/zlanbpro.F#L389), [526](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex16/zlanbpro.F#L526) | `lanbpro.c` [1498](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L1498), [1611](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L1611) |
:::

+++

(sec-alg-11)=

### Change 11: a product that gives no new vector

**Fortran**, `dlanbpro.F`, lines [379](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/double/dlanbpro.F#L379) and [510](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/double/dlanbpro.F#L510):

```fortran
call dgetu0('t', m, n, j-1, 3, V(1,j), alpha, V, ldv,
call dgetu0('n', m, n, j, 3, U(1,j+1), beta, U, ldu, aprod,
```

**The patch**, `lanbpro.c`, after lines [731](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L731) and [847](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L847). For $V$:

```diff
+            if (!last) { dgetu0(1, m, n, j - 1, 3, &V[j * ldv], &alpha, V, ldv, aprod, ...
+            if (alpha == 0.0) { dgetu0(1, n, n, j - 1, 3, &V[j * ldv], &alpha, V, ldv, NULL, ...
```

**Slowly.** `dgetu0` makes a random $x$, multiplies it by $A^\top$, and removes the parts along the
columns of $V$. The product is always in the range of $A^\top$. If $A$ has rank 2, and $V$ already
has the two vectors of that range, nothing is left. PROPACK tried three times, and then gave up:
`An invariant subspace of dimension 2 was found`.

But the subspace is not complete. The columns that are missing are in the null space of $A$, and
their singular values are 0. The patch adds a second call. `NULL` in place of `aprod` means no
product: `dgetu0` uses $x$ itself. A random $x$ has a part in the null space.

@barlow2013reorthogonalization_golubkahanlanczos, section 3.1, also continues from a vector that is not a
product. The product is still the first choice, as in the original code.

**What goes wrong.** Take 240 searches for 5 values, with matrices of rank 1, 2 and 4:

```{code-cell} ipython3
outcomes('very_low_rank', {'before the patch': 'before',
                           'without change 11': 'fallback', 'the patch': 'after'})
```

:::{admonition} Tests
:class: tip

`test_new_vectors_outside_range` has 72 cases. It starts from a vector in the range of $A$, so that rounding
errors do not hide the problem. All of
them fail without this change.
:::

:::{dropdown} The same change in the other data types

| Type | Fortran lines | C lines |
| --- | --- | --- |
| `float32` | `slanbpro.F` [380](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/single/slanbpro.F#L380), [511](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/single/slanbpro.F#L511) | `lanbpro.c` [345](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L345), [460](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L460) |
| `complex64` | `clanbpro.F` [396](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex8/clanbpro.F#L396), [532](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex8/clanbpro.F#L532) | `lanbpro.c` [1119](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L1119), [1232](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L1232) |
| `complex128` | `zlanbpro.F` [397](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex16/zlanbpro.F#L397), [533](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex16/zlanbpro.F#L533) | `lanbpro.c` [1504](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L1504), [1617](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L1617) |
:::

+++

## Steps of the method

+++

(sec-alg-12)=

### Change 12: a matrix $B$ in two parts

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
2. If there is one, and [change 13](#sec-alg-13) does not apply, `dsum_smallest` adds the vectors that are now the best estimates. The
   search starts again from this one vector, with no other columns.

A restart with ideal shifts also starts from a combination of the wanted vectors
[@morgan1996restarting_arnoldi]. The sum is one such combination.

**What goes wrong.** Take the diagonal matrix with 1, 2, ..., 40, and start from the vectors
for 1 and 2. Ask for the three smallest values. The first block of $B$ soon has the values 1 and 2, and is
complete, so PROPACK adds a random vector. The value 3 is in the second block. Without this change, the
search does not converge in 1000 restarts. With it, the values are 1, 2 and 3.

:::{admonition} Tests
:class: tip

`test_restart_after_new_vector` does this calculation. All four cases with this start fail without
this change.
:::

+++

(sec-alg-13)=

### Change 13: a block with only unwanted values

[Change 12](#sec-alg-12) starts again from one vector, and loses the rest of the subspace. That
is not always necessary.

**The patch**, `lansvd_irl.c`, before the code of change 12. The Fortran code has no such step:

```diff
+            const CBLAS_INT purge = (which != 0) ? 0 : dnum_purge(
+                dim, *neig, &work[ialpha], &work[ibeta], &work[ialpha1], eps * anorm, &work[ip], &work[iq], &work[iwrk]);
+            if (purge > 0)
+            {
+                kold = dim - purge;
+                move_columns(U, sizeof(*U), ldu, purge, kold + 1);
+                move_columns(V, sizeof(*V), ldv, purge, kold);
```

**Slowly.** If an element of the lower diagonal is 0, each block of $B$ belongs to its own columns of
$U$ and $V$:

$$
B = \begin{bmatrix} B_1 & 0 \\ 0 & B_2 \end{bmatrix}
$$

The singular values of $B_1$ are then singular values of $A$. If the search does not want any of
them, it can discard $B_1$ and its columns. $B_2$ and its columns are a complete state of the method,
so the search continues from them. This is *purging* [@lehoucq1996deflation_techniques, section 4].

`dnum_purge` returns the number of columns to discard. It must not discard a wanted
value. The singular values of $B$ are never smaller than the corresponding smallest ones of $A$. So
a block is safe to discard if all its values are larger than the $k$ smallest values of $B$.

| $B_1$ contains | What the patch does |
| --- | --- |
| only unwanted values | discards $B_1$, and keeps $B_2$ (change 13) |
| a wanted value | starts again from one vector (change 12) |

**When does it happen?** One case is a largest value that is far from the others. Its vectors
converge after a few restarts, and separate from the rest. If the search then starts again from one vector, it
loses its progress towards the smallest values. The same thing happens again, and
again.

**What goes wrong.** The matrix is diagonal, with 1, 2, ..., 199 and 1000. Ask for the three
smallest values, from three random starts:

```{code-cell} ipython3
pd.DataFrame({name: [f'{result}, {count:,} products' for count, result
                     in demos[build]['isolated_largest']]
              for name, build in {'before the patch': 'before',
                                  'without change 13': 'purge',
                                  'the patch': 'after'}.items()},
             index=[f'start {i}' for i in (1, 2, 3)]).T
```

:::{admonition} Tests
:class: tip

- `test_smallest_with_isolated_largest` does this calculation. It allows 1000 products.
- `test_restart_after_new_vector` has one start for change 12, and one for this change.

All four cases of the first test fail without this change. The second test passes without it, because
a new start also finds those values.
:::

+++

(sec-alg-14)=

### Change 14: how many columns to keep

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
- `test_smallest_default_shifts` has a case with $d = 6$ and $k = 3$. One case of this
  test is the only one that fails with the limit in the paper.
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

(sec-alg-15)=

### Change 15: error bounds that are too small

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

`test_smallest_repeated` does this calculation for two sizes and four data types. 4 of the 8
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

(sec-alg-16)=

### Change 16: what counts as 0

**Fortran**, [`dlanbpro.F`, line 372](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/double/dlanbpro.F#L372):

```fortran
if (alpha .lt. anorm*epsn .and. j.lt.k) then
```

**The patch**, `lanbpro.c`, lines [725](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L725) and [842](https://github.com/scipy/scipy/blob/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L842):

```diff
-    const double epsn = (double)int_max(m, n) * eps;
...
-        if ((alpha < anorm * epsn) && (j < *k - 1))
+        if (alpha < anorm * epsn2)
```

The condition on `j` is [change 10](#sec-alg-10).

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

(sec-alg-17)=

### Change 17: a norm needs absolute values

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

**What goes wrong.** Take the matrix of [change 13](#sec-alg-13) in `float32`, with three random starts. Without this
change, one of the three searches returns 0, 0 and 0, with no error message. With it, all three return 1, 2 and 3.
[The other notebook](#sec-small-four) has another case, from before the other changes.

:::{admonition} Tests
:class: tip

One case of `test_smallest_with_isolated_largest` fails without this change.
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
| [7](#sec-alg-7) | `deflated` | none seen, because of change 8 | [@larsen1998lanczos_bidiagonalization] | `new_vector_orthogonal_to_all` |
| [8](#sec-alg-8) | second pass with all columns, if necessary | wrong largest values, for low rank | [@simon1984lanczos_algorithm] | `largest_low_rank` |
| [9](#sec-alg-9) | `delta` 0 after a restart | vectors not orthogonal | [@hernandez2008robust_efficient] | `orthogonal_after_restart` |
| [10](#sec-alg-10) | a vector for the last column | wrong vectors for the value 0 | [@barlow2013reorthogonalization_golubkahanlanczos] | `smallest_zero_right_vector`, `smallest_zero_left_vector` |
| [11](#sec-alg-11) | $x$ if a product gives nothing | error for very low rank | [@barlow2013reorthogonalization_golubkahanlanczos] | `new_vectors_outside_range` |
| [12](#sec-alg-12) | new start if $B$ is split | no convergence | [@sorensen1992implicit_application; @lehoucq1996deflation_techniques] | `restart_after_new_vector` |
| [13](#sec-alg-13) | discard a block of unwanted values | slow, and wrong or no result | [@lehoucq1996deflation_techniques] | `smallest_with_isolated_largest` |
| [14](#sec-alg-14) | choose how many to keep | slow, or no convergence | [@wu2000thickrestart_lanczos] | `smallest_restart_size`, `smallest_default_shifts` |
| [15](#sec-alg-15) | bounds without the gap theorem | misses repeated values | [@baglama2005augmented_implicitly] | `smallest_repeated` |
| [16](#sec-alg-16) | limit of $\sqrt{n}\,\varepsilon$ | large residuals for large matrices | [@lehoucq1996deflation_techniques; @larsen1998lanczos_bidiagonalization] | `small_coupling_kept` |
| [17](#sec-alg-17) | absolute values | zeros, with no error | the definition of a norm | `smallest_with_isolated_largest` |

+++

(sec-alg-limits)=

## What the patch does not solve

- **A singular value of exactly 0.** The first right vector is $A^\top u$. It has no part along
  the vectors for 0, and neither have the later ones. The search can miss the 0, and return
  the next values with no error. A search that starts from a random *right* vector does not
  have this problem [@goldenberg2019golubkahan_davidson]. `test_smallest_exact_zero` records it as an expected
  failure.

  The patch solves two cases of this problem. If the subspace becomes complete, [change 10](#sec-alg-10)
  gives a vector for the 0. If the rank is so low that the products give no new vector,
  [change 11](#sec-alg-11) does. Of the matrices in [the collection](#sec-alg-collection), 12 have a singular value that is 0, or below $10^{-13}$ of the largest. With default options, 26 of their
  48 searches are right, 8 are wrong, and 14 have an error message. There are published methods
  that look for the null space separately [@huang2026lsqrbased_algorithm;
  @kressner2026randomized_smallblock]. A test of this type can be a later patch.
- **Repeated values** can still be missed, as [change 15](#sec-alg-15) says.
- **Some searches for the smallest values do not converge.** In the collection, 57 of the 212 searches
  with default options end with the error message. With `maxiter=200`, 18 do.
- **The largest values often need a larger `maxiter`.** 121 of the 212 searches in the collection end with an
  error message, before and after the patch, and 230 of the 576 in [the comparison](#sec-alg-often). A larger default
  is a separate change.
- **Some calls now raise an error** where they gave a result. That result had not converged.

+++

(sec-alg-check)=

## Check the numbers

The saved results come from builds of SciPy: before the patch, after it, and with the full patch
except for one change. Four scripts made them:
[`algorithm_collection.py`](propack_fixes/algorithm_collection.py) for the published matrices,
[`algorithm_compare.py`](propack_fixes/algorithm_compare.py) for the ordinary ones,
[`algorithm_low_rank.py`](propack_fixes/algorithm_low_rank.py) for those of low rank, and
[`algorithm_demos.py`](propack_fixes/algorithm_demos.py) for the demonstrations.
[`algorithm_sources.py`](propack_fixes/algorithm_sources.py) found the lines for the links. The
tests are in [a separate patch](propack_fixes/algorithm_tests.patch). This cell checks the text:

```{code-cell} ipython3
:tags: [hide-input]

before, after = demos['before'], demos['after']


def tally(build, which, rows=collection):
    """Return the numbers of right, wrong and error results."""
    return outcome_counts(which, rows).loc[build].tolist()


# The published matrices.
assert collection['matrix'].nunique() == 53
assert (collection.groupby(['build', 'which']).size() == 212).all()
assert tally('before', 'SM') == [40, 170, 2]
assert tally('after', 'SM') == [147, 8, 57]
assert tally('after, maxiter 200', 'SM') == [192, 2, 18]
assert tally('ARPACK', 'SM') == [142, 4, 66]
assert tally('before', 'LM') == tally('after', 'LM') == [90, 1, 121]
assert tally('ARPACK', 'LM') == [209, 1, 2]
assert (tally('before, maxiter 200', 'LM') == tally('after, maxiter 200', 'LM')
        == [197, 3, 12])
missed = collection[collection['result'] == 'wrong'].groupby(['build', 'which'])
missed = missed['matrix'].agg(set)
assert missed['after', 'SM'] == {'Maragal_2', 'Maragal_3', 'two equal columns'}
assert missed['ARPACK', 'SM'] == {'two equal columns'}
assert (missed['after', 'LM'] | missed['after, maxiter 200', 'LM']
        == {'B_Kimura_429', 'Clement'})
singular = collection[collection['zeros'] > 0]
assert singular['matrix'].nunique() == 12
assert missed['after', 'SM'] < set(singular['matrix'])
assert tally('after', 'SM', singular) == [26, 8, 14]
assert len(ratio) == 129 and (ratio > 1).sum() == 105

# The comparison.
total = {(build, which): counts(build, which).sum()
         for build in compare for which in compare[build]}
assert total['before', 'SM'][['searches', 'wrong', 'error']].tolist() == [576, 532, 0]
assert total['after', 'SM'][['wrong', 'error']].tolist() == [0, 0]
assert total['before', 'LM'][['searches', 'wrong', 'error']].tolist() == [576, 12, 230]
assert total['after', 'LM'][['wrong', 'error']].tolist() == [0, 230]
assert counts('before', 'LM')['wrong']['rank 3, 60 x 50'] == 12
assert (counts('deflation', 'LM')['wrong'] == 0).all()
assert (counts('second pass', 'LM')['wrong'] == 0).all()
assert counts('ARPACK', 'SM')['error']['rank 3, 60 x 50'] == 24
assert (counts('before', 'LM')['error'] == counts('after', 'LM')['error']).all()
for build, low, high in (('before', 53_000, 55_000), ('after', 220, 660),
                         ('ARPACK', 350, 2000)):
    frame = counts(build, 'SM').drop(['random, 12 x 8', 'rank 3, 60 x 50'])
    assert (frame['products'] / frame['searches']).between(low, high).all()

# The demonstrations: before, after, and with one change left out.
def low_rank_kinds(build, limit):
    """Return wrong values, wrong vectors, errors: k <= rank, then k > rank."""
    return [list(row.values())[2:] for row in low_rank[build]['counts'][limit].values()]


full = {'default': [[0, 0, 107], [0, 0, 0]], '200': [[0, 0, 0], [0, 0, 0]]}
for limit in full:
    assert low_rank_kinds('ARPACK', limit) == [[0, 0, 0], [0, 0, 0]]
    for build in low_rank.keys() - {'before', 'only 8', 'ARPACK', 'second pass',
                                    'last column'}:
        assert low_rank_kinds(build, limit) == full[limit]
assert {'after', *changes} < low_rank.keys()
assert low_rank_kinds('before', 'default') == [[2, 0, 108], [1, 36, 48]]
assert low_rank_kinds('before', '200') == [[2, 0, 1], [1, 36, 24]]
assert low_rank_kinds('only 8', 'default') == [[0, 0, 107], [0, 0, 28]]
assert low_rank_kinds('only 8', '200') == [[0, 0, 0], [0, 0, 0]]
assert low_rank_kinds('last column', 'default') == [[0, 0, 107], [0, 0, 24]]
assert low_rank_kinds('last column', '200') == full['200']
samples = low_rank['before']['examples']
assert samples['k < rank']['kind'] == 'wrong value'
assert np.isclose(samples['k < rank']['values'][2], 18.587, atol=1e-3)
assert samples['k > rank']['kind'] == 'wrong vectors'
random_zero = [demos[build]['random_searches']['LM, a wanted value is 0']
               for build in ('before', 'after')]
assert [list(row.values()) for row in random_zero] == [[289, 2, 253], [289, 0, 0]]
wrong = {build: {kind: row['wrong'] for kind, row in
                 demos[build]['random_searches'].items()} for build in demos}
distinct = [f'{which}, distinct values' for which in ('SM', 'LM')]
assert [sum(wrong[build][kind] for kind in distinct)
        for build in ('before', 'after')] == [208, 0]
assert sum(after['random_searches'][kind]['searches'] for kind in distinct) == 904
assert [sum(wrong[build].values()) for build in ('after', 'deflation')] == [573, 579]
assert before['smallest_of_100'] == [0, 0, 0]
assert np.allclose(after['smallest_of_100'], [1, 2, 3])
assert demos['shifts']['single_precision'] == {'wrong': 44, 'error': 45}
assert demos['transpose']['complex_smallest'] == {'wrong': 20, 'error': 0}
assert after['complex_smallest'] == after['single_precision'] == {'wrong': 0, 'error': 0}
assert before['restart_limit'] == demos['error']['restart_limit'] == [0]
assert 'and 1000 restarts' in after['restart_limit']
assert before['tall_smallest'] == [0] and np.allclose(before['wide_smallest'], 1)
assert demos['subspace']['wide_smallest'] == [0]
assert np.allclose(demos['subspace']['tall_smallest'], 1)
assert np.allclose(after['tall_smallest'] + after['wide_smallest'], 1)
assert np.allclose(demos['subspace']['tall_all'], [1, 2, 3])
assert np.allclose(demos['last row']['tall_all'], [0.228, 1.412, 2.9996], atol=5e-4)
assert 'did not converge' in demos['bound']['tall_all']
assert np.allclose(after['tall_all'], [1, 2, 3])
assert round(before['low_rank_vectors'], 2) == 0.32
assert after['low_rank_vectors'] < 4e-15
assert all(demos['deflation'][name] == after[name] for name in after
           if name != 'random_searches')
assert demos['second pass']['second_pass'] == {'searches': 640, 'wrong': 76, 'error': 0}
assert after['second_pass']['wrong'] == after['last_column']['wrong'] == 0
assert demos['last column']['last_column']['wrong'] == 60
assert demos['fallback']['very_low_rank'] == {'searches': 240, 'wrong': 0, 'error': 120}
assert after['very_low_rank'] == {'searches': 240, 'wrong': 0, 'error': 0}
assert demos['estimate']['restarted_vectors']['above 1e-10'] == 64
assert round(demos['estimate']['restarted_vectors']['worst'], 2) == 0.93
assert after['restarted_vectors']['converged'] == 140
assert after['restarted_vectors']['worst'] < 7e-12
assert 'did not converge' in demos['split']['split_matrix']['1, 2']
assert np.allclose(after['split_matrix']['1, 2'], [1, 2, 3])
assert all(result == 'wrong' for _, result in demos['purge']['isolated_largest'])
assert all(result == 'right' and count < 1000
           for count, result in after['isolated_largest'])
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
assert demos['norm']['isolated_largest_single'].count([0, 0, 0]) == 1
assert np.allclose(after['isolated_largest_single'], [1, 2, 3], atol=1e-4)

# The tests that fail if one change is left out.
failures = {build: {name: result['failed'] for name, result in results.items()
                    if result.get('failed')} for build, results in tests.items()}
assert failures['before']['test_smallest_after_restart'] == 12
assert failures['before']['test_new_vector_orthogonal_to_all'] == 2
assert len(failures['shifts']) == 9 and failed('shifts') == 46
assert failures['shifts']['test_smallest_exact_zero'] == 2
assert failed('transpose') == 32
assert {'test_restart_limit_raises', 'test_not_converged_message',
        'test_shifts'} < set(failures['error'])
assert failures['subspace'] == {'test_svdp': 12, 'test_complete_subspace': 8}
assert failures['last row'] == failures['bound'] == {
    'test_thin_hilbert': 4, 'test_complete_subspace': 36}
assert failures['deflation'] == failures['after'] == {}
assert len(failures['second pass']) == 3 and failed('second pass') == 6
assert failures['second pass']['test_largest_low_rank'] == 3
assert failures['estimate']['test_orthogonal_after_restart'] == 2
assert round(1e5 * np.finfo(float).eps, 12) == 2.2e-11
assert len(failures['last column']) == 5 and failed('last column') == 36
assert failures['last column']['test_more_values_than_rank_small_kmax'] == 12
assert failures['fallback']['test_new_vectors_outside_range'] == 72
assert failures['split'] == {'test_restart_after_new_vector': 4}
assert failures['purge'] == {'test_smallest_with_isolated_largest': 4}
assert {'test_smallest_restart_size',
        'test_smallest_default_shifts'} < set(failures['keep k'])
assert failures['paper limit'] == {'test_smallest_default_shifts': 1}
assert failures['refine'] == {'test_smallest_repeated': 4}
assert failures['limit'] == {'test_small_coupling_kept': 8}
assert failures['norm'] == {'test_smallest_with_isolated_largest': 1}

# The Fortran lines are the same in the version of 2005.
assert all(line['in 2005'] for lines in sources['fortran'].values()
           for line in lines.values())
# Version 2.2 has these lines.
assert sources['author']['shifts']['text'] == 'do i=1,dim-k'
assert 'epsn2' in sources['author']['limit']['text']
for name in 'last row, lansvd_irl', 'bound, lansvd_irl', 'norm':
    old = sources['fortran'][name]['d']['text'][0]
    assert sources['author'][name.split(',')[0]]['text'] == old

print('passed with the full patch:',
      sum(result.get('passed', 0) for result in tests['after'].values()))
```

+++

## Limits

- The matrices in [the comparison](#sec-alg-often) have at most 150 rows or columns. Those in [the
  collection](#sec-alg-collection) have at most a few thousand. Larger matrices were not tested here.
- The collection is a choice of difficult matrices. The fraction of right results for ordinary problems can be
  higher.
- The test counts products with $A$. It does not measure time or memory. The [times](#sec-small-now) are for other matrices. `maxiter=200` needs room for 200 columns
  of $U$ and of $V$.
- The demonstrations show that each change, except change 7, is necessary for some matrix. They do not show how
  common such matrices are.
- The Fortran code was compared as source. It was not run.
- The builds were tested on macOS (ARM), with the BLAS from Apple. The full patch also passes
  the tests with OpenBLAS on the same computer. The saved results do not include that run.
- The patch and its line numbers are for [SciPy at commit
  4fa2f48b10](https://github.com/scipy/scipy/commit/4fa2f48b10b4cb0829ad15b472a9e1f1f52fd2d0).
  They can change in review.
