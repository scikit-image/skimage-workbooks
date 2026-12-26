---
title: 'On a crash in `svds` with `solver="propack"`'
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
https://github.com/scipy/scipy/pull/23531 | Rewrites PROPACK from Fortran to C; [](#sec-crash-rewrite) shows that the crash started here
https://github.com/scipy/PROPACK/issues/10 | Lists two earlier out-of-bounds fixes for the Fortran code; neither changes the code in this notebook
https://github.com/scipy/scipy/issues/15108 | Reports a crash in the complex Fortran code, from a mismatch with the BLAS library; a different fault
https://github.com/scipy/scipy/issues/20271 | Reports crashes in the PROPACK tests with OpenBLAS 0.3.26, before the rewrite; a different fault
:::

:::{changelog}
2026-12-24 | claude-code:claude-opus-5-6 | Create workbook
:::

`scipy.sparse.linalg.svds` finds a few singular values of a matrix. With
`solver='propack'`, `which='SM'` and a `maxiter` of 1 or 2, it can crash
Python. This notebook finds the fault, shows that the 2025 rewrite of PROPACK
in C introduced it, and tests a fix.

The same calls have a second problem: they can return wrong singular values
with no error. [](on_propack_smallest.md) covers that problem.

Indices in this notebook start at 0, except where the text says "Fortran".

## Setup

```{code-cell} ipython3
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
```

```{code-cell} ipython3
# The function under test, and the module that calls the compiled code.
import scipy.sparse.linalg._svdp as wrapper
from scipy.sparse.linalg import svds

# Test scripts, shared with the other PROPACK notebook.
from propack_fixes import measure
```

```{code-cell} ipython3
print('SciPy', scipy.__version__, '| NumPy', np.__version__)
```

## The problem

This script asks for the smallest singular value of a 4 by 4 matrix:

```{code-cell} ipython3
print(measure.CRASH_SCRIPT)
```

Run the script five times. Each run is a new process, so that a crash does not
stop this notebook. A negative return code is the number of the signal that
stopped the process:

```{code-cell} ipython3
runs = [measure.run(measure.CRASH_SCRIPT) for _ in range(5)]
[run.returncode for run in runs]
```

```{code-cell} ipython3
# The text below depends on this.
assert any(measure.outcome(run) == 'crash' for run in runs)
```

`maxiter=1` is a legal value. The documentation of `svds` asks for a positive
integer, and calls it the "maximum number of iterations / maximal dimension of
the Krylov subspace". A call that cannot finish in that space must raise
`LinAlgError`, not crash.

## What a restart does

PROPACK uses Lanczos bidiagonalization [@larsen1998lanczos_bidiagonalization]. It builds
two sets of orthogonal vectors, $u_0, u_1, \dots$ and $v_0, v_1, \dots$, one
pair for each step. The number of pairs is the *dimension* of the Krylov
subspace, $d$. `svds` passes `maxiter` to PROPACK as the largest $d$.

If the answer is not accurate enough at dimension $d$, there are two ways to
continue:

- For the largest values (`which='LM'`), `svds` lets $d$ grow to its limit,
  then stops.
- For the smallest values (`which='SM'`), PROPACK *restarts*. It compresses
  the $d$ pairs into $k$ pairs, then extends them to $d$ pairs again.

Each new vector must be orthogonal to the old ones. Rounding errors break
this, so PROPACK keeps an estimate of the error for each old vector, in the
arrays `mu` and `nu`. After it corrects a vector, it resets the estimates.

A list of integers, `iwork`, says which estimates to reset. The list holds
pairs: the first and last index of a range. A last pair marks the end. Its
first index must be larger than any index in use.

(sec-crash-loop)=

## The fault

At a restart with $k_0$ old vectors, the C code writes one range and one end
marker (`lanbpro.c`, function `dlanbpro`):

```c
iwork[iidx] = 0;
iwork[iidx + 1] = k0 - 1;
iwork[iidx + 2] = k0;
iwork[iidx + 3] = k0;
...
dset_mu(k0, &work[imu], &iwork[iidx], epsn2);
```

`dset_mu` reads pairs until it finds a first index larger than its argument
`k`:

```c
while (indices[i] <= k)
{
    if ((i > 1) && (indices[i+1] == 0)) { break; }
    p = indices[i];
    q = indices[i+1];
    for (CBLAS_INT j = p; j <= q; j++) { mu[j] = val; }
    i += 2;
}
```

The marker is $k_0$, and `k` is also $k_0$. The test $k_0 \le k_0$ is true, so
the marker does not end the loop. The loop uses the marker as a range, then
reads two entries that this code did not write. If those entries hold a false
range, the inner loop writes outside the array.

This function copies the C loop. It returns the entries of `mu` that the loop
sets, and the number of list entries that it reads:

```{code-cell} ipython3
def reset_c(k, indices):
    """Copy of `dset_mu` in C; indices start at 0."""
    changed, i, n_read = [], 0, 0
    while True:
        n_read = i + 1
        if indices[i] > k:
            break
        n_read = i + 2
        if i > 1 and indices[i + 1] == 0:
            break
        changed.extend(range(indices[i], indices[i + 1] + 1))
        i += 2
    return changed, n_read
```

Give it the list for $k_0 = 1$, then three entries that stand for old memory.
The first two, 0 and 5, are a false range:

```{code-cell} ipython3
k0 = 1
written = [0, k0 - 1, k0, k0]
old_memory = [0, 5, 10**6]
changed, n_read = reset_c(k0, written + old_memory)
# The text below depends on this.
assert n_read > len(written) and max(changed) == 5
print('entries written:', len(written), '| entries read:', n_read)
print('estimates reset:', changed)
```

Only `mu[0]` belongs to an old vector here. The loop also resets the entry at
the marker, `mu[1]`, and then follows the false range.

(sec-crash-dims)=

## Which calls can fail

`dlanbpro` sets the first $2d + 1$ entries of `iwork` to 0 before it writes
the list. The loop stops at a pair whose second entry is 0. The first pair
after the marker is entries 4 and 5. Entry 5 is in the zeroed part only if
$2d + 1 \ge 6$, so $d \ge 3$ is safe and $d \le 2$ is not.

Test this on the compiled code. The Python wrapper makes the work arrays with
`np.empty`, so their contents are whatever the memory held before. The class
below replaces `np.empty` in the wrapper. It puts a false range in entries 4
and 5, and makes the floating point array 1000 entries too long. The false
range ends in the extra part, so an overrun is visible but does no harm:

```{code-cell} ipython3
class Probe:
    """Stand-in for NumPy in the wrapper, with known work arrays."""

    extra = 1000

    def __getattr__(self, name):
        return getattr(np, name)

    def empty(self, size, dtype=float):
        if size == 1:  # Dummy arguments.
            return np.empty(size, dtype)
        if np.issubdtype(dtype, np.integer):
            self.iwork_size = size
            iwork = np.full(max(size, 8), 10**9, dtype=dtype)
            iwork[4:6] = 0, self.work_size
            return iwork
        self.work_size = size
        self.work = np.zeros(size + self.extra, dtype)
        return self.work


def overrun(d, which, vectors=True):
    """Return the size of `iwork`, and the number of overrun entries."""
    A = np.random.default_rng(0).standard_normal((10, 10))
    wrapper.np = probe = Probe()
    try:
        svds(A, k=1, solver='propack', which=which, maxiter=d, rng=0,
             return_singular_vectors=vectors)
    except np.linalg.LinAlgError:
        pass
    finally:
        wrapper.np = np
    return probe.iwork_size, np.count_nonzero(probe.work[probe.work_size:])
```

```{code-cell} ipython3
overruns = pd.DataFrame(
    {which: {d: overrun(d, which)[1] for d in range(1, 7)}
     for which in ('SM', 'LM')}).rename_axis('maxiter')
# The text below depends on this.
assert (overruns['SM'] > 0).tolist() == [True] * 2 + [False] * 4
assert (overruns['LM'] == 0).all()
overruns
```

The table gives the number of entries written past the end of the array. Only
`which='SM'` with `maxiter` of 1 or 2 overruns. `which='LM'` does not restart.

The size of `iwork` adds a second fault. Without singular vectors, `iwork` has
$2d + 2$ entries. For $d = 1$ that is 4:

```{code-cell} ipython3
size, _ = overrun(1, 'SM', vectors=False)
assert size == 4
print('entries in iwork:', size)
```

The loop reads entry 4 or later in this case, which is past the end of the
array.

### Calls that leave out `maxiter`

The default limit is $\min(10k, M + 1, N + 1)$ for an $M$ by $N$ matrix. This
is 2 if the matrix has one row or one column. Test all the shapes up to 3 by
3, and two longer ones:

```{code-cell} ipython3
def default_overrun(shape):
    """Return the number of overrun entries for a call without `maxiter`."""
    A = np.random.default_rng(0).standard_normal(shape)
    wrapper.np = probe = Probe()
    try:
        svds(A, k=1, solver='propack', which='SM', rng=0)
    finally:
        wrapper.np = np
    return int(np.count_nonzero(probe.work[probe.work_size:]))


shapes = [(m, n) for m in range(1, 4) for n in range(1, 4)] + [(1, 9), (9, 1)]
default_overruns = {shape: default_overrun(shape) for shape in shapes}
assert not any(default_overruns.values())
default_overruns
```

None of these calls overruns. In these tests, the fault needs an explicit `maxiter` of 1 or 2.

(sec-crash-rewrite)=

## The rewrite caused the fault

[SciPy PR 23531](https://github.com/scipy/scipy/pull/23531) replaced the
Fortran PROPACK with C, for SciPy 1.17.0. Fortran arrays start at 1, so each
index had to go down by 1. This is the
[Fortran code](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/double/dlanbpro.F#L240-L249)
at the last version that SciPy used:

```fortran
iwork(iidx) = 1
iwork(iidx+1) = k0
iwork(iidx+2) = k0+1
...
call dset_mu(k0,work(imu),iwork(iidx),epsn2)
```

The loop in the Fortran `dset_mu` is:

```fortran
do while(index(i).le.k .and. index(i).gt.0)
```

Compare the values in the two versions:

| | range | marker | argument `k` | marker is larger than `k` |
| --- | --- | --- | --- | --- |
| Fortran, from 1 | $1 \dots k_0$ | $k_0 + 1$ | $k_0$ | yes |
| C, from 0 | $0 \dots k_0 - 1$ | $k_0$ | $k_0$ | **no** |
| C, corrected | $0 \dots k_0 - 1$ | $k_0$ | $k_0 - 1$ | yes |

The range and the marker went down by 1. The argument did not.

Check with a copy of the Fortran loop:

```{code-cell} ipython3
def reset_fortran(k, indices):
    """Copy of `dset_mu` in Fortran; indices start at 1."""
    changed, i, n_read = [], 1, 0
    while True:
        n_read = i
        if not (0 < indices[i - 1] <= k):
            break
        n_read = i + 1
        changed.extend(range(indices[i - 1], indices[i] + 1))
        i += 2
    return changed, n_read
```

```{code-cell} ipython3
rows = []
for k0 in range(1, 5):
    c_list = [0, k0 - 1, k0, k0]
    fortran_list = [1, k0, k0 + 1]
    changed, n_read = reset_fortran(k0, fortran_list + old_memory)
    # Subtract 1, to compare with the C indices.
    rows.append((k0, 'Fortran', 3, n_read, [j - 1 for j in changed]))
    for name, k in [('C', k0), ('C, corrected', k0 - 1)]:
        changed, n_read = reset_c(k, c_list + old_memory)
        rows.append((k0, name, 4, n_read, changed))
loops = pd.DataFrame(rows, columns=['k0', 'version', 'written', 'read',
                                    'estimates reset'])
# The text below depends on this.
by_version = loops.set_index(['version', 'k0'])
assert (by_version['read'] <= by_version['written'])[
    ['Fortran', 'C, corrected']].all()
assert (by_version['read'] > by_version['written'])['C'].all()
assert (by_version.loc['Fortran', 'estimates reset']
        == by_version.loc['C, corrected', 'estimates reset']).all()
loops.set_index(['k0', 'version'])
```

The Fortran loop reads only the entries that the code wrote. The corrected C
loop does the same, and resets the same estimates as the Fortran loop.

The rewrite converted the other calls of `dset_mu` correctly. They pass `j - 1`
with a marker of `j`, and `j` with a marker of `j + 1`.

The C loop has a test that the Fortran loop does not have: it stops at a pair
whose second entry is 0. That test arrived in the same commit. It is the reason
that $d \ge 3$ is safe.

(sec-crash-fix)=

## The fix

Pass `k0 - 1`. The change is needed in all four versions of the function
(`float32`, `float64`, `complex64` and `complex128`):

```{code-cell} ipython3
patch = Path('propack_fixes/crash.patch').read_text()
print('\n'.join(line for line in patch.splitlines()
                if line.startswith(('+', '-'))))
```

The compiled SciPy in this notebook does not have the patch. The script
[`measure.py`](propack_fixes/measure.py) tested two builds of the SciPy `main`
branch, before and after [the patch](propack_fixes/crash.patch). These are the
[saved results](propack_fixes/results.json) for ten runs of the crash script:

```{code-cell} ipython3
saved = json.loads(Path('propack_fixes/results.json').read_text())
before, after = saved['main'], saved['main + crash.patch']
assert before['crash script'] == {'crash': 10}
assert after['crash script'] == {'no error': 10}
pd.DataFrame({'before': before['crash script'],
              'after': after['crash script']}).fillna(0).astype(int)
```

### What the fix changes

The script also finds singular values of random matrices, for calls that do
not crash. The patch changes none of the counts of right and wrong results:

```{code-cell} ipython3
tables = [name for name in before if name not in ('scipy', 'crash script')]
n_calls = sum(sum(counts.values()) for name in tables
              for counts in before[name].values())
assert all(before[name] == after[name] for name in tables)
print(f'{n_calls} calls in {len(tables)} tables: same counts')
```

SciPy's tests for PROPACK and `svds` give the same result before and after the
patch: 582 pass. That run is not part of this notebook.

"No error" does not mean that the answer is right. After the patch, the crash
script returns 0 for the smallest singular value, which is the subject of
[](on_propack_smallest.md).

## What not to do

**Do not fill `iwork` with zeros and stop there.** The loop then stops at the
test for a zero:

```{code-cell} ipython3
zeros = [0, 0, 0]
changed, n_read = reset_c(1, [0, 0, 1, 1] + zeros)
assert changed == [0, 1] and n_read == 6
print('estimates reset:', changed, '| entries read:', n_read)
```

But the loop still reads 6 entries. For $d = 1$ without singular vectors,
`iwork` has 4. The loop also still resets the entry at the marker.

## Avoid the crash now

Use `maxiter` of 3 or more, or another solver. With PROPACK and `which='SM'`,
also read [](on_propack_smallest.md): most of those calls give a wrong answer.

## Summary

| Question | Answer | Section |
| --- | --- | --- |
| Which calls can crash? | `solver='propack'`, `which='SM'`, `maxiter` of 1 or 2 | [](#sec-crash-dims) |
| What is the fault? | The loop limit equals the end marker, so the loop reads old memory | [](#sec-crash-loop) |
| Did the C rewrite cause it? | Yes, one index was not reduced by 1 | [](#sec-crash-rewrite) |
| Is the same mistake in other places? | Yes, in two, which give wrong results | [](#sec-small-fortran) |
| What is the fix? | `k0 - 1` in eight calls | [](#sec-crash-fix) |

## Limits

- The Fortran result comes from the source code and a copy of its loop. The
  notebook does not run a SciPy older than 1.17.
- The probe tests `float64` only. The other three versions have the same lines
  of code.
- Whether a call crashes depends on old memory. On another computer the script
  can finish with no crash, and the overrun can still occur.
- The patched builds were tested on macOS (ARM) only.
