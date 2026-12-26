---
title: 'On the errors in the C port of PROPACK: a guided reading of the patch'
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
https://github.com/scipy/scipy/pull/23531 | Changes PROPACK from Fortran to C; the history of each change below follows its commits
https://github.com/scipy/scipy/pull/14433 | Adds PROPACK to SciPy, with the test that [change 10](#sec-port-10) corrects
https://github.com/scipy/PROPACK | The Fortran code, as SciPy used it
:::

:::{changelog}
2026-12-24 | claude-code:claude-opus-5-6 | Create workbook
:::

`scipy.sparse.linalg.svds(..., solver='propack')` finds a few singular values of a
matrix with PROPACK. SciPy 1.17.0 replaced the Fortran PROPACK with a C version. The
change introduced errors, and [this patch](propack_fixes/port.patch) corrects them.

This notebook reads the patch one change at a time. [](on_propack_crash.md) and
[](on_propack_smallest.md) show how the errors were found.

+++

## Background

+++

### What PROPACK does

PROPACK uses Lanczos bidiagonalization [@larsen1998lanczos_bidiagonalization]. It builds two sets of
vectors, one step at a time. They are the columns of the matrices $U$ and $V$. After
some steps, the large matrix $A$ is replaced by a small one, $B$, whose singular values
are close to those of $A$.

The method needs each new column to be orthogonal to all the earlier ones. Rounding
errors slowly break this. So PROPACK does three more things:

1. It **estimates** how far each earlier column is from orthogonal. The estimates are
   in the arrays `mu` (for $U$) and `nu` (for $V$).
2. If an estimate is too large, it **corrects** the new column. It subtracts the part of
   the new column that points along the earlier columns.
3. It then **resets** the estimates for the columns that it used.

If a new column has a length of almost 0, there is nothing left to correct. PROPACK
then puts a **random** vector in its place, and corrects that.

+++

### Who calls what

The numbers are the changes in this notebook.

```{mermaid}
flowchart TD
    svds["svds, _svdp (Python)"] --> mod["propack_dlansvd_irl (10)"]
    svds --> lansvd
    mod --> irl["dlansvd_irl: with restarts (9, 11)"]
    irl --> bpro["dlanbpro: Lanczos steps (1, 2, 3, 6, 9)"]
    lansvd["dlansvd: no restarts (9)"] --> bpro
    bpro --> getu0["dgetu0: random vector (8)"]
    bpro --> reorth["dreorth: correct"]
    bpro --> setmu["dset_mu: reset estimates (7)"]
    getu0 --> reorth
    reorth --> mgs["dmgs: column by column (4)"]
    reorth --> cgs["dcgs: block by block (5)"]
```

+++

(sec-port-list)=

### The list of columns

A correction can use some of the earlier columns, and not others. PROPACK writes the
columns as a list of integers, in the array `iwork`. The list has pairs. Each pair is
the first and last column of a *range*. The last pair is an *end marker*: a column
number that is larger than any earlier column.

For example, there are 10 earlier columns, 0 to 9. The correction must use columns 2, 5,
6 and 7. The C list is:

| 2, 2 | 5, 7 | 10, 10 |
| :---: | :---: | :---: |
| a range of one column | a range of three columns | the end marker |

`dmgs`, `dcgs` and `dset_mu` read this list. Each one has a loop that takes one pair at
a time, and must stop at the end marker.

+++

(sec-port-three)=

### Three numbers that Fortran does not separate

Fortran counts columns from 1, and C counts them from 0. For 4 earlier columns:

| | Fortran | C |
| --- | :---: | :---: |
| **How many** earlier columns are there? | 4 | 4 |
| **Which** is the last earlier column? | 4 | **3** |
| What says that there are **none**? | 0 | **−1** |

In Fortran, "how many" and "which is last" are the same number. One variable can do
both jobs. And 0 is not a column, so it can mean "none".

In C these are three different numbers. A translation must decide, for each variable,
which question it answers. Most of the errors in the port come from here.

:::{admonition} Why most of the port is right
:class: tip

In the main loop, both languages write `j - 1` for the last earlier column. `j` is the
new *column*, so it starts at 1 in Fortran and at 0 in C. The same text gives the right
answer in both.

`k0` is different. It is a *number* of columns, so it has the same value in both
languages. The same text is then right in Fortran, and wrong in C.
:::

+++

(sec-port-history)=

### A short history

| Date | Event |
| --- | --- |
| 2005-04-20 | PROPACK 2.1, in Fortran. All the Fortran lines in this notebook are [the same in this version](https://github.com/scipy/PROPACK/commit/8cee9afd7634d379359fc454169e3c4d28e95384). |
| 2021 | [Pull request 14433](https://github.com/scipy/scipy/pull/14433) adds the Fortran PROPACK to SciPy. |
| 2025-06-14 | [The first C draft](https://github.com/scipy/scipy/commit/b306c55a8f1629ecaec66fd0aa954740557737e5): "Translate PROPACK to C". |
| 2025-07-10 | [The interface between Python and C](https://github.com/scipy/scipy/commit/5a3f1a667e0caf5c4dacf4a43ce78562a5731a56). |
| 2025-08-20 | [The complete C code](https://github.com/scipy/scipy/commit/bbe93b3bb66113d97c8af356b83c1115b402cd8e): "Finish segfault-free PROPACK rewrite before debugging". |
| 2025-08-28 | [Corrections to the real code](https://github.com/scipy/scipy/commit/f5c62a8e39645752a0fd6d348efe7f9cbd7fe095): "Add real valued PROPACK code". [The next commit](https://github.com/scipy/scipy/commit/012ce5cf1b7940bd286d01f17df7067f723b078a) does the complex code. |
| 2025-09-29 | [Pull request 23531](https://github.com/scipy/scipy/pull/23531) is merged as [one commit](https://github.com/scipy/scipy/commit/dee4616eff65ff688d1a8c02eafd845a05f79b62). |
| 2026-03-14 | [A change to the integer types](https://github.com/scipy/scipy/commit/bb31d7a33ed481958927540c862600955508b47c), for large matrices. |

The commit of 2025-08-28 is important, because it changed the meaning of two arguments
from *how many* to *which is last*:

| Argument | Before | From 2025-08-28 |
| --- | --- | --- |
| `k` in `dreorth` | [returns at once for `k <= 0`](https://github.com/scipy/scipy/blob/bbe93b3bb66113d97c8af356b83c1115b402cd8e/scipy/sparse/linalg/_propack/PROPACK/src/gs.c#L494): how many | [returns at once for `k < 0`](https://github.com/scipy/scipy/blob/f5c62a8e39645752a0fd6d348efe7f9cbd7fe095/scipy/sparse/linalg/_propack/PROPACK/src/gs.c#L499): which is last |
| `j` in `dgetu0` | [the list ends at `j - 1`](https://github.com/scipy/scipy/blob/bbe93b3bb66113d97c8af356b83c1115b402cd8e/scipy/sparse/linalg/_propack/PROPACK/src/getu0.c#L98): how many | [the list ends at `j`](https://github.com/scipy/scipy/blob/f5c62a8e39645752a0fd6d348efe7f9cbd7fe095/scipy/sparse/linalg/_propack/PROPACK/src/getu0.c#L92): which is last |

This made the calls in the main loop right. But these places still have the old meaning:

- the three calls with `k0` (changes 1, 2 and 3);
- the loop in `dcgs` (change 5);
- the test `j >= 1`, and the calls that pass 0 for "none" (changes 8 and 9).

+++

## One routine for each data type

PROPACK has a copy of each routine for each data type. The first letter of the name
gives the type:

| Letter | NumPy type | Example | Fortran folder |
| :---: | --- | --- | --- |
| `s` | `float32` | `slanbpro` | `single` |
| `d` | `float64` | `dlanbpro` | `double` |
| `c` | `complex64` | `clanbpro` | `complex8` |
| `z` | `complex128` | `zlanbpro` | `complex16` |

The copies have the same steps. `s` and `d` differ only in the type of the numbers. The
complex copies have two more differences.

**The dot product uses the complex conjugate.** This is the center of the correction
loop in two of the copies:

::::{tab-set}
:::{tab-item} float64 (dmgs)
```c
double coef = BLAS_FUNC(ddot)(&n, &V[i * ldv], &ione, vnew, &ione);
double neg_coef = -coef;
BLAS_FUNC(daxpy)(&n, &neg_coef, &V[i * ldv], &ione, vnew, &ione);
```
:::
:::{tab-item} complex64 (cmgs)
```c
PROPACK_CPLXF_TYPE coef = cdotc_(&n, &V[i * ldv], &ione, vnew, &ione);
PROPACK_CPLXF_TYPE neg_coef = PROPACK_cplxf(-crealf(coef), -cimagf(coef));
BLAS_FUNC(caxpy)(&n, &neg_coef, &V[i * ldv], &ione, vnew, &ione);
```
:::
::::

**Some values are always real.** The matrix $B$, the lengths, and the estimates `mu` and
`nu` are real, also for a complex $A$. So `clanbpro` has two work arrays, one real and
one complex. It resets its estimates with the *real* routine, `sset_mu`. There is no
`cset_mu` or `zset_mu`.

None of this changes the column numbers. The list, the loops and the calls are the same
in all four copies, and so are their errors. The patch has 148 added or removed lines:

| | `s` | `d` | `c` | `z` |
| --- | :---: | :---: | :---: | :---: |
| changed lines | 42 | 42 | 32 | 32 |

The complex copies have 10 fewer. `set_mu` has no complex copy (3 lines). Only `smgs` and
`dmgs` had a comment that the patch replaces (7 lines).

**The rest of this notebook reads the `d` lines only.** They contain all the different
changes. Under each change, a closed box has links to the other three copies.

+++

## The changes to the `float64` routines

There are 11, in four groups:

| Group | Changes |
| --- | --- |
| [A number of columns, where the code needs the last column](#sec-port-a) | 1, 2, 3 |
| [Loops that reject correct ranges](#sec-port-b) | 4, 5 |
| [0 used for "none"](#sec-port-c) | 6, 7, 8, 9 |
| [Two sizes](#sec-port-d) | 10, 11 |

In the code below, `-` is a line that the patch removes, `+` is a line that it adds, and
`...` stands for arguments that do not change. Links go to the code before the patch.

+++

(sec-port-a)=

## A number of columns, where the code needs the last column

PROPACK sometimes continues a subspace that it already has. It does this after a
restart, and when it makes the subspace larger. `k0` is the number of columns that it
keeps. The new column is then column `k0` in C, and the last earlier one is `k0 - 1`.

Three calls pass `k0` where the called routine needs the last earlier column.

+++

(sec-port-1)=

### Change 1: reset the estimates

After PROPACK corrects the first new column, it resets the estimate of each earlier
column.

**Fortran**, [`dlanbpro.F`, lines 240 to 249](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/double/dlanbpro.F#L240-L249):

```fortran
iwork(iidx) = 1
iwork(iidx+1) = k0
iwork(iidx+2) = k0+1
...
call dset_mu(k0,work(imu),iwork(iidx),epsn2)
call dset_mu(k0,work(inu),iwork(iidx),epsn2)
```

**The patch**, [`lanbpro.c`, lines 616 and 617](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L616-L617):

```diff
-        dset_mu(k0, &work[imu], &iwork[iidx], epsn2);
-        dset_mu(k0, &work[inu], &iwork[iidx], epsn2);
+        dset_mu(k0 - 1, &work[imu], &iwork[iidx], epsn2);
+        dset_mu(k0 - 1, &work[inu], &iwork[iidx], epsn2);
```

**Slowly.** The first argument is `k`. `dset_mu` continues while the first number of a
pair is not larger than `k`. The end marker must be larger than `k`.

Take `k0 = 4`. In Fortran, the marker is 5 and `k` is 4, so the loop stops. In C, the
marker is 4, because the columns are 0 to 3. But `k` is still 4:

| Pair | Before, `k` is 4 | After, `k` is 3 |
| :---: | --- | --- |
| 0, 3 | 0 ≤ 4: reset columns 0 to 3 | 0 ≤ 3: reset columns 0 to 3 |
| 4, 4 | 4 ≤ 4: **continue** | 4 ≤ 3 is false: stop |
| next | read what comes after the list | |

**What goes wrong.** Usually the next entries are 0, and an extra test in the loop stops
it there. But if the subspace has only 1 or 2 columns, the next entries are old memory.
The code then uses them as column numbers, and writes there. `svds` with `which='SM'` and
`maxiter=1` can stop Python for this reason.

:::{admonition} History
:class: note

- The call is the same in [the first draft](https://github.com/scipy/scipy/blob/b306c55a8f1629ecaec66fd0aa954740557737e5/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L559). It was right
  there, because [the loop in `dset_mu`](https://github.com/scipy/scipy/blob/b306c55a8f1629ecaec66fd0aa954740557737e5/scipy/sparse/linalg/_propack/PROPACK/src/common.c#L524) used `< k`.
- On 2025-08-28 [the loop changed to `<= k`](https://github.com/scipy/scipy/blob/f5c62a8e39645752a0fd6d348efe7f9cbd7fe095/scipy/sparse/linalg/_propack/PROPACK/src/common.c#L579). The calls in
  the main loop pass the last column, and need this. The two calls with `k0` did not
  change with it.
:::

:::{admonition} Tests
:class: tip

`test_restart_small_subspace_in_bounds` restarts with a subspace of 1, 2 and 3 columns.
It replaces the work arrays with longer ones. The integer array starts with false
ranges, as old memory can have. The extra part of each array must not change. Before the
patch, 8 of the 12 cases fail: those with 1 or 2 columns.
:::

:::{dropdown} The same change in the other data types

| Type | Fortran lines | C lines |
| --- | --- | --- |
| `float32` | `slanbpro.F` [249](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/single/slanbpro.F#L249), [250](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/single/slanbpro.F#L250) | `lanbpro.c` [229](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L229), [230](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L230) |
| `complex64` | `clanbpro.F` [258](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex8/clanbpro.F#L258), [259](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex8/clanbpro.F#L259) | `lanbpro.c` [1006](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L1006), [1007](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L1007) |
| `complex128` | `zlanbpro.F` [257](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex16/zlanbpro.F#L257), [258](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex16/zlanbpro.F#L258) | `lanbpro.c` [1390](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L1390), [1391](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L1391) |
:::

+++

(sec-port-2)=

### Change 2: correct the first new column

This call is two lines above change 1, and uses the same list. It does the correction
itself.

**Fortran**, [`dlanbpro.F`, line 245](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/double/dlanbpro.F#L245):

```fortran
call dreorth(m,k0,U,ldu,U(1,k0+1),rnorm,iwork(iidx),kappa,
```

**The patch**, [`lanbpro.c`, line 614](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L614):

```diff
-        dreorth(m, k0, U, ldu, &U[k0 * ldu], rnorm, ...);
+        dreorth(m, k0 - 1, U, ldu, &U[k0 * ldu], rnorm, ...);
```

**Slowly.** `dreorth` gives its second argument to `dmgs` or `dcgs`, which read the list. The
new column is `&U[k0 * ldu]`, which is column `k0`. That is also the number in the end
marker. So if the loop accepts the marker, it corrects the new column *against itself*.

**What goes wrong.** Nothing, before the patch. The loops in `dmgs` and `dcgs` have errors
of their own, and those errors also reject the marker. [Changes 4 and 5](#sec-port-b)
correct the loops, and this call must then be right too.

:::{admonition} History
:class: note

The call is the same in [the first draft](https://github.com/scipy/scipy/blob/b306c55a8f1629ecaec66fd0aa954740557737e5/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L557). There, the
marker was a single number, and [the test `start <= end`](https://github.com/scipy/scipy/blob/b306c55a8f1629ecaec66fd0aa954740557737e5/scipy/sparse/linalg/_propack/PROPACK/src/gs.c#L44)
stopped the loop at the 0 after it. The later loops stop at the marker for
[other reasons](#sec-port-4). So this error never had an effect of its own.
:::

:::{admonition} Tests
:class: tip

`test_new_vector_large_entries` fails if the patch goes in without this change. The next
change describes the test.
:::

:::{dropdown} The same change in the other data types

| Type | Fortran lines | C lines |
| --- | --- | --- |
| `float32` | `slanbpro.F` [246](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/single/slanbpro.F#L246) | `lanbpro.c` [227](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L227) |
| `complex64` | `clanbpro.F` [255](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex8/clanbpro.F#L255) | `lanbpro.c` [1004](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L1004) |
| `complex128` | `zlanbpro.F` [254](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex16/zlanbpro.F#L254) | `lanbpro.c` [1388](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L1388) |
:::

+++

(sec-port-3)=

### Change 3: replace the first new column

If the first new column has a length of 0, `dgetu0` makes a random vector for it. The
fourth argument, `j`, tells `dgetu0` which is the last earlier column.

**Fortran**, [`dlanbpro.F`, line 187](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/double/dlanbpro.F#L187):

```fortran
call dgetu0('n',m, n, k0, 3, U(1,k0+1), rnorm, U,
```

**The patch**, [`lanbpro.c`, line 564](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L564):

```diff
-        dgetu0(0, m, n, k0, 3, &U[k0 * ldu], rnorm, U, ...);
+        dgetu0(0, m, n, k0 - 1, 3, &U[k0 * ldu], rnorm, U, ...);
```

**Slowly.** `dgetu0` makes its own list, for columns 0 to `j`. With `j = k0`, the list
includes column `k0`. That is the random vector itself.

A correction of $x$ against a unit vector $q$ is $x - (q \cdot x)\,q$. With $x$ in the place
of $q$, it is:

$$
x - (x \cdot x)\,x = (1 - \lVert x \rVert^2)\,x
$$

The direction of $x$ does not change. Its length does. A vector of length $1000$ gets a
length of about $10^9$.

**What goes wrong.** The length of the random vector is proportional to the size of $A$.
For matrices of rank 2 with entries near $10^{15}$, the largest singular value is wrong by
a factor of up to $6 \times 10^{13}$. The demonstration uses the private function `_svdp`;
this notebook has no example with `svds`.

:::{admonition} History
:class: note

- The call is the same in [the first draft](https://github.com/scipy/scipy/blob/b306c55a8f1629ecaec66fd0aa954740557737e5/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L508). It was right
  there. The list in `dgetu0` [ended at `j - 1`](https://github.com/scipy/scipy/blob/b306c55a8f1629ecaec66fd0aa954740557737e5/scipy/sparse/linalg/_propack/PROPACK/src/getu0.c#L96), so `j` was *how many*.
- On 2025-08-28 [the list changed to end at `j`](https://github.com/scipy/scipy/blob/f5c62a8e39645752a0fd6d348efe7f9cbd7fe095/scipy/sparse/linalg/_propack/PROPACK/src/getu0.c#L92). The calls in the main loop
  pass [`j - 1`](https://github.com/scipy/scipy/blob/f5c62a8e39645752a0fd6d348efe7f9cbd7fe095/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L758) and [`j`](https://github.com/scipy/scipy/blob/f5c62a8e39645752a0fd6d348efe7f9cbd7fe095/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L866), and need this. The call
  with `k0` did not change with it.
:::

:::{admonition} Tests
:class: tip

`test_new_vector_large_entries` uses 12 matrices of rank 2 with very large entries, and
asks for 3 singular values. A subspace for a matrix of rank 2 is soon complete, so
PROPACK must make a random vector after a restart. The test compares the values with
NumPy, and checks that the vectors are orthogonal. It fails for all four data types
without this change.
:::

:::{dropdown} The same change in the other data types

| Type | Fortran lines | C lines |
| --- | --- | --- |
| `float32` | `slanbpro.F` [188](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/single/slanbpro.F#L188) | `lanbpro.c` [177](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L177) |
| `complex64` | `clanbpro.F` [193](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex8/clanbpro.F#L193) | `lanbpro.c` [953](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L953) |
| `complex128` | `zlanbpro.F` [192](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex16/zlanbpro.F#L192) | `lanbpro.c` [1337](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L1337) |
:::

+++

(sec-port-b)=

## Loops that reject correct ranges

`dreorth` calls `dmgs` by default, and `dcgs` if the option `cgs` is on. They do the same
correction in a different order. Both read [the list](#sec-port-list), and both have
`k` as the last earlier column.

+++

(sec-port-4)=

### Change 4: the loop in `dmgs`

**Fortran**, [`dmgs.risc.F`, line 55](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/double/dmgs.risc.F#L55):

```fortran
do while(p.le.k .and.p .gt.0 .and. p.le.q)
```

**The patch**, [`gs.c`, lines 49 to 54](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/gs.c#L49-L54):

```diff
-    /**
-     * PROPACK encodes sentinels in 1-index specific way.
-     * Therefore, we have to guard for a few edge cases of 0-indexing.
-     * TODO: Fix this by rewriting the indexing logic.
-     */
-    while ((start <= k) && ((start < end) || ((start == 0) && (end == 0) && (idx == 0)))) {
+    // `k` is the index of the last column. A block that starts after `k`, or at a
+    // negative index, marks the end of the list.
+    while ((start >= 0) && (start <= k) && (start <= end)) {
```

**Slowly.** Read the Fortran condition as three questions about the range `p` to `q`:

| Fortran | Question | The C line that the patch adds |
| --- | --- | --- |
| `p.le.k` | Is it before the end marker? | `start <= k` |
| `p.gt.0` | Is it a column? | `start >= 0` |
| `p.le.q` | Does it have at least one column? | `start <= end` |

The line that the patch removes asks `start < end`: does it have at least *two* columns?
It makes one exception, for column 0 at the start of the list. Use it on the list from
the background section, with `k = 9`:

| Pair | Before | After |
| :---: | --- | --- |
| 2, 2 | 2 < 2 is false: **stop** | correct against 2 |
| 5, 7 | | correct against 5, 6, 7 |
| 10, 10 | | 10 ≤ 9 is false: stop |

One range of a single column ends the loop. The later ranges are lost too.

**What goes wrong.** `dset_mu` resets the estimates for the *complete* list. So PROPACK
continues as if the correction was done, and the columns slowly lose orthogonality. This
affects `svds` with its default options, for [some matrices](#sec-small-ranges). In a
demonstration with many single columns, the largest error in the dot products of the
singular vectors is 2.4. After the patch it is $10^{-9}$.

:::{admonition} History
:class: note

- [The first draft](https://github.com/scipy/scipy/blob/b306c55a8f1629ecaec66fd0aa954740557737e5/scipy/sparse/linalg/_propack/PROPACK/src/gs.c#L44) had the correct condition, with the
  parts in a different order.
- On 2025-08-20 [`start <= k` became `start < k`](https://github.com/scipy/scipy/blob/bbe93b3bb66113d97c8af356b83c1115b402cd8e/scipy/sparse/linalg/_propack/PROPACK/src/gs.c#L80).
- On 2025-08-28 [the condition got its present form, with the comment](https://github.com/scipy/scipy/blob/f5c62a8e39645752a0fd6d348efe7f9cbd7fe095/scipy/sparse/linalg/_propack/PROPACK/src/gs.c#L90).
  This form also stops at an unset list, and at the marker from change 2. It hides those
  two errors.

The comment says "TODO: Fix this by rewriting the indexing logic". The patch does that.
:::

:::{admonition} Tests
:class: tip

`test_reorthogonalize_single_columns` makes ranges of a single column common. PROPACK
starts a range where an estimate is above the limit `delta`, and extends it while the
estimates are above `eta`. The test sets `eta` to 0.99 of `delta`, so most ranges stay
short. It checks the singular values and the orthogonality for six matrices. Without this
change, it fails for all four data types.
:::

:::{dropdown} The same change in the other data types

| Type | Fortran lines | C lines |
| --- | --- | --- |
| `float32` | `smgs.risc.F` [55](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/single/smgs.risc.F#L55) | `gs.c` [15](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/gs.c#L15), [16](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/gs.c#L16), [17](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/gs.c#L17), [18](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/gs.c#L18), [19](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/gs.c#L19), [20](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/gs.c#L20) |
| `complex64` | `cmgs.risc.F` [55](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex8/cmgs.risc.F#L55) | `gs.c` [83](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/gs.c#L83) |
| `complex128` | `zmgs.risc.F` [55](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex16/zmgs.risc.F#L55) | `gs.c` [112](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/gs.c#L112) |
:::

+++

(sec-port-5)=

### Change 5: the loop in `dcgs`

**Fortran**, [`dreorth.F`, line 159](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/double/dreorth.F#L159):

```fortran
do while(index(i).le.k .and. index(i).gt.0)
```

**The patch**, [`gs.c`, line 175](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/gs.c#L175):

```diff
-    while (start < k && start >= 0 && start <= end) {
+    while ((start >= 0) && (start <= k) && (start <= end)) {
```

**Slowly.** Only one character is wrong: `<` in place of `<=`. `start < k` is right if `k`
is *how many*. Here `k` is *which is last*. The loop rejects a range that starts at the
last earlier column.

The clearest case is the second step. There is one earlier column, column 0, so `k` is
0. The list is 0, 0 and then the marker 1, 1. The test 0 < 0 is false, and there is no
correction at all.

**What goes wrong.** In a demonstration where only that correction matters, the error in
the dot products is $3 \times 10^{-8}$. After the patch it is $10^{-15}$. `svds` does not
have the option `cgs`, so only calls to `_svdp` are affected.

:::{admonition} History
:class: note

- [The first draft](https://github.com/scipy/scipy/blob/b306c55a8f1629ecaec66fd0aa954740557737e5/scipy/sparse/linalg/_propack/PROPACK/src/gs.c#L165) had `start <= k`.
- On 2025-08-20 [it became `start < k`](https://github.com/scipy/scipy/blob/bbe93b3bb66113d97c8af356b83c1115b402cd8e/scipy/sparse/linalg/_propack/PROPACK/src/gs.c#L277), as in `dmgs`. At that time
  `dreorth` still used `k` as *how many*.
- On 2025-08-28 [the meaning of `k` changed](#sec-port-history), and the loop in `dmgs` changed with it.
  [This loop did not](https://github.com/scipy/scipy/blob/f5c62a8e39645752a0fd6d348efe7f9cbd7fe095/scipy/sparse/linalg/_propack/PROPACK/src/gs.c#L287).
:::

:::{admonition} Tests
:class: tip

`test_reorthogonalize_against_first_column` starts almost exactly from a singular vector.
The second column is then mostly rounding error, and needs the correction against column
0. The test asks for all the corrections (`delta=0`), and turns off another safety step
(`elr=False`). It runs with `cgs` on and off. The four cases with `cgs` on fail without
this change.
:::

:::{dropdown} The same change in the other data types

| Type | Fortran lines | C lines |
| --- | --- | --- |
| `float32` | `sreorth.F` [159](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/single/sreorth.F#L159) | `gs.c` [144](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/gs.c#L144) |
| `complex64` | `creorth.F` [154](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex8/creorth.F#L154) | `gs.c` [206](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/gs.c#L206) |
| `complex128` | `zreorth.F` [154](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex16/zreorth.F#L154) | `gs.c` [237](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/gs.c#L237) |
:::

+++

(sec-port-c)=

## 0 used for "none"

In Fortran, column 0 does not exist. So 0 in a list means "stop", and 0 as the last
column means "no earlier columns". In C, 0 is the first column. The patch uses $-1$.

+++

(sec-port-6)=

### Change 6: the empty list

**Fortran**, [`dlanbpro.F`, line 201](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/double/dlanbpro.F#L201):

```fortran
call pizero(2*k+1,iwork,1)
```

**The patch**, [`lanbpro.c`, line 575](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L575):

```diff
-    for (i = 0; i < 2 * (*k) + 1; i++) { iwork[i] = 0; }
+    // -1 marks the end of a list of blocks; 0 is a valid column.
+    for (i = 0; i < 2 * (*k) + 1; i++) { iwork[i] = -1; }
```

**Slowly.** `pizero` fills the list with 0. In Fortran, this makes an empty list, because each
loop stops at a 0. The C code also writes 0. But in C this is a list of ranges, each with
column 0 alone:

| | The list | How a loop with a correct condition reads it |
| --- | :---: | --- |
| Fortran | 0, 0, 0, 0, … | stop |
| C, before | 0, 0, 0, 0, … | column 0, column 0, column 0, … and past the end |
| C, after | −1, −1, −1, −1, … | stop |

PROPACK can read the list before it writes one. This occurs if it replaces a column at the
first step. It must then correct the next column, and it uses the list from the last
correction. There was none.

**What goes wrong.** Before the patch, the loop in `dmgs` stops after the first pair, because of
its special case for `idx == 0`. With the correct loop, it does not stop. So changes 4
and 6 must go together.

:::{admonition} History
:class: note

The line is the same in [the first draft](https://github.com/scipy/scipy/blob/b306c55a8f1629ecaec66fd0aa954740557737e5/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L519). The draft also had the
correct loop in `dmgs`, so it had this problem: the loop does not stop. The
special case in `dmgs` and an extra test in `dset_mu` came later, on
[2025-08-28](https://github.com/scipy/scipy/commit/f5c62a8e39645752a0fd6d348efe7f9cbd7fe095). They stop the loops, and the list kept its zeros.
:::

:::{admonition} Tests
:class: tip

- `test_start_from_singular_vector` starts from an exact singular vector, so PROPACK
  replaces the second column at once. The largest singular value must be 30. Before the
  patch, `float64` gives $7 \times 10^{10}$. Changes 8 and 9 are also enough to correct that
  value. If the patch goes in without change 6, the test stops Python.
- `test_unset_ranges_in_bounds` does the same calculation, and checks the memory after the
  work arrays. All 12 cases fail without change 6.
:::

:::{dropdown} The same change in the other data types

| Type | Fortran lines | C lines |
| --- | --- | --- |
| `float32` | `slanbpro.F` [202](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/single/slanbpro.F#L202) | `lanbpro.c` [188](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L188) |
| `complex64` | `clanbpro.F` [207](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex8/clanbpro.F#L207) | `lanbpro.c` [964](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L964) |
| `complex128` | `zlanbpro.F` [206](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex16/zlanbpro.F#L206) | `lanbpro.c` [1348](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L1348) |
:::

+++

(sec-port-7)=

### Change 7: the loop in `dset_mu`

**Fortran**, [`dlanbpro.F`, line 569](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/double/dlanbpro.F#L569):

```fortran
do while(index(i).le.k .and. index(i).gt.0)
```

**The patch**, [`common.c`, lines 580 to 582](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/common.c#L580-L582):

```diff
-    while (indices[i] <= k)
+    while ((indices[i] >= 0) && (indices[i] <= k))
     {
-        if ((i > 1) && (indices[i+1] == 0)) { break; }
```

**Slowly.** The Fortran loop stops for two reasons: the end marker, or a number that is
not a column. The C loop has only the first reason. In place of the second, it stops at a
pair that ends in 0, but not at the first pair (`i > 1`).

That extra test looks for the zeros after the list. After change 6 there are no zeros
there, but $-1$. So the patch removes the extra test, and asks the Fortran question
again: is this a column?

**What goes wrong.** This line does little harm before the patch. It is necessary for change
6. Without it, $-1 \le k$ is true, and the loop accepts $-1$ as a column. In a demonstration,
the code then writes 130 numbers after the end of the work array.

:::{admonition} History
:class: note

- [The first draft](https://github.com/scipy/scipy/blob/b306c55a8f1629ecaec66fd0aa954740557737e5/scipy/sparse/linalg/_propack/PROPACK/src/common.c#L524) used `indices[i] > 0`, as Fortran does. In C
  this rejects column 0, so a range that starts at 0 was never reset.
- On 2025-08-28 [the test for a column was removed](https://github.com/scipy/scipy/blob/f5c62a8e39645752a0fd6d348efe7f9cbd7fe095/scipy/sparse/linalg/_propack/PROPACK/src/common.c#L579), and
  [the extra test](https://github.com/scipy/scipy/blob/f5c62a8e39645752a0fd6d348efe7f9cbd7fe095/scipy/sparse/linalg/_propack/PROPACK/src/common.c#L581) was added.
:::

:::{admonition} Tests
:class: tip

`test_unset_ranges_in_bounds` covers this change. All 12 cases fail if the patch goes in
without it. The test passes on the code *before* the patch, because the old loop and the
zeros are safe together. It prevents a patch that has only one of the two.
:::

:::{dropdown} The same change in the other data types

The complex routines use the real copies of `set_mu`.

| Type | Fortran lines | C lines |
| --- | --- | --- |
| `float32` | `slanbpro.F` [570](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/single/slanbpro.F#L570) | `common.c` [286](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/common.c#L286), [288](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/common.c#L288) |
:::

+++

(sec-port-8)=

### Change 8: the test in `dgetu0`

`dgetu0` makes a random vector, then corrects it against the earlier columns, if there are
any.

**Fortran**, [`dgetu0.F`, line 77](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/double/dgetu0.F#L77):

```fortran
if (j.ge.1) then
```

**The patch**, [`getu0.c`, lines 88 and 89](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/getu0.c#L88-L89):

```diff
-        // Orthogonalize against existing vectors if j >= 1
-        if (j >= 1) {
+        // Orthogonalize against existing vectors 0..j; j is -1 if there are none
+        if (j >= 0) {
```

**Slowly.** `j` is the last earlier column. The Fortran test asks: is there at least one? The
first column in Fortran is 1, so the test is `j >= 1`. The first column in C is 0:

| `j` in C | Earlier columns | Before | After |
| :---: | :---: | --- | --- |
| −1 | none | no correction | no correction |
| 0 | column 0 | **no correction** | correct |
| 1 | columns 0 and 1 | correct | correct |

**What goes wrong.** A random vector for the second column is not orthogonal to the first.
This affects `svds` with its default options, if the rank of $A$ is 1 and $k$ is 2. The
second singular value must be 0. In a demonstration, it is 0.61 times the first.

:::{admonition} History
:class: note

- The test is the same in [the first draft](https://github.com/scipy/scipy/blob/b306c55a8f1629ecaec66fd0aa954740557737e5/scipy/sparse/linalg/_propack/PROPACK/src/getu0.c#L93). It was right there, because `j`
  was *how many*: the list [ended at `j - 1`](https://github.com/scipy/scipy/blob/b306c55a8f1629ecaec66fd0aa954740557737e5/scipy/sparse/linalg/_propack/PROPACK/src/getu0.c#L96).
- On 2025-08-28 [the list changed to end at `j`](https://github.com/scipy/scipy/blob/f5c62a8e39645752a0fd6d348efe7f9cbd7fe095/scipy/sparse/linalg/_propack/PROPACK/src/getu0.c#L92), three lines below the test.
  [The test](https://github.com/scipy/scipy/blob/f5c62a8e39645752a0fd6d348efe7f9cbd7fe095/scipy/sparse/linalg/_propack/PROPACK/src/getu0.c#L89) did not change.
:::

:::{admonition} Tests
:class: tip

`test_k_larger_than_rank` asks for two singular values of a matrix of rank 1. It uses three
shapes, with and without restarts. The second value must be 0, and the vectors must be
orthogonal. All 24 cases fail without this change.
:::

:::{dropdown} The same change in the other data types

| Type | Fortran lines | C lines |
| --- | --- | --- |
| `float32` | `sgetu0.F` [77](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/single/sgetu0.F#L77) | `getu0.c` [36](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/getu0.c#L36), [37](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/getu0.c#L37) |
| `complex64` | `cgetu0.F` [77](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex8/cgetu0.F#L77) | `getu0.c` [143](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/getu0.c#L143), [144](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/getu0.c#L144) |
| `complex128` | `zgetu0.F` [77](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex16/zgetu0.F#L77) | `getu0.c` [198](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/getu0.c#L198), [199](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/getu0.c#L199) |
:::

+++

(sec-port-9)=

### Change 9: calls with no earlier columns

Four calls to `dgetu0` have no earlier columns. Two estimate the size of $A$ from a random
vector. Two make the first column.

**Fortran**, `dlanbpro.F`, lines [218](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/double/dlanbpro.F#L218) and [221](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/double/dlanbpro.F#L221);
[`dlansvd.F`, line 167](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/double/dlansvd.F#L167);
[`dlansvd_irl.F`, line 195](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/double/dlansvd_irl.F#L195):

```fortran
call dgetu0('n',m,n,0,1,work(is),s,U,ldu,aprod,dparm,iparm,
call dgetu0('t',m,n,0,1,work(is),s,V,ldv,aprod,dparm,iparm,
call dgetu0('n',m,n,0,1,U,rnorm,U,ldu,aprod,
```

**The patch**, `lanbpro.c`, lines [588](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L588) and [590](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L590):

```diff
-            dgetu0(0, m, n, 0, 1, &work[is], &s, U, ...);
+            dgetu0(0, m, n, -1, 1, &work[is], &s, U, ...);
-            dgetu0(1, m, n, 0, 1, &work[is], &s, V, ...);
+            dgetu0(1, m, n, -1, 1, &work[is], &s, V, ...);
```

and [`lansvd.c`, line 201](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/lansvd.c#L201), and
[`lansvd_irl.c`, line 299](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/lansvd_irl.c#L299), with the same change in each:

```diff
-        dgetu0(0, m, n, 0, 1, &U[0], &rnorm, U, ...);
+        dgetu0(0, m, n, -1, 1, &U[0], &rnorm, U, ...);
```

**Slowly.** The fourth argument is `j` again. In Fortran, 0 means "none". After change 8, 0
means "column 0" in C, and "none" is $-1$. The main loop already does this: at the first
step, [it passes `j - 1`](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L729), which is $-1$.

**What goes wrong.** Nothing, before the patch: `0 >= 1` is false, so there is no correction.
With change 8 alone, there is an unnecessary correction. It does not change the results:

- The two calls in `lanbpro.c` use only the estimate, which `dgetu0` calculates before the
  correction.
- The other two correct column 0 against itself. As in [change 3](#sec-port-3), this
  changes the length, but not the direction.

The patch uses $-1$ so that the call says what it means.

:::{admonition} History
:class: note

The four calls are the same in the first draft:
[`lanbpro.c`](https://github.com/scipy/scipy/blob/b306c55a8f1629ecaec66fd0aa954740557737e5/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L532), [`lansvd.c`](https://github.com/scipy/scipy/blob/b306c55a8f1629ecaec66fd0aa954740557737e5/scipy/sparse/linalg/_propack/PROPACK/src/lansvd.c#L201),
[`lansvd_irl.c`](https://github.com/scipy/scipy/blob/b306c55a8f1629ecaec66fd0aa954740557737e5/scipy/sparse/linalg/_propack/PROPACK/src/lansvd_irl.c#L297). They were right there, because 0 earlier columns is
"none" if `j` is *how many*. The meaning of `j` changed on 2025-08-28, as in
[change 8](#sec-port-8).
:::

:::{admonition} Tests
:class: tip

No test fails without this change, because the results are the same with and without it.
:::

:::{dropdown} The same change in the other data types

| Type | Fortran lines | C lines |
| --- | --- | --- |
| `float32` | `slanbpro.F` [219](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/single/slanbpro.F#L219), [222](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/single/slanbpro.F#L222); `slansvd.F` [168](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/single/slansvd.F#L168); `slansvd_irl.F` [195](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/single/slansvd_irl.F#L195) | `lanbpro.c` [201](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L201), [203](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L203); `lansvd.c` [58](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/lansvd.c#L58); `lansvd_irl.c` [63](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/lansvd_irl.c#L63) |
| `complex64` | `clanbpro.F` [225](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex8/clanbpro.F#L225), [228](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex8/clanbpro.F#L228); `clansvd.F` [176](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex8/clansvd.F#L176); `clansvd_irl.F` [198](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex8/clansvd_irl.F#L198) | `lanbpro.c` [978](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L978), [980](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L980); `lansvd.c` [347](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/lansvd.c#L347); `lansvd_irl.c` [533](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/lansvd_irl.c#L533) |
| `complex128` | `zlanbpro.F` [224](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex16/zlanbpro.F#L224), [227](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex16/zlanbpro.F#L227); `zlansvd.F` [175](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex16/zlansvd.F#L175); `zlansvd_irl.F` [197](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex16/zlansvd_irl.F#L197) | `lanbpro.c` [1362](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L1362), [1364](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/lanbpro.c#L1364); `lansvd.c` [493](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/lansvd.c#L493); `lansvd_irl.c` [764](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/lansvd_irl.c#L764) |
:::

+++

(sec-port-d)=

## Two sizes

These two changes are not about the first column.

+++

(sec-port-10)=

### Change 10: the size of the subspace

`dim` is the number of columns in the subspace. The Python function `_svdp` has an argument
for it, `kmax`. It has another, `shifts`, for a detail of the restart.

**Fortran.** The interface took `dim` from
[the shape of the array `v`](https://github.com/scipy/scipy/blob/61d8368cc1e1271870081becf616c049c6266b2b/scipy/sparse/linalg/_propack/dpropack.pyf#L82-L91),
which `_svdp` makes with `kmax` columns:

```fortran
double precision intent(in,out),dimension(ldv,dim) :: v
```

**The patch**, [`_propackmodule.c`, line 647](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/_propackmodule.c#L647):

```diff
-    dim = (CBLAS_INT)(shifts + neig);
+    dim = (CBLAS_INT)PyArray_DIM(V, 1);
```

**Slowly.** `neig` is the number of singular values to find, $k$. By default, `shifts` is
`kmax - k`. Then `shifts + neig` is `kmax`, and the two versions agree. For any other value of
`shifts`, they do not. For `kmax=20` and $k = 2$:

| `shifts` | default | 1 | 5 | 10 |
| --- | :---: | :---: | :---: | :---: |
| columns, before | 20 | **3** | **7** | **12** |
| columns, after | 20 | 20 | 20 | 20 |

The new line does the same as the Fortran interface.

**What goes wrong.** The search has less space than the caller asks for, and can fail or need
more restarts. `svds` does not pass `shifts`, so only calls to `_svdp` are affected.

:::{admonition} History
:class: note

- The line arrived with [the interface code](https://github.com/scipy/scipy/blob/5a3f1a667e0caf5c4dacf4a43ce78562a5731a56/scipy/sparse/linalg/_propack/_propackmodule.c#L371), on
  2025-07-10.
- On 2026-03-14 [its integer type changed](https://github.com/scipy/scipy/commit/bb31d7a33ed481958927540c862600955508b47c), from `int` to `CBLAS_INT`.
:::

:::{admonition} Tests
:class: tip

- `test_shifts_keep_subspace_size` counts the products with $A$ in one iteration. There is
  one for each column of the subspace, so the count must be `kmax`. The 16 cases that give
  a value for `shifts` fail without this change.
- `test_shifts_accuracy` is from 2021. It compared two values of `shifts` with each other,
  and was marked as an expected failure. It now uses a complete subspace, compares the
  values with NumPy, and does not have that mark. With a smaller subspace, an error that is
  [older than the port](#sec-small-shifts) can still give wrong values.
:::

:::{dropdown} The same change in the other data types

| Type | C lines |
| --- | --- |
| `float32` | `_propackmodule.c` [573](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/_propackmodule.c#L573) |
| `complex64` | `_propackmodule.c` [721](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/_propackmodule.c#L721) |
| `complex128` | `_propackmodule.c` [796](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/_propackmodule.c#L796) |
:::

+++

(sec-port-11)=

### Change 11: a lower limit

For the smallest singular values, PROPACK looks at the last `neig` of the `dim` values.

**Fortran**, [`dlansvd_irl.F`, line 263](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/double/dlansvd_irl.F#L263):

```fortran
i = dim-neig+1
```

**The patch**, [`lansvd_irl.c`, line 352](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/lansvd_irl.c#L352):

```diff
-            i = dim - *neig;
+            // An invariant subspace can have fewer than `neig` dimensions.
+            i = int_max(dim - *neig, 0);
```

**Slowly.** `i` is the first of the values to look at. The translation is correct: Fortran
starts at `dim - neig + 1`, and C starts at `dim - neig`. **This is not an error in the port.**

Both versions have the same problem. If PROPACK cannot make a new column, the subspace is
complete, and `dim` becomes smaller. If `dim` is 2 and `neig` is 3, `i` is $-1$ in C. The code
then reads before the start of the array.

**Why it is in this patch.** Before [change 8](#sec-port-8), PROPACK can accept a random vector
that is not orthogonal, and continue. After it, PROPACK finds that the subspace is
complete, and can come here more often.

**What goes wrong.** The code also gives the BLAS library a wrong size. The BLAS from Apple
can then stop Python, for a matrix of rank 1 with `which='SM'` and $k = 3$. After the patch,
`svds` raises `LinAlgError`: "An invariant subspace of dimension 1 was found".

:::{admonition} History
:class: note

The Fortran line is the same in the version of 2005. The C line is the same in
[the first draft](https://github.com/scipy/scipy/blob/b306c55a8f1629ecaec66fd0aa954740557737e5/scipy/sparse/linalg/_propack/PROPACK/src/lansvd_irl.c#L353).
:::

:::{admonition} Tests
:class: tip

`test_smallest_k_larger_than_invariant_subspace` asks for 3 of the smallest values of a
matrix of rank 1, and expects the `LinAlgError`. Without this change, it stops Python.
:::

:::{dropdown} The same change in the other data types

| Type | Fortran lines | C lines |
| --- | --- | --- |
| `float32` | `slansvd_irl.F` [263](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/single/slansvd_irl.F#L263) | `lansvd_irl.c` [119](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/lansvd_irl.c#L119) |
| `complex64` | `clansvd_irl.F` [266](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex8/clansvd_irl.F#L266) | `lansvd_irl.c` [583](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/lansvd_irl.c#L583) |
| `complex128` | `zlansvd_irl.F` [265](https://github.com/scipy/PROPACK/blob/8a6b20767d74fe560d616d51e83e35b01bce6861/complex16/zlansvd_irl.F#L265) | `lansvd_irl.c` [817](https://github.com/scipy/scipy/blob/4164158619ac4514cef8d6a63367625d870ba4bd/scipy/sparse/linalg/_propack/PROPACK/src/lansvd_irl.c#L817) |
:::

+++

## Summary

| | Change | Effect before the patch | Affects | Tests |
| :---: | --- | --- | --- | --- |
| [1](#sec-port-1) | `k0 - 1` for `dset_mu` | can stop Python | `svds`, `which='SM'`, `maxiter` 1 or 2 | `restart_small_subspace_in_bounds` |
| [2](#sec-port-2) | `k0 - 1` for `dreorth` | none; needed by 4 and 5 | | `new_vector_large_entries` |
| [3](#sec-port-3) | `k0 - 1` for `dgetu0` | values much too large | seen with `_svdp` | `new_vector_large_entries` |
| [4](#sec-port-4) | loop in `dmgs` | vectors not orthogonal | `svds` | `reorthogonalize_single_columns` |
| [5](#sec-port-5) | loop in `dcgs` | vectors not orthogonal | `_svdp` with `cgs` | `reorthogonalize_against_first_column` |
| [6](#sec-port-6) | −1 for an empty list | wrong value; needed by 4 and 5 | seen with `_svdp` | `unset_ranges_in_bounds`, `start_from_singular_vector` |
| [7](#sec-port-7) | loop in `dset_mu` | little; needed by 6 | | `unset_ranges_in_bounds` |
| [8](#sec-port-8) | `j >= 0` in `dgetu0` | wrong second value | `svds`, $k$ larger than the rank | `k_larger_than_rank` |
| [9](#sec-port-9) | −1 for no columns | none; goes with 8 | | none |
| [10](#sec-port-10) | `dim` from the array | subspace too small | `_svdp` with `shifts` | `shifts_keep_subspace_size`, `shifts_accuracy` |
| [11](#sec-port-11) | lower limit of 0 | can stop Python | `svds`, `which='SM'`, $k$ larger than the rank | `smallest_k_larger_than_invariant_subspace` |

:::{warning}
Some changes must go in together. Changes 4 and 5 need 2 and 6. Changes 6 and 7 need each
other. Change 8 needs 11, and gives 9 its meaning.
:::

+++

## Check the numbers

The numbers in the text come from builds of SciPy before and after the patch, and from
builds with the full patch except for one change. [`port_demos.py`](propack_fixes/port_demos.py)
and SciPy's PROPACK tests made these saved results. This cell checks the text against them:

```{code-cell} ipython3
:tags: [hide-input]

import json
import re
from pathlib import Path

import pandas as pd

fixes = Path('propack_fixes')
demos = json.loads((fixes / 'port_demos.json').read_text())
tests = json.loads((fixes / 'port_tests.json').read_text())

# The changed lines for each data type.
letters, letter = [], None
for line in (fixes / 'port.patch').read_text().splitlines():
    if name := re.search(r'(?:void |propack_)([sdcz])\w+\(', line):
        letter = name[1]
    if re.match(r'[-+](?![-+]{2} )', line):
        letters.append(letter)
assert {x: letters.count(x) for x in 'sdcz'} == {'s': 42, 'd': 42, 'c': 32, 'z': 32}

# The demonstrations.
before, after = demos['before'], demos['after']
assert 2.4 < before['single_columns'] < 2.5 and after['single_columns'] < 2e-9
assert 3e-8 < before['first_column'] < 4e-8 and after['first_column'] < 1e-15
assert round(before['rank_one'][1], 2) == 0.61 and after['rank_one'][1] < 1e-15
assert 5.5e13 < before['large_entries'] < 6.5e13 and after['large_entries'] < 1e-13
assert 7e10 < before['start_from_singular_vector'] < 8e10
assert round(after['start_from_singular_vector'], 6) == 30
assert round(demos['before + getu0 test']['start_from_singular_vector'], 6) == 30
assert demos['set_mu loop']['unset_list_past_end'] == 130
assert list(before['subspace_sizes'].values()) == [20, 3, 7, 12]
assert set(after['subspace_sizes'].values()) == {20}

# The failed tests, for each change that is left out of the patch.
builds = {'before the patch': 'before', '1': 'set_mu call', '2': 'reorth call',
          '3': 'getu0 call, restart', '4': 'mgs loop', '5': 'cgs loop',
          '6': 'empty list', '7': 'set_mu loop', '8': 'getu0 test',
          '9, two calls': 'getu0 calls, estimate', '9, other two': 'getu0 calls, start',
          '10': 'subspace size', '11': 'smallest', 'full patch': 'after'}


def failed(build):
    """Return the tests that fail in one build, with the number of cases."""
    counts = {test.removeprefix('test_'): result if isinstance(result, str)
              else result.get('failed', 0) for test, result in tests[build].items()}
    return '; '.join(f'{test}: {n}' for test, n in counts.items() if n) or 'none'


table = pd.DataFrame({'failed cases': {name: failed(build)
                                       for name, build in builds.items()}})
assert table['failed cases'][['full patch', '9, two calls', '9, other two']].eq('none').all()
assert table['failed cases'].eq('none').sum() == 3
assert table['failed cases']['4'] == 'reorthogonalize_single_columns: 4'
assert table['failed cases']['7'] == 'unset_ranges_in_bounds: 12'
table.rename_axis('left out')
```

With the full patch, all the tests pass. If change 1 is left out, only the 4 cases with 1
column fail, not 8. Change 6 also puts $-1$ after the end marker, and this stops the loop for
2 columns.

+++

## Limits

- The Fortran code was compared as source. It was not run.
- The history gives the state of each line at each commit. The commits do not say why a
  condition changed.
- The builds were tested on macOS (ARM), with the BLAS from Apple. Other BLAS libraries can
  act differently for change 11.
- SciPy used the Fortran files `*.risc.F` on 64-bit computers. The links go to those.
