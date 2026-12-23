---
title: 'On `directed_hausdorff`, its default seed, and ties'
date: '2026-12-23'
bibliography:
  - ../library.bib
  - ../misc.bib
kernelspec:
  display_name: Python 3 (ipykernel)
  language: python
  name: python3
---

:::{related}
https://github.com/scipy/scipy/pull/27342 | Lets SciPy functions turn off the global RNG warning for calls that do not use the global RNG; [](#sec-hd-warning) shows that the warning is false for `directed_hausdorff`
https://github.com/scipy/scipy/issues/11332 | Reports wrong indices when `u` is a subset of `v`; since the fix, an equal value replaces the pair, which is one half of the rule in [](#sec-hd-rule)
https://github.com/scipy/scipy/issues/21833 | Tracks the SciPy transition to `rng`
:::

:::{changelog}
2026-12-23 | claude-code:claude-opus-5-6 | Create workbook, from a section of the SciPy global RNG workbook
:::

`scipy.spatial.distance.directed_hausdorff` returns a distance and the indices
of two points. It shuffles the points first, and by default it seeds the
shuffle with 0. SciPy is changing the random number generator (RNG) that
functions make from a seed. This notebook shows what that change can do to
the result of a call that does not pass `rng`, and compares three ways to
handle it.

[](scipy_and_global_rng.md) covers the other functions in the transition.

## Setup

```{code-cell} ipython3
import inspect
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
```

```{code-cell} ipython3
# The function under test, and the decorator that manages the transition.
from scipy._lib._util import _transition_to_rng
from scipy.spatial.distance import directed_hausdorff
```

```{code-cell} ipython3
print('SciPy', scipy.__version__, '| NumPy', np.__version__)
```

```{code-cell} ipython3
# Slots 1 and 2 of the reference categorical palette.
C_U, C_V = '#2a78d6', '#eb6834'
INK, MUTED = '#0b0b0b', '#52514e'
plt.rcParams.update({'figure.dpi': 110, 'font.size': 9, 'axes.titlesize': 9,
                     'axes.titlecolor': MUTED, 'figure.facecolor': 'white'})
```

## Helpers

```{code-cell} ipython3
def as_ints(result):
    """Return a `directed_hausdorff` result with plain Python numbers."""
    distance, i, j = result
    return float(distance), int(i), int(j)


def grid_points(rng, side, n=15):
    """Return `n` random points on a `side` by `side` integer grid."""
    return rng.integers(0, side, (n, 2)).astype(float)


def corpus(side, n=300):
    """Yield `n` pairs of point sets; `side=None` gives random coordinates."""
    rng = np.random.default_rng(0)
    for _ in range(n):
        if side is None:
            yield rng.random((15, 2)), rng.random((15, 2))
        else:
            yield grid_points(rng, side), grid_points(rng, side)
```

## The problem

The directed Hausdorff distance from a set of points $U$ to a set of points
$V$ is the largest distance from a point of $U$ to its nearest point in $V$
(see [Hausdorff distance](https://en.wikipedia.org/wiki/Hausdorff_distance)):

$$
h(U, V) = \max_{u \in U} \; \min_{v \in V} \; \lVert u - v \rVert
$$

`directed_hausdorff(u, v)` returns $h(U, V)$, the index of a point in `u`, and
the index of a point in `v`. The two points are a pair that gives the
distance.

Take two points in each set. Each point in `u` is 1 away from its nearest
point in `v`, so two pairs give the distance:

```{code-cell} ipython3
u_small = np.array([[0.0, 0.0], [4.0, 0.0]])
v_small = np.array([[1.0, 0.0], [3.0, 0.0]])
by_default = as_ints(directed_hausdorff(u_small, v_small))
explicit = as_ints(directed_hausdorff(u_small, v_small, rng=0))
# The text below depends on this.
assert by_default[0] == explicit[0] and by_default[1:] != explicit[1:]
print('default :', by_default)
print('rng=0   :', explicit)
```

The signature gives `rng` the default 0:

```{code-cell} ipython3
inspect.signature(directed_hausdorff).parameters['rng']
```

A call that omits `rng` and a call with `rng=0` return the same distance, but
a different pair:

```{code-cell} ipython3
fig, axes = plt.subplots(2, 1, figsize=(5, 2.6), sharex=True)
for ax, title, (_, i, j) in zip(
        axes, ['rng omitted', 'rng=0'], [by_default, explicit]):
    ax.plot(*zip(u_small[i], v_small[j]), color=INK, lw=2, zorder=1)
    for points, name, color, marker in [(u_small, 'u', C_U, 'o'),
                                        (v_small, 'v', C_V, 's')]:
        ax.scatter(*points.T, color=color, marker=marker, s=70, zorder=2)
        for index, (x, y) in enumerate(points):
            ax.annotate(f'{name}[{index}]', (x, y), xytext=(0, 9),
                        textcoords='offset points', ha='center', color=INK)
    ax.set_title(title, loc='left')
    ax.set(xlim=(-0.5, 4.5), ylim=(-0.5, 1))
    ax.set_axis_off()
fig.tight_layout()
```

The line joins the pair that each call returns. Both pairs are correct.

+++

(sec-hd-seeds)=
## One seed, two generators

NumPy has two ways to make an RNG from the seed 0. `np.random.RandomState(0)`
makes a legacy `RandomState`. `np.random.default_rng(0)` makes a `Generator`,
which NumPy recommends for [new
code](https://numpy.org/doc/stable/reference/random/legacy.html). They use
different algorithms to generate random bits, and give different numbers:

```{code-cell} ipython3
legacy, modern = np.random.RandomState(0), np.random.default_rng(0)
pd.DataFrame({
    'RandomState(0)': [type(legacy._bit_generator).__name__,
                       legacy.random_sample(3).round(3), legacy.permutation(5)],
    'default_rng(0)': [type(modern.bit_generator).__name__,
                       modern.random(3).round(3), modern.permutation(5)],
}, index=['bit generator', 'first numbers', 'then permutation(5)'])
```

The two calls in the example use different generators. To test this, write the
algorithm in Python, so that it accepts either generator.

+++

(sec-hd-algorithm)=
## The algorithm

SciPy uses a modified version of the EARLYBREAK algorithm of Taha and Hanbury
[@taha2015hausdorff], in Cython. [](#sec-hd-paper) compares the two. The
variables below are:

- `order_u`, `order_v`: the shuffled orders of the points.
- `nearest`: the smallest squared distance found so far from the current point
  of `u` to a point in `v`.
- `largest`: the largest value of `nearest` found so far, over the points of `u`.

When a squared distance is less than `largest`, the current point of `u`
cannot increase the maximum, so the inner loop stops early.

The shuffle is for speed. In data such as images, successive points are often
close together, so they have similar distances to a given point. If one does
not stop the loop, the next one probably does not either. A random order
avoids this. For the paper's brain images, the shuffle made the search 36.8
times faster on average (its section 4.5).

```{code-cell} ipython3
def python_hausdorff(u, v, rng):
    """Return the SciPy result, and the number of distances calculated."""
    order_u, order_v = np.arange(len(u)), np.arange(len(v))
    rng.shuffle(order_u)
    rng.shuffle(order_v)
    largest, pair, n_distances = 0.0, None, 0
    for i in order_u:
        nearest, nearest_j = np.inf, None
        for j in order_v:
            d = ((u[i] - v[j]) ** 2).sum()
            n_distances += 1
            if d < largest:
                break
            if d < nearest:
                nearest, nearest_j = d, j
        else:  # No early stop, so nearest >= largest.
            largest, pair = nearest, (i, nearest_j)
    return as_ints((np.sqrt(largest), *pair)), n_distances
```

Compare it with SciPy. Give it `RandomState(0)` for the default call, and
`default_rng(0)` for `rng=0`. Use random coordinates, and points on integer
grids, where many pairs have equal distances. Each input is two sets of 15
points in 2D:

```{code-cell} ipython3
SIDES = {'4 x 4 grid': 4, '16 x 16 grid': 16, '64 x 64 grid': 64,
         'random coordinates': None}
rows = {}
for name, side in SIDES.items():
    pairs = list(corpus(side))
    rows[name] = {
        'inputs': len(pairs),
        'default = RandomState(0)': sum(
            as_ints(directed_hausdorff(u, v))
            == python_hausdorff(u, v, np.random.RandomState(0))[0] for u, v in pairs),
        'rng=0 = default_rng(0)': sum(
            as_ints(directed_hausdorff(u, v, rng=0))
            == python_hausdorff(u, v, np.random.default_rng(0))[0] for u, v in pairs),
    }
matches = pd.DataFrame(rows).T
assert (matches.iloc[:, 1:].eq(matches['inputs'], axis=0)).all(axis=None)
matches
```

The Python version gives the same distance and indices as SciPy for every
input. So the default 0 makes a `RandomState`, and an explicit `rng=0` makes
a `Generator`.

The decorator `_transition_to_rng` causes the difference. It passes an `rng`
keyword through `np.random.default_rng`. It does not change a default, so the
function receives the integer 0, and makes a `RandomState` from it.

+++

(sec-hd-rule)=
## What the shuffle can change

The order of the points does not change $h(U, V)$, because a maximum and a
minimum do not depend on order. An early stop does not change it either: it
skips only a point of `u` whose nearest distance is less than `largest`.

The order can change the pair. The code gives this rule for ties:

- If several points of `u` have the largest nearest distance, the last one in
  `order_u` wins, because an equal value replaces `pair`.
- If several points of `v` are nearest to that point, the first one in
  `order_v` wins, because `d < nearest` is strict.

Calculate the pair from this rule and the full matrix of distances, without the
search. Compare it with the default result:

```{code-cell} ipython3
def tied_points(u, v):
    """Return the tied indices in `u`, and the squared distance matrix."""
    d = ((u[:, None] - v[None]) ** 2).sum(axis=-1)
    nearest = d.min(axis=1)
    return np.flatnonzero(nearest == nearest.max()), d


def pair_from_rule(u, v, rng):
    """Return the pair of indices that the rule for ties gives."""
    order_u, order_v = np.arange(len(u)), np.arange(len(v))
    rng.shuffle(order_u)
    rng.shuffle(order_v)
    tied_u, d = tied_points(u, v)
    i = [k for k in order_u if k in tied_u][-1]
    j = [k for k in order_v if d[i, k] == d[i].min()][0]
    return int(i), int(j)


def has_tie(u, v):
    """True if more than one pair gives the directed Hausdorff distance."""
    tied_u, d = tied_points(u, v)
    return int((d[tied_u] == d[tied_u].min()).sum()) > 1
```

```{code-cell} ipython3
rule_agrees = {
    name: sum(pair_from_rule(u, v, np.random.RandomState(0))
              == as_ints(directed_hausdorff(u, v))[1:] for u, v in corpus(side))
    for name, side in SIDES.items()}
assert set(rule_agrees.values()) == {300}
rule_agrees
```

The rule gives the SciPy pair for all 300 inputs of each type. If only one pair
gives the distance, the rule has no choice to make, and the shuffle cannot
change the result.

+++

(sec-hd-paper)=
## Ties in the paper

The paper does not discuss ties. Its algorithm returns only the distance, and
all tied pairs give the same distance. SciPy also returns the pair, so the
rule for ties comes from SciPy.

SciPy changes two comparisons. This table uses the names from
[](#sec-hd-algorithm):

| Step | Paper, Algorithm 2 | SciPy |
| --- | --- | --- |
| stop the inner loop | `d < largest` | `d < largest` |
| update `largest` | `nearest > largest` (line 16) | `nearest >= largest`, and only without an early stop |

The paper also removes the points of `u` that are in `v` before the search
(line 2). SciPy does not.

The printed algorithm tests line 16 after an early stop too. The text says
something different: the algorithm can "break the inner loop and continue with
the next point of the outer loop". Write a search with a choice for each
comparison:

```{code-cell} ipython3
def search(u, v, rng, *, update_after_stop=False, replace_equal=True,
           stop_on_equal=False):
    """Return distance, pair (or None), and number of distances calculated."""
    order_u, order_v = np.arange(len(u)), np.arange(len(v))
    rng.shuffle(order_u)
    rng.shuffle(order_v)
    largest, pair, n_distances = 0.0, None, 0
    for i in order_u:
        nearest, nearest_j, stopped = np.inf, None, False
        for j in order_v:
            d = ((u[i] - v[j]) ** 2).sum()
            n_distances += 1
            if d < largest or (stop_on_equal and d == largest):
                stopped = True
                break
            if d < nearest:
                nearest, nearest_j = d, j
        if stopped and not update_after_stop:
            continue
        if nearest > largest or (replace_equal and nearest == largest):
            largest = nearest
            pair = (int(i), None if nearest_j is None else int(nearest_j))
    return float(np.sqrt(largest)), pair, n_distances


READINGS = {
    'paper, as printed': {'update_after_stop': True, 'replace_equal': False},
    'paper, as the text says': {'replace_equal': False},
    'SciPy': {},
}
```

Compare each version with the distance from the full distance matrix, and with
the pair from SciPy:

```{code-cell} ipython3
rows = []
for reading, options in READINGS.items():
    for name, side in SIDES.items():
        wrong = other_pair = no_pair = 0
        for u, v in corpus(side):
            distance, pair, _ = search(u, v, np.random.RandomState(0), **options)
            true_distance = np.sqrt(tied_points(u, v)[1].min(axis=1).max())
            wrong += distance != true_distance
            no_pair += pair is None
            other_pair += (pair is not None
                           and pair != as_ints(directed_hausdorff(u, v))[1:])
        rows.append({'version': reading, 'points': name, 'wrong distance': wrong,
                     'no pair': no_pair, 'pair differs from SciPy': other_pair})
readings = pd.DataFrame(rows).set_index(['version', 'points'])
# The text below depends on these.
assert (readings.loc['paper, as printed', 'wrong distance'] > 250).all()
assert (readings.loc['paper, as the text says', 'wrong distance'] == 0).all()
assert (readings.loc['SciPy'] == 0).all(axis=None)
readings
```

Each count is out of 300 inputs. The printed algorithm gives a wrong distance
for most inputs. After an early stop, `nearest` is not the smallest distance: it is
infinite if the first distance stops the loop. A comment in the SciPy source
gives the same reason for its change to line 16.

The version in the text gives the correct distance. If it recorded the pair when
it updates `largest`, its rule for ties would differ from SciPy's. The first
tied point of `u` would win, because an equal value does not replace it. In
SciPy, the last one wins:

```{code-cell} ipython3
def tied_position(u, v, **options):
    """Return which tied point of `u` wins, in search order, and how many tie."""
    order_u = np.arange(len(u))
    np.random.RandomState(0).shuffle(order_u)
    tied_u, _ = tied_points(u, v)
    in_order = [int(k) for k in order_u if k in tied_u]
    _, pair, _ = search(u, v, np.random.RandomState(0), **options)
    return in_order.index(pair[0]) + 1, len(in_order)


# Leave out inputs with distance 0, where the version in the text has no pair.
grid_pairs = [(u, v) for u, v in corpus(4) if directed_hausdorff(u, v)[0] > 0]
first_wins = sum(tied_position(u, v, replace_equal=False)[0] == 1 for u, v in grid_pairs)
last_wins = sum(len(set(tied_position(u, v))) == 1 for u, v in grid_pairs)
assert first_wins == last_wins == len(grid_pairs)
print('inputs:', len(grid_pairs), '| paper, first tied point wins:', first_wins,
      '| SciPy, last tied point wins:', last_wins)
```

The paper's comparison also gives no pair when the distance is 0, because 0 is not greater
than the initial value of `largest`. SciPy had this comparison until the fix
for [issue 11332](https://github.com/scipy/scipy/issues/11332). It then
returned the first point in each shuffled order, which can be a wrong pair.

(sec-hd-equal-stop)=
### An early stop for equal distances

The paper is not consistent about equal distances. Algorithm 2 stops only when
`d < largest`. The runtime analysis (its section 3.4) counts $d \leq
\mathit{cmax}$ as an early stop, where $\mathit{cmax}$ is `largest`. Both give
the correct distance, because a point with a distance equal to `largest`
cannot increase it. Count the distances that each one calculates:

```{code-cell} ipython3
rows = {}
for name, side in SIDES.items():
    n_less = n_equal = wrong = 0
    for u, v in corpus(side):
        distance, _, n = search(u, v, np.random.RandomState(0))
        distance_equal, _, m = search(u, v, np.random.RandomState(0),
                                      stop_on_equal=True)
        n_less, n_equal, wrong = n_less + n, n_equal + m, wrong + (distance != distance_equal)
    rows[name] = {'distances, stop if less': n_less,
                  'distances, stop if less or equal': n_equal,
                  'saved (%)': round(100 * (1 - n_equal / n_less), 1),
                  'inputs with a different result distance': wrong}
equal_stop = pd.DataFrame(rows).T
assert (equal_stop['inputs with a different result distance'] == 0).all()
equal_stop
```

To stop on an equal distance saves work when there are ties. The search then
does not examine all of the tied points, so the pair depends on the order.

+++

(sec-hd-rate)=
## How often the pair changes

Compare the default with `rng=0`, and count the inputs that have a tie:

```{code-cell} ipython3
rows = {}
for name, side in SIDES.items():
    changed = {'inputs': 0, 'distance differs': 0, 'has a tie': 0,
               'pair differs': 0, 'pair differs, no tie': 0}
    for u, v in corpus(side):
        now, later = (as_ints(directed_hausdorff(u, v)),
                      as_ints(directed_hausdorff(u, v, rng=0)))
        tie, differs = has_tie(u, v), now[1:] != later[1:]
        changed['inputs'] += 1
        changed['distance differs'] += now[0] != later[0]
        changed['has a tie'] += tie
        changed['pair differs'] += differs
        changed['pair differs, no tie'] += differs and not tie
    rows[name] = changed
rates = pd.DataFrame(rows).T
# The text below depends on these.
assert (rates[['distance differs', 'pair differs, no tie']] == 0).all(axis=None)
assert rates.loc['random coordinates', 'pair differs'] == 0
rates
```

The distance is the same for every input. The pair differs only for inputs
with a tie. Ties are common on a coarse grid, such as pixel coordinates of
small objects. There are none in these inputs with random coordinates.

These rates depend on the grid and on the number of points. They do not
estimate how often user code has a tie.

+++

(sec-hd-transition)=
## When the default changes

The docstring of `_transition_to_rng` says that SciPy can remove the decorator
after the deprecation period, and that the function can then call
`np.random.default_rng(rng)` itself. Do this for `directed_hausdorff`:

```{code-cell} ipython3
undecorated = inspect.unwrap(directed_hausdorff)


def after_transition(u, v, rng=0):
    """`directed_hausdorff` without the decorator, as its docstring suggests."""
    return undecorated(u, v, np.random.default_rng(rng))


agree = sum(as_ints(after_transition(u, v)) == as_ints(directed_hausdorff(u, v, rng=0))
            for side in SIDES.values() for u, v in corpus(side))
assert agree == 300 * len(SIDES)
print('default after transition = rng=0 now:', agree, 'of', 300 * len(SIDES))
print('example now  :', as_ints(directed_hausdorff(u_small, v_small)))
print('example after:', as_ints(after_transition(u_small, v_small)))
```

The new call to `default_rng` also converts the default. A call that omits
`rng` then gives the result that `rng=0` gives now. The table in
[](#sec-hd-rate) is therefore also a comparison of the default before and
after the transition.

The change occurs only when SciPy removes the decorator, and only if the
function converts its default in this way.

+++

(sec-hd-warning)=
## The global RNG warning is false

On SciPy `main`, the decorator can warn that a function "will no longer use the
global RNG" [@scipy-util-main]. Apply the decorator with the `end_version` of
`main`. Call the function without a global seed and with one:

```{code-cell} ipython3
on_main = _transition_to_rng('seed', position_num=2, end_version='2.4.0',
                             replace_doc=False)(undecorated)


def warnings_from(call):
    """Return the names of the warnings from `call`."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        call()
    return [w.category.__name__ for w in caught]


# No code above seeds the global RNG.
unseeded = warnings_from(lambda: on_main(u_small, v_small))
np.random.seed(1)
seeded = warnings_from(lambda: on_main(u_small, v_small))
assert unseeded == [] and seeded == ['FutureWarning']
print('no global seed :', unseeded)
print('np.random.seed :', seeded)
```

The global seed has no effect on the result, and the call does not advance the
global RNG:

```{code-cell} ipython3
results, advanced = set(), 0
for seed in range(20):
    np.random.seed(seed)
    results.update((k, as_ints(directed_hausdorff(u, v)))
                   for k, (u, v) in enumerate(corpus(4, n=20)))
    drawn = np.random.random_sample()
    advanced += drawn != np.random.RandomState(seed).random_sample()
assert len(results) == 20 and advanced == 0
print('inputs: 20 | different results over 20 seeds:', len(results),
      '| seeds where the global RNG advanced:', advanced)
```

Each input gives one result for all 20 global seeds. So the warning is wrong
in two ways:

- It gives the wrong cause. The default is a seed for a new `RandomState`, and
  is not the global RNG.
- It does not reach all the callers that the change in [](#sec-hd-transition)
  can affect. A caller who does not use `np.random.seed` gets no warning, but
  the default changes for that caller too.

To remove this warning does not change any result. What the default does after
the transition is a separate question.

+++

(sec-hd-ways)=
## Ways forward

### Keep the legacy shuffle for the default

If the caller does not pass `rng`, use `RandomState(0)`. This needs a default
that the function can tell apart from an explicit 0:

```{code-cell} ipython3
NOT_PASSED = object()


def keep_legacy(u, v, rng=NOT_PASSED):
    """Use the legacy shuffle when the caller does not pass `rng`."""
    if rng is NOT_PASSED:
        return undecorated(u, v, 0)  # Makes RandomState(0).
    return undecorated(u, v, np.random.default_rng(rng))
```

### Accept the change

Use `after_transition` from [](#sec-hd-transition). State in the docstring and
the release notes that the indices can change when pairs tie. The docstring in
the installed SciPy does not mention ties:

```{code-cell} ipython3
doc = directed_hausdorff.__doc__.lower()
{word: word in doc for word in (' tie', 'arbitrary', 'more than one pair')}
```

### Make ties predictable

Return the tied pair with the lowest index in `u`, then the lowest index in
`v`. The search must then compare indices when distances are equal:

```{code-cell} ipython3
def lowest_tied_pair(u, v, rng):
    """As `python_hausdorff`, but return the tied pair with the lowest indices."""
    order_u, order_v = np.arange(len(u)), np.arange(len(v))
    rng.shuffle(order_u)
    rng.shuffle(order_v)
    largest, pair, n_distances = 0.0, None, 0
    for i in order_u:
        nearest, nearest_j = np.inf, None
        for j in order_v:
            d = ((u[i] - v[j]) ** 2).sum()
            n_distances += 1
            if d < largest:
                break
            if d < nearest or (d == nearest and j < nearest_j):
                nearest, nearest_j = d, j
        else:
            if pair is None or nearest > largest or i < pair[0]:
                pair = (i, nearest_j)
            largest = nearest
    return as_ints((np.sqrt(largest), *pair)), n_distances
```

Check it against the lowest tied pair from the full distance matrix, for six
different shuffles. Compare the number of distances that the two searches
calculate:

```{code-cell} ipython3
def lowest_from_matrix(u, v):
    """Return the lowest tied pair, from the full distance matrix."""
    tied_u, d = tied_points(u, v)
    return int(tied_u[0]), int(d[tied_u[0]].argmin())


rows = {}
for name, side in SIDES.items():
    wrong = extra = 0
    for u, v in corpus(side, n=100):
        for make_rng in [lambda: np.random.RandomState(0)] + [
                lambda s=s: np.random.default_rng(s) for s in range(5)]:
            result, n_new = lowest_tied_pair(u, v, make_rng())
            _, n_old = python_hausdorff(u, v, make_rng())
            wrong += result[1:] != lowest_from_matrix(u, v)
            extra += n_new != n_old
    rows[name] = {'searches': 600, 'not the lowest pair': wrong,
                  'number of distances differs': extra}
predictable = pd.DataFrame(rows).T
assert (predictable.iloc[:, 1:] == 0).all(axis=None)
predictable
```

The pair does not depend on the shuffle, and the search calculates the same
number of distances as SciPy does now. The rule for an early stop, `d < largest`,
already continues when distances are equal.

This option prevents the faster stop in [](#sec-hd-equal-stop). SciPy can have
predictable ties, or stop on an equal distance, but not both.

+++

(sec-hd-cost)=
## What each option changes

Count the inputs where a call that omits `rng` returns a different pair from
the one it returns now:

```{code-cell} ipython3
options = {
    'keep the legacy shuffle': keep_legacy,
    'accept the change': after_transition,
    'make ties predictable':
        lambda u, v: lowest_tied_pair(u, v, np.random.default_rng(0))[0],
}
costs = pd.DataFrame({
    option: {name: sum(as_ints(func(u, v))[1:] != as_ints(directed_hausdorff(u, v))[1:]
                       for u, v in corpus(side))
             for name, side in SIDES.items()}
    for option, func in options.items()}).T
assert (costs.loc['keep the legacy shuffle'] == 0).all()
costs
```

Each count is out of 300 inputs.

| Option | Result of a call that omits `rng` | Cost |
| --- | --- | --- |
| Keep the legacy shuffle | does not change | the function keeps `RandomState`, and `rng=0` still differs from the default |
| Accept the change | pair can change once, for ties | release note and docstring |
| Make ties predictable | pair can change once, for ties | change to the Cython search, which can then not stop on an equal distance; the pair does not depend on `rng` |

To make ties predictable changes results for about as many inputs as to accept
the change. After that, no later change of generator can affect the result.

### What not to do

Do not add a warning for each call that omits `rng`. The pair changes only for
inputs with a tie, so for other inputs the warning would be false.

+++

(sec-hd-uses)=
## Uses in public code

This survey of 2026-12-23 looks for code that depends on the returned pair. It
used the GitHub code search for `directed_hausdorff` in Python files and
notebooks, and left out copies of SciPy. The counts in this section come from that
search. The notebook does not repeat it.

Of 1980 different files that use the SciPy function, 1822 use only the
distance. The code at each call in the other 158 files was read. Most of them also use only the
distance, or print the full result. The uses below depend on the pair.

### Expected values that depend on a tie

Four repositories compare with, or record, the exact result for an input with a
tie: [lean4-scipy-hausdorff](https://github.com/formal-audit/lean4-scipy-hausdorff/blob/14e66ab18bda033440ee0234e006b06526ff6f69/experiments/validate.py),
[MathTS](https://github.com/danielsimonjr/MathTS/blob/b6c16730d0ac94c57f9747ed609f1ff620de00f1/statistics/tests/spatial-clustering/spatial-clustering-1689-scipy-ref.py),
[sagebrush](https://github.com/sagemathinc/sagebrush/blob/0b699e733226a0591699295e4b5b850ee611db64/test/scipy_spatial_cases.py), and
[typhon](https://github.com/arxdeus/typhon/blob/edad7014605040941a200ddba6077cbcd456f292/test/scipy/test_spatial2.py). Calculate the result for each input with
the legacy generator and with `default_rng`:

```{code-cell} ipython3
def lean4_input(n=50):
    """The input in `ranks` of lean4-scipy-hausdorff, for `n` points."""
    order = np.random.RandomState(0)
    order_u = order.permutation(n)
    u, v = np.zeros((n, 1)), np.zeros((n, 1))
    u[order_u[0]], u[order_u[-1]] = 0.5, 1
    return u, v


unit = np.array([[1.0, 0], [0, 1], [-1, 0], [0, -1]])
grid = np.array([[i, j] for i in range(3) for j in range(3)], dtype=float)
curve = np.cos(np.arange(36.0).reshape(12, 3) ** 1.3)
pinned = {
    'lean4-scipy-hausdorff': ('omitted', *lean4_input(), 0),
    'MathTS': ('seed=0', unit, unit * [[2], [2], [2], [4]], 0),
    'sagebrush': ('seed=91 and rng=91', grid, grid[::-1], 91),
    'typhon': ('7, by position', curve[::2], curve, 7),
}
rows = {}
for name, (passed, u, v, seed) in pinned.items():
    old = as_ints(undecorated(u, v, seed))
    new = as_ints(undecorated(u, v, np.random.default_rng(seed)))
    assert has_tie(u, v) and old[0] == new[0] and old[1:] != new[1:]
    rows[name] = {'seed in the call': passed, 'pair, RandomState(seed)': old[1:],
                  'pair, default_rng(seed)': new[1:]}
pd.DataFrame(rows).T
```

Each result changes with the generator. Only `lean4-scipy-hausdorff` omits the
seed, so only its result depends on what the default does after the transition.

### Uses of the pair

These 13 repositories use the indices, and omit the seed. A tie can change
their result:

| Repository | Use of the pair |
| --- | --- |
| [anulum/fusion-equilibrium-challenge](https://github.com/anulum/fusion-equilibrium-challenge/blob/a5d245407bd3f993e9c0874353171227477ea304/experiments/b2_lcfs_structure.py) | calculates an angle and a distance from the worst point |
| [andcarde/MultidimensionalSearch](https://github.com/andcarde/MultidimensionalSearch/blob/b58a1a3de0997762dd56b601cb7d155f3a8c81a8/ParetoLib/Search/ResultSet.py) | selects a representative point |
| [Luis-PP/6-DoF-Grasping-Deformable](https://github.com/Luis-PP/6-DoF-Grasping-Deformable/blob/79b590f5626de6e549e5f01ff04dac85d4bda172/Functions/Curvature_Maximization.py) | finds the contour point nearest to a given point |
| [t-ceccarini/deep-b-spline-approximation](https://github.com/t-ceccarini/deep-b-spline-approximation/blob/feff002984edc7f2b3abac853b80b044ca5bbe8d/deep_b_spline_approximation/directedHausdorff.py) | returns the indices to its caller |
| [bensch98/eec-analysis](https://github.com/bensch98/eec-analysis/blob/b22623cc52018112bb9c02dd3442e541aa549a16/stats.py) | records the index of the worst point |
| [Felix-mona/One_line_MDM2](https://github.com/Felix-mona/One_line_MDM2/blob/ca7f9469fc6ed71a8853126f6b97495c6eb2ecfb/archive/Plotting/Metric.py) | returns the pair with the distance |
| [harxh1t/ais_oil_attribution](https://github.com/harxh1t/ais_oil_attribution/blob/27bc8af865bfc9c3b406b9a8c91528fb1ec8d754/src/ais_oil_attribution/attribution/geometry.py) | returns the coordinates of the pair |
| [MoratSLAM/MoratSLAM](https://github.com/MoratSLAM/MoratSLAM/blob/d03fef0892698c67506c2657c4af3e5942c5c89a/plot_tools/gps_ratslam_html.py) | marks the pair on a map |
| [SaeedZarzor/FetoMorph](https://github.com/SaeedZarzor/FetoMorph/blob/f0857c71aec8863f45ca7c7ec50059d277ddd349/functions/hausdorff.py) | draws the pair |
| [DanupongBu/FracReconNet](https://github.com/DanupongBu/FracReconNet/blob/b4d3beea99d9a0aadf93a6725e7cc1d7a4a85f82/.ipynb_checkpoints/main-checkpoint.ipynb) | draws the pair |
| [ScholliYT/manim-frechet-distance](https://github.com/ScholliYT/manim-frechet-distance/blob/908cb2830541b49ec7729c2a229f6ae61c0497a5/manim_frechet_distance/presentation.py) | draws the pair |
| [geobarry/Polyline_Hausdorff_and_Average_Distance](https://github.com/geobarry/Polyline_Hausdorff_and_Average_Distance/blob/742e82281e0f919bfadd54464f97e341b3d82500/figure_1_hausdorff_comparison.py) | draws the pair |
| [MarilynKeller/OSSOEval](https://github.com/MarilynKeller/OSSOEval/blob/5085cddaa2af32cf38c18055b7aa3016cf78baaa/demos/fit_eval.py) | draws the pair |

### Indices used as distances

These nine repositories calculate one number from the full result, so the
two indices enter the calculation with the distance:

| Repository | Calculation |
| --- | --- |
| [arpg/bo_icp](https://github.com/arpg/bo_icp/blob/81f992be25063a927d7225856a77a70e1285c377/bo_icp/bo_icp.py) | mean |
| [chencancan1018/BoneTumorRecognition](https://github.com/chencancan1018/BoneTumorRecognition/blob/aaf9391616dc4e07b8e011f12c32a3b4154ee524/train/engine_220415.py) | mean |
| [joaocarv/holistic-seg](https://github.com/joaocarv/holistic-seg/blob/4ebbd01ac0612db4a2798e5b3748c1b8c3ef0fc1/lib/utils.py) | mean |
| [artinmajdi/Thalamic-Nuclei-Segmentation](https://github.com/artinmajdi/Thalamic-Nuclei-Segmentation/blob/d861973b953ca3af610415f2e14fc95e2c01b823/modelFuncs/Metrics.py) | mean |
| [ari-dasci/S-metallograph-segmentation](https://github.com/ari-dasci/S-metallograph-segmentation/blob/d98244e91656d5c7852358d4341d421b67aac52c/metallograph_segmentation/utils/metrics.py) | mean |
| [ZiyadOulhaj/Mapper-Optimization](https://github.com/ZiyadOulhaj/Mapper-Optimization/blob/9c2105f8c1e1db62b00bb7d642e59fdc3e254fd5/Single_cell_sctda.ipynb) | maximum |
| [zarkoivkovicc/TL-AFE-13C-NMR](https://github.com/zarkoivkovicc/TL-AFE-13C-NMR/blob/e61f0f1f6bc9b77745022560349ee8e143aeea48/preprocessing/sampling.py) | maximum |
| [MeggieGuo/INNReg](https://github.com/MeggieGuo/INNReg/blob/59221f8d76cc68a7736ee7755c9d6897c20e8dd4/util/metric.py) | 95th percentile |
| [SatineMilk/EGE-UDSMT](https://github.com/SatineMilk/EGE-UDSMT/blob/e08aab2a4a34f23640d8c46370b542a1e4e1ac68/eval.py) | minimum, after a sort |

In `Mapper-Optimization`, one call compares a subset of the points with the full
set. The distance is 0, so every point of the subset ties. The indices of the pair then
come from the shuffle.

### The global RNG

No use depends on the global RNG through this function. The function cannot
use it. With `None`, it makes a fresh RNG. It does not accept the global RNG as
an argument:

```{code-cell} ipython3
u, v = next(corpus(4))
rows = []
for passed in ({}, {'seed': None}, {'rng': None}, {'seed': np.random},
               {'seed': np.random.mtrand._rand}, {'rng': np.random}):
    np.random.seed(1)
    try:
        directed_hausdorff(u, v, **passed)
        result = 'works'
    except TypeError:
        result = 'TypeError'
    advanced = np.random.random_sample() != np.random.RandomState(1).random_sample()
    assert not advanced
    rows.append({'argument': str({k: getattr(a, '__name__', str(a)) for k, a in passed.items()}),
                 'result': result, 'global RNG advanced': advanced})
pd.DataFrame(rows)
```

Of the 1980 files, 188 call `np.random.seed`. A call in them that omits the
seed can get the false warning in [](#sec-hd-warning).

These results favor the option to keep the legacy shuffle for the default. It is
the only option in [](#sec-hd-cost) that changes no result of a call that omits
`rng`.

+++

## Summary

- The default `rng=0` makes a `RandomState`. An explicit `rng=0` makes a
  `Generator`. The two shuffle the points differently.
- The shuffle does not change the distance. It can change the returned pair,
  only when more than one pair gives the distance.
- The paper does not define a rule for ties, because it returns only the
  distance. The rule is SciPy's.
- After the transition, a call that omits `rng` can return a different tied
  pair, if the function converts its default with `default_rng`.
- The global RNG warning does not describe this change.
- Most public code uses only the distance. Some code uses the pair, and four
  repositories have expected values that depend on a tie.

### Limits

- The notebook runs on the SciPy version printed in the setup. That version
  does not emit the warning. [](#sec-hd-warning) applies the decorator with the
  `end_version` of `main`.
- All inputs have 15 points in each set, in 2D.
- A tie means equal squared distances in floating point. Distances that are
  equal in exact arithmetic can differ after rounding.
- The number of distances is not a time. The predictable search also compares
  indices, and its speed in Cython is not measured.
- The survey covers code that GitHub indexes, in Python files and notebooks. For
  one range of file sizes, it got at most 300 of about 3460 matches. These appear
  to be mostly copies of a SciPy file that mentions `directed_hausdorff`.
- The survey reads the code near each call. It does not run the projects, or
  follow a result into other files.
