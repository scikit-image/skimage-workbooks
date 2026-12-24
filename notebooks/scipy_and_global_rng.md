---
title: 'SciPy and the NumPy global RNG: which transition warnings are false'
date: '2026-12-22'
kernelspec:
  display_name: Python 3 (ipykernel)
  language: python
  name: python3
---

:::{related}
https://github.com/scipy/scipy/pull/27342 | Adds an option to `_transition_to_rng` so that `kmeans` and `kmeans2` do not warn when they do not use the global RNG
https://github.com/scipy/scipy/pull/27342#issuecomment-7930397478 | Asks for an audit of other functions that need the option; answered in [](#sec-corpus) and [](#sec-predicates)
https://github.com/scipy/scipy/pull/27342#issuecomment-7940876049 | Agrees to put the other functions in a follow-up PR
https://github.com/scikit-image/scikit-image/actions/runs/50694433388/job/156429431819 | scikit-image pre-release CI job that fails on the `kmeans2` warning
:::

:::{changelog}
2026-12-24 | claude-code:claude-opus-5-6 | Test whether a helper can wrongly return False, in [](#sec-false-safe), record checks of the SciPy helpers during SciPy's own tests and with random arguments, and accept any case for the `svds` solver name
2026-12-23 | claude-code:claude-opus-5-6 | Move the caveat on `directed_hausdorff` to [its own workbook](on_directed_hausdorff_rng.md), and recommend a helper for that function instead of a check in the decorator
2026-12-22 | claude-code:claude-opus-5-6 | Test all 26 decorated functions and count them by group, show the warning for `kmeans2`, and correct or measure claims that had no evidence
2026-12-22 | claude-code:claude-opus-5-5, claude-code:claude-opus-5-6 | Separate verdicts from diagnoses, check the verdicts, compare results with a tolerance and over more seeds, and explain the draws that do not change the output and why the decorator must stay
2026-12-22 | claude-code:claude-opus-5-5 | Create workbook
:::

From SciPy 2.0, many SciPy functions warn when NumPy's global random number
generator (RNG) was seeded with `np.random.seed`, and the caller passed no
`rng`. The warning says that the function "will no longer use the global
RNG". This notebook finds the calls where that warning is false, because the
call does not use the global RNG now.

"Global RNG" means the `RandomState` instance behind the `np.random`
functions, which `np.random.seed` seeds. "Fresh RNG" means a new
`Generator` made from operating-system entropy.

Each call gets one of four verdicts. A verdict is an observation, from
repeated runs and a check of the global RNG state. Each observation is a
heuristic for a diagnosis, which a later section checks:

| Verdict (observation) | Diagnosis | Warning | Diagnosis checked in |
| --- | --- | --- | --- |
| output depends on global seed | uses the global RNG | correct | [](#sec-corpus) |
| output unchanged, advances global RNG | draws from the global RNG; later `np.random` draws change | correct | [](#sec-check-advances), [](#sec-why-advance) |
| output varies with fixed global seed | uses a fresh RNG, not the global RNG | false | [](#sec-check-fresh), [](#sec-check-origin) |
| output unchanged, global RNG untouched | does not use the global RNG | false | [](#sec-check-untouched) |

A verdict describes one call. [](#sec-summary) groups the functions by the
verdicts of their calls.

## Setup

```{code-cell} ipython3
import ast
import inspect
import itertools
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
```

```{code-cell} ipython3
# The functions under test.
from scipy import interpolate, optimize, sparse, stats
from scipy.cluster.vq import kmeans, kmeans2
from scipy.linalg import clarkson_woodruff_transform
from scipy.sparse.linalg import svds
from scipy.spatial.distance import directed_hausdorff
from scipy.spatial.transform import Rotation
from scipy.stats import qmc
```

```{code-cell} ipython3
# Private SciPy code that the notebook inspects.
import scipy.sparse.linalg._eigen._svds as svds_module
import scipy.sparse.linalg._svdp as svdp_module
from scipy._lib._array_api import xp_size
from scipy._lib._util import _transition_to_rng
from scipy._lib._util import check_random_state as util_check_random_state
from scipy.stats._qmc import check_random_state as qmc_check_random_state
```

```{code-cell} ipython3
print('SciPy', scipy.__version__, '| NumPy', np.__version__)
```

(sec-helpers)=
## Helpers

```{code-cell} ipython3
def global_state():
    """Return the state of NumPy's global RNG, as a comparable tuple."""
    kind, keys, pos, has_gauss, cached = np.random.get_state()
    return kind, keys.tobytes(), pos, has_gauss, cached


def as_vector(result):
    """Return a 1-D float array that summarizes a SciPy result."""
    if isinstance(result, tuple):
        return np.concatenate([as_vector(r) for r in result])
    for name in ('pvalue', 'first_order', 'confidence_interval', 'x'):
        value = getattr(result, name, None)
        if value is not None and not callable(value):
            return as_vector(tuple(value) if isinstance(value, tuple) else value)
    if hasattr(result, 'as_matrix'):
        return np.ravel(result.as_matrix())
    if sparse.issparse(result):
        return np.ravel(result.toarray())
    if callable(result):
        return np.ravel(result(np.linspace(0, 1, 7)))
    return np.ravel(np.asarray(result, dtype=float))


def run_seeded(call, seed):
    """Seed the global RNG, run `call`; return result vector and if it drew."""
    np.random.seed(seed)
    before = global_state()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = as_vector(call())
    return result, global_state() != before


def same(a, b):
    """True if two result vectors are equal, apart from rounding error."""
    return a.shape == b.shape and np.allclose(a, b, rtol=1e-10, atol=1e-12, equal_nan=True)
```

The classification runs each call twice with global seed 1234, and once with
each of 10 other seeds. It also records whether the call changes the state of
the global RNG. With more seeds, it is less likely that a result that depends
on the seed is the same for all of them by chance.

```{code-cell} ipython3
DEPENDS = 'output depends on global seed'
ADVANCES = 'output unchanged, advances global RNG'
VARIES = 'output varies with fixed global seed'
UNTOUCHED = 'output unchanged, global RNG untouched'
OTHER_SEEDS = range(10)


def classify(call):
    """Classify how `call` uses randomness; see the table below."""
    first, draws = run_seeded(call, 1234)
    again, _ = run_seeded(call, 1234)
    if not same(first, again):
        return draws, VARIES
    if not all(same(first, run_seeded(call, seed)[0]) for seed in OTHER_SEEDS):
        return draws, DEPENDS
    if draws:
        return draws, ADVANCES
    return draws, UNTOUCHED


def uses_global(verdict):
    """True if a verdict from `classify` means the call uses the global RNG."""
    return verdict in (DEPENDS, ADVANCES)
```

The table gives the rule for each verdict in the introduction:

| Verdict | Same seed twice | Other seeds | Draws from global RNG | Global seed matters now |
| --- | --- | --- | --- | --- |
| output varies with fixed global seed | different | (any) | (any) | no |
| output depends on global seed | same | different | (any) | yes |
| output unchanged, advances global RNG | same | same | yes | yes: later `np.random` draws change |
| output unchanged, global RNG untouched | same | same | no | no |

The introduction uses these names. Check that the classifier gives the same
four:

```{code-cell} ipython3
introduction_verdicts = {
    'output depends on global seed',
    'output unchanged, advances global RNG',
    'output varies with fixed global seed',
    'output unchanged, global RNG untouched',
}
assert {DEPENDS, ADVANCES, VARIES, UNTOUCHED} == introduction_verdicts
```

A transition warning is false for the verdicts "output varies with fixed
global seed" and "output unchanged, global RNG untouched". The call does not
use the global RNG now, so the removal of the global RNG cannot change it.

+++

## The problem

A pseudorandom number generator makes a sequence of numbers from an internal
[state](https://en.wikipedia.org/wiki/Pseudorandom_number_generator). Each
draw advances the state. A seed sets the state, so the same seed gives the same
sequence. NumPy keeps one global RNG for its
[legacy functions](https://numpy.org/doc/stable/reference/random/legacy.html),
such as `np.random.random`. All code in the process shares it.

SPEC 7 recommends that libraries use an `rng` keyword, and avoid "the use of
global state" [@spec0007]. The SciPy decorator `_transition_to_rng` makes this
change in steps. It accepts the old argument names (`seed` or `random_state`),
and warns about behavior that will change.

`_transition_to_rng` decides whether to warn from the arguments alone. It
warns if the global RNG was seeded, the caller passed no `rng` (or old-style
`seed` / `random_state`), and `end_version` is set. It does not run the
function first. A function that never touches a random number warns:

```{code-cell} ipython3
@_transition_to_rng('seed', end_version='2.4.0', replace_doc=False)
def no_randomness(x, *, rng=None):
    return x


np.random.seed(0)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter('always')
    no_randomness(1)
for message in caught:
    print(f'{message.category.__name__}: {str(message.message)[:110]}')
```

In the installed SciPy, `end_version` has this default:

```{code-cell} ipython3
print('default:', inspect.signature(_transition_to_rng).parameters['end_version'].default)
```

With `None`, the decorator does not warn:

```{code-cell} ipython3
@_transition_to_rng('seed', replace_doc=False)
def no_randomness_default(x, *, rng=None):
    return x


np.random.seed(0)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter('always')
    no_randomness_default(1)
len(caught)
```

On SciPy `main` (2.0 and later) the default is `"2.4.0"` [@scipy-util-main].
Apply the decorator to `kmeans2` with that value, to get the behavior of
`main`. Pass an array of initial centroids, so that `kmeans2` does not choose
them at random:

```{code-cell} ipython3
kmeans2_main = _transition_to_rng('seed', end_version='2.4.0')(inspect.unwrap(kmeans2))
points = np.random.default_rng(0).random((20, 2))
centroids = []
for seed in range(3):
    np.random.seed(seed)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        centroids.append(kmeans2_main(points, points[:3])[0])
    print('seed', seed, '| warnings:', [m.category.__name__ for m in caught],
          '| same centroids as seed 0:', np.array_equal(centroids[0], centroids[-1]))
```

`kmeans2` warns that its use of the global RNG will stop, but the global seed
does not change its result.

+++

## Two `check_random_state` functions

Most of the decorated functions turn `rng=None` into an RNG with a
`check_random_state` function. SciPy has two, and they disagree on `None`. The one in
`scipy._lib._util` returns the global RNG:

```{code-cell} ipython3
util_check_random_state(None) is np.random.mtrand._rand
```

The one in `scipy.stats._qmc` returns a fresh `Generator` on each call:

```{code-cell} ipython3
first = qmc_check_random_state(None)
second = qmc_check_random_state(None)
print(type(first).__name__, '| same object:', first is second,
      '| same numbers:', first.random() == second.random())
```

A function that gets its RNG only from the `_qmc` version does not use the
global RNG when the caller passes no `rng`. Check which modules use it:

```{code-cell} ipython3
modules = {
    'scipy.cluster.vq._vq_impl': scipy.cluster.vq._vq_impl,
    'scipy.stats._qmc': stats._qmc,
    'scipy.stats._multicomp': stats._multicomp,
    'scipy.stats._sensitivity_analysis': stats._sensitivity_analysis,
}
for name, module in modules.items():
    print(f'{name:36s}', module.check_random_state is qmc_check_random_state)
```

`cluster.vq._vq_impl` holds `kmeans` and `kmeans2`, and uses the
`scipy._lib._util` version. `stats._multicomp` holds `dunnett`.
`stats._sensitivity_analysis` holds `sobol_indices`. `stats._qmc` holds the
QMC engines.

+++

(sec-finding)=
## Finding the functions and the cases

The functions to test are those that `_transition_to_rng` decorates. Find
them by parsing the source of the installed SciPy. For each, record the
default of its `rng` parameter, and which `check_random_state` its module
uses.

```{code-cell} ipython3
def is_named_call(node, name):
    """True if `node` calls a function or method called `name`."""
    func = node.func if isinstance(node, ast.Call) else None
    return func is not None and getattr(func, 'id', getattr(func, 'attr', None)) == name


def find_decorated(root):
    """Yield (path, module tree, class or None, function) for decorated functions."""
    for path in sorted(root.rglob('*.py')):
        if 'tests' in path.parts:
            continue
        tree = ast.parse(path.read_text(encoding='utf-8'))
        for parent in ast.walk(tree):
            for node in ast.iter_child_nodes(parent):
                if isinstance(node, ast.FunctionDef) and any(
                        is_named_call(d, '_transition_to_rng') for d in node.decorator_list):
                    owner = parent if isinstance(parent, ast.ClassDef) else None
                    yield path, tree, owner, node


def name_of(owner, func):
    """The qualified name: a class for `__init__`, `Class.method` for a method."""
    if owner is None:
        return func.name
    return owner.name if func.name == '__init__' else f'{owner.name}.{func.name}'


def rng_default(func):
    """Return the default of the `rng` parameter, as source."""
    args = func.args
    positional = args.posonlyargs + args.args
    pairs = list(zip(positional[len(positional) - len(args.defaults):], args.defaults))
    pairs += [(a, d) for a, d in zip(args.kwonlyargs, args.kw_defaults) if d is not None]
    return next((ast.unparse(d) for a, d in pairs if a.arg == 'rng'), '(none)')


def crs_source(tree, path):
    """Which `check_random_state` a module defines or imports."""
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == 'check_random_state':
            return f'defined in {path.name}'
        if isinstance(node, ast.ImportFrom) and any(
                a.name == 'check_random_state' for a in node.names):
            return 'scipy.stats._qmc' if 'qmc' in (node.module or '') else 'scipy._lib._util'
    return '(none)'
```

Next, find where each function uses `rng`: a method call on it, such as
`rng.permutation`, or `rng` passed to another function. Record the `if`
conditions (the guards) that must hold for the code to reach each use. A
guard comes from an enclosing `if`, or from an earlier `if` whose body ends
with `return`. An earlier `if` that ends with `raise` is input validation,
so it is not a guard. Making the RNG with `check_random_state`, checking it
with `isinstance`, and passing it to an input-validation function (`_iv` in
the name, such as `_bootstrap_iv` or `_iv_dunnett`) do not count as uses.

```{code-cell} ipython3
NEGATED = {ast.Is: ast.IsNot, ast.IsNot: ast.Is, ast.Eq: ast.NotEq,
           ast.NotEq: ast.Eq, ast.In: ast.NotIn, ast.NotIn: ast.In}


def negate(test):
    """Return the source of `not test`, simplified for one comparison."""
    if (isinstance(test, ast.Compare) and len(test.ops) == 1
            and type(test.ops[0]) in NEGATED):
        return ast.unparse(ast.Compare(test.left, [NEGATED[type(test.ops[0])]()],
                                       test.comparators))
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        return ast.unparse(test.operand)
    return f'not ({ast.unparse(test)})'


def rng_uses(func):
    """Return (guards, use) for each use of `rng` in `func`."""
    names = {'rng'}  # also names made from it with check_random_state
    for node in ast.walk(func):
        if isinstance(node, ast.Assign) and is_named_call(node.value, 'check_random_state'):
            names |= {t.id for t in node.targets if isinstance(t, ast.Name)}
    uses = []

    def reads(value):
        return (isinstance(value, ast.Name) and value.id in names
                and isinstance(value.ctx, ast.Load))

    def visit_expr(node, guards):
        if is_named_call(node, 'check_random_state') or is_named_call(node, 'isinstance'):
            return
        if isinstance(node, ast.Call) and re.search(r'(^|_)iv(_|$)', ast.unparse(node.func)):
            return
        if isinstance(node, ast.Attribute) and reads(node.value):
            uses.append((guards, f'{node.value.id}.{node.attr}'))
            return
        if isinstance(node, ast.Call) and any(
                reads(a) for a in [*node.args, *(k.value for k in node.keywords)]):
            uses.append((guards, f'passed to {ast.unparse(node.func)}'))
        if isinstance(node, ast.Dict) and any(reads(v) for v in node.values):
            uses.append((guards, 'put in a dict of arguments'))
        if isinstance(node, (ast.Tuple, ast.List)) and any(reads(v) for v in node.elts):
            uses.append((guards, 'put in a tuple of arguments'))
        for child in ast.iter_child_nodes(node):
            visit_expr(child, guards)

    def visit_block(stmts, guards):
        for stmt in stmts:
            if isinstance(stmt, ast.If):
                visit_expr(stmt.test, guards)
                visit_block(stmt.body, guards + (ast.unparse(stmt.test),))
                visit_block(stmt.orelse, guards + (negate(stmt.test),))
                if stmt.body and isinstance(stmt.body[-1], ast.Return) and not stmt.orelse:
                    guards = guards + (negate(stmt.test),)
            elif isinstance(stmt, (ast.For, ast.While, ast.With, ast.Try)):
                for value in [getattr(stmt, 'iter', None), getattr(stmt, 'test', None),
                              *getattr(stmt, 'items', [])]:
                    if value is not None:
                        visit_expr(value, guards)
                for field in ('body', 'orelse', 'finalbody'):
                    visit_block(getattr(stmt, field, []), guards)
                for handler in getattr(stmt, 'handlers', []):
                    visit_block(handler.body, guards)
            elif isinstance(stmt, ast.FunctionDef):
                visit_block(stmt.body, guards)  # a closure can use `rng`
            elif not isinstance(stmt, ast.ClassDef):
                visit_expr(stmt, guards)

    visit_block(func.body, ())
    return uses


def show_guards(guards):
    """Join guards with `and`, adding parentheses around any `or`."""
    if not guards:
        return '(always)'
    return ' and '.join(f'({g})' if ' or ' in g else g for g in guards)
```

The table has one row for each use of `rng` in each decorated function:

```{code-cell} ipython3
scipy_root = Path(scipy.__file__).parent
records, found = [], []
for path, tree, owner, func in find_decorated(scipy_root):
    found.append((path.name, name_of(owner, func)))
    details = {'function': name_of(owner, func), 'file': path.name,
               'rng default': rng_default(func),
               'check_random_state': crs_source(tree, path)}
    for guards, use in dict.fromkeys(rng_uses(func)) or [((), '(no direct use)')]:
        records.append({**details, 'use': use, 'guard': show_guards(guards)})
pd.set_option('display.max_colwidth', 120)
uses_table = pd.DataFrame(records)
print(len(found), 'decorated functions')
uses_table
```

The table gives three things to test:

- A function whose module uses the `_qmc` `check_random_state` gets a fresh
  RNG for `rng=None` (see the previous section). Test that the global seed
  does not change its results.
- A function whose `rng` default is not `None` does not use the global RNG
  when the caller does not pass `rng`.
- A guard that depends on the arguments gives two cases: one call where the
  guard is true, and one where it is false.

Some uses pass `rng` to another function, or keep it for a later method. For
these, the code that decides whether to draw is in that other function. This
code was read by hand, to choose the cases:

| Function | Other code read by hand | Decision found there |
| --- | --- | --- |
| `svds` | `_svdp` (PROPACK) | always draws an integer state, `v0` or not |
| `basinhopping` | `Metropolis`, the main loop | draws once per iteration, so not when `niter=0` |
| `bootstrap` | `_bootstrap_resample` | draws `n_resamples` resamples, so not when `n_resamples=0` |
| `permutation_test` | `_calculate_null_both`, `_calculate_null_pairings`, `_calculate_null_samples` | exact test, with no draws, when all permutations fit in `n_resamples` |
| QMC engines | `QMCEngine._initialize`, the `random` methods | scrambling, `'random-cd'` optimization, Latin hypercube draws |
| `dunnett` | `_pvalue_dunnett` | multivariate *t* integration with the fresh RNG |
| `kmeans`, `kmeans2` | `_kpoints`, the `minit` methods | random starting centroids |

No cell here replicates that reading.

+++

## The classifier on three known cases

Check the classifier on three functions whose behavior is known by
construction:

```{code-cell} ipython3
toys = {
    'uses global RNG': lambda: util_check_random_state(None).random(3),
    'uses fresh RNG': lambda: qmc_check_random_state(None).random(3),
    'uses no RNG': lambda: np.arange(3.0),
}
pd.DataFrame(
    [(name, *classify(call)) for name, call in toys.items()],
    columns=['toy', 'draws', 'verdict'],
)
```

+++

## Cases

Each case is a function, its positional and keyword arguments, and an
optional step to apply to the result, such as drawing samples from a QMC
engine. The cases follow from [](#sec-finding): calls for each way of each
guard that depends on the arguments, and calls that reach each decision in the
code read by hand. The arguments use fixed data, made once here, so that the
data cannot change a result.

```{code-cell} ipython3
g = np.random.default_rng(0)
A = sparse.random_array((30, 20), density=0.3, rng=1)
v0_20, v0_30 = g.random(20), g.random(30)
x6 = np.linspace(0, 1, 6)
wi6 = interpolate.BarycentricInterpolator(x6, x6**2, rng=0).wi
u10, v8 = np.arange(20.0).reshape(10, 2), np.arange(16.0).reshape(8, 2)
two5, two4, two30 = (g.random(5), g.random(5)), (g.random(4), g.random(4)), (g.random(30), g.random(30))
one5 = (g.random(5) - 0.5,)
t6, c6, d20 = g.random(6), g.random(6), g.random(20)
boot_prev = stats.bootstrap((d20,), np.mean, n_resamples=50, rng=5)
init10, m20 = g.random((10, 2)) * 2, g.random((20, 3))
data20, cent3 = g.random((20, 2)), g.random((3, 2))
f_dict = {'f_A': np.arange(8.0)[None], 'f_B': np.arange(8.0)[None][:, ::-1],
          'f_AB': np.stack([np.arange(8.0)[None]] * 2)}
rosen, rosen_der, x0 = optimize.rosen, optimize.rosen_der, np.array([1.5, -1.5])


def diff_means(a, b, axis):
    return np.mean(a, axis) - np.mean(b, axis)


def mean_stat(a, axis):
    return np.mean(a, axis)


def sample8(engine):
    return engine.random(8)


def sum_of_terms(x):
    """A callable with two inputs, for `sobol_indices`."""
    return x[0] + 2 * x[1] ** 2


def fixed_step(x):
    """A step for `basinhopping` that uses no RNG."""
    return x + 0.1


class MinimalEngine(qmc.QMCEngine):
    """The smallest `QMCEngine`. The base class is abstract, so test a subclass."""

    def __init__(self, d):
        super().__init__(d)

    def _random(self, n=1, *, workers=1):
        return self.rng.random((n, self.d))


def tested_function(func):
    """Return the SciPy function that a case tests."""
    return qmc.QMCEngine if func is MinimalEngine else func


def case_name(func):
    """Return the name of the SciPy function that a case tests."""
    return tested_function(func).__qualname__


class Make:
    """An argument value to build afresh for each call, such as an engine."""

    def __init__(self, factory):
        self.factory = factory


def resolve(kwargs):
    """Return `kwargs` with each `Make` value built."""
    return {k: v.factory() if isinstance(v, Make) else v for k, v in kwargs.items()}
```

```{code-cell} ipython3
# (function, description, args, kwargs, post-processing)
cases = [
    (kmeans, 'k = 3', (data20, 3), {}, None),
    (kmeans, 'k = centroids', (data20, cent3), {}, None),
    (kmeans2, 'k = 3', (data20, 3), {'minit': 'points'}, None),
    (kmeans2, 'k = centroids', (data20, cent3), {}, None),
    (kmeans2, "1-D data, one centroid, minit='matrix'", (data20[:, 0], cent3[:1, 0]), {'minit': 'matrix'}, None),
    (optimize.check_grad, "direction='all'", (rosen, rosen_der, x0), {}, None),
    (optimize.check_grad, "direction='random'", (rosen, rosen_der, x0), {'direction': 'random'}, None),
    (directed_hausdorff, 'rng not passed', (u10, v8), {}, None),
    (interpolate.BarycentricInterpolator, 'wi given', (x6, x6**2), {'wi': wi6}, None),
    (interpolate.BarycentricInterpolator, 'no wi', (x6, x6**2), {}, None),
    (svds, 'arpack, v0 given', (A,), {'k': 2, 'v0': v0_20}, None),
    (svds, 'arpack, no v0', (A,), {'k': 2}, None),
    (svds, 'lobpcg, k=1, v0 given', (A,), {'k': 1, 'v0': v0_20, 'solver': 'lobpcg'}, None),
    (svds, 'lobpcg, k=1, no v0', (A,), {'k': 1, 'solver': 'lobpcg'}, None),
    (svds, 'lobpcg, k=2, v0 given', (A,), {'k': 2, 'v0': v0_20, 'solver': 'lobpcg'}, None),
    (svds, 'propack, v0 given', (A,), {'k': 2, 'v0': v0_30, 'solver': 'propack'}, None),
    (svds, 'propack, no v0', (A,), {'k': 2, 'solver': 'propack'}, None),
    (qmc.Sobol, 'scramble=False', (), {'d': 2, 'scramble': False}, sample8),
    (qmc.Sobol, "scramble=False, 'lloyd'", (), {'d': 2, 'scramble': False, 'optimization': 'lloyd'}, sample8),
    (qmc.Sobol, "scramble=False, 'random-cd'", (), {'d': 2, 'scramble': False, 'optimization': 'random-cd'}, sample8),
    (qmc.Sobol, 'scramble=True', (), {'d': 2}, sample8),
    (qmc.Halton, 'scramble=False', (), {'d': 2, 'scramble': False}, sample8),
    (qmc.LatinHypercube, 'scramble=False', (), {'d': 2, 'scramble': False}, sample8),
    (qmc.MultivariateNormalQMC, 'engine given', (np.zeros(2), np.eye(2)), {'engine': Make(lambda: qmc.Sobol(d=2, scramble=False, rng=0))}, sample8),
    (qmc.MultivariateNormalQMC, 'no engine', (np.zeros(2), np.eye(2)), {}, sample8),
    (qmc.MultinomialQMC, 'engine given', ([0.5, 0.5], 10), {'engine': Make(lambda: qmc.Sobol(d=1, scramble=False, rng=0))}, sample8),
    (qmc.MultinomialQMC, 'no engine', ([0.5, 0.5], 10), {}, sample8),
    (MinimalEngine, 'minimal subclass', (2,), {}, sample8),
    (qmc.PoissonDisk, 'radius=0.2', (), {'d': 2, 'radius': 0.2}, sample8),
    (stats.sobol_indices, 'func is callable', (), {'func': sum_of_terms, 'n': 64, 'dists': [stats.uniform(), stats.uniform()]}, None),
    (stats.sobol_indices, 'func is a dict', (), {'func': f_dict, 'n': 8}, None),
    (stats.dunnett, 'one treatment', (t6,), {'control': c6}, None),
    (stats.permutation_test, 'independent, n=5 (exact)', (two5, diff_means), {}, None),
    (stats.permutation_test, 'independent, n=30', (two30, diff_means), {'n_resamples': 99}, None),
    (stats.permutation_test, 'pairings, n=4 (exact)', (two4, diff_means), {'permutation_type': 'pairings'}, None),
    (stats.permutation_test, 'one sample, sign flips, n=5 (exact)', (one5, mean_stat), {'permutation_type': 'samples'}, None),
    (stats.bootstrap, 'n_resamples=50', ((d20,), np.mean), {'n_resamples': 50}, None),
    (stats.bootstrap, 'n_resamples=0, bootstrap_result', ((d20,), np.mean), {'n_resamples': 0, 'bootstrap_result': boot_prev}, None),
    (stats.goodness_of_fit, 'n_mc_samples=50', (stats.norm, d20), {'n_mc_samples': 50}, lambda r: r.pvalue),
    (optimize.basinhopping, 'niter=0', (rosen, [1.2, 1.1]), {'niter': 0}, None),
    (optimize.basinhopping, 'niter=3', (rosen, [1.2, 1.1]), {'niter': 3}, None),
    (optimize.basinhopping, 'niter=3, take_step given', (rosen, [1.2, 1.1]), {'niter': 3, 'take_step': fixed_step}, None),
    (optimize.differential_evolution, 'init array', (rosen, [(0, 2)] * 2), {'init': init10, 'maxiter': 3, 'polish': False}, None),
    (optimize.dual_annealing, 'maxiter=2', (rosen, [(0, 2)] * 2), {'maxiter': 2, 'no_local_search': True}, None),
    (sparse.random_array, 'density=0', ((5, 5),), {'density': 0.0}, None),
    (sparse.random_array, 'density=0.2', ((10, 10),), {'density': 0.2}, None),
    (sparse.random, 'density=0.2', (10, 10), {'density': 0.2}, None),
    (sparse.rand, 'density=0.2', (10, 10), {'density': 0.2}, None),
    (Rotation.random, 'default', (), {}, None),
    (clarkson_woodruff_transform, 'sketch_size=5', (m20, 5), {}, None),
]


def as_call(func, args, kwargs, post):
    """Return a no-argument function that runs one case."""
    if post is None:
        return lambda: func(*args, **resolve(kwargs))
    return lambda: post(func(*args, **resolve(kwargs)))
```

(sec-corpus)=
## Which calls use the global RNG

"False warning" means that the call warns on SciPy `main`, and does not use the
global RNG:

```{code-cell} ipython3
rows = []
for func, description, args, kwargs, post in cases:
    draws, verdict = classify(as_call(func, args, kwargs, post))
    rows.append({'function': case_name(func), 'case': description,
                 'draws': draws, 'verdict': verdict})
results = pd.DataFrame(rows)
results['false warning'] = ~results['verdict'].map(uses_global)
results
```

```{code-cell} ipython3
results['verdict'].value_counts()
```

```{code-cell} ipython3
print(f"{results['false warning'].sum()} of {len(results)} calls would warn falsely, in "
      f"{results.loc[results['false warning'], 'function'].nunique()} of "
      f"{results['function'].nunique()} functions")
```

This proportion depends on the choice of cases. It does not estimate how often
user code gets a false warning.

### Notes on the cases

The calls with verdict "output varies with fixed global seed" are QMC engines
that draw random numbers (scrambling, `'random-cd'` optimization, Latin
hypercube and Poisson disk sampling), `dunnett`, and `sobol_indices` when
`func` is callable. They get their RNG from the `_qmc`
`check_random_state`. With the same global seed, they give different results.
The global seed has no effect on them now.

`MultinomialQMC` without an engine shows as "output unchanged, global RNG
untouched", but it makes a scrambled `Sobol` engine, which holds a fresh
`Generator`. Its counts did not change between the runs, so the classifier
cannot see the RNG:

```{code-cell} ipython3
engine = qmc.MultinomialQMC([0.5, 0.5], 10).engine
print(type(engine).__name__, '| scramble:', engine.scramble,
      '| RNG:', type(engine.rng).__name__,
      '| is the global RNG:', engine.rng is np.random.mtrand._rand)
```

`directed_hausdorff` has a default of `rng=0`. A call that does not pass
`rng` uses the seed 0, not the global RNG.

`svds` uses `v0` with the
`lobpcg` solver only when `k == 1`:

```{code-cell} ipython3
[line.strip() for line in inspect.getsource(svds_module.svds).splitlines()
 if 'k == 1 and v0' in line]
```

With the `propack` solver, `svds` passes the RNG to `_svdp`, which always
draws an integer state for the compiled PROPACK code, whether or not `v0` is
given:

```{code-cell} ipython3
[line.strip() for line in inspect.getsource(svdp_module._svdp).splitlines()
 if 'rng.integers' in line or 'rng_state' in line]
```

(sec-checks)=
## Checking the verdicts

(sec-check-fresh)=
### Do the fresh-RNG calls hide a use of the global RNG?

The classifier gives "output varies with fixed global seed" as soon as two
runs with the same global seed give different results. A call that uses a
fresh RNG and also depends on the global RNG would get the same verdict,
because the fresh RNG hides the effect of the global seed. Other
nondeterminism, such as threading, would also give this verdict. The
classifier compares results with a tolerance (`same`, in [](#sec-helpers)), so
that rounding error does not.

To test this, make the fresh RNG deterministic. The `_qmc`
`check_random_state` calls `np.random.default_rng(None)` at call time, so
replace `np.random.default_rng` with a function that uses a fixed seed for
`None`, and run the classification again:

```{code-cell} ipython3
real_default_rng = np.random.default_rng


def fixed_default_rng(seed=None, *args, **kwargs):
    """`np.random.default_rng`, with a fixed seed in place of OS entropy for None."""
    return real_default_rng(20261222 if seed is None else seed, *args, **kwargs)


fresh_rows = []
np.random.default_rng = fixed_default_rng
try:
    for i in results.index[results['verdict'] == VARIES]:
        func, description, args, kwargs, post = cases[i]
        draws, verdict = classify(as_call(func, args, kwargs, post))
        fresh_rows.append({'function': case_name(func), 'case': description,
                           'draws': draws, 'verdict with fixed fresh RNG': verdict})
finally:
    np.random.default_rng = real_default_rng
pd.DataFrame(fresh_rows)
```

With the fresh RNG fixed, each call gives the same result for the same global
seed, and the same result for the other global seeds ("output unchanged,
global RNG untouched"). The global RNG has no effect on these calls.

The replacement covers only `np.random.default_rng`. Code that makes a fresh
RNG in another way, for example with `np.random.RandomState(None)`, is not
covered. Each call is reproducible with the replacement, so none of them has
another source of variation.

(sec-check-origin)=
### Where do the fresh RNGs come from?

Record each call of `np.random.default_rng(None)` during each case, with the
file and function that made it. A call from `wrapper` in
`scipy/_lib/_util.py` comes from the `_transition_to_rng` decorator: the
decorator turns an `rng=None` keyword into `np.random.default_rng(None)`. Any
other caller is in code that the function runs.

```{code-cell} ipython3
fresh_rngs = []


def recording_default_rng(seed=None, *args, **kwargs):
    """`np.random.default_rng`, recording the caller of each `default_rng(None)`."""
    if seed is None:
        caller = sys._getframe(1).f_code
        fresh_rngs.append(f'{Path(caller.co_filename).name}:{caller.co_name}')
    return real_default_rng(seed, *args, **kwargs)


origin_rows = []
np.random.default_rng = recording_default_rng
try:
    for (func, description, args, kwargs, post), verdict in zip(cases, results['verdict']):
        fresh_rngs.clear()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            as_call(func, args, kwargs, post)()
        if fresh_rngs:
            origin_rows.append({
                'function': case_name(func), 'case': description, 'verdict': verdict,
                'by decorator': sum(c == '_util.py:wrapper' for c in fresh_rngs),
                'in function code': ', '.join(c for c in fresh_rngs if c != '_util.py:wrapper') or '-'})
finally:
    np.random.default_rng = real_default_rng
origins = pd.DataFrame(origin_rows)
origins
```

```{code-cell} ipython3
varies = origins[origins['verdict'] == VARIES]
print(f"{(results['verdict'] == VARIES).sum()} calls vary with a fixed global seed; "
      f"{len(varies)} of them create a fresh RNG: "
      f"{int((varies['by decorator'] > 0).sum())} through the decorator, "
      f"{int((varies['in function code'] != '-').sum())} in the function's code")
# The text below depends on this.
assert len(varies) == (results['verdict'] == VARIES).sum()
```

Each call that varies with a fixed global seed creates a fresh RNG, and the
check above shows that the fresh RNG is the source of the variation. The
decorator creates it when one decorated function calls another with
`rng=None`, as `MultivariateNormalQMC` does with `Sobol`.

Other calls create a fresh RNG, but their output does not vary: for example
`Sobol(scramble=False)`, and `svds`, whose `eigsh` call (in `arpack.py`) makes
one. Thus a fresh RNG in the table is not evidence that the output is random.

(sec-check-untouched)=
### Do the untouched calls advance the global RNG?

The classifier records the global RNG state for one seed only. A call could
draw for other seeds, or its output could change for a seed that the
classifier did not use. Run each call with the verdict "output unchanged,
global RNG untouched" for 30 new seeds:

```{code-cell} ipython3
untouched_rows = []
for i in results.index[results['verdict'] == UNTOUCHED]:
    func, description, args, kwargs, post = cases[i]
    runs = [run_seeded(as_call(func, args, kwargs, post), seed) for seed in range(100, 130)]
    untouched_rows.append({
        'function': case_name(func), 'case': description,
        'seeds that change the state': sum(draws for _, draws in runs),
        'seeds that change the output': sum(not same(runs[0][0], out) for out, _ in runs)})
untouched = pd.DataFrame(untouched_rows)
untouched
```

```{code-cell} ipython3
changed = untouched[['seeds that change the state', 'seeds that change the output']]
# The text below depends on this.
assert (changed == 0).all(axis=None)
print(f'{len(untouched)} calls, 30 seeds each: no change of state or output')
```

A copy of the global RNG would not change the state, but it would change the
output. The table excludes that too, for these calls.

(sec-check-advances)=
### Why a call that draws needs a warning

The calls with the verdict "output unchanged, advances global RNG" draw from the
global RNG, but their results did not change with the global seed. Their
warnings are still correct, because each draw advances the global RNG. After
SciPy stops using the global RNG, the user's later `np.random` calls give
different numbers. Show this for each of these calls:

```{code-cell} ipython3
def next_global_draw(call):
    """Seed the global RNG, run `call` if given, and return the next draw."""
    np.random.seed(1234)
    if call is not None:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            call()
    return np.random.random()


without_call = next_global_draw(None)
side_rows = []
for i in results.index[results['verdict'] == ADVANCES]:
    func, description, args, kwargs, post = cases[i]
    after_call = next_global_draw(as_call(func, args, kwargs, post))
    side_rows.append({'function': case_name(func), 'case': description,
                      'next np.random.random()': after_call,
                      'same as without the call': after_call == without_call})
print('without the call:', without_call)
pd.DataFrame(side_rows)
```

For these calls, the change of state is the only evidence that the warning is
correct.

(sec-why-advance)=
### Why do these calls draw, if the output does not change?

Measure the largest change in the output over 30 global seeds, for each call
with the verdict "output unchanged, advances global RNG". Add two calls with
different inputs: `svds` with the `propack` solver, for a matrix of rank 2,
when the caller asks for 4 singular values; and `basinhopping` for a function
with several minima.

```{code-cell} ipython3
def largest_change(call, n_seeds=30):
    """Largest absolute change in the output of `call` over global seeds."""
    outputs = [run_seeded(call, seed)[0] for seed in range(n_seeds)]
    return max((np.abs(out - outputs[0]).max(initial=0) for out in outputs), default=0)


rank2 = sparse.csr_array(np.outer(g.random(30), g.random(20))
                         + np.outer(g.random(30), g.random(20)))
advancing = [cases[i] for i in results.index[results['verdict'] == ADVANCES]]
# The text below explains these functions.
assert {case_name(func) for func, *_ in advancing} == {
    'BarycentricInterpolator', 'svds', 'random_array', 'basinhopping'}


def several_minima(x):
    """A function of one variable with several local minima."""
    return np.cos(14.5 * x[0] - 0.3) + (x[0] + 0.2) * x[0]


advancing += [
    (svds, 'ADDED: propack, v0 given, rank 2, k=4', (rank2,),
     {'k': 4, 'v0': v0_30, 'solver': 'propack'}, None),
    (optimize.basinhopping, 'ADDED: niter=3, several minima', (several_minima, [1.0]),
     {'niter': 3}, None)]
changes = pd.DataFrame([
    {'function': case_name(func), 'case': description,
     'largest change': f'{largest_change(as_call(func, args, kwargs, post)):.1e}'}
    for func, description, args, kwargs, post in advancing])
changes
```

The reasons for the draws are different:

- **`svds`, `arpack`, no `v0`.** The draw makes the starting vector. The
  solver converges to the same answer from each starting vector, apart from
  rounding error.
- **`svds`, `propack`, `v0` given.** The draw seeds the RNG inside the compiled
  PROPACK code. PROPACK uses that RNG only if it needs a new random vector
  during the calculation. For the rank 2 matrix, it does, and the output
  changes. SciPy must supply the seed before it knows if PROPACK needs it.
- **`basinhopping`, `niter=3`.** The draws make a random step from the current
  point, and decide whether to accept the step. With a `take_step` argument
  that uses no RNG, only the second type of draw remains. The function in the case table
  has one minimum, so each run finds the same minimum, and the output changes
  very little. For the function with several minima, the output changes.
- **`BarycentricInterpolator`, no `wi`.** The draw gives a random order for
  the factors of a product. A comment in the source cites
  [@berrut2004barycentric, p. 510] for this. The order prevents overflow and
  underflow for a large number of points. Here, it changes only the rounding
  error.
- **`random_array`, `density=0`.** The function chooses positions for the
  nonzero values with `choice(n, size=0, replace=False)`. For a legacy
  `RandomState`, this makes a permutation of all `n` positions, and keeps
  none.

Check the last reason. For a 5 by 5 array, `random_array` leaves the global
RNG in the same state as a permutation of 25 elements:

```{code-cell} ipython3
np.random.seed(0)
sparse.random_array((5, 5), density=0)
state_after_random_array = global_state()
np.random.seed(0)
np.random.permutation(25)
state_after_random_array == global_state()
```

For `propack` and `basinhopping`, the verdict "output unchanged" is a property
of the inputs in the case table, not of the function.

Two of the draws are not necessary. `random_array` can return an empty array
before it draws: the result has no nonzero values for any RNG.

`BarycentricInterpolator` needs a well-mixed order, not a random one. The cited
page recommends "a random or, better, van der Corput or Leja ordering". A
[van der Corput sequence](https://en.wikipedia.org/wiki/Van_der_Corput_sequence)
is deterministic. Calculate the weights for $n$ Chebyshev points
$x_0 \ldots x_{n-1}$, with the scaling that SciPy uses:

$$
w_i = \prod_{k \ne i} \frac{1}{s (x_i - x_k)}, \quad
s = \frac{4}{\max_k x_k - \min_k x_k}
$$

Multiply the factors in three orders, and count the weights that overflow or
underflow:

```{code-cell} ipython3
def failed_weights(x, order):
    """Number of points for which the product of factors is 0 or not finite."""
    scale, failed = 4 / np.ptp(x), 0
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        for i in range(len(x)):
            factors = scale * (x[i] - x[order])
            factors[order == i] = 1.0
            # `accumulate` multiplies strictly in order.
            product = np.multiply.accumulate(factors)[-1]
            failed += product == 0 or not np.isfinite(product)
    return failed


def van_der_corput_order(n):
    """Order of n indices from the base 2 van der Corput sequence."""
    return np.argsort(qmc.Halton(d=1, scramble=False).random(n)[:, 0], kind='stable')


order_rows = []
for n in (500, 1500, 2500):
    chebyshev = np.cos(np.pi * (np.arange(n) + 0.5) / n)
    order_rows.append({
        'points': n,
        'left to right': failed_weights(chebyshev, np.arange(n)),
        'random': failed_weights(chebyshev, np.random.default_rng(0).permutation(n)),
        'van der Corput': failed_weights(chebyshev, van_der_corput_order(n))})
orders = pd.DataFrame(order_rows)
# The text below depends on this.
assert (orders[['random', 'van der Corput']] == 0).all(axis=None)
assert orders['left to right'].iloc[-1] > 0
orders
```

From left to right, many weights fail for the larger numbers of points. With
the random order and with the van der Corput order, none fails. This is one
type of point set. It does not show that the two orders are equal for all
points. With a fixed order, the function would not need an RNG.

+++

(sec-predicates)=
## A `uses_global_rng` helper for each function

PR #27342 adds the argument `uses_global_rng` to `_transition_to_rng`. It is a function that
gets a dict of the call's arguments, defaults included, and returns whether
the call will use the global RNG. The decorator gives the global RNG warning
only if it returns True.

The `kmeans` and `kmeans2` helpers need the number of elements in `k`, which
can be a Python scalar, a sequence or an array. PR #27342 uses SciPy's
`xp_size` for arrays, so that the helper works with other array libraries,
and `np.size` for the rest:

```{code-cell} ipython3
def size(k):
    """Number of elements in `k`, as in PR #27342."""
    return xp_size(k) if hasattr(k, 'shape') else np.size(k)
```

These are the proposed helpers:

```{code-cell} ipython3
def never(args):
    return False


def always(args):
    return True


def svds_helper(args):
    if args['v0'] is None:
        return True
    solver = str(args['solver']).lower()  # `svds` accepts any case.
    return not (solver == 'arpack' or (solver == 'lobpcg' and args['k'] == 1))


helpers = {
    'kmeans': lambda a: size(a['k_or_guess']) == 1,
    'kmeans2': lambda a: a['minit'] != 'matrix' and size(a['k']) == 1,
    'check_grad': lambda a: a['direction'] == 'random',
    'directed_hausdorff': never,
    'BarycentricInterpolator': lambda a: a['wi'] is None,
    'svds': svds_helper,
    'Sobol': never, 'Halton': never, 'LatinHypercube': never,
    'PoissonDisk': never, 'QMCEngine': never,
    'MultivariateNormalQMC': never, 'MultinomialQMC': never,
    'sobol_indices': never, 'dunnett': never,
    'bootstrap': lambda a: a['n_resamples'] > 0,
    'basinhopping': lambda a: a['niter'] > 0,
    'goodness_of_fit': always, 'differential_evolution': always,
    'dual_annealing': always, 'random_array': always,
    'random': always, 'rand': always,
    'Rotation.random': always, 'clarkson_woodruff_transform': always,
}
```

There is no helper for `permutation_test`: it would have to repeat the
function's decision between an exact and a randomized test.

Each helper gets the same arguments that the decorator would bind. Compare
its answer with the measured verdict:

```{code-cell} ipython3
def bound_arguments(func, args, kwargs):
    """Bind a case's arguments to `func`'s signature, with defaults."""
    bound = inspect.signature(func).bind(*args, **resolve(kwargs))
    bound.apply_defaults()
    return bound.arguments


checks = []
for (func, description, args, kwargs, _), measured in zip(
        cases, results['verdict'].map(uses_global)):
    helper = helpers.get(case_name(func))
    predicted = None if helper is None else helper(bound_arguments(func, args, kwargs))
    checks.append({'function': case_name(func), 'case': description,
                   'measured': measured, 'helper': predicted,
                   'agree': None if predicted is None else predicted == measured})
checks = pd.DataFrame(checks)
checks
```

```{code-cell} ipython3
checked = checks.dropna(subset=['agree'])
print(f"helpers agree with the measurement for {int(checked['agree'].sum())} "
      f"of {len(checked)} calls; {len(checks) - len(checked)} calls have no helper")
```

`directed_hausdorff` never uses the global RNG, because its default is the seed
0. The decorator could test for this itself: if the default of `rng` is not
`None`, a call that does not pass `rng` cannot use the global RNG. But
`directed_hausdorff` is the only decorated function with such a default, so a
helper for that function is simpler:

```{code-cell} ipython3
not_none = uses_table.loc[uses_table['rng default'] != 'None', ['function', 'rng default']]
not_none = not_none.drop_duplicates()
assert not_none['function'].tolist() == ['directed_hausdorff']
not_none
```

+++

(sec-false-safe)=
## Can a helper wrongly return False?

A helper can be wrong in two ways. If it wrongly returns True, the user gets a
false warning. If it wrongly returns False, the user gets no warning about a
change in their results. The second error is worse.

The global RNG is reached through the functions in `np.random`, or through the
`check_random_state(None)` of `scipy._lib._util`. For each helper that can
return False, reading the code gives this reason that the call does not draw
from the global RNG:

| Function | Helper returns False when | Why the call does not use the global RNG |
| --- | --- | --- |
| QMC engines, `dunnett`, `sobol_indices` | always | the `_qmc` `check_random_state(None)` makes a fresh `Generator` |
| `directed_hausdorff` | always | the default is the seed 0, not `None` |
| `check_grad` | `direction` is not `'random'` | the draw is in the branch for `'random'` |
| `BarycentricInterpolator` | `wi` is given | the draw is a permutation, used to calculate the weights |
| `basinhopping` | `niter` is 0 | the draws are in the steps, and in the test that accepts a step |
| `bootstrap` | `n_resamples` is 0 | the draws are in the loop over resamples |
| `svds`, `lobpcg` | `v0` is given and `k` is 1 | the draw makes the starting block, and `v0` replaces it |
| `svds`, `arpack` | `v0` is given | the draw makes the starting vector, and `v0` replaces it; [](#sec-arpack-restart) discusses the restart |
| `kmeans`, `kmeans2` | the centroids are given | the draws choose the initial centroids |

### More combinations of arguments

[](#sec-corpus) tests a few calls for each function. Here, try to find a call
for which the helper returns False, but which changes the state of the global
RNG. This test does not compare results, so it is fast, and can use many more
calls. A call that raises an error counts too, because it can draw before the
error.

```{code-cell} ipython3
def advances_global(call):
    """Run `call`; return if it changed the global RNG state, and if it failed."""
    np.random.seed(1234)
    before = global_state()
    failed = False
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            call()
        except Exception:
            failed = True
    return global_state() != before, failed


def check_false(grid, helpers):
    """Run the calls in `grid` for which the helper returns False."""
    rows = []
    for func, args, kwargs, post in grid:
        name = case_name(func)
        if not helpers[name](bound_arguments(func, args, kwargs)):
            advanced, failed = advances_global(as_call(func, args, kwargs, post))
            rows.append((name, advanced, failed))
    rows = pd.DataFrame(rows, columns=['function', 'advances global RNG', 'raises error'])
    grouped = rows.groupby('function', sort=False)
    return grouped.sum().assign(calls=grouped.size())[
        ['calls', 'raises error', 'advances global RNG']]
```

For `svds`, use matrices that are difficult for an iterative solver, such as
the identity, where all the singular values are equal, and matrices of low
rank:

```{code-cell} ipython3
M = g.random((12, 9))
matrices = {
    'random': M, 'wide': M.T, 'identity': np.eye(12), 'zero': np.zeros((12, 9)),
    'rank 1': np.outer(M[:, 0], M[0]), 'rank 2': M[:, :2] @ M[:2],
    'complex': M + 1j * M[::-1], 'float32': M.astype(np.float32),
}
svds_grid = [
    (svds, (matrix,), {'k': k, 'v0': v0, 'solver': solver, 'which': which}, None)
    for matrix in matrices.values()
    for v0 in (g.random(min(matrix.shape)), np.eye(min(matrix.shape))[0])
    for k, solver, which in itertools.product(
        (1, 2, 5), ('arpack', 'ARPACK', 'lobpcg', 'LOBPCG', 'propack'), ('LM', 'SM'))
]
```

For the other functions, vary the options that select different code. For the
QMC engines and `dunnett`, also call the methods of the result that use its RNG:

```{code-cell} ipython3
def sample_twice(engine):
    """Sample from a QMC engine, reset it if possible, and sample again."""
    engine.random(9)
    if hasattr(engine, 'reset'):
        engine.reset()
    return engine.random(9)


alternatives = ('two-sided', 'less', 'greater')
scrambles = (True, False)
optimizations = (None, 'random-cd', 'lloyd')
boot_two = stats.bootstrap(two30, diff_means, n_resamples=50, rng=5)

other_grid = [
    (stats.dunnett, tuple(g.random((n_groups, 8))),
     {'control': g.random(9), 'alternative': alternative},
     lambda r: r.confidence_interval())
    for n_groups in (1, 2, 3, 5) for alternative in alternatives
] + [
    (engine, (3,), {'scramble': scramble, 'optimization': optimization}, sample_twice)
    for engine in (qmc.Sobol, qmc.Halton, qmc.LatinHypercube)
    for scramble in scrambles for optimization in optimizations
] + [
    (qmc.LatinHypercube, (3,), {'strength': 2}, sample_twice),
    (MinimalEngine, (2,), {}, sample_twice),
    (qmc.MultivariateNormalQMC, (np.zeros(3),), {}, sample_twice),
    (qmc.MultivariateNormalQMC, (np.zeros(2),), {'inv_transform': False}, sample_twice),
    (qmc.MultinomialQMC, ([0.3, 0.7], 5), {}, sample_twice),
    (stats.sobol_indices, (), {'func': sum_of_terms, 'n': 64, 'dists': [stats.uniform()] * 2},
     None),
    (kmeans, (data20, cent3), {}, None),
    (kmeans2, (data20, cent3), {}, None),
    (kmeans2, (data20, cent3), {'minit': 'matrix'}, None),
    (interpolate.BarycentricInterpolator, (x6, x6**2), {'wi': wi6}, lambda r: r(0.5)),
    (optimize.basinhopping, (rosen, [1.2, 1.1]), {'niter': 0}, None),
    (optimize.check_grad, (rosen, rosen_der, x0), {}, None),
] + [
    (qmc.PoissonDisk, (2,), {'hypersphere': hypersphere, 'optimization': optimization},
     sample_twice)
    for hypersphere in ('volume', 'surface') for optimization in optimizations
] + [
    (stats.bootstrap, (two30, diff_means),
     {'n_resamples': 0, 'bootstrap_result': boot_two, 'method': method,
      'paired': paired, 'alternative': alternative}, None)
    for method in ('BCa', 'basic', 'percentile')
    for paired in (True, False) for alternative in alternatives
] + [
    (directed_hausdorff, points, {}, None) for points in ((u10, v8), (v8, u10), (u10, u10))
]
```

```{code-cell} ipython3
false_calls = check_false(svds_grid + other_grid, helpers)
# The text below depends on this.
assert (false_calls['advances global RNG'] == 0).all()
false_calls
```

No call for which the helper returns False changes the state of the global RNG.

The grid does not include the `bootstrap` method of the `sobol_indices` result.
That method calls `stats.bootstrap`, which has its own helper and its own
warning. In the installed SciPy, the method uses the global RNG, but
`sobol_indices` does not:

```{code-cell} ipython3
sobol_kwargs = {'func': sum_of_terms, 'n': 64, 'dists': [stats.uniform()] * 2}
sobol_result = stats.sobol_indices(**sobol_kwargs)
sobol_advances = {
    'sobol_indices': advances_global(lambda: stats.sobol_indices(**sobol_kwargs))[0],
    'bootstrap method of the result':
        advances_global(lambda: sobol_result.bootstrap(n_resamples=20))[0],
}
# The text above depends on this.
assert list(sobol_advances.values()) == [False, True]
sobol_advances
```

On SciPy `main`, the method passes a fresh `Generator` instead, since
[PR #26277](https://github.com/scipy/scipy/pull/26277).

To check that this test can find an error, give it a helper for `svds` that is
wrong, because it does not test `k` for `lobpcg`:

```{code-cell} ipython3
wrong_helper = lambda a: a['v0'] is None or str(a['solver']).lower() == 'propack'
wrong = check_false(svds_grid, {'svds': wrong_helper})
assert wrong.loc['svds', 'advances global RNG'] > 0
wrong
```

(sec-arpack-restart)=
### The ARPACK restart

ARPACK can stop making progress before it has enough vectors. It then asks for
a new random vector, even if the caller gave `v0`. The `eigsh` function draws
that vector from its own `rng`. Count these draws, and record the type of the
RNG. Use the real matrices only, because `eigsh` uses a different class for
complex matrices:

```{code-cell} ipython3
class CountingRNG:
    """Pass draws to an RNG, and count them."""

    def __init__(self, rng):
        self.rng, self.draws = rng, 0

    def uniform(self, *args, **kwargs):
        self.draws += 1
        return self.rng.uniform(*args, **kwargs)


# `scipy.sparse.linalg._eigen.arpack.arpack` is also the name of a function.
arpack_params = sys.modules['scipy.sparse.linalg._eigen.arpack.arpack']._SymmetricArpackParams
original_init = arpack_params.__init__
counters = []


def counting_init(self, *args, **kwargs):
    original_init(self, *args, **kwargs)
    self.rng = CountingRNG(self.rng)
    counters.append(self.rng)


restart_rows = []
arpack_params.__init__ = counting_init
try:
    for name, matrix in matrices.items():
        if np.iscomplexobj(matrix):
            continue
        counters.clear()
        advanced, _ = advances_global(
            lambda: svds(matrix, k=2, v0=np.eye(min(matrix.shape))[0]))
        restart_rows.append({
            'matrix': name, 'random restarts': sum(c.draws for c in counters),
            'RNG': ', '.join({type(c.rng).__name__ for c in counters}),
            'advances global RNG': advanced})
finally:
    arpack_params.__init__ = original_init
restarts = pd.DataFrame(restart_rows)
# The text below depends on this.
assert restarts.loc[restarts['random restarts'] > 0, 'matrix'].tolist() == ['identity']
assert (restarts['RNG'] == 'Generator').all()
assert not restarts['advances global RNG'].any()
restarts
```

Of these matrices, only the identity causes a restart. The restart draws from a
fresh `Generator`, because `svds` does not pass its `rng` to `eigsh`:

```{code-cell} ipython3
eigsh_calls = [ast.unparse(node) for node in ast.walk(ast.parse(inspect.getsource(svds)))
               if is_named_call(node, 'eigsh')]
assert not any('rng' in call for call in eigsh_calls)
eigsh_calls
```

The helper for `svds` depends on this. If `svds` starts to pass `rng` to
`eigsh`, the helper must return True for `arpack`.

(sec-scipy-suite)=
### SciPy's own tests

The checks above use copies of the helpers. To check the helpers in the SciPy
source, run SciPy's tests, and watch each call of each decorated function. This
notebook does not do that run, because it needs a build of SciPy with the
helpers. The run used SciPy `main` at commit `db72c4d7c3`, with the helpers
added, on macOS. The pytest plugin
[`rng_watch.py`](scipy_rng_watch/rng_watch.py) records the answer of the helper,
and whether the call changes the state of the global RNG. Most of SciPy's tests
pass an RNG. For those calls, the plugin first repeats the call without the RNG,
and records the result of the repeat. The next cell reads the
[saved results](scipy_rng_watch/results.json):

```{code-cell} ipython3
suite = json.loads(Path('scipy_rng_watch/results.json').read_text())
suite_calls = pd.DataFrame(suite['rows'], columns=[
    'function', 'how', 'helper', 'uses global RNG', 'raises error', 'calls', 'first test'])
# Leave out calls with arguments that do not fit the function.
suite_calls = suite_calls[suite_calls['how'] != 'not bound']
suite_calls.pivot_table(index=['helper', 'how'], columns=['uses global RNG', 'raises error'],
                        values='calls', aggfunc='sum', fill_value=0)
```

```{code-cell} ipython3
said_false = suite_calls[suite_calls['helper'] == 'False']
# The text below depends on this.
assert not said_false['uses global RNG'].any()
print(f"helper returns False: {said_false['calls'].sum()} calls, "
      f"{said_false.loc[said_false['uses global RNG'], 'calls'].sum()} use the global RNG")
print(f"of these, {said_false.loc[said_false['function'].str.contains('Halton'), 'calls'].sum()} "
      f"are for Halton, and {said_false.loc[said_false['how'] == 'direct', 'calls'].sum()} "
      "are calls that the tests make without an RNG")
```

No call for which the helper returns False uses the global RNG. The plugin can
find a wrong helper: with the answer for `svds` set to False for all calls, it
reports the `svds` calls that use the global RNG.

The opposite error is a needless warning. These calls finish without the use of
the global RNG, but the helper returns True, or the function has no helper:

```{code-cell} ipython3
needless = suite_calls[suite_calls['helper'].isin(['True', 'none'])
                       & ~suite_calls['uses global RNG'] & ~suite_calls['raises error']
                       & ~suite_calls['function'].str.startswith('_lib.tests')]
needless.groupby(['function', 'helper'])['calls'].sum().reset_index()
```

This run is evidence, not a proof. It covers only the arguments that the tests
use. It does not include tests that SciPy skipped, or draws in other processes.
Of the tests, 51 fail in the environment of the run without the plugin too,
because it does not permit some operations, such as new process pools. Another
12 fail only with the plugin, so calls after the failure are not in the results.

(sec-fuzz)=
### Random arguments, and the branches they reach

SciPy's tests make few calls for which a helper that depends on the arguments
returns False. The script [`rng_fuzz.py`](scipy_rng_watch/rng_fuzz.py) makes
random arguments for these functions, some of them not valid. It uses the same
SciPy build as [](#sec-scipy-suite), and the helpers in the SciPy source. Read
the [saved results](scipy_rng_watch/fuzz_results.json):

```{code-cell} ipython3
fuzz = json.loads(Path('scipy_rng_watch/fuzz_results.json').read_text())
fuzz_table = pd.DataFrame(fuzz['results']).set_index('function')
# The text below depends on this.
assert (fuzz_table['false used'] == 0).all()
fuzz_table[['false', 'false finished', 'false used', 'true finished',
            'true finished, not used']].rename(columns={
    'false': 'helper returns False', 'false finished': '... and no error',
    'false used': '... and uses global RNG', 'true finished': 'returns True, no error',
    'true finished, not used': '... and does not use global RNG'})
```

No call for which a helper returns False uses the global RNG. If the script
takes the answer False for all calls, it finds calls that use the global RNG for
each of these functions.

A count of calls does not show what the calls missed. The script also records
each branch that the calls take in SciPy's Python code. These are the branches
that lead to a line with an RNG, and that no call took when the helper returned
False:

```{code-cell} ipython3
pd.DataFrame([
    {'function': name, 'file': Path(row['file']).name, 'branch': row['source'],
     'leads to': row['target source']}
    for name, rows in fuzz_table['not taken, RNG'].items() for row in rows
]).drop_duplicates(ignore_index=True)
```

For `svds`, `check_grad`, `kmeans` and `bootstrap`, most of these branches are
the ones that the helper must exclude. The exceptions are in `arpack.py`, where
the RNG is a fresh `Generator`, as in [](#sec-arpack-restart). The table finds
lines by their text, so it does not show a branch that leads to an RNG some
lines later. For that, read all the branches not taken in the file of each
function, in the saved results. In that list, the branches that lead to a draw
are those for the calculation of the weights in `BarycentricInterpolator`, the
loop over steps in `basinhopping`, the loop over resamples in `bootstrap`, and a
number of clusters in `kmeans` and `kmeans2`. The helpers exclude these too.
The other branches in the list do not draw. Most of them raise an error for an
argument that is not valid.

The script does not record branches in compiled code. It does not test the
`propack` solver of `svds`, for which the helper always returns True.

+++

(sec-ways-forward)=
## Ways forward

1. **Functions that never use the global RNG.** The QMC constructors,
   `dunnett` and `sobol_indices` get their RNG from the `_qmc`
   `check_random_state`. Keep the decorator, and give it a helper that always
   returns False. [](#sec-keep-decorator) gives the reason.
2. **`directed_hausdorff`.** Its default is `rng=0`, so it never uses the
   global RNG. Give it a helper that always returns False, as for the functions
   in item 1. "False warning" means here only that the global RNG
   is not the cause: the end of the transition can still change which of several
   tied pairs the function returns. [](on_directed_hausdorff_rng.md) explains
   why, and compares the options.
3. **Functions that use the global RNG for some arguments.** For
   `check_grad`, `BarycentricInterpolator`, `svds`, `bootstrap` and
   `basinhopping`, use the helpers above.
4. **`permutation_test`.** Leave it, or restructure it so that it decides
   between an exact and a randomized test before it needs the RNG.

(sec-keep-decorator)=
### Why the decorator must stay for now

The decorator does more than warn about the global RNG. It also accepts the
old argument name (`seed` or `random_state`), passes the value on as `rng`,
and warns that the old name is deprecated. A function that never uses the
global RNG still needs this until the deprecation period ends.

Compare `Sobol` with the decorator and without it:

```{code-cell} ipython3
undecorated_init = inspect.unwrap(qmc.Sobol.__init__)


def undecorated_sobol(**kwargs):
    """Make a `Sobol` engine without the `_transition_to_rng` decorator."""
    engine = object.__new__(qmc.Sobol)
    undecorated_init(engine, **kwargs)
    return engine


def outcome(make, **kwargs):
    """Return 'works', or the error, for one call."""
    try:
        make(**kwargs)
    except TypeError as error:
        return f'TypeError: {error}'
    return 'works'


pd.DataFrame([
    {'arguments': str(kwargs), 'with decorator': outcome(qmc.Sobol, **kwargs),
     'without decorator': outcome(undecorated_sobol, **kwargs)}
    for kwargs in ({'d': 2}, {'d': 2, 'rng': 1}, {'d': 2, 'seed': 1})
])
```

Without the decorator, code that uses `seed` fails. So the change is to turn
off only the warning about the global RNG:

```python
@_transition_to_rng('seed', replace_doc=False, uses_global_rng=lambda args: False)
```

`end_version=None` is not a substitute. It also turns off the warning about
the old argument name:

```{code-cell} ipython3
for end_version in ('2.4.0', None):
    @_transition_to_rng('seed', end_version=end_version, replace_doc=False)
    def old_name(x, *, rng=None):
        return x

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        old_name(1, seed=1)
    print(f'end_version={end_version!r}:', [m.category.__name__ for m in caught])
```

The docstring of `_transition_to_rng` says that the decorator can be removed
after the deprecation period. That applies to all the decorated functions.

### What not to do

Do not compare only the results for two different seeds. A function that
uses a fresh RNG gives different results under two seeds. That looks like a
function that uses the global RNG, but the global seed has no effect on it.
The second run with the same seed separates the two.

Do not use only the change in the global RNG state either. The QMC engines
draw from a fresh `Generator`, so the global state does not change. That
looks like "output unchanged, global RNG untouched", but their results are
random.

+++

(sec-summary)=
## Summary

The cases test all the decorated functions that [](#sec-finding) found:

```{code-cell} ipython3
# Tested functions, as (file name, qualified name), as in `found`.
tested = {(Path(inspect.getsourcefile(inspect.unwrap(tested_function(func)))).name,
           case_name(func))
          for func, *_ in cases}
assert tested == set(found)
len(found)
```

Group the functions by the verdicts of their calls:

```{code-cell} ipython3
summary = results.assign(uses_global=results['verdict'].map(uses_global))
by_function = summary.groupby('function', sort=False)['uses_global']
group = by_function.agg(
    lambda u: 'A: never uses global RNG' if not u.any()
    else ('C: always uses global RNG' if u.all() else 'B: depends on arguments'))
group.reset_index(name='group').sort_values(['group', 'function'], ignore_index=True)
```

```{code-cell} ipython3
counts = group.str[0].value_counts().sort_index()
# The text below depends on these numbers.
assert len(found) == 26 and counts.to_dict() == {'A': 10, 'B': 8, 'C': 8}
counts
```

`_transition_to_rng` decorates 26 functions. When the caller does not pass
`rng`, 10 of them never use or modify the global RNG, and a further 8 do not
for some combinations of their arguments.

### Limits

- The notebook runs on the SciPy version printed in the setup. That version
  does not emit the warning (its `end_version` default is `None`). The
  classification depends on each function's code, not on the warning.
- Each case is one call. The cases come from reading each function's code.
  [](#sec-false-safe) tests more combinations of arguments, but only for calls
  where the helper returns False, and only for changes to the state of the
  global RNG. It does not test all combinations.
- The helpers here are copies. The notebook does not run the helpers in the
  SciPy source. [](#sec-scipy-suite) and [](#sec-fuzz) give the results of
  separate runs that do.
- A function that the caller passes in, such as `func` or `statistic`, can use
  the global RNG itself. The helpers do not detect that. The end of the
  transition does not change what such a function does.
- "Output unchanged" in a verdict means that the result did not change, apart
  from rounding error, for these inputs. Other inputs can change it.
- Only NumPy arrays are tested. Other array libraries are not.
- "Never" and "always" in the summary come from reading the code, and from the
  calls tested here. The tests alone do not cover all possible arguments.
- "When the caller does not pass `rng`" is a necessary condition. A caller can
  pass the global `RandomState` as an argument, and then the function uses it.
