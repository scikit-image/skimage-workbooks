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
the global RNG. More seeds make it less likely that a result that depends on
the seed is the same for all of them by chance.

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
global seed" and "output unchanged, global RNG untouched". The call does not use the global RNG now, so its behavior cannot change when SciPy
stops using the global RNG.

+++

## The problem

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
inspect.signature(_transition_to_rng).parameters['end_version'].default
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

On SciPy `main` (2.0 and later) the default is `"2.4.0"` [@scipy-util-main],
so every decorated function warns in the same way as `no_randomness` above.

+++

## Two `check_random_state` functions

Decorated functions turn `rng=None` into an RNG with a `check_random_state`
function. SciPy has two, and they disagree on `None`. The one in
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

A function that uses the `_qmc` version never uses the global RNG when the
caller passes no `rng`. These modules import it:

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
- A guard on a use gives two cases: one call where the guard is true, and one
  where it is false.

Some uses pass `rng` to another function, or keep it for a later method. For
these, the code that decides whether to draw is in that other function. I
read these by hand to choose the cases:

| Function | Other code read by hand | Decision found there |
| --- | --- | --- |
| `svds` | `_svdp` (PROPACK) | always draws an integer state, `v0` or not |
| `basinhopping` | `Metropolis`, the main loop | draws once per iteration, so not when `niter=0` |
| `bootstrap` | `_bootstrap_resample` | draws `n_resamples` resamples, so not when `n_resamples=0` |
| `permutation_test` | `_calculate_null_both`, `_calculate_null_pairings`, `_calculate_null_samples` | exact test, with no draws, when all permutations fit in `n_resamples` |
| QMC engines | `QMCEngine._initialize`, the `random` methods | scrambling, `'random-cd'` optimization, Latin hypercube draws |
| `dunnett` | `_pvalue_dunnett` | multivariate *t* integration with the fresh RNG |
| `kmeans`, `kmeans2` | `_kpoints`, the `minit` methods | random starting centroids |

This step is not replicated in code. It depends on reading code that the
table above does not parse.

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
engine. The cases follow from [](#sec-finding): one call each way for each
guard, and calls that reach each decision in the code read by hand. The arguments use fixed data, made once here, so that only the RNG can
change a result.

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
    (optimize.check_grad, "direction='all'", (rosen, rosen_der, x0), {}, None),
    (optimize.check_grad, "direction='random'", (rosen, rosen_der, x0), {'direction': 'random'}, None),
    (directed_hausdorff, 'rng not passed', (u10, v8), {}, None),
    (interpolate.BarycentricInterpolator, 'wi given', (x6, x6**2), {'wi': wi6}, None),
    (interpolate.BarycentricInterpolator, 'no wi', (x6, x6**2), {}, None),
    (svds, 'arpack, v0 given', (A,), {'k': 2, 'v0': v0_20}, None),
    (svds, 'arpack, no v0', (A,), {'k': 2}, None),
    (svds, 'lobpcg, k=1, v0 given', (A,), {'k': 1, 'v0': v0_20, 'solver': 'lobpcg'}, None),
    (svds, 'lobpcg, k=2, v0 given', (A,), {'k': 2, 'v0': v0_20, 'solver': 'lobpcg'}, None),
    (svds, 'propack, v0 given', (A,), {'k': 2, 'v0': v0_30, 'solver': 'propack'}, None),
    (qmc.Sobol, 'scramble=False', (), {'d': 2, 'scramble': False}, sample8),
    (qmc.Sobol, "scramble=False, 'lloyd'", (), {'d': 2, 'scramble': False, 'optimization': 'lloyd'}, sample8),
    (qmc.Sobol, "scramble=False, 'random-cd'", (), {'d': 2, 'scramble': False, 'optimization': 'random-cd'}, sample8),
    (qmc.Sobol, 'scramble=True', (), {'d': 2}, sample8),
    (qmc.Halton, 'scramble=False', (), {'d': 2, 'scramble': False}, sample8),
    (qmc.LatinHypercube, 'scramble=False', (), {'d': 2, 'scramble': False}, sample8),
    (qmc.MultivariateNormalQMC, 'engine given', (np.zeros(2), np.eye(2)), {'engine': Make(lambda: qmc.Sobol(d=2, scramble=False, rng=0))}, sample8),
    (qmc.MultivariateNormalQMC, 'no engine', (np.zeros(2), np.eye(2)), {}, sample8),
    (qmc.MultinomialQMC, 'no engine', ([0.5, 0.5], 10), {}, sample8),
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
    (optimize.differential_evolution, 'init array', (rosen, [(0, 2)] * 2), {'init': init10, 'maxiter': 3, 'polish': False}, None),
    (optimize.dual_annealing, 'maxiter=2', (rosen, [(0, 2)] * 2), {'maxiter': 2, 'no_local_search': True}, None),
    (sparse.random_array, 'density=0', ((5, 5),), {'density': 0.0}, None),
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

Each case uses arguments chosen from the function's code, to reach each way
that the function can use, or not use, an RNG.

```{code-cell} ipython3
rows = []
for func, description, args, kwargs, post in cases:
    draws, verdict = classify(as_call(func, args, kwargs, post))
    rows.append({'function': func.__qualname__, 'case': description,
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

### Notes on the cases

The calls with verdict "output varies with fixed global seed" are QMC engines
that draw random numbers (scrambling, `'random-cd'` optimization, Latin
hypercube sampling) and `dunnett`. They get their RNG from the `_qmc`
`check_random_state`. With the same global seed, they give different results.
The global seed has no effect on them now.

`MultinomialQMC` without an engine shows as "output unchanged, global RNG untouched", but it makes a
scrambled `Sobol` engine, which holds a fresh `Generator`. Its counts did not
change between the runs, so the classifier cannot see the RNG:

```{code-cell} ipython3
engine = qmc.MultinomialQMC([0.5, 0.5], 10).engine
print(type(engine).__name__, '| scramble:', engine.scramble,
      '| RNG:', type(engine.rng).__name__,
      '| is the global RNG:', engine.rng is np.random.mtrand._rand)
```

Either way, it does not use the global RNG.

`directed_hausdorff` has a default of `rng=0`. A call that does not pass
`rng` uses the seed 0, not the global RNG.

Two cases need the source code to explain. `svds` uses `v0` with the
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
nondeterminism, such as threading, would also give this verdict. Rounding
error can differ between runs of the same call, so the classifier compares
results with a tolerance (`same`, in [](#sec-helpers)).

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
        fresh_rows.append({'function': func.__qualname__, 'case': description,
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
covered. None of these calls needs it: each one is reproducible with the
replacement.

(sec-check-origin)=
### Where do the fresh RNGs come from?

Record each call of `np.random.default_rng(None)` during each case, with the
file and function that made it. A call from `wrapper` in
`scipy/_lib/_util.py` comes from the `_transition_to_rng` decorator: the
decorator turns an `rng=None` keyword into `np.random.default_rng(None)`. Any
other caller is in the function's own code.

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
                'function': func.__qualname__, 'case': description, 'verdict': verdict,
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

Other calls create a fresh RNG and never draw from it, so their output does
not change: for example `Sobol(scramble=False)`, and `svds`, whose `eigsh`
call (in `arpack.py`) makes one. Creating a fresh RNG is not the same as
using it.

(sec-check-untouched)=
### Do the untouched calls advance the global RNG?

A call with the verdict "output unchanged, global RNG untouched" must not change the state of the global RNG:

```{code-cell} ipython3
untouched = results[results['verdict'] == UNTOUCHED]
print(f"{len(untouched)} calls with verdict {UNTOUCHED!r}; calls that change the global state:",
      int(untouched['draws'].sum()))
```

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
    side_rows.append({'function': func.__qualname__, 'case': description,
                      'next np.random.random()': after_call,
                      'same as without the call': after_call == without_call})
print('without the call:', without_call)
pd.DataFrame(side_rows)
```

So the state check decides the verdict for two groups of calls. For "output
unchanged, advances global RNG", it is the only evidence that the warning is
correct. For "output unchanged, global RNG untouched", it shows that the call
has no side effect on the global RNG.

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
assert {func.__qualname__ for func, *_ in advancing} == {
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
    {'function': func.__qualname__, 'case': description,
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
  point, and decide whether to accept the step. The function in the case table
  has one minimum, so each run finds the same minimum, and the output changes
  very little. For the function with several minima, the output changes.
- **`BarycentricInterpolator`, no `wi`.** The draw gives a random order for
  the factors of a product, to prevent overflow and underflow
  [@berrut2004barycentric]. The order changes only the rounding error.
- **`random_array`, `density=0`.** The function chooses positions for the
  nonzero values with `choice(n, size=0, replace=False)`. For a legacy
  `RandomState`, this makes a permutation of all `n` positions, and keeps
  none.

Check the last reason. The two methods leave the RNG in the same state:

```{code-cell} ipython3
chooser, permuter = np.random.RandomState(0), np.random.RandomState(0)
chooser.choice(25, size=0, replace=False)
permuter.permutation(25)
same_keys = np.array_equal(chooser.get_state()[1], permuter.get_state()[1])
same_keys and chooser.get_state()[2] == permuter.get_state()[2]
```

For `propack` and `basinhopping`, the verdict "output unchanged" is a property
of the inputs in the case table, not of the function.

None of these draws makes the output incorrect. Two of them are not
necessary:

- `random_array` can return an empty array before it draws. The draw does work
  for each element of the full array, and it cannot change the output.
- `BarycentricInterpolator` needs a well-mixed order, not a random one. A
  fixed permutation could replace the random one, and then the function would
  not need an RNG. The numerical stability of that change is not tested here.

+++

(sec-predicates)=
## A `uses_global_rng` helper for each function

PR #27342 adds an argument to `_transition_to_rng`. It is a function that
gets a dict of the call's arguments, defaults included, and returns whether
the call will use the global RNG. The decorator warns only if it returns
True. The `kmeans` and `kmeans2` helpers need the number of elements in `k`, which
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


helpers = {
    'kmeans': lambda a: size(a['k_or_guess']) == 1,
    'kmeans2': lambda a: a['minit'] != 'matrix' and size(a['k']) == 1,
    'check_grad': lambda a: a['direction'] == 'random',
    'directed_hausdorff': lambda a: a['rng'] is None,
    'BarycentricInterpolator': lambda a: a['wi'] is None,
    'svds': lambda a: not (a['v0'] is not None and (
        a['solver'] in (None, 'arpack') or (a['solver'] == 'lobpcg' and a['k'] == 1))),
    'Sobol': never, 'Halton': never, 'LatinHypercube': never,
    'MultivariateNormalQMC': never, 'MultinomialQMC': never,
    'sobol_indices': never, 'dunnett': never,
    'bootstrap': lambda a: a['n_resamples'] > 0,
    'basinhopping': lambda a: a['niter'] > 0,
    'goodness_of_fit': always, 'differential_evolution': always,
    'dual_annealing': always, 'random_array': always,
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
    helper = helpers.get(func.__qualname__)
    predicted = None if helper is None else helper(bound_arguments(func, args, kwargs))
    checks.append({'function': func.__qualname__, 'case': description,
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

For `directed_hausdorff`, the helper tests the default of `rng`. The
decorator could do this test itself for every function: if the default of
`rng` is not `None`, a call that does not pass `rng` cannot use the global
RNG.

+++

(sec-ways-forward)=
## Ways forward

1. **Functions that never use the global RNG.** The QMC constructors,
   `dunnett` and `sobol_indices` get their RNG from the `_qmc`
   `check_random_state`. Keep the decorator, and give it a helper that always
   returns False. [](#sec-keep-decorator) gives the reason.
2. **`directed_hausdorff`.** Its default is `rng=0`, so it never uses the
   global RNG. Change the decorator so that it does not warn when the default
   of `rng` is not `None`. [](#sec-hausdorff) gives a caveat.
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
the old argument name, which is correct.

When the deprecation period ends, all the decorated functions can lose the
decorator, not only these.

(sec-hausdorff)=
### Caveat: `directed_hausdorff` can still change

The warning gives the wrong cause for `directed_hausdorff`, but a call without
`rng` can still change after the transition. Now, the default 0 goes to
`np.random.RandomState(0)`, which shuffles the points. After the transition,
0 can go to `np.random.default_rng(0)`, which gives a different shuffle.

An explicit `rng=0` already uses `default_rng(0)`. Compare it with the
default, for points with random coordinates, and for points on a small integer
grid, where many pairs have the same distance:

```{code-cell} ipython3
def count_changes(make_points, n=300):
    """Compare the default with `rng=0`, for `n` pairs of point sets."""
    distance, indices = 0, 0
    for _ in range(n):
        u, v = make_points(), make_points()
        default, explicit = directed_hausdorff(u, v), directed_hausdorff(u, v, rng=0)
        distance += default[0] != explicit[0]
        indices += default[1:] != explicit[1:]
    return {'inputs': n, 'distance differs': distance, 'indices differ': indices}


points_rng = np.random.default_rng(0)
hausdorff = pd.DataFrame({
    'random coordinates': count_changes(lambda: points_rng.random((15, 2))),
    'integer grid (ties)': count_changes(lambda: points_rng.integers(0, 4, (15, 2)) * 1.0),
}).T
assert (hausdorff['distance differs'] == 0).all()
hausdorff
```

The distance does not change. The shuffle changes the order of the search, so
when several pairs have the same distance, the function can return the indices
of a different pair. For `directed_hausdorff`, "false warning" means only that
the global RNG is not the cause.

### What not to do

Do not compare results under two different seeds and stop. A function that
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

Of the decorated functions found in [](#sec-finding), the cases test
these:

```{code-cell} ipython3
# Tested functions, as (file name, qualified name), as in `found`.
tested = {(Path(inspect.getsourcefile(inspect.unwrap(func))).name, func.__qualname__)
          for func, *_ in cases}
print(len(found), 'decorated functions;', len(set(found) & tested), 'tested')
print('not tested:', sorted(set(found) - tested))
```

```{code-cell} ipython3
summary = results.assign(uses_global=results['verdict'].map(uses_global))
by_function = summary.groupby('function', sort=False)['uses_global']
group = by_function.agg(
    lambda u: 'A: never uses global RNG' if not u.any()
    else ('C: always uses global RNG' if u.all() else 'B: depends on arguments'))
group.reset_index(name='group').sort_values(['group', 'function'], ignore_index=True)
```

### Limits

- The notebook runs on the SciPy version printed in the setup. That version
  does not emit the warning (its `end_version` default is `None`). The
  classification depends on each function's code, not on the warning.
- The cases are one or two calls per argument combination, chosen by reading
  each function's code. Other combinations are not tested.
- "Output unchanged" in a verdict means that the result did not change, apart
  from rounding error, for these inputs. Other inputs can change it.
- Only NumPy arrays are tested. Other array libraries are not.
- The untested decorated functions are listed in the summary. `QMCEngine`
  and `PoissonDisk` get their RNG through the same `QMCEngine` code as the
  tested engines. `sparse.random` and `sparse.rand` call the same code as
  `sparse.random_array`. This is from reading the code; it is not measured.
