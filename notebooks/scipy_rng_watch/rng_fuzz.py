"""Search for a `uses_global_rng` helper in SciPy that wrongly returns False.

For each function with a helper that depends on the arguments, make random
arguments, with no RNG. Ask the helper in the SciPy source for its answer, call
the function, and record whether the state of NumPy's global RNG changed.

Record too the branches that the calls take in SciPy's Python code, separately
for the calls where the helper returns False. This shows what those calls did not
reach. `sys.monitoring` supplies the branches, so this needs Python 3.14.

Limits: branches in compiled code are not recorded. A draw in compiled code from
the global RNG still changes its state, so it is found.

To run, where `$SITE` is the `site-packages` folder of a SciPy build that has
`uses_global_rng`:

    PYTHONPATH=$SITE python rng_fuzz.py --calls 2000 --out fuzz_results.json

To check that the search finds a wrong helper, add `--wrong` and the name of a
function. The script then uses the answer False for all its calls.
"""

import argparse
import contextlib
import inspect
import io
import json
import linecache
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import scipy
import scipy._lib._util as _util

# SciPy modules apply the decorator at import, so replace it before that, to
# keep the helper of each function.
helpers, signatures = {}, {}
_original = _util._transition_to_rng


def _transition_to_rng(old_name, *args, uses_global_rng=None, **kwargs):
    decorate = _original(old_name, *args, uses_global_rng=uses_global_rng, **kwargs)

    def wrap(func):
        name = func.__qualname__.removesuffix('.__init__')
        helpers[name], signatures[name] = uses_global_rng, inspect.signature(func)
        return decorate(func)
    return wrap


_util._transition_to_rng = _transition_to_rng

from scipy import optimize, sparse  # noqa: E402
from scipy.cluster.vq import kmeans, kmeans2  # noqa: E402
from scipy.interpolate import BarycentricInterpolator  # noqa: E402
from scipy.sparse.linalg import aslinearoperator, svds  # noqa: E402
from scipy.stats import bootstrap  # noqa: E402

SCIPY = str(Path(scipy.__file__).parent)

# Argument generators. `g` is a NumPy `Generator`. Each returns the positional
# and keyword arguments of one call. Some arguments are not valid, on purpose.


def pick(g, *options):
    """Return one of `options`."""
    return options[g.integers(len(options))]


def svds_args(g):
    m, n = g.integers(2, 16, size=2)
    small = min(m, n)
    M = g.standard_normal((m, n))
    kind = pick(g, 'random', 'identity', 'zero', 'low rank', 'repeated', 'complex',
                'complex identity', 'float32', 'int', 'sparse', 'operator')
    rank = g.integers(1, small + 1)
    A = {'random': M, 'identity': np.eye(m, n), 'zero': np.zeros((m, n)),
         'low rank': M[:, :rank] @ g.standard_normal((rank, n)),
         'repeated': np.eye(m, n) * g.integers(1, 3, size=n), 'complex': M * (1 + 2j),
         'complex identity': np.eye(m, n) * 1j,
         'float32': M.astype(np.float32), 'int': (M * 9).astype(int),
         'sparse': sparse.csr_array(np.where(M > 0, M, 0)),
         'operator': aslinearoperator(M)}[kind]
    # Not 'propack': its helper always returns True, and some of these arguments
    # can crash its compiled code.
    solver = pick(g, 'arpack', 'ARPACK', 'lobpcg', 'LOBPCG', 'other')
    k = pick(g, 1, 1, 2, small - 1, small, np.int64(1), 1.0, np.array(1), 0)
    v0 = pick(g, None, g.random(small), g.random(small), np.eye(small)[0], np.ones(small),
              np.zeros(small), g.random(small) * 1j, list(g.random(small)), g.random(small + 1))
    return (A,), {
        'k': k, 'v0': v0, 'solver': solver, 'which': pick(g, 'LM', 'SM'),
        'ncv': pick(g, None, None, int(k) + 1, small - 1), 'tol': pick(g, 0, 0, 1e-3, 1),
        'maxiter': pick(g, None, None, 1, 5, 100),
        'return_singular_vectors': pick(g, True, False, 'u', 'vh')}


def cluster_args(g):
    """Data, and a number of clusters or initial centroids."""
    n, d = g.integers(1, 20), g.integers(1, 4)
    data = g.standard_normal((n, d))
    if g.random() < 0.3:
        data = data[:, 0]
    data = pick(g, data, data, data, np.round(data), (data * 5).astype(int),
                np.where(data > 1.5, np.nan, data))
    count = int(g.integers(1, 5))
    centers = g.standard_normal((count, d)) * pick(g, 1, 100)
    k = pick(g, count, np.int64(count), np.array(count), np.array([count]), [count],
             float(count), count + 0.5, 0, np.zeros((0, d)), centers, centers, centers,
             centers.tolist(), centers[:, 0], data[:count], data[:count],
             g.standard_normal((count, d + 1)))
    if g.random() < 0.05:
        data = pick(g, data[..., None, None], data[:0])
    return data, k


def kmeans_args(g):
    return cluster_args(g), {'iter': pick(g, 1, 3, 20, 0), 'thresh': pick(g, 1e-5, 1),
                             'check_finite': pick(g, True, False)}


def kmeans2_args(g):
    return cluster_args(g), {
        'iter': pick(g, 1, 3, 10, 0), 'check_finite': pick(g, True, False),
        'minit': pick(g, 'random', 'points', '++', 'matrix', 'matrix', 'other'),
        'missing': pick(g, 'warn', 'raise', 'other')}


def mean_difference(*samples, axis=-1):
    return sum(np.mean(s, axis=axis) * (-1)**i for i, s in enumerate(samples))


def maximum(*samples):
    return max(np.max(s) for s in samples)


def bootstrap_args(g):
    n = g.integers(2, 12)
    shape = pick(g, (n,), (n,), (3, n), (2, 3, n))
    data = tuple(g.standard_normal(shape) for _ in range(g.integers(1, 4)))
    data = pick(g, data, data, tuple(np.ones(shape) for _ in data),
                tuple(s.astype(np.float32) for s in data))
    if g.random() < 0.1:
        data = pick(g, (), 5, (np.ones(1),), (np.ones(3), np.ones(4)))
    statistic = pick(g, mean_difference, maximum)
    same = {'paired': pick(g, True, False), 'axis': pick(g, -1, -1, 0, 0.5),
            'vectorized': pick(g, None, None, False, 'other', statistic is mean_difference)}
    previous = None
    if g.random() < 0.85:
        with contextlib.suppress(Exception):
            previous = bootstrap(data, statistic, n_resamples=9, rng=1,
                                 method='percentile', **same)
    return (data, statistic), same | {
        'n_resamples': pick(g, 0, 0, 0, 0.0, np.int64(0), 1, 5, 0.5, -1),
        'bootstrap_result': previous, 'batch': pick(g, None, None, 1, 4, 0),
        'method': pick(g, 'BCa', 'bca', 'basic', 'percentile', 'other'),
        'alternative': pick(g, 'two-sided', 'less', 'greater', 'other'),
        'confidence_level': pick(g, 0.95, 0.5)}


class Step:
    """A step for `basinhopping`, with a step size and no RNG."""
    stepsize = 0.5

    def __call__(self, x):
        return x + self.stepsize


def basinhopping_args(g):
    func = pick(g, optimize.rosen, lambda x: np.sum(np.cos(3 * x) + x**2), lambda x: np.nan)
    options = pick(g, None, {'method': 'Nelder-Mead'}, {'method': 'L-BFGS-B'},
                   {'method': 'BFGS', 'options': {'maxiter': 1}}, {'method': 'other'},
                   {'method': 'Newton-CG', 'jac': optimize.rosen_der,
                    'hess': optimize.rosen_hess})
    return (func, g.standard_normal(g.integers(1, 4))), {
        'niter': pick(g, 0, 0, 0, np.int64(0), False, 1, 3, -1), 'T': pick(g, 0, 1.0),
        'stepsize': pick(g, 0.5, 0), 'minimizer_kwargs': options,
        'take_step': pick(g, None, None, Step(), lambda x: x + 0.1, 'other'),
        'accept_test': pick(g, None, None, lambda **kwargs: True, 'other'),
        'callback': pick(g, None, lambda x, f, accept: None, lambda x, f, accept: True),
        'interval': pick(g, 50, 1), 'disp': pick(g, True, False),
        'niter_success': pick(g, None, 0, 1),
        'target_accept_rate': pick(g, 0.5, 0.5, 0.5, 0.5, 0.0, 1.0),
        'stepwise_factor': pick(g, 0.9, 0.9, 0.9, 0.9, 0.0, 1.0)}


def check_grad_args(g):
    x0 = pick(g, g.standard_normal(3), g.standard_normal(1), 1.5, [1, 2])
    func, grad, args = pick(
        g, (lambda x: np.sum(x**2), lambda x: 2 * np.asarray(x), ()),
        (lambda x, a: a * np.sum(x**2), lambda x, a: 2 * a * np.asarray(x), (3.0,)),
        (lambda x: x**2, lambda x: np.diag(2 * np.atleast_1d(x)), ()))
    return (func, grad, x0, *args), {
        'direction': pick(g, 'all', 'all', 'random', 'Random', None),
        'epsilon': pick(g, 1e-8, 1e-3)}


def barycentric_args(g):
    n = g.integers(1, 10)
    xi = pick(g, np.sort(g.standard_normal(n)), np.arange(n), np.zeros(n))
    yi = pick(g, None, g.standard_normal(n), g.standard_normal((n, 2)),
              g.standard_normal((2, n)), g.standard_normal(n) * 1j)
    wi = pick(g, None, g.standard_normal(n), g.standard_normal(n), np.zeros(n),
              list(g.standard_normal(n)), g.standard_normal(n + 1), 0)
    return (xi, yi), {'wi': wi, 'axis': pick(g, 0, 0, -1)}


def use_interpolator(p):
    """Call the methods of a `BarycentricInterpolator`."""
    for x in (0.5, p.xi[0], p.xi, [], [0.5, 1.5]):
        p(x)
        for method in (p.derivative, p.derivatives):
            method(x)
    p.derivatives(0.5, der=2)
    p.derivative(0.5, der=len(p.xi) + 1)
    p.add_xi([20.0], p.yi[:1])
    p(0.5)


# Function, generator of arguments, and step to apply to the result.
CASES = {
    'svds': (svds, svds_args, None),
    'kmeans': (kmeans, kmeans_args, None),
    'kmeans2': (kmeans2, kmeans2_args, None),
    'bootstrap': (bootstrap, bootstrap_args, None),
    'basinhopping': (optimize.basinhopping, basinhopping_args, None),
    'check_grad': (optimize.check_grad, check_grad_args, None),
    'BarycentricInterpolator': (BarycentricInterpolator, barycentric_args, use_interpolator),
}


class Branches:
    """Record the branches that SciPy's Python code takes in a `with` block."""

    def __init__(self, tool):
        self.tool, self.taken, self.new = tool, {}, False
        monitoring, events = sys.monitoring, sys.monitoring.events
        monitoring.use_tool_id(tool, f'rng_fuzz_{tool}')
        for side, event in enumerate((events.BRANCH_LEFT, events.BRANCH_RIGHT)):
            monitoring.register_callback(tool, event, self.recorder(side))
        monitoring.register_callback(tool, events.PY_START, self.start)
        self.events = events.BRANCH_LEFT | events.BRANCH_RIGHT | events.PY_START

    def start(self, code, offset):
        if code.co_filename.startswith(SCIPY):
            self.taken.setdefault(code, set())
        return sys.monitoring.DISABLE  # Once is enough.

    def recorder(self, side):
        def record(code, source, destination):
            if code.co_filename.startswith(SCIPY):
                seen = self.taken.setdefault(code, set())
                self.new |= (source, side) not in seen
                seen.add((source, side))
            return sys.monitoring.DISABLE
        return record

    def __enter__(self):
        self.new = False
        sys.monitoring.set_events(self.tool, self.events)

    def __exit__(self, *exc):
        sys.monitoring.set_events(self.tool, 0)

    def clear(self):
        self.taken.clear()
        sys.monitoring.restart_events()


def global_state():
    """Return the state of NumPy's global RNG, as a comparable tuple."""
    kind, keys, pos, has_gauss, cached = np.random.get_state()
    return kind, keys.tobytes(), pos, has_gauss, cached


def line_of(code, offset):
    """Return the line number for a bytecode offset."""
    return next((line for start, end, line in code.co_lines()
                 if start <= offset < end), None)


def untaken(taken):
    """List each branch in `taken` that went one way only, or not at all."""
    rows = []
    for code, seen in taken.items():
        for source, *targets in code.co_branches():
            missing = [side for side in (0, 1) if (source, side) not in seen]
            for side in missing:
                line, target = line_of(code, source), line_of(code, targets[side])
                rows.append({
                    'file': code.co_filename.removeprefix(SCIPY + '/'),
                    'function': code.co_qualname, 'line': line,
                    'source': linecache.getline(code.co_filename, line or 0).strip(),
                    'target': target,
                    'target source': linecache.getline(code.co_filename, target or 0).strip()})
    return rows


def fuzz(name, n_calls, seed, recorder, wrong):
    """Run random calls of one function, and return a summary."""
    func, make_args, post = CASES[name]
    g = np.random.default_rng([seed, *name.encode()])
    counts = dict.fromkeys(('false', 'false finished', 'false used', 'true',
                            'true finished', 'true finished, not used'), 0)
    last_new, bad = 0, []
    recorder.clear()
    for _ in range(n_calls):
        args, kwargs = make_args(g)
        bound = signatures[name].bind(*([None] if inspect.isclass(func) else []), *args, **kwargs)
        bound.apply_defaults()
        answer = False if wrong else bool(helpers[name](bound.arguments))
        np.random.seed(int(g.integers(2**32)))
        before, finished = global_state(), False
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter('ignore')
            with contextlib.nullcontext() if answer else recorder:
                try:
                    result = func(*args, **kwargs)
                    finished = True
                    if post is not None:
                        post(result)
                except Exception:
                    pass
        used = global_state() != before
        if answer:
            counts['true'] += 1
            counts['true finished'] += finished
            counts['true finished, not used'] += finished and not used
        else:
            counts['false'] += 1
            counts['false finished'] += finished
            counts['false used'] += used
            if recorder.new:
                last_new = counts['false']
            if used and len(bad) < 3:
                bad.append(repr(kwargs)[:300])
    sizes = [(code.co_filename.removeprefix(SCIPY + '/'), 2 * len(list(code.co_branches())))
             for code in recorder.taken]
    missed = untaken(recorder.taken)
    module = inspect.getfile(inspect.unwrap(
        func.__init__ if inspect.isclass(func) else func)).removeprefix(SCIPY + '/')
    return counts | {
        'function': name, 'module': module,
        'module branches': sum(size for file, size in sizes if file == module),
        'module branches not taken': sum(row['file'] == module for row in missed),
        'all branches': sum(size for _, size in sizes), 'all branches not taken': len(missed),
        'last new branch at false call': last_new,
        'not taken in module': [row for row in missed if row['file'] == module],
        'not taken, RNG': [row for row in missed if re.search(
            r'rng|random|seed', row['source'] + row['target source'], re.I)
            and row['file'] != '_lib/_util.py'],  # The decorator, and `check_random_state`.
        'wrong calls': bad}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('names', nargs='*', default=list(CASES))
    parser.add_argument('--calls', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--wrong', action='store_true')
    options = parser.parse_args()
    recorder = Branches(4)
    results = []
    for name in options.names:
        result = fuzz(name, options.calls, options.seed, recorder, options.wrong)
        results.append(result)
        print(json.dumps({k: v for k, v in result.items() if not isinstance(v, list)}), flush=True)
    if options.out:
        options.out.write_text(json.dumps(
            {'scipy': scipy.__version__, 'calls': options.calls, 'seed': options.seed,
             'results': results}, indent=1) + '\n')


if __name__ == '__main__':
    main()
