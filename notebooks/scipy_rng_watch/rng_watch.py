"""Check SciPy's `uses_global_rng` helpers during a run of SciPy's tests.

This is a pytest plugin. It watches each call of each function that SciPy
decorates with `_transition_to_rng`, and records:

* the answer of the function's `uses_global_rng` helper, or "none" if it has no
  helper;
* whether the call changed the state of NumPy's global RNG.

If the call passes no RNG, the plugin watches the call itself. If the call
passes an RNG, the plugin first repeats the call without the RNG, and watches
the repeat. It then restores the state of the global RNG.

Limits: the repeats make some tests fail, such as tests that count calls. The
plugin does not see draws in other processes.

To run one test file, where `$SITE` is the `site-packages` folder of a SciPy
build that has `uses_global_rng`, and `$OUT` is a folder for the results:

    PYTHONPATH=<this folder>:$SITE RNG_WATCH_OUT=$OUT/<name>.json \\
        python -m pytest -p rng_watch $SITE/scipy/<path of test file>

Use one process and one result file for each test file. To summarize:

    python rng_watch.py $OUT

To check that the plugin finds a wrong helper, set `RNG_WATCH_WRONG` to the name
of a function, such as `svds`. The plugin then records the answer False for each
call of that function.
"""

import collections
import functools
import inspect
import json
import os
import sys
import threading
import warnings
from pathlib import Path

Key = collections.namedtuple('Key', 'function how helper used failed')

calls = collections.Counter()
examples = {}
decorated = set()
repeating = threading.local()


def global_state():
    """Return the state of NumPy's global RNG, as a comparable tuple."""
    import numpy as np
    kind, keys, pos, has_gauss, cached = np.random.get_state()
    return kind, keys.tobytes(), pos, has_gauss, cached


def record(*args):
    """Count one call, and keep the name of the first test that made it."""
    key = Key(*args)
    calls[key] += 1
    examples.setdefault(key, os.environ.get('PYTEST_CURRENT_TEST', '?'))


def watch(func, wrapped, old_name, helper):
    """Return `wrapped`, the decorated `func`, with a record of each call."""
    import numpy as np
    signature = inspect.signature(func)
    name = f"{func.__module__.removeprefix('scipy.')}:{func.__qualname__}"
    decorated.add(name)
    wrong = os.environ.get('RNG_WATCH_WRONG') == func.__qualname__

    def without_rng(args, kwargs):
        """Return the arguments without the RNG, and if there was an RNG."""
        kept = {k: v for k, v in kwargs.items() if k not in ('rng', old_name)}
        bound = signature.bind(*args, **kept)
        passed = len(kept) < len(kwargs) or 'rng' in bound.arguments
        bound.arguments.pop('rng', None)
        return bound.args, bound.kwargs, passed

    def answer(args, kwargs):
        """Return the answer of the helper, as text."""
        if wrong:
            return 'False'
        if helper is None:
            return 'none'
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        return str(bool(helper(bound.arguments)))

    @functools.wraps(wrapped)
    def watched(*args, **kwargs):
        if getattr(repeating, 'on', False):
            return wrapped(*args, **kwargs)
        try:
            new_args, new_kwargs, passed = without_rng(args, kwargs)
            helper_answer = answer(new_args, new_kwargs)
        except Exception:  # The arguments do not fit the function.
            record(name, 'not bound', '-', False, True)
            return wrapped(*args, **kwargs)
        before, failed = global_state(), True
        if not passed:
            try:
                result = wrapped(*args, **kwargs)
                failed = False
                return result
            finally:
                record(name, 'direct', helper_answer, global_state() != before, failed)
        saved = np.random.get_state()
        repeating.on = True
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                wrapped(*new_args, **new_kwargs)
            failed = False
        except Exception:
            pass
        finally:
            used = global_state() != before
            np.random.set_state(saved)
            repeating.on = False
        record(name, 'repeated', helper_answer, used, failed)
        return wrapped(*args, **kwargs)

    return watched


def pytest_unconfigure(config):
    """Write the results of this process."""
    rows = [[*key, count, examples[key]] for key, count in calls.items()]
    Path(os.environ['RNG_WATCH_OUT']).write_text(
        json.dumps({'rows': rows, 'decorated': sorted(decorated)}))


def summarize(folder):
    """Print a summary of the result files in `folder`."""
    totals, first, names = collections.Counter(), {}, set()
    files = sorted(Path(folder).glob('*.json'))
    for path in files:
        data = json.loads(path.read_text())
        names.update(data['decorated'])
        for *key, count, example in data['rows']:
            totals[Key(*key)] += count
            first.setdefault(Key(*key), example)
    print(f'{len(files)} files, {len(names)} decorated functions, {totals.total()} calls')
    print('never called:', sorted(names - {key.function for key in totals}) or 'none')
    by_answer = collections.Counter()
    for key, count in totals.items():
        by_answer[key.helper, key.how, 'used' if key.used else 'not used',
                  'error' if key.failed else 'no error'] += count
    for group, count in sorted(by_answer.items()):
        print(f'{count:6d}', *group, sep=' | ')
    for title, test in {
            'Helper wrongly returns False:': lambda k: k.helper == 'False' and k.used,
            'Needless warning (finished without the global RNG):':
                lambda k: k.helper in ('True', 'none') and not k.used and not k.failed}.items():
        print(title)
        for key, count in sorted(totals.items()):
            if test(key):
                print(f'{count:6d}', key.function, key.how, first[key], sep=' | ')


if __name__ == '__main__':
    summarize(sys.argv[1])
else:
    # SciPy modules apply the decorator at import, so replace it before that.
    import scipy._lib._util as _util
    _original = _util._transition_to_rng

    def _transition_to_rng(old_name, *args, uses_global_rng=None, **kwargs):
        decorate = _original(old_name, *args, uses_global_rng=uses_global_rng, **kwargs)
        return lambda func: watch(func, decorate(func), old_name, uses_global_rng)

    _util._transition_to_rng = _transition_to_rng
