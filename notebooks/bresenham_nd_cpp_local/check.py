import itertools
import numpy as np
from _bresenham import _line, _bresenham_nd
import _bresenham_cpp as cpp

# Full ±7 box in 2-D: all four functions agree.
R = range(-7, 8)
n = bad = 0
for a, b, c, d in itertools.product(R, repeat=4):
    s = np.array([a, b], np.intp); e = np.array([c, d], np.intp)
    ref = np.stack(_line(a, b, c, d))
    for got in (_bresenham_nd(s, e), cpp.bresenham_nd(s, e),
                cpp.bresenham_nd_runtime(s, e), np.stack(cpp.line(a, b, c, d))):
        bad += not np.array_equal(ref, got)
    n += 1
print(f"2-D ±7 box: {n} segments, mismatches {bad}")

# Random N-D, including long lines and ndim past the templated sizes.
rng = np.random.default_rng(0)
bad = n = 0
for ndim in range(1, 7):
    for _ in range(3000):
        hi = rng.choice([5, 50, 5000])
        s = rng.integers(-hi, hi, ndim).astype(np.intp)
        e = rng.integers(-hi, hi, ndim).astype(np.intp)
        ref = _bresenham_nd(s, e)
        for got in (cpp.bresenham_nd(s, e), cpp.bresenham_nd_runtime(s, e),
                    cpp.bresenham_nd(tuple(s.tolist()), list(e.tolist()))):
            bad += not np.array_equal(ref, got) or got.dtype != ref.dtype
        n += 1
print(f"N-D (1-6 dims): {n} segments, mismatches {bad}")

# Error handling matches.
for args in [((1, 2), (1, 2, 3)), ((), ()), (np.zeros(33, np.intp),) * 2]:
    for f in (_bresenham_nd, cpp.bresenham_nd):
        try:
            f(*(np.asarray(x, np.intp) for x in args))
        except ValueError as exc:
            print(f.__name__, "ValueError:", exc)
