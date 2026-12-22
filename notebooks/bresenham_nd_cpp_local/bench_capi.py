import itertools, time
import numpy as np
from _bresenham import _line, _bresenham_nd
from _bresenham_capi import _line_capi, _bresenham_nd_capi, _bresenham_nd_capi_best
import _bresenham_cpp as cpp

# Equality.
bad = n = 0
for a, b, c, d in itertools.product(range(-7, 8), repeat=4):
    s = np.array([a, b], np.intp); e = np.array([c, d], np.intp)
    ref = np.stack(_line(a, b, c, d))
    for got in (np.stack(_line_capi(a, b, c, d)), _bresenham_nd_capi(s, e),
                _bresenham_nd_capi_best(s, e), _bresenham_nd_capi_best((a, b), [c, d])):
        bad += not np.array_equal(ref, got)
    n += 1
rng = np.random.default_rng(4)
for ndim in range(1, 9):
    for _ in range(3000):
        hi = rng.choice([3, 50, 5000])
        s = rng.integers(-hi, hi, ndim).astype(np.intp); e = rng.integers(-hi, hi, ndim).astype(np.intp)
        r = rng.random()
        if r < 0.1: e = s.copy()
        elif r < 0.3:
            k = rng.integers(0, ndim); e[k] = s[k]
            if ndim > 1: e[(k + 1) % ndim] = s[(k + 1) % ndim] + np.max(np.abs(e - s))
        ref = _bresenham_nd(s, e)
        bad += (not np.array_equal(ref, _bresenham_nd_capi(s, e))) + (not np.array_equal(ref, _bresenham_nd_capi_best(s, e)))
        n += 1
print(f"equality: {n} segments, mismatches {bad}")

def best(fn, reps=11):
    for _ in range(2): fn()
    b = float("inf")
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); b = min(b, time.perf_counter() - t0)
    return b

box = [((a, b), (c, d)) for a, b, c, d in itertools.product(range(-7, 8), repeat=4)]
N = len(box)
ints = [(a, b, c, d) for (a, b), (c, d) in box]
arrs = [(np.array(p, np.intp), np.array(q, np.intp)) for p, q in box]
print("\nshort lines, ±7 box, call only, ns/call")
for name, fn in (
        ("Cython _line (current)", lambda: [_line(*x) for x in ints]),
        ("Cython _line_capi", lambda: [_line_capi(*x) for x in ints]),
        ("C++ line", lambda: [cpp.line(*x) for x in ints]),
        ("Cython _bresenham_nd (current)", lambda: [_bresenham_nd(*x) for x in arrs]),
        ("Cython _bresenham_nd_capi", lambda: [_bresenham_nd_capi(*x) for x in arrs]),
        ("Cython _bresenham_nd_capi_best", lambda: [_bresenham_nd_capi_best(*x) for x in arrs]),
        ("C++ bresenham_nd_best", lambda: [cpp.bresenham_nd_best(*x) for x in arrs]),
        ("Cython capi_best, tuples", lambda: [_bresenham_nd_capi_best(*x) for x in box]),
        ("C++ best, tuples", lambda: [cpp.bresenham_nd_best(*x) for x in box])):
    print(f"  {name:<34}{best(fn) / N * 1e9:7.0f}")

L = 100_000
print(f"\n2-D, length {L}, ns per pixel")
cols = ["_line", "_line_capi", "C++ line", "nd_capi", "capi_best", "C++ best"]
print(f"{'slope':>10}" + "".join(f"{c:>11}" for c in cols))
for name, minor in (("0", 0), ("3/7", 3 * L // 7), ("0.4142..", int(L * 0.41421356)),
                    ("0.6180..", int(L * 0.61803399)), ("1", L)):
    a, b, c, d = 0, 0, minor, L
    s, e = np.array([a, b], np.intp), np.array([c, d], np.intp)
    fs = [lambda: _line(a, b, c, d), lambda: _line_capi(a, b, c, d),
          lambda: cpp.line(a, b, c, d), lambda: _bresenham_nd_capi(s, e),
          lambda: _bresenham_nd_capi_best(s, e), lambda: cpp.bresenham_nd_best(s, e)]
    print(f"{name:>10}" + "".join(
        f"{best(lambda: [f() for _ in range(5)], 9) / 5 / (L + 1) * 1e9:11.2f}" for f in fs))

print(f"\nN-D, length {L}, ns per point")
cols = ["Cy nd", "nd_capi", "capi_best", "C++ best", "C++ unif rt"]
print(f"{'ndim':>10}" + "".join(f"{c:>12}" for c in cols))
fr = (0.41421356, 0.61803399, 0.7320508, 0.2360679, 0.1622776, 0.8284271, 0.5)
for ndim in (3, 4, 5, 8):
    s = np.zeros(ndim, np.intp)
    e = np.array([L] + [int(L * f) for f in fr[: ndim - 1]], np.intp)
    fs = [lambda: _bresenham_nd(s, e), lambda: _bresenham_nd_capi(s, e),
          lambda: _bresenham_nd_capi_best(s, e), lambda: cpp.bresenham_nd_best(s, e),
          lambda: cpp.bresenham_nd_runtime(s, e)]
    print(f"{ndim:>10}" + "".join(
        f"{best(lambda: [f() for _ in range(5)], 9) / 5 / (L + 1) * 1e9:12.2f}" for f in fs))
