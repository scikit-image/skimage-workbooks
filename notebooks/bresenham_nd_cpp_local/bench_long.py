import time
import numpy as np
from _bresenham import _line, _bresenham_nd
import _bresenham_cpp as cpp

def per_pixel(f, L, reps):
    for _ in range(2): f()
    best = float("inf")
    for _ in range(9):
        t0 = time.perf_counter()
        for _ in range(reps): f()
        best = min(best, time.perf_counter() - t0)
    return best / reps / (L + 1) * 1e9

L = 100_000
cols = ["_line", "Cy nd", "C++ line", "uniform", "branch", "rows", "rows rt"]
print(f"2-D, length {L}, ns per pixel")
print(f"{'slope':>10}" + "".join(f"{c:>9}" for c in cols))
for name, minor in (("0", 0), ("3/7", 3 * L // 7), ("0.4142..", int(L * 0.41421356)),
                    ("0.6180..", int(L * 0.61803399)), ("1", L)):
    a, b, c, d = 0, 0, minor, L
    s, e = np.array([a, b], np.intp), np.array([c, d], np.intp)
    fs = [lambda: _line(a, b, c, d), lambda: _bresenham_nd(s, e),
          lambda: cpp.line(a, b, c, d), lambda: cpp.bresenham_nd(s, e),
          lambda: cpp.bresenham_nd_branch(s, e), lambda: cpp.bresenham_nd_rows(s, e),
          lambda: cpp.bresenham_nd_rows_runtime(s, e)]
    print(f"{name:>10}" + "".join(f"{per_pixel(f, L, 5):9.2f}" for f in fs))

print(f"\nN-D, length {L}, ns per pixel (per point, all axes)")
cols = ["Cy nd", "uniform", "branch", "rows", "rows rt"]
print(f"{'ndim':>10}" + "".join(f"{c:>9}" for c in cols))
for ndim in (3, 4, 5, 8):
    s = np.zeros(ndim, np.intp)
    e = np.array([L] + [int(L * f) for f in (0.41421356, 0.61803399, 0.7320508, 0.2360679, 0.1622776, 0.8284271, 0.5)][: ndim - 1], np.intp)
    fs = [lambda: _bresenham_nd(s, e), lambda: cpp.bresenham_nd(s, e),
          lambda: cpp.bresenham_nd_branch(s, e), lambda: cpp.bresenham_nd_rows(s, e),
          lambda: cpp.bresenham_nd_rows_runtime(s, e)]
    print(f"{ndim:>10}" + "".join(f"{per_pixel(f, L, 5):9.2f}" for f in fs))

print("\nshort lines: ±7 box, call only, ns/call")
import itertools
box = [((a, b), (c, d)) for a, b, c, d in itertools.product(range(-7, 8), repeat=4)]
ints = [(a, b, c, d) for (a, b), (c, d) in box]
arrs = [(np.array(p, np.intp), np.array(q, np.intp)) for p, q in box]
def t(fn):
    for _ in range(2): fn()
    best = float("inf")
    for _ in range(11):
        t0 = time.perf_counter(); fn(); best = min(best, time.perf_counter() - t0)
    return best / len(box) * 1e9
for name, fn in (("_line, ints", lambda: [_line(*x) for x in ints]),
                 ("Cy nd, arrays", lambda: [_bresenham_nd(*x) for x in arrs]),
                 ("C++ line, ints", lambda: [cpp.line(*x) for x in ints]),
                 ("C++ uniform, arrays", lambda: [cpp.bresenham_nd(*x) for x in arrs]),
                 ("C++ branch, arrays", lambda: [cpp.bresenham_nd_branch(*x) for x in arrs]),
                 ("C++ rows, arrays", lambda: [cpp.bresenham_nd_rows(*x) for x in arrs]),
                 ("C++ rows rt, arrays", lambda: [cpp.bresenham_nd_rows_runtime(*x) for x in arrs])):
    print(f"  {name:<22}{t(fn):7.0f}")
