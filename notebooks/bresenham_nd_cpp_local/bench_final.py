import itertools, time
import numpy as np
from _bresenham import _line, _bresenham_nd
import _bresenham_cpp as cpp

def best(fn, reps=9):
    for _ in range(2): fn()
    b = float("inf")
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); b = min(b, time.perf_counter() - t0)
    return b

L = 100_000
print(f"2-D, length {L}, ns per pixel")
cols = ["_line", "Cy nd", "C++ line", "uniform", "branch", "hybrid", "hyb rt"]
print(f"{'slope':>10}" + "".join(f"{c:>9}" for c in cols))
for name, minor in (("0", 0), ("3/7", 3 * L // 7), ("0.4142..", int(L * 0.41421356)),
                    ("0.6180..", int(L * 0.61803399)), ("1", L)):
    a, b, c, d = 0, 0, minor, L
    s, e = np.array([a, b], np.intp), np.array([c, d], np.intp)
    fs = [lambda: _line(a, b, c, d), lambda: _bresenham_nd(s, e),
          lambda: cpp.line(a, b, c, d), lambda: cpp.bresenham_nd(s, e),
          lambda: cpp.bresenham_nd_branch(s, e), lambda: cpp.bresenham_nd_hybrid(s, e),
          lambda: cpp.bresenham_nd_hybrid_runtime(s, e)]
    print(f"{name:>10}" + "".join(
        f"{best(lambda: [f() for _ in range(5)]) / 5 / (L + 1) * 1e9:9.2f}" for f in fs))

print(f"\nN-D, length {L}, ns per point")
cols = ["Cy nd", "uniform", "branch", "hybrid", "hyb rt"]
print(f"{'ndim':>10}" + "".join(f"{c:>9}" for c in cols))
fr = (0.41421356, 0.61803399, 0.7320508, 0.2360679, 0.1622776, 0.8284271, 0.5)
for ndim in (3, 4, 5, 8):
    s = np.zeros(ndim, np.intp)
    e = np.array([L] + [int(L * f) for f in fr[: ndim - 1]], np.intp)
    fs = [lambda: _bresenham_nd(s, e), lambda: cpp.bresenham_nd(s, e),
          lambda: cpp.bresenham_nd_branch(s, e), lambda: cpp.bresenham_nd_hybrid(s, e),
          lambda: cpp.bresenham_nd_hybrid_runtime(s, e)]
    print(f"{ndim:>10}" + "".join(
        f"{best(lambda: [f() for _ in range(5)]) / 5 / (L + 1) * 1e9:9.2f}" for f in fs))

box = [((a, b), (c, d)) for a, b, c, d in itertools.product(range(-7, 8), repeat=4)]
N = len(box)
ints = [(a, b, c, d) for (a, b), (c, d) in box]
arrs = [(np.array(p, np.intp), np.array(q, np.intp)) for p, q in box]
print("\nshort lines, ±7 box (lengths 0-14), call only, ns/call")
for name, fn in (("_line (Cython), ints", lambda: [_line(*x) for x in ints]),
                 ("_bresenham_nd (Cython), arrays", lambda: [_bresenham_nd(*x) for x in arrs]),
                 ("line (C++), ints", lambda: [cpp.line(*x) for x in ints]),
                 ("uniform (C++), arrays", lambda: [cpp.bresenham_nd(*x) for x in arrs]),
                 ("hybrid (C++), arrays", lambda: [cpp.bresenham_nd_hybrid(*x) for x in arrs]),
                 ("hybrid (C++), tuples", lambda: [cpp.bresenham_nd_hybrid(*x) for x in box])):
    print(f"  {name:<32}{best(fn) / N * 1e9:7.0f}")
