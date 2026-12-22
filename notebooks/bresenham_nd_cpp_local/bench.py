import itertools, time
import numpy as np
from _bresenham import _line, _bresenham_nd
import _bresenham_cpp as cpp

def bench(fn, warmup=2, reps=15):
    for _ in range(warmup):
        fn()
    best = float("inf")
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); best = min(best, time.perf_counter() - t0)
    return best

R = range(-7, 8)
box = [((a, b), (c, d)) for a, b, c, d in itertools.product(R, repeat=4)]
N = len(box)
starts = np.array([p for p, _ in box], dtype=np.intp)
stops = np.array([q for _, q in box], dtype=np.intp)

print("A. notebook harness (row views, int() per coordinate), ±7 box, ns/call")
res = {}
res["_line (Cython)"] = bench(lambda: [_line(int(p[0]), int(p[1]), int(q[0]), int(q[1])) for p, q in zip(starts, stops)])
res["line (C++)"] = bench(lambda: [cpp.line(int(p[0]), int(p[1]), int(q[0]), int(q[1])) for p, q in zip(starts, stops)])
res["_bresenham_nd (Cython)"] = bench(lambda: [_bresenham_nd(p, q) for p, q in zip(starts, stops)])
res["bresenham_nd (C++)"] = bench(lambda: [cpp.bresenham_nd(p, q) for p, q in zip(starts, stops)])
for k, v in res.items():
    print(f"  {k:<26}{v / N * 1e9:8.0f}")

print("B. call only: arguments prepared in advance, ±7 box, ns/call")
ints = [(a, b, c, d) for (a, b), (c, d) in box]
arrs = [(np.array(p, np.intp), np.array(q, np.intp)) for p, q in box]
tups = box
rows = {}
rows["_line (Cython), ints"] = bench(lambda: [_line(*x) for x in ints])
rows["line (C++), ints"] = bench(lambda: [cpp.line(*x) for x in ints])
rows["_bresenham_nd (Cython), arrays"] = bench(lambda: [_bresenham_nd(*x) for x in arrs])
rows["bresenham_nd (C++), arrays"] = bench(lambda: [cpp.bresenham_nd(*x) for x in arrs])
rows["bresenham_nd_runtime (C++), arrays"] = bench(lambda: [cpp.bresenham_nd_runtime(*x) for x in arrs])
rows["bresenham_nd (C++), tuples"] = bench(lambda: [cpp.bresenham_nd(*x) for x in tups])
rows["empty loop, ints"] = bench(lambda: [None for x in ints])
for k, v in rows.items():
    print(f"  {k:<36}{v / N * 1e9:8.0f}")

print("C. one long 2-D line, slope 3/7, ns per pixel")
print(f"  {'length':>8}{'_line':>8}{'cy nd':>8}{'C++ line':>9}{'C++ nd':>8}{'C++ rt':>8}")
for L in (10, 100, 1000, 10_000, 100_000, 1_000_000):
    a, b, c, d = 0, 0, 3 * L // 7, L
    s, e = np.array([a, b], np.intp), np.array([c, d], np.intp)
    reps = max(3, 200_000 // L)
    t = [bench(lambda: [f() for _ in range(reps)], reps=7) / reps / (L + 1) * 1e9
         for f in (lambda: _line(a, b, c, d), lambda: _bresenham_nd(s, e),
                   lambda: cpp.line(a, b, c, d), lambda: cpp.bresenham_nd(s, e),
                   lambda: cpp.bresenham_nd_runtime(s, e))]
    print(f"  {L:>8}" + "".join(f"{x:8.2f}" for x in t))

print("D. 3-D and 5-D long lines (length 100,000), ns per pixel")
for ndim in (3, 5):
    s = np.zeros(ndim, np.intp); e = np.array([100_000 - 13 * i for i in range(ndim)], np.intp)
    t = [bench(lambda: [f() for _ in range(5)], reps=7) / 5 / 100_001 * 1e9
         for f in (lambda: _bresenham_nd(s, e), lambda: cpp.bresenham_nd(s, e),
                   lambda: cpp.bresenham_nd_runtime(s, e))]
    print(f"  ndim {ndim}: Cython {t[0]:.2f}  C++ {t[1]:.2f}  C++ runtime-ndim {t[2]:.2f}")
