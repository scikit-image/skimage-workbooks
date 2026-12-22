import time
import numpy as np
from _bresenham import _line
from _bresenham_capi import _line_capi, _bresenham_nd_capi_best
import _bresenham_cpp as cpp

L = 100_000
names = ["_line", "_line_capi", "C++ line", "capi_best", "C++ best", "C++ branch"]
print(f"2-D, length {L}, ns per pixel: min over 40 interleaved rounds (median in brackets)")
print(f"{'slope':>10}" + "".join(f"{c:>16}" for c in names))
for sname, minor in (("0", 0), ("3/7", 3 * L // 7), ("0.4142..", int(L * 0.41421356)),
                     ("0.6180..", int(L * 0.61803399)), ("1", L)):
    a, b, c, d = 0, 0, minor, L
    s, e = np.array([a, b], np.intp), np.array([c, d], np.intp)
    fs = [lambda: _line(a, b, c, d), lambda: _line_capi(a, b, c, d),
          lambda: cpp.line(a, b, c, d), lambda: _bresenham_nd_capi_best(s, e),
          lambda: cpp.bresenham_nd_best(s, e), lambda: cpp.bresenham_nd_branch(s, e)]
    times = [[] for _ in fs]
    for _ in range(40):
        for j, f in enumerate(fs):
            t0 = time.perf_counter()
            for _ in range(3): f()
            times[j].append((time.perf_counter() - t0) / 3 / (L + 1) * 1e9)
    print(f"{sname:>10}" + "".join(f"{min(t):8.2f} ({np.median(t):4.2f})" for t in times))
