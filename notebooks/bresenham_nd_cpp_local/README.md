# N-D Bresenham: Cython, C-API Cython and C++ compared

How close can a generic N-D Bresenham get to the speed of the dedicated 2-D
Cython `_line`? This folder holds the extension modules and scripts used to
answer that, and a small study of why a `while` beats an `if` in the inner
loop. It is a companion to `../bresenham_nd_cython.md`; the `while` finding
is summarised in `../on_lines.md`.

All modules give the same output as the current Cython `_bresenham_nd`
(and, in 2-D, `_line`), checked by `check.py` and `bench_capi.py`.

Timings were measured on an Apple M2 (Apple clang 21, NumPy 2.5, Cython 3.3,
Python 3.12). Expect different numbers on other machines.

## Modules

| Module | Source | What it is |
| --- | --- | --- |
| `_bresenham` | `../bresenham_nd_local/_bresenham.pyx` | The current Cython `_line` and `_bresenham_nd` (shared with `bresenham_nd_cython.md`). |
| `_bresenham_capi` | `_bresenham_capi.pyx` | The same algorithms in Cython, with NumPy C-API allocation and raw pointers; plus `_bresenham_nd_capi_best`, which picks a kernel per call. |
| `_bresenham_cpp` | `_bresenham_cpp.cpp` | A plain CPython / NumPy C-API extension in C++: a port of `_line`, and N-D walkers in several kernel shapes (uniform branchless, branchy, rows, hybrid, and `bresenham_nd_best`). |

## Build

From this folder, with the workbooks environment:

```bash
make
```

(`make extensions` is the same; it runs `python setup.py build_ext --inplace`.)

All three modules build with `-O3`. Generated C, objects and build folders
are git-ignored.

## Scripts

| Script | What it does |
| --- | --- |
| `check.py` | Equality of the C++ module against the current Cython, in 1-D to 6-D and on the 2-D ±7 box. |
| `bench.py` | First comparison: the notebook's own timing loop, call-only timings, long lines. |
| `bench_long.py` | Kernel variants on long lines and on the ±7 box. |
| `bench_final.py` | Uniform, branchy and hybrid kernels; runs used for the C++ results. |
| `bench_capi.py` | Equality checks for the C-API Cython module, then C-API Cython against C++. |
| `bench_2d.py` | 2-D long lines, best of 40 interleaved rounds, for stable minimums. |

Run each with `python <script>` from this folder, after building.

## `asm_study/`: `if` against `while`

Why writing the minor-axis step as `while score >= 0` was about twice as fast
as `if score >= 0`: with `if`, Clang turns the step into branchless
arithmetic (a sign mask with `bic`), which makes every pixel wait about
3 cycles on the `score` chain; `while` keeps a well-predicted branch.

| File | What it is |
| --- | --- |
| `kernels.c` | The 2-D walk in four shapes: `if`, `while`, `if` with an empty `asm` barrier, explicit mask. |
| `bench.c` | Times the four kernels in plain C (ns and cycles per pixel). |
| `chain.c` | Times the `score` dependency chain alone, in inline assembly. |
| `generic.c` | The C++ `walk_branch<2>` loop shape, which keeps its branch. |
| `clearer.c`, `clearer_cpp.cpp`, `bench_clearer.c` | Other spellings tried (`if`/`else`, `__builtin_expect`, `[[unlikely]]`, a named barrier macro) and their timing. |

Build and inspect, from this folder with `make asm_study`, or from
`asm_study/` with `make` (see `asm_study/Makefile`). Run `./bench`, `./chain`,
and so on from `asm_study/`.

The x86 lines show only what Clang emits for x86-64; nothing here was timed
on an x86 machine.
