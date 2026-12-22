# ITK `BresenhamLine`, compiled

Checks the Python ports of ITK's `BresenhamLine` against ITK's own code.

ITK's Python wheels wrap neither `BresenhamLine` nor the line iterators, and
do not ship C++ headers. So this folder compiles ITK's implementation
directly, with small stand-ins for the ITK types it uses.

## Files

| File | What it is |
| --- | --- |
| `itkBresenhamLine.h`, `itkBresenhamLine.hxx` | Copied unmodified from ITK v5.4.0 (`Modules/Core/Common/include`). Apache-2.0; see `LICENSE-ITK`. |
| `itkVector.h` | Stand-ins for `Vector`, `Index`, `Offset`, `Point` and `Math::abs`, written for this repo. The arithmetic follows ITK v5.4.0: `Vector<float>::Normalize` uses a double norm and stores each component as float (`itkVector.hxx`). |
| `itkIndex.h`, `itkPoint.h`, `itkMath.h` | Include `itkVector.h`, so the ITK files' includes resolve. |
| `driver.cxx` | Reads `ndim a_0 ... b_0 ...` per line from stdin; prints the indices `BuildLine(a, b)` returns, as `i,j;i,j;...`. Handles 2-D to 6-D. |
| `compare_itk.py` | Compares the compiled output with the Python ports. |
| `LICENSE-ITK` | ITK's license (Apache-2.0), for the two ITK files. |

## Build and run

From the repository root:

```bash
make notebooks/bresenham_nd_fixtures/itk_harness/itk_bresenham
```

or from this folder, `make` (same binary; see `Makefile`).
Then, from this folder:

```bash
python compare_itk.py
```

## Result

Every 2-D pair in a ±7 box, and 3,000 random segments in each of 3-D to 6-D:

| ndim | pairs | `references.itk_line` | notebook `itk_line` | ITK keeps the true delta | `itk_integer_walker` on those |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 50625 | 100% | 100% | 11769 | 11769 / 11769 |
| 3 | 3000 | 100% | 100% | 525 | 525 / 525 |
| 4 | 3000 | 100% | 100% | 290 | 290 / 290 |
| 5 | 3000 | 100% | 100% | 109 | 109 / 109 |
| 6 | 3000 | 100% | 100% | 40 | 40 / 40 |

- `references.itk_line`, which generated the fixtures, reproduces ITK
  exactly. It normalizes in double precision where ITK uses float, but that
  never changed the integer `LastIndex` on these segments.
- The `itk_line` in `bresenham_nd_cython.md` also reproduces ITK exactly.
  (This comparison first found that it returned two pixels for zero-length
  lines, `start == stop`, where ITK returns one; that is now fixed. The
  notebook's own corpora exclude zero-length lines, so its results were not
  affected.)
- Where ITK's float `LastIndex` equals the true delta `p1 - p0`, ITK gives
  exactly the pixels of `itk_integer_walker`, which the notebook shows is the
  same rule as `_bresenham_nd`.

## Limits

The stand-ins are not ITK's own headers. A different compiler, or ITK's
build flags (for example fused multiply-add in the squared norm), could
change rare results near integer boundaries. For a full check, compile
`driver.cxx` against an installed ITK (for example, `brew install itk`).
