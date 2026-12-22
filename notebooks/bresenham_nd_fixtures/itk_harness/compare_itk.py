"""Compare the compiled ITK BresenhamLine with the Python ports in this repo.

Build the harness first (see README.md), then run from this folder:

    python compare_itk.py

Compares `itk::BresenhamLine<N>::BuildLine(p0, p1)`, compiled from the ITK
v5.4.0 source, with:

* `references.itk_line`, the port used to generate the fixtures;
* `itk_line`, as defined in `bresenham_nd_cython.md`;
* `itk_integer_walker` from `bresenham_nd_cython.md`, which runs ITK's
  integer core on the true delta `p1 - p0`, on the segments where ITK's own
  float `LastIndex` equals that delta (so the two should agree).
"""

import ast
import itertools
import re
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ITK_BIN = HERE / "itk_bresenham"
NOTEBOOK = HERE.parent.parent / "bresenham_nd_cython.md"


def notebook_functions(names):
    """Function objects named `names`, from the notebook's code cells."""
    text = NOTEBOOK.read_text()
    cells = re.findall(r"```\{code-cell\}[^\n]*\n(.*?)```", text, re.S)
    ns = {"np": np}
    for cell in cells:
        for node in ast.parse(cell).body:
            if isinstance(node, ast.FunctionDef) and node.name in names:
                exec(compile(ast.Module([node], []), str(NOTEBOOK), "exec"), ns)
    return {name: ns[name] for name in names}


def itk_compiled(pairs):
    """Pixels from the compiled harness, one list of tuples per pair."""
    lines = [f"{len(a)} {' '.join(map(str, a))} {' '.join(map(str, b))}" for a, b in pairs]
    out = subprocess.run(
        [str(ITK_BIN)], input="\n".join(lines) + "\n", capture_output=True, text=True,
        check=True,
    ).stdout
    return [
        [tuple(int(v) for v in p.split(",")) for p in row.split(";")]
        for row in out.splitlines()
    ]


def itk_last_index_float32(p0, p1):
    """ITK's `LastIndex`, computed in ITK's precision.

    As in itkBresenhamLine.hxx and itkVector.hxx (v5.4.0): the norm is double,
    each normalized component is stored as float, and ``length * Direction[i]``
    is a float product, truncated to an integer.
    """
    p0, p1 = np.asarray(p0), np.asarray(p1)
    length = max(abs(int(a) - int(b)) + 1 for a, b in zip(p0, p1)) + 1
    direction = p1.astype(np.float32) - p0.astype(np.float32)
    norm = np.sqrt(np.sum(direction.astype(np.float64) ** 2))
    if norm < np.finfo(np.float64).eps:
        return np.zeros(len(p0), dtype=int)
    direction = (direction.astype(np.float64) * (1.0 / norm)).astype(np.float32)
    return np.array([int(np.float32(length) * d) for d in direction])


def as_tuples(pixels):
    return [tuple(int(v) for v in p) for p in pixels]


def main():
    import sys

    sys.path.insert(0, str(HERE.parent))
    import references

    nb = notebook_functions({"itk_last_index", "itk_line", "itk_integer_walker"})

    corpora = {
        2: [((a, b), (c, d)) for a, b, c, d in itertools.product(range(-7, 8), repeat=4)]
    }
    rng = np.random.default_rng(0)
    for ndim in range(3, 7):
        corpora[ndim] = [
            (tuple(rng.integers(-15, 16, ndim).tolist()),
             tuple(rng.integers(-15, 16, ndim).tolist()))
            for _ in range(3000)
        ]

    print("Agreement with the compiled ITK BresenhamLine::BuildLine(p0, p1)")
    print(f"{'ndim':>4}{'pairs':>8}{'references':>12}{'notebook':>10}"
          f"{'true delta':>12}{'walker':>14}")
    for ndim, pairs in corpora.items():
        itk = itk_compiled(pairs)
        n = len(pairs)
        refs = sum(as_tuples(references.itk_line(a, b)) == got for (a, b), got in zip(pairs, itk))
        nbk = sum(as_tuples(nb["itk_line"](a, b)) == got for (a, b), got in zip(pairs, itk))
        intact = [
            ((a, b), got) for (a, b), got in zip(pairs, itk)
            if np.array_equal(itk_last_index_float32(a, b), np.subtract(b, a))
        ]
        walker = sum(as_tuples(nb["itk_integer_walker"](a, b)) == got for (a, b), got in intact)
        print(f"{ndim:>4}{n:>8}{refs / n:>12.1%}{nbk / n:>10.1%}"
              f"{len(intact):>12}{walker:>8}/{len(intact)}")
    print("\nreferences: references.itk_line; notebook: itk_line in "
          "bresenham_nd_cython.md;\ntrue delta: segments where ITK's float "
          "LastIndex equals p1 - p0;\nwalker: itk_integer_walker on those segments.")


if __name__ == "__main__":
    main()
