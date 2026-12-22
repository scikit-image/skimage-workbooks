"""Build the three Bresenham modules in place, all with the same flags.

Run from this folder: ``python setup.py build_ext --inplace``.

``_bresenham`` is built from the shared source in ``../bresenham_nd_local``
(the module ``bresenham_nd_cython.md`` uses), so there is one copy to edit.
"""
import os
from pathlib import Path

import numpy as np
from Cython.Build import cythonize
from setuptools import Extension, setup

HERE = Path(__file__).parent
SHARED_PYX = HERE.parent / "bresenham_nd_local" / "_bresenham.pyx"
flags = ["-O3"]

setup(
    ext_modules=cythonize(
        [Extension("_bresenham", [os.path.relpath(SHARED_PYX, HERE)],
                   include_dirs=[np.get_include()], extra_compile_args=flags),
         Extension("_bresenham_capi", ["_bresenham_capi.pyx"],
                   include_dirs=[np.get_include()], extra_compile_args=flags)],
        language_level=3,
    )
    + [Extension("_bresenham_cpp", ["_bresenham_cpp.cpp"], language="c++",
                 include_dirs=[np.get_include()],
                 extra_compile_args=flags + ["-std=c++17"])],
)
