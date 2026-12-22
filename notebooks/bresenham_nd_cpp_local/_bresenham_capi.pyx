#cython: cdivision=True
#cython: boundscheck=False
#cython: nonecheck=False
#cython: wraparound=False
"""Cython Bresenham with NumPy C-API allocation and raw pointers.

Same algorithms as `_bresenham.pyx`, minus the Python-level calls:
no `np.zeros` / `np.empty` / `np.asarray`, no typed memoryviews.

- `_line_capi`: `_line` algorithm.
- `_bresenham_nd_capi`: `_bresenham_nd` algorithm (major-axis branch kept).
- `_bresenham_nd_capi_best`: per-call kernel choice as in the C++ module
  (ramps / branchy 2-D / uniform branchless), runtime ndim only.
"""
cimport numpy as cnp

cnp.import_array()

DEF MAXD = 64  # NPY_MAXDIMS in NumPy 2


cdef inline cnp.ndarray _as_intp_1d(object obj):
    """`obj` itself if a contiguous aligned 1-D intp array, else a converted copy."""
    cdef cnp.ndarray arr
    if cnp.PyArray_Check(obj):
        arr = <cnp.ndarray>obj
        if (cnp.PyArray_NDIM(arr) == 1
                and cnp.PyArray_TYPE(arr) == cnp.NPY_INTP
                and cnp.PyArray_IS_C_CONTIGUOUS(arr)
                and cnp.PyArray_ISALIGNED(arr)):
            return arr
    return <cnp.ndarray>cnp.PyArray_FROMANY(
        obj, cnp.NPY_INTP, 1, 1,
        cnp.NPY_ARRAY_IN_ARRAY | cnp.NPY_ARRAY_FORCECAST)


def _line_capi(Py_ssize_t r0, Py_ssize_t c0, Py_ssize_t r1, Py_ssize_t c1):
    """2-D early-step Bresenham; `_line` with C-API allocation."""
    cdef bint steep = 0
    cdef Py_ssize_t r = r0, c = c0, t
    cdef Py_ssize_t dr = abs(r1 - r0)
    cdef Py_ssize_t dc = abs(c1 - c0)
    cdef Py_ssize_t sr, sc, d, i
    cdef cnp.npy_intp n = (dc if dc > dr else dr) + 1
    cdef cnp.ndarray rr = cnp.PyArray_EMPTY(1, &n, cnp.NPY_INTP, 0)
    cdef cnp.ndarray cc = cnp.PyArray_EMPTY(1, &n, cnp.NPY_INTP, 0)
    cdef cnp.npy_intp* pr = <cnp.npy_intp*>cnp.PyArray_DATA(rr)
    cdef cnp.npy_intp* pc = <cnp.npy_intp*>cnp.PyArray_DATA(cc)

    with nogil:
        sc = 1 if (c1 - c) > 0 else -1
        sr = 1 if (r1 - r) > 0 else -1
        if dr > dc:
            steep = 1
            t = r; r = c; c = t
            t = dr; dr = dc; dc = t
            t = sr; sr = sc; sc = t
        d = 2 * dr - dc
        for i in range(dc):
            if steep:
                pr[i] = c
                pc[i] = r
            else:
                pr[i] = r
                pc[i] = c
            # The `while` below is logically equivalent to `if`, because it
            # runs at most once (minor delta <= major delta). However, `while`
            # has the practical effect of pressing the compiler to leave the
            # body as a branch, instead of converting it into branchless
            # machine code. For this particular case, hardware branch
            # prediction is usually correct, so the branched version can be up
            # to about twice as fast as the branchless one (Apple M2).
            while d >= 0:
                r = r + sr
                d = d - 2 * dc
            c = c + sc
            d = d + 2 * dr
        pr[dc] = r1
        pc[dc] = c1
    return rr, cc


cdef inline cnp.ndarray _setup(cnp.ndarray a, cnp.ndarray b,
                               cnp.npy_intp* delta, cnp.npy_intp* step,
                               cnp.npy_intp* n_steps_out):
    """Check arguments, find deltas and steps, allocate (ndim, n) output."""
    cdef cnp.npy_intp ndim = cnp.PyArray_DIM(a, 0)
    if cnp.PyArray_DIM(b, 0) != ndim:
        raise ValueError("start and stop must have the same length")
    if ndim < 1:
        raise ValueError("start and stop must have length at least 1")
    if ndim > MAXD:
        raise ValueError(f"ndim={ndim} exceeds limit of {MAXD}")
    cdef cnp.npy_intp* s = <cnp.npy_intp*>cnp.PyArray_DATA(a)
    cdef cnp.npy_intp* e = <cnp.npy_intp*>cnp.PyArray_DATA(b)
    cdef cnp.npy_intp i, d, n_steps = 0
    for i in range(ndim):
        d = e[i] - s[i]
        delta[i] = -d if d < 0 else d
        step[i] = (d > 0) - (d < 0)
        if delta[i] > n_steps:
            n_steps = delta[i]
    cdef cnp.npy_intp dims[2]
    dims[0] = ndim
    dims[1] = n_steps + 1
    n_steps_out[0] = n_steps
    return cnp.PyArray_EMPTY(2, dims, cnp.NPY_INTP, 0)


def _bresenham_nd_capi(start, stop):
    """`_bresenham_nd` algorithm, C-API allocation and raw pointers."""
    cdef cnp.ndarray a, b, coords
    cdef cnp.npy_intp delta[MAXD]
    cdef cnp.npy_intp step[MAXD]
    cdef cnp.npy_intp score[MAXD]
    cdef cnp.npy_intp at[MAXD]
    cdef cnp.npy_intp n_steps, ndim, n_out, i, k, major = 0
    a = _as_intp_1d(start)
    b = _as_intp_1d(stop)
    coords = _setup(a, b, delta, step, &n_steps)
    ndim = cnp.PyArray_DIM(a, 0)
    n_out = n_steps + 1
    cdef cnp.npy_intp* s = <cnp.npy_intp*>cnp.PyArray_DATA(a)
    cdef cnp.npy_intp* e = <cnp.npy_intp*>cnp.PyArray_DATA(b)
    cdef cnp.npy_intp* out = <cnp.npy_intp*>cnp.PyArray_DATA(coords)
    for i in range(ndim):
        if delta[i] > delta[major]:
            major = i
    with nogil:
        for i in range(ndim):
            at[i] = s[i]
            score[i] = 2 * delta[i] - n_steps
        for k in range(n_steps):
            for i in range(ndim):
                out[i * n_out + k] = at[i]
            for i in range(ndim):
                if i == major:
                    continue
                if score[i] >= 0:
                    at[i] += step[i]
                    score[i] -= 2 * n_steps
                score[i] += 2 * delta[i]
            at[major] += step[major]
        for i in range(ndim):
            out[i * n_out + n_steps] = e[i]
    return coords


cdef inline void _walk_uniform(cnp.npy_intp ndim, cnp.npy_intp* s,
                               cnp.npy_intp* out, cnp.npy_intp n_steps,
                               cnp.npy_intp* delta,
                               cnp.npy_intp* step) noexcept nogil:
    cdef cnp.npy_intp at[MAXD]
    cdef cnp.npy_intp score[MAXD]
    cdef cnp.npy_intp inc[MAXD]
    cdef cnp.npy_intp i, k, fire, n_out = n_steps + 1
    cdef cnp.npy_intp two_major = 2 * n_steps
    for i in range(ndim):
        at[i] = s[i]
        score[i] = 2 * delta[i] - n_steps
        inc[i] = 2 * delta[i]
    for k in range(n_steps):
        for i in range(ndim):
            out[i * n_out + k] = at[i]
            fire = score[i] >= 0
            at[i] += fire * step[i]
            score[i] += inc[i] - fire * two_major


cdef inline void _walk_branch_2d(cnp.npy_intp* s, cnp.npy_intp* out,
                                 cnp.npy_intp n_steps, cnp.npy_intp* delta,
                                 cnp.npy_intp* step) noexcept nogil:
    # 2-D only: major axis advances, the minor axis steps with a branch.
    cdef cnp.npy_intp major = 1 if delta[1] > delta[0] else 0
    cdef cnp.npy_intp minor = 1 - major
    cdef cnp.npy_intp n_out = n_steps + 1, k
    cdef cnp.npy_intp* row_major = out + major * n_out
    cdef cnp.npy_intp* row_minor = out + minor * n_out
    cdef cnp.npy_intp at_major = s[major], at_minor = s[minor]
    cdef cnp.npy_intp st_major = step[major], st_minor = step[minor]
    cdef cnp.npy_intp score = 2 * delta[minor] - n_steps
    cdef cnp.npy_intp inc = 2 * delta[minor], two_major = 2 * n_steps
    for k in range(n_steps):
        row_major[k] = at_major
        row_minor[k] = at_minor
        # The `while` below is logically equivalent to `if`, because it runs at
        # most once (minor delta <= major delta). However, `while` has the
        # practical effect of pressing the compiler to leave the body as a
        # branch, instead of converting it into branchless machine code. For
        # this particular case, hardware branch prediction is usually correct,
        # so the branched version can be up to about twice as fast as the
        # branchless one (Apple M2).
        while score >= 0:
            at_minor += st_minor
            score -= two_major
        score += inc
        at_major += st_major


def _bresenham_nd_capi_best(start, stop):
    """Per-call kernel choice, as `bresenham_nd_best` in the C++ module."""
    cdef cnp.ndarray a, b, coords
    cdef cnp.npy_intp delta[MAXD]
    cdef cnp.npy_intp step[MAXD]
    cdef cnp.npy_intp n_steps, ndim, n_out, i, k, at, st
    cdef bint all_ramps = 1
    a = _as_intp_1d(start)
    b = _as_intp_1d(stop)
    coords = _setup(a, b, delta, step, &n_steps)
    ndim = cnp.PyArray_DIM(a, 0)
    n_out = n_steps + 1
    cdef cnp.npy_intp* s = <cnp.npy_intp*>cnp.PyArray_DATA(a)
    cdef cnp.npy_intp* e = <cnp.npy_intp*>cnp.PyArray_DATA(b)
    cdef cnp.npy_intp* out = <cnp.npy_intp*>cnp.PyArray_DATA(coords)
    cdef cnp.npy_intp* row
    with nogil:
        for i in range(ndim):
            if delta[i] != 0 and delta[i] != n_steps:
                all_ramps = 0
                break
        if all_ramps:
            for i in range(ndim):
                row = out + i * n_out
                at = s[i]
                st = step[i]
                for k in range(n_steps):
                    row[k] = at + k * st
        elif ndim == 2:
            _walk_branch_2d(s, out, n_steps, delta, step)
        # Literal ndim: after inlining, the C compiler unrolls the axis loop,
        # as C++ templates do.
        elif ndim == 3:
            _walk_uniform(3, s, out, n_steps, delta, step)
        elif ndim == 4:
            _walk_uniform(4, s, out, n_steps, delta, step)
        else:
            _walk_uniform(ndim, s, out, n_steps, delta, step)
        for i in range(ndim):
            out[i * n_out + n_steps] = e[i]
    return coords
