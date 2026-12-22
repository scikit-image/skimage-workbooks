// Early-step N-D Bresenham as a plain CPython / NumPy C-API extension.
//
// Same rule as bresenham_nd_local/_bresenham.pyx (`_bresenham_nd`), so in
// 2-D it matches `_line` bit for bit.
//
// Entry points:
//   line(r0, c0, r1, c1)          -> (rr, cc)  C++ port of Cython `_line`
//   bresenham_nd(start, stop)     -> (ndim, n) generic; templated on ndim 1-4
//   bresenham_nd_runtime(start, stop)  same, runtime ndim loop only
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>

#include <cstdlib>

namespace {

constexpr int kMaxDims = NPY_MAXDIMS;

// Walk `n_steps` major steps; write row `i` of `out` (shape (ndim, n_steps+1)).
//
// The major axis uses the same update as the minor axes: with delta == D its
// score starts at 2D - D = D >= 0, fires, drops to -D, then climbs back to D,
// so it steps every time. That removes the `axis == major` branch.
template <int N>
inline void walk(int ndim_rt, const npy_intp* start, const npy_intp* stop,
                 npy_intp* out, npy_intp n_steps, const npy_intp* delta,
                 const npy_intp* step) {
    const int ndim = N > 0 ? N : ndim_rt;
    const npy_intp n_out = n_steps + 1;
    const npy_intp two_major = 2 * n_steps;
    npy_intp at[kMaxDims];
    npy_intp score[kMaxDims];
    npy_intp inc[kMaxDims];
    for (int i = 0; i < ndim; ++i) {
        at[i] = start[i];
        score[i] = 2 * delta[i] - n_steps;
        inc[i] = 2 * delta[i];
    }
    for (npy_intp k = 0; k < n_steps; ++k) {
        for (int i = 0; i < ndim; ++i) {
            out[i * n_out + k] = at[i];
            const npy_intp fire = score[i] >= 0;  // early step on ties
            at[i] += fire * step[i];
            score[i] += inc[i] - fire * two_major;
        }
    }
    for (int i = 0; i < ndim; ++i) {
        out[i * n_out + n_steps] = stop[i];
    }
}

// Variant: the major axis advances unconditionally (no score); each minor
// axis steps with a real branch, as Cython `_line` does.
template <int N>
inline void walk_branch(int ndim_rt, const npy_intp* start,
                        const npy_intp* stop, npy_intp* out,
                        npy_intp n_steps, const npy_intp* delta,
                        const npy_intp* step) {
    const int ndim = N > 0 ? N : ndim_rt;
    const npy_intp n_out = n_steps + 1;
    const npy_intp two_major = 2 * n_steps;
    int major = 0;
    for (int i = 1; i < ndim; ++i) {
        if (delta[i] > delta[major]) major = i;
    }
    npy_intp at[kMaxDims];
    npy_intp score[kMaxDims];
    npy_intp inc[kMaxDims];
    for (int i = 0; i < ndim; ++i) {
        at[i] = start[i];
        score[i] = 2 * delta[i] - n_steps;
        inc[i] = 2 * delta[i];
    }
    for (npy_intp k = 0; k < n_steps; ++k) {
        for (int i = 0; i < ndim; ++i) {
            out[i * n_out + k] = at[i];
            if (i == major) continue;
            if (score[i] >= 0) {
                at[i] += step[i];
                score[i] -= two_major;
            }
            score[i] += inc[i];
        }
        at[major] += step[major];
    }
    for (int i = 0; i < ndim; ++i) {
        out[i * n_out + n_steps] = stop[i];
    }
}

// Variant: fill the major row as an arithmetic ramp in its own pass, then
// walk each minor axis row by row (one score in a register at a time).
template <int N>
inline void walk_rows(int ndim_rt, const npy_intp* start,
                      const npy_intp* stop, npy_intp* out, npy_intp n_steps,
                      const npy_intp* delta, const npy_intp* step) {
    const int ndim = N > 0 ? N : ndim_rt;
    const npy_intp n_out = n_steps + 1;
    const npy_intp two_major = 2 * n_steps;
    int major = 0;
    for (int i = 1; i < ndim; ++i) {
        if (delta[i] > delta[major]) major = i;
    }
    for (int i = 0; i < ndim; ++i) {
        npy_intp* row = out + i * n_out;
        npy_intp at = start[i];
        if (i == major || delta[i] == 0) {
            const npy_intp st = step[i];
            for (npy_intp k = 0; k < n_steps; ++k) row[k] = at + k * st;
        } else {
            npy_intp score = 2 * delta[i] - n_steps;
            const npy_intp inc = 2 * delta[i];
            const npy_intp st = step[i];
            for (npy_intp k = 0; k < n_steps; ++k) {
                row[k] = at;
                if (score >= 0) {
                    at += st;
                    score -= two_major;
                }
                score += inc;
            }
        }
        row[n_steps] = stop[i];
    }
}

// Variant: axes that move at a constant rate (the major axis, axes with
// delta 0, and axes with delta == major) are arithmetic ramps, filled one row
// at a time; the remaining minor axes are walked together with branches.
template <int N>
inline void walk_hybrid(int ndim_rt, const npy_intp* start,
                        const npy_intp* stop, npy_intp* out,
                        npy_intp n_steps, const npy_intp* delta,
                        const npy_intp* step) {
    const int ndim = N > 0 ? N : ndim_rt;
    const npy_intp n_out = n_steps + 1;
    const npy_intp two_major = 2 * n_steps;
    int walked[kMaxDims];
    int n_walked = 0;
    for (int i = 0; i < ndim; ++i) {
        npy_intp* row = out + i * n_out;
        if (delta[i] == 0 || delta[i] == n_steps) {
            const npy_intp at = start[i];
            const npy_intp st = step[i];
            for (npy_intp k = 0; k < n_steps; ++k) row[k] = at + k * st;
        } else {
            walked[n_walked++] = i;
        }
        row[n_steps] = stop[i];
    }
    if (n_walked == 1) {
        const int i = walked[0];
        npy_intp* row = out + i * n_out;
        npy_intp at = start[i];
        npy_intp score = 2 * delta[i] - n_steps;
        const npy_intp inc = 2 * delta[i];
        const npy_intp st = step[i];
        for (npy_intp k = 0; k < n_steps; ++k) {
            row[k] = at;
            if (score >= 0) {
                at += st;
                score -= two_major;
            }
            score += inc;
        }
        return;
    }
    npy_intp at[kMaxDims];
    npy_intp score[kMaxDims];
    npy_intp inc[kMaxDims];
    npy_intp st[kMaxDims];
    npy_intp* row[kMaxDims];
    for (int j = 0; j < n_walked; ++j) {
        const int i = walked[j];
        at[j] = start[i];
        score[j] = 2 * delta[i] - n_steps;
        inc[j] = 2 * delta[i];
        st[j] = step[i];
        row[j] = out + i * n_out;
    }
    for (npy_intp k = 0; k < n_steps; ++k) {
        for (int j = 0; j < n_walked; ++j) {
            row[j][k] = at[j];
            if (score[j] >= 0) {
                at[j] += st[j];
                score[j] -= two_major;
            }
            score[j] += inc[j];
        }
    }
}

// Choose a kernel per call: ramps when every axis moves at a constant rate,
// the branchy walk in 2-D, the branchless uniform walk otherwise.
template <int N>
inline void walk_best(int ndim_rt, const npy_intp* start, const npy_intp* stop,
                      npy_intp* out, npy_intp n_steps, const npy_intp* delta,
                      const npy_intp* step) {
    const int ndim = N > 0 ? N : ndim_rt;
    bool all_ramps = true;
    for (int i = 0; i < ndim; ++i) {
        if (delta[i] != 0 && delta[i] != n_steps) {
            all_ramps = false;
            break;
        }
    }
    if (all_ramps) {
        walk_hybrid<N>(ndim_rt, start, stop, out, n_steps, delta, step);
    } else if (ndim == 2) {
        walk_branch<N>(ndim_rt, start, stop, out, n_steps, delta, step);
    } else {
        walk<N>(ndim_rt, start, stop, out, n_steps, delta, step);
    }
}

// Borrow a contiguous intp view of `obj`, converting only if needed.
// Returns a new reference (or NULL with an exception set).
inline PyArrayObject* as_intp_1d(PyObject* obj) {
    if (PyArray_Check(obj)) {
        PyArrayObject* arr = reinterpret_cast<PyArrayObject*>(obj);
        if (PyArray_NDIM(arr) == 1 && PyArray_TYPE(arr) == NPY_INTP &&
            PyArray_IS_C_CONTIGUOUS(arr) && PyArray_ISALIGNED(arr)) {
            Py_INCREF(obj);
            return arr;
        }
    }
    return reinterpret_cast<PyArrayObject*>(PyArray_FROMANY(
        obj, NPY_INTP, 1, 1, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_FORCECAST));
}

template <bool kTemplated, int kKernel = 0>
PyObject* bresenham_nd_impl(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 2) {
        PyErr_SetString(PyExc_TypeError, "expected (start, stop)");
        return nullptr;
    }
    PyArrayObject* a = as_intp_1d(args[0]);
    if (a == nullptr) return nullptr;
    PyArrayObject* b = as_intp_1d(args[1]);
    if (b == nullptr) {
        Py_DECREF(a);
        return nullptr;
    }
    const npy_intp ndim = PyArray_DIM(a, 0);
    PyObject* result = nullptr;
    if (PyArray_DIM(b, 0) != ndim) {
        PyErr_SetString(PyExc_ValueError,
                        "start and stop must have the same length");
    } else if (ndim < 1) {
        PyErr_SetString(PyExc_ValueError,
                        "start and stop must have length at least 1");
    } else if (ndim > kMaxDims) {
        PyErr_Format(PyExc_ValueError, "ndim=%zd exceeds limit of %d",
                     static_cast<Py_ssize_t>(ndim), kMaxDims);
    } else {
        const npy_intp* s = static_cast<const npy_intp*>(PyArray_DATA(a));
        const npy_intp* e = static_cast<const npy_intp*>(PyArray_DATA(b));
        npy_intp delta[kMaxDims];
        npy_intp step[kMaxDims];
        npy_intp n_steps = 0;
        for (npy_intp i = 0; i < ndim; ++i) {
            const npy_intp d = e[i] - s[i];
            delta[i] = d < 0 ? -d : d;
            step[i] = (d > 0) - (d < 0);
            if (delta[i] > n_steps) n_steps = delta[i];
        }
        npy_intp dims[2] = {ndim, n_steps + 1};
        result = PyArray_SimpleNew(2, dims, NPY_INTP);
        if (result != nullptr) {
            npy_intp* out = static_cast<npy_intp*>(
                PyArray_DATA(reinterpret_cast<PyArrayObject*>(result)));
            const int nd = static_cast<int>(ndim);
            Py_BEGIN_ALLOW_THREADS
#define DISPATCH(W)                                                       \
    if (kTemplated) {                                                         \
        switch (nd) {                                                         \
            case 1: W<1>(nd, s, e, out, n_steps, delta, step); break;         \
            case 2: W<2>(nd, s, e, out, n_steps, delta, step); break;         \
            case 3: W<3>(nd, s, e, out, n_steps, delta, step); break;         \
            case 4: W<4>(nd, s, e, out, n_steps, delta, step); break;         \
            default: W<0>(nd, s, e, out, n_steps, delta, step);               \
        }                                                                     \
    } else {                                                                  \
        W<0>(nd, s, e, out, n_steps, delta, step);                            \
    }
            if (kKernel == 0) {
                DISPATCH(walk)
            } else if (kKernel == 1) {
                DISPATCH(walk_branch)
            } else if (kKernel == 2) {
                DISPATCH(walk_rows)
            } else if (kKernel == 3) {
                DISPATCH(walk_hybrid)
            } else {
                DISPATCH(walk_best)
            }
#undef DISPATCH
            Py_END_ALLOW_THREADS
        }
    }
    Py_DECREF(a);
    Py_DECREF(b);
    return result;
}

PyObject* bresenham_nd(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
    return bresenham_nd_impl<true>(args, nargs);
}

PyObject* bresenham_nd_runtime(PyObject*, PyObject* const* args,
                               Py_ssize_t nargs) {
    return bresenham_nd_impl<false>(args, nargs);
}

PyObject* bresenham_nd_branch(PyObject*, PyObject* const* args,
                              Py_ssize_t nargs) {
    return bresenham_nd_impl<true, 1>(args, nargs);
}

PyObject* bresenham_nd_rows(PyObject*, PyObject* const* args,
                            Py_ssize_t nargs) {
    return bresenham_nd_impl<true, 2>(args, nargs);
}

PyObject* bresenham_nd_rows_runtime(PyObject*, PyObject* const* args,
                                    Py_ssize_t nargs) {
    return bresenham_nd_impl<false, 2>(args, nargs);
}

PyObject* bresenham_nd_hybrid(PyObject*, PyObject* const* args,
                              Py_ssize_t nargs) {
    return bresenham_nd_impl<true, 3>(args, nargs);
}

PyObject* bresenham_nd_hybrid_runtime(PyObject*, PyObject* const* args,
                                      Py_ssize_t nargs) {
    return bresenham_nd_impl<false, 3>(args, nargs);
}

PyObject* bresenham_nd_best(PyObject*, PyObject* const* args,
                            Py_ssize_t nargs) {
    return bresenham_nd_impl<true, 4>(args, nargs);
}

// Straight port of Cython `_line`, for a same-language 2-D baseline.
PyObject* line(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 4) {
        PyErr_SetString(PyExc_TypeError, "expected (r0, c0, r1, c1)");
        return nullptr;
    }
    Py_ssize_t v[4];
    for (int i = 0; i < 4; ++i) {
        v[i] = PyLong_AsSsize_t(args[i]);
        if (v[i] == -1 && PyErr_Occurred()) return nullptr;
    }
    Py_ssize_t r = v[0], c = v[1];
    const Py_ssize_t r1 = v[2], c1 = v[3];
    Py_ssize_t dr = std::labs(r1 - r), dc = std::labs(c1 - c);
    Py_ssize_t sc = (c1 - c) > 0 ? 1 : -1;
    Py_ssize_t sr = (r1 - r) > 0 ? 1 : -1;
    const bool steep = dr > dc;
    if (steep) {
        Py_ssize_t t = r; r = c; c = t;
        t = dr; dr = dc; dc = t;
        t = sr; sr = sc; sc = t;
    }
    npy_intp n = dc + 1;
    PyObject* rr = PyArray_SimpleNew(1, &n, NPY_INTP);
    if (rr == nullptr) return nullptr;
    PyObject* cc = PyArray_SimpleNew(1, &n, NPY_INTP);
    if (cc == nullptr) {
        Py_DECREF(rr);
        return nullptr;
    }
    npy_intp* pr = static_cast<npy_intp*>(
        PyArray_DATA(reinterpret_cast<PyArrayObject*>(rr)));
    npy_intp* pc = static_cast<npy_intp*>(
        PyArray_DATA(reinterpret_cast<PyArrayObject*>(cc)));
    Py_ssize_t d = 2 * dr - dc;
    for (Py_ssize_t i = 0; i < dc; ++i) {
        pr[i] = steep ? c : r;
        pc[i] = steep ? r : c;
        // The `while` below is logically equivalent to `if`, because it runs
        // at most once (minor delta <= major delta). However, `while` has the
        // practical effect of pressing the compiler to leave the body as a
        // branch, instead of converting it into branchless machine code. For
        // this particular case, hardware branch prediction is usually correct,
        // so the branched version can be up to about twice as fast as the
        // branchless one (Apple M2).
        while (d >= 0) {
            r += sr;
            d -= 2 * dc;
        }
        c += sc;
        d += 2 * dr;
    }
    pr[dc] = r1;
    pc[dc] = c1;
    PyObject* t = PyTuple_Pack(2, rr, cc);
    Py_DECREF(rr);
    Py_DECREF(cc);
    return t;
}

PyMethodDef methods[] = {
    {"line", reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(line)),
     METH_FASTCALL, "2-D early-step Bresenham, C++ port of `_line`."},
    {"bresenham_nd",
     reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(bresenham_nd)),
     METH_FASTCALL, "N-D early-step Bresenham; returns (ndim, n) intp."},
    {"bresenham_nd_runtime",
     reinterpret_cast<PyCFunction>(
         reinterpret_cast<void (*)()>(bresenham_nd_runtime)),
     METH_FASTCALL, "As bresenham_nd, without per-ndim templates."},
    {"bresenham_nd_branch",
     reinterpret_cast<PyCFunction>(
         reinterpret_cast<void (*)()>(bresenham_nd_branch)),
     METH_FASTCALL, "Variant: branchy minor steps, major unconditional."},
    {"bresenham_nd_rows",
     reinterpret_cast<PyCFunction>(
         reinterpret_cast<void (*)()>(bresenham_nd_rows)),
     METH_FASTCALL, "Variant: one axis at a time, major as a ramp."},
    {"bresenham_nd_rows_runtime",
     reinterpret_cast<PyCFunction>(
         reinterpret_cast<void (*)()>(bresenham_nd_rows_runtime)),
     METH_FASTCALL, "As bresenham_nd_rows, without per-ndim templates."},
    {"bresenham_nd_hybrid",
     reinterpret_cast<PyCFunction>(
         reinterpret_cast<void (*)()>(bresenham_nd_hybrid)),
     METH_FASTCALL, "Variant: constant-rate axes as ramps, rest branchy."},
    {"bresenham_nd_hybrid_runtime",
     reinterpret_cast<PyCFunction>(
         reinterpret_cast<void (*)()>(bresenham_nd_hybrid_runtime)),
     METH_FASTCALL, "As bresenham_nd_hybrid, without per-ndim templates."},
    {"bresenham_nd_best",
     reinterpret_cast<PyCFunction>(
         reinterpret_cast<void (*)()>(bresenham_nd_best)),
     METH_FASTCALL, "Picks ramps / branchy 2-D / uniform kernel per call."},
    {nullptr, nullptr, 0, nullptr}};

PyModuleDef module = {PyModuleDef_HEAD_INIT, "_bresenham_cpp", nullptr, -1,
                      methods};

}  // namespace

PyMODINIT_FUNC PyInit__bresenham_cpp() {
    import_array();
    return PyModule_Create(&module);
}
