---
title: 'On second-order Gaussian taps'
date: '2026-11-21'
kernelspec:
  display_name: Python 3 (ipykernel)
  language: python
  name: python3
---

:::{related}
https://dsp.stackexchange.com/questions/78280/are-scipy-second-order-gaussian-derivatives-correct | Cris Luengo's mean-subtract recipe; compared in [§4](#sec-diplib)
https://github.com/scikit-image/scikit-image/issues/6451 | Hessian Gaussian-derivative scaling; discrete moments in [§3](#sec-problem)
https://diplib.org/diplib-docs/linear.html | DIPlib `Gauss` / `GaussFIR`; recipe in [§4](#sec-diplib)
:::


:::{changelog}
2026-12-04 | cursor:composer, claude-code:claude-opus-5-5, cursor:grok-4.7 | Create workbook; choose centre rebuild without the Gaussian-weighted subtraction
:::

A sampled second-order Gaussian kernel on a finite grid does not keep
$\sum k = 0$ and $\sum k\,x^{2} = 2$. Scaling the second moment and then
rebuilding the centre tap restores both. Subtracting a multiple of $k_0$
before that scale also restores both, and the kernels differ. This notebook
keeps the repair without that subtraction.

The coordinate $x$ is an integer offset from the centre tap, in samples.
Kernels are 1-D. The default window is SciPy-style
`radius = int(truncate * sigma + 0.5)` with `truncate = 8`. For the discrete
analogue, Lindeberg's scale parameter is the variance $s$; this notebook sets
$s = \sigma^{2}$ so that $\sigma$ matches the continuous standard deviation
used in his plots.

## 1. Setup

```{code-cell} ipython3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.special import iv
```

```{code-cell} ipython3
# Slots 1 to 3 of the reference categorical palette; validated all-pairs
# in the workbook set (light mode; every series is also labelled).
C_ONE = "#2a78d6"
C_TWO = "#eb6834"
C_THREE = "#1baf7a"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#dedcd5"

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.titlecolor": MUTED,
        "figure.facecolor": "white",
    }
)
```

```{code-cell} ipython3
TRUNCATE = 8
SIGMAS_TABLE = (0.1, 0.5, 1.0, 2.0)
SIGMAS_GRID = np.linspace(0.1, 3.0, 30)
```

## 2. Helpers

```{code-cell} ipython3
def grid(sigma, truncate=TRUNCATE):
    """Integer offsets and a discrete-normalized Gaussian $k_0$.

    Discrete ``sum`` sets $\\sum k_0 = 1$; the continuous $1/(\\sigma\\sqrt{2\\pi})$
    factor cancels under that normalisation.
    """
    radius = int(truncate * sigma + 0.5)
    x = np.arange(-radius, radius + 1, dtype=float)
    k0 = np.exp(-(x**2) / (2 * sigma**2))
    k0 /= k0.sum()
    return x, k0


def raw_k2(sigma, truncate=TRUNCATE):
    """Sample $k_0 \\cdot (x^2 - \\sigma^2) / \\sigma^4$ with no moment repair."""
    x, k0 = grid(sigma, truncate)
    k2 = k0 * ((x**2 - sigma**2) / sigma**4)
    return x, k0, k2


def taps_centre(sigma, truncate=TRUNCATE):
    """Scale $\\sum k x^2 = 2$, then rebuild the centre. No $k_0$ subtraction.

    This is the repair the notebook keeps.
    """
    x, _, k2 = raw_k2(sigma, truncate)
    k2 = k2 / ((k2 * x**2).sum() / 2)  # sum(k * x**2) == 2
    center = len(k2) // 2
    k2[center] = -(k2[:center].sum() + k2[center + 1 :].sum())
    return x, k2


def taps_k0(sigma, truncate=TRUNCATE):
    """Subtract $S k_0$, scale $\\sum k x^2 = 2$, then rebuild the centre."""
    x, k0, k2 = raw_k2(sigma, truncate)
    k2 = k2 - k2.sum() * k0  # sum(k) == 0 along k0
    k2 /= (k2 * x**2).sum() / 2  # sum(k * x**2) == 2
    center = len(k2) // 2
    k2[center] = -(k2[:center].sum() + k2[center + 1 :].sum())
    return x, k2


def taps_diplib(sigma, truncate=TRUNCATE):
    """DIPlib-style: subtract the mean, then scale $\\sum k x^2 = 2$."""
    x, _, k2 = raw_k2(sigma, truncate)
    k2 = k2 - k2.mean()
    k2 /= (k2 * x**2).sum() / 2
    return x, k2


def taps_double_rebuild(sigma, truncate=TRUNCATE):
    """Rebuild the centre, scale, then rebuild again (first rebuild redundant)."""
    x, _, k2 = raw_k2(sigma, truncate)
    center = len(k2) // 2
    k2[center] = -(k2[:center].sum() + k2[center + 1 :].sum())
    k2 /= (k2 * x**2).sum() / 2  # sum(k * x**2) == 2
    k2[center] = -(k2[:center].sum() + k2[center + 1 :].sum())
    return x, k2


def taps_from_Gpp(sigma, truncate=TRUNCATE):
    """Sample continuous $G''$, then the same centre rebuild as `taps_centre`."""
    radius = int(truncate * sigma + 0.5)
    x = np.arange(-radius, radius + 1, dtype=float)
    G = np.exp(-(x**2) / (2 * sigma**2)) / (np.sqrt(2 * np.pi) * sigma)
    k2 = G * ((x**2 - sigma**2) / sigma**4)
    k2 = k2 / ((k2 * x**2).sum() / 2)  # sum(k * x**2) == 2
    center = len(k2) // 2
    k2[center] = -(k2[:center].sum() + k2[center + 1 :].sum())
    return x, k2


def moments(k, x):
    """Return $(\\sum k,\\, \\sum k x^2 / 2)$."""
    return float(k.sum()), float((k * x**2).sum() / 2)


def taps_disc_xx(sigma, truncate=TRUNCATE):
    """Discrete analogue T_disc, then delta_xx = (1, -2, 1). Returns (x, T, k)."""
    s = sigma**2
    radius = max(int(truncate * sigma + 0.5), 1)
    n = np.arange(-radius, radius + 1, dtype=float)
    # T_disc(n; s) = exp(-s) * I_|n|(s), with s = sigma**2.
    T = np.exp(-s) * iv(np.abs(n), s)
    Tpad = np.pad(T, 1)
    k = Tpad[:-2] - 2 * Tpad[1:-1] + Tpad[2:]
    return n, T, k


def kernel_response(k, x, f):
    """Response at the origin for an even or odd test function f."""
    return float(np.sum(k * f(x)))


def continuous_Gpp_cos(sigma, omega):
    """Continuous $G'' * \\cos(\\omega x)$ at $x=0$: $-\\omega^2 e^{-\\sigma^2 \\omega^2 / 2}$."""
    return float(-(omega**2) * np.exp(-0.5 * sigma**2 * omega**2))
```

(sec-problem)=
## 3. The problem

A continuous second derivative of a Gaussian has zero mass and a fixed second
moment. On a short grid those identities fail. At $\sigma = 0.1$ with
`truncate = 8` the support is three taps; the raw sample is almost a single
negative spike.

```{code-cell} ipython3
x, k0, k2_raw = raw_k2(0.1)
pd.DataFrame(
    {
        "x": x.astype(int),
        "k0": k0,
        "raw k2": k2_raw,
    }
)
```

```{code-cell} ipython3
pd.DataFrame(
    [
        {"kernel": "k0", "sum": k0.sum(), "sum k x^2 / 2": (k0 * x**2).sum() / 2},
        {"kernel": "raw k2", "sum": k2_raw.sum(), "sum k x^2 / 2": (k2_raw * x**2).sum() / 2},
    ]
)
```

The centre tap of `raw k2` is about $-100$. The wing taps are on the order of
$10^{-18}$. $\sum k$ equals the centre tap to machine precision, and the
second moment is carried only by the wings, because the centre has $x = 0$:

```{code-cell} ipython3
center = len(k2_raw) // 2
float(k2_raw.sum() - k2_raw[center])
```

Scale so $\sum k\,x^{2} = 2$. The scale is fixed by the wings. They become
$1$, and the centre becomes huge, because the raw centre is about $-100$ and
the raw second moment is about $10^{-18}$. Then set the centre to minus the
sum of the wings. The result is $[1, -2, 1]$, with $\sum k = 0$ and
$\sum k\,x^{2} = 2$. This is `taps_centre`. It does not subtract a multiple
of $k_0$:

```{code-cell} ipython3
_, k2_fixed = taps_centre(0.1)
pd.DataFrame(
    {
        "x": x.astype(int),
        "repaired": k2_fixed,
        "sum": k2_fixed.sum(),
        "sum k x^2 / 2": (k2_fixed * x**2).sum() / 2,
    }
)
```

```{code-cell} ipython3
fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.0, 2.8), sharex=True)
for ax in (ax0, ax1):
    ax.axhline(0, color=GRID, lw=0.8)
ax0.plot(x, k2_raw, "o-", color=C_TWO, ms=5)
ax0.set_title(r"raw sample")
ax0.set_ylabel("tap weight")
ax1.plot(x, k2_fixed, "s-", color=C_ONE, ms=5)
ax1.set_title(r"centre rebuild")
for ax in (ax0, ax1):
    ax.set_xlabel("x")
fig.suptitle(r"$\sigma = 0.1$: raw $k_2$ vs repaired", y=1.02)
fig.tight_layout()
```

At this $\sigma$ the repair that first subtracts $(\sum k_2)\,k_0$
(`taps_k0`) finishes on the same three taps. Section 8.1 measures where the
two repairs separate.

```{code-cell} ipython3
_, k2_k0 = taps_k0(0.1)
float(np.max(np.abs(k2_fixed - k2_k0)))
```

Lindeberg [@lindeberg2024discrete_approximations] compares three
discretisations of Gaussian derivatives: sampling $G^{(\alpha)}$, integrating
$G^{(\alpha)}$ over each pixel, and the discrete analogue of the Gaussian
followed by small-support central differences. For sampled second-order
kernels he finds numerically poor derivative estimates when $\sigma$ is a bit
below about $0.75$, and good agreement with the continuous theory when
$\sigma$ is greater than about $1$. At fine $\sigma$ he prefers the discrete
analogue plus central differences, not a repaired sample. The same sampling
defect shows up as a non-zero response to a constant strip in [@dspse78280]
and in the Hessian discussion around [@skimage6451].

(sec-diplib)=
## 4. Two repairs: centre rebuild and DIPlib mean

DIPlib [@diplib_gauss] samples $G''$, subtracts the mean of the taps, then
scales so $\sum k\,x^{2} = 2$ [@dspse78280]. The centre rebuild this notebook
keeps (`taps_centre`) scales the raw taps and then sets the centre so
$\sum k = 0$. It does not subtract a multiple of $k_0$. `taps_k0` does that
subtraction first, then the same scale and the same centre write. Section
8.1 compares those two centre repairs.

+++

### 4.1 The $k_0$ subtraction

`taps_k0` runs `k2 = k2 - k2.sum() * k0` before the scale. `taps_centre`
does not. This section explains that line. The centre write at the end of
either route sets $\sum k = 0$, so the line is not required for the moments.
Section 8.1 measures the finished kernels. `_gaussian_derivative_kernel` on
the `hessian-refactor` branch follows `taps_centre`.

The continuous $G''$ integrates to zero. The raw taps do not sum to zero.
$k_0$ sums to 1 and `raw_k2` is $k_0 (x^2 - \sigma^2)/\sigma^4$, so

$$
\sum k_2 = \frac{\sum x^2 k_0 - \sigma^2 \sum k_0}{\sigma^4}
= \frac{v_d - \sigma^2}{\sigma^4},
$$

with $v_d = \sum x^2 k_0$ the variance of the sampled, truncated Gaussian.
The sum is not zero when sampling changes the spread of the Gaussian, which
happens at small $\sigma$:

```{code-cell} ipython3
SIGMAS_SUM = (0.5, 0.75, 1.0, 1.5, 2.0)
rows = []
for s in SIGMAS_SUM:
    x, k0, k2 = raw_k2(s)
    rows.append({"sigma": s, "sum of raw k2": k2.sum(),
                 "(v_d - sigma^2) / sigma^4": ((k0 * x**2).sum() - s**2) / s**4})
pd.DataFrame(rows)
```

At $\sigma = 0.5$ a constant image of value 1 would get a second derivative
of about $-0.56$ from the raw taps. From $\sigma = 1.5$ the sum is at
rounding level.

With $S = \sum k_2$, the step subtracts $S k_0$. Because $\sum k_0 = 1$,

$$
\sum (k_2 - S k_0) = S - S \cdot 1 = 0 .
$$

Any kernel that sums to 1 would give a zero sum. DIPlib uses the constant
$1/n$ on all $n$ taps, which is the mean subtraction. The two choices differ
in where the correction goes:

* $k_0$ is even, so the corrected kernel stays even and its odd moments stay
  zero. The constant is also even, so both routes keep this property.
* $k_0$ is local. It tapers with the kernel and is almost zero in the tails,
  so the correction does not depend on the window. The constant spreads
  $S$ evenly over all $n$ taps. It adds a flat pedestal out to the end of the
  window, and it changes when `truncate` changes. The figure after this list
  shows this pedestal.
* In frequency the order is reversed. The change in the response is $S$
  times the response of the correction kernel. At small $\sigma$, $k_0$ is
  narrow, so its response is broad, and the $k_0$ correction changes the
  response across the band. The constant is wide, so its response is narrow,
  and the mean correction changes the response mostly near zero frequency.

At $\sigma = 0.5$, with windows of `truncate = 16` (solid lines, filled
markers) and `truncate = 8` (dashed lines, open markers). The
left panel shows the two corrections that the sum-zero step subtracts. The
right panel shows the absolute value of each finished kernel on a log scale,
so that the small taps in the wings are visible. Taps below $10^{-8}$ fall
off the bottom of that panel:

```{code-cell} ipython3
PEDESTAL_SIGMA = 0.5
fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(9.5, 3.4), layout="constrained")
ax0.axhline(0, color=GRID, lw=0.8)
ax1.axvline(0, color=GRID, lw=0.8)
rows = []
for truncate, style, fill in ((16, "-", None), (8, "--", "white")):
    marks = dict(ms=4.5, mfc=fill)
    x, k0, k2 = raw_k2(PEDESTAL_SIGMA, truncate)
    S = k2.sum()
    ax0.plot(x, S * k0, style, marker="o", color=C_ONE, label=f"S k0, truncate {truncate}", **marks)
    ax0.plot(x, np.full_like(x, S / len(x)), style, marker="s", color=C_TWO,
             label=f"S / n, truncate {truncate}", **marks)
    _, kc = taps_centre(PEDESTAL_SIGMA, truncate)
    _, kd = taps_diplib(PEDESTAL_SIGMA, truncate)
    for kernel, colour, marker, name in ((kc, C_ONE, "o", "centre rebuild"),
                                         (kd, C_TWO, "s", "DIPlib mean")):
        shown = np.abs(kernel) > 0
        ax1.semilogy(x[shown], np.abs(kernel[shown]), style, marker=marker, color=colour,
                     label=f"{name}, truncate {truncate}", **marks)
    rows.append({"truncate": truncate, "n taps": len(x), "S / n": S / len(x),
                 "centre rebuild, end tap": kc[0], "DIPlib mean, end tap": kd[0]})
ax0.set_title(r"the correction subtracted, $\sigma = 0.5$")
ax0.set_xlabel("x")
ax0.set_ylabel("tap weight")
ax0.legend(fontsize=7.5, frameon=False, loc="lower left")
ax1.set_title(r"$|$finished kernel$|$, log scale")
ax1.set_xlabel("x")
ax1.set_ylabel("|tap weight|")
ax1.set_ylim(1e-8, 100)
ax1.legend(fontsize=7, frameon=False, loc="upper right")
pd.DataFrame(rows)
```

The $k_0$ correction is a narrow spike at the centre, and it is the same for
both windows. The mean correction is a flat line across the whole window,
and its height $S/n$ changes with the window. In the finished kernels, the
centre-rebuild taps fall away with $k_0$ toward the end of the window, and
the kernels for the two windows lie on top of each other. The
DIPlib taps stop falling and stay level out to the end of the window: that
level is the pedestal. The table gives the end tap of each kernel. The
pedestal is $4.1\times10^{-3}$ with `truncate = 16` and $1.9\times10^{-2}$
with `truncate = 8`, so the DIPlib kernel changes with the window. The end
tap of the centre-rebuild kernel is $1.9\times10^{-12}$ with `truncate = 8`
and $1.5\times10^{-53}$ with `truncate = 16`.

The change in the response, $|S \hat{c}(\omega)|$ with $\hat{c}$ the response
of the correction kernel $c$:

```{code-cell} ipython3
def response(k, x, omega):
    """Frequency response of a symmetric kernel at `omega`."""
    return (k[None, :] * np.cos(np.outer(omega, x))).sum(axis=1)


omega = np.linspace(0, np.pi, 1001)
rows = []
for s in (0.5, 0.75):
    x, k0, k2 = raw_k2(s)
    S = k2.sum()
    for name, correction in (("S k0", S * k0),
                             ("S / n (DIPlib mean)", np.full_like(x, S / len(x)))):
        change = np.abs(response(correction, x, omega))
        rows.append({"sigma": s, "correction": name, "at omega = 0": change[0],
                     "largest for omega >= pi/4": change[omega >= np.pi / 4].max(),
                     "largest for omega >= pi/2": change[omega >= np.pi / 2].max()})
pd.DataFrame(rows)
```

Both corrections remove the same response at zero frequency, $|S|$. At
$\sigma = 0.5$ the $k_0$ correction changes the response by up to 0.52 for
$\omega \ge \pi/4$, and the mean correction by up to 0.13. The $k_0$
subtraction stays local in space and does not depend on the window. It does
not keep the frequency response closer to the raw taps. `taps_centre` applies
neither correction to the wings: it scales the raw taps and writes the sum
error into the centre. Section 8.1 compares that kernel with `taps_k0`.
Section 10 compares `taps_centre` with DIPlib and with the discrete analogue.

Any correction that zeros the sum changes the shape of the kernel. The
$k_0$ correction changes it in one way only. The raw kernel is $k_0$ times a
parabola, and $S = (v_d - \sigma^2)/\sigma^4$, so

$$
k_2 - S\,k_0 = k_0\,\frac{x^2 - \sigma^2}{\sigma^4}
- \frac{v_d - \sigma^2}{\sigma^4}\,k_0
= k_0\,\frac{x^2 - v_d}{\sigma^4} .
$$

The Gaussian envelope stays, and the kernel is still the envelope times a
parabola. The zero crossings move from $\pm\sigma$ to $\pm\sqrt{v_d}$, the
spread of the sampled Gaussian. The corrected kernel is the
second-derivative form for the sampled $k_0$: $\sum k_0\,(x^2 - v_d) = 0$
by the definition of $v_d$. The scale step after it changes only the
height. SymPy checks the identity:

```{code-cell} ipython3
import sympy as sp

x_s, s_s, v_s, g_s = sp.symbols("x sigma v_d g", positive=True)
S_s = (v_s - s_s**2) / s_s**4
print("k2 - S k0 - k0 (x^2 - v_d) / sigma^4 =",
      sp.simplify(g_s * (x_s**2 - s_s**2) / s_s**4 - S_s * g_s
                  - g_s * (x_s**2 - v_s) / s_s**4))
```

The size of the change, for the $k_0$ correction and for the mean
correction. Each kernel is scaled to $\sum k\,x^2 = 2$ and compared with the
raw taps scaled the same way. The change is the largest difference over the
taps, as a fraction of the largest raw tap:

```{code-cell} ipython3
def scaled(k, x):
    """`k` scaled so that sum(k * x**2) == 2."""
    return k / ((k * x**2).sum() / 2)


rows = []
for s in (0.3, 0.5, 0.75, 1.0, 1.5):
    x, k0, k2 = raw_k2(s)
    v_d = (k0 * x**2).sum()
    raw = scaled(k2, x)
    peak = np.abs(raw).max()
    rows.append({
        "sigma": s,
        "sqrt(v_d)": np.sqrt(v_d),
        "max |k2 - S k0 - k0 (x^2 - v_d) / sigma^4|": np.abs(
            k2 - k2.sum() * k0 - k0 * (x**2 - v_d) / s**4).max(),
        "change, k0 correction": np.abs(scaled(k2 - k2.sum() * k0, x) - raw).max() / peak,
        "change, mean correction": np.abs(scaled(k2 - k2.mean(), x) - raw).max() / peak})
pd.DataFrame(rows)
```

From $\sigma = 1$ the change is negligible on both routes. At
$\sigma = 0.75$ it is $10^{-3}$ for the $k_0$ correction and $8\times10^{-3}$
for the mean correction. At $\sigma = 0.5$ it is large on both, 0.18 and
0.59, and the zero crossings move from 0.5 to 0.46. At $\sigma = 0.3$ the
sampled Gaussian is almost one tap ($\sqrt{v_d} = 0.09$). No zero-sum
correction keeps the shape there, and the centre rebuild takes the kernel
toward $[1, -2, 1]$ (Section 3).

The raw taps are not a target. They respond to a constant image, and below
$\sigma \approx 0.75$ they give the wrong value for $x^2/2$. This table
measures how far each correction moves the kernel, not how accurate the
result is. Section 8.1 compares the $k_0$ subtraction with the chosen centre
rebuild. Section 10 compares that centre rebuild, and DIPlib, with continuous
$G''$. At each $\sigma$ in the table the $k_0$ correction moves the kernel
less than the mean correction, and it moves it in one way: the zero crossings
go to the spread of the sampled Gaussian.

The subtraction also changes the second moment, by $-S \sum x^2 k_0$. In
`taps_k0` the subtraction comes first. The next step,
`k2 /= (k2 * x**2).sum() / 2`, scales the kernel so that
$\sum k\,x^2 = 2$, so the kernel gives exactly 1 for the parabola $x^2/2$.
Scaling keeps a zero sum at zero:

```{code-cell} ipython3
rows = []
for s in (0.5, 0.75, 1.0):
    x, k0, k2 = raw_k2(s)
    after_sum = k2 - k2.sum() * k0
    after_scale = after_sum / ((after_sum * x**2).sum() / 2)
    rows.append({"sigma": s,
                 "raw: sum k x^2 / 2": (k2 * x**2).sum() / 2,
                 "after sum-zero": (after_sum * x**2).sum() / 2,
                 "after scale": (after_scale * x**2).sum() / 2,
                 "sum after scale": after_scale.sum()})
pd.DataFrame(rows)
```

Below $\sigma \approx 0.2$, $k_0$ is almost one tap of 1. The $k_0$
subtraction then changes mostly the centre tap. The scale makes the tiny
wings large, and the sum is no longer zero until the centre is rebuilt.
`taps_centre` skips the subtraction and still finishes at $[1, -2, 1]$
(Section 3).

On `hessian-refactor`, `_hessian_matrix_with_gaussian` also needs the zero
sum at the border. With `mode='constant'`, a pass with a derivative kernel
turns the outside value into 0. That is correct only if the derivative
kernels sum to exactly zero. With or without the sum-zero step, the centre
rebuild gives that zero sum.

+++

### 4.2 The two repairs compared

```{code-cell} ipython3
rows = []
for s in SIGMAS_TABLE:
    x, kc = taps_centre(s)
    _, kd = taps_diplib(s)
    sc, mc = moments(kc, x)
    sd, md = moments(kd, x)
    rows.append(
        {
            "sigma": s,
            "n": len(x),
            "centre sum": sc,
            "diplib sum": sd,
            "centre mom": mc,
            "diplib mom": md,
            "max |diff|": float(np.max(np.abs(kc - kd))),
            "centre tap": float(kc[len(kc) // 2]),
            "diplib centre tap": float(kd[len(kd) // 2]),
        }
    )
pd.DataFrame(rows)
```

At $\sigma = 0.1$ both kernels are $[1, -2, 1]$ and `max |diff|` is $0$. At
$\sigma = 0.5$ they diverge. At $\sigma = 2$ they agree again to floating
point on this truncate; at $\sigma = 1$ the difference is below $10^{-6}$.

```{code-cell} ipython3
x, kc = taps_centre(0.5)
_, kd = taps_diplib(0.5)
pd.DataFrame({"x": x.astype(int), "centre rebuild": kc, "DIPlib mean": kd})
```

The far DIPlib wings at $\sigma = 0.5$ stay near the value printed below; the
centre-rebuild wings have already decayed with $k_0$.

```{code-cell} ipython3
wing = int(x[0])
pd.DataFrame(
    [
        {
            "|x|": abs(wing),
            "centre rebuild": float(kc[0]),
            "DIPlib mean": float(kd[0]),
        }
    ]
)
```

```{code-cell} ipython3
sigmas = SIGMAS_TABLE
fig, axes = plt.subplots(1, len(sigmas), figsize=(10.5, 2.8), sharey=False)
for ax, s in zip(axes, sigmas):
    x, kc = taps_centre(s)
    _, kd = taps_diplib(s)
    ax.axhline(0, color=GRID, lw=0.8)
    ax.plot(x, kc, "o-", color=C_ONE, ms=3.5, label="centre rebuild")
    ax.plot(x, kd, "s--", color=C_TWO, ms=3.5, label="DIPlib mean")
    ax.set_title(rf"$\sigma = {s}$")
    ax.set_xlabel("x")
axes[0].set_ylabel("tap weight")
axes[0].legend(fontsize=8, loc="best")
fig.suptitle("Order-2 kernels: centre rebuild vs DIPlib mean subtract", y=1.05)
fig.tight_layout()
```

```{code-cell} ipython3
x, kc = taps_centre(0.5)
_, kd = taps_diplib(0.5)
fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(8.5, 3.0))
ax0.axhline(0, color=GRID, lw=0.8)
ax0.plot(x, kc, "o-", color=C_ONE, ms=5, label="centre rebuild")
ax0.plot(x, kd, "s--", color=C_TWO, ms=5, label="DIPlib mean")
ax0.set_title(r"$\sigma = 0.5$: taps")
ax0.set_xlabel("x")
ax0.set_ylabel("tap weight")
ax0.legend(fontsize=8)
ax1.semilogy(x, np.maximum(np.abs(kc), 1e-20), "o-", color=C_ONE, ms=5, label="centre rebuild")
ax1.semilogy(x, np.maximum(np.abs(kd), 1e-20), "s--", color=C_TWO, ms=5, label="DIPlib mean")
ax1.set_title(r"$\sigma = 0.5$: $|\mathrm{tap}|$")
ax1.set_xlabel("x")
ax1.set_ylabel("|tap weight|")
ax1.legend(fontsize=8)
fig.tight_layout()
```

## 5. How often, and how big

Corpus: thirty values of $\sigma$ in $[0.1, 3]$, `truncate = 8`, one 1-D
kernel per $\sigma$. The score is $\max |k_{\mathrm{centre}} - k_{\mathrm{DIPlib}}|$.

```{code-cell} ipython3
diffs = []
for s in SIGMAS_GRID:
    x, kc = taps_centre(s)
    _, kd = taps_diplib(s)
    diffs.append(float(np.max(np.abs(kc - kd))))
diffs = np.asarray(diffs)
pd.DataFrame(
    [
        {
            "n sigma": len(SIGMAS_GRID),
            "max |diff|": diffs.max(),
            "sigma at max": float(SIGMAS_GRID[int(np.argmax(diffs))]),
            "share with |diff| > 1e-6": float(np.mean(diffs > 1e-6)),
            "share with |diff| > 1e-3": float(np.mean(diffs > 1e-3)),
        }
    ]
)
```

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(6.0, 3.0))
ax.semilogy(SIGMAS_GRID, np.maximum(diffs, 1e-20), "o-", color=C_ONE, ms=3)
ax.set_xlabel(r"$\sigma$")
ax.set_ylabel(r"max $|k_{\mathrm{centre}} - k_{\mathrm{DIPlib}}|$")
ax.set_title("Kernel disagreement vs sigma (truncate = 8)")
fig.tight_layout()
```

DIPlib's own windows are shorter ($\sim 3\sigma$ to $4\sigma$), so the mean
pedestal is smaller there. With `truncate = 100` at $\sigma = 0.5$ the same
$\sum k$ residue spreads over many near-zero taps:

```{code-cell} ipython3
x100, kc100 = taps_centre(0.5, truncate=100)
_, kd100 = taps_diplib(0.5, truncate=100)
pd.DataFrame(
    [
        {
            "truncate": 100,
            "n": len(x100),
            "max |diff|": float(np.max(np.abs(kc100 - kd100))),
            "centre wing at x min": float(kc100[0]),
            "DIPlib wing at x min": float(kd100[0]),
        }
    ]
)
```

## 6. Properties that ought to hold

Both repairs promise $\sum k = 0$, $\sum k\,x^{2}/2 = 1$, and even symmetry.
Check the thirty-$\sigma$ corpus for each route.

```{code-cell} ipython3
prop_rows = []
for name, fn in (("centre", taps_centre), ("DIPlib", taps_diplib)):
    sums, moms, odd = [], [], []
    for s in SIGMAS_GRID:
        x, k = fn(s)
        sums.append(abs(k.sum()))
        moms.append(abs((k * x**2).sum() / 2 - 1.0))
        odd.append(np.max(np.abs(k - k[::-1])))
    prop_rows.append(
        {
            "route": name,
            "max |sum|": max(sums),
            "max |mom - 1|": max(moms),
            "max |k - flip(k)|": max(odd),
        }
    )
pd.DataFrame(prop_rows)
```

## 7. Sampled $G''$ as comparator

The centre-rebuild helper starts from a discrete-normalized $k_0$ times the
analytic factor $(x^{2}-\sigma^{2})/\sigma^{4}$. Sampling the continuous
second derivative uses the same factor on the analytically normalized
Gaussian:

$$
G''(x)
  = \frac{1}{\sigma\sqrt{2\pi}}\,e^{-x^2/(2\sigma^2)}
    \cdot\frac{x^2-\sigma^2}{\sigma^4}.
$$

Before repair the two samples differ by normalization. After the same
centre-rebuild repair they agree.

```{code-cell} ipython3
rows = []
for s in SIGMAS_TABLE:
    x, kk = taps_centre(s)
    _, kg = taps_from_Gpp(s)
    raw = np.exp(-(x**2) / (2 * s**2))
    Z = np.sqrt(2 * np.pi) * s
    # Unrepaired continuous sample (no moment fix).
    G = raw / Z
    k_unrepaired = G * ((x**2 - s**2) / s**4)
    rows.append(
        {
            "sigma": s,
            "sum(raw) / Z": float(raw.sum() / Z),
            "unrepaired G'' sum": float(k_unrepaired.sum()),
            "max |k0 - G''| after repair": float(np.max(np.abs(kk - kg))),
            "repaired k0 sum": float(kk.sum()),
            "repaired G'' sum": float(kg.sum()),
        }
    )
pd.DataFrame(rows)
```

Unrepaired $|\sum G''|$ is large at $\sigma = 0.1$ and $\sigma = 0.5$ on this
truncate. At $\sigma = 2$ it is already near zero. The repair is still the
safe default: the same code path must work at fine $\sigma$.

```{code-cell} ipython3
gpp_diffs = np.array(
    [
        float(np.max(np.abs(taps_centre(s)[1] - taps_from_Gpp(s)[1])))
        for s in SIGMAS_GRID
    ]
)
pd.DataFrame(
    [
        {
            "n sigma": len(SIGMAS_GRID),
            "max |k0 - G''| after repair": gpp_diffs.max(),
            "sigma at max": float(SIGMAS_GRID[int(np.argmax(gpp_diffs))]),
        }
    ]
)
```

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(6.0, 3.0))
ax.semilogy(SIGMAS_GRID, np.maximum(gpp_diffs, 1e-20), "o-", color=C_ONE, ms=3)
ax.set_xlabel(r"$\sigma$")
ax.set_ylabel(r"max $|k_{k_0} - k_{G''}|$ after repair")
ax.set_title(r"Disagreement after the same repair (truncate $= 8$)")
fig.tight_layout()
```

```{code-cell} ipython3
sigmas = SIGMAS_TABLE
fig, axes = plt.subplots(1, len(sigmas), figsize=(10.5, 2.8), sharey=False)
for ax, s in zip(axes, sigmas):
    x, kk = taps_centre(s)
    _, kg = taps_from_Gpp(s)
    ax.axhline(0, color=GRID, lw=0.8)
    ax.plot(x, kk, "o-", color=C_ONE, ms=3.5, label=r"from discrete $k_0$")
    ax.plot(x, kg, "s--", color=C_TWO, ms=3.5, label=r"sample $G''$")
    ax.set_title(rf"$\sigma = {s}$")
    ax.set_xlabel("x")
axes[0].set_ylabel("tap weight")
axes[0].legend(fontsize=8, loc="best")
fig.suptitle(r"Moment-repaired kernels: discrete $k_0$ route vs sampled $G''$", y=1.05)
fig.tight_layout()
```

On this grid the max disagreement after repair is on the order of
$10^{-16}$. Either starting form still needs the repair at fine $\sigma$.

## 8. Why one centre rebuild is enough

A pipeline can rebuild the centre so $\sum k = 0$, scale the second moment,
then rebuild the centre again. The first rebuild is redundant: the finished
kernel depends only on the wings.

Write the taps as a centre value $c$ (at $x = 0$) and wing values $w$ (all
taps with $x \neq 0$). The two discrete moments split as

$$
\sum k = c + \sum w,
\qquad
\sum k\,x^{2} = \sum w\,x^{2},
$$

because $x = 0$ at the centre, so $c$ never enters the second moment.

**Scale then rebuild:**

$$
\alpha = \frac{2}{\sum w\,x^{2}},
\qquad
\tilde{w} = \alpha w,
\qquad
\tilde{c} = -\sum \tilde{w}.
$$

Then $\sum \tilde{w}\,x^{2} = 2$ and $\sum(\tilde{c} + \tilde{w}) = 0$ by
construction. The output $(\tilde{c}, \tilde{w})$ is a function of $w$ alone.

**Rebuild, scale, rebuild:** first set $c' = -\sum w$, then apply the same
$\alpha$ (still independent of $c'$), then rebuild again. Same $\alpha$, same
$\tilde{w}$, same $\tilde{c}$.

```{code-cell} ipython3
rebuild_diffs = np.array(
    [
        float(np.max(np.abs(taps_centre(s)[1] - taps_double_rebuild(s)[1])))
        for s in SIGMAS_GRID
    ]
)
pd.DataFrame(
    [
        {
            "n sigma": len(SIGMAS_GRID),
            "max |single - double rebuild|": rebuild_diffs.max(),
        }
    ]
)
```

On this corpus the two pipelines match to floating point. The first rebuild
only replaces a centre that the scale ignores and that the second rebuild
overwrites.

+++

### 8.1 Centre rebuild with and without the $k_0$ subtraction

The same split shows that the $k_0$ subtraction is not needed for the two
moments. The centre tap does not enter $\sum k\,x^2$, so scaling the raw
taps and then rebuilding the centre gives $\sum k\,x^2 = 2$ and
$\sum k = 0$ (`taps_centre`). `taps_k0` subtracts $S\,k_0$ first. The two
routes differ only in the wings. With the subtraction, the wings are those
of $k_2 - S\,k_0$ (§4.1); without it, they are those of $k_2$. Each set is
then scaled to the same second moment. The notebook keeps `taps_centre`.

The table runs the measures of Section 10 on both routes, for four windows.
For each route and `truncate`: the largest difference between the two
kernels over the $\sigma$ grid, the largest monomial errors, and the
relative error on the cosine corpus of Section 10:

```{code-cell} ipython3
TRUNCATES = (5, 8, 16, 32)
ROUTES_81 = {"k0 subtraction": taps_k0, "centre rebuild": taps_centre}
OMEGAS_81 = (0.2, 0.5, 1.0)  # the cosine frequencies of Section 10


def section_10_measures(route, truncate):
    """Monomial and cosine errors of Section 10 for one route and window."""
    low, x2, x4, rel = [], [], [], []
    for s in SIGMAS_GRID:
        x, k = route(s, truncate)
        low += [abs(kernel_response(k, x, np.ones_like)), abs(kernel_response(k, x, lambda t: t))]
        x2.append(abs(kernel_response(k, x, lambda t: t**2) - 2.0))
        x4.append(abs(kernel_response(k, x, lambda t: t**4) - 12.0 * s**2))
        for w in OMEGAS_81:
            target = continuous_Gpp_cos(s, w)
            got = kernel_response(k, x, lambda t, ww=w: np.cos(ww * t))
            rel.append(abs(got - target) / max(abs(target), 1e-12))
    return {"max |resp on 1 or x|": max(low), "max |resp on x^2 - 2|": max(x2),
            "median |resp on x^4 - 12 sigma^2|": float(np.median(x4)),
            "cos: median rel err": float(np.median(rel)),
            "cos: mean rel err": float(np.mean(rel)),
            "cos: max rel err": float(np.max(rel))}


rows = []
for truncate in TRUNCATES:
    gap = max(float(np.max(np.abs(taps_k0(s, truncate)[1] - taps_centre(s, truncate)[1])))
              for s in SIGMAS_GRID)
    for name, route in ROUTES_81.items():
        rows.append({"truncate": truncate, "route": name, "max |difference|": gap,
                     **section_10_measures(route, truncate)})
pd.DataFrame(rows)
```

The largest difference between the two kernels, as a function of $\sigma$,
for each window:

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(6.5, 3.2), layout="constrained")
for truncate, colour, style in zip(TRUNCATES, (C_ONE, C_TWO, C_THREE, MUTED), ("o-", "s--", "^-", "d:")):
    gaps = [float(np.max(np.abs(taps_k0(s, truncate)[1] - taps_centre(s, truncate)[1])))
            for s in SIGMAS_GRID]
    ax.semilogy(SIGMAS_GRID, np.maximum(gaps, 1e-20), style, color=colour, ms=3,
                label=f"truncate {truncate}")
ax.set_xlabel(r"$\sigma$")
ax.set_ylabel(r"max $|k_{0}\ \mathrm{subtraction} - \mathrm{centre\ rebuild}|$")
ax.set_title(r"the $k_0$ subtraction changes the kernel most near $\sigma = 0.6$")
ax.legend(fontsize=8, frameon=False)
```

On every window the two routes have the same monomial errors, to rounding.
On `truncate = 8` the mean relative cosine error is $3.77\times10^{-3}$ with
the $k_0$ subtraction and $3.75\times10^{-3}$ for the centre rebuild. On
`truncate = 5` the two means are $3.80\times10^{-3}$ and $3.78\times10^{-3}$.
The largest relative error is 0.076 for both routes on every window. The
error on $x^4$ depends on the window, not on the route. The kernels differ
by at most $3.1\times10^{-3}$, at $\sigma$ near 0.5 to 0.6, for every window.
For $\sigma \ge 1.5$ they differ only by rounding, except with `truncate = 5`.
There the short window cuts off part of the Gaussian, the raw sum is not
zero even at large $\sigma$, and the difference stays near $10^{-6}$.

The $k_0$ subtraction does not improve those accuracy measures. The centre
rebuild alone sets both moments. The subtraction only moves the wings by the
amount in the figure. The chosen repair is `taps_centre`. Sections 9 and 10
use that kernel.

(sec-disc)=
## 9. Discrete analogue plus $\delta_{xx}$

The constructions above all start from a sample of a continuous second
derivative (or from $k_0$ times that analytic factor) and then repair
moments. Lindeberg [@lindeberg2024discrete_approximations] uses a different
operator. Smooth with the discrete analogue of the Gaussian

$$
T_{\mathrm{disc}}(n; s) = e^{-s}\,I_{|n|}(s),
\qquad s = \sigma^{2},
$$

then apply the central second difference $\delta_{xx} = (1,-2,1)$ to the
smoothed signal. The equivalent taps are
$T_{\mathrm{disc},xx} = \delta_{xx} * T_{\mathrm{disc}}$. That kernel is not
a repaired sample of $G''$.

```{code-cell} ipython3
rows = []
for s in SIGMAS_TABLE:
    x, kc = taps_centre(s)
    n, T, kd = taps_disc_xx(s)
    sc, mc = moments(kc, x)
    sd, md = moments(kd, n)
    rows.append(
        {
            "sigma": s,
            "n": len(x),
            "sum T_disc": float(T.sum()),
            "centre sum": sc,
            "disc sum": sd,
            "centre mom": mc,
            "disc mom": md,
            "max |centre - disc|": float(np.max(np.abs(kc - kd))),
            "centre tap": float(kc[len(kc) // 2]),
            "disc centre tap": float(kd[len(kd) // 2]),
        }
    )
pd.DataFrame(rows)
```

At $\sigma = 0.1$ both kernels sit near $(1,-2,1)$, but they are not equal:
centre rebuild forces exact $[1,-2,1]$, while $\delta_{xx}*T_{\mathrm{disc}}$
keeps the truncated Bessel mass. At $\sigma = 0.5$ the centre taps differ by
about $0.55$ on this truncate. The disc route does not enforce
$\sum k = 0$ by a separate step; a small $\sum k$ residue remains at fine
$\sigma$ from truncating $T_{\mathrm{disc}}$.

```{code-cell} ipython3
# Response to monomials at the origin (even kernels: sum k(n) f(n)).
rows = []
for s in SIGMAS_TABLE:
    x, kc = taps_centre(s)
    n, _, kd = taps_disc_xx(s)
    rows.append(
        {
            "sigma": s,
            "centre on 1": float(kc.sum()),
            "disc on 1": float(kd.sum()),
            "centre on x": float((kc * x).sum()),
            "disc on x": float((kd * n).sum()),
            "centre on x^2": float((kc * x**2).sum()),
            "disc on x^2": float((kd * n**2).sum()),
        }
    )
pd.DataFrame(rows)
```

Lindeberg's monomial test asks for response $2$ on $x^{2}$ and $0$ on
constants. Centre rebuild meets both by construction. The disc route meets
them up to truncation of $T_{\mathrm{disc}}$: on this truncate the $x^{2}$
response is already within about $2\%$ at $\sigma = 0.1$ and within
$4\cdot 10^{-4}$ at $\sigma = 0.5$.

```{code-cell} ipython3
sigmas = SIGMAS_TABLE
fig, axes = plt.subplots(1, len(sigmas), figsize=(10.5, 2.8), sharey=False)
for ax, s in zip(axes, sigmas):
    x, kc = taps_centre(s)
    n, _, kd = taps_disc_xx(s)
    _, km = taps_diplib(s)
    ax.axhline(0, color=GRID, lw=0.8)
    ax.plot(x, kc, "o-", color=C_ONE, ms=3.5, label="centre rebuild")
    ax.plot(n, kd, "s--", color=C_THREE, ms=3.5, label=r"disc + $\delta_{xx}$")
    ax.plot(x, km, "^:", color=C_TWO, ms=3.5, label="DIPlib mean")
    ax.set_title(rf"$\sigma = {s}$")
    ax.set_xlabel("x")
axes[0].set_ylabel("tap weight")
axes[0].legend(fontsize=7, loc="best")
fig.suptitle(r"Repaired samples vs discrete analogue + $\delta_{xx}$", y=1.05)
fig.tight_layout()
```

```{code-cell} ipython3
disc_diffs = np.array(
    [
        float(np.max(np.abs(taps_centre(s)[1] - taps_disc_xx(s)[2])))
        for s in SIGMAS_GRID
    ]
)
pd.DataFrame(
    [
        {
            "n sigma": len(SIGMAS_GRID),
            "max |centre - disc|": disc_diffs.max(),
            "sigma at max": float(SIGMAS_GRID[int(np.argmax(disc_diffs))]),
            "share with |diff| > 1e-3": float(np.mean(disc_diffs > 1e-3)),
        }
    ]
)
```

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(6.0, 3.0))
ax.semilogy(SIGMAS_GRID, np.maximum(disc_diffs, 1e-20), "o-", color=C_THREE, ms=3)
ax.set_xlabel(r"$\sigma$")
ax.set_ylabel(r"max $|k_{\mathrm{centre}} - k_{\mathrm{disc}}|$")
ax.set_title(r"Centre rebuild vs disc + $\delta_{xx}$ (truncate $= 8$)")
fig.tight_layout()
```

On this thirty-$\sigma$ corpus the peak disagreement and the share above
$10^{-3}$ are the values in the table above. The discrete-analogue route is
therefore a different operator from either moment repair, not a rephrasing of
them. DIPlib and the centre-rebuild path stay on the sampling route;
Lindeberg prefers the disc route at fine $\sigma$
[@lindeberg2024discrete_approximations].

(sec-accuracy)=
## 10. Accuracy against continuous $G''$

Two contracts differ. Lindeberg's monomial test asks an order-$2$ operator for
response $2$ on $x^{2}$ and $0$ on $1$ and $x$
[@lindeberg2024discrete_approximations]. Continuous scale-space asks the
kernel to match $G'' * f$ for smooth $f$. Centre rebuild meets the monomial
contract by construction. The cosine

$$
(G'' * \cos(\omega\,\cdot\,))(0)
  = -\omega^{2}\,e^{-\sigma^{2}\omega^{2}/2}
$$

tests the continuous contract. Corpus: $\sigma$ on the thirty-point grid,
$\omega \in \{0.2, 0.5, 1.0\}$, `truncate = 8`. Relative error uses
denominator $\max(|target|, 10^{-12})$.

```{code-cell} ipython3
def route_kernel(name, sigma):
    """Return (x, k) for a named second-order route."""
    if name == "centre":
        return taps_centre(sigma)
    if name == "DIPlib":
        return taps_diplib(sigma)
    if name == "disc":
        x, _, k = taps_disc_xx(sigma)
        return x, k
    if name == "raw sample":
        x, _, k = raw_k2(sigma)
        return x, k
    raise ValueError(name)


ROUTE_NAMES = ("centre", "DIPlib", "disc", "raw sample")
OMEGAS = (0.2, 0.5, 1.0)
```

```{code-cell} ipython3
# Lindeberg monomials of order <= 2, and continuous target on x^4 at 0.
mono_rows = []
for name in ROUTE_NAMES:
    err_low, err_x2, err_x4 = [], [], []
    for s in SIGMAS_GRID:
        x, k = route_kernel(name, s)
        err_low.append(abs(kernel_response(k, x, lambda t: np.ones_like(t))))
        err_low.append(abs(kernel_response(k, x, lambda t: t)))
        err_x2.append(abs(kernel_response(k, x, lambda t: t**2) - 2.0))
        err_x4.append(abs(kernel_response(k, x, lambda t: t**4) - 12.0 * s**2))
    mono_rows.append(
        {
            "route": name,
            "max |resp on 1 or x|": max(err_low),
            "max |resp on x^2 - 2|": max(err_x2),
            "max |resp on x^4 - 12 sigma^2|": max(err_x4),
            "median |resp on x^4 - 12 sigma^2|": float(np.median(err_x4)),
        }
    )
pd.DataFrame(mono_rows)
```

Centre rebuild and DIPlib keep the order-$\le 2$ monomial errors at floating
point. The disc route is close, with a truncation residue at fine $\sigma$.
Raw sampling fails the monomial test. On $x^{4}$ the continuous target at the
origin is $12\sigma^{2}$. The disc route sits near $12\sigma^{2}+2$: the
central difference satisfies $\delta_{xx}(x^{4}) = 12x^{2}+2$, so after unit
mass smoothing the extra $+2$ remains. That gap is structural to
$\delta_{xx}$, not to truncation.

```{code-cell} ipython3
cos_rows = []
cos_rel = {}
for name in ROUTE_NAMES:
    rel = []
    for s in SIGMAS_GRID:
        x, k = route_kernel(name, s)
        for w in OMEGAS:
            tgt = continuous_Gpp_cos(s, w)
            got = kernel_response(k, x, lambda t, ww=w: np.cos(ww * t))
            rel.append(abs(got - tgt) / max(abs(tgt), 1e-12))
    cos_rel[name] = np.asarray(rel)
    cos_rows.append(
        {
            "route": name,
            "median rel err": float(np.median(rel)),
            "mean rel err": float(np.mean(rel)),
            "max rel err": float(np.max(rel)),
        }
    )
pd.DataFrame(cos_rows)
```

```{code-cell} ipython3
# Relative error vs sigma at omega = 0.5 (one slice of the corpus).
w = 0.5
fig, ax = plt.subplots(figsize=(6.5, 3.2))
for name, color, style in (
    ("centre", C_ONE, "o-"),
    ("DIPlib", C_TWO, "s--"),
    ("disc", C_THREE, "^-"),
):
    rel = []
    for s in SIGMAS_GRID:
        x, k = route_kernel(name, s)
        tgt = continuous_Gpp_cos(s, w)
        got = kernel_response(k, x, lambda t: np.cos(w * t))
        rel.append(abs(got - tgt) / max(abs(tgt), 1e-12))
    ax.semilogy(SIGMAS_GRID, np.maximum(rel, 1e-20), style, color=color, ms=3, label=name)
ax.set_xlabel(r"$\sigma$")
ax.set_ylabel(r"relative error vs continuous $G''*\cos$")
ax.set_title(rf"Continuous cosine accuracy ($\omega = {w}$, truncate $= 8$)")
ax.legend(fontsize=8)
fig.tight_layout()
```

Against continuous $G''$ on this cosine corpus, centre rebuild has a lower
mean relative error than DIPlib or disc. DIPlib's median is comparable to
centre rebuild, but its mean rises because of the moderate-$\sigma$ pedestal.
The disc route keeps a larger median error across the grid: $\delta_{xx}$
matches Lindeberg's discrete monomials of order $\le 2$, but it is not the
continuum second derivative. For overall agreement with continuous
scale-space $G''$, centre rebuild is the more accurate of the two on this
corpus. For Lindeberg's discrete contract at fine $\sigma$, the disc route is
the operator he recommends; centre rebuild matches the low-order monomial
numbers by a different mechanism.

## 11. Ways forward

Five runnable choices:

1. Centre rebuild: scale, then set the centre (`taps_centre`). This is the repair the notebook keeps.
2. The same rebuild after subtracting $S k_0$ (`taps_k0`).
3. DIPlib mean subtract (`taps_diplib`).
4. Sample continuous $G''$, then the same centre rebuild (`taps_from_Gpp`).
5. Discrete analogue plus $\delta_{xx}$ (`taps_disc_xx`).

Choice 4 matches choice 1 after repair. Choice 2 matches the moments of
choice 1, and Section 8.1 shows it does not improve the cosine error. Choice
3 matches choice 1 at fine and coarse $\sigma$ on `truncate = 8`, and
diverges in the middle of the corpus above. Choice 5 disagrees with choice 1
on most of the corpus. Use choice 1 when the target is continuous $G''$
(section 10). Use choice 5 when the contract is Lindeberg's discrete scale
space.

Drop a first centre rebuild before scaling. Section 8 shows it does not change
the kernel.

## 12. What each choice costs

Runtime of a 1-D correlate is the same when the support length matches.
Order-2 taps are even ($k_{-i} = k_i$), so correlation and convolution
agree; the correlate-vs-convolve sign flip that matters for $g_x$ is a no-op
here. The disc route can also run as smooth-then-$\delta_{xx}$ (two passes).
The cost that matters for the sampling repairs is how many kernels change
when the centre repair changes. `taps_centre` and `taps_k0` have the same
support, so a 1-D correlate of either takes the same time.

```{code-cell} ipython3
import time
import scipy.ndimage as ndi

img = np.random.default_rng(0).random((256, 256))
x, kc = taps_centre(1.0)
_, kd = taps_diplib(1.0)
n, T, kdisc = taps_disc_xx(1.0)
delta_xx = np.array([1.0, -2.0, 1.0])


def timed(k, nrep=30):
    t0 = time.perf_counter()
    for _ in range(nrep):
        ndi.correlate1d(img, k, axis=0, mode="reflect")
    return (time.perf_counter() - t0) / nrep


def timed_two_pass(nrep=30):
    t0 = time.perf_counter()
    for _ in range(nrep):
        sm = ndi.correlate1d(img, T, axis=0, mode="reflect")
        ndi.correlate1d(sm, delta_xx, axis=0, mode="reflect")
    return (time.perf_counter() - t0) / nrep


pd.DataFrame(
    [
        {
            "route": "centre rebuild",
            "n taps": len(kc),
            "seconds / call": timed(kc),
        },
        {
            "route": "DIPlib mean",
            "n taps": len(kd),
            "seconds / call": timed(kd),
        },
        {
            "route": "disc combined kernel",
            "n taps": len(kdisc),
            "seconds / call": timed(kdisc),
        },
        {
            "route": "disc smooth then delta_xx",
            "n taps": f"{len(T)}+3",
            "seconds / call": timed_two_pass(),
        },
    ]
)
```

```{code-cell} ipython3
pd.DataFrame(
    [
        {
            "corpus": "30 sigma in [0.1, 3], truncate=8",
            "share centre vs DIPlib |diff| > 1e-6": float(np.mean(diffs > 1e-6)),
            "share centre vs G'' |diff| > 1e-12": float(np.mean(gpp_diffs > 1e-12)),
            "share centre vs disc |diff| > 1e-3": float(np.mean(disc_diffs > 1e-3)),
            "share single vs double rebuild |diff| > 0": float(np.mean(rebuild_diffs > 0)),
        }
    ]
)
```

## 13. What not to do

**Trust an unrepaired sample of $G''$.** Section 7 shows
`unrepaired G'' sum` far from zero at $\sigma = 0.1$ and $0.5$. A constant
image then gets a non-zero second-derivative response.

**Use mean subtract with a very wide truncate.** Section 5 shows
`truncate = 100` at $\sigma = 0.5$: the DIPlib wing at the window edge is
about $2\cdot 10^{-5}$ while the centre-rebuild wing is $0$.

**Subtract $S k_0$ before the centre rebuild.** Section 8.1 shows the cosine
error does not improve. The subtraction changes the wings and adds a step.

**Keep a first centre rebuild before scaling.** Section 8 shows it is an
identity on the finished kernel; it only adds a write.

**Treat disc + $\delta_{xx}$ as the same as a repaired sample.** Section 9
measures the kernel gap; section 10 measures the continuous-accuracy gap.

**Pick disc + $\delta_{xx}$ for continuous $G''$ accuracy.** Section 10 shows
centre rebuild tracks the analytic cosine response more closely on this
corpus.

## 14. Summary

| question | answer | section |
| --- | --- | --- |
| Does a raw sample keep $\sum k = 0$ and $\sum k x^2 = 2$? | No at fine $\sigma$; at $\sigma = 0.1$ the raw sum is the centre tap | §3 |
| Do centre rebuild and DIPlib mean both restore the moments? | Yes, on the thirty-$\sigma$ corpus | §6 |
| When do the two repairs disagree? | Peak near moderate $\sigma$ on `truncate = 8`; wider truncate spreads a mean pedestal | §4, §5 |
| Does sampled $G''$ match the $k_0$ route after repair? | Yes: max $|diff|$ on the order of $10^{-16}$ over 30 $\sigma$ | §7 |
| Is a first centre rebuild needed? | No: max $|single - double| = 0$ on the corpus | §8 |
| Does subtracting $S k_0$ before the centre rebuild improve the cosine error? | No, on `truncate = 8`: mean relative error $3.77\times10^{-3}$ with it and $3.75\times10^{-3}$ without. Kernels differ by at most $3.1\times10^{-3}$ | §8.1 |
| Is disc + $\delta_{xx}$ the same as centre rebuild? | No: peak $\max\|diff\| \approx 0.55$ near $\sigma = 0.5$; $>90\%$ of the grid above $10^{-3}$ | §9 |
| Which tracks continuous $G''$ more closely? | Centre rebuild (lower mean relative cosine error than disc or DIPlib on this corpus) | §10 |

### Limits

- Corpus: 1-D kernels only; $\sigma \in [0.1, 3]$ on 30 points; default
  `truncate = 8`. Section 8.1 also uses `truncate` in $\{5, 8, 16, 32\}$.
  Section 5 checks `truncate = 100` at $\sigma = 0.5$.
- Continuous accuracy uses three cosines
  $\omega \in \{0.2, 0.5, 1.0\}$ and monomials through degree $4$; other
  signals were not tested.
- Discrete-analogue comparison uses $s = \sigma^{2}$ and the same truncate
  rule as the sampled kernels; Lindeberg's own windows may differ.
- No image-level Hessian or ridge filter was measured here.
- Versions: NumPy, pandas, SciPy and Matplotlib as installed in the workbook
  environment.
- DIPlib itself was not called; the mean-subtract recipe follows
  [@dspse78280] and [@diplib_gauss].
