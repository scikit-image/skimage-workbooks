---
title: 'On gold standards for the Hessian of a sampled image'
date: '2026-11-30'
kernelspec:
  display_name: Python 3 (ipykernel)
  language: python
  name: python3
---

:::{changelog}
2026-12-08 | claude-code:claude-opus-5-5 | Create workbook
:::

A test of `hessian_matrix` needs a reference: the Hessian that the filter
should give. An image is a grid of samples, and the Hessian is a property of
a continuous image, so the reference depends on what continuous image the
samples stand for. Two references are in use. The tests of the
`hessian-refactor` branch use sums of Gaussians fitted to photographs, whose
smoothed Hessian has a closed form [@mobahi2016closed_form], and a test of the
filter's frequency response. Stefan van der Walt proposes instead the
band-limited interpolant of the photograph itself, computed with the FFT,
whose smoothed Hessian is exact in every boundary mode; for `mode='reflect'`
it is the DCT construction of Rey Otero and Delbracio
[@rey_otero2016computing_exact].

§3 explains why a Hessian of pixels needs a model of the continuous image.
The two references make a continuous image from pixels in different ways.
The band-limited interpolant keeps every pixel value. Between the pixels it
is the one image with no content above the Nyquist frequency, so it rings
at sharp edges. Past the frame it takes its values from the boundary mode.
The Gaussian sum is a continuous image in its own right, defined
everywhere, and its pixels become the test image. It gives up the detail of
the photograph that is finer than its narrowest Gaussian. §4 shows both on
a small scene whose continuous form is known.

The question is what each reference can establish about the filter and about
the quantities computed from it. Coordinates are in array order: the first
index runs down the picture.

+++

## 1. Setup

```{code-cell} ipython3
import dataclasses
import functools

import numpy as np
import pandas as pd
import scipy.ndimage as ndi
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from scipy.special import roots_legendre
from scipy.stats import norm

from nbhelper import show_table
```

The subject under test is the one-pass Gaussian-derivative filter of the
`hessian-refactor` branch: one correlation per axis, with a sampled Gaussian
derivative kernel whose discrete moments are restored. The installed
scikit-image does not have it, so `taps` transcribes the kernel, as
`on_hessian_matrix_det.md` §2 does.

```{code-cell} ipython3
import skimage as ski

print("scikit-image", ski.__version__)
```

The Gaussian sums of `on_gaussian_sum_images.md`:

```{code-cell} ipython3
# Comparator: Gaussian sums with a closed-form Hessian.
import gaussian_sum as gs
```

```{code-cell} ipython3
# Categorical slots 1-3 of the default palette, as in the other workbooks.
# validate_palette.js, light mode: all checks pass; contrast WARN for slots
# 2-3, so every chart has a legend or a direct label.
COLOURS = {"photograph": "#257de0", "Gaussian sum": "#f47230", "third": "#00b894"}
INK, MUTED, GRID = "#191919", "#666666", "#dedcd5"
plt.rcParams.update(
    {"figure.dpi": 110, "font.size": 9, "axes.titlesize": 9,
     "axes.titlecolor": MUTED, "axes.edgecolor": GRID,
     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
     "figure.facecolor": "white"})
```

## 2. Helpers

+++

### 2.1 The filter under test

```{code-cell} ipython3
def taps(sigma, order, truncate=8):
    """1-D Gaussian derivative kernel with its discrete moments restored."""
    radius = int(truncate * sigma + 0.5)
    x = np.arange(-radius, radius + 1, dtype=float)
    smoothing = np.exp(-(x**2) / (2 * sigma**2))
    smoothing /= smoothing.sum()
    if order == 0:
        return smoothing
    if order == 1:
        kernel = smoothing * (x / sigma**2)
        return kernel / (kernel * x).sum()
    kernel = smoothing * ((x**2 - sigma**2) / sigma**4)
    kernel = kernel - kernel.sum() * smoothing
    centre = len(kernel) // 2
    kernel[centre] = -(kernel[:centre].sum() + kernel[centre + 1:].sum())
    kernel /= (kernel * x**2).sum() / 2
    kernel[centre] = -(kernel[:centre].sum() + kernel[centre + 1:].sum())
    return kernel


def one_pass(image, sigma, mode="nearest"):
    """[Hrr, Hrc, Hcc]: one correlation per axis, as on `hessian-refactor`."""
    k = {order: taps(sigma, order) for order in (0, 1, 2)}

    def element(order_r, order_c):
        out = ndi.correlate1d(image, k[order_r], axis=0, mode=mode)
        return ndi.correlate1d(out, k[order_c], axis=1, mode=mode)

    return [element(2, 0), element(1, 1), element(0, 2)]
```

### 2.2 The band-limited Hessian, in every mode

This is the construction of Stefan van der Walt's `test_hessian_schemes.py`,
as in `hessian_review.md` §3.7. Along one axis the smoothed derivative of
order $k$ of the band-limited interpolant at pixel $p$ is

$$
\sum_n x_n\, h_k(p - n), \qquad
h_k(t) = \frac{1}{2\pi}\int_{-\pi}^{\pi} (i\omega)^k e^{-\sigma^2\omega^2/2} e^{i\omega t}\, d\omega,
$$

with $x$ the axis padded without limit by `mode`. The padding folds into one
matrix per axis; §8.1 checks the result against a closed form.

```{code-cell} ipython3
@functools.cache
def _band_nodes(panels=256, order=32):
    """Composite Gauss-Legendre nodes and weights on [-pi, pi]."""
    x, w = roots_legendre(order)
    edges = np.linspace(-np.pi, np.pi, panels + 1)
    half = np.diff(edges)[:, None] / 2
    centre = (edges[:-1, None] + edges[1:, None]) / 2
    return (centre + half * x).ravel(), (half * w).ravel()


def _band_response(omega, sigma, k):
    """Smoothed derivative of order k at frequency omega."""
    return (1j * omega) ** k * np.exp(-(sigma**2) * omega**2 / 2)


@functools.cache
def _line_sums(n, sigma):
    """h_k and the run sums R_k(t) = sum over j >= 0 of h_k(t - j)."""
    t = np.arange(-(n - 1), n, dtype=float)
    omega, weight = _band_nodes()
    waves = np.exp(1j * np.outer(t, omega)) * weight / (2 * np.pi)
    sums = {}
    for k in (0, 1, 2):
        response = _band_response(omega, sigma, k)
        h = np.real(waves @ response)
        tail = np.real(waves @ (response * -0.5j / np.tan(omega / 2)))
        sums[k] = h, (k == 0) / 2 + h / 2 + tail
    return sums


@functools.cache
def _axis_operator(n, sigma, k, mode):
    """Matrix from the pixels of one axis to the smoothed derivative of order k."""
    p = np.arange(n)
    offset = p[:, None] - p[None, :]
    if mode in ("wrap", "reflect", "mirror"):
        period = {"wrap": n, "reflect": 2 * n, "mirror": 2 * n - 2}[mode]
        response = _band_response(2 * np.pi * np.fft.fftfreq(period), sigma, k)
        if period % 2 == 0:
            response[period // 2] = response[period // 2].real  # even interpolant
        kernel = np.real(np.fft.ifft(response))
        operator = kernel[offset % period]
        if mode == "reflect":
            operator += kernel[(offset - (2 * n - 1) + 2 * p[None, :]) % period]
        if mode == "mirror":
            twin = kernel[(offset - (2 * n - 2) + 2 * p[None, :]) % period]
            twin[:, [0, n - 1]] = 0
            operator += twin
        return operator
    h, run = _line_sums(n, sigma)[k]
    operator = h[offset + n - 1]
    if mode == "nearest":
        operator[:, 0] = (-1) ** k * run[n - 1 - p]
        operator[:, -1] = run[p]
    return operator


def band_limited_hessian(image, sigma, mode="nearest"):
    """[Hrr, Hrc, Hcc] of the band-limited interpolant padded by `mode`."""
    rows, cols = image.shape
    return [_axis_operator(rows, sigma, a, mode) @ image
            @ _axis_operator(cols, sigma, b, mode).T
            for a, b in ((2, 0), (1, 1), (0, 2))]
```

### 2.3 Measures

Every error is the largest absolute difference over the three elements, as a
fraction of the largest absolute value of the reference. The *border strip*
is every pixel within `int(8 * sigma + 0.5) + 1` of an edge, where the
filter's kernel reads past the frame; the *interior* is the rest.

`radial_power` multiplies the image by a Hann window before the DFT. The DFT
treats the image as periodic, so without the window the jump between
opposite edges adds power at all frequencies, and that power hides the top
of the band.

```{code-cell} ipython3
def border_strip(shape, sigma):
    """True on the pixels whose kernel reads past the frame."""
    reach = int(8 * sigma + 0.5) + 1
    strip = np.ones(shape, dtype=bool)
    strip[reach:-reach, reach:-reach] = False
    return strip


def errors(got, truth, sigma):
    """(interior, border) error, as a fraction of the reference's peak."""
    peak = max(np.abs(t).max() for t in truth)
    gap = np.max([np.abs(g - t) for g, t in zip(got, truth)], axis=0) / peak
    strip = border_strip(gap.shape, sigma)
    return gap[~strip].max(), gap[strip].max()


def radial_power(image):
    """Mean power of the Hann-windowed DFT in rings of |omega|, with the ring centres."""
    window = np.outer(np.hanning(image.shape[0]), np.hanning(image.shape[1]))
    spectrum = np.abs(np.fft.fft2((image - image.mean()) * window)) ** 2
    wr = 2 * np.pi * np.fft.fftfreq(image.shape[0])[:, None]
    wc = 2 * np.pi * np.fft.fftfreq(image.shape[1])[None, :]
    radius = np.hypot(wr, wc)
    edges = np.linspace(0, np.pi, 41)
    which = np.digitize(radius, edges) - 1
    keep = (which >= 0) & (which < 40)
    power = np.bincount(which[keep], spectrum[keep], 40) / np.bincount(which[keep], minlength=40)
    return (edges[:-1] + edges[1:]) / 2, power
```

### 2.4 The images

`camera`, and the Gaussian sum fitted to it. The sum is rendered with a
margin of 40 pixels and cropped, so that it continues past the frame as the
sum does (§7).

```{code-cell} ipython3
CAMERA = ski.util.img_as_float(ski.data.camera())
LEVELS, RESIDUAL = gs.fit(CAMERA)
PAD = 40
SHIFTED = [dataclasses.replace(level, row_centres=level.row_centres + PAD,
                               col_centres=level.col_centres + PAD)
           for level in LEVELS]
BIG_SHAPE = (CAMERA.shape[0] + 2 * PAD, CAMERA.shape[1] + 2 * PAD)
CROP = (slice(PAD, -PAD), slice(PAD, -PAD))
FIT = gs.render(SHIFTED, BIG_SHAPE)[CROP]


def fit_hessian(sigma):
    """Closed-form Hessian of the Gaussian sum at `sigma`, on the frame."""
    return [element[CROP] for element in gs.hessian(SHIFTED, BIG_SHAPE, sigma)]


print(f"Gaussian widths of the fit, coarse to fine: {gs.DELTAS}; "
      f"each level's centres are one width apart")
print(f"fit RMS residual: {np.sqrt(np.mean(RESIDUAL**2)):.3f}; "
      f"largest |residual|: {np.abs(RESIDUAL).max():.2f}")
```

### 2.5 Continuous images between the pixels

§4 evaluates each continuous image at positions between the pixels and
past the frame. `band_limited_matrix` is the 1-D band-limited interpolant of
§4.2, written as a matrix from the pixels to the positions `t`;
`gaussian_sum_at` evaluates a Gaussian sum at any positions.

```{code-cell} ipython3
def band_limited_matrix(n, t, mode):
    """Matrix from n pixels to their band-limited interpolant at positions t."""
    period = {"wrap": n, "reflect": 2 * n}[mode]
    omega = 2 * np.pi * np.fft.fftfreq(period)
    waves = np.exp(1j * np.outer(t, omega)) / period
    if period % 2 == 0:
        waves[:, period // 2] = np.cos(np.pi * t) / period  # even interpolant, as in §2.2
    dft = np.fft.fft(np.eye(period), axis=0)
    # wrap: the frame is one period; reflect: the frame, then its mirror image.
    extend = np.eye(n) if mode == "wrap" else np.vstack([np.eye(n), np.eye(n)[::-1]])
    return np.real(waves @ dft @ extend)


def band_limited_at(image, t_r, t_c, mode):
    """Band-limited interpolant of `image` at rows t_r and columns t_c."""
    return (band_limited_matrix(image.shape[0], t_r, mode) @ image
            @ band_limited_matrix(image.shape[1], t_c, mode).T)


def gaussian_sum_at(levels, t_r, t_c):
    """The Gaussian sum at rows t_r and columns t_c, not only at the pixels."""
    return sum(gs.basis(t_r, level.row_centres, level.delta) @ level.amplitudes
               @ gs.basis(t_c, level.col_centres, level.delta).T
               for level in levels)
```

### 2.6 Models of one line of pixels

§3.5 compares four continuous models of a line of 64 pixels, at positions
$-32$ to 31. Each model is evaluated on a fine grid of 64 positions per
pixel. `fit_gaussian_sum_1d` is the coarse-to-fine fit of `gaussian_sum.py`
on one axis. Smoothing a 1-D Gaussian of width $\delta$ by $\sigma$ gives
width $\sqrt{\delta^2 + \sigma^2}$ and multiplies its amplitude by
$\delta / \sqrt{\delta^2 + \sigma^2}$ [@mobahi2016closed_form], so
`gaussian_sum_1d` gives the smoothed sum and its derivatives exactly.

```{code-cell} ipython3
from scipy.interpolate import CubicSpline

LINE_N, LINE_STEPS = 64, 64
LINE_PIXELS = np.arange(LINE_N) - LINE_N // 2          # pixel positions -32 .. 31
LINE_FINE = np.arange(LINE_PIXELS[0] * LINE_STEPS, LINE_PIXELS[-1] * LINE_STEPS + 1) / LINE_STEPS
ON_PIXELS = slice(None, None, LINE_STEPS)               # LINE_FINE[ON_PIXELS] are the pixels
MODEL_NAMES = ("linear", "cubic spline", "band-limited", "Gaussian sum")


def fit_gaussian_sum_1d(values, deltas=gs.DELTAS):
    """Levels (delta, centres, amplitudes) of a 1-D sum, fitted coarse to fine."""
    residual = np.asarray(values, dtype=float)[:, None]
    positions = LINE_PIXELS.astype(float)
    levels = []
    for delta in deltas:
        centres = gs.grid_centres(LINE_N, delta) + LINE_PIXELS[0]
        basis = gs.basis(positions, centres, delta)
        amplitudes = gs.ridge_solve(basis, residual, gs.RIDGE)
        residual = residual - basis @ amplitudes
        levels.append((delta, centres, amplitudes[:, 0]))
    return levels


def gaussian_sum_1d(levels, x, sigma=0.0, order=0):
    """The 1-D sum smoothed by sigma, or its derivative of `order`, at x."""
    out = 0.0
    for delta, centres, amplitudes in levels:
        width = np.sqrt(delta**2 + sigma**2)
        out = out + (delta / width) * gs.basis(x, centres, width, order) @ amplitudes
    return out


def line_models(values):
    """The four continuous models of a line of pixels, on LINE_FINE."""
    return {
        "linear": np.interp(LINE_FINE, LINE_PIXELS, values),
        "cubic spline": CubicSpline(LINE_PIXELS, values, bc_type="natural")(LINE_FINE),
        "band-limited": band_limited_matrix(LINE_N, LINE_FINE - LINE_PIXELS[0], "reflect") @ values,
        "Gaussian sum": gaussian_sum_1d(fit_gaussian_sum_1d(values), LINE_FINE),
    }


def smoothed_second(fine_values, sigma):
    """Second derivative of a fine-grid model smoothed by sigma, on LINE_FINE."""
    return ndi.gaussian_filter1d(fine_values, sigma * LINE_STEPS, order=2,
                                 mode="nearest", truncate=8) * LINE_STEPS**2
```

## 3. Why the Hessian needs a continuous image

The second derivative is a limit:

$$
f''(x) = \lim_{h \to 0} \frac{f(x + h) - 2 f(x) + f(x - h)}{h^2} .
$$

The limit needs $f$ at points as near to $x$ as we like. An image gives $f$
only at the pixels, one unit apart, so the pixels alone have no second
derivative. A method that computes a Hessian from pixels assumes values
between the pixels. That assumption is a model of the continuous image.
This section uses 1-D examples, with pixels at the integers.

The examples use the Nyquist frequency. It is half a cycle per pixel:
$\omega = \pi$ radians per pixel, a wave with a period of 2 pixels. Pixels
one unit apart cannot show a faster wave. A wave above Nyquist gives the
same pixels as a wave below Nyquist (§6). The Nyquist frequency does not
depend on the size of the image, and it applies to each axis separately.
`camera` has no stated pixel size, so its Nyquist frequency is known in
pixel units only:

```{code-cell} ipython3
n_rows, n_cols = CAMERA.shape
dft_cycles = np.fft.fftfreq(n_rows) * n_rows   # DFT frequencies, cycles per image height
print(f"camera: {n_rows} x {n_cols} pixels")
print(f"Nyquist: 0.5 cycles per pixel = {0.5 * n_rows:g} cycles per image height; "
      f"the DFT frequencies run from {dft_cycles.min():g} to {dft_cycles.max():g}")
print(f"largest |omega| in the 2-D DFT, at a corner, / Nyquist: "
      f"{np.hypot(np.pi, np.pi) / np.pi:.3f}")
```

In the 2-D DFT, the largest frequency is at the corners, where both axes are
at Nyquist: $\lvert\omega\rvert = \sqrt{2}\,\pi$. For that reason the figure
in §11 runs to 1.41 times Nyquist.

An edge has content above Nyquist when its transition is narrower than about
one pixel. The derivative of an edge blurred to width $s$ is a Gaussian of
width $s$, so its spectrum at Nyquist is $e^{-\pi^2 s^2/2}$ of its value at
zero frequency. The height of the edge, and so the size of its gradient,
scales the whole spectrum and does not change that fraction:

```{code-cell} ipython3
show_table(pd.DataFrame({
    "transition width s (pixels)": [0.25, 0.5, 1.0, 1.5, 2.0],
    "spectrum at Nyquist / at zero": [np.exp(-np.pi**2 * s**2 / 2) for s in (0.25, 0.5, 1.0, 1.5, 2.0)]}),
    floatfmt=".1e")
```

A sharp step, of width zero, has content at every frequency. Its spectrum
falls only as $1/\omega$.

+++

### 3.1 A discrete formula is a model

The stencil $[1, -2, 1]$ gives $f(x - 1) - 2 f(x) + f(x + 1)$. It is the
exact second derivative of the parabola through the three samples:

```{code-cell} ipython3
import sympy as sp

t_sym, a_, b_, c_ = sp.symbols("t a b c")
p0, p1, p2 = sp.symbols("p0:3")
parabola = p0 + p1 * t_sym + p2 * t_sym**2
fit = sp.solve([parabola.subs(t_sym, -1) - a_, parabola.subs(t_sym, 0) - b_,
                parabola.subs(t_sym, 1) - c_], [p0, p1, p2])
print("second derivative of the parabola through (-1, a), (0, b), (1, c):",
      sp.diff(parabola, t_sym, 2).subs(fit))
```

Two curves through the same three samples: the parabola, and the parabola
plus $0.05 \sin^2(\pi t)$, which is zero at the three samples.

```{code-cell} ipython3
three_x = np.array([-1.0, 0.0, 1.0])
three_y = np.array([0.2, 0.7, 0.5])
p2c, p1c, p0c = np.polyfit(three_x, three_y, 2)
u = np.linspace(-1.5, 1.5, 601)
through_parabola = p0c + p1c * u + p2c * u**2
through_other = through_parabola + 0.05 * np.sin(np.pi * u) ** 2
print(f"stencil: {three_y[0] - 2 * three_y[1] + three_y[2]:.3f}; "
      f"parabola f'': {2 * p2c:.3f}; "
      f"other curve f''(0): {2 * p2c + 0.05 * 2 * np.pi**2:.3f}")

fig, ax = plt.subplots(figsize=(6.5, 2.8), layout="constrained")
ax.plot(u, through_parabola, color=COLOURS["photograph"], lw=2, label="parabola")
ax.plot(u, through_other, color=COLOURS["Gaussian sum"], lw=1.5,
        label="parabola + 0.05 sin^2(pi t)")
ax.plot(three_x, three_y, "o", color=INK, ms=5, label="samples")
ax.set_xlabel("position (pixels)")
ax.set_title("one stencil value, two curvatures at the centre")
ax.legend(frameon=False, loc="lower center")
ax.grid(color=GRID, lw=0.6)
```

Both curves pass through the samples. The stencil gives $-0.700$, the
parabola's second derivative. The other curve has a second derivative of
$+0.287$ at the centre: it bends the other way there.

So the stencil assumes that the image is a parabola near each pixel. Linear
interpolation between pixels makes a different assumption. Its second
derivative is zero between the pixels and is not defined at the pixels.
The band-limited interpolant of §4.2 makes a third. The question is not
whether to use a model, but which model. A gold standard must state its
model, or its true Hessian is not defined.

+++

### 3.2 The same pixels, a different curvature

Take a smooth curve $f(t)$, a Gaussian of width 3, and add
$a \sin^2(\pi t)$. The added term is zero at every integer, so the pixels do
not change. Its second derivative at every integer is $2\pi^2 a$:

```{code-cell} ipython3
STEPS = 64                                    # fine positions per pixel
x_fine = np.arange(-8 * STEPS, 8 * STEPS + 1) / STEPS
at_pixel = slice(None, None, STEPS)           # x_fine[at_pixel] are the integers
smooth_curve = np.exp(-(x_fine**2) / (2 * 3.0**2))
bump_size = 0.1
invisible = bump_size * np.sin(np.pi * x_fine) ** 2


def second_derivative(values):
    """Second difference on the fine grid, as a second derivative per pixel^2."""
    out = np.full_like(values, np.nan)
    out[1:-1] = (values[2:] - 2 * values[1:-1] + values[:-2]) * STEPS**2
    return out


change = second_derivative(smooth_curve + invisible) - second_derivative(smooth_curve)
inner_pixels = slice(STEPS, -STEPS, STEPS)
print(f"largest change at the pixels, values: {np.abs(invisible[at_pixel]).max():.1e}")
print(f"change of f'' at the pixels: {change[inner_pixels].min():.3f} to "
      f"{change[inner_pixels].max():.3f}; 2 pi^2 a = {2 * np.pi**2 * bump_size:.3f}")

fig, ax = plt.subplots(figsize=(7, 2.8), layout="constrained")
view = np.abs(x_fine) <= 6
ax.plot(x_fine[view], (smooth_curve + invisible)[view], color=COLOURS["Gaussian sum"],
        lw=1.2, label="f + a sin^2(pi t)")
ax.plot(x_fine[view], smooth_curve[view], color=COLOURS["photograph"], lw=2, label="f")
ax.plot(x_fine[at_pixel][np.abs(x_fine[at_pixel]) <= 6],
        smooth_curve[at_pixel][np.abs(x_fine[at_pixel]) <= 6], "o", color=INK, ms=4,
        label="pixels")
ax.set_xlabel("position (pixels)")
ax.set_title(f"two curves through the same pixels, a = {bump_size}")
ax.legend(frameon=False, loc="upper right")
ax.grid(color=GRID, lw=0.6)
```

The second derivative at every pixel moves by $2\pi^2 a$, and no pixel
changes. The second difference on the fine grid gives 1.972 for the change,
against 1.974 for $2\pi^2 a$; the difference is the error of the second
difference at a spacing of 1/64. So the pixels do not fix the unsmoothed second derivative at all.

+++

### 3.3 Smoothing reduces the freedom

`hessian_matrix` computes the Hessian of the image smoothed by a Gaussian
$g_\sigma$ of width $\sigma$:

$$
(f * g_\sigma)''(x) = \int f(t)\, g_\sigma''(x - t)\, dt .
$$

The integral uses $f$ at every $t$, between the pixels too. But smoothing
multiplies each frequency $\omega$ by $e^{-\sigma^2\omega^2/2}$. Because
$\sin^2(\pi t) = \tfrac{1}{2} - \tfrac{1}{2}\cos(2\pi t)$, the added term
varies at frequency $2\pi$, twice Nyquist. Its smoothed second derivative
at the pixels is $2\pi^2 a\, e^{-2\pi^2\sigma^2}$. The cell checks the
formula on the fine grid. The fine grid holds 64 periods, so `mode='wrap'`
continues it exactly.

The term that smoothing damps least is a wave at Nyquist, $\pi$, that is
zero at every pixel, such as $\sin(\pi t)$ times a slowly changing envelope
(§5). Its curvature is damped by about $e^{-\pi^2\sigma^2/2}$. The last
column gives that factor:

```{code-cell} ipython3
period_grid = np.arange(64 * STEPS) / STEPS   # 64 periods of sin^2(pi t)
periodic_bump = bump_size * np.sin(np.pi * period_grid) ** 2
rows = []
for sigma in (0.25, 0.5, 1.0, 1.5, 2.0):
    smoothed = ndi.gaussian_filter1d(periodic_bump, sigma * STEPS, order=2,
                                     mode="wrap", truncate=12) * STEPS**2
    rows.append({
        "sigma": sigma,
        "smoothed f'' of a sin^2, measured": np.abs(smoothed[::STEPS]).max(),
        "2 pi^2 a exp(-2 pi^2 sigma^2)": 2 * np.pi**2 * bump_size * np.exp(-2 * np.pi**2 * sigma**2),
        "Nyquist factor exp(-pi^2 sigma^2 / 2)": np.exp(-np.pi**2 * sigma**2 / 2)})
show_table(pd.DataFrame(rows), floatfmt=".1e")
```

The fraction of each term's curvature that smoothing leaves, as a function
of `sigma`. The dots are the rows of the table:

```{code-cell} ipython3
sigma_line = np.linspace(0.1, 2.5, 241)
table_sigmas = np.array([row["sigma"] for row in rows])
fig, ax = plt.subplots(figsize=(6.5, 3), layout="constrained")
for frequency, colour, label in ((2 * np.pi, COLOURS["Gaussian sum"], "term at 2 pi: a sin^2(pi t)"),
                                 (np.pi, COLOURS["photograph"], "term at pi: the Nyquist frequency")):
    damping = lambda s: np.exp(-(s**2) * frequency**2 / 2)
    ax.semilogy(sigma_line, damping(sigma_line), color=colour, lw=2, label=label)
    ax.semilogy(table_sigmas, damping(table_sigmas), "o", color=colour, ms=4)
ax.set_ylim(1e-20, 2)
ax.set_xlabel("sigma (pixels)")
ax.set_ylabel("curvature left / curvature before")
ax.set_title("smoothing removes curvature between the pixels")
ax.legend(frameon=False, loc="lower left")
ax.grid(color=GRID, lw=0.6)
```

The measured value follows the formula until it reaches rounding, about
$10^{-17}$. For an image that is smooth between the pixels, the choice of
model therefore matters little once `sigma` is about 1.5 or more, and it
matters a lot below 1.

+++

### 3.4 A sharp edge

Put a unit step between pixel 0 and pixel 1, at position $e$. Sampled at the
pixel centres, the step gives the same pixels $\ldots, 0, 0, 1, 1, \ldots$ for
any $e$ between 0 and 1. The smoothed step is $\Phi((x - e)/\sigma)$, with
$\Phi$ the standard normal distribution function. Its second derivative is

$$
-\frac{z\, \phi(z)}{\sigma^2}, \qquad z = \frac{x - e}{\sigma},
$$

with $\phi$ the standard normal density. Camera pixels are the mean over
each pixel's interval, $[n - \tfrac{1}{2}, n + \tfrac{1}{2}]$, not samples at
the centres. The figure shows three edges with the same centre samples and
their pixel means:

```{code-cell} ipython3
EDGES = (0.2, 0.5, 0.8)
EDGE_COLOURS = dict(zip(EDGES, (COLOURS["photograph"], COLOURS["Gaussian sum"], COLOURS["third"])))
centres = np.arange(-3, 5)
sub_positions = (np.arange(STEPS) + 0.5) / STEPS - 0.5   # inside one pixel


def pixel_means(edge):
    """Mean of the unit step at `edge` over each pixel's interval."""
    return np.array([np.mean(n + sub_positions > edge) for n in centres])


fig, axes = plt.subplots(1, 2, figsize=(9, 2.8), layout="constrained", sharey=True)
line = np.linspace(-3, 4, 1401)
for edge in EDGES:
    axes[0].plot(line, (line > edge).astype(float), color=EDGE_COLOURS[edge], lw=1.5,
                 label=f"edge at {edge}")
    axes[1].plot(centres, pixel_means(edge), "o-", color=EDGE_COLOURS[edge], ms=4, lw=1,
                 label=f"edge at {edge}")
axes[0].plot(centres, (centres > 0.5).astype(float), "o", color=INK, ms=4,
             label="samples at the centres")
axes[0].set_title("three steps; the same centre samples")
axes[1].set_title("pixel means: the edge pixel differs")
for ax in axes:
    ax.set_xlabel("position (pixels)")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.grid(color=GRID, lw=0.6)
show_table(pd.DataFrame({"pixel": centres, **{f"mean, edge at {e}": pixel_means(e) for e in EDGES}})
           .query("pixel in (0, 1)"), floatfmt=".2f")
```

The smoothed second derivative at pixel 0, for the three edges. The cell
checks the formula against smoothing on the fine grid:

```{code-cell} ipython3
step_grid = np.arange(-40 * STEPS, 40 * STEPS + 1) / STEPS
origin = 40 * STEPS                           # index of x = 0
rows, worst = [], 0.0
for sigma in (0.5, 1.0, 2.0):
    row = {"sigma": sigma}
    for edge in EDGES:
        z = (0 - edge) / sigma
        exact = -z * norm.pdf(z) / sigma**2
        # Each fine value is the step's mean over its own 1/STEPS interval, so
        # the edge stays at `edge` between fine positions.
        fine_step = np.clip((step_grid + 0.5 / STEPS - edge) * STEPS, 0, 1)
        fine = ndi.gaussian_filter1d(fine_step, sigma * STEPS,
                                     order=2, mode="nearest", truncate=12) * STEPS**2
        worst = max(worst, abs(fine[origin] - exact))
        row[f"edge at {edge}"] = exact
    rows.append(row)
show_table(pd.DataFrame(rows), floatfmt=".3f")
print(f"largest |fine grid - formula|: {worst:.1e}")
```

The same second derivative at `sigma` 1 along the line, with its values at
the pixels:

```{code-cell} ipython3
sigma = 1.0
fig, ax = plt.subplots(figsize=(7, 3), layout="constrained")
for edge in EDGES:
    z_line, z_pixels = (line - edge) / sigma, (centres - edge) / sigma
    ax.plot(line, -z_line * norm.pdf(z_line) / sigma**2, color=EDGE_COLOURS[edge], lw=1.5,
            label=f"edge at {edge}")
    ax.plot(centres, -z_pixels * norm.pdf(z_pixels) / sigma**2, "o", color=EDGE_COLOURS[edge], ms=4)
ax.axvline(0, color=MUTED, lw=0.8, ls=":")
ax.axhline(0, color=INK, lw=0.5)
ax.set_xlabel("position (pixels); the dotted line is pixel 0")
ax.set_title("smoothed second derivative of a step, sigma 1")
ax.legend(frameon=False, loc="upper right")
ax.grid(color=GRID, lw=0.6)
```

Each curve has the same shape, moved with its edge. The pixels sample each
curve at different points of that shape, so the values at the pixels differ.

At `sigma` 1 the answer at pixel 0 changes by a factor of 3 between edge
positions that the centre samples cannot tell apart, and at `sigma` 2 by a
factor of 3.7. The step does not lose this freedom with smoothing as
$\sin^2(\pi t)$ does. The content between the pixels here is the position of
the edge, and a change of position moves the whole response.

The pixel means keep part of the position: the pixel that holds the edge
takes a value between 0 and 1. A model must still turn those values back
into a continuous image. The band-limited model cannot make a jump, and at
a sharp step it rings (§8.2).

+++

### 3.5 One spike and one step under four models

A spike, one bright pixel, and a step, a jump between two pixels, are the
cases where the models differ most. Each model is a rule for the values
between the pixels:

* *Linear*: a straight line between neighbouring pixels.
* *Cubic spline*: a cubic between neighbouring pixels, with continuous first
  and second derivatives and zero second derivative at the ends
  [@scipy_cubicspline].
* *Band-limited*: the FFT model of §4.2 with `mode='reflect'`, a sum of sinc
  bumps (§4.3).
* *Gaussian sum*: five widths, from 16 down to 1.5, fitted coarse to fine as
  in §2.4, on one axis.

The spike is 1 at pixel 0 and 0 elsewhere. The step is 0 up to pixel 0 and 1
from pixel 1. The four models of each, through the same pixels:

```{code-cell} ipython3
LINES = {"spike": (LINE_PIXELS == 0).astype(float),
          "step": (LINE_PIXELS >= 1).astype(float)}
LINE_MODELS = {name: line_models(values) for name, values in LINES.items()}
MODEL_COLOURS = dict(zip(MODEL_NAMES, (MUTED, COLOURS["third"], COLOURS["photograph"],
                                       COLOURS["Gaussian sum"])))
near_line = np.abs(LINE_FINE) <= 6
near_pixels = np.abs(LINE_PIXELS) <= 6
fig, axes = plt.subplots(2, 4, figsize=(10, 4.6), sharex=True, sharey="row", layout="constrained")
for row_axes, (line_name, values) in zip(axes, LINES.items()):
    for ax, model in zip(row_axes, MODEL_NAMES):
        ax.plot(LINE_FINE[near_line], LINE_MODELS[line_name][model][near_line],
                color=MODEL_COLOURS[model], lw=1.8)
        ax.plot(LINE_PIXELS[near_pixels], values[near_pixels], "o", color=INK, ms=3.5)
        ax.axhline(0, color=INK, lw=0.5)
        ax.set_title(f"{line_name}: {model}")
        ax.grid(color=GRID, lw=0.6)
for ax in axes[1]:
    ax.set_xlabel("position (pixels)")

rows = []
for line_name, values in LINES.items():
    models = LINE_MODELS[line_name]
    rows.append({"line": line_name,
                 **{f"{model}: lowest value": models[model][near_line].min() for model in MODEL_NAMES},
                 "Gaussian sum: largest miss at the pixels":
                     np.abs(models["Gaussian sum"][ON_PIXELS] - values).max()})
show_table(pd.DataFrame(rows), floatfmt=".3f")
```

All four models give the same pixels, and they differ between them:

* The linear model has a corner at every pixel and stays between the pixel
  values (its lowest value is 0).
* The cubic spline is smooth. It dips below 0 beside the spike and the step,
  and the dips fade within a few pixels.
* The band-limited model ripples about 0 and changes sign about once a
  pixel. Its lowest value is the most negative of the four. Away from the
  spike its ripples fade slowly, because the sinc's tails fall off only as
  $1/t$ (§4.3).
* The Gaussian sum dips below 0 once on each side, and its dips are wider
  than the spline's. It does not pass through the pixels: for the spike its
  peak is 0.45 too low, and for the step it misses by up to 0.22.

The second derivative of each model at pixel 0, before smoothing, shows how
much the choice matters. The linear model has a straight line on each side
of each pixel, so its second derivative is zero between the pixels and a
spike, a Dirac delta, at each pixel. The weight of the delta at pixel $n$ is
the second difference $x_{n-1} - 2x_n + x_{n+1}$:

```{code-cell} ipython3
centre_index = np.argmin(np.abs(LINE_FINE))
rows = []
for line_name, values in LINES.items():
    models = LINE_MODELS[line_name]
    k = np.flatnonzero(LINE_PIXELS == 0)[0]
    weight = values[k - 1] - 2 * values[k] + values[k + 1]
    band = models["band-limited"]
    rows.append({
        "line": line_name,
        "linear": f"Dirac delta, weight {weight:g}",
        # Exact for the spline and the Gaussian sum; a second difference on
        # the fine grid for the band-limited model.
        "cubic spline": f"{CubicSpline(LINE_PIXELS, values, bc_type='natural')(0.0, 2):.3f}",
        "band-limited": f"{(band[centre_index + 1] - 2 * band[centre_index] + band[centre_index - 1]) * LINE_STEPS**2:.3f}",
        "Gaussian sum": f"{gaussian_sum_1d(fit_gaussian_sum_1d(values), np.array([0.0]), order=2)[0]:.3f}"})
show_table(pd.DataFrame(rows))
```

The second derivative at the spike is $-3.289$ for the band-limited model,
close to $-\pi^2/3 \approx -3.290$, the second derivative of the sinc at its
centre. It is $-4.392$ for the cubic spline and $-0.576$ for the Gaussian
sum, and the linear model has no value there at all. The values are exact
for the spline and the Gaussian sum. For the band-limited model the value is
a second difference on the fine grid, with an error of about $10^{-3}$ at a
spacing of 1/64. The pixels are the same in every case.

Smoothing makes the four answers closer. The smoothed second derivative at
`sigma` 1 along the line, for each model, with the band-limited answer as
a dashed line in each panel:

```{code-cell} ipython3
sigma = 1.0
fig, axes = plt.subplots(2, 4, figsize=(10, 4.6), sharex=True, sharey="row", layout="constrained")
for row_axes, line_name in zip(axes, LINES):
    reference = smoothed_second(LINE_MODELS[line_name]["band-limited"], sigma)
    for ax, model in zip(row_axes, MODEL_NAMES):
        curve = smoothed_second(LINE_MODELS[line_name][model], sigma)
        ax.plot(LINE_FINE[near_line], reference[near_line], "--", color=INK, lw=0.9)
        ax.plot(LINE_FINE[near_line], curve[near_line], color=MODEL_COLOURS[model], lw=1.8)
        ax.plot(LINE_PIXELS[near_pixels], curve[ON_PIXELS][near_pixels], "o",
                color=MODEL_COLOURS[model], ms=3.5)
        ax.axhline(0, color=INK, lw=0.5)
        ax.set_title(f"{line_name}: {model}")
        ax.grid(color=GRID, lw=0.6)
for ax in axes[1]:
    ax.set_xlabel("position (pixels)")
fig.suptitle("smoothed second derivative, sigma 1; dashed: band-limited", color=MUTED)
```

The largest difference from the band-limited answer at the pixels within 8
of the centre, as a fraction of the band-limited peak there. The last column
is the filter of §2.1 applied to the pixels:

```{code-cell} ipython3
central = np.abs(LINE_PIXELS) <= 8
rows = []
for line_name, values in LINES.items():
    for sigma in (0.5, 1.0, 2.0):
        reference = smoothed_second(LINE_MODELS[line_name]["band-limited"], sigma)[ON_PIXELS]
        peak = np.abs(reference[central]).max()
        row = {"line": line_name, "sigma": sigma}
        for model in ("linear", "cubic spline", "Gaussian sum"):
            got = smoothed_second(LINE_MODELS[line_name][model], sigma)[ON_PIXELS]
            row[model] = np.abs(got - reference)[central].max() / peak
        filtered = ndi.correlate1d(values, taps(sigma, 2), mode="nearest")
        row["filter of §2.1"] = np.abs(filtered - reference)[central].max() / peak
        rows.append(row)
show_table(pd.DataFrame(rows), floatfmt=".1e")
```

At `sigma` 0.5 the linear model and the filter both differ from the
band-limited answer by 17% of its peak, and the Gaussian sum by more than
70%. At `sigma` 1 the cubic spline is within 4% of the band-limited answer,
the filter within 2%, the linear model within 20%, and the Gaussian sum is
38% away, because it misses the pixels. At `sigma` 2 all are within 6%, and
the filter matches the band-limited answer to about $10^{-8}$. So the
filter of §2.1 is closest to the band-limited model, and the closeness grows
with `sigma`.

The linear model has a simple discrete form. Its second derivative is a
Dirac delta of weight $x_{n-1} - 2x_n + x_{n+1}$ at each pixel $n$, so its
smoothed second derivative at pixel $m$ is

$$
(f * g_\sigma)''(m) = \sum_n (x_{n-1} - 2 x_n + x_{n+1})\, g_\sigma(m - n) .
$$

That is the stencil $[1, -2, 1]$ followed by the Gaussian sampled at the
integers. A method that takes second differences of the pixels and then
smooths them assumes the linear model. The cell checks the formula against
the fine grid:

```{code-cell} ipython3
for line_name, values in LINES.items():
    for sigma in (0.5, 1.0, 2.0):
        offsets = np.arange(-int(8 * sigma + 1), int(8 * sigma + 1) + 1)
        sampled_gaussian = norm.pdf(offsets / sigma) / sigma
        formula = ndi.correlate1d(ndi.correlate1d(values, [1.0, -2.0, 1.0], mode="nearest"),
                                  sampled_gaussian, mode="nearest")
        fine = smoothed_second(LINE_MODELS[line_name]["linear"], sigma)[ON_PIXELS]
        print(f"{line_name}, sigma {sigma}: largest |formula - fine grid| at the pixels "
              f"{np.abs(formula - fine)[central].max():.1e}")
```

The formula and the fine grid agree to the accuracy of the fine grid.

+++

### 3.6 What each reference chooses

The kernel of `hessian_matrix` also reads values past the frame, where there
are no pixels at all; those values come from `mode` or from the model (§7).

So the pixels of a photograph do not fix one true Hessian. Each reference
makes one by choosing the continuous image:

* The band-limited interpolant takes the slowest curve through the pixels
  (§4.2). Its Hessian is exact for that curve, which rings at edges (§8.2).
* The Gaussian sum defines the continuous image first, and its pixels are
  the test image (§4.4). Its Hessian is known by construction. It has no
  detail finer than about 1.5 pixels (§4.6).
* An analytic scene, such as a step or a square, has a known continuous
  image and a stated pixel model (§3.4, §14.3).

A filter is correct only with respect to one of these. For smooth content
at `sigma` of about 1.5 or more, any reasonable model gives nearly the same
answer (§3.3, §5). The models differ at `sigma` below 1 and at sharp edges
and spikes (§3.2, §3.4, §3.5).

+++

## 4. Two ways to make a continuous image from pixels

Each reference starts by choosing the continuous image that the samples
stand for (§3). This section shows the two choices on a small scene whose
continuous form is known. The later sections measure what each choice does
to the Hessian.

+++

### 4.1 A scene and its pixels

The scene is a ramp, a smooth bump, and a disk with a sharp edge. The frame
is 32 × 32 pixels. Each pixel is the mean of the scene over the pixel's
square, as a camera sensor averages the light over its area. The mean is
computed on 16 × 16 sub-samples per pixel.

```{code-cell} ipython3
N_SCENE, SUB = 32, 16
DISK_CENTRE, DISK_RADIUS = (13.3, 18.6), 7.0


def scene(r, c):
    """The continuous scene: a ramp, a smooth bump and a sharp disk."""
    disk = np.hypot(r - DISK_CENTRE[0], c - DISK_CENTRE[1]) <= DISK_RADIUS
    bump = 0.5 * np.exp(-((r - 22) ** 2 + (c - 8) ** 2) / (2 * 3.0**2))
    ramp = 0.3 * c / N_SCENE + 0.1 * r / N_SCENE
    return ramp + bump + 0.6 * disk


# Pixel n covers [n - 1/2, n + 1/2] on each axis.
sub = (np.arange(N_SCENE * SUB) + 0.5) / SUB - 0.5
SCENE_PIXELS = scene(*np.meshgrid(sub, sub, indexing="ij")).reshape(
    N_SCENE, SUB, N_SCENE, SUB).mean(axis=(1, 3))

# Positions for the continuous images: 8 per pixel, from 8 pixels before
# the frame to 8 pixels past it.
T = np.arange(-8 * 8, (N_SCENE + 8) * 8 + 1) / 8
IN_FRAME = (T >= 0) & (T <= N_SCENE - 1)
SCENE_FINE = scene(*np.meshgrid(T, T, indexing="ij"))
```

### 4.2 The band-limited interpolant

Take the $N$ samples $x_n$ of one axis, with discrete Fourier transform
$X_k$ at the frequencies $\omega_k = 2\pi k / N$, for $k$ from $-N/2$ to
$N/2 - 1$. The band-limited interpolant is

$$
f(t) = \frac{1}{N} \sum_k X_k\, e^{i \omega_k t} .
$$

At every integer $t = n$ it equals the sample $x_n$. It has no frequency
above the Nyquist frequency $\pi$. For even $N$ the term at Nyquist takes
the even form $\cos(\pi t)$, which has the same values at the pixels. With
that choice, $f$ is the only continuous signal of period $N$, with no
content above Nyquist, that passes through the samples. On an image the
interpolant is applied to each axis in turn.

So the interpolant keeps the pixels exactly. Between the pixels it is a
choice: the smoothest one in the sense of frequency. Past the frame it is
another choice. The DFT treats the frame as one period, so the interpolant
repeats the frame (`mode='wrap'`). Applied to the frame followed by its
mirror image, the interpolant reflects at the edges instead
(`mode='reflect'`); that is the DCT construction
[@rey_otero2016computing_exact]. §2.2 pads with the other modes. In every
case the continuation past the frame comes from `mode`, not from the
pixels.

```{code-cell} ipython3
BL_WRAP = band_limited_at(SCENE_PIXELS, T, T, "wrap")
BL_REFLECT = band_limited_at(SCENE_PIXELS, T, T, "reflect")
on_pixels = np.ix_(IN_FRAME & (T == np.round(T)), IN_FRAME & (T == np.round(T)))
for name, values in (("wrap", BL_WRAP), ("reflect", BL_REFLECT)):
    print(f"band-limited, {name}: largest |interpolant - pixel| at the pixels "
          f"{np.abs(values[on_pixels] - SCENE_PIXELS).max():.1e}")
```

### 4.3 Two sums of bumps

The interpolant can also be written as a sum of bumps, one per pixel,
centred on the pixel and scaled by its value. On an unbounded line this is
the Whittaker–Shannon formula [@wikipedia_whittaker_shannon]:

$$
f(t) = \sum_n x_n \operatorname{sinc}(t - n), \qquad
\operatorname{sinc}(u) = \frac{\sin \pi u}{\pi u} .
$$

With `mode='wrap'` on $N$ pixels the bump is the periodic sinc. For even
$N$, with the even Nyquist term of §4.2, it is

$$
D_N(u) = \frac{\sin \pi u}{N \tan(\pi u / N)} .
$$

For `reflect`, the bump is the matching kernel of the DCT. The cell checks
that $D_N$ gives the interpolant of §4.2:

```{code-cell} ipython3
def periodic_sinc(u, n):
    """D_n(u): the bump of the band-limited interpolant, mode 'wrap', even n."""
    u = np.asarray(u, dtype=float)
    denominator = n * np.tan(np.pi * u / n)
    at_pixel = np.isclose(np.sin(np.pi * u / n), 0)  # u a multiple of n
    return np.where(at_pixel, 1.0,
                    np.sin(np.pi * u) / np.where(at_pixel, 1.0, denominator))


bumps = periodic_sinc(T[:, None] - np.arange(N_SCENE)[None, :], N_SCENE)
print("largest |bump matrix - band_limited_matrix|, wrap:",
      f"{np.abs(bumps - band_limited_matrix(N_SCENE, T, 'wrap')).max():.1e}")
```

The Gaussian sum has the same form: Gaussian bumps on a grid, each scaled
by an amplitude. The two forms differ in the bump. The sinc is 1 at its own
pixel and 0 at every other pixel. So the weights of the interpolant are the
pixel values themselves, and no fit is needed. A Gaussian of width 1.5 is
far from 0 at the next pixels:

```{code-cell} ipython3
offsets = np.arange(4)
show_table(pd.DataFrame({
    "offset (pixels)": offsets,
    "sinc": np.round(np.sinc(offsets), 12) + 0.0,  # + 0.0 turns -0.0 into 0.0
    "Gaussian, width 1.5": np.exp(-(offsets**2) / (2 * 1.5**2))}), floatfmt=".2f")
```

So the bumps of neighbouring centres overlap. The amplitudes must come from
a fit (§2.4), and the sum need not pass through the pixels.

The figure shows the two bumps in space and in frequency, then each kind of
bump summed along row 13 of the scene. The Gaussian panel uses a sum with
one width, 1.5, on one axis, fitted to that row by the ridge solve of
`gaussian_sum.py`. It is a simplified form of the 2-D sum, which has five
levels.

```{code-cell} ipython3
DELTA_MIN = gs.DELTAS[-1]
ROW = 13
pixel_row = SCENE_PIXELS[ROW]
columns = np.arange(N_SCENE, dtype=float)
centres = gs.grid_centres(N_SCENE, DELTA_MIN)
one_level = gs.ridge_solve(gs.basis(columns, centres, DELTA_MIN),
                           pixel_row[:, None], gs.RIDGE)[:, 0]
gauss_bumps = one_level[None, :] * gs.basis(T, centres, DELTA_MIN)
sinc_bumps = pixel_row[None, :] * bumps
miss = gs.basis(columns, centres, DELTA_MIN) @ one_level - pixel_row
print(f"one-level Gaussian sum on row {ROW}: RMS miss at the pixels {np.sqrt(np.mean(miss**2)):.3f}")

fig, axes = plt.subplots(2, 2, figsize=(9, 5.8), layout="constrained")
u = np.linspace(-6, 6, 961)
ax = axes[0, 0]
ax.plot(u, np.sinc(u), color=COLOURS["photograph"], lw=1.5, label="sinc")
ax.plot(u, np.exp(-(u**2) / (2 * DELTA_MIN**2)), color=COLOURS["Gaussian sum"], lw=1.5,
        label=f"Gaussian, width {DELTA_MIN}")
ax.plot(np.arange(-6, 7), np.zeros(13), "o", color=INK, ms=3, label="pixel positions")
ax.set_title("one bump, in space")
ax.set_xlabel("offset from its pixel (pixels)")
ax.legend(frameon=False, fontsize=8)

ax = axes[0, 1]
w = np.linspace(0, 2.5, 501)  # omega / Nyquist
ax.plot(w, (w <= 1).astype(float), color=COLOURS["photograph"], lw=1.5, label="sinc: a box")
for delta, style in ((DELTA_MIN, "-"), (0.5, ":")):
    ax.plot(w, np.exp(-(delta * np.pi * w) ** 2 / 2), style, color=COLOURS["Gaussian sum"],
            lw=1.5, label=f"Gaussian, width {delta}")
ax.axvline(1, color=MUTED, lw=0.8, ls=":")
ax.set_title("one bump, in frequency (relative to its value at 0)")
ax.set_xlabel("omega / Nyquist")
ax.legend(frameon=False, fontsize=8)

near = (T >= 4) & (T <= 30)
for ax, (parts, colour, title) in zip(axes[1], (
        (sinc_bumps, COLOURS["photograph"], "periodic sinc bumps, scaled by the pixels"),
        (gauss_bumps, COLOURS["Gaussian sum"], f"Gaussian bumps, width {DELTA_MIN}, fitted amplitudes"))):
    ax.plot(T[near], parts[near], color=MUTED, lw=0.5)
    ax.plot(T[near], parts.sum(axis=1)[near], color=colour, lw=2, label="sum of the bumps")
    ax.plot(columns[4:31], pixel_row[4:31], "o", color=INK, ms=3, label="pixels")
    ax.set_title(title)
    ax.set_xlabel(f"column (pixels), row {ROW}")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
for ax in axes.flat:
    ax.axhline(0, color=INK, lw=0.5)
    ax.grid(color=GRID, lw=0.6)
```

Every property of the band-limited interpolant in §4.5 follows from the
shape of its bump:

* **Exact at the pixels.** Each sinc is 0 at every other pixel, so the sum
  equals each pixel value.
* **Ringing.** The sinc's tails change sign every pixel and fall off only as
  $1/t$. Away from an edge, the tails of neighbouring bumps cancel. At a
  jump they do not, and the tails that are left make the oscillation.
* **Long reach.** Through the same slow tails, a jump affects the
  interpolant far away. With `mode='wrap'`, the jump at the frame edge rings
  across the frame.
* **A box spectrum.** The band limit is the spectrum of the sinc: flat up to
  Nyquist, then zero.

A Gaussian bump keeps one sign and has very short tails, so a jump
disturbs the sum only near the jump. In the lower right panel, the sum
overshoots once on each side of the disk edge and does not oscillate along
the row. The fitted amplitudes can be negative, and neighbouring bumps then
cancel in part. The spectrum of a Gaussian falls smoothly and has no edge.
The cost is the overlap, which forces a fit. This one-level sum misses the
pixels of the row by 0.043 RMS (printed above the figure). Narrowing the Gaussian brings its bump closer
to 0 at the next pixel, and makes its spectrum flatter below Nyquist and
larger above Nyquist (width 0.5 in the frequency panel). That is the trade
that §4.6 measures.

The polynomial fit is similar: $N$ points fix one
polynomial of degree $N - 1$. In the same way, $N$ pixels fix one sum of
waves with frequencies up to Nyquist, so the band limit plays the part of
the degree. Both fits are exact and unique. Neither constrains the curve
between the points, and both wiggle where the data change suddenly. The
analogy is loose: a polynomial wiggles most near the ends of its interval
(Runge's phenomenon), and the band-limited interpolant wiggles at a jump
(the Gibbs phenomenon).

+++

### 4.4 The Gaussian sum

The Gaussian sum is a continuous image in its own right. §2.4 fits it to a
photograph, with widths from 16 down to 1.5 pixels. Here it is fitted to
the 32 × 32 pixels of the scene in the same way. The sum is defined at every
point, inside and outside the frame. Its smoothed Hessian has a closed form
at every point and every `sigma` [@mobahi2016closed_form]. But it does not
pass through the pixels:

```{code-cell} ipython3
SCENE_LEVELS, scene_residual = gs.fit(SCENE_PIXELS)
GS_FINE = gaussian_sum_at(SCENE_LEVELS, T, T)
worst = np.unravel_index(np.abs(scene_residual).argmax(), scene_residual.shape)
print(f"Gaussian sum at the pixels: RMS miss {np.sqrt(np.mean(scene_residual**2)):.3f}, "
      f"largest miss {np.abs(scene_residual).max():.3f} at pixel {worst}")
print(f"distance of that pixel from the disk edge: "
      f"{abs(np.hypot(worst[0] - DISK_CENTRE[0], worst[1] - DISK_CENTRE[1]) - DISK_RADIUS):.2f}")
print(f"range of the pixel values: {np.ptp(SCENE_PIXELS):.2f}")
```

The largest miss is at the disk's edge, where the scene changes faster than
the narrowest Gaussian can follow. A test therefore does not use the
photograph as the test image. It uses the pixels of the sum (`FIT`, §2.4),
so that the test image and the reference come from the same continuous
image.

+++

### 4.5 Side by side

The scene, its pixels, and the two continuous images made from those
pixels. Each panel runs 8 pixels past the frame on every side; the dashed
square is the frame.

```{code-cell} ipython3
half = 0.5 / 8
fine_extent = (T[0] - half, T[-1] + half, T[-1] + half, T[0] - half)
fig, axes = plt.subplots(1, 4, figsize=(10, 2.9), layout="constrained")
panels = ((SCENE_FINE, "scene", fine_extent),
          (SCENE_PIXELS, "pixels", (-0.5, N_SCENE - 0.5, N_SCENE - 0.5, -0.5)),
          (BL_REFLECT, "band-limited, reflect", fine_extent),
          (GS_FINE, "Gaussian sum", fine_extent))
for ax, (image, title, extent) in zip(axes, panels):
    ax.imshow(image, cmap="gray", vmin=-0.1, vmax=1.3, extent=extent,
              interpolation="nearest")
    ax.add_patch(plt.Rectangle((-0.5, -0.5), N_SCENE, N_SCENE, fill=False,
                               ec=COLOURS["photograph"], ls="--", lw=0.8))
    ax.set_xlim(fine_extent[:2]), ax.set_ylim(fine_extent[2:])
    ax.set_title(title)
    ax.set_xticks([]), ax.set_yticks([])
```

Inside the frame, both continuous images look like blurred copies of the
scene. The sum has a dark halo around the disk, where it overshoots the
edge. Outside the frame they differ: the band-limited interpolant mirrors
the frame, and the sum shows bright and dark patches that no pixel asked
for. One row, through the disk, shows the differences:

```{code-cell} ipython3
row = np.array([float(ROW)])
profiles = {
    "scene": (scene(ROW, T), dict(color=INK, lw=2)),
    "band-limited, wrap": (band_limited_at(SCENE_PIXELS, row, T, "wrap")[0],
                           dict(color=COLOURS["photograph"], lw=1.2)),
    "band-limited, reflect": (band_limited_at(SCENE_PIXELS, row, T, "reflect")[0],
                              dict(color=COLOURS["third"], lw=1.2, ls="--")),
    "Gaussian sum": (gaussian_sum_at(SCENE_LEVELS, row, T)[0],
                     dict(color=COLOURS["Gaussian sum"], lw=1.5)),
}
fig, ax = plt.subplots(figsize=(8, 3.4), layout="constrained")
for name, (values, style) in profiles.items():
    ax.plot(T, values, label=name, **style)
ax.plot(np.arange(N_SCENE), SCENE_PIXELS[ROW], "o", color=INK, ms=3.5, label="pixels")
for edge in (-0.5, N_SCENE - 0.5):
    ax.axvline(edge, color=MUTED, lw=0.8, ls=":")
ax.set_xlabel("column (pixels); dotted lines are the frame edges")
ax.set_title(f"row {ROW}: the scene and three continuous images from its pixels")
ax.legend(frameon=False, ncol=3, loc="upper left")
ax.grid(color=GRID, lw=0.6)
```

Three contrasts, measured on this row:

```{code-cell} ipython3
edge_distance = np.abs(np.hypot(ROW - DISK_CENTRE[0], T - DISK_CENTRE[1]) - DISK_RADIUS)
away = IN_FRAME & (edge_distance > 2) & (T >= 3) & (T <= N_SCENE - 4)
outside = {"4 before the frame": T == -4, "4 past the frame": T == N_SCENE + 3}
rows = []
for name, (values, _) in profiles.items():
    if name == "scene":
        continue
    error = np.abs(values - profiles["scene"][0])
    rows.append({"continuous image": name,
                 "max |error|, frame, > 2 from the disk edge": error[away].max(),
                 **{f"|error| at {key}": error[where][0] for key, where in outside.items()}})
show_table(pd.DataFrame(rows), floatfmt=".3f")
wrap_row = profiles["band-limited, wrap"][0]
print("band-limited, wrap: value at column -8 minus value at column 24:",
      f"{wrap_row[T == -8][0] - wrap_row[T == 24][0]:.1e}")
```

* **At the sharp edge.** A signal with no content above Nyquist cannot
  jump. So the band-limited interpolants oscillate about the scene with a
  period of about 2 pixels. The oscillation is largest beside the disk edge
  and continues along the whole row; that is ringing. The Gaussian sum
  overshoots once on each side of each edge, and misses the pixels at the
  edge (§4.4). More than 2 pixels from the disk edge, the largest error of
  either kind is about 0.04 to 0.05 (first column of the table). Neither
  image follows the jump of the scene, and §8.2 measures what that does to
  the Hessian.
* **At the frame edge.** The `wrap` interpolant also rings at both frame
  edges. The ramp makes the right side of the frame brighter than the left,
  so repeating the frame puts a jump at the edge. Past the frame, `wrap`
  repeats the frame: its value 8 pixels before the frame equals its value at
  column 24, to rounding. `reflect` mirrors the frame and has no jump.
* **Past the frame.** No pixel constrains any of the three there. `wrap`
  and `reflect` take their values from the frame. The sum takes its values
  from the Gaussians nearest the edge: 4 pixels before the frame it is
  within 0.01 of the scene, and 4 pixels past the frame it is 0.19 away
  (last two columns of the table). Beyond its outermost centres, one coarse
  spacing past the frame, it falls to zero. For a test, the sum is the
  scene, so its continuation is the truth by definition. As a guess at the
  original scene, it is no better than a `mode`. §7 shows what the choice
  does to the Hessian at the border.

Over the whole frame, neither continuous image is the scene:

```{code-cell} ipython3
in_frame = np.ix_(IN_FRAME, IN_FRAME)
show_table(pd.DataFrame([
    {"continuous image": name,
     "RMS |image - scene| in the frame": np.sqrt(np.mean((values - SCENE_FINE)[in_frame] ** 2))}
    for name, values in (("band-limited, wrap", BL_WRAP),
                         ("band-limited, reflect", BL_REFLECT),
                         ("Gaussian sum", GS_FINE))]), floatfmt=".3f")
```

On this scene, the band-limited interpolants are a little closer to the
scene than the sum. Both errors come mostly from the sharp disk, which no
smooth image follows.

+++

### 4.6 The narrowest Gaussian sets the trade

The sum misses the pixels because its narrowest Gaussian has width 1.5. A
narrower one would follow the pixels more closely, at a cost. A Gaussian of
width $\delta$ multiplies frequency $\omega$ by $e^{-\delta^2\omega^2/2}$,
so at Nyquist its content is down by $e^{-\pi^2\delta^2/2}$. As $\delta$
falls, the sum gains content above Nyquist, which the pixels cannot carry.
Then the pixels of the sum no longer fix the sum between them.

The table fits the scene with five choices of the narrowest width. For each
fit, it gives the RMS miss at the pixels, the Nyquist factor, and the
largest difference between the sum and the band-limited interpolant of the
sum's own pixels. That difference is taken more than 6 pixels from the frame
edge, where the padding of the interpolant has little effect:

```{code-cell} ipython3
core = (T >= 6) & (T <= N_SCENE - 7)
pixel_positions = np.arange(N_SCENE, dtype=float)
rows, narrow = [], {}
for finest in (2.0, 1.5, 1.0, 0.7, 0.5):
    deltas = tuple(d for d in gs.DELTAS[:-1] if d > finest) + (finest,)
    levels, residual = gs.fit(SCENE_PIXELS, deltas=deltas)
    on_grid = gaussian_sum_at(levels, pixel_positions, pixel_positions)
    narrow[finest] = levels, on_grid
    gap = gaussian_sum_at(levels, T, T) - band_limited_at(on_grid, T, T, "reflect")
    rows.append({"narrowest width": finest,
                 "RMS miss at the pixels": np.sqrt(np.mean(residual**2)),
                 "Nyquist factor exp(-pi^2 delta^2 / 2)": np.exp(-np.pi**2 * finest**2 / 2),
                 "max |sum - interpolant of its pixels|, core": np.abs(gap[np.ix_(core, core)]).max()})
show_table(pd.DataFrame(rows), floatfmt=".1e")
```

With width 1.5, the sum and the interpolant of its pixels agree to about
$2\times10^{-4}$, so the pixels almost fix the sum, as the sampling theorem
asks. With width 0.5, the sum fits the pixels to $2\times10^{-4}$, but it
differs from the interpolant of its own pixels by $4\times10^{-2}$. Along
row 13, near the left edge of the disk:

```{code-cell} ipython3
levels, on_grid = narrow[0.5]
near = (T >= 6) & (T <= 18)
fig, ax = plt.subplots(figsize=(7, 3), layout="constrained")
ax.plot(T[near], gaussian_sum_at(levels, row, T)[0][near], color=COLOURS["Gaussian sum"],
        lw=1.5, label="Gaussian sum, narrowest width 0.5")
ax.plot(T[near], band_limited_at(on_grid, row, T, "reflect")[0][near],
        color=COLOURS["photograph"], lw=1.2, ls="--", label="band-limited interpolant of its pixels")
sel = (pixel_positions >= 6) & (pixel_positions <= 18)
ax.plot(pixel_positions[sel], on_grid[ROW][sel], "o", color=INK, ms=3.5, label="its pixels")
ax.set_xlabel("column (pixels)")
ax.set_title("the same pixels, two different curves between them")
ax.legend(frameon=False, loc="upper left")
ax.grid(color=GRID, lw=0.6)
```

Both curves pass through the same pixels and differ between them. A test on
such a sum would partly measure detail the pixels cannot carry, not the
filter. So the narrowest width of 1.5, with the ridge penalty of `gaussian_sum.py`, keeps
the sum close to band-limited, and the price is detail finer than about 1.5
pixels.

+++

### 4.7 The contrast

| | band-limited interpolant | Gaussian sum |
| --- | --- | --- |
| The bump at each centre | a periodic sinc: 0 at every other pixel, with slow tails that change sign (§4.3) | a Gaussian: overlaps its neighbours, with short tails that keep one sign (§4.3) |
| At the pixels | equal to them, to rounding (§4.2) | misses them (§4.4; for `camera`, §2.4) |
| Between the pixels | the one image with no content above Nyquist; rings at a sharp edge (§4.5, §8.2) | smooth; loses detail finer than its narrowest Gaussian (§4.5, §4.6) |
| Content at Nyquist | none | each bump of width 1.5 is down by $1.5\times10^{-5}$ (§4.6); the power of the `camera` sum is about $10^{-4}$ of the photograph's at 0.9 of Nyquist (§8.3) |
| Past the frame | set by `mode`: the frame repeated, mirrored or padded (§2.2, §4.5) | set by the Gaussians nearest the edge, then zero; the truth for a test, not for the original scene (§4.5, §7) |
| Smoothed Hessian | exact, for the interpolant in each `mode` (§8.1) | closed form, at every point and `sigma` (§2.4) |
| What it gives up | the scene at sharp edges and past the frame | the detail of the photograph finer than about 1.5 pixels |

Both continuous images are smooth, and both are close to band-limited. The
band-limited interpolant keeps the pixels and accepts ringing and a
continuation chosen by `mode`. The Gaussian sum gives up the finest detail
of the photograph. In return it is a known continuous image, defined
everywhere. A test takes the sum as the scene, so it needs no assumption
about the border.

+++

## 5. The pixels do not fix the image between them

§3.2 adds a term at twice the Nyquist frequency, which smoothing removes
fast. Smoothing damps a term at the Nyquist frequency least. Take a smooth
curve, and add to it such a term, which is zero at every integer:

$$
a(t) = 0.2\, \sin(\pi t)\, e^{-t^2 / (2 \cdot 24^2)} .
$$

The sum passes through the same samples as the curve. The samples cannot tell
the two apart, but their derivatives differ between the samples, and at them:

```{code-cell} ipython3
FINE = 64                                    # fine samples per pixel
t = np.arange(-160 * FINE, 160 * FINE + 1) / FINE
curve = np.exp(-(t**2) / (2 * 5.0**2))
alias = 0.2 * np.sin(np.pi * t) * np.exp(-(t**2) / (2 * 24.0**2))
on_pixels = slice(None, None, FINE)
print("largest |alias| at the pixels:", np.abs(alias[on_pixels]).max())

fig, ax = plt.subplots(figsize=(7, 2.8), layout="constrained")
view = np.abs(t) <= 12
ax.plot(t[view], curve[view] + alias[view], color=COLOURS["Gaussian sum"], lw=1.2,
        label="curve + alias")
ax.plot(t[view], curve[view], color=COLOURS["photograph"], lw=2, label="curve")
pixels = (np.abs(t) <= 12) & (np.arange(len(t)) % FINE == 0)
ax.plot(t[pixels], curve[pixels], "o", color=INK, ms=4, label="samples")
ax.set_xlabel("position (pixels)")
ax.legend(frameon=False, loc="upper right")
ax.set_title("two continuous signals through the same samples")
ax.grid(color=GRID, lw=0.6)
```

This is the freedom that the band-limited rule of §4.2 removes. A wave
above Nyquist has the same pixel values as a wave below Nyquist. In the same way, a fast wheel in a film can seem to turn slowly
backward. The pixels cannot tell such look-alike waves (aliases) apart. From
each set of look-alikes, the band-limited interpolant takes the slowest.
$N$ pixels fix exactly $N$ wave coefficients up to Nyquist, so that choice
gives one answer.

A smoothed derivative of the sampled image is a statement about one of these
continuous signals. Smoothing by a Gaussian of width $\sigma$ multiplies each
frequency $\omega$ by $e^{-\sigma^2\omega^2/2}$. The alias lies near the Nyquist
frequency $\pi$, so smoothing removes most of it. The smoothed second
derivative of the alias, at the pixels, computed on the fine grid:

```{code-cell} ipython3
rows = []
for sigma in (0.5, 1.0, 1.5, 2.0):
    second = ndi.gaussian_filter1d(alias, sigma * FINE, order=2, mode="constant",
                                   truncate=12) * FINE**2
    rows.append({"sigma": sigma,
                 "max |smoothed alias''| at the pixels": np.abs(second[on_pixels]).max(),
                 "0.2 pi^2 exp(-sigma^2 pi^2 / 2)": 0.2 * np.pi**2 * np.exp(-sigma**2 * np.pi**2 / 2)})
show_table(pd.DataFrame(rows), floatfmt=".1e")
```

The alias moves the smoothed second derivative at the pixels by about
$2\times10^{-3}$ at `sigma` 0.5, $10^{-3}$ at 1, and $2\times10^{-9}$ at 2. The
last column is the factor for a pure tone at Nyquist, the worst case: it is
0.57 at `sigma` 0.5 and $1.4\times10^{-2}$ at 1. From `sigma` 1.5 the alias is
within an order of magnitude of that factor and falls with it. So Gaussian
smoothing makes the answer almost independent of the continuous image chosen
between the pixels once `sigma` is about 1 or more, and not at 0.5, where a
tone at Nyquist keeps more than half its curvature.
Inside the frame, any two reasonable continuous images therefore give
nearly the same smoothed Hessian.

+++

## 6. Smoothing is applied to the samples, not before them

The smoothing in `hessian_matrix` is applied to the sampled image. It does not
make the original scene band-limited, and it cannot undo aliasing that
happened when the scene was sampled. What it controls is how much the answer
depends on the choice of interpolant, which §5 measures. So the claim that
"Gaussian smoothing guarantees sampling above Nyquist" is right about the
output, and only for `sigma` near 1 and above.

A wave above Nyquist shows the effect. A cosine at $1.25\pi$ has the same
samples as a cosine at $0.75\pi$, because $\cos(1.25\pi n) = \cos(0.75\pi n)$
for every integer $n$:

```{code-cell} ipython3
FAST, SLOW = 1.25 * np.pi, 0.75 * np.pi
wave_line = np.linspace(0, 8, 801)
wave_pixels = np.arange(9)
fig, ax = plt.subplots(figsize=(7, 2.6), layout="constrained")
ax.plot(wave_line, np.cos(FAST * wave_line), color=COLOURS["Gaussian sum"], lw=1.2,
        label="scene: cos(1.25 pi t)")
ax.plot(wave_line, np.cos(SLOW * wave_line), color=COLOURS["photograph"], lw=2,
        label="alias: cos(0.75 pi t)")
ax.plot(wave_pixels, np.cos(FAST * wave_pixels), "o", color=INK, ms=4, label="samples")
ax.set_xlabel("position (pixels)")
ax.set_title("a wave above Nyquist and its alias have the same samples")
ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.08))
ax.grid(color=GRID, lw=0.6)
```

The amplitude of the smoothed second derivative, for the scene, for the
alias, and from the filter of §2.1 applied to the samples. 64 samples hold
24 periods of the alias, so `mode='wrap'` continues them exactly:

```{code-cell} ipython3
samples_64 = np.cos(FAST * np.arange(64))
rows = []
for sigma in (1.0, 1.5, 2.0):
    rows.append({
        "sigma": sigma,
        "scene: (1.25 pi)^2 exp(-sigma^2 (1.25 pi)^2 / 2)": FAST**2 * np.exp(-(sigma * FAST) ** 2 / 2),
        "alias: (0.75 pi)^2 exp(-sigma^2 (0.75 pi)^2 / 2)": SLOW**2 * np.exp(-(sigma * SLOW) ** 2 / 2),
        "filter on the samples": np.abs(ndi.correlate1d(samples_64, taps(sigma, 2), mode="wrap")).max()})
show_table(pd.DataFrame(rows), floatfmt=".1e")
```

The filter gives the alias's answer, to the printed digits. At `sigma` 1
that answer is 50 times the scene's: $3.5\times10^{-1}$ against
$6.9\times10^{-3}$. Smoothing makes both answers small, but it cannot
separate them, because the samples are the same.

+++

## 7. The pixels do not fix the image beyond the frame

Outside the frame there are no samples at all, and smoothing cannot help: the
kernel reads the values that `mode` supplies. The Gaussian sum gives a scene
whose true continuation past the frame is known, because the sum is defined
everywhere. Compare the filter, in each mode, with the true smoothed Hessian of
the sum, at `sigma` 2:

```{code-cell} ipython3
MODES = ("nearest", "reflect", "mirror", "wrap", "constant")
sigma = 2.0
truth = fit_hessian(sigma)
rows, maps = [], {}
for mode in MODES:
    got = one_pass(FIT, sigma, mode)
    interior, border = errors(got, truth, sigma)
    rows.append({"mode": mode, "interior": interior, "border strip": border})
    peak = max(np.abs(e).max() for e in truth)
    maps[mode] = np.max([np.abs(g - e) for g, e in zip(got, truth)], axis=0) / peak
show_table(pd.DataFrame(rows), floatfmt=".1e")
```

```{code-cell} ipython3
corner = (slice(0, 64), slice(0, 64))
fig, axes = plt.subplots(1, 3, figsize=(9, 3.2), layout="constrained")
for ax, mode in zip(axes, ("nearest", "reflect", "constant")):
    shown = ax.imshow(maps[mode][corner], cmap="Blues",
                      norm=LogNorm(vmin=1e-13, vmax=1))
    ax.set_title(f"mode='{mode}', top-left 64 x 64")
    ax.set_xticks([]), ax.set_yticks([])
fig.colorbar(shown, ax=axes, shrink=0.8, label="error / peak, true continuation (log)")
```

On a logarithmic scale, the corner shows a band along the two edges, as
wide as the kernel's reach, where the error rises by more than ten orders of magnitude
over the interior. Inside the frame the
filter matches the true scene to rounding. On the border strip every mode is
wrong by a large fraction of the peak, because each mode
invents a continuation, and none is the scene's. This is the first point of
Stefan's comment, measured: the samples do not say what the Hessian should be
at the edge.

+++

## 8. Two ways to fix the continuous image

+++

### 8.1 The band-limited interpolant

The band-limited standard takes the continuous image to be the band-limited
interpolant of the samples, padded without limit by `mode`. Check the
construction of §2.2 on a Gaussian of width 3 in a 101 × 101 frame. It is
band-limited and zero at the border to rounding, so every mode pads it the
same way, and its smoothed Hessian has a closed form:

```{code-cell} ipython3
x3 = np.arange(101, dtype=float) - 50
blob3 = np.exp(-(x3[:, None] ** 2 + x3[None, :] ** 2) / (2 * 3.0**2))
rows = []
for sigma in (0.5, 1.0, 2.0):
    v = 9 + sigma**2
    g = np.exp(-(x3**2) / (2 * v))
    g1, g2 = -x3 / v * g, (x3**2 - v) / v**2 * g
    exact = [9 / v * np.outer(g2, g), 9 / v * np.outer(g1, g1), 9 / v * np.outer(g, g2)]
    rows.append({"sigma": sigma, **{
        mode: max(np.abs(a - b).max() for a, b in zip(band_limited_hessian(blob3, sigma, mode), exact))
        for mode in MODES}})
show_table(pd.DataFrame(rows), floatfmt=".0e")
```

### 8.2 The band-limited model at a sharp edge

The band-limited interpolant of a photograph is one continuous image among
many (§5), chosen by an assumption. Where the scene has a sharp edge, the
assumption is wrong: a band-limited signal cannot jump, so its interpolant
rings. The smoothed second derivative across a step of height 1 at
$x = 31.5$, in a row of 64 pixels: for the band-limited interpolant (by the
DCT, `mode='reflect'`), and for a true step, whose smoothed second derivative
is $\phi'((x - 31.5)/\sigma) / \sigma^2$ with $\phi$ the standard normal
density:

```{code-cell} ipython3
n_step = 64
x_step = np.arange(n_step, dtype=float)
step = (x_step > 31.5).astype(float)


def band_limited_second(u, sigma):
    """Smoothed second derivative of the band-limited interpolant of u, reflected."""
    extended = np.concatenate([u, u[::-1]])
    omega = 2 * np.pi * np.fft.fftfreq(2 * len(u))
    response = -(omega**2) * np.exp(-(sigma**2) * omega**2 / 2)
    return np.real(np.fft.ifft(np.fft.fft(extended) * response))[:len(u)]


def true_step_second(sigma):
    """Smoothed second derivative of a true unit step at 31.5."""
    z = (x_step - 31.5) / sigma
    return -z * norm.pdf(z) / sigma**2


rows = []
for sigma in (0.5, 1.0, 2.0):
    band, true = band_limited_second(step, sigma), true_step_second(sigma)
    far = np.abs(x_step - 31.5) > 4 * sigma
    peak = np.abs(true).max()
    rows.append({"sigma": sigma,
                 "max |band-limited - true| / peak": np.abs(band - true).max() / peak,
                 "the same, beyond 4 sigma of the edge": np.abs(band - true)[far].max() / peak})
show_table(pd.DataFrame(rows), floatfmt=".1e")
```

```{code-cell} ipython3
sigma = 1.0
near = slice(16, 48)
band, true = band_limited_second(step, sigma), true_step_second(sigma)
fig, axes = plt.subplots(2, 1, figsize=(7, 4.6), sharex=True, layout="constrained")
axes[0].plot(x_step[near], true[near], color=COLOURS["photograph"], lw=2, label="true step")
axes[0].plot(x_step[near], band[near], "o--", color=COLOURS["Gaussian sum"], ms=4, lw=1,
             label="band-limited interpolant")
axes[0].set_title("smoothed second derivative across a step, sigma = 1")
axes[0].legend(frameon=False)
axes[1].plot(x_step[near], (band - true)[near] / np.abs(true).max(), "o-",
             color=COLOURS["Gaussian sum"], ms=3, lw=1)
axes[1].set_ylabel("difference / peak")
axes[1].set_xlabel("pixel")
for ax in axes:
    ax.axhline(0, color=INK, lw=0.6)
    ax.grid(color=GRID, lw=0.6)
```

At `sigma` 1 the band-limited answer for a sharp step differs from the true
step's by a tenth of the peak, largest beside the edge, and the lower panel
shows it continuing, with alternating sign, past four `sigma` from the
edge. Both are exact; they are exact for different continuous
images. On a photograph, which has sharp edges, the band-limited standard is
the exact Hessian of an image that rings at every edge. That is a sound
reference for the filter, which works on the same samples, but it is not the
Hessian of the scene.

+++

### 8.3 Gaussian sums

The second standard fixes the continuous image differently: fit a sum of
Gaussians to the photograph and take the sum as the scene. The sum is defined
everywhere, it is smooth, and its smoothed Hessian has a closed form at every
point and every `sigma` [@mobahi2016closed_form]. The price is that the scene
is not the photograph:

```{code-cell} ipython3
fig, axes = plt.subplots(1, 3, figsize=(9, 3.2), layout="constrained")
for ax, (image, title) in zip(axes, ((CAMERA, "camera"), (FIT, "Gaussian sum"),
                                     (CAMERA - FIT, "camera - sum"))):
    ax.imshow(image, cmap="gray")
    ax.set_title(title)
    ax.set_xticks([]), ax.set_yticks([])
```

The difference is fine detail. The finest Gaussians of the fit have width 1.5
and spacing 1.5 pixels, so the sum holds little content near the Nyquist
frequency. Its power spectrum against the photograph's:

```{code-cell} ipython3
radius, power_camera = radial_power(CAMERA)
_, power_fit = radial_power(FIT)
fig, ax = plt.subplots(figsize=(6.5, 3), layout="constrained")
ax.semilogy(radius / np.pi, power_camera, color=COLOURS["photograph"], lw=2, label="camera")
ax.semilogy(radius / np.pi, power_fit, color=COLOURS["Gaussian sum"], lw=2, label="Gaussian sum")
ax.set_xlabel("|omega| / Nyquist")
ax.set_ylabel("mean power")
ax.set_title("the fit drops the top of the band")
ax.legend(frameon=False)
ax.grid(color=GRID, lw=0.6)
print("power ratio, sum / camera, at 0.9 of Nyquist:",
      f"{power_fit[radius / np.pi > 0.9][0] / power_camera[radius / np.pi > 0.9][0]:.1e}")
print("first ring where the sum has less than half the power of camera:",
      f"{radius[np.argmax(power_fit < power_camera / 2)] / np.pi:.2f} of Nyquist")
```

## 9. On the same pixels, the two standards agree

Give both standards the same pixels: the rendered Gaussian sum. The
band-limited standard takes the band-limited interpolant of those pixels; the
closed form takes the sum itself. Inside the frame:

```{code-cell} ipython3
rows = []
for sigma in (1.0, 2.0):
    interior, border = errors(band_limited_hessian(FIT, sigma, "nearest"), fit_hessian(sigma), sigma)
    rows.append({"sigma": sigma, "interior": interior, "border strip": border})
show_table(pd.DataFrame(rows), floatfmt=".1e")
```

In the interior the two agree to $2\times10^{-4}$ at `sigma` 1 and to
$1.4\times10^{-10}$ at `sigma` 2. The sum has little content near Nyquist (§8.3), and §5 shows
that smoothing at `sigma` 1 or more removes most of the freedom that content
leaves, so the band-limited interpolant of the sum and the sum itself have
nearly the same smoothed Hessian. On the border strip they
disagree, because the band-limited standard pads with `mode` and the sum
continues as itself (§7). So where both apply, the standards are not
competing opinions. They differ in which image they are given.

+++

## 10. How big is the filter's error on each

The one-pass filter, against the band-limited standard on `camera`, and
against the closed form on the Gaussian sum, in the interior:

```{code-cell} ipython3
rows = []
for sigma in (1.0, 2.0):
    on_camera, _ = errors(one_pass(CAMERA, sigma), band_limited_hessian(CAMERA, sigma), sigma)
    on_fit, _ = errors(one_pass(FIT, sigma), fit_hessian(sigma), sigma)
    rows.append({"sigma": sigma, "camera, band-limited": on_camera,
                 "Gaussian sum, closed form": on_fit})
show_table(pd.DataFrame(rows), floatfmt=".1e")
```

At `sigma` 1 the filter is about 60 times further from the reference on the
photograph than on the sum. The difference is in the images, not the
standards (§9). The sum lacks the top of the band (§8.3), and the filter is
least accurate there. Remove the top of the band from `camera` and measure
again:

```{code-cell} ipython3
spectrum = np.fft.fft2(CAMERA)
w_r = 2 * np.pi * np.fft.fftfreq(CAMERA.shape[0])[:, None]
w_c = 2 * np.pi * np.fft.fftfreq(CAMERA.shape[1])[None, :]
rows = []
for fraction in (1.0, 0.8, 0.67, 0.5):
    low = np.real(np.fft.ifft2(spectrum * (np.hypot(w_r, w_c) <= fraction * np.pi)))
    interior, _ = errors(one_pass(low, 1.0), band_limited_hessian(low, 1.0), 1.0)
    rows.append({"band kept / Nyquist": fraction, "interior error, sigma 1": interior})
show_table(pd.DataFrame(rows), floatfmt=".1e")
```

The power of the sum falls below half that of `camera` from 0.56 of
Nyquist (§8.3). With the band cut to two thirds of Nyquist, the error on
`camera` falls from $1.4\times10^{-2}$ to $5\times10^{-4}$, within a factor
of two of the error on the sum. The response of the filter shows why.
For one element, $H_{rr}$, the filter's frequency response is the product of
the responses of its two kernels; the exact response is
$-\omega_r^2 e^{-\sigma^2(\omega_r^2 + \omega_c^2)/2}$. Along the $\omega_r$
axis, at `sigma` 1:

```{code-cell} ipython3
def kernel_response(kernel, omega):
    """DFT response of a symmetric correlation kernel at `omega`."""
    radius = len(kernel) // 2
    offsets = np.arange(-radius, radius + 1)
    return (kernel[None, :] * np.cos(np.outer(omega, offsets))).sum(axis=1)


omega = np.linspace(0, np.pi, 200)
exact_rr = -(omega**2) * np.exp(-(omega**2) / 2)
filter_rr = kernel_response(taps(1.0, 2), omega)
fig, axes = plt.subplots(2, 1, figsize=(6.5, 4.6), sharex=True, layout="constrained")
axes[0].plot(omega / np.pi, -exact_rr, color=INK, lw=2, label="exact")
axes[0].plot(omega / np.pi, -filter_rr, "--", color=COLOURS["photograph"], lw=2, label="filter")
axes[0].set_ylabel("-response of Hrr")
axes[0].legend(frameon=False)
axes[1].semilogy(omega / np.pi, np.abs(filter_rr - exact_rr) / np.abs(exact_rr).max() + 1e-18,
                 color=COLOURS["photograph"], lw=2)
axes[1].set_ylabel("|error| / peak")
axes[1].set_xlabel("omega_r / Nyquist")
for ax in axes:
    ax.grid(color=GRID, lw=0.6)
axes[0].set_title("response along one axis, sigma = 1")
```

The error is small in the lower half of the band and grows toward Nyquist,
where the photograph has power and the sum has little.

+++

## 11. The interior error is fixed by the spectrum

The filter is linear and shift-invariant. Under `mode='wrap'` both the filter
and the band-limited standard are periodic, and the error image is the inverse
DFT of the response error $E(\omega)$ times the spectrum $U(\omega)$ of the
image. By Parseval's theorem, the RMS error is then a sum over frequencies of
$\lvert E U \rvert^2$. Check it on `camera`, for $H_{rr}$ at `sigma` 1:

```{code-cell} ipython3
sigma = 1.0
k2, k0 = taps(sigma, 2), taps(sigma, 0)
w0 = 2 * np.pi * np.fft.fftfreq(CAMERA.shape[0])
w1 = 2 * np.pi * np.fft.fftfreq(CAMERA.shape[1])
W0, W1 = np.meshgrid(w0, w1, indexing="ij")
exact_response = -(W0**2) * np.exp(-(sigma**2) * (W0**2 + W1**2) / 2)
E = kernel_response(k2, w0)[:, None] * kernel_response(k0, w1)[None, :] - exact_response
U = np.fft.fft2(CAMERA)
filtered = one_pass(CAMERA, sigma, mode="wrap")[0]
reference = band_limited_hessian(CAMERA, sigma, mode="wrap")[0]
print(f"RMS error, measured:      {np.sqrt(np.mean((filtered - reference) ** 2)):.9e}")
print(f"RMS error, from E and U:  {np.sqrt(np.sum(np.abs(E * U) ** 2)) / CAMERA.size:.9e}")
print(f"bound, max |E| x RMS of the image: {np.abs(E).max() * np.sqrt(np.mean(CAMERA**2)):.3e}")
```

The two agree to every printed digit. So, in the interior, the error on any
image is the response error weighted by that image's spectrum. It follows
that the RMS error is at most the largest response error times the RMS of the
image, for every image whose content is in the band; the last line is that
bound for `camera`, above the measured RMS error.

The frequencies that make the error differ between images. The figure gives
the cumulative share of $\sum \lvert E U \rvert^2$ below each $\lvert\omega\rvert$, for
`camera` and for the Gaussian sum. Here $U$ is the DFT of the image after the
Hann window of §2.3, so that the jump between opposite edges does not count:

```{code-cell} ipython3
hann = np.outer(np.hanning(CAMERA.shape[0]), np.hanning(CAMERA.shape[1]))
ring = (np.hypot(W0, W1) / np.pi).ravel()
by_ring = np.argsort(ring)
fig, ax = plt.subplots(figsize=(6.5, 3), layout="constrained")
for name, image, colour in (("camera", CAMERA, COLOURS["photograph"]),
                            ("Gaussian sum", FIT, COLOURS["Gaussian sum"])):
    share = (np.abs(E * np.fft.fft2((image - image.mean()) * hann)) ** 2).ravel()
    share /= share.sum()
    ax.plot(ring[by_ring], np.cumsum(share[by_ring]), color=colour, lw=2, label=name)
    print(f"{name}: share of the squared error from |omega| above half of Nyquist: "
          f"{share[ring > 0.5].sum():.2f}")
ax.axvline(1, color=MUTED, lw=0.8, ls=":")
ax.set_xlabel("|omega| / Nyquist (the dotted line is Nyquist on one axis)")
ax.set_ylabel("cumulative share of the squared error")
ax.set_title("Hrr error at sigma 1, by frequency")
ax.legend(frameon=False, loc="lower right")
ax.grid(color=GRID, lw=0.6)
```

For `camera`, all of the squared error, to two digits, comes from
frequencies above half of Nyquist, most of it near Nyquist. For the Gaussian
sum, 84% does, from frequencies between about 0.4 and 0.8 of Nyquist,
because the sum has little content above that. The largest response error
is what the frequency-response test of `hessian-refactor` measures, with
an impulse:

```{code-cell} ipython3
def frequency_error(sigma, band, size=257):
    """Worst error of the filter's response for |omega| <= band * pi, / its peak."""
    impulse = np.zeros((size, size))
    impulse[size // 2, size // 2] = 1
    measured = [np.real(np.fft.fft2(np.fft.ifftshift(e)))
                for e in one_pass(impulse, sigma, mode="constant")]
    omega = 2 * np.pi * np.fft.fftfreq(size)
    wr, wc = np.meshgrid(omega, omega, indexing="ij")
    damp = np.exp(-(sigma**2) * (wr**2 + wc**2) / 2)
    exact = [-(wr**2) * damp, -wr * wc * damp, -(wc**2) * damp]
    worst = np.max([np.abs(m - e) for m, e in zip(measured, exact)], axis=0)
    return worst[np.hypot(wr, wc) <= band * np.pi].max() / np.abs(exact[0]).max()


show_table(pd.DataFrame([
    {"sigma": s, "band / Nyquist": b, "worst response error / peak": frequency_error(s, b)}
    for s, b in ((1.0, 0.5), (1.0, 1.0), (2.0, 1.0))]), floatfmt=".1e")
```

The response errors here are fractions of the peak of the exact response,
and the errors of §10 are fractions of the peak of an image's Hessian, so the
two columns do not compare directly; the bound that connects them is the RMS
bound above. For the interior of a linear, shift-invariant filter, the
frequency test therefore carries the information that either photograph
standard carries. The
`hessian-refactor` test now runs it to Nyquist at `sigma` 1, which is the
content that the Gaussian sums lack.

+++

## 12. The border follows from the interior

On `hessian-refactor`, the filter extends each axis once by `mode`. So its
output on the border strip equals its output on the image padded by `mode` and
then cropped, where the original border is now interior:

```{code-cell} ipython3
NUMPY_PAD = {"nearest": "edge", "reflect": "symmetric", "mirror": "reflect",
             "wrap": "wrap", "constant": "constant"}
rows = []
for mode in MODES:
    direct = one_pass(CAMERA, 1.0, mode)
    padded = one_pass(np.pad(CAMERA, 40, mode=NUMPY_PAD[mode]), 1.0, mode)
    rows.append({"mode": mode, "max |direct - padded then cropped|":
                 max(np.abs(d - p[40:-40, 40:-40]).max() for d, p in zip(direct, padded))})
show_table(pd.DataFrame(rows), floatfmt=".0e")
```

The two are bit-identical, so the accuracy of the border is the interior
accuracy of a padded image, and §11 bounds it. The band-limited standard
measures it directly, for each mode:

```{code-cell} ipython3
rows = []
for mode in MODES:
    interior, border = errors(one_pass(CAMERA, 1.0, mode),
                              band_limited_hessian(CAMERA, 1.0, mode), 1.0)
    rows.append({"mode": mode, "interior": interior, "border strip": border})
show_table(pd.DataFrame(rows), floatfmt=".1e")
```

The border strip is no worse than the interior in any mode. This is the end-to-end
check that the band-limited standard adds: one number for the border, against
an exact reference, where the branch's tests reach the same conclusion through
the pad-once identity and the frequency bound.

+++

## 13. The border reaches the interior of the band-limited reference

The filter reads past the frame only within its reach, $8\sigma$ (§2.1).
Beyond that, its output does not depend on `mode`. The band-limited
reference has no such limit. Its interpolant is a sum of sinc bumps (§4.3)
over the image padded by `mode` without limit (§2.2), so the padding can
change the reference everywhere in the frame.

Compare the band-limited Hessian of `camera` in `nearest`, `wrap` and
`constant` with the same Hessian in `reflect`. `wrap` and `constant` make a
jump at the frame edge; `nearest` and `reflect` make only a change of slope
(§7). For each distance from the nearest edge, the table gives the largest
difference over the three elements and over the pixels at that distance,
as a fraction of the largest element of the `reflect` reference more than
20 pixels from the edge. The last row of each `sigma` is the filter of
§2.1, `wrap` against `reflect`:

```{code-cell} ipython3
EDGE_DISTANCE = np.minimum.reduce(np.meshgrid(
    np.minimum(np.arange(CAMERA.shape[0]), CAMERA.shape[0] - 1 - np.arange(CAMERA.shape[0])),
    np.minimum(np.arange(CAMERA.shape[1]), CAMERA.shape[1] - 1 - np.arange(CAMERA.shape[1])),
    indexing="ij"))
SHOWN_DISTANCES = (2, 5, 10, 20, 40, 80, 160)


def gap_by_distance(first, second, peak):
    """Largest element difference at each distance from the edge, / peak."""
    gap = np.max([np.abs(a - b) for a, b in zip(first, second)], axis=0) / peak
    return np.array([gap[EDGE_DISTANCE == d].max() for d in range(EDGE_DISTANCE.max() + 1)])


MODE_REACH = {}
rows = []
for sigma in (0.5, 1.0, 2.0):
    reference = {mode: band_limited_hessian(CAMERA, sigma, mode)
                 for mode in ("reflect", "nearest", "wrap", "constant")}
    peak = max(np.abs(h)[EDGE_DISTANCE > 20].max() for h in reference["reflect"])
    for mode in ("nearest", "wrap", "constant"):
        MODE_REACH[sigma, mode] = gap_by_distance(reference[mode], reference["reflect"], peak)
        rows.append({"sigma": sigma, "compared": f"band-limited, {mode} vs reflect",
                     **{f"{d} px": MODE_REACH[sigma, mode][d] for d in SHOWN_DISTANCES}})
    filtered = gap_by_distance(one_pass(CAMERA, sigma, "wrap"), one_pass(CAMERA, sigma, "reflect"), peak)
    rows.append({"sigma": sigma, "compared": "filter, wrap vs reflect",
                 **{f"{d} px": filtered[d] for d in SHOWN_DISTANCES}})
show_table(pd.DataFrame(rows), floatfmt=".1e")
```

The same differences for `wrap` against `reflect`, at every distance. The
dotted lines mark the filter's reach, $8\sigma + 1$, beyond which the
filter's difference is zero:

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(7, 3.2), layout="constrained")
for sigma, colour in zip((0.5, 1.0, 2.0), (COLOURS["photograph"], COLOURS["Gaussian sum"], COLOURS["third"])):
    gap = MODE_REACH[sigma, "wrap"]
    distance = np.arange(len(gap))
    ax.semilogy(distance[1:], gap[1:], color=colour, lw=1.8, label=f"sigma {sigma}")
    ax.axvline(int(8 * sigma + 0.5) + 1, color=colour, lw=0.9, ls=":")
ax.set_xlabel("distance from the nearest edge (pixels)")
ax.set_ylabel("largest difference / peak")
ax.set_title("band-limited reference, wrap vs reflect, camera")
ax.legend(frameon=False, loc="upper right")
ax.grid(color=GRID, lw=0.6)
```

The mode changes the band-limited reference at every distance in the frame:

* At `sigma` 0.5 the difference is about $10^{-2}$ of the peak 20 pixels from
  the edge, and 1 to $2\times10^{-3}$ at 160 pixels.
* At `sigma` 1 it is about $3\times10^{-4}$ at 20 to 40 pixels and
  $5\times10^{-5}$ at 160 pixels.
* At `sigma` 2 it is about $10^{-9}$ at 20 pixels, a few $10^{-10}$ at 40
  pixels, and below $10^{-10}$ from 80 pixels.

`nearest`, which makes no jump, changes the interior about as much as `wrap`
and `constant` do. The jumps of `wrap` and `constant` matter most within a
few pixels of the edge. The filter of §2.1 gives exactly the same output in
`wrap` and `reflect` beyond its reach.

A likely reason, which no cell here separates from other causes: the
band-limited smoothed-derivative kernel is the Gaussian derivative with its
spectrum cut off at Nyquist. A sharp cut-off in frequency gives a tail in
space that falls off slowly, as for the sinc, and its size follows what
remains of the Gaussian at Nyquist, $e^{-\pi^2\sigma^2/2}$: 0.29 at
`sigma` 0.5, $7\times10^{-3}$ at 1 and $3\times10^{-9}$ at 2 (§3).

Three consequences follow:

* At `sigma` 1 and above, the mode moves the reference in the interior by
  much less than the filter's interior error on `camera`,
  $1.5\times10^{-2}$ (§10). The interior results of §10 to §12 stand.
* At `sigma` 0.5, the mode moves the reference by about $10^{-2}$ well
  inside the frame. That is the size of the errors that a test at that
  `sigma` would measure, so there the band-limited interior is not
  independent of the border.
* The *interior* of §2.3 ends at the filter's reach. That limit suits the
  filter, not the band-limited reference, whose dependence on the border
  has no limit. The Gaussian sum has no padding, so its closed form does
  not depend on `mode` anywhere.

+++

## 14. Nonlinear consumers

§11 bounds the error of the Hessian elements. The quantities that callers use
are mostly nonlinear in the elements: the determinant, the eigenvalues, the
shape index, the vesselness filters, blob detection. A bound on the elements
does not carry over to them by itself. This section measures three, with the
filter's Hessian against each reference: on the Gaussian sum against its
closed form, and on `camera` against the band-limited standard.

```{code-cell} ipython3
from scipy.optimize import linear_sum_assignment
from skimage.feature import peak_local_max
from _skimage2.feature.blob import _prune_blobs


def scaled_det(H, sigma):
    """Scale-normalised determinant sigma^4 (Hrr Hcc - Hrc^2)."""
    return sigma**4 * (H[0] * H[2] - H[1] ** 2)


def eigenvalues(H):
    """(larger, smaller) eigenvalue of [[Hrr, Hrc], [Hrc, Hcc]] at each pixel."""
    trace = H[0] + H[2]
    spread = np.sqrt((H[0] - H[2]) ** 2 + 4 * H[1] ** 2)
    return (trace + spread) / 2, (trace - spread) / 2


def shape_index(H):
    """Koenderink's shape index in [-1, 1], from the two eigenvalues."""
    larger, smaller = eigenvalues(H)
    return (2 / np.pi) * np.arctan2(-(larger + smaller), larger - smaller)
```

### 14.1 The determinant and the shape index

The determinant is a product of elements, so an element error $\epsilon$
moves it by about $2\epsilon$ times the size of the Hessian. The shape index is
a ratio, $\arctan$ of the eigenvalue sum over the eigenvalue difference, so
where both are small an element error can move it by a large part of its
range, from $-1$ to $1$. In the
interior, each error as a fraction of the reference's peak, and for the shape
index the largest absolute error and the fraction of pixels where it exceeds
0.1:

```{code-cell} ipython3
CASES = {"Gaussian sum": (FIT, fit_hessian),
         "camera": (CAMERA, lambda s: band_limited_hessian(CAMERA, s))}
rows = []
for name, (image, reference) in CASES.items():
    for sigma in (1.0, 2.0):
        truth, got = reference(sigma), one_pass(image, sigma)
        inner = ~border_strip(image.shape, sigma)
        peak = max(np.abs(e)[inner].max() for e in truth)
        det_truth, det_got = scaled_det(truth, sigma), scaled_det(got, sigma)
        shape_error = np.abs(shape_index(got) - shape_index(truth))[inner]
        rows.append({
            "image": name, "sigma": sigma,
            "elements": max(np.abs(g - e)[inner].max() for g, e in zip(got, truth)) / peak,
            "determinant": np.abs(det_got - det_truth)[inner].max() / np.abs(det_truth)[inner].max(),
            "shape index, largest": shape_error.max(),
            "shape index, fraction > 0.1": np.mean(shape_error > 0.1)})
show_table(pd.DataFrame(rows), floatfmt=".2g")
```

The determinant carries the element error over at about the same size. The
shape index does not: on `camera` at `sigma` 1 an element error of
$1.5\times10^{-2}$ moves it by up to half its range. Where it does so:

```{code-cell} ipython3
sigma = 1.0
truth, got = band_limited_hessian(CAMERA, sigma), one_pass(CAMERA, sigma)
shape_error = np.abs(shape_index(got) - shape_index(truth))
curvedness = np.hypot(*eigenvalues(truth)) / max(np.abs(e).max() for e in truth)
inner = ~border_strip(CAMERA.shape, sigma)
large = inner & (shape_error > 0.1)
print(f"median curvedness / peak: all interior pixels {np.median(curvedness[inner]):.1e}, "
      f"pixels with shape-index error > 0.1: {np.median(curvedness[large]):.1e}")

fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.6), layout="constrained")
shown = axes[0].imshow(shape_error, cmap="Blues", vmin=0, vmax=0.5)
axes[0].set_title("|shape-index error|, camera, sigma 1")
fig.colorbar(shown, ax=axes[0], shrink=0.8)
shown = axes[1].imshow(curvedness, cmap="Greys", norm=LogNorm(vmin=1e-4, vmax=1))
axes[1].set_title("curvedness / peak (log)")
fig.colorbar(shown, ax=axes[1], shrink=0.8)
for ax in axes:
    ax.set_xticks([]), ax.set_yticks([])
```

The large errors are scattered pixels, many of them around the head and the
camera. Their curvedness is low: its median there is a tenth of its median
over the interior, and a small fraction of the peak. There the shape index,
a ratio, is ill-conditioned. A bound on the elements, relative to their peak, says nothing
about a ratio there. Measuring a consumer needs the consumer computed from a
reference Hessian.

+++

### 14.2 Blob detection

Blob detection takes local maxima of the scale-normalised determinant over
position and scale, as `blob_doh` does, at 11 `sigma` from 1.5 to 16 and a
threshold of 0.005. Blobs whose kernel reads past the frame depend on the
continuation (§7), so the comparison keeps only blobs farther than the kernel
reach from every edge. A filter blob matches a reference blob within the
larger of 2 pixels and half the reference `sigma`:

```{code-cell} ipython3
BLOB_SIGMAS = np.geomspace(1.5, 16, 11)


def detect(hessian_at, sigmas=BLOB_SIGMAS, threshold=0.005):
    """Blobs (row, col, sigma): maxima of sigma^4 det H over space and scale."""
    cube = np.stack([scaled_det(hessian_at(s), s) for s in sigmas], axis=-1)
    peaks = peak_local_max(cube, threshold_abs=threshold, exclude_border=False,
                           footprint=np.ones((3, 3, 3)))
    if len(peaks) == 0:
        return np.empty((0, 3))
    blobs = peaks.astype(float)
    blobs[:, 2] = sigmas[peaks[:, 2]]
    return _prune_blobs(blobs, 0.5)


def interior_blobs(blobs, shape):
    """Blobs whose kernel, 8 sigma wide, stays inside the frame."""
    reach = (8 * blobs[:, 2] + 0.5).astype(int) + 1
    keep = ((blobs[:, 0] >= reach) & (blobs[:, 1] >= reach)
            & (blobs[:, 0] < shape[0] - reach) & (blobs[:, 1] < shape[1] - reach))
    return blobs[keep]


def match(reference, found):
    """One-to-one matches within max(2, sigma / 2) pixels of the reference blob."""
    distance = np.hypot(reference[:, None, 0] - found[None, :, 0],
                        reference[:, None, 1] - found[None, :, 1])
    tolerance = np.maximum(2, reference[:, 2] / 2)[:, None]
    cost = np.where(distance <= tolerance, distance, 1e6)
    r, f = linear_sum_assignment(cost)
    keep = cost[r, f] < 1e6
    return r[keep], f[keep]


rows = []
for name, (image, reference) in CASES.items():
    gold = interior_blobs(detect(reference), image.shape)
    found = interior_blobs(detect(lambda s: one_pass(image, s)), image.shape)
    r, f = match(gold, found)
    rows.append({"image": name, "reference blobs": len(gold), "filter blobs": len(found),
                 "matched / reference": len(r) / len(gold),
                 "matched / filter": len(f) / len(found),
                 "same sigma": np.mean(found[f, 2] == gold[r, 2])})
show_table(pd.DataFrame(rows), floatfmt=".3g")
```

On both images the filter's blobs are the reference's, at the reference
scale, with one extra blob on the Gaussian sum. So the filter is faithful to
either reference through the detector. What neither row can show is whether
the reference blobs are those of the scene: for `camera` the reference is
the band-limited interpolant, chosen by assumption (§8.2).

+++

### 14.3 A sharp square: the reference that a consumer needs

A square of value 1 with sharp edges, covering pixels 32 to 63 of a 96 × 96
frame, has a closed-form smoothed Hessian, because it is the product of two
boxes. With $B(x) = \Phi((x - a)/\sigma) - \Phi((x - b)/\sigma)$, $a = 31.5$,
$b = 63.5$, the smoothed square is $B(r)B(c)$, and its derivatives are those
of the factors. Compare the determinant of the band-limited reference and of
the filter with the true square's:

```{code-cell} ipython3
x_sq = np.arange(96, dtype=float)
A_EDGE, B_EDGE = 31.5, 63.5
inside = (x_sq > A_EDGE) & (x_sq < B_EDGE)
square = np.outer(inside, inside).astype(float)


def true_square_hessian(sigma):
    """[Hrr, Hrc, Hcc] of the continuous square, smoothed by sigma."""
    za, zb = (x_sq - A_EDGE) / sigma, (x_sq - B_EDGE) / sigma
    box = norm.cdf(za) - norm.cdf(zb)
    first = (norm.pdf(za) - norm.pdf(zb)) / sigma
    second = (-za * norm.pdf(za) + zb * norm.pdf(zb)) / sigma**2
    return [np.outer(second, box), np.outer(first, first), np.outer(box, second)]


rows = []
for sigma in (1.0, 2.0, 4.0):
    det_true = scaled_det(true_square_hessian(sigma), sigma)
    det_band = scaled_det(band_limited_hessian(square, sigma, "constant"), sigma)
    det_filter = scaled_det(one_pass(square, sigma, "constant"), sigma)
    peak = np.abs(det_true).max()
    rows.append({"sigma": sigma,
                 "band-limited vs true square": np.abs(det_band - det_true).max() / peak,
                 "filter vs true square": np.abs(det_filter - det_true).max() / peak,
                 "filter vs band-limited": np.abs(det_filter - det_band).max() / np.abs(det_band).max()})
show_table(pd.DataFrame(rows), floatfmt=".1e")
```

```{code-cell} ipython3
sigma = 2.0
corner = (slice(24, 44), slice(24, 44))
det_true = scaled_det(true_square_hessian(sigma), sigma)
det_band = scaled_det(band_limited_hessian(square, sigma, "constant"), sigma)
top = np.abs(det_true).max()
fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), layout="constrained")
fig.suptitle("sigma^4 det H at the top-left corner of the square, sigma 2", color=MUTED)
for ax, (image, title, cmap, limit) in zip(axes, (
        (det_true, "true square", "RdBu_r", top),
        (det_band, "band-limited reference", "RdBu_r", top),
        (det_band - det_true, "difference", "RdBu_r", 0.05 * top))):
    shown = ax.imshow(image[corner], cmap=cmap, vmin=-limit, vmax=limit)
    ax.set_title(title)
    ax.set_xticks([]), ax.set_yticks([])
    fig.colorbar(shown, ax=ax, shrink=0.8)
```

At `sigma` 2 and 4 the filter matches the band-limited reference to
$10^{-8}$ or better, and both miss the true square's determinant by the same
amount: 4% of the peak at `sigma` 2, 1% at 4. At `sigma` 1 both miss it by
13%, and the filter differs from the reference by 3%. Scored against the
band-limited reference, the filter looks exact at `sigma` 2. Scored against
the scene, filter and reference are wrong together, and the difference panel
puts the error on the corner itself, where the two edges meet. The
band-limited reference does not show this error; the true square does. For
photograph-like content, the Gaussian sums play the part of the true
square.

+++

## 15. The sigmas that users choose

The tests of `hessian-refactor` measure the filter at `sigma` 1, 2 and 4.
The sections above find the largest errors at `sigma` 1 and below (§5, §10,
§13). This section asks which `sigma` values users pass, from a survey of
public code on GitHub.

`sigma_survey/survey.py` searched GitHub code on 2026-12-08, once for each
function and file type (`.py` and `.ipynb`), for the call and the word
`skimage`. It skipped forks, scikit-image itself, copies of scikit-image
modules in other repositories, and files identical to a file already read.
For each call it records a *setting*: the smallest `sigma`, the largest
`sigma`, and the number of `sigma` values. It reads a setting from literal
arguments and from the defaults of the current signatures. Where an argument
is a bare name, it takes the values of literal assignments to that name in
the same file (*by name*). It cannot read other arguments (*unread*). The
script's docstring gives the details.

`blob_doh` is in the survey because it computes a Hessian determinant. It
uses the box filters of `hessian_matrix_det(approximate=True)`, not
`hessian_matrix`; `on_hessian_det_approx.md` discusses those filters.

```{code-cell} ipython3
SURVEY = pd.read_csv("sigma_survey/settings.csv")
QUERIES = pd.read_csv("sigma_survey/queries.csv")
GROUPS = {"blob_doh": "blob_doh",
          "hessian_matrix": "one sigma", "hessian_matrix_det": "one sigma",
          "shape_index": "one sigma",
          "frangi": "ridge filters", "sato": "ridge filters", "meijering": "ridge filters"}
FUNCTIONS = list(GROUPS)
hits = QUERIES.groupby("function")[["total_count", "retrieved"]].sum()
coverage = pd.DataFrame({
    "hits reported": hits["total_count"],
    "hits read": hits["retrieved"],
    "calls": SURVEY.groupby("function").size(),
    "repositories": SURVEY.groupby("function")["repo"].nunique(),
    "unread calls": SURVEY[SURVEY.source == "unread"].groupby("function").size(),
}).reindex(FUNCTIONS).fillna(0).astype(int)
coverage["unread, % of calls"] = (100 * coverage["unread calls"] / coverage["calls"]).round()
show_table(coverage.reset_index(names="function"))
```

GitHub returns at most 1000 hits for one query, so the survey reads only
part of the `.py` hits for five of the seven functions. For the ridge
filters, about two calls in five pass their `sigma` values in a form the
script cannot read.

Each repository counts once for each distinct setting, so that one project
with many identical calls does not dominate. The table gives the settings
of each function; "default" is the share of settings that rely on the
default `sigma` values:

```{code-cell} ipython3
SETTINGS = (SURVEY[SURVEY.source != "unread"]
            .drop_duplicates(["function", "repo", "smallest", "largest", "n_sigma"]))


def sigma_shares(settings):
    """Per function: settings, percentiles of the smallest and largest sigma, and shares."""
    by_function = settings.groupby("function")
    return pd.DataFrame({
        "settings": by_function.size(),
        "smallest: median": by_function["smallest"].median(),
        "smallest: 90th pct": by_function["smallest"].quantile(0.9),
        "largest: median": by_function["largest"].median(),
        "largest: 90th pct": by_function["largest"].quantile(0.9),
        "% smallest < 1": 100 * by_function["smallest"].apply(lambda x: (x < 1).mean()),
        "% smallest <= 1": 100 * by_function["smallest"].apply(lambda x: (x <= 1).mean()),
        "% largest > 4": 100 * by_function["largest"].apply(lambda x: (x > 4).mean()),
        "% default": 100 * by_function["source"].apply(lambda x: (x == "default").mean()),
    }).reindex(FUNCTIONS)


SHARES = sigma_shares(SETTINGS)
show_table(SHARES.reset_index(names="function"), floatfmt=".3g")
```

The distribution of the smallest and the largest `sigma` of each setting,
for three groups of functions. The shaded band is the span that the tests
cover, from `sigma` 1 to 4:

```{code-cell} ipython3
group_colours = {"blob_doh": COLOURS["photograph"], "one sigma": COLOURS["Gaussian sum"],
                 "ridge filters": COLOURS["third"]}
fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True, layout="constrained")
for ax, column in zip(axes, ("smallest", "largest")):
    ax.axvspan(1, 4, color=GRID, alpha=0.6, lw=0)
    for group, colour in group_colours.items():
        values = np.sort(SETTINGS.loc[SETTINGS.function.map(GROUPS) == group, column].to_numpy())
        values = values[values > 0]  # a log axis cannot show sigma 0
        share = np.arange(1, len(values) + 1) / len(values)
        ax.step(values, share, where="post", color=colour, lw=2,
                label=f"{group} ({len(values)} settings)")
    ax.set_xscale("log")
    ax.set_xlabel(f"{column} sigma of a setting (log scale)")
    ax.set_title(f"{column} sigma; shaded: 1 to 4, the tested span")
    ax.grid(color=GRID, lw=0.6)
axes[0].set_ylabel("share of settings at or below")
axes[0].legend(frameon=False, loc="center left", fontsize=8)
```

The by-name rule can pick the wrong assignment. The table gives the shares
with and without the by-name settings:

```{code-cell} ipython3
literal_only = sigma_shares(SETTINGS[SETTINGS.source != "by name"])
columns = ["% smallest < 1", "% smallest <= 1", "% largest > 4"]
both = pd.concat([SHARES[columns].add_prefix("all: "),
                  literal_only[columns].add_prefix("without by name: ")], axis=1)
show_table(both.reset_index(names="function"), floatfmt=".3g")
```

What the survey shows, for the tests:

* **The smallest `sigma` is usually 1.** It is the median of the smallest
  `sigma` for every function except `hessian_matrix_det`, which has only a
  few settings. Most settings of the multi-scale functions start at 1 or
  less. So the regime where the filter's error on `camera` is largest among
  those measured, `sigma` 1 (§10), is in most settings.
* **Some settings go below the tested span.** Between one setting of
  `hessian_matrix` in seven (all settings) and one in ten (without the
  by-name settings) uses a `sigma` below 1. For the other functions the
  by-name settings change the shares by less than 4 percentage points. There the choice of
  continuous image matters most (§5), and so does the border (§13). The
  tests do not measure that regime.
* **The ridge filters and `blob_doh` reach above it.** About half of the
  ridge-filter settings have a largest `sigma` above 4; the default
  `range(1, 10, 2)` reaches 9. Nearly all `blob_doh` settings reach above 4.
  This notebook does not measure the filter above `sigma` 4.

+++

## 16. What each standard is for

+++

### 16.1 The frequency test bounds the filter

For the interior of a linear,
shift-invariant filter it carries the information of any photograph test
(§11), and the pad-once identity carries it to the border (§12). Neither
photograph standard is needed to bound the filter's error.

+++

### 16.2 The band-limited standard checks the filter on real images

It checks end to end, and it covers every mode at the border with one exact number (§12). It shows the
size of the error on real content at `sigma` 1 (§10). Its reference is exact
for the band-limited interpolant padded by `mode`; it is not the Hessian of
the scene at a sharp edge (§8.2), or beyond the frame (§7).

+++

### 16.3 The Gaussian sums give a known scene

Three uses follow from that, and
none of them is a bound on the filter:

* *A test of the model.* Every Fourier reference — the frequency test, the
  band-limited standard, the DCT — assumes the image is band-limited. Their
  agreement checks the code against that assumption. A scene with a known
  continuous Hessian shows how far the assumption is from the scene: §8.2
  measures it for a step, §9 for the sum.
* *An independent derivation.* The closed form comes from Mobahi's smoothing
  identity and the separable fit. It uses no DFT, no interpolant, no padding
  rule and no quadrature, so an error of convention shared by the filter and
  a Fourier reference would not pass it. This is a reading of how the two are
  built; no cell here plants such an error.
* *A scene for nonlinear consumers.* A bound on the elements does not bound
  a ratio such as the shape index (§14.1). On the same samples the filter
  follows either reference through the blob detector (§14.2). Where filter
  and band-limited reference are wrong together, as at the corners of a sharp
  square, the band-limited reference cannot show it and a known scene does
  (§14.3). `on_blob_doh_alternatives.md`
  §7.3 uses the Gaussian sums as the gold standard for `blob_doh` for that
  reason.

Two properties that might seem to favour the sums do not: the band-limited
interpolant is also defined between the pixels, and the per-axis operators of
§2.2 take a different `sigma` on each axis as easily as the closed form.

+++

## 17. What not to do

* **Do not read the Gaussian-sum score at `sigma` 1 as the error on
  photographs.** The sum lacks the top of the band, where the filter is least
  accurate; the error on `camera` is about 60 times larger (§10).
* **Do not read a band-limited border score as the error at the edge of a
  scene.** It is the error against the padding that `mode` defines. Against a
  true continuation every mode is far off (§7).
* **Do not call the band-limited answer the Hessian of a photograph.** At a
  sharp edge it is the Hessian of a ringing interpolant (§8.2).
* **Do not take the band-limited interior as free of the border at small
  `sigma`.** At `sigma` 0.5 the mode moves it by about $10^{-2}$ of the peak
  20 pixels from the edge (§13).
* **Do not drop the Gaussian sums on the ground that they add no information.**
  That holds for bounding a linear filter's interior error (§11), not for the
  model test or the nonlinear consumers (§14, §16).

+++

## 18. Summary

| question | frequency test | band-limited standard | Gaussian sums |
| --- | --- | --- | --- |
| What is the reference? | the exact response, per frequency | the band-limited interpolant of the image, padded by `mode` | a smooth scene fitted to the image |
| Bounds the filter's interior error? | yes, in RMS, for every image in the band (§11) | on the images it is given | on smooth images only (§10) |
| Covers the border? | through the pad-once identity (§12) | directly, per mode (§12) | against the true continuation (§7) |
| Content near Nyquist | all of it, at the bands chosen | all of the photograph's | little (§8.3) |
| Tests the band-limited model? | no | no | yes (§8.2, §9) |
| Reference for nonlinear consumers? | no | for the filter on the same samples, yes (§14.2); for the scene at sharp edges, no (§14.3) | yes (§14.2, §14.3) |

The FFT suggestion is right that smoothing makes the interior answer almost
independent of the interpolant at `sigma` 1 and above (§5), and right that the
band-limited answer can be computed exactly in every mode (§8.1). For bounding
the filter it adds no information to the frequency test and the pad-once
identity, but it does add an explicit check on real photographs. The Gaussian
sums stay for what no Fourier reference can do: test the band-limited model
against a known scene, and serve as the scene for nonlinear consumers of the
Hessian.

+++

### Limits

* One photograph, `camera`, and its Gaussian-sum fit; one step edge; one alias
  curve; one sharp square. `sigma` from 0.5 to 4, and to 16 for blob
  detection.
* The filter is a transcription of the `hessian-refactor` kernel, not the
  branch build.
* The independence of the closed form (§16) is argued from how the two are
  built, not demonstrated with a planted error.
* The nonlinear consumers measured are the determinant, the shape index and
  blob detection (§14); the vesselness filters are not measured. The sharp
  square is the only scene here with sharp edges and a known Hessian.
* The `sigma` survey (§15) is a sample of public code on GitHub, cut at 1000
  hits a query. It reads calls by regular expression, not by parsing the
  code. It cannot read about two ridge-filter calls in five, and its
  by-name values are a heuristic. A few parse errors remain in the tails of
  the distributions. It counts settings, not how often code runs.
