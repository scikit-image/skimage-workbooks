---
title: 'On gold standards for the Hessian of a sampled image'
date: 2026-11-30
kernelspec:
  display_name: Python 3 (ipykernel)
  language: python
  name: python3
---

:::{changelog}
2026-11-30 | claude-code:claude-opus-5-5 | Create workbook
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
matrix per axis; §6.1 checks the result against a closed form.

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
    """Mean power of the DFT in rings of |omega|, with the ring centres."""
    spectrum = np.abs(np.fft.fft2(image - image.mean())) ** 2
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
sum does (§5).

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

## 3. The pixels do not fix the image between them

Take a smooth curve, and add to it a function that is zero at every integer:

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
That is the half of the argument for the FFT that holds: inside the frame,
any two reasonable continuous images give nearly the same smoothed Hessian.

+++

## 4. Smoothing is applied to the samples, not before them

The smoothing in `hessian_matrix` is applied to the sampled image. It does not
make the original scene band-limited, and it cannot undo aliasing that
happened when the scene was sampled. What it controls is how much the answer
depends on the choice of interpolant, which §3 measures. So the claim that
"Gaussian smoothing guarantees sampling above Nyquist" is right about the
output, and only for `sigma` near 1 and above.

+++

## 5. The pixels do not fix the image beyond the frame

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

## 6. Two ways to fix the continuous image

+++

### 6.1 The band-limited interpolant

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

### 6.2 The band-limited model at a sharp edge

The band-limited interpolant of a photograph is one continuous image among
many (§3), chosen by an assumption. Where the scene has a sharp edge, the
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

### 6.3 Gaussian sums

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
```

## 7. On the same pixels, the two standards agree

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

In the interior the two agree to $2\times10^{-4}$ at `sigma` 1 and to rounding
at `sigma` 2. The sum has little content near Nyquist (§6.3), and §3 shows
that smoothing at `sigma` 1 or more removes most of the freedom that content
leaves, so the band-limited interpolant of the sum and the sum itself have
nearly the same smoothed Hessian. On the border strip they
disagree, because the band-limited standard pads with `mode` and the sum
continues as itself (§5). So where both apply, the standards are not
competing opinions. They differ in which image they are given.

+++

## 8. How big is the filter's error on each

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
standards (§7). The sum lacks the top of the band (§6.3), and the filter is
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

With the band cut to two thirds of Nyquist, about where the power of the sum
falls away (§6.3), the error on `camera` falls from $1.4\times10^{-2}$ to
$5\times10^{-4}$, within a factor of two of the error on the sum. The response of the filter shows why.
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

## 9. The interior error is fixed by the spectrum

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
That is what the frequency-response test of `hessian-refactor` measures, with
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
and the errors of §8 are fractions of the peak of an image's Hessian, so the
two columns do not compare directly; the bound that connects them is the RMS
bound above. For the interior of a linear, shift-invariant filter, the
frequency test therefore carries the information that either photograph
standard carries. The
`hessian-refactor` test now runs it to Nyquist at `sigma` 1, which is the
content that the Gaussian sums lack.

+++

## 10. The border follows from the interior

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
accuracy of a padded image, and §9 bounds it. The band-limited standard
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

## 11. Nonlinear consumers

§9 bounds the error of the Hessian elements. The quantities that callers use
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

### 11.1 The determinant and the shape index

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

### 11.2 Blob detection

Blob detection takes local maxima of the scale-normalised determinant over
position and scale, as `blob_doh` does, at 11 `sigma` from 1.5 to 16 and a
threshold of 0.005. Blobs whose kernel reads past the frame depend on the
continuation (§5), so the comparison keeps only blobs farther than the kernel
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
the band-limited interpolant, chosen by assumption (§6.2).

+++

### 11.3 A sharp square: the reference that a consumer needs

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

## 12. What each standard is for

The measurements so far divide the work.

+++

### 12.1 The frequency test bounds the filter

For the interior of a linear,
shift-invariant filter it carries the information of any photograph test
(§9), and the pad-once identity carries it to the border (§10). Neither
photograph standard is needed to bound the filter's error.

+++

### 12.2 The band-limited standard checks the filter on real images

It checks end to end, and it covers every mode at the border with one exact number (§10). It shows the
size of the error on real content at `sigma` 1 (§8). Its reference is exact
for the band-limited interpolant padded by `mode`; it is not the Hessian of
the scene at a sharp edge (§6.2), or beyond the frame (§5).

+++

### 12.3 The Gaussian sums give a known scene

Three uses follow from that, and
none of them is a bound on the filter:

* *A test of the model.* Every Fourier reference — the frequency test, the
  band-limited standard, the DCT — assumes the image is band-limited. Their
  agreement checks the code against that assumption. A scene with a known
  continuous Hessian shows how far the assumption is from the scene: §6.2
  measures it for a step, §7 for the sum.
* *An independent derivation.* The closed form comes from Mobahi's smoothing
  identity and the separable fit. It uses no DFT, no interpolant, no padding
  rule and no quadrature, so an error of convention shared by the filter and
  a Fourier reference would not pass it. This is a reading of how the two are
  built; no cell here plants such an error.
* *A scene for nonlinear consumers.* A bound on the elements does not bound
  a ratio such as the shape index (§11.1). On the same samples the filter
  follows either reference through the blob detector (§11.2). Where filter
  and band-limited reference are wrong together, as at the corners of a sharp
  square, the band-limited reference cannot show it and a known scene does
  (§11.3). `on_blob_doh_alternatives.md`
  §7.3 uses the Gaussian sums as the gold standard for `blob_doh` for that
  reason.

Two properties that might seem to favour the sums do not: the band-limited
interpolant is also defined between the pixels, and the per-axis operators of
§2.2 take a different `sigma` on each axis as easily as the closed form.

+++

## 13. What not to do

* **Do not read the Gaussian-sum score at `sigma` 1 as the error on
  photographs.** The sum lacks the top of the band, where the filter is least
  accurate; the error on `camera` is about 60 times larger (§8).
* **Do not read a band-limited border score as the error at the edge of a
  scene.** It is the error against the padding that `mode` defines. Against a
  true continuation every mode is far off (§5).
* **Do not call the band-limited answer the Hessian of a photograph.** At a
  sharp edge it is the Hessian of a ringing interpolant (§6.2).
* **Do not drop the Gaussian sums on the ground that they add no information.**
  That holds for bounding a linear filter's interior error (§9), not for the
  model test or the nonlinear consumers (§11, §12).

+++

## 14. Summary

| question | frequency test | band-limited standard | Gaussian sums |
| --- | --- | --- | --- |
| What is the reference? | the exact response, per frequency | the band-limited interpolant of the image, padded by `mode` | a smooth scene fitted to the image |
| Bounds the filter's interior error? | yes, in RMS, for every image in the band (§9) | on the images it is given | on smooth images only (§8) |
| Covers the border? | through the pad-once identity (§10) | directly, per mode (§10) | against the true continuation (§5) |
| Content near Nyquist | all of it, at the bands chosen | all of the photograph's | little (§6.3) |
| Tests the band-limited model? | no | no | yes (§6.2, §7) |
| Reference for nonlinear consumers? | no | for the filter on the same samples, yes (§11.2); for the scene at sharp edges, no (§11.3) | yes (§11.2, §11.3) |

The FFT suggestion is right that smoothing makes the interior answer almost
independent of the interpolant at `sigma` 1 and above (§3), and right that the
band-limited answer can be computed exactly in every mode (§6.1). For bounding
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
* The independence of the closed form (§12) is argued from how the two are
  built, not demonstrated with a planted error.
* The nonlinear consumers measured are the determinant, the shape index and
  blob detection (§11); the vesselness filters are not measured. The sharp
  square is the only scene here with sharp edges and a known Hessian.
