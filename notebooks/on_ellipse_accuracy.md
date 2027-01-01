---
title: 'A More Accurate Fit for EllipseModel'
date: '2027-01-01'
bibliography:
  - ../library.bib
kernelspec:
  display_name: Python 3 (ipykernel)
  language: python
  name: python3
---

:::{related}
https://github.com/scikit-image/scikit-image/pull/8492 | Fixes two errors in the same fit; this notebook starts from the code after that change
:::

:::{changelog}
2027-01-01 | claude-code:claude-opus-5-6 | Create workbook
:::

`skimage.measure.EllipseModel.from_estimate` fits an ellipse to points.
[](./on_ellipse_model.md) explains two errors in the fit, and their fixes. This notebook
starts from the fixed code. It shows that the fit loses accuracy when the points are on a
short arc, finds the step that loses it, and replaces that step with a QR factorization.

Points here are $(x, y)$. "Error" is the largest error in the centre and the semi-axes,
divided by the major semi-axis.

+++

## Setup

```{code-cell} ipython3
import time

import numpy as np
import pandas as pd
import scipy.linalg
import matplotlib.pyplot as plt

import skimage as ski
```

```{code-cell} ipython3
# Two categorical colours. The pair passes the dataviz palette validator (light).
C_NOW, C_NEW = '#eb6834', '#2a78d6'
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#dedcd5'
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
                     'xtick.color': MUTED, 'ytick.color': MUTED,
                     'grid.color': GRID, 'axes.axisbelow': True})
EPS = np.finfo(float).eps

pd.DataFrame({'version': {'scikit-image': ski.__version__, 'numpy': np.__version__,
                          'scipy': scipy.__version__}})
```

(sec-ea-method)=
## 1. The fit

A [conic](https://en.wikipedia.org/wiki/Conic_section) is the set of points where

$$a x^2 + b\,xy + c y^2 + d x + f y + g = 0 .$$

It is an ellipse if $4ac - b^2 > 0$. The fit makes the sum of the squares of the left side
as small as possible, with $4ac - b^2 = 1$. This is the method of Halíř and Flusser
[@halir1998numerically_stable], which improves the method of Fitzgibbon and others
[@fitzgibbon1999direct_least].

For given $v = (a, b, c)$, least squares gives the best $d, f, g$. The problem for $v$ is

$$S v = \lambda C v, \qquad
C = \begin{pmatrix} 0 & 0 & 2 \\ 0 & -1 & 0 \\ 2 & 0 & 0 \end{pmatrix}, \qquad
v^T C v = 4ac - b^2 .$$

$S$ is a 3 by 3 matrix, made from the points. The sum of squares is $v^T S v$. The ellipse
has the largest eigenvalue $\lambda$.

+++

### The code now

The functions in this section do the calculation of `EllipseModel` after the fixes. First,
the steps before and after the fit:

```{code-cell} ipython3
def normalize(points):
    """Move the mean of the points to 0, and divide by their standard deviation."""
    origin = points.mean(axis=0)
    points = points - origin
    scale = points.std()
    return (points / scale).T, origin, scale


def to_ellipse(v, rest, origin, scale):
    """(x0, y0, major, minor, theta) from the coefficients of the conic."""
    a, b, c = v
    d, f, g = rest
    b, d, f = b / 2, d / 2, f / 2
    det = b**2 - a * c
    x0, y0 = (c * d - b * f) / det, (a * f - b * d) / det
    numerator = a * f**2 + c * d**2 + g * b**2 - 2 * b * d * f - a * c * g
    term = np.sqrt((a - c)**2 + 4 * b**2)
    width = np.sqrt(2 * numerator / (det * (term - (a + c))))
    height = np.sqrt(2 * numerator / (det * (-term - (a + c))))
    phi = 0.5 * np.arctan2(-2 * b, c - a)
    if width < height:
        width, height, phi = height, width, phi + np.pi / 2
    return np.array([x0 * scale + origin[0], y0 * scale + origin[1],
                     width * scale, height * scale, phi % np.pi])


C = np.array([[0.0, 0.0, 2.0], [0.0, -1.0, 0.0], [2.0, 0.0, 0.0]])
LIMIT = 1e-6    # The class rejects a conic with 4ac - b^2 below this.
```

Then the fit. It forms $S$ from products of the columns:

```{code-cell} ipython3
def solve_now(x, y):
    """(a, b, c), with length 1, and (d, f, g). The code after the fixes."""
    D1 = np.vstack([x**2, x * y, y**2]).T
    D2 = np.vstack([x, y, np.ones_like(x)]).T
    S1, S2, S3 = D1.T @ D1, D1.T @ D2, D2.T @ D2
    S = S1 - S2 @ np.linalg.inv(S3) @ S2.T
    values, vectors = np.linalg.eig(np.linalg.inv(C) @ S)
    v = vectors[:, np.argmax(values.real)].real
    return v, -np.linalg.inv(S3) @ S2.T @ v


def fit_now(points):
    points = np.asarray(points)
    points = points.astype(np.promote_types(points.dtype, np.float32))
    (x, y), origin, scale = normalize(points)
    try:
        v, rest = solve_now(x, y)
    except np.linalg.LinAlgError:
        return None
    return to_ellipse(v, rest, origin, scale) if v @ C @ v >= LIMIT else None
```

(sec-ea-qr)=
### The fit with a QR factorization

Put the columns $x, y, 1, x^2, xy, y^2$ in a matrix $D$. Its
[QR factorization](https://en.wikipedia.org/wiki/QR_decomposition) is $D = QR$. $Q$ has
orthonormal columns, and $R$ is upper triangular. Divide $R$ into 3 by 3 blocks:

$$R = \begin{pmatrix} R_\text{lin} & R_\text{mixed} \\ 0 & R_\text{quad} \end{pmatrix} .$$

$Q$ does not change lengths. So for $u = (d, f, g)$, the sum of squares is

$$\|R_\text{lin}\, u + R_\text{mixed}\, v\|^2 + \|R_\text{quad}\, v\|^2 .$$

The best $u$ makes the first term 0: $u = -R_\text{lin}^{-1} R_\text{mixed}\, v$. The
second term is the smallest sum of squares for $v$. So $S = R_\text{quad}^T R_\text{quad}$,
and the fit does not have to form $S$.

The fit with QR changes only this step. $S$ then goes to the same eigenvalue problem as
before:

```{code-cell} ipython3
def qr_blocks(x, y):
    """R for the linear, mixed and quadratic columns."""
    D = np.stack([x, y, np.ones_like(x), x**2, x * y, y**2], axis=1)
    R = np.linalg.qr(D, mode='r')
    return R[:3, :3], R[:3, 3:], R[3:, 3:]


def solve_qr(x, y):
    """(a, b, c), with length 1, and (d, f, g), with the QR step."""
    R_lin, R_mixed, R_quad = qr_blocks(x, y)
    values, vectors = np.linalg.eig(np.linalg.inv(C) @ R_quad.T @ R_quad)
    v = vectors[:, np.argmax(values.real)].real
    return v, -np.linalg.solve(R_lin, R_mixed @ v)


def one_conic(R_quad, n_points):
    """False if more than one conic goes through all the points; see section 4."""
    return np.linalg.svd(R_quad, compute_uv=False)[1] > 1e-12 * np.sqrt(n_points)


def fit_qr(points, solve=solve_qr):
    (x, y), origin, scale = normalize(np.asarray(points).astype(float))
    if not one_conic(qr_blocks(x, y)[2], len(x)):
        return None
    v, rest = solve(x, y)
    return to_ellipse(v, rest, origin, scale) if v @ C @ v >= LIMIT else None
```

### Helpers

```{code-cell} ipython3
def ellipse_points(ellipse, t):
    """Points on an ellipse (x0, y0, major, minor, theta), at parameter values `t`."""
    x0, y0, p, q, theta = ellipse
    return np.stack([x0 + p * np.cos(theta) * np.cos(t) - q * np.sin(theta) * np.sin(t),
                     y0 + p * np.sin(theta) * np.cos(t) + q * np.cos(theta) * np.sin(t)], axis=1)


def random_ellipse(rng):
    q, p = np.sort(rng.uniform(5, 100, 2))
    return np.array([*rng.uniform(0, 200, 2), p + 1, q, rng.uniform(0, np.pi)])


def arc(rng, degrees, n=60):
    """`n` parameter values on an arc that starts at a random place."""
    return rng.uniform(0, 2 * np.pi) + np.sort(rng.uniform(0, np.deg2rad(degrees), n))


def error(fit, true):
    """Largest error in the centre and semi-axes, divided by the major semi-axis."""
    return np.inf if fit is None else np.abs(fit[:4] - true[:4]).max() / true[2]
```

(sec-ea-problem)=
## 2. The problem

The points are on a 20° arc of an exact ellipse, and are stored as `float32`. The cell takes
the first position of the arc for which the fit now has an error above 20%:

```{code-cell} ipython3
true = np.array([0, 0, 60, 30, np.deg2rad(20)])
for start in range(0, 360, 10):
    points = ellipse_points(true, np.deg2rad(start + np.linspace(0, 20, 40))).astype(np.float32)
    if 0.2 < error(fit_now(points), true) < np.inf:
        break
print('arc starts at', start)
fits = {'fit now': fit_now(points), 'fit with QR': fit_qr(points)}

fig, ax = plt.subplots(figsize=(6.4, 4.6))
whole = np.linspace(0, 2 * np.pi, 400)
ax.plot(*ellipse_points(true, whole).T, color=GRID, lw=7, label='true ellipse')
for (name, fit), colour in zip(fits.items(), (C_NOW, C_NEW)):
    ax.plot(*ellipse_points(fit, whole).T, color=colour, lw=2, label=name)
ax.plot(*points.T, 'o', color=INK, ms=4, label='points')
ax.set(aspect='equal', xlabel='$x$', ylabel='$y$')
ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(0.5, 1.2), ncols=2)
fig.tight_layout()
```

```{code-cell} ipython3
pd.DataFrame({'true': true} | fits, index=['x0', 'y0', 'major', 'minor', 'theta']).T.round(3)
```

Both curves go through the points. The fit now gives a different ellipse, without a
warning. `float64` points have the same problem on shorter arcs:

```{code-cell} ipython3
rng = np.random.default_rng(0)
ARCS = (360, 90, 30, 10, 5, 2, 1)
N_EACH = 200


def arc_errors(degrees, dtype=float, noise=0.0, fits=(fit_now, fit_qr)):
    """Errors for random ellipses: one row for each, one column for each fit."""
    rows = []
    for _ in range(N_EACH):
        true = random_ellipse(rng)
        points = ellipse_points(true, arc(rng, degrees))
        points = (points + rng.normal(0, noise, points.shape)).astype(dtype)
        rows.append([error(fit(points), true) for fit in fits])
    return np.array(rows)


exact = {degrees: arc_errors(degrees) for degrees in ARCS}
pd.DataFrame({f'{degrees}°': {
    'now: median error': f'{np.median(e[:, 0]):.0e}', 'QR: median error': f'{np.median(e[:, 1]):.0e}',
    'now: error > 1%': np.sum(e[:, 0] > 0.01), 'QR: error > 1%': np.sum(e[:, 1] > 0.01)}
    for degrees, e in exact.items()}).T.rename_axis(f'arc ({N_EACH} ellipses each)')
```

(sec-ea-cause)=
## 3. The cause

+++

### The step that loses the digits

The fit now removes the linear columns with this line:

```python
S = S1 - S2 @ np.linalg.inv(S3) @ S2.T
```

On a short arc, the points are almost on a line, and the curve is a small difference from
that line. So the linear columns explain almost all of the quadratic columns. The
subtraction is between two matrices with large, almost equal numbers, and the result is
small. The large numbers have rounding errors, and these stay in the result. The matrix
$S_3$ is also almost singular, so its inverse makes the errors larger.

With QR, the small numbers of $R_\text{quad}$ are calculated directly.

The next table compares $S$ from the two methods. The singular values of $R_\text{quad}$ are
$\sigma_1 \ge \sigma_2 \ge \sigma_3$. For points on one conic, $\sigma_3 = 0$.
$\sigma_2^2$ is the size of the numbers in $S$ that separate this conic from the others. An error in
$S$ is harmful if it is not small in comparison with $\sigma_2^2$:

```{code-cell} ipython3
def scatter_error(x, y, invert=np.linalg.inv):
    """Sizes: S1, sigma_2 squared, and the difference between the two versions of S."""
    D1 = np.vstack([x**2, x * y, y**2]).T
    D2 = np.vstack([x, y, np.ones_like(x)]).T
    S1, S2, S3 = D1.T @ D1, D1.T @ D2, D2.T @ D2
    R_quad = qr_blocks(x, y)[2]
    difference = (S1 - S2 @ invert(S3) @ S2.T) - R_quad.T @ R_quad
    sigma = np.linalg.svd(R_quad, compute_uv=False)
    return np.linalg.norm(S1), sigma[1]**2, np.linalg.norm(difference)


rows = {}
for degrees in ARCS:
    sizes = np.array([scatter_error(*normalize(ellipse_points(random_ellipse(rng), arc(rng, degrees)))[0])
                      for _ in range(N_EACH)])
    S1_size, sigma_squared, difference = np.median(sizes, axis=0)
    rows[f'{degrees}°'] = {'size of S₁': f'{S1_size:.0e}', 'σ₂²': f'{sigma_squared:.0e}',
                           'error in S': f'{difference:.0e}',
                           'error in S / σ₂²': f'{np.median(sizes[:, 2] / sizes[:, 1]):.0e}'}
pd.DataFrame(rows).T.rename_axis('arc (medians)')
```

$S_1$ stays large, and $\sigma_2^2$ becomes very small. The last column increases with the
error of the fit in section 2.

+++

### The square is not the problem

The QR fit also calculates $R_\text{quad}^T R_\text{quad}$. A product like this has the
squares of the singular values, and that often loses digits. To test this, compare with a
fit that forms no products. For points on one conic, the coefficients $(a, b, c, d, f, g)$ are the
last [singular vector](https://en.wikipedia.org/wiki/Singular_value_decomposition) of the
matrix $D$:

```{code-cell} ipython3
def fit_exact_points(points):
    """The conic through points that are all on one conic."""
    (x, y), origin, scale = normalize(points)
    D = np.stack([x, y, np.ones_like(x), x**2, x * y, y**2], axis=1)
    conic = np.linalg.svd(D)[2][-1]
    v, rest = conic[3:], conic[:3]
    return to_ellipse(v, rest, origin, scale) if v @ C @ v > 0 else None
```

Also compare with the effect of the last digit of the points. Move each coordinate to the
next `float64` number, up or down at random, and measure the change in the QR fit:

```{code-cell} ipython3
def last_digit(points):
    return np.nextafter(points, rng.choice([-np.inf, np.inf], points.shape))


rows = []
for _ in range(1500):
    degrees = 10**rng.uniform(0, np.log10(360))
    true = random_ellipse(rng)
    points = ellipse_points(true, arc(rng, degrees))
    qr = fit_qr(points)
    rows.append([degrees, error(fit_now(points), true), error(qr, true),
                 error(fit_exact_points(points), true), error(fit_qr(last_digit(points)), qr)])
degrees, *errors = np.array(rows).T
```

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(7, 4.8))
for e, colour, label in [(errors[0], C_NOW, 'fit now'), (errors[1], C_NEW, 'fit with QR')]:
    ax.plot(degrees, np.where(np.isfinite(e), e, np.nan), 'o', color=colour, ms=3, alpha=0.5,
            label=label)
edges = np.logspace(0, np.log10(360), 16)
which = np.digitize(degrees, edges)
middle = [np.median(errors[3][which == k]) for k in range(1, len(edges))]
ax.plot(np.sqrt(edges[1:] * edges[:-1]), middle, color=INK, lw=2, ls='--',
        label='change from the last digit of the points (median)')
ax.axhline(0.01, color=MUTED, lw=1, ls=':')
ax.text(360, 0.013, 'error 1%', color=INK, ha='right', va='bottom')
ax.set(xscale='log', yscale='log', xticks=ARCS, xticklabels=[f'{d}°' for d in ARCS],
       xlabel='arc', ylabel='error')
ax.minorticks_off()
ax.grid(True)
ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(0.5, 1.24), markerscale=2)
fig.tight_layout()
```

```{code-cell} ipython3
short = (degrees < 60) & np.isfinite(errors[0]) & (errors[0] < 0.1)
pd.Series({name: np.polyfit(np.log10(degrees[short]), np.log10(e[short]), 1)[0].round(1)
           for name, e in zip(('fit now', 'fit with QR', 'singular vector, no products',
                               'change from the last digit'), errors)},
          name='power of the arc, below 60°').to_frame().assign(**{
    'median error, below 60°': [f'{np.median(e[short]):.0e}' for e in errors]})
```

The QR fit has the same error as the fit without products. So the product does no measurable harm
here. Both are close to the change that the last digit of the points makes. A different
method cannot remove that error, because it is in the points. The fit now is worse, and the
difference increases on shorter arcs.

+++

(sec-ea-unique)=
## 4. Points that do not fix the conic

If $\sigma_2$ is 0, more than one conic goes through all the points. This occurs if
the points are on a line, or if there are fewer than five different points. `ransac` can
select such a sample. Then there is no best ellipse, but the fit now can return one.

The singular values show this case. The table has $\sigma_2$, in units of $\epsilon$:

```{code-cell} ipython3
def on_line(n=20):
    return rng.uniform(-50, 50, 2) + rng.uniform(-50, 50, (n, 1)) * rng.normal(size=2)


def repeated(n_different):
    return rng.uniform(0, 100, (n_different, 2))[np.arange(6) % n_different]


unique_sets = {'20 points on a line': on_line,
               '6 points, 3 different': lambda: repeated(3),
               '6 points, 4 different': lambda: repeated(4),
               '5 random points': lambda: rng.random((5, 2)),
               '60 points on a 1° arc': lambda: ellipse_points(random_ellipse(rng), arc(rng, 1)),
               '5 points on a 20° arc': lambda: ellipse_points(random_ellipse(rng), arc(rng, 20, 5)),
               '20 points on a 1000:1 ellipse': lambda: ellipse_points(
                   (0, 0, 1000, 1, 1), arc(rng, 360, 20))}


def sigma_2(points, dtype):
    points = points.astype(dtype)
    return np.linalg.svd(qr_blocks(*normalize(points)[0])[2], compute_uv=False)[1]


rows = {}
for name, make in unique_sets.items():
    sets = [make() for _ in range(N_EACH)]
    row = rows[name] = {}
    for dtype in (np.float64, np.float32):
        values = np.array([sigma_2(points, dtype) for points in sets]) / np.finfo(dtype).eps
        row[f'{dtype.__name__}: range of σ₂ / ε'] = f'{values.min():.0e} to {values.max():.0e}'
    row['fits now'] = sum(fit_now(points) is not None for points in sets)
    row['fits with QR'] = sum(fit_qr(points) is not None for points in sets)
pd.DataFrame(rows).T.rename_axis(f'data ({N_EACH} sets each)')
```

In `float64`, there is a large gap between the first three rows and the others. The limit
$10^{-12}$ is about 5000 $\epsilon$, inside the gap. In `float32`, the ranges overlap. So the
fit with QR changes the points to `float64` first.

+++

(sec-ea-symmetric)=
## 5. An alternative: two symmetric problems

The QR fit still uses `eig` for a matrix that is not symmetric. A symmetric problem has real
eigenvalues, and needs no product $R_\text{quad}^T R_\text{quad}$. There are two of
them:

- Put $v = X w$ with $X = R_\text{quad}^{-1}$. Then $X^T C X\, w = \lambda^{-1} w$.
- Put $v = X w$ with $X = C^{-1} R_\text{quad}^T$. Then $X^T C X\, w = \lambda w$.

In both, the ellipse has the largest eigenvalue, because $v^T C v = w^T X^T C X w$ is
positive for the ellipse only. The code uses the singular value decomposition
$R_\text{quad} = U \Sigma V^T$. Then $V \Sigma^{-1}$ and $C^{-1} V \Sigma$ can replace
the two matrices $X$, because $U$ only rotates $w$. The function keeps the ellipse with the
smaller sum of squares for $4ac - b^2 = 1$:

```{code-cell} ipython3
def two_forms(R_quad):
    """The two matrices X."""
    if len(R_quad) < 3:    # Five points give two rows. A row of zeros changes nothing.
        R_quad = np.vstack([R_quad, np.zeros((3 - len(R_quad), 3))])
    _, sigma, Vt = np.linalg.svd(R_quad)
    sigma = np.maximum(sigma, EPS)    # No division by zero.
    return Vt.T / sigma, np.linalg.inv(C) @ (Vt.T * sigma)


def from_form(X, eigh=np.linalg.eigh):
    """(a, b, c), with length 1, for the largest eigenvalue. `eigh` sorts them."""
    v = X @ eigh(X.T @ C @ X)[1][:, -1]
    return v / np.linalg.norm(v)


def sum_of_squares(R_quad, v):
    """The sum of squares, for the scale that gives 4ac - b^2 = 1."""
    constraint = v @ C @ v
    return np.sum((R_quad @ v)**2) / constraint if constraint > 0 else np.inf


def solve_symmetric(x, y):
    R_lin, R_mixed, R_quad = qr_blocks(x, y)
    v = min((from_form(X) for X in two_forms(R_quad)), key=lambda v: sum_of_squares(R_quad, v))
    return v, -np.linalg.solve(R_lin, R_mixed @ v)


def fit_symmetric(points):
    return fit_qr(points, solve_symmetric)
```

### One form is not enough

Each form can lose the ellipse:

- The first form has $1 / \lambda$. If five points are on a hyperbola, that hyperbola has
  $\lambda = 0$, so $1/\lambda$ is very large. Rounding errors of this size hide the
  eigenvalue of the ellipse.
- The second form has $\lambda$. If all the points are on an ellipse, its $\lambda$ is 0.
  Then $v = C^{-1} R_\text{quad}^T w$ has $v^T C v = \lambda\, w^T w = 0$, and the ellipse
  is lost.

Sometimes one form works when this argument says that it should not. This depends on
[LAPACK](https://en.wikipedia.org/wiki/LAPACK), the library that finds the eigenvalues.
LAPACK has different drivers, and each can read the upper or the lower triangle. SciPy lets
the user select the driver. The table counts the fits for which $v$ is wrong by more than
$10^{-6}$:

```{code-cell} ipython3
def five_points(kind):
    """Five random points; the conic through them is an ellipse or a hyperbola."""
    while True:
        points = rng.random((5, 2))
        x, y = points.T
        v = np.linalg.svd(np.stack([x**2, x * y, y**2, x, y, np.ones(5)], axis=1))[2][-1, :3]
        if (v @ C @ v > 0) == (kind == 'ellipse'):
            return points


def noisy_ellipse():
    points = ellipse_points(random_ellipse(rng), arc(rng, 360))
    return points + rng.normal(0, 0.1, points.shape)


form_sets = {'5 points on an ellipse': [five_points('ellipse') for _ in range(N_EACH)],
             '5 points on a hyperbola': [five_points('hyperbola') for _ in range(N_EACH)],
             '60 points, with noise': [noisy_ellipse() for _ in range(N_EACH)]}


def count_wrong(sets, driver, lower):
    def eigh(A):
        return scipy.linalg.eigh(A, driver=driver, lower=lower)

    wrong = np.zeros(3, dtype=int)
    for points in sets:
        (x, y), *_ = normalize(points)
        R_quad, reference = qr_blocks(x, y)[2], solve_qr(x, y)[0]
        vs = [from_form(X, eigh) for X in two_forms(R_quad)]
        vs.append(min(vs, key=lambda v: sum_of_squares(R_quad, v)))
        wrong += [min(np.linalg.norm(v - reference), np.linalg.norm(v + reference)) > 1e-6
                  for v in vs]
    return wrong


rows = {}
for driver in ('ev', 'evd', 'evr', 'evx'):
    for lower in (True, False):
        for name, sets in form_sets.items():
            for form, wrong in zip(('first', 'second', 'both'), count_wrong(sets, driver, lower)):
                rows.setdefault((name, form), {})[driver, 'lower' if lower else 'upper'] = wrong
pd.DataFrame(rows).T.rename_axis([f'data ({N_EACH} sets each)', 'form'])
```

The two forms together are right for each driver. Neither form is right for all of them. The
reference is the QR fit.

+++

### Accuracy

```{code-cell} ipython3
FITS = {'now': fit_now, 'QR': fit_qr, 'two symmetric problems': fit_symmetric}


def arc_maker(degrees, n):
    def make():
        true = random_ellipse(rng)
        return true, ellipse_points(true, arc(rng, degrees, n))
    return make


def long_ellipse():
    true = np.array([0, 0, 1000, 1, rng.uniform(0, np.pi)])
    return true, ellipse_points(true, arc(rng, 360, 20))


accuracy_sets = {'60 points, 360°': arc_maker(360, 60), '60 points, 10°': arc_maker(10, 60),
                 '60 points, 2°': arc_maker(2, 60), '5 points, 360°': arc_maker(360, 5),
                 '5 points, 10°': arc_maker(10, 5), '20 points, 1000:1 ellipse': long_ellipse}
rows = {}
for name, make in accuracy_sets.items():
    sets = [make() for _ in range(N_EACH)]
    rows[name] = {f'{label}: {quantity}': f'{function(e):.0e}'
                  for label, fit in FITS.items()
                  for e in [np.sort([error(fit(points), true) for true, points in sets])]
                  for quantity, function in [('median', np.median), ('95%', lambda e: e[int(0.95 * len(e))])]}
pd.DataFrame(rows).T
```

On arcs, the two QR methods have almost the same accuracy. The symmetric problems are better
for very long ellipses.

+++

(sec-ea-parabola)=
### Points on a parabola

Points on a parabola have no best ellipse. The exact value of $4ac - b^2$ is 0, and the
class rejects a conic below $10^{-6}$. [](#sec-em-limit) explains this limit. It also shows
that about a third of the fits to five points on a parabola are above the limit, because of
rounding. Here the two methods with QR are different:

```{code-cell} ipython3
def on_parabola(n):
    """Points on a parabola that is turned by a random angle."""
    x = rng.uniform(-1, 1, n)
    return np.stack([x, x**2], axis=1) @ np.linalg.qr(rng.normal(size=(2, 2)))[0]


N_PARABOLA = 1500
parabolas = {n: [on_parabola(n) for _ in range(N_PARABOLA)] for n in (5, 20)}
SOLVERS = {'now': solve_now, 'QR': solve_qr, 'two symmetric problems': solve_symmetric}


def constraint_values(solve, sets):
    vs = [solve(*normalize(points)[0])[0] for points in sets]
    return np.array([v @ C @ v for v in vs])


values = {(n, name): constraint_values(solve, sets) for n, sets in parabolas.items()
          for name, solve in SOLVERS.items()}

fig, axes = plt.subplots(3, 2, figsize=(9.6, 5.4), sharex=True)
bins = np.logspace(-18, 1, 58)
for column, n in enumerate(parabolas):
    for row, name in enumerate(SOLVERS):
        ax, v = axes[row, column], values[n, name]
        ax.hist(v[v > 0], bins=bins, color=C_NOW if name == 'now' else C_NEW)
        ax.axvline(LIMIT, color=INK, lw=1.2, ls='--')
        ax.set_xscale('log')
        ax.set_title(f'{n} points, {name}', fontsize=10, loc='left')
        ax.text(0.99, 0.95, f'above the limit:\n{100 * np.mean(v >= LIMIT):.1f}%', color=INK,
                ha='right', va='top', transform=ax.transAxes, fontsize=9)
    axes[-1, column].set_xlabel('$4ac - b^2$ (values above 0)')
for ax in axes[:, 0]:
    ax.set_ylabel(f'of {N_PARABOLA}')
fig.tight_layout()
```

The dashed line is the limit. At a parabola, two eigenvalues are both 0. `eig` then has an
error near the square root of $\epsilon$, about $10^{-8}$. The symmetric problems do not
have this error. For them the limit could be much smaller, and the fit would accept longer
ellipses. But the rounding of the points can be larger than the rounding in the fit. These
are the same parabolas, stored as `float32`:

```{code-cell} ipython3
as_float32 = {n: constraint_values(solve_symmetric, [p.astype(np.float32).astype(float) for p in sets])
              for n, sets in parabolas.items()}
pd.DataFrame({f'{n} points': {f'{limit:g}': f'{100 * np.mean(v >= limit):.1f}%'
                              for limit in (1e-10, 1e-8, LIMIT)}
              for n, v in as_float32.items()}).rename_axis('% above the limit')
```

### Which method to use

The QR fit has the accuracy on short arcs, and it changes one step of the code. The
symmetric problems also reject the parabolas, but they need two eigenvalue problems, a
choice between two results, and an explanation of both. The QR fit is the simpler change.

+++

(sec-ea-when)=
## 6. When it matters

+++

### Noise

Noise in the points also changes the ellipse. If that change is larger than the rounding
error of the fit, a better fit does not help. The table has the median error for
`float64` points:

```{code-cell} ipython3
rows = {}
for noise in (0, 1e-10, 1e-6, 1e-2):
    row = rows[f'{noise:g}'] = {}
    for degrees in (360, 30, 10, 2):
        medians = np.median(arc_errors(degrees, noise=noise), axis=0)
        row |= {(f'{degrees}°', name): f'{m:.0e}' for name, m in zip(('now', 'QR'), medians)}
pd.DataFrame(rows).T.rename_axis('noise, SD (pixels)')
```

With noise of $10^{-6}$ pixels or more, the two fits have the same error. So the better fit
does not help for points that come from the pixels of an image. It helps for exact or almost
exact points, such as synthetic data.

+++

### `float32` points

For `float32` points there is a simpler change: convert them to `float64`, and do not change
the method.

```{code-cell} ipython3
def fit_now_float64(points):
    return fit_now(np.asarray(points).astype(float))


rows = {}
for noise in (0, 0.01):
    for degrees in (360, 90, 60, 30, 20):
        e = arc_errors(degrees, np.float32, noise, (fit_now, fit_now_float64, fit_qr))
        rows[noise, f'{degrees}°'] = {
            name: f'{np.median(column):.0e}' for name, column in
            zip(('now', 'now, in float64', 'QR, in float64'), e.T)}
pd.DataFrame(rows).T.rename_axis(['noise, SD', 'arc'])
```

The conversion gives all of the improvement here. The rounding of the points to `float32` is
then the largest error, and QR cannot remove it. So the reason for QR is `float64` points
on short arcs.

+++

(sec-ea-cost)=
## 7. Cost

```{code-cell} ipython3
def milliseconds(fit, points, repeats):
    times = []
    for _ in range(5):
        start = time.perf_counter()
        for _ in range(repeats):
            fit(points)
        times.append((time.perf_counter() - start) / repeats)
    return 1000 * min(times)


rows = {}
for n in (5, 100, 1000, 10_000, 100_000):
    points = ellipse_points(random_ellipse(rng), arc(rng, 360, n)) + rng.normal(0, 0.1, (n, 2))
    repeats = 100 if n < 10_000 else 5
    rows[f'{n:,}'] = {'now (ms)': milliseconds(fit_now, points, repeats),
                      'QR (ms)': milliseconds(fit_qr, points, repeats)}
pd.DataFrame(rows).T.rename_axis('points').round(3)
```

`fit_qr` calculates the QR factorization twice, for clarity. The code for the class needs it
once.

+++

(sec-ea-changes)=
## 8. What changes

Compare the two fits on other data. "Same" is a difference below 1 part in $10^6$:

```{code-cell} ipython3
change_sets = {
    'full ellipse, noise SD 0.1': noisy_ellipse,
    'full ellipse, rounded to pixels': lambda: np.rint(ellipse_points(random_ellipse(rng), arc(rng, 360))),
    '20 random points': lambda: rng.random((20, 2)),
    '5 random points': lambda: rng.random((5, 2)),
    '5 points on a 10 by 10 grid': lambda: rng.integers(0, 10, (5, 2)).astype(float),
    '5 points on a parabola': lambda: on_parabola(5),
    '6 points, 4 different': lambda: repeated(4)}


def compare(points):
    now, qr = fit_now(points), fit_qr(points)
    if now is None or qr is None:
        return ('both fail' if now is None and qr is None else
                'only QR fails' if qr is None else 'only now fails')
    return 'same' if error(qr, now) < 1e-6 else 'different'


N_CHANGE = 1000
counts = {name: pd.Series([compare(make()) for _ in range(N_CHANGE)]).value_counts()
          for name, make in change_sets.items()}
pd.DataFrame(counts).T.reindex(
    columns=['same', 'different', 'both fail', 'only QR fails', 'only now fails']
).fillna(0).astype(int).rename_axis(f'data ({N_CHANGE} sets each)')
```

The last two rows have no best ellipse, so a failed fit is the correct result. The grid also
has fits that only QR rejects. This cell finds the reason for 50 of them:

```{code-cell} ipython3
rejected = []
while len(rejected) < 50:
    points = change_sets['5 points on a 10 by 10 grid']()
    if compare(points) == 'only QR fails':
        x, y = normalize(points)[0]
        R_quad = qr_blocks(x, y)[2]
        v = np.linalg.svd(R_quad)[2][-1]
        rejected.append('more than one conic' if not one_conic(R_quad, 5) else
                        'a parabola' if abs(v @ C @ v) < LIMIT else 'other')
pd.Series(rejected).value_counts().rename('samples that only QR rejects').to_frame()
```

## 9. Summary

| | Now | With QR |
| --- | --- | --- |
| `float64` points on a short arc | can be wrong from about 2° | accurate at 1° |
| `float32` points on a 30° arc | error of about 10% | error of about 0.01% |
| Points on a line, or repeated | can give an ellipse | fail |
| Five points on a parabola | about 1 in 3 gives an ellipse | fewer than 1 in 10 |
| Points with noise of $10^{-6}$ pixels or more | | no difference |

The change has three parts:

1. Convert the points to `float64`.
2. Use QR to remove the linear columns.
3. Fail if more than one conic goes through all the points.

+++

### Limits

- The improvement is for exact or almost exact points. It does not help for measured points.
- All results are from one computer. The counts in section 5 depend on the LAPACK library.
- The data are synthetic.
- The limits $10^{-6}$ and $10^{-12}$ come from tests. They are not derived values.
- The functions here are copies of the calculation in the class, not the class itself.
