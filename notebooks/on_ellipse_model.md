---
title: 'Two Bugs in EllipseModel'
date: '2026-12-31'
bibliography:
  - ../library.bib
kernelspec:
  display_name: Python 3 (ipykernel)
  language: python
  name: python3
---

:::{related}
https://github.com/scikit-image/scikit-image/issues/7013 | Reports the complex eigenvalues; [](#sec-em-eig) gives the cause and a way to reproduce it
https://github.com/scikit-image/scikit-image/pull/8054 | Adds the present check for real eigenvalues, and the error message
https://github.com/numpy/numpy/issues/29000#issuecomment-3414690376 | Says that rounding gives complex eigenvalues here, and suggests `solve` in place of `inv`; tested in [](#sec-em-alternatives)
https://github.com/scikit-image/scikit-image/issues/2646 | A different angle problem: the direction of `theta`, not its value at 45°
:::

:::{changelog}
2027-01-01 | claude-code:claude-opus-5-6 | Correct the cause of the `float32` errors in §7
2026-12-31 | claude-code:claude-opus-5-6 | Create workbook
:::

`skimage.measure.EllipseModel.from_estimate` fits an ellipse to points. It has two
bugs:

1. For some ellipses at exactly 45° or 135°, the angle is wrong by 90°.
2. For some good data, it raises a `ValueError` about real eigenvalues
   (issue 7013).

Points here are $(x, y)$, as in the documentation of the class. The angle $\theta$
goes from $x$ toward $y$. All plots have $y$ up.

+++

## Setup

```{code-cell} ipython3
import time
import warnings

import numpy as np
import pandas as pd
import scipy.linalg
import sympy as sp
import matplotlib.pyplot as plt

import skimage as ski
from skimage.measure import EllipseModel, ransac
```

```{code-cell} ipython3
# The first bug also gives a divide-by-zero warning. Hide it in the long loops.
warnings.filterwarnings('ignore', category=RuntimeWarning)

# Two categorical colours. The pair passes the dataviz palette validator (light).
C_NOW, C_NEW = '#eb6834', '#2a78d6'
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#dedcd5'
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
                     'xtick.color': MUTED, 'ytick.color': MUTED,
                     'grid.color': GRID, 'axes.axisbelow': True})

pd.DataFrame({'version': {'scikit-image': ski.__version__, 'numpy': np.__version__}})
```

## Helpers

```{code-cell} ipython3
def even(n):
    """`n` evenly spaced values of the parameter t, in radians."""
    return np.linspace(0, 2 * np.pi, n, endpoint=False)


def ellipse_points(center, axes, degrees, t):
    """Points (x, y) on an ellipse, at parameter values `t`."""
    (p, q), theta = axes, np.deg2rad(degrees)
    x = p * np.cos(theta) * np.cos(t) - q * np.sin(theta) * np.sin(t)
    y = p * np.sin(theta) * np.cos(t) + q * np.cos(theta) * np.sin(t)
    return np.c_[x, y] + center


def angle_error(degrees, true_degrees):
    """Size of the difference between two axis angles, from 0 to 90 degrees."""
    return abs((degrees - true_degrees + 90) % 180 - 90)


def try_fit(model_class, points):
    """Return ('ok', model), ('failed', None) or ('raised', None)."""
    try:
        model = model_class.from_estimate(points)
    except ValueError:
        return 'raised', None
    return ('ok', model) if model else ('failed', None)
```

(sec-em-method)=
## 1. How the fit works

The class uses the method of Halíř and Flusser [@halir1998numerically_stable]. That method is
a more stable form of the direct fit of Fitzgibbon and others
[@fitzgibbon1999direct_least]. There are two steps.

+++

### Step 1: find a conic

A [conic](https://en.wikipedia.org/wiki/Conic_section) is the set of points where

$$a x^2 + b\,xy + c y^2 + d x + f y + g = 0 .$$

The conic is an ellipse if $4ac - b^2 > 0$. The fit finds the coefficients that make
the sum of the squares of the left side as small as possible, with $4ac - b^2 = 1$.

Three of the six unknowns can be removed. For given $a, b, c$, the best $d, f, g$ come
from linear least squares. What is left is a problem in $v = (a, b, c)$:

$$M v = \lambda v, \qquad M = C^{-1} S, \qquad
C = \begin{pmatrix} 0 & 0 & 2 \\ 0 & -1 & 0 \\ 2 & 0 & 0 \end{pmatrix} .$$

$S$ is a symmetric 3 by 3 matrix, made from the points. $C$ holds the condition:
$v^T C v = 4ac - b^2$. So $v$ is an
[eigenvector](https://en.wikipedia.org/wiki/Eigenvalues_and_eigenvectors) of $M$, and
$\lambda$ is its eigenvalue.

There are three eigenvectors. The code keeps the one with $4ac - b^2 > 0$. Its
eigenvalue is the smallest possible sum of squares. If all the points are exactly on an
ellipse, this is zero.

Fitzgibbon and others prove that there is one such eigenvector, if $S$ is
[positive definite](https://en.wikipedia.org/wiki/Definite_matrix) (their Theorem 1).
Their proof changes the problem to one with a *symmetric* matrix,
$S^{-1/2}\, C\, S^{-1/2}$. A symmetric matrix has real eigenvalues only. So in exact
arithmetic, complex eigenvalues cannot occur for a positive definite $S$. Two parts of
this argument are important in section 3: "exact arithmetic" and "positive definite".

+++

### Step 2: convert the conic to an ellipse

The code calculates the centre, the semi-axes and the angle from the coefficients. The
two papers stop at the coefficients. The formulas for this step come from
[MathWorld](https://mathworld.wolfram.com/Ellipse.html), according to a comment in the
code.

The first bug is in step 2, and the second is in step 1. This function does step 1 up
to the matrix $M$, as the class does it:

```{code-cell} ipython3
C = np.array([[0.0, 0.0, 2.0], [0.0, -1.0, 0.0], [2.0, 0.0, 0.0]])


def reduced_matrix(points, use_solve=False):
    """The matrix M, with what is needed to complete the fit."""
    points = np.asarray(points)
    points = points.astype(np.promote_types(points.dtype, np.float32))
    origin = points.mean(axis=0)
    points = points - origin
    scale = points.std()
    x, y = (points / scale).T
    D1 = np.vstack([x**2, x * y, y**2]).T
    D2 = np.vstack([x, y, np.ones_like(x)]).T
    S1, S2, S3 = D1.T @ D1, D1.T @ D2, D2.T @ D2
    if use_solve:
        M = np.linalg.solve(C, S1 - S2 @ np.linalg.solve(S3, S2.T))
    else:
        M = np.linalg.inv(C) @ (S1 - S2 @ np.linalg.inv(S3) @ S2.T)
    return M, S2, S3, origin, scale
```

(sec-em-angle)=
## 2. The angle is wrong when $a = c$

+++

### An example

These are pixels of an ellipse on the diagonal of an image. The cell takes the first
ellipse in a small set for which the angle is wrong.

```{code-cell} ipython3
def diagonal_pixels(p, q, degrees=45):
    """Whole-number pixels of an ellipse on a diagonal, symmetric about it."""
    points = np.rint(ellipse_points((0, 0), (p, q), 45, even(80)))
    points = np.unique(np.r_[points, points[:, ::-1]], axis=0)
    return points if degrees == 45 else points * [1, -1]


def first_wrong_angle():
    for p in range(12, 60):
        for q in range(4, 10):
            points = diagonal_pixels(p, q)
            status, model = try_fit(EllipseModel, points)
            if model and angle_error(np.rad2deg(model.theta), 45) > 1:
                return (p, q), points, model


axes_45, points_45, model_45 = first_wrong_angle()
pd.Series({'true semi-axes': axes_45, 'fitted semi-axes': model_45.axis_lengths.round(2),
           'true angle': 45, 'fitted angle': np.rad2deg(model_45.theta).round(2),
           'mean residual (pixels)': model_45.residuals(points_45).mean().round(2)}
          ).to_frame('value')
```

The semi-axes are right and the angle is wrong by 90°. The same ellipse, with the
angle corrected, fits the points:

```{code-cell} ipython3
corrected_45 = EllipseModel(model_45.center, model_45.axis_lengths,
                            model_45.theta - np.pi / 2)
fig, ax = plt.subplots(figsize=(5.2, 4.6))
ax.plot(*points_45.T, 'o', color=MUTED, ms=5, mec='white', mew=0.6, label='points')
for model, colour, label in [(model_45, C_NOW, 'fit now'),
                             (corrected_45, C_NEW, 'fit with the angle corrected')]:
    ax.plot(*model.predict_xy(np.linspace(0, 2 * np.pi, 300)).T, color=colour, lw=2,
            label=label)
ax.set(aspect='equal', xlabel='$x$', ylabel='$y$')
ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(0.5, 1.2), ncols=2)
fig.tight_layout()
```

### The cause

The code calculates the angle like this. Here `b` is already divided by 2:

```python
phi = 0.5 * np.arctan((2.0 * b) / (a - c))
if a > c:
    phi += 0.5 * np.pi
```

For an ellipse with semi-axes $p > q$ at angle $\theta$, the halved $b$ and the other
coefficients obey

$$c - a = h \cos 2\theta, \qquad -2b = h \sin 2\theta, \qquad
h = \frac{1}{q^2} - \frac{1}{p^2} > 0 .$$

Check it with SymPy:

```{code-cell} ipython3
p, q = sp.symbols('p q', positive=True)
x, y, theta = sp.symbols('x y theta', real=True)
u = x * sp.cos(theta) + y * sp.sin(theta)     # Along the major axis.
w = -x * sp.sin(theta) + y * sp.cos(theta)    # Across it.
conic = sp.Poly(sp.expand((u / p)**2 + (w / q)**2), x, y)
a, b, c = conic.coeff_monomial(x**2), conic.coeff_monomial(x * y) / 2, conic.coeff_monomial(y**2)
h = 1 / q**2 - 1 / p**2
(sp.simplify(c - a - h * sp.cos(2 * theta)), sp.simplify(-2 * b - h * sp.sin(2 * theta)))
```

Both differences are zero. So the point $(c - a, -2b)$ is on a circle, and its
direction from the origin is $2\theta$.

[`arctan`](https://numpy.org/doc/stable/reference/generated/numpy.arctan.html) sees
only the ratio, so it cannot tell a direction from the opposite direction. The `if`
corrects the half of the circle where $a > c$. It does not correct the case $a = c$.
There the division gives $2b / 0 = \pm\infty$, with the sign of $b$. The correct sign
is the opposite one, because $-2b = h \sin 2\theta$. An error of 180° in $2\theta$ is
an error of 90° in $\theta$.

Apply the two formulas to exact coefficients for each whole number of degrees:

```{code-cell} ipython3
def angle_now(a, b, c):
    phi = 0.5 * np.arctan(np.divide(2.0 * b, a - c))
    return phi + (0.5 * np.pi if a > c else 0)


def angle_fixed(a, b, c):
    return 0.5 * np.arctan2(-2.0 * b, c - a)


def coefficients(degrees):
    """(a, b, c) for semi-axes 2 and 1, with a == c exactly at 45 and 135 degrees."""
    h, middle = 1 - 1 / 4, (1 + 1 / 4) / 2
    cos2 = 0.0 if degrees % 90 == 45 else np.cos(np.deg2rad(2 * degrees))
    sin2 = np.sin(np.deg2rad(2 * degrees))
    return middle - h * cos2 / 2, -h * sin2 / 2, middle + h * cos2 / 2


degrees = np.arange(180)
now = np.array([np.rad2deg(angle_now(*coefficients(d))) % 180 for d in degrees])
fixed = np.array([np.rad2deg(angle_fixed(*coefficients(d))) % 180 for d in degrees])
wrong = angle_error(now, degrees) > 1e-6
print('wrong now:', degrees[wrong], ' wrong with arctan2:',
      degrees[angle_error(fixed, degrees) > 1e-6])
```

```{code-cell} ipython3
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.5))

plane = np.array([(c - a, -2 * b) for a, b, c in map(coefficients, degrees)])
ax.axhline(0, color=GRID, lw=1)
ax.axvline(0, color=GRID, lw=1)
ax.plot(*plane[~wrong].T, '.', color=MUTED, ms=5)
ax.plot(*plane[wrong].T, 'o', color=C_NOW, ms=10)
ax.text(0.80, 0.05, '$a < c$:\narctan is\nright', color=INK, ha='left')
ax.text(-0.80, 0.05, '$a > c$:\nthe code\nadds 90°', color=INK, ha='right')
for d in degrees[wrong]:
    px, py = plane[d]
    ax.annotate(f'$a = c$, {d}°: wrong', (px, py), (0, 12 * np.sign(py)),
                textcoords='offset points', ha='center', va='center' , color=INK)
example = 20
ax.annotate('', plane[example], (0, 0), arrowprops={'arrowstyle': '->', 'color': INK})
ax.text(*(plane[example] * 0.45 + [0.05, -0.08]), r'$2\theta$', color=INK)
ax.set(aspect='equal', xlim=(-1.25, 1.25), ylim=(-1.0, 1.0),
       xlabel='$c - a$', ylabel='$-2b$', title='Direction of $(c - a, -2b)$')

ax2.plot(degrees[~wrong], now[~wrong], '.', color=MUTED, ms=5, label='both formulas')
ax2.plot(degrees[wrong], now[wrong], 'o', color=C_NOW, ms=9, label='code now')
ax2.plot(degrees[wrong], fixed[wrong], 'o', color=C_NEW, ms=9, label='arctan2')
ax2.set(xlabel='true angle (degrees)', ylabel='calculated angle (degrees)',
        xticks=range(0, 181, 45), yticks=range(0, 181, 45), title='Calculated angle')
ax2.grid(True)
ax2.legend(frameon=False)
fig.tight_layout()
```

The formula is wrong at two isolated angles only. The values on each side of them are
right, so a test at other angles does not find the bug.

The fix is one line that uses both signs. See
[`arctan2`](https://numpy.org/doc/stable/reference/generated/numpy.arctan2.html):

```python
phi = 0.5 * np.arctan2(-2.0 * b, c - a)
```

The eigenvector can also have the opposite sign, $-(a, b, c)$. Then, for
$a \ne c$, both formulas change by 90°. The code already corrects this: it finds `width < height`, exchanges
the two, and adds 90°.

+++

(sec-em-eig)=
## 3. The eigenvalues are complex

+++

### An example

The points are evenly spaced on an exact ellipse. The cell takes the first ellipse for
which the fit raises an error. Rounding decides which one this is, so it can be
different on another computer.

```{code-cell} ipython3
def first_error(axes=(60, 30), center=(100, 100)):
    for n in range(8, 101):
        for degrees in range(180):
            points = ellipse_points(center, axes, degrees, even(n))
            if try_fit(EllipseModel, points)[0] == 'raised':
                return n, degrees, points


n_bad, degrees_bad, points_bad = first_error()
print(f'{n_bad} points, {degrees_bad} degrees')
try:
    EllipseModel.from_estimate(points_bad)
except ValueError as error:
    print('ValueError:', str(error).split('. ')[0])
```

```{code-cell} ipython3
def eigen_table(points):
    """Eigenvalues of M, with 4ac - b^2 for each real eigenvector."""
    values, vectors = np.linalg.eig(reduced_matrix(points)[0])
    rows = []
    for value, (a, b, c) in zip(values, vectors.T):
        real = np.isreal(value)
        rows.append({'real part': np.real(value), 'imaginary part': np.imag(value),
                     '4ac - b²': np.real(4 * a * c - b * b) if real else np.nan})
    return pd.DataFrame(rows)


eigen_table(points_bad).style.format('{:.3g}', na_rep='–')
```

Halíř and Flusser say that $M$ "has three real eigenvalues". This is true in exact
arithmetic. They warn that the older method can give "infinite or complex numbers",
because its matrices are singular or almost singular. Their method uses smaller, regular
matrices. The example shows that it can also give complex numbers. Here, two eigenvalues are a
[complex conjugate](https://en.wikipedia.org/wiki/Complex_conjugate) pair, with a very
small imaginary part. The third is real, and it is the one for the ellipse:
$4ac - b^2 > 0$. The error stops a fit that already has its answer.

+++

(sec-em-equal)=
### The cause: two equal eigenvalues

Rounding makes a real eigenvalue complex only if another eigenvalue is almost equal to
it. For a real matrix, complex eigenvalues come in conjugate pairs. To become a pair,
two real eigenvalues must first meet. This 2 by 2 matrix shows it, with
$\epsilon$ for the rounding error:

$$\begin{pmatrix} \lambda & \epsilon \\ -\epsilon & \lambda \end{pmatrix}
\quad\text{has the eigenvalues}\quad \lambda \pm i\epsilon .$$

For evenly spaced points, the two other eigenvalues are *exactly* equal. Start with
$n$ points on a unit circle, $x = \cos t$ and $y = \sin t$. Then

$$x^2 = \tfrac12 + \tfrac12\cos 2t, \qquad xy = \tfrac12 \sin 2t, \qquad
y^2 = \tfrac12 - \tfrac12\cos 2t .$$

Step 1 removes the parts that $x$, $y$ and 1 can explain. That removes the
$\tfrac12$. For $n \ge 5$ evenly spaced points, $\cos 2t$ and $\sin 2t$ are
orthogonal to each other and to $\cos t$, $\sin t$ and 1. The sum of the squares is
$n/2$ for each. So $S$ is simple, and SymPy gives the eigenvalues:

```{code-cell} ipython3
n = sp.symbols('n', positive=True)
# Columns: x^2, xy, y^2. Rows: the amounts of cos(2t) and sin(2t).
amounts = sp.Matrix([[1, 0, -1], [0, 1, 0]]) / 2
S_circle = n / 2 * amounts.T * amounts
M_circle = sp.Matrix(C.astype(int)).inv() * S_circle
M_circle.eigenvals()
```

The eigenvalue $-n/8$ occurs twice. The eigenvalue 0 is the one for the circle.

```{code-cell} ipython3
# The same matrix, from points. The scale is 1/sqrt(2), so M is 2**2 times larger.
{k: float(np.abs(4 * np.array(M_circle.subs(n, k)).astype(float)
           - reduced_matrix(ellipse_points((0, 0), (1, 1), 0, even(k)))[0]).max().round(12))
 for k in (4, 5, 6, 7, 50)}
```

The formula agrees for $n \ge 5$. It does not agree for $n = 4$, as expected.

Any ellipse is a circle after a stretch and a rotation. Both papers say that the fit is
invariant to such a change: the best ellipse moves with the points. The eigenvalues have
a similar property, which this section shows. The same change moves evenly
spaced points on the circle to points with evenly spaced $t$ on the ellipse:

```{code-cell} ipython3
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.9))
t = even(16)
for ax, shape, angle, title in [(axes[0], (1, 1), 0, 'Circle, evenly spaced points'),
                                (axes[1], (2, 0.8), 30, 'The same points, stretched and rotated')]:
    points = ellipse_points((0, 0), shape, angle, t)
    ax.plot(*ellipse_points((0, 0), shape, angle, np.linspace(0, 2 * np.pi, 300)).T,
            color=GRID, lw=2)
    for point in points:
        ax.plot([0, point[0]], [0, point[1]], color=GRID, lw=0.8)
    ax.plot(*points.T, 'o', color=C_NEW, ms=7, mec='white')
    ax.set(aspect='equal', title=title, xlabel='$x$', ylabel='$y$')
fig.tight_layout()
```

Let $A$ be the 2 by 2 matrix of this change. The conic coefficients of the circle and
the ellipse are related by a 3 by 3 matrix $T$. The matrix $S$ becomes $T^T S\, T$. The
quantity $4ac - b^2$ is multiplied by a constant, so $T^T C\, T = k C$. Then

$$C^{-1} T^T S\, T = k\, T^{-1} (C^{-1} S)\, T .$$

The right side has the eigenvalues of $C^{-1} S$, multiplied by $k$. Equal eigenvalues
stay equal. SymPy confirms the relation for $C$, with $k = \det(A)^2$:

```{code-cell} ipython3
A = sp.Matrix(2, 2, sp.symbols('A:2:2'))
ca, cb, cc = sp.symbols('ca cb cc')
new_x, new_y = A * sp.Matrix([x, y])
moved = sp.Poly(sp.expand(ca * new_x**2 + cb * new_x * new_y + cc * new_y**2), x, y)
T = sp.Matrix([moved.coeff_monomial(m) for m in (x**2, x * y, y**2)]).jacobian([ca, cb, cc])
C_exact = sp.Matrix(C.astype(int))
sp.simplify(T.T * C_exact * T - A.det()**2 * C_exact)
```

After the scaling that the class applies, the double eigenvalue for semi-axes $p$ and
$q$ is

$$\lambda = -\frac{n}{8}\left(\frac{4pq}{p^2 + q^2}\right)^2 .$$

Compare the calculated pair with this value, for many ellipses:

```{code-cell} ipython3
rng = np.random.default_rng(0)
offsets, is_complex = [], []
for _ in range(4000):
    n_points = rng.integers(8, 101)
    q_, p_ = np.sort(rng.uniform(5, 100, 2))
    points = ellipse_points(rng.uniform(0, 200, 2), (p_, q_), rng.integers(180), even(n_points))
    values = np.linalg.eigvals(reduced_matrix(points)[0])
    pair = values[np.argsort(np.abs(values))[1:]]
    expected = -n_points / 8 * (4 * p_ * q_ / (p_**2 + q_**2))**2
    offsets.append((pair - expected) / abs(expected))
    is_complex.append(np.iscomplexobj(pair) and np.any(pair.imag != 0))
offsets, is_complex = np.array(offsets), np.array(is_complex)
print(f'complex pairs: {is_complex.sum()} of {len(is_complex)};',
      f'largest relative error: {np.abs(offsets).max():.1e}')
```

```{code-cell} ipython3
eps = np.finfo(float).eps
fig, ax = plt.subplots(figsize=(6.6, 4.2))
for keep, colour, label in [(~is_complex, C_NEW, 'both real: the fit works'),
                            (is_complex, C_NOW, 'complex pair: the fit raises an error')]:
    z = offsets[keep].ravel() / eps
    ax.plot(z.real, z.imag, 'o', color=colour, ms=4, mec='white', mew=0.3, label=label)
limit = np.percentile(np.abs(offsets.real), 99) / eps
ax.set(xlim=(-limit, limit), xlabel='relative error, real part (units of machine epsilon)',
       ylabel='imaginary part (same units)')
ax.grid(True)
ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(0.5, 1.2))
fig.tight_layout()
```

Each ellipse gives two points. In exact arithmetic, all of them are at the origin.
Rounding moves them a small distance. Most pairs separate along the real axis. Some
separate in the imaginary direction, and the class raises an error for these.

+++

(sec-em-noise)=
### Noise hides the bug

Noise makes the two eigenvalues different. If the difference is larger than the
rounding error, they cannot meet. The table adds normal noise to evenly spaced points on ellipses with semi-axes 60 and 30.
"Gap" is the difference between the two eigenvalues, divided by the size of the larger.

```{code-cell} ipython3
rng = np.random.default_rng(1)
rows = []
for sigma in (0, 1e-13, 1e-12, 1e-9, 1e-6, 1e-3, 1):
    gaps, raised = [], 0
    for _ in range(1500):
        points = ellipse_points((100, 100), (60, 30), rng.integers(180), even(rng.integers(8, 101)))
        points = points + rng.normal(0, sigma, points.shape)
        values = np.linalg.eigvals(reduced_matrix(points)[0])
        one, two = values[np.argsort(np.abs(values))[1:]]
        gaps.append(abs(one - two) / max(abs(one), abs(two)))
        raised += np.iscomplexobj(values) and np.any(values.imag != 0)
    rows.append({'noise, SD (pixels)': f'{sigma:g}', 'median gap': f'{np.median(gaps):.1e}',
                 'complex pairs, of 1500': raised})
pd.DataFrame(rows).set_index('noise, SD (pixels)')
```

So clean synthetic data shows the error, and measured points usually do not.

+++

(sec-em-parabola)=
### A second cause: five points near a parabola

`ransac` fits a model to small random samples. For an ellipse, the usual sample is five
points. Five points usually have one conic $v$ that goes through all of them. Then
$S v = 0$, and $v$ has the eigenvalue 0. So $S$ is not positive definite, and the proof
of Fitzgibbon and others does not apply.

If that conic is almost a parabola, a second eigenvalue is also almost 0. At the
parabola itself, $4ac - b^2 = v^T C v = 0$. That is the condition for a double
eigenvalue at 0. If a vector $w$ obeys $M w = v$, then $S w = C v$. Multiply by $v^T$:
$v^T C v = v^T S w = (S v)^T w = 0$.

In this table, four points are on the parabola $y = x^2$. The fifth is a distance $s$
above it. The last two columns are for the eigenvector that the code selects, scaled to
$4ac - b^2 = 1$. The sum of squares is $v^T S v$:

```{code-cell} ipython3
def near_parabola(s):
    x = np.array([-2, -1, 1, 3, 0.5])
    return np.c_[x, x**2 + [0, 0, 0, 0, s]]


def discriminant(points):
    """4ac - b^2 for the conic through five points; a, b, c has length 1."""
    x, y = ((points - points.mean(axis=0)) / points.std()).T
    v = np.linalg.svd(np.c_[x**2, x * y, y**2, x, y, np.ones(5)])[2][-1, :3]
    a, b, c = v / np.linalg.norm(v)
    return 4 * a * c - b * b


rows = []
for s in (-0.1, -1e-2, -1e-4, 0, 1e-4, 1e-2, 0.1):
    M = reduced_matrix(near_parabola(s))[0]
    values, vectors = np.linalg.eig(M)
    v = vectors[:, np.isreal(values)].real
    v = v[:, 4 * v[0] * v[2] - v[1]**2 > 0]
    v = v / np.sqrt(4 * v[0] * v[2] - v[1]**2)
    near_zero = values[np.argsort(np.abs(values))[:2]]
    rows.append({'s': f'{s:g}', '4ac - b²': f'{discriminant(near_parabola(s)):.1e}',
                 'two smallest eigenvalues': ', '.join(
                     f'{e:.1e}' if e.imag else f'{e.real:.1e}' for e in near_zero),
                 'sum of squares': f'{abs(v[:, 0] @ C @ M @ v[:, 0]):.0e}' if v.size else 'no ellipse',
                 'length of (a, b, c)': f'{np.linalg.norm(v):.0f}' if v.size else 'no ellipse'})
pd.DataFrame(rows).set_index('s')
```

One of the two is always 0, to rounding. The other goes to 0 with $s$. At $s = 0$ they
meet.

This case is different from the first one. Here the complex pair contains the conic
through the points, and that conic is almost a parabola.

For points exactly on a parabola, there is no best ellipse. The sum of squares becomes
smaller and smaller for ellipses near the parabola, and the coefficients become larger
and larger. The value 0 needs the parabola itself, and a parabola cannot have
$4ac - b^2 = 1$. So a failed fit is the correct result there. This does not contradict
the claim of Fitzgibbon and others that "even bad data will always return an ellipse",
because their proof needs a positive definite $S$.

+++

(sec-em-rate)=
## 4. How often

```{code-cell} ipython3
rng = np.random.default_rng(2)


def random_ellipse():
    q, p = np.sort(rng.uniform(5, 100, 2))
    return rng.uniform(0, 200, 2), (p + 1, q), rng.integers(180)


def on_parabola():
    x = rng.uniform(-1, 1, 5)
    turn = np.linalg.qr(rng.normal(size=(2, 2)))[0]
    return np.c_[x, x**2] @ turn


CORPORA = {
    'evenly spaced, exact': lambda: ellipse_points(*random_ellipse(), even(rng.integers(8, 101))),
    'evenly spaced, noise SD 0.1': lambda: (
        ellipse_points(*random_ellipse(), even(60)) + rng.normal(0, 0.1, (60, 2))),
    'evenly spaced, rounded to pixels': lambda: np.rint(ellipse_points(*random_ellipse(), even(60))),
    'random spacing, exact': lambda: ellipse_points(*random_ellipse(), rng.uniform(0, 2 * np.pi, 60)),
    'diagonal pixels (45° or 135°)': lambda: diagonal_pixels(
        rng.integers(12, 60), rng.integers(4, 10), rng.choice([45, 135])),
    '5 random points': lambda: rng.random((5, 2)),
    '5 random points, float32': lambda: rng.random((5, 2)).astype(np.float32),
    '5 points on a 10 by 10 grid': lambda: rng.integers(0, 10, (5, 2)).astype(float),
    '5 points on a parabola': on_parabola,
}
N_EACH = 2000
corpora = {name: [make() for _ in range(N_EACH)] for name, make in CORPORA.items()}
before = {name: [try_fit(EllipseModel, points) for points in sets]
          for name, sets in corpora.items()}
```

To find the first bug, we need the correct angle without either formula. The
[principal axes](https://en.wikipedia.org/wiki/Principal_axis_theorem) of the conic give
it. The major axis is the eigenvector of
$\begin{pmatrix} a & b/2 \\ b/2 & c \end{pmatrix}$ with the smaller eigenvalue, if
$a > 0$. [](#sec-em-largest) shows that the ellipse has the largest eigenvalue of $M$:

```{code-cell} ipython3
def principal_angle(points):
    """Angle of the major axis of the fitted conic, in radians."""
    values, vectors = np.linalg.eig(reduced_matrix(points)[0])
    a, b, c = largest(values, vectors).ravel()
    a, b, c = np.sign(a) * np.array([a, b, c])
    x, y = np.linalg.eigh([[a, b / 2], [b / 2, c]])[1][:, 0]
    return np.arctan2(y, x)


def largest(values, vectors):
    """The eigenvector with the largest eigenvalue, as a 3 by 1 matrix."""
    return vectors[:, [np.argmax(values.real)]].real


def is_circle(model):
    p, q = model.axis_lengths
    return p < q * (1 + 1e-6)


def angle_is_wrong(model, points):
    """True for an error above 1 degree. A circle has no angle, so it is never wrong."""
    error = angle_error(np.rad2deg(model.theta), np.rad2deg(principal_angle(points)))
    return not is_circle(model) and error > 1


def count(results, sets):
    status = [s for s, _ in results]
    wrong = sum(angle_is_wrong(m, points) for (_, m), points in zip(results, sets) if m)
    return {'raises the error': status.count('raised'), 'angle wrong by 90°': wrong,
            'failed fit': status.count('failed')}


pd.DataFrame({name: count(before[name], corpora[name]) for name in corpora}).T.rename_axis(
    f'data ({N_EACH} sets each)')
```

The rates depend on the data. They say nothing about how often users see the bugs.

+++

### Effect on `ransac`

`from_estimate` promises to return a failed fit that is false in a truth test. `ransac`
uses this to skip a bad sample. An exception stops the whole run. Here, 40 pixels are on
an ellipse and 15 are not:

```{code-cell} ipython3
def pixels_with_outliers(seed):
    rng = np.random.default_rng(seed)
    return np.rint(np.r_[ellipse_points((50, 50), (30, 15), 20, even(40)),
                         rng.uniform(0, 100, (15, 2))])


def ransac_errors(model_class, n_runs=200):
    errors = 0
    for seed in range(n_runs):
        try:
            ransac(pixels_with_outliers(seed), model_class, min_samples=5,
                   residual_threshold=2, max_trials=20, rng=seed)
        except ValueError as error:
            assert 'real eigenvalues' in str(error)
            errors += 1
    return f'{errors} of {n_runs} runs stopped'


ransac_errors(EllipseModel)
```

(sec-em-fix)=
## 5. The fixes

The fix for the angle is the `arctan2` line from section 2. The fix for the eigenvalues
has two parts:

- Select the eigenvector with the largest eigenvalue. Use the real part.
- Fail if $4ac - b^2 < 10^{-6}$ for this vector.

+++

(sec-em-largest)=
### The ellipse has the largest eigenvalue

Multiply $S v = \lambda C v$ by $v^T$:

$$\lambda\,(4ac - b^2) = v^T S v \ge 0 .$$

The right side is the sum of squares. If it is not zero, $\lambda$ and $4ac - b^2$ have
the same sign. So an ellipse has $\lambda > 0$, and a hyperbola has $\lambda < 0$. From
Theorem 1 of Fitzgibbon and others, exactly one eigenvalue is positive if $S$ is positive
definite. So it is the largest, and it is the one for the ellipse.

If all the points are on one ellipse, its eigenvalue is 0 and the two others are
negative. The ellipse is still the largest. Rounding can make this 0 a small negative
number, so a test for a *positive* eigenvalue is not safe.

The table compares the largest eigenvalue with the rule $4ac - b^2 > 0$, applied to the
real eigenvectors. "One ellipse" is the number of sets with one such vector:

```{code-cell} ipython3
rng = np.random.default_rng(6)


def on_hyperbola():
    t = rng.uniform(-2, 2, 20)
    return np.c_[rng.choice([-1, 1], 20) * 3 * np.cosh(t), 2 * np.sinh(t)]


more_corpora = {name: corpora[name] for name in (
    'evenly spaced, exact', 'evenly spaced, noise SD 0.1', 'random spacing, exact',
    '5 random points', '5 points on a parabola')}
more_corpora['20 random points'] = [rng.random((20, 2)) for _ in range(N_EACH)]
more_corpora['20 points on a hyperbola'] = [on_hyperbola() for _ in range(N_EACH)]

rows = {}
for name, sets in more_corpora.items():
    row = rows[name] = {'one ellipse': 0, 'it has the largest eigenvalue': 0,
                        'its eigenvalue is < 0': 0, 'largest is complex': 0}
    for points in sets:
        values, vectors = np.linalg.eig(reduced_matrix(points)[0])
        v = vectors.real
        ellipses = np.flatnonzero(np.isreal(values) & (4 * v[0] * v[2] - v[1]**2 > 0))
        first = np.argmax(values.real)
        row['largest is complex'] += not np.isreal(values[first])
        if len(ellipses) == 1:
            row['one ellipse'] += 1
            row['it has the largest eigenvalue'] += ellipses[0] == first
            row['its eigenvalue is < 0'] += values[ellipses[0]].real < 0
pd.DataFrame(rows).T.rename_axis(f'data ({N_EACH} sets each)')
```

If there is one ellipse, it always has the largest eigenvalue. For evenly spaced
points, the complex pair is the two *smaller* eigenvalues. The largest is real, so the real
part changes nothing. For points on a parabola, the pair can be the two *largest*.

+++

(sec-em-limit)=
### The limit for $4ac - b^2$

Points on a parabola have no best ellipse (section 3), but rounding can make
$4ac - b^2$ a small positive number. Then the fit gives a very long ellipse. A limit
above zero rejects most of these.

A parabola is the limit of longer and longer ellipses. The ellipses in this figure all
touch the parabola $y = x^2$ at its lowest point, and have the same curvature there. For
an axis ratio $r$, that needs semi-axes of $r^2 / 2$ and $r / 2$:

```{code-cell} ipython3
def touching_ellipse(ratio, x):
    """Height at `x` of the lower half of the ellipse that touches y = x**2 at 0."""
    major, minor = ratio**2 / 2, ratio / 2
    u = (x / minor)**2
    return major * u / (1 + np.sqrt(1 - u))


# One hue, light to dark, for increasing ratio.
RATIO_COLOURS = {5: '#86b6ef', 10: '#2a78d6', 20: '#104281'}
x_marks = np.linspace(-2, 2, 9)
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.6))
turn = np.linspace(0, 2 * np.pi, 1000)
x_line = np.linspace(-2.3, 2.3, 300)
for ratio, colour in RATIO_COLOURS.items():
    major, minor = ratio**2 / 2, ratio / 2
    ax.plot(minor * np.sin(turn), major * (1 - np.cos(turn)), color=colour, lw=2,
            label=f'ellipse, {ratio}:1')
    ax2.plot(x_line, touching_ellipse(ratio, x_line), color=colour, lw=2)
x_wide = np.linspace(-15, 15, 300)
ax.plot(x_wide, x_wide**2, '--', color=C_NOW, lw=2, label='parabola')
ax2.plot(x_line, x_line**2, '--', color=C_NOW, lw=2)
ax2.plot(x_marks, x_marks**2, 'o', color=INK, ms=6, mec='white', label='points on the parabola')
ax.set(xlabel='$x$', ylabel='$y$', xlim=(-32, 32), ylim=(-8, 215), title='Complete ellipses')
ax2.set(xlabel='$x$', ylabel='$y$', title='The lowest part')
ax.legend(frameon=False, loc='lower right', fontsize=9)
ax2.legend(frameon=False, loc='upper center')
fig.tight_layout()
```

The axes have different scales, so the ellipses look wider than they are. The ellipse gets
closer to the points as the ratio increases:

```{code-cell} ipython3
pd.Series({f'{ratio}:1': np.abs(touching_ellipse(ratio, x_marks) - x_marks**2).max()
           for ratio in (5, 10, 20, 100, 1600, 10**6)},
          name='largest distance in y from the points').map('{:.1e}'.format).to_frame()
```

So for a very long ellipse, rounding is enough to hide the difference.

+++

The vector $(a, b, c)$ from `eig` has length 1. So $4ac - b^2$ depends only on the ratio
of the axes $r$ and the angle. This cell finds the ratio at which it is $10^{-6}$:

```{code-cell} ipython3
def exact_cond(ratio, degrees):
    """4ac - b^2 for an ellipse with semi-axes `ratio` and 1; a, b, c has length 1."""
    cos, sin = np.cos(np.deg2rad(degrees)), np.sin(np.deg2rad(degrees))
    v = np.array([cos**2 / ratio**2 + sin**2, 2 * cos * sin * (1 / ratio**2 - 1),
                  sin**2 / ratio**2 + cos**2])
    return 4 / ratio**2 / (v @ v)


LIMIT = 1e-6
ratios = np.arange(1000, 3000)
pd.Series({f'{d}°': next(r for r in ratios if exact_cond(r, d) < LIMIT)
           for d in (0, 15, 30, 45)}, name='smallest ratio that fails').to_frame()
```

The next table gives the percentage of sets that pass, for the vector with the largest
eigenvalue and different limits:

```{code-cell} ipython3
def long_ellipse(ratio):
    return ellipse_points(rng.uniform(-100, 100, 2), (100, 100 / ratio), rng.uniform(0, 180),
                          rng.uniform(0, 2 * np.pi, 20))


def parabola_20():
    x = rng.uniform(-1, 1, 20)
    return np.c_[x, x**2] @ np.linalg.qr(rng.normal(size=(2, 2)))[0]


limit_corpora = {'5 points on a parabola': corpora['5 points on a parabola'],
                 '20 points on a parabola': [parabola_20() for _ in range(N_EACH)]}
limit_corpora |= {f'20 points on a {ratio}:1 ellipse': [long_ellipse(ratio) for _ in range(N_EACH)]
                  for ratio in (10, 100, 1000, 10000)}


def fitted_cond(points):
    """4ac - b^2 for the eigenvector with the largest eigenvalue."""
    a, b, c = largest(*np.linalg.eig(reduced_matrix(points)[0])).ravel()
    return 4 * a * c - b * b


conds = {name: np.array([fitted_cond(points) for points in sets])
         for name, sets in limit_corpora.items()}
rows = {name: {f'{limit:g}': 100 * np.mean(values > limit)
               for limit in (0, 1e-12, 1e-10, 1e-8, LIMIT)} for name, values in conds.items()}
pd.DataFrame(rows).T.rename_axis('% that pass, for a limit of').round(1)
```

The next figure shows the same values. On the left, the band is the exact value for an
ellipse, for all angles. The dots are fits to points on ellipses. On the right are the
values for points on a parabola, where the exact value is 0:

```{code-cell} ipython3
fig, (ax, ax2, ax3) = plt.subplots(1, 3, figsize=(10, 4.8), sharey=True,
                                   width_ratios=[2.2, 1, 1])
r_line = np.logspace(0, 4.4, 200)
band = np.array([[exact_cond(ratio, d) for ratio in r_line] for d in (0, 45)])
ax.fill_between(r_line, *band, color=C_NEW, alpha=0.35, lw=0, label='ellipse, exact')
for ratio in (10, 100, 1000, 10000):
    values = conds[f'20 points on a {ratio}:1 ellipse']
    values = values[values > 0][:200]
    ax.plot(np.full(len(values), ratio), values, 'o', color=C_NEW, ms=3,
            label='ellipse, fitted' if ratio == 10 else None)
ax.set(xscale='log', yscale='log', ylim=(1e-18, 10), xlabel='axis ratio of the ellipse',
       ylabel='$4ac - b^2$', title='Points on an ellipse')
bins = np.logspace(-18, 1, 39)
for panel, n_points in [(ax2, 5), (ax3, 20)]:
    values = conds[f'{n_points} points on a parabola']
    panel.hist(values[values > 0], bins=bins, orientation='horizontal', color=C_NOW,
               edgecolor='white', lw=0.5)
    panel.set(xlabel=f'sets, of {N_EACH}', title=f'{n_points} points on\na parabola')
    panel.text(0.97, 0.02, f'not shown:\n{np.sum(values <= 0)} at or below 0', ha='right',
               va='bottom', transform=panel.transAxes, color=INK, fontsize=8)
for panel in (ax, ax2, ax3):
    panel.axhspan(1e-18, LIMIT, color=GRID, alpha=0.5, lw=0, zorder=0)
    panel.axhline(LIMIT, color=INK, lw=1.2, ls='--')
ax.text(1.2, LIMIT / 2, 'limit: the fit fails below this line', color=INK, va='top')
ax.legend(frameon=False, loc='lower left')
fig.tight_layout()
```

The limit is between the 1000:1 ellipses and most of the parabolas. It also rejects the
10000:1 ellipses. For 20 points on a parabola, many values are only a little below the
limit, so a much smaller limit does not reject them. Some of the sets of five points on a parabola are above the limit, and
these still give an ellipse.

No limit is perfect. A very long ellipse fits points on a parabola almost exactly, so
rounded points do not show which one they came from. The limit $10^{-6}$ is a choice: it
rejects most of the parabolas, and keeps ellipses with a ratio of up to about 1600.

+++

### The code

`FixedEllipseModel` has these changes. The remaining lines do the same calculation as the
class.

```{code-cell} ipython3
def raise_if_complex(values, vectors):
    """What the class does now."""
    if not (np.all(np.isreal(values)) and np.all(np.isreal(vectors))):
        raise ValueError('We expected real eigenvalues')
    return vectors.real


class FixedEllipseModel(EllipseModel):
    select = staticmethod(largest)
    angle = staticmethod(angle_fixed)
    limit = LIMIT
    use_solve = False

    def _estimate(self, data, warn_only=True):
        try:
            M, S2, S3, origin, scale = reduced_matrix(data, self.use_solve)
        except np.linalg.LinAlgError:
            return 'Singular matrix from estimation'
        vectors = self.select(*np.linalg.eig(M))
        cond = 4 * vectors[0] * vectors[2] - vectors[1] ** 2
        v = vectors[:, cond > self.limit]
        if v.shape[1] != 1:
            return 'Eigenvector constraints not met'
        a, b, c = v.ravel()
        d, f, g = (-np.linalg.inv(S3) @ S2.T @ v).ravel()
        b, d, f = b / 2, d / 2, f / 2
        x0 = (c * d - b * f) / (b**2.0 - a * c)
        y0 = (a * f - b * d) / (b**2.0 - a * c)
        numerator = a * f**2 + c * d**2 + g * b**2 - 2 * b * d * f - a * c * g
        term = np.sqrt((a - c) ** 2 + 4 * b**2)
        width = np.sqrt(2 * numerator / ((b**2 - a * c) * (term - (a + c))))
        height = np.sqrt(2 * numerator / ((b**2 - a * c) * (-term - (a + c))))
        phi = self.angle(a, b, c)
        if width < height:
            width, height, phi = height, width, phi + np.pi / 2
        params = np.nan_to_num([x0, y0, width, height, phi % np.pi])
        params[:4] *= scale
        params[:2] += origin
        self.center, self.axis_lengths, self.theta = params[:2], params[2:4], params[-1]
        return None


class CopyOfPresentModel(FixedEllipseModel):
    """The same code, without the changes."""
    select = staticmethod(raise_if_complex)
    angle = staticmethod(angle_now)
    limit = 0
```

First, check the copy. Without the changes, it must give the results of the class:

```{code-cell} ipython3
def params(model):
    return np.r_[model.center, model.axis_lengths, model.theta]


def same(result_1, result_2):
    (status_1, model_1), (status_2, model_2) = result_1, result_2
    if status_1 != status_2:
        return False
    return status_1 != 'ok' or np.allclose(params(model_1), params(model_2), rtol=1e-9)


copy = {name: [try_fit(CopyOfPresentModel, points) for points in sets]
        for name, sets in corpora.items()}
different = sum(not same(r1, r2) for name in corpora for r1, r2 in zip(before[name], copy[name]))
print(f'copy differs from the class: {different} of {N_EACH * len(corpora)}')
```

Then count the bugs again, with the changes:

```{code-cell} ipython3
after = {name: [try_fit(FixedEllipseModel, points) for points in sets]
         for name, sets in corpora.items()}
pd.DataFrame({name: count(after[name], corpora[name]) for name in corpora}).T.rename_axis(
    f'data ({N_EACH} sets each)')
```

```{code-cell} ipython3
ransac_errors(FixedEllipseModel)
```

```{code-cell} ipython3
rows = {}
for label, points in [('45° pixels, section 2', points_45), ('evenly spaced, section 3', points_bad)]:
    model = FixedEllipseModel.from_estimate(points)
    rows[label] = {'semi-axes': model.axis_lengths.round(2),
                   'angle': np.rad2deg(model.theta).round(2),
                   'mean residual': f'{model.residuals(points).mean():.1e}'}
pd.DataFrame(rows).T
```

### What changes

The table compares each fit before and after. "Other" is any other change:

```{code-cell} ipython3
def change(r1, r2, points):
    if same(r1, r2):
        return 'no change'
    if r1[0] == 'raised':
        return 'error, now a fit' if r2[1] else 'error, now a failed fit'
    if r1[1] and r2[1] and angle_is_wrong(r1[1], points) and not angle_is_wrong(r2[1], points):
        return 'angle corrected'
    if r1[1] and r2[1] and is_circle(r1[1]) and np.allclose(params(r1[1])[:4], params(r2[1])[:4]):
        return 'circle, angle only'
    if r1[1] and not r2[1]:
        return 'fit, now a failed fit'
    if r2[1] and not r1[1]:
        return 'failed fit, now a fit'
    return 'other'


changes = {name: pd.Series([change(*rs) for rs in zip(before[name], after[name], corpora[name])]
                           ).value_counts() for name in corpora}
columns = ['no change', 'angle corrected', 'error, now a fit', 'error, now a failed fit',
           'fit, now a failed fit', 'failed fit, now a fit',
           'circle, angle only', 'other']
pd.DataFrame(changes).T.reindex(columns=columns).fillna(0).astype(int).rename_axis(
    f'data ({N_EACH} sets each)')
```

For a circle, the angle has no meaning. The two formulas can give different angles for
one.

The points on the grid also show fits that now fail, and failed fits that now give an
ellipse. This cell divides these samples by the conics through the five points:

```{code-cell} ipython3
def conics_through(points):
    """Say if one conic goes through five points, and if it is a parabola."""
    x, y = ((points - points.mean(axis=0)) / points.std()).T
    sizes = np.linalg.svd(np.c_[x**2, x * y, y**2, x, y, np.ones(5)], compute_uv=False)
    if sizes[-1] < 1e-10 * sizes[0]:
        return 'more than one conic'
    return 'a parabola' if abs(discriminant(points)) < LIMIT else 'one other conic'


name = '5 points on a 10 by 10 grid'
samples = pd.DataFrame([(change(*rs), conics_through(rs[2]))
                        for rs in zip(before[name], after[name], corpora[name])],
                       columns=['change', 'conics through the points'])
keep = samples['change'].isin(['fit, now a failed fit', 'failed fit, now a fit'])
pd.crosstab(*samples[keep].values.T, rownames=['change'], colnames=['conics through the points'])
```

None of these samples has one clear ellipse. In most of them, a point occurs twice or
more, so more than one conic goes through the points.

+++

### Does the fix lose good ellipses?

An error that becomes a failed fit is right only if the points have no clear ellipse.
For five points, compare with the conic that goes through them. The cell looks at
samples with one such conic, and with $4ac - b^2$ well above zero:

```{code-cell} ipython3
rng = np.random.default_rng(3)
n_clear, n_lost = 0, 0
for k in range(12000):
    points = rng.random((5, 2)) if k % 2 else rng.integers(0, 30, (5, 2)).astype(float)
    if len(np.unique(points, axis=0)) < 5 or points.std() == 0:
        continue
    x, y = ((points - points.mean(axis=0)) / points.std()).T
    sizes = np.linalg.svd(np.c_[x**2, x * y, y**2, x, y, np.ones(5)], compute_uv=False)
    if sizes[-1] > 1e-10 * sizes[0] and discriminant(points) > 1e-3:
        n_clear += 1
        n_lost += not FixedEllipseModel.from_estimate(points)
print(f'lost {n_lost} of {n_clear} clear ellipses')
```

(sec-em-alternatives)=
## 6. Alternatives

+++

### Drop the complex pair

Keep the eigenvectors with a real eigenvalue, then use the rule $4ac - b^2 > 0$. Complex
eigenvalues of a real matrix come in pairs, so at least one of the three is real:

```{code-cell} ipython3
def keep_real(values, vectors):
    """The eigenvectors that have a real eigenvalue."""
    return vectors[:, np.isreal(values)].real


class KeepRealModel(FixedEllipseModel):
    select = staticmethod(keep_real)
    limit = 0


kept = {name: [try_fit(KeepRealModel, points) for points in sets]
        for name, sets in corpora.items()}
pd.DataFrame({name: {
    'different result': sum(not same(r1, r2) for r1, r2 in zip(after[name], kept[name])),
    'fits, largest eigenvalue': sum(s == 'ok' for s, _ in after[name]),
    'fits, drop the pair': sum(s == 'ok' for s, _ in kept[name])}
    for name in corpora}).T.rename_axis(f'data ({N_EACH} sets each)')
```

This also repairs the bug. It gives more fits for points on a parabola, because it has no
limit. The reader must also think about complex pairs to follow the code. The largest
eigenvalue always gives one vector, so the code has less to check.

+++

### Use `solve` in place of `inv`

This can make $M$ more accurate, but it cannot separate two eigenvalues that are equal.
Halíř and Flusser also say that the inverse is not the cause of complex values in the
older method:

```{code-cell} ipython3
class SolveModel(CopyOfPresentModel):
    use_solve = True


name = 'evenly spaced, exact'
{'errors with inv': sum(s == 'raised' for s, _ in copy[name]),
 'errors with solve': sum(try_fit(SolveModel, points)[0] == 'raised' for points in corpora[name])}
```

### Take the real part of everything

Issue 7013 suggests this. The two vectors of a complex pair have the same real part. So
either both pass the test $4ac - b^2 > 0$, and the fit fails, or neither does:

```{code-cell} ipython3
class RealPartModel(KeepRealModel):
    select = staticmethod(lambda values, vectors: vectors.real)


different = sum(not same(r, try_fit(RealPartModel, points))
                for name in corpora for r, points in zip(kept[name], corpora[name]))
print(f'differs from keep_real: {different} of {N_EACH * len(corpora)}')
```

The results are the same here as for `keep_real`.

+++

### Use a solver for symmetric matrices

$S$ and $C$ are symmetric. [`scipy.linalg.eigh`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.eigh.html)
can solve $C v = \mu S v$, and it always gives real values. This is the form in the proof
of Fitzgibbon and others. It needs a positive definite $S$. For points exactly on an ellipse, $S v = 0$, so $S$ is not
positive definite:

```{code-cell} ipython3
def eigh_works(points):
    S = C @ reduced_matrix(points)[0]
    try:
        scipy.linalg.eigh(C, (S + S.T) / 2)
    except np.linalg.LinAlgError:
        return False
    return True


pd.Series({name: sum(map(eigh_works, corpora[name]))
           for name in ('evenly spaced, exact', 'evenly spaced, noise SD 0.1', '5 random points')},
          name=f'eigh works, of {N_EACH}').to_frame()
```

(sec-em-qr)=
### Use a QR factorization

The symmetric form can also work without $S$. A
[QR factorization](https://en.wikipedia.org/wiki/QR_decomposition) of the points gives a
3 by 3 matrix $R$ with $S = R^T R$. There are two symmetric problems:

- $R^{-T} C R^{-1} w = \lambda^{-1} w$, with $v = R^{-1} w$. It divides by $R$, so it is
  good if $\lambda$ is near 0 for the ellipse. That is so if the points are near an
  ellipse.
- $R\, C^{-1} R^T w = \lambda w$, with $v = C^{-1} R^T w$. If $\lambda = 0$, then
  $R v = 0$, and $v^T C v = (R v)^T w = 0$. So it cannot give an ellipse that goes
  through all the points.

```{code-cell} ipython3
def r_factor(points):
    """R for the quadratic terms, after the removal of x, y and 1. S is R.T @ R."""
    points = np.asarray(points)
    points = points.astype(np.promote_types(points.dtype, np.float32))
    points = points - points.mean(axis=0)
    x, y = (points / points.std()).T
    R = np.zeros((6, 6), dtype=points.dtype)
    r = np.linalg.qr(np.c_[x, y, np.ones_like(x), x**2, x * y, y**2], mode='r')
    R[:len(r)] = r
    return R[3:, 3:]


def from_inverse(R):
    """The three vectors v from the problem for 1 / lambda."""
    R = R.copy()
    tiny = np.finfo(R.dtype).eps * np.abs(R).max()   # Keep the diagonal from zero.
    diagonal = np.diag(R)
    R[np.diag_indices(3)] = np.where(np.abs(diagonal) < tiny, tiny, diagonal)
    half = scipy.linalg.solve_triangular(R, C.astype(R.dtype), trans='T')
    A = scipy.linalg.solve_triangular(R, half.T, trans='T')
    return scipy.linalg.solve_triangular(R, np.linalg.eigh(A)[1])


def from_direct(R):
    """The three vectors v from the problem for lambda."""
    C_inv = np.linalg.inv(C).astype(R.dtype)
    return C_inv @ R.T @ np.linalg.eigh(R @ C_inv @ R.T)[1]


def best_ellipse(R, vectors):
    """The ellipse with the smallest sum of squares, for 4ac - b^2 = 1."""
    v = vectors / np.linalg.norm(vectors, axis=0)
    cond = 4 * v[0] * v[2] - v[1]**2
    v, cond = v[:, cond > 0], cond[cond > 0]
    return v[:, np.argsort(((R @ v)**2).sum(axis=0) / cond)[:1]]


class InverseModel(FixedEllipseModel):
    limit = 0

    @staticmethod
    def candidates(R):
        return from_inverse(R)

    def _estimate(self, data, warn_only=True):
        try:
            R = r_factor(data)
            v = best_ellipse(R, self.candidates(R))
        except (ValueError, np.linalg.LinAlgError):
            return 'QR failed'
        self.select = lambda values, vectors: v
        return super()._estimate(data, warn_only)


class DirectModel(InverseModel):
    candidates = staticmethod(from_direct)


class QRModel(InverseModel):
    """Use both problems, and keep the better ellipse."""
    candidates = staticmethod(lambda R: np.c_[from_inverse(R), from_direct(R)])
```

Count the five-point fits that disagree with `FixedEllipseModel` by more than 1 part in
$10^6$, or that fail. The rows divide the samples by the conic through the five points:

```{code-cell} ipython3
def relative_error(model, reference):
    """Largest error in the centre and the semi-axes, divided by the major semi-axis."""
    if not model:
        return np.inf
    return np.abs(params(model)[:4] - params(reference)[:4]).max() / reference.axis_lengths[0]


rng = np.random.default_rng(4)
rows = {}
for _ in range(2000):
    points = rng.random((5, 2))
    reference = FixedEllipseModel.from_estimate(points)
    row = rows.setdefault('ellipse' if discriminant(points) > 0 else 'hyperbola',
                          {'samples': 0, 'inverse': 0, 'direct': 0, 'both': 0})
    row['samples'] += 1
    for name, model_class in [('inverse', InverseModel), ('direct', DirectModel), ('both', QRModel)]:
        row[name] += relative_error(try_fit(model_class, points)[1], reference) > 1e-6
pd.DataFrame(rows).T.rename_axis('five points on')
```

Each problem fails where the other works. The two together work for both.

This method never makes a complex number, so it also repairs issue 7013. For points on a
parabola, without the limit, it gives a very long ellipse:

```{code-cell} ipython3
parabola_fits = [try_fit(QRModel, points)[1] for points in corpora['5 points on a parabola']]
ratios = [m.axis_lengths[0] / m.axis_lengths[1] for m in parabola_fits if m]
{'fits': len(ratios), 'median of (major / minor)': f'{np.median(ratios):.0e}',
 'errors, evenly spaced': sum(try_fit(QRModel, points)[0] == 'raised'
                              for points in corpora['evenly spaced, exact'])}
```

[](#sec-em-float32) compares the accuracy. The cost is the time for the coefficients. The
number of points is the number of edge pixels, not the size of the image. Here the points
are the edge pixels of an ellipse that almost fills a square image:

```{code-cell} ipython3
def seconds(function, points, repeats):
    times = []
    for _ in range(5):
        start = time.perf_counter()
        for _ in range(repeats):
            function(points)
        times.append((time.perf_counter() - start) / repeats)
    return min(times)


def with_eig(points):
    return largest(*np.linalg.eig(reduced_matrix(points)[0]))


def with_qr(points):
    R = r_factor(points)
    return best_ellipse(R, QRModel.candidates(R))


cases = {'one sample of 5 points': rng.random((5, 2))}
for side in (128, 512, 4096):
    pixels = ski.draw.ellipse_perimeter(side // 2, side // 2, int(0.4 * side), int(0.25 * side),
                                        orientation=0.5)
    cases[f'{side} by {side} image'] = np.unique(np.c_[pixels], axis=0).astype(float)
rows = {name: {'points': len(points), 'eig (ms)': 1000 * seconds(with_eig, points, 50),
               'QR (ms)': 1000 * seconds(with_qr, points, 50)} for name, points in cases.items()}
pd.DataFrame(rows).T.astype({'points': int}).round(3)
```

QR takes about twice the time, but the difference is a fraction of a millisecond for
one fit.

+++

(sec-em-float32)=
## 7. A related problem: `float32` points

For `float32` points, the class calculates $S$ in `float32`. One step removes the parts that
$x$, $y$ and 1 can explain. If the points are on a short arc, this step subtracts large,
almost equal numbers, and loses many digits. QR does not have this subtraction.
[](./on_ellipse_accuracy.md#sec-ea-cause) measures the loss. This
table uses the released class. The points are on exact ellipses, then rounded to
`float32`. The reference is a fit of the same `float32` points in `float64`:

```{code-cell} ipython3
def arc_points(arc_degrees, noise):
    t = np.sort(rng.uniform(0, np.deg2rad(arc_degrees), 60))
    points = ellipse_points(*random_ellipse(), t) + rng.normal(0, noise, (60, 2))
    return points.astype(np.float32)


rng = np.random.default_rng(5)
rows = []
for noise in (0, 0.1):
    for arc in (360, 90, 60, 30, 20):
        sets = [arc_points(arc, noise) for _ in range(200)]
        references = [FixedEllipseModel.from_estimate(p.astype(float)) for p in sets]
        errors = {name: np.array([relative_error(try_fit(model_class, p)[1], ref)
                                  for p, ref in zip(sets, references)])
                  for name, model_class in [('now', EllipseModel), ('QR', QRModel)]}
        rows.append({'noise, SD': noise, 'arc (degrees)': arc,
                     'now: median error': f"{np.median(errors['now']):.0e}",
                     'now: error > 1%, or failed': np.sum(errors['now'] > 0.01),
                     'QR: median error': f"{np.median(errors['QR']):.0e}",
                     'QR: error > 1%, or failed': np.sum(errors['QR'] > 0.01)})
pd.DataFrame(rows).set_index(['noise, SD', 'arc (degrees)'])
```

The counts are of 200 fits. On short arcs without noise, most
fits are wrong, and the class gives no warning for a wrong fit. With noise of 0.1 pixels, the fits
are good.

For `float64` points, compare with the true ellipse:

```{code-cell} ipython3
rows = []
for arc in (360, 90, 60, 30, 20):
    errors = {'eig': [], 'QR': []}
    for _ in range(200):
        center, axes, degrees = random_ellipse()
        points = ellipse_points(center, axes, degrees, np.sort(rng.uniform(0, np.deg2rad(arc), 60)))
        true = EllipseModel(center, axes, np.deg2rad(degrees))
        errors['eig'].append(relative_error(FixedEllipseModel.from_estimate(points), true))
        errors['QR'].append(relative_error(QRModel.from_estimate(points), true))
    rows.append({'arc (degrees)': arc} | {
        f'{name}: {label}': f'{function(e):.0e}' for name, e in errors.items()
        for label, function in [('median error', np.median), ('largest error', np.max)]})
pd.DataFrame(rows).set_index('arc (degrees)')
```

In `float64`, both methods are accurate enough for these arcs.
[](./on_ellipse_accuracy.md) shows shorter arcs, where the present method fails. So conversion of the points to `float64`
is the simplest repair for `float32` points, and it does not need QR. It is a separate change
from the two fixes above, because it changes the results for `float32` points.

+++

## 8. Summary

| | Wrong angle | Complex eigenvalues |
| --- | --- | --- |
| When | $a = c$ exactly, at 45° or 135° | two eigenvalues are equal, or almost equal |
| Typical data | pixels that are symmetric about a diagonal | evenly spaced exact points; five points near a parabola |
| Effect | the axes are exchanged, with only a warning | `ValueError`, which also stops `ransac` |
| Cause | `arctan` loses the sign | rounding makes an equal pair complex |
| Fix | `arctan2(-2b, c - a)` | select the largest eigenvalue; fail if $4ac - b^2 < 10^{-6}$ |

+++

### For tests

- A test of the angle needs $a = c$ exactly. Use symmetric whole-number points, and
  more than one ellipse.
- A test of the eigenvalues needs many evenly spaced ellipses. Rounding decides which
  ones fail, so one ellipse can pass on a different computer without the fix.
- A test of the limit can use one ellipse on each side of it, such as ratios of 1000 and
  2500.

+++

### Limits

- All results are from one computer and one version of NumPy. The counts can be
  different on others.
- The data are synthetic.
- The second fix does not make the fit more accurate. It stops the error, and rejects very
  long ellipses.
- The limit $10^{-6}$ comes from tests with `float64` points. It is not a derived value.
- The two fixes do not change the `float32` problem of section 7.
