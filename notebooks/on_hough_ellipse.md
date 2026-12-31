---
title: 'On the votes in `hough_ellipse`'
date: '2026-12-22'
bibliography:
  - ../library.bib
  - ../misc.bib
kernelspec:
  display_name: Python 3 (ipykernel)
  language: python
  name: python3
---

:::{related}
https://github.com/scikit-image/scikit-image/issues/7632 | Reports that `hough_ellipse` uses `min_size` to reject voting points; answered in [](#sec-min-size) and [](#sec-issue-7632)
https://github.com/scikit-image/scikit-image/pull/4999 | Open since 2020; proposes a new voting rule and bins in $b$; see [](#sec-pr-4999)
https://github.com/scikit-image/scikit-image/pull/8491 | Proposes a new voting rule, and keeps the bins in $b^2$; see [](#sec-pr-8491)
:::

:::{changelog}
2026-12-31 | claude-code:claude-opus-5-6 | Take the pair with the most votes as the method of the paper, not the first pair with enough votes
2026-12-31 | claude-code:claude-opus-5-6 | Start from the paper and an implementation of it; compare scikit-image with that; add PR 8491; link to the test images of the paper
2026-12-22 | claude-code:claude-opus-5-6 | Create workbook
:::

`skimage.transform.hough_ellipse` implements a method by Xie and Ji
[@xie2002new_efficient]. It can fail to find a clear ellipse, and it can return a
"major" axis that is shorter than the "minor" axis. This notebook explains the
method, implements it from the paper, and compares scikit-image with that
implementation. It then tests the changes proposed in one issue and two pull
requests.

Coordinates are in array order: $i$ runs down the picture and $j$ runs right.
"Length" of an axis means the full length. "Semi-axis" means half of that.

+++

## Setup

```{code-cell} ipython3
import itertools

import numpy as np
import pandas as pd
import sympy as sp
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
```

```{code-cell} ipython3
# The function under test, and the inputs for the photograph.
import skimage as ski
from skimage.transform import hough_ellipse

print('scikit-image', ski.__version__, '| NumPy', np.__version__)
```

```{code-cell} ipython3
# Slots 1 to 3 of the reference categorical palette, validated all-pairs.
C_ONE, C_TWO, C_THREE = '#2a78d6', '#eb6834', '#1baf7a'
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#dedcd5'
plt.rcParams.update(
    {'figure.dpi': 110, 'font.size': 9, 'axes.titlesize': 9,
     'axes.titlecolor': MUTED, 'axes.edgecolor': GRID,
     'axes.spines.top': False, 'axes.spines.right': False,
     'figure.facecolor': 'white'})
```

`ellipse_image` makes the test images. It samples the exact curve and rounds each
sample to a pixel. It does not use `skimage.draw`, so the tests do not depend on
another function of the library.

```{code-cell} ipython3
def ellipse_points(centre, a, b, theta, n=2000):
    """Points on an ellipse; `theta` turns semi-axis `a` from i toward j."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    u, v = a * np.cos(t), b * np.sin(t)
    return np.stack([centre[0] + u * np.cos(theta) - v * np.sin(theta),
                     centre[1] + u * np.sin(theta) + v * np.cos(theta)], axis=-1)


def ellipse_image(shape, centre, a, b, theta):
    """Image of an ellipse outline."""
    i, j = np.floor(ellipse_points(centre, a, b, theta) + 0.5).astype(int).T
    image = np.zeros(shape, dtype=bool)
    image[i, j] = True
    return image


def angles(n):
    """n angles, evenly spaced over a half turn, that avoid the image axes."""
    return -np.pi / 2 + np.pi * (np.arange(n) + 0.5) / n
```

(sec-method)=
## 1. The method of Xie and Ji

An ellipse has five parameters: two for the centre, two semi-axes, and an
angle. A plain [Hough transform](https://en.wikipedia.org/wiki/Hough_transform)
needs a five-dimensional array of votes. Xie and Ji use one dimension.

1. Take a pair of edge pixels. Assume that they are the two ends of the major
   axis. The pair gives the centre, the semi-axis $a$, and the angle.
2. Only the other semi-axis, $b$, is unknown. Each third pixel gives one value
   of $b$. That is its vote.
3. If many pixels vote for the same $b$, there is an ellipse.

The pair is the black line, and the third pixel is the large dot:

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(4.6, 2.6))
t = np.linspace(0, 2 * np.pi, 200)
a, b, t_third = 12, 6, 0.9
x, y = a * np.cos(t_third), b * np.sin(t_third)
ax.plot(a * np.cos(t), b * np.sin(t), color=GRID, linewidth=2)
ax.plot([-a, a], [0, 0], color=INK, marker='o', markersize=5, linewidth=1)
ax.plot([0, x], [0, y], color=C_ONE, linewidth=2)
ax.plot([0, 0], [0, b], color=MUTED, linestyle='--', linewidth=1)
ax.plot(x, y, color=C_ONE, marker='o', markersize=9)
arc = np.linspace(0, np.arctan2(y, x), 30)
ax.plot(3 * np.cos(arc), 3 * np.sin(arc), color=MUTED, linewidth=1)
for text, where in (('$a$', (-6, -1.4)), ('$b$', (-1.1, 2.8)), ('$d$', (3.2, 3.0)),
                    (r'$\tau$', (3.4, 0.6))):
    ax.text(*where, text, color=INK, fontsize=11)
ax.set(aspect='equal')
ax.set_axis_off()
```

### The value of $b$ from a third pixel

Let $d$ be the distance from the third pixel to the centre, and let $\tau$ be the
angle between the direction to that pixel and the axis of the pair. The
coordinates of the pixel along and across the axis are $u = d\cos\tau$ and
$v = d\sin\tau$. The pixel is on the ellipse if $u^2/a^2 + v^2/b^2 = 1$. Solve for
$b^2$:

```{code-cell} ipython3
a_, b_, d_, tau = sp.symbols('a b d tau', positive=True)
u_, v_ = d_ * sp.cos(tau), d_ * sp.sin(tau)
b2_solved = sp.solve(sp.Eq(u_**2 / a_**2 + v_**2 / b_**2, 1), b_**2)[0]
# Equation 5 of the paper.
b2_paper = a_**2 * d_**2 * sp.sin(tau)**2 / (a_**2 - d_**2 * sp.cos(tau)**2)
assert sp.simplify(b2_solved - b2_paper) == 0
b2_paper
```

Equation 6 of the paper gives $\cos\tau$ from the three distances. With $f$ the
distance from the third pixel to one end of the pair, the cosine rule is
$\cos\tau = (a^2 + d^2 - f^2) / 2ad$. The other end changes only the sign of
$\cos\tau$, and equation 5 uses only its square.

+++

(sec-inside)=
### The third pixel must be nearer than $a$

Section 3 of the paper says that $d$ "should be less than" the distance from
either end of the pair to the centre. That is $d < a$. The formula shows why.
This is $b^2 - a^2$:

```{code-cell} ipython3
gap = a_**2 * (d_**2 - a_**2) / (a_**2 - d_**2 * sp.cos(tau)**2)
assert sp.simplify(b2_paper - a_**2 - gap) == 0
gap
```

The denominator must be positive for $b^2$ to be positive, so the sign is that of
$d - a$. A pixel votes for $b < a$ exactly when $d < a$. A pixel with $d > a$ votes
for an ellipse in which the pair is the *minor* axis. At $d = a$ the vote is for a
circle.

+++

### The steps

These are the steps in section 4 of the paper, in our words:

| step | action |
| --- | --- |
| 1 to 3 | List the edge pixels, and take each one as the first of a pair |
| 4 | Take each other pixel as the second, if the two are further apart than a least distance |
| 5 | Find the centre, $a$ and the angle from the pair |
| 6 | Take each third pixel, if its distance $d$ from the centre is more than a least distance |
| 7 to 9 | Calculate the minor axis from the third pixel, and add one vote for that length |
| 10 | Find the length with the most votes; if it has enough votes, an ellipse is detected |
| 11 to 13 | Output the ellipse, remove its pixels from the list, and clear the votes |
| 14 | Continue with the next pair |

+++

(sec-best-pair)=
### The pair with the most votes

As written, step 10 accepts the *first* pair with enough votes. The result then depends
on the threshold and on the order of the pixels. The results in the paper do not agree
with this. [](./on_xie_ji_figures.md) draws the test images of the paper again. In three
of them, with ten ellipses, the pair with the *most* votes gives every detected value in
the paper. The first pair does not, in the image and at the thresholds tested there
([](#sec-xj-first)).

So this notebook takes the method to be:

1. Count the votes for every pair of pixels in the list.
2. Take the pair with the most votes. If it does not have enough votes, stop.
3. Output its ellipse, and remove the pixels of that ellipse from the list.
4. Go back to 1.

This is our reading. The paper does not say it.

+++

(sec-paper)=
### What the paper leaves open

| question | what the paper says | choice in the next section |
| --- | --- | --- |
| Is $d < a$ required? | "should be", in section 3; the steps do not repeat it | yes |
| What are the least distances? | steps 4 and 6 use almost the same words for both; no values | two separate arguments |
| How wide is a bin? | nothing; the votes are for a length | equal bins in $b$, 1 pixel wide |
| Which value in the bin is $b$? | nothing | the centre of the bin |
| Which pixels are "on" a detected ellipse? | nothing | those within 1.5 pixels of the curve |
| Which pair is accepted? | the first with enough votes | the one with the most votes ([](#sec-best-pair)) |

The second question matters. Step 4 limits the distance between two ends of an
axis. Step 6 limits a distance from the centre. If both limits are the same number,
an ellipse can pass step 4 and lose all of its votes in step 6
([](#sec-min-size)).

+++

(sec-implementation)=
## 2. An implementation of the paper

These two functions are equations 1 to 6. The first dimensions of `p1` and `p2`
can hold many pairs. Later sections use that.

```{code-cell} ipython3
def pair_geometry(p1, p2):
    """Centre, semi-axis a, and angle, for a pair (equations 1 to 4)."""
    step = p2 - p1
    a = np.sqrt((step ** 2).sum(-1)) / 2
    return (p1 + p2) / 2, a, np.arctan2(step[..., 1], step[..., 0])


def third_pixels(points, p1, p2):
    """Distance d, and squared semi-axis b, for each of `points` (equations 5, 6)."""
    centre, a, _ = pair_geometry(p1, p2)
    a = a[..., None]
    d = np.sqrt(((points - centre[..., None, :]) ** 2).sum(-1))
    f2 = ((points - p2[..., None, :]) ** 2).sum(-1)
    with np.errstate(all='ignore'):
        cos2 = ((a * a + d * d - f2) / (2 * a * d)) ** 2
        below = a * a - d * d * cos2
        b2 = a * a * d * d * (1 - cos2) / below
    # Pixels in line with the pair, or beyond its ends, give no ellipse.
    return d, np.where((below > 0) & (cos2 < 1), b2, np.nan)
```

`best_pair` does steps 3 to 10 for every pair, and keeps the pair with the most votes.
Each pair is used once, because the order of its two pixels has no effect on the ellipse.

```{code-cell} ipython3
def best_pair(points, *, least_pair, least_d=0, bin_width=1):
    """The ellipse with the most votes, from all pairs of `points`."""
    best = {'votes': 0}
    for p1, p2 in itertools.combinations(points, 2):             # steps 3 and 4
        centre, a, theta = pair_geometry(p1, p2)                 # step 5
        if not 2 * a > least_pair:                               # step 4
            continue
        d, b2 = third_pixels(points, p1, p2)                     # step 7
        may_vote = (d > least_d) & (d < a) & np.isfinite(b2)     # step 6, section 3
        if may_vote.sum() <= best['votes']:                      # It cannot win.
            continue
        b = np.sqrt(b2[may_vote])
        votes = np.bincount((b / bin_width).astype(int))         # steps 8 and 9
        if votes.max() > best['votes']:                          # step 10
            best = {'votes': votes.max(), 'ci': centre[0], 'cj': centre[1], 'a': a,
                    'b': (votes.argmax() + 0.5) * bin_width, 'theta': theta}
    return best
```

`xie_ji` detects an ellipse, removes its pixels, and starts again:

```{code-cell} ipython3
def on_ellipse(points, centre, a, b, theta, tolerance=1.5):
    """True for each point within `tolerance` pixels of the ellipse."""
    curve = ellipse_points(centre, a, b, theta, n=400)
    apart = np.sqrt(((points[:, None] - curve) ** 2).sum(-1))
    return apart.min(axis=1) <= tolerance


def without(points, found):
    """The points that are not on the ellipse in `found`."""
    centre = found['ci'], found['cj']
    return points[~on_ellipse(points, centre, found['a'], found['b'], found['theta'])]


def xie_ji(image, *, least_votes, **choices):
    """Ellipses in `image`, by the method of Xie and Ji (2002)."""
    points = np.argwhere(image).astype(float)                    # step 1
    ellipses = []
    while True:
        found = best_pair(points, **choices)
        if found['votes'] <= least_votes:                        # step 10
            return pd.DataFrame(ellipses)
        ellipses.append(found)                                   # step 11
        points = without(points, found)                          # step 12
```

### Two ellipses

The test image has two ellipses, and 1% of all pixels are noise. The true semi-axes are
20 and 10, and 16 and 12:

```{code-cell} ipython3
TRUE_PAIR = [((28, 25), 20, 10, 0.4), ((30, 62), 16, 12, -0.6)]
two_image = np.random.default_rng(1).random((60, 90)) < 0.01
for truth in TRUE_PAIR:
    two_image |= ellipse_image(two_image.shape, *truth)

two_found = xie_ji(two_image, least_pair=12, least_votes=20)
assert len(two_found) == 2
two_found.round(2)
```

It finds the two ellipses, and stops. These are the pixels in the list at each round, with
the best ellipse of that round:

```{code-cell} ipython3
fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.6))
points = np.argwhere(two_image).astype(float)
round_votes = []
for number, ax in enumerate(axes, 1):
    found = best_pair(points, least_pair=12)
    round_votes.append(int(found['votes']))
    enough = found['votes'] > 20
    ax.scatter(points[:, 1], points[:, 0], s=4, marker='s', color=MUTED)
    curve = ellipse_points((found['ci'], found['cj']), found['a'], found['b'], found['theta'])
    ax.plot(curve[:, 1], curve[:, 0], color=C_ONE if enough else C_TWO, linewidth=1.5,
            linestyle='-' if enough else '--')
    ax.set(aspect='equal', xticks=[], yticks=[], xlim=(-1, 90), ylim=(60, -1),
           title=f"round {number}: {found['votes']} votes, " + ('detected' if enough else 'stop'))
    for spine in ax.spines.values():
        spine.set_visible(False)
    points = without(points, found)
fig.tight_layout()
print('votes in each round:', round_votes)
```

The two ellipses have many more votes than the best pair of noise pixels. So any threshold
between those numbers gives the same two ellipses.

+++

(sec-all-pairs)=
### The votes for every pair

The sections below compare rules for the votes. `detect` does one round. It gives the
votes for *every* pair, and sorts them, most votes first. So the first row is the ellipse
that the method detects first. `detect` uses the same two functions, and it takes each
choice as an argument:

- `min_length`: least distance between the two pixels of a pair;
- `d_min`: a voting pixel must be further than this from the centre;
- `d_max`: `'a'` for $d < a$, `'a or equal'` for $d \le a$, or `None` for no limit;
- `bins`: `'b'` for equal bins in $b$, `'b2'` for equal bins in $b^2$;
- `width`: width of a bin, in units of $b$ or $b^2$;
- `report`: return the `'centre'` or the `'lower'` edge of the best bin as $b$;
- `skip_in_line`: test in integers for pixels in line with the pair, and skip them.

```{code-cell} ipython3
def detect(image, *, min_length, d_min=0, d_max='a', bins='b', width=1,
           report='centre', skip_in_line=False, max_b=None, threshold=0,
           chunk=2000):
    """Table of the votes for each pair, most votes first."""
    points = np.argwhere(image).astype(float)
    if max_b is None:
        max_b = np.round(0.5 * min(image.shape))
    # The order of the pairs, and the direction of each, are those of the compiled code.
    second, first = np.tril_indices(len(points), -1)
    centre, a, theta = pair_geometry(points[first], points[second])
    keep = a > 0.5 * min_length
    first, second, centre, a, theta = (x[keep] for x in (first, second, centre, a, theta))
    n_bins = int((max_b**2 if bins == 'b2' else max_b) / width) + 1
    votes, best = np.zeros((2, len(first)), dtype=int)
    for start in range(0, len(first), chunk):
        part = slice(start, start + chunk)
        p1, p2, a_part = points[first[part]], points[second[part]], a[part, None]
        d, b2 = third_pixels(points, p1, p2)
        ok = (d > d_min) & (b2 <= max_b**2)
        if d_max == 'a':
            ok &= d < a_part
        elif d_max == 'a or equal':
            # 4 d^2 and 4 a^2 are whole numbers.
            ok &= np.round(4 * d**2) <= np.round(4 * a_part**2)
        if skip_in_line:
            along, across = (p2 - p1)[:, None], points - p1[:, None]
            ok &= along[..., 0] * across[..., 1] != along[..., 1] * across[..., 0]
        row, col = np.nonzero(ok)
        value = b2[row, col] if bins == 'b2' else np.sqrt(b2[row, col])
        hist = np.bincount(row * n_bins + (value / width).astype(int),
                           minlength=len(p1) * n_bins).reshape(-1, n_bins)
        votes[part], best[part] = hist.max(1), hist.argmax(1)
    b = (best + (0.5 if report == 'centre' else 0)) * width
    if bins == 'b2':
        b = np.sqrt(b)
    found = pd.DataFrame({'pair': np.arange(len(first)), 'votes': votes,
                          'ci': centre[:, 0], 'cj': centre[:, 1],
                          'a': a, 'b': b, 'theta': theta})
    return found[found['votes'] > threshold].sort_values(
        'votes', ascending=False, kind='stable', ignore_index=True)
```

The defaults are the choices of [](#sec-paper). Check them against `xie_ji`, for the two
rounds that detect an ellipse:

```{code-cell} ipython3
image = two_image.copy()
for number in range(2):
    table = detect(image, min_length=12)
    assert table.loc[0, 'votes'] > table.loc[1, 'votes']   # One pair is the best.
    expected = two_found.iloc[number]
    np.testing.assert_allclose(table.loc[0, ['votes', 'ci', 'cj', 'a', 'b']].astype(float),
                               expected[['votes', 'ci', 'cj', 'a', 'b']].astype(float))
    remaining = without(np.argwhere(image).astype(float), expected).astype(int)
    image = np.zeros_like(image)
    image[tuple(remaining.T)] = True
detect(two_image, min_length=12).head(3).round(2)
```

The best three rows are all for the same ellipse. [](#sec-removal) looks at this.

+++

(sec-skimage)=
## 3. How scikit-image differs

| step | paper, with the choices above | `hough_ellipse` | section |
| --- | --- | --- | --- |
| 4 | full length of the pair > a least distance | full length > `min_size` | no difference |
| 6 | $d$ > a separate least distance | $d$ > `min_size` | [](#sec-min-size) |
| section 3 | $d < a$ | no upper limit on $d$ | [](#sec-short-a) |
| 8 | equal bins in $b$ | equal bins in $b^2$ | [](#sec-thin) |
| 10 | centre of the best bin | lower edge of the best bin | [](#sec-lower-edge) |
| 11 | $a$ is the semi-axis along the pair | exchanges `a` and `b` for some angles | [](#sec-exchange) |
| 10 to 14 | output the best pair, remove its pixels, and count again | output every pair with enough votes, in the order of the pixels | [](#sec-removal) |

+++

(sec-hough-helpers)=
### The same algorithm in NumPy

`current` gives the arguments that make `detect` a copy of `hough_ellipse`:

```{code-cell} ipython3
def current(min_size, accuracy):
    """Arguments of `detect` that copy the present `hough_ellipse`."""
    return dict(min_length=min_size, d_min=min_size, d_max=None,
                bins='b2', width=accuracy**2, report='lower')
```

Compare the copy with the compiled function, pair by pair, on images with
random noise pixels. Both use the pairs in the same order. The compiled function
exchanges `a` and `b` for some angles, so find which of its two semi-axes is that
of the pair, and compare the other one.

```{code-cell} ipython3
rng = np.random.default_rng(0)
rows = []
for a, b, theta in ((12, 6, 0.8), (14, 7, 0.3), (16, 12, -1.0), (18, 5, 1.4)):
    image = ellipse_image((44, 48), (21, 23), a, b, theta)
    image |= rng.random(image.shape) < 0.02
    old = hough_ellipse(image, threshold=0, accuracy=2, min_size=6)
    new = detect(image, threshold=0, **current(6, 2)).sort_values('pair')
    # The same pairs, in the same order.
    np.testing.assert_allclose(new[['ci', 'cj']], np.column_stack([old['yc'], old['xc']]))
    swapped = ~np.isclose(old['a'], new['a'])
    np.testing.assert_allclose(np.where(swapped, old['b'], old['a']), new['a'])
    same_b = np.isclose(np.where(swapped, old['a'], old['b']), new['b'])
    vote_gap = np.abs(new['votes'] - old['accumulator'])
    # The exchange depends only on the direction of the pair.
    assert np.array_equal(swapped | np.isclose(old['a'], old['b']),
                          (new['theta'] < 0) | np.isclose(old['a'], old['b']))
    rows.append({'a': a, 'b': b, 'pairs': len(new),
                 'same votes and b': np.mean((vote_gap == 0) & same_b),
                 'greatest difference in votes': vote_gap.max(),
                 'a and b exchanged': np.mean(new['theta'] < 0)})
agreement = pd.DataFrame(rows)
assert agreement['same votes and b'].min() > 0.95
agreement.round(3)
```

The copy is close enough to compare rules, but a count from it can differ
slightly from the compiled function. Rounding is a possible cause: coordinates
are integers, so many values of $b^2$ are exactly on the edge of a bin, and the
last bit of the arithmetic then selects the bin.

+++

(sec-min-size)=
### `min_size` rejects the voters

This is the example in [@skimage7632]: semi-axes 12 and 6, `threshold=15`,
`accuracy=3`. The ellipse is about 24 pixels long.

```{code-cell} ipython3
issue_image = np.zeros((30, 24), dtype=bool)
issue_image[ski.draw.ellipse_perimeter(15, 10, 12, 6, orientation=np.pi / 1.35)] = True

rows = []
for min_size in (4, 6, 8, 9, 11, 16, 22):
    result = hough_ellipse(issue_image, threshold=15, accuracy=3, min_size=min_size)
    rows.append({'min_size': min_size, 'ellipses found': len(result),
                 'most votes': result['accumulator'].max() if len(result) else 0})
issue_sweep = pd.DataFrame(rows).set_index('min_size')
assert issue_sweep.loc[8, 'ellipses found'] > 0 and issue_sweep.loc[9, 'ellipses found'] == 0
issue_sweep
```

The ellipse is lost at `min_size=9`, although it is more than twice that long.

The code uses `min_size` in step 4 and again in step 6. Step 4 compares it with the
full length of the pair, and step 6 compares it with $d$. Give each step its own
value, and copy scikit-image in all other respects:

```{code-cell} ipython3
rows = []
for min_length in (4, 9, 22):
    for d_min in (4, 9):
        rule = current(4, 3) | dict(min_length=min_length, d_min=d_min)
        found = detect(issue_image, threshold=15, **rule)
        rows.append({'least length of pair': min_length, 'least d': d_min,
                     'ellipses found': len(found)})
two_uses = pd.DataFrame(rows)
assert ((two_uses['ellipses found'] > 0) == (two_uses['least d'] == 4)).all()
two_uses
```

The limit on the pair does no harm, even at 22. The limit on $d$ loses the
ellipse. The implementation of the paper also loses it, if step 6 gets the same
limit as step 4:

```{code-cell} ipython3
paper_args = dict(least_votes=15, least_pair=12)
assert len(xie_ji(issue_image, least_d=0, **paper_args)) > 0
assert len(xie_ji(issue_image, least_d=12, **paper_args)) == 0
```

So scikit-image is a literal reading of steps 4 and 6, and the paper alone does not
show that it is wrong. The documentation does: it says that `min_size` is the
"minimal major axis length", and this ellipse is longer than `min_size`.

The pixels of the ellipse nearest to the centre are the ends of the minor axis. For
the point $(a \cos t, b \sin t)$ of the ellipse:

```{code-cell} ipython3
t_ = sp.symbols('t', real=True)
d2_on_ellipse = a_**2 * sp.cos(t_)**2 + b_**2 * sp.sin(t_)**2
assert sp.simplify(d2_on_ellipse - (b_**2 + (a_**2 - b_**2) * sp.cos(t_)**2)) == 0
```

So $d^2 = b^2 + (a^2 - b^2)\cos^2 t$. It increases from $b^2$, at the ends of the
minor axis, to $a^2$, at the ends of the major axis. As the least $d$ goes from
$b$ to $a$, it removes the points from the minor axis outward.

Take the pair that gets the most votes at `min_size=4`, and show which points
may vote for it:

```{code-cell} ipython3
def show_voters(ax, image, min_size):
    """Mark the points that may vote for the best pair; return their number."""
    best = detect(image, **current(4, 3)).iloc[0]
    points = np.argwhere(image)
    d = np.hypot(points[:, 0] - best['ci'], points[:, 1] - best['cj'])
    may_vote = d > min_size
    ax.imshow(np.zeros(image.shape), cmap=ListedColormap(['#f7f7f4']))
    for keep, colour, label in ((may_vote, C_ONE, 'may vote'),
                                (~may_vote, C_TWO, 'rejected')):
        ax.scatter(points[keep, 1], points[keep, 0], s=16, marker='s',
                   color=colour, label=label)
    ax.add_patch(plt.Circle((best['cj'], best['ci']), min_size, fill=False,
                            color=MUTED, linestyle='--', linewidth=1))
    along = best['a'] * np.array([np.cos(best['theta']), np.sin(best['theta'])])
    ax.plot(best['cj'] + along[1] * np.array([-1, 1]),
            best['ci'] + along[0] * np.array([-1, 1]), color=INK, linewidth=1)
    ax.set(xticks=[], yticks=[], xlim=(-4, 25), ylim=(29.5, -0.5),
           title=f'min_size = {min_size}: {may_vote.sum()} of {len(points)} may vote')
    for spine in ax.spines.values():
        spine.set_visible(False)
    return may_vote.sum()


fig, axes = plt.subplots(1, 3, figsize=(8.4, 4.0))
n_voters = [show_voters(ax, issue_image, size) for ax, size in zip(axes, (4, 9, 12))]
handles, labels = axes[1].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', ncols=2, frameon=False)
fig.tight_layout(rect=(0, 0.06, 1, 1))
```

The black line is the pair. The dashed circle has radius `min_size`. Pixels
inside it may not vote. When `min_size` reaches $a$, which is half the length of
the ellipse, no point of the exact ellipse is left. The six pixels at
`min_size=12` are there because the outline is rounded to pixels.

+++

(sec-short-a)=
### The "major" axis can be the shorter one

The code has no upper limit on $d$. By [](#sec-inside), a pixel with $d > a$ votes
for $b > a$. Count the results with $b > a$, for one ellipse at 12 angles, with $a$
the semi-axis along the pair:

```{code-cell} ipython3
rows = []
for d_max in (None, 'a'):
    found = pd.concat([
        detect(ellipse_image((44, 44), (21, 22), 12, 7, theta), threshold=4,
               **(current(8, 2) | dict(d_max=d_max))) for theta in angles(12)])
    rows.append({'voting pixels': 'd > min_size' + (' and d < a' if d_max else ''),
                 'results': len(found), 'b > a': (found['b'] > found['a']).sum()})
longer_b = pd.DataFrame(rows)
assert longer_b['b > a'].iloc[0] > 0 and longer_b['b > a'].iloc[1] == 0
longer_b
```

With $d < a$ there are none, as the algebra requires.

+++

(sec-thin)=
### Bins in $b^2$ make false thin ellipses

Equation 5 gives $b^2$. The code counts $b^2$ in equal bins of width
$w$ = `accuracy ** 2`, and takes the square root of the best bin at the end.
Because $d(b^2) = 2b\,db$, the width of a bin in $b$ is about $w / 2b$. It is large
near $b = 0$:

```{code-cell} ipython3
accuracy = 2
edges = np.sqrt(accuracy**2 * np.arange(200))
lower = np.array([0, 2, 4, 7, 14, 20])
index = np.searchsorted(edges, lower, side='right') - 1
widths = pd.DataFrame({'b': lower, 'width of its bin, in b': np.diff(edges)[index]})
widths.round(2)
```

To see the effect of the bins alone, take the rule of the paper, $0 < d < a$, and
change only the bins. The image has an ellipse with semi-axes 14 and 7:

```{code-cell} ipython3
thin_image = ellipse_image((44, 44), (21, 22), 14, 7, angles(12)[4])
old_bins = detect(thin_image, min_length=6, bins='b2', width=4, report='lower')
new_bins = detect(thin_image, min_length=6)
best_of_each = pd.concat([old_bins.head(1), new_bins.head(1)])
best_of_each.index = ['equal bins in b^2, accuracy=2', 'equal bins in b, width 1']
best_of_each.drop(columns='pair').round(2)
```

With bins in $b^2$ the best result is wrong: $b$ is 0. Compare the votes for this
pair with the votes for the pair nearest to the true axis:

```{code-cell} ipython3
def votes_for(image, result):
    """Values of b that the pixels with 0 < d < a give, for the pair in `result`."""
    points = np.argwhere(image).astype(float)
    along = result['a'] * np.array([np.cos(result['theta']), np.sin(result['theta'])])
    centre = np.array([result['ci'], result['cj']])
    d, b2 = third_pixels(points, centre - along, centre + along)
    # The ends of the pair are not third pixels; rounding can put them inside.
    return np.sqrt(b2[(d > 0) & (d < result['a'] - 1e-9) & np.isfinite(b2)])


def nearest_true(found, a, b, theta):
    """The result with most votes that has the true semi-axes."""
    turn = np.abs((found['theta'] - theta + np.pi / 2) % np.pi - np.pi / 2)
    return found[(np.abs(found['a'] - a) < 1.5) & (np.abs(found['b'] - b) < 1.5)
                 & (turn < 0.15)].iloc[0]


true_pair = nearest_true(old_bins, 14, 7, angles(12)[4])
false_pair = old_bins.iloc[0]
assert false_pair['b'] < 2 and false_pair['votes'] > true_pair['votes']

pairs = ((true_pair, C_ONE, 'true pair'), (false_pair, C_TWO, 'false pair'))
all_edges = {'$b^2$, accuracy=2': np.sqrt(4.0 * np.arange(58)), '$b$, width 1': np.arange(16.0)}
fig, axes = plt.subplot_mosaic([['pairs', '00', '01'], ['pairs', '10', '11']],
                               figsize=(9.6, 4.8), width_ratios=(1, 1.4, 1.4))
points = np.argwhere(thin_image)
axes['pairs'].scatter(points[:, 1], points[:, 0], s=7, marker='s', color=GRID)
for col, (pair, colour, name) in enumerate(pairs):
    along = pair['a'] * np.array([np.cos(pair['theta']), np.sin(pair['theta'])])
    axes['pairs'].plot(pair['cj'] + along[1] * np.array([-1, 1]),
                       pair['ci'] + along[0] * np.array([-1, 1]), color=colour, linewidth=2)
    for row, (bin_name, b_edges) in enumerate(all_edges.items()):
        ax = axes[f'{row}{col}']
        counts, _ = np.histogram(votes_for(thin_image, pair), bins=b_edges)
        ax.stairs(counts, b_edges, fill=True, color=colour, edgecolor='white')
        ax.set(xlim=(0, 15), ylim=(0, 50),
               title=f'{name}, bins in {bin_name}: most votes {counts.max()}')
        if row == 1:
            ax.set_xlabel('b (pixels)')
        if col == 0:
            ax.set_ylabel('votes')
axes['pairs'].set(aspect='equal', xticks=[], yticks=[], title='the two pairs')
axes['pairs'].invert_yaxis()
for spine in axes['pairs'].spines.values():
    spine.set_visible(False)
fig.tight_layout()
```

Each bar has the width of its bin. The true pair gets votes near $b = 7$. In the top
row the bins there are narrow, and pixel rounding spreads the votes over many bins.
The false pair joins two pixels on nearly the same side of the ellipse. The pixels
between them are close to the line, so they vote for a small $b$. The first bin,
from 0 to 2, takes them all.

In the bottom row the bins are equal, and the true pair has more votes.

+++

(sec-lower-edge)=
### The lower edge of the bin is too small

The code returns the lower edge of the best bin as $b$. For the first bin that is
0. Measure the error for 60 ellipses with random semi-axes that are not whole
numbers. The rule and the bins are those of the paper. The error is that of the
result with the most votes near the true semi-axes:

```{code-cell} ipython3
rng = np.random.default_rng(0)
truths = [(rng.uniform(12, 20), rng.uniform(5, 11), rng.uniform(-1.5, 1.5)) for _ in range(60)]
rows = []
for width in (0.5, 1):
    errors = {'lower': [], 'centre': []}
    for truth in truths:
        found = detect(ellipse_image((52, 56), (25, 28), *truth), min_length=12, width=width)
        b = nearest_true(found, *truth)['b']
        errors['centre'].append(b - truth[1])
        errors['lower'].append(b - width / 2 - truth[1])
    rows.append({'bin width': width, 'mean error, lower edge': np.mean(errors['lower']),
                 'mean error, centre': np.mean(errors['centre'])})
edge_error = pd.DataFrame(rows)
assert (edge_error['mean error, centre'].abs() < edge_error['mean error, lower edge'].abs()).all()
edge_error.round(2)
```

(sec-exchange)=
### Output exchanges `a` and `b`

The compiled code exchanges `a` and `b` on output if the angle of the pair is
negative, to suit `skimage.draw.ellipse_perimeter`. The table in
[](#sec-hough-helpers) gives the fraction of pairs. This is separate from
[](#sec-short-a). A user sees both effects together:

```{code-cell} ipython3
shorter = total = 0
for theta in angles(12):
    result = hough_ellipse(ellipse_image((44, 44), (21, 22), 12, 7, theta),
                           threshold=4, accuracy=2, min_size=8)
    shorter += (result['a'] < result['b']).sum()
    total += len(result)
print(f'hough_ellipse: a < b in {shorter} of {total} results')
```

The documentation calls `a` the major axis.

+++

(sec-removal)=
### It returns every pair, not the best one

`hough_ellipse` does one round. It returns every pair with more votes than the threshold,
in the order of the pixels, and removes nothing. One ellipse therefore gives many results.
With the same threshold for both:

```{code-cell} ipython3
one_image = ellipse_image((44, 48), (21, 23), 14, 7, 0.3)
all_pairs = hough_ellipse(one_image, threshold=20, accuracy=3, min_size=6)
one_by_one = xie_ji(one_image, least_pair=6, least_votes=20)
assert len(one_by_one) == 1
print(f'hough_ellipse: {len(all_pairs)} results | xie_ji: {len(one_by_one)}')
print('position of the result with the most votes:', all_pairs['accumulator'].argmax() + 1)
```

The scikit-image gallery sorts the results by votes and takes the last. That is the first
round of the method. For a second ellipse, the next result is not enough. Use the image
with two ellipses, and the choices of [](#sec-paper) for the votes:

```{code-cell} ipython3
table = detect(two_image, min_length=12, threshold=20)
to_centre = [np.hypot(table['ci'] - ci, table['cj'] - cj) for (ci, cj), *_ in TRUE_PAIR]
nearest = np.argmin(to_centre, axis=0)
near = np.min(to_centre, axis=0) < 3
assert nearest[0] == 0 and near[0]
first_of_second = int(np.flatnonzero((nearest == 1) & near)[0]) + 1
print(f'{len(table)} results; the second ellipse is first at position {first_of_second}')
```

All the results before that one are for the first ellipse again:

```{code-cell} ipython3
pd.Series({'near the first ellipse': int((near & (nearest == 0))[:first_of_second - 1].sum()),
           'not near an ellipse': int((~near)[:first_of_second - 1].sum())},
          name='results before the second ellipse').to_frame()
```

The documentation does not promise one result for each ellipse, or a sorted result. So
this is a missing part of the method, and not a wrong answer. The user must do the removal
and the next round.

+++

(sec-parameters)=
### The parameters do not mean what the documentation says

**`min_size`** is documented as the "minimal major axis length". The notes say that
pixels must be "at least half of `min_size` apart". Look at the shortest pair that
the algorithm uses:

```{code-cell} ipython3
rows = []
for min_size in (4, 6, 8):
    found = detect(one_image, **current(min_size, 1))
    rows.append({'min_size': min_size,
                 'shortest pair used (full length)': 2 * found['a'].min()})
pd.DataFrame(rows).round(2)
```

The shortest pair is longer than `min_size`, not half of it. The note is wrong.

**`max_size`** is documented as the "maximal minor axis length". The code compares
it with the semi-axis:

```{code-cell} ipython3
result = hough_ellipse(one_image, threshold=4, min_size=4, max_size=8)
shorter_axis = 2 * np.minimum(result['a'], result['b'])
assert shorter_axis.max() > 8
print('max_size=8; greatest full length of the shorter axis:', shorter_axis.max().round(2))
```

**`accuracy`** is documented as the "bin size on the minor axis". It is the square
root of the bin width in $b^2$. It is the width in $b$ of the first bin only
([](#sec-thin)).

+++

(sec-hough-corpus)=
## 4. From scikit-image to the paper, on 30 images

The corpus has 5 ellipses at 6 angles, without noise and with 2% of all pixels
set at random. The best result is the pair with the most votes. It is the first ellipse
that the method detects. It is correct if it is close to the ellipse in the image.

```{code-cell} ipython3
SHAPE = (52, 56)
SIZES = ((12, 6), (14, 7), (16, 12), (18, 5), (20, 14))
THETAS = angles(6)


def corpus(noise, seed=0):
    """Pairs of (image, true parameters), with a fraction `noise` of extra pixels."""
    rng = np.random.default_rng(seed)
    for a, b in SIZES:
        for theta in THETAS:
            image = ellipse_image(SHAPE, (25, 28), a, b, theta)
            yield image | (rng.random(SHAPE) < noise), (a, b, theta)


def is_correct(best, truth):
    """Centre and semi-axes within 1.5 pixels, and angle within 10 degrees."""
    a, b, theta = truth
    turn = np.abs((best['theta'] - theta + np.pi / 2) % np.pi - np.pi / 2)
    return (np.hypot(best['ci'] - 25, best['cj'] - 28) < 1.5
            and abs(best['a'] - a) < 1.5 and abs(best['b'] - b) < 1.5
            and turn < np.deg2rad(10))


def score(noise, seed=0, **rule):
    """Counts of correct and wrong best results, and of all results."""
    counts = dict(correct=0, wrong=0, wrong_b0=0, images=0, results=0)
    for image, truth in corpus(noise, seed):
        found = detect(image, threshold=8, **(dict(report='lower') | rule))
        counts['images'] += 1
        counts['results'] += len(found)
        if len(found) == 0:
            continue
        best = found.iloc[0]
        if is_correct(best, truth):
            counts['correct'] += 1
        else:
            counts['wrong'] += 1
            counts['wrong_b0'] += int(best['b'] == 0)
    return counts
```

The rules combine two choices: which pixels may vote, and the bins. The bins are
the present ones with `accuracy=2`, or bins of width 1 in $b$. All four rules
return the lower edge of the bin, so that they differ only in the votes.

```{code-cell} ipython3
RULES = {
    'scikit-image': (None, 'b2'),
    'only d < a': ('a', 'b2'),
    'only bins in b': (None, 'b'),
    'paper (both)': ('a', 'b'),
}
MIN_SIZES = (6, 12, 20)

rows = []
for noise in (0, 0.02):
    for name, (d_max, bins) in RULES.items():
        for min_size in MIN_SIZES:
            counts = score(noise, min_length=min_size, d_max=d_max,
                           d_min=0 if d_max else min_size,
                           bins=bins, width=4 if bins == 'b2' else 1)
            rows.append({'noise': noise, 'rule': name, 'min_size': min_size,
                         'results per image': counts['results'] / counts['images'],
                         **counts})
scores = pd.DataFrame(rows)
table = scores.pivot(index=['noise', 'rule'], columns='min_size', values='correct')
table = table.reindex(list(RULES), level='rule')
table
```

Each number is out of 30 images. The shortest ellipse is 24 pixels long, so
every value of `min_size` here is less than the length of every ellipse.

```{code-cell} ipython3
fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.2), sharey=True)
styles = {'scikit-image': (MUTED, 'o', '-'), 'only d < a': (C_TWO, 's', '-'),
          'only bins in b': (C_THREE, '^', '--'), 'paper (both)': (C_ONE, 'D', '-')}
for ax, noise in zip(axes, (0, 0.02)):
    for name, (colour, marker, line) in styles.items():
        ax.plot(MIN_SIZES, table.loc[(noise, name)], color=colour, marker=marker,
                linestyle=line, linewidth=2, markersize=7, label=name)
    ax.set(xlabel='min_size', xticks=MIN_SIZES, ylim=(-1, 31.5),
           title=f'{noise:.0%} noise pixels')
    ax.grid(axis='y', color=GRID, linewidth=0.6)
axes[0].set_ylabel('correct best results, of 30')
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', ncols=4, frameon=False)
fig.tight_layout(rect=(0, 0.08, 1, 1))
```

- scikit-image finds nothing correct at `min_size=20`. With noise, it is
  also poor at 6 and 12: 5 and 10 of 30.
- The rule $0 < d < a$ alone is worse than scikit-image at 6 and 12.
- Bins in $b$ alone correct the results at `min_size=6`, but not at 12 or 20.
- With both changes, `min_size` has no effect on the number correct.

Now look at the wrong best results. Count those with $b = 0$, which means that
the most votes are in the first bin:

```{code-cell} ipython3
wrong = scores.groupby(['noise', 'rule'])[['wrong', 'wrong_b0']].sum()
wrong = wrong.reindex(list(RULES), level='rule')
wrong.rename(columns={'wrong': 'wrong best results', 'wrong_b0': 'of these, b = 0'})
```

Each row covers the three values of `min_size`, so 90 images. With noise, the
first bin wins in all 90 wrong results for $0 < d < a$ alone, and in 42 of 47
for scikit-image. It wins in none of the wrong results for bins in $b$.

+++

(sec-uniform)=
### The shape of the bins, or their width?

Bins in $b$ of width 1 are also wider at $b = 7$ than the present bins there. To
separate the two effects, keep the rule $0 < d < a$, and vary the width of each
kind of bin, with 2% noise pixels:

```{code-cell} ipython3
rows = []
for bins, bin_widths in (('b2', (1, 4, 9, 16, 25)), ('b', (0.25, 0.5, 1, 1.5, 2))):
    for width in bin_widths:
        counts = score(0.02, min_length=12, bins=bins, width=width)
        at_7 = width / (2 * 7) if bins == 'b2' else width
        first = np.sqrt(width) if bins == 'b2' else width
        rows.append({'equal bins in': bins, 'width near b = 7': at_7,
                     'width of first bin': first, 'correct': counts['correct'],
                     'of': counts['images']})
bin_test = pd.DataFrame(rows)
bin_test.round(2)
```

Both matter. At about the same width near $b = 7$ (1.14 and 1), equal bins in
$b^2$ give 10 correct and equal bins in $b$ give 29. In the first case the
first bin is 4 wide. Wider bins in $b^2$ help, but the best here is 17 of 30. Bins
in $b$ can also be too wide: width 2 gives 17.

+++

(sec-coffee)=
### A photograph

The scikit-image gallery finds the rim of a cup with `min_size=100`:

```{code-cell} ipython3
photo = ski.data.coffee()[0:220, 160:420]
edges_photo = ski.feature.canny(ski.color.rgb2gray(photo), sigma=2.0,
                                low_threshold=0.55, high_threshold=0.8)
gallery = hough_ellipse(edges_photo, accuracy=20, threshold=250,
                        min_size=100, max_size=120)
gallery.sort(order='accumulator')
print('edge pixels:', edges_photo.sum(), '| results:', len(gallery))
print('best:', gallery[-1])
```

`detect` shows which axis the pair is on, for three of the rules:

```{code-cell} ipython3
photo_args = dict(min_length=100, max_b=120, threshold=250, report='lower')
photo_found = {
    'scikit-image': detect(edges_photo, d_min=100, d_max=None, bins='b2', width=400,
                           **photo_args),
    'only d < a': detect(edges_photo, bins='b2', width=400, **photo_args),
    'paper (both)': detect(edges_photo, bins='b', width=2, **photo_args)}
photo_best = pd.DataFrame({k: v.iloc[0] for k, v in photo_found.items()}).T
assert abs(photo_best.loc['scikit-image', 'votes'] - gallery['accumulator'].max()) <= 1
photo_best['results'] = [len(v) for v in photo_found.values()]
photo_best['pairs with b > a'] = [(v['b'] > v['a']).sum() for v in photo_found.values()]
photo_best.drop(columns='pair').round(2)
```

All three find the same rim. scikit-image finds it from a pair on the
*minor* axis, in all 7 results. The paper allows this, but it is not what the
documentation says. The other two find it from the major axis, with more votes.

The rule $0 < d < a$ works here without a change of bins. With `accuracy=20`,
the bins are 400 wide in $b^2$, and the ellipse is large.

```{code-cell} ipython3
fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.9))
points = np.argwhere(edges_photo)
for ax, name, d_min in zip(axes, ('scikit-image', 'paper (both)'), (100, 0)):
    best = photo_best.loc[name]
    d = np.hypot(points[:, 0] - best['ci'], points[:, 1] - best['cj'])
    keep = d > d_min
    if d_min == 0:
        keep &= d < best['a']
    ax.imshow(photo, alpha=0.45)
    ax.scatter(points[keep, 1], points[keep, 0], s=2, color=C_ONE, label='may vote')
    ax.scatter(points[~keep, 1], points[~keep, 0], s=2, color=C_TWO, label='rejected')
    along = best['a'] * np.array([np.cos(best['theta']), np.sin(best['theta'])])
    ax.plot(best['cj'] + along[1] * np.array([-1, 1]),
            best['ci'] + along[0] * np.array([-1, 1]), color=INK, linewidth=1.5)
    ax.set(xticks=[], yticks=[],
           title=f'{name}: {keep.sum()} of {len(points)} may vote')
    for spine in ax.spines.values():
        spine.set_visible(False)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', ncols=2, frameon=False, markerscale=4)
fig.tight_layout(rect=(0, 0.07, 1, 1))
```

(sec-ways)=
## 5. The issue and the pull requests

| | [@skimage7632] | [@skimage4999] | [@skimage8491] |
| --- | --- | --- | --- |
| voting pixels | $0 < d < a$ | $0 < d \le a$ | $0 < d \le a$, and not in line with the pair |
| bins | not discussed | equal in $b$, width `accuracy` | equal in $b^2$, as now |
| $b$ returned | not discussed | centre of the bin | lower edge, as now |
| `min_size` is compared with | not discussed | the semi-axis $a$ | the full length, as now |
| `a` and `b` on output | not discussed | never exchanged | exchanged, as now |

Run the two pull requests, as `detect` arguments, on the corpus with 2% noise. Each
uses one set of bins for all sizes, so give two values of `accuracy`:

```{code-cell} ipython3
def pr_4999(min_size, accuracy):
    """Arguments of `detect` for the rule in PR 4999."""
    # The PR accepts a pair if a >= min_size; `detect` needs a > min_length / 2.
    return dict(min_length=2 * min_size - 1e-6, d_max='a or equal', width=accuracy)


def pr_8491(min_size, accuracy):
    """Arguments of `detect` for the rule in PR 8491."""
    return dict(min_length=min_size, d_max='a or equal', skip_in_line=True,
                bins='b2', width=accuracy**2, report='lower')


PROPOSALS = {'scikit-image': (current, (2, 3)), 'PR 4999': (pr_4999, (1, 2)),
             'PR 8491': (pr_8491, (2, 3))}
rows = []
for name, (rule, accuracies) in PROPOSALS.items():
    for accuracy in accuracies:
        row = {'rule': name, 'accuracy': accuracy}
        for min_size in MIN_SIZES:
            row[min_size] = score(0.02, **rule(min_size, accuracy))['correct']
        rows.append(row)
proposals = pd.DataFrame(rows).set_index(['rule', 'accuracy'])
proposals.columns.name = 'min_size'
proposals
```

Each number is correct best results, of 30.

+++

(sec-issue-7632)=
### Issue 7632

The issue is right about the cause: `min_size` must not limit $d$
([](#sec-min-size)). It suggests $0 < d < a$, from section 3 of the paper. That rule
is needed, but it is not enough. On its own it makes the best result worse on the
noisy corpus, because more pixels then vote for a small $b$, and the first bin takes
them ([](#sec-hough-corpus)).

+++

(sec-pr-4999)=
### Pull request 4999

This proposes the rule, the bins and the bin centre together. With `accuracy=1` it
finds the ellipses at `min_size=6`.

It also compares `min_size` with the semi-axis. At `min_size=20` it accepts only
pairs that are at least 40 pixels long, so it cannot find an ellipse shorter than
that. This is a change of meaning, separate from the corrections. A call with the
present meaning needs half the number:

```{code-cell} ipython3
halved = [score(0.02, **pr_4999(min_size / 2, 1))['correct'] for min_size in MIN_SIZES]
print('PR 4999, accuracy=1, min_size halved:', dict(zip(MIN_SIZES, halved)))
```

`detect` starts the bins at 0. The pull request starts them at a whole number. These
are the same bins if `accuracy` is 1.

+++

(sec-pr-8491)=
### Pull request 8491

This corrects the use of `min_size`. The example in the issue is now found at every
`min_size` tested:

```{code-cell} ipython3
rows = [{'min_size': min_size,
         'scikit-image': len(detect(issue_image, threshold=15, **current(min_size, 3))),
         'PR 8491': len(detect(issue_image, threshold=15, **pr_8491(min_size, 3)))}
        for min_size in (4, 8, 9, 11, 16, 20)]
issue_8491 = pd.DataFrame(rows).set_index('min_size')
assert (issue_8491['PR 8491'] > 0).all()
issue_8491
```

The number correct on the corpus no longer depends on `min_size`. But it keeps the
bins in $b^2$. With noise, it is therefore worse than scikit-image at `min_size` 6
and 12. At 20, with `accuracy=3`, it is better: 5 correct, and scikit-image has none.
The effect does not need noise. This is the best $b$ for a clean ellipse
with semi-axes 14 and 7, at 12 angles:

```{code-cell} ipython3
clean = [ellipse_image((44, 44), (21, 22), 14, 7, theta) for theta in angles(12)]
rows = {
    'scikit-image, accuracy=2': current(6, 2),
    'PR 8491, accuracy=2': pr_8491(6, 2),
    'PR 8491, with bins in b, width 1': pr_8491(6, 1) | dict(bins='b', width=1)}
best_b = pd.DataFrame({name: [detect(image, **rule).iloc[0]['b'] for image in clean]
                       for name, rule in rows.items()}).T
best_b.columns = np.rad2deg(angles(12)).round(1)
best_b.columns.name = 'angle'
assert (best_b.loc['PR 8491, accuracy=2'] == 0).any() and (best_b.iloc[2] > 5).all()
best_b.round(1)
```

Now change only its bins, and use the noisy corpus again:

```{code-cell} ipython3
pr_8491_bins = [score(0.02, **(pr_8491(min_size, 1) | dict(bins='b', width=1)))['correct']
                for min_size in MIN_SIZES]
print('PR 8491 with bins in b, width 1:', dict(zip(MIN_SIZES, pr_8491_bins)))
```

The pull request also skips pixels in line with the pair. Those give $b = 0$ if
rounding lets them vote. That is a sound check, but the votes that win are from
pixels *near* the line:

```{code-cell} ipython3
rows = []
for skip in (False, True):
    rule = pr_8491(12, 2) | dict(skip_in_line=skip)
    rows.append({'skip pixels in line': skip, 'correct, of 30': score(0.02, **rule)['correct']})
pd.DataFrame(rows)
```

Two of its new tests use images on which the function must find nothing. The
present function also finds nothing, so these tests do not show the change:

```{code-cell} ipython3
far = np.zeros((45, 45), dtype=int)
far[15, [5, 25]] = 1
far[29, 12:19] = 1
diagonal = np.zeros((30, 30), dtype=int)
diagonal[np.arange(2, 22), np.arange(2, 22)] = 1
print('pixels with d > a:', len(hough_ellipse(far, threshold=4, accuracy=2, max_size=20)),
      '| diagonal line:', len(hough_ellipse(diagonal, threshold=4, accuracy=3)))
```

(sec-cost)=
### What the correction costs

More pixels vote, so more results pass the same threshold. These are the results
per image at `threshold=8` and `min_size=6`:

```{code-cell} ipython3
cost = scores[scores['min_size'] == 6].pivot(
    index='rule', columns='noise', values='results per image').reindex(list(RULES))
cost.round(0)
```

A threshold chosen for the present code is therefore too low for the new rule. A
higher threshold removes most of the extra results. With both changes and 2%
noise:

```{code-cell} ipython3
def sweep(thresholds, **rule):
    """Results per image, and correct best results, for each threshold."""
    counts = np.zeros((len(thresholds), 2))
    for image, truth in corpus(0.02):
        found = detect(image, threshold=min(thresholds), report='lower', **rule)
        right = bool(is_correct(found.iloc[0], truth))
        for row, threshold in enumerate(thresholds):
            n = (found['votes'] > threshold).sum()
            counts[row] += n / 30, right and n > 0
    return pd.DataFrame(counts, columns=['results per image', 'correct best, of 30'],
                        index=pd.Index(thresholds, name='threshold'))


by_threshold = sweep((8, 12, 16, 20, 24, 28), min_length=6)
by_threshold.round(1)
```

The best result is still correct for 29 of 30 images at a threshold of 28.

+++

### The way forward

`skimage` keeps its results, and documents the problem. `skimage2` gets the
correction. Make these changes together:

- a pixel votes if $0 < d \le a$, and `min_size` limits only the pair;
- the bins are equal in $b$, with width `accuracy`;
- $b$ is the centre of the best bin.

The other missing part of the method is separate: `skimage2` can sort the results by votes,
or return one result for each ellipse ([](#sec-removal)). The three corrections do not
need it. Each round after the first counts the votes again, for the pixels that remain.

Do not:

- apply $0 < d < a$ alone ([](#sec-hough-corpus));
- test only on the photograph, where that rule looks sufficient
  ([](#sec-coffee));
- keep old thresholds after the change ([](#sec-cost)).

+++

(sec-workaround)=
### The workaround for `skimage`

The documentation can tell users to select a small `min_size`. That is not
enough with noise: [](#sec-hough-corpus) gives 5 of 30 at `min_size=6` and
`accuracy=2`. Vary `accuracy` too, and use three different sets of noise pixels:

```{code-cell} ipython3
rules = {f'scikit-image, accuracy={k}': current(6, k) for k in (2, 3, 4, 6)}
rules['paper, bin width 1'] = dict(min_length=6)
rows = []
for name, rule in rules.items():
    row = {'rule': name, 'no noise': score(0, **rule)['correct']}
    for seed in range(3):
        row[f'2% noise, seed {seed}'] = score(0.02, seed, **rule)['correct']
    rows.append(row)
workaround = pd.DataFrame(rows).set_index('rule')
workaround
```

Each number is correct best results, of 30, at `min_size=6`. With
`accuracy=4`, the present code is nearly as good as the correction on this corpus.
At 2 it is much worse, and at 6 it is worse again. These values were measured only
for ellipses of this size.

+++

## 6. Summary

| problem | cause | correction | section |
| --- | --- | --- | --- |
| a clear ellipse is lost when `min_size` nears half its length | `min_size` is also a lower limit on $d$ | $0 < d$ | [](#sec-min-size) |
| the semi-axis along the pair is the shorter one | no upper limit on $d$ | $d \le a$ | [](#sec-short-a) |
| false thin ellipses win | bins equal in $b^2$ are wide near $b = 0$ | bins equal in $b$ | [](#sec-thin) |
| $b$ is too small by about half a bin | the lower edge of the bin is returned | return the centre | [](#sec-lower-edge) |
| `a` is shorter than `b` on output | `a` and `b` are exchanged for some angles | do not exchange them | [](#sec-exchange) |
| many results for one ellipse, in no useful order | no best pair, and no removal | sort by votes; or remove pixels and count again | [](#sec-removal) |
| `min_size`, `max_size` and `accuracy` do not mean what the documentation says | mixed lengths, semi-axes and squares | correct the documentation or the code | [](#sec-parameters) |

Limits:

- The corpus has one ellipse in each image, five sizes, and six angles. The
  ellipses are complete, with no gaps. Only the last table uses more than one
  set of noise pixels.
- The rules, and the pull requests, were tested with `detect`, not with their
  compiled code. `detect` differs from the compiled `hough_ellipse` for a few pairs
  in each hundred ([](#sec-hough-helpers)).
- `xie_ji` is our reading of the paper. It takes the pair with the most votes, and the
  paper says the first with enough votes ([](#sec-best-pair)). [](#sec-paper) lists the
  choices that the paper does not settle.
- Not tested: the time that the new rule takes in compiled code.
