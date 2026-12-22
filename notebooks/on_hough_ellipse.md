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
https://github.com/scikit-image/scikit-image/issues/7632 | Reports that `hough_ellipse` uses `min_size` to reject voting points; answered in [](#sec-min-size) and [](#sec-thin)
https://github.com/scikit-image/scikit-image/pull/4999 | Open since 2020; proposes a new voting rule and bins in $b$; [](#sec-hough-corpus) tests these two changes
:::

:::{changelog}
2026-12-22 | claude-code:claude-opus-5-6 | Create workbook
:::

`skimage.transform.hough_ellipse` can fail to find a clear ellipse when
`min_size` is well below the size of that ellipse. It can also return a
"major" axis that is shorter than the "minor" axis. This notebook compares the
code with the paper that it implements [@xie2002new_efficient], finds the cause
of each problem, and tests the candidate fixes. The first problem is reported in
[@skimage7632].

Coordinates are in array order: $i$ runs down the picture and $j$ runs right.
"Length" of an axis means the full length. "Semi-axis" means half of that.

## Setup

```{code-cell} ipython3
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

(sec-hough-helpers)=
## Helpers

`ellipse_image` samples the exact curve and rounds each sample to a pixel. It
does not use `skimage.draw`, so the tests do not depend on another function of
the library.

```{code-cell} ipython3
def ellipse_image(shape, centre, a, b, theta):
    """Image of an ellipse outline; `theta` turns semi-axis `a` from i toward j."""
    t = np.linspace(0, 2 * np.pi, 2000, endpoint=False)
    u, v = a * np.cos(t), b * np.sin(t)
    i = centre[0] + u * np.cos(theta) - v * np.sin(theta)
    j = centre[1] + u * np.sin(theta) + v * np.cos(theta)
    image = np.zeros(shape, dtype=bool)
    image[np.floor(i + 0.5).astype(int), np.floor(j + 0.5).astype(int)] = True
    return image
```

`detect` is a NumPy copy of the algorithm, in which the voting rule and the
bins are arguments:

- `min_length`: least distance between the two points of a pair;
- `d_min`: a voting point must be further than this from the centre;
- `inside`: if true, a voting point must also be nearer to the centre than `a`;
- `bins`: `'b2'` for equal bins in $b^2$, `'b'` for equal bins in $b$;
- `width`: width of a bin, in units of $b^2$ or $b$.

```{code-cell} ipython3
def pair_votes(points, first, second):
    """Semi-axis a, distances d, and squared semi-axes b2, for each pair."""
    p, q = points[first], points[second]
    a = 0.5 * np.sqrt(((p - q)[:, ::-1] ** 2).sum(1))[:, None]
    centre = 0.5 * (p + q)
    di, dj = (points[:, k] - centre[:, k, None] for k in (0, 1))
    d = np.sqrt(dj * dj + di * di)
    ei, ej = (points[:, k] - p[:, k, None] for k in (0, 1))
    with np.errstate(all='ignore'):
        # The same order of operations as the compiled code.
        cos2 = ((a * a + d * d - ej * ej - ei * ei) / (2 * a * d)) ** 2
        k = a * a - d * d * cos2
        b2 = np.where((k > 0) & (cos2 < 1), a * a * d * d * (1 - cos2) / k, np.nan)
    return a, d, b2


def detect(image, *, min_length, d_min, inside, bins, width,
           max_b=None, threshold=0, chunk=2000):
    """Table of detected ellipses, most votes first."""
    points = np.argwhere(image).astype(float)
    if max_b is None:
        max_b = np.round(0.5 * min(image.shape))
    first, second = np.tril_indices(len(points), -1)
    step = points[first] - points[second]
    long_enough = 0.5 * np.hypot(*step.T) > 0.5 * min_length
    first, second, step = first[long_enough], second[long_enough], step[long_enough]
    n_bins = int((max_b**2 if bins == 'b2' else max_b) / width) + 1
    votes, lower_edge = np.zeros((2, len(first)))
    for start in range(0, len(first), chunk):
        part = slice(start, start + chunk)
        a, d, b2 = pair_votes(points, first[part], second[part])
        ok = (d > d_min) & (b2 <= max_b**2)
        if inside:
            ok &= d < a
        row, col = np.nonzero(ok)
        value = b2[row, col] if bins == 'b2' else np.sqrt(b2[row, col])
        hist = np.bincount(row * n_bins + (value / width).astype(int),
                           minlength=len(a) * n_bins).reshape(-1, n_bins)
        votes[part] = hist.max(1)
        lower_edge[part] = hist.argmax(1) * width
    centre = 0.5 * (points[first] + points[second])
    found = pd.DataFrame({
        'pair': np.arange(len(first)), 'votes': votes.astype(int), 'ci': centre[:, 0], 'cj': centre[:, 1],
        'a': 0.5 * np.hypot(*step.T),
        'b': np.sqrt(lower_edge) if bins == 'b2' else lower_edge,
        'theta': np.arctan2(step[:, 1], step[:, 0])})
    found = found[found['votes'] > threshold]
    return found.sort_values('votes', ascending=False, kind='stable',
                             ignore_index=True)


def current(min_size, accuracy):
    """Arguments of `detect` that copy the present `hough_ellipse`."""
    return dict(min_length=min_size, d_min=min_size, inside=False,
                bins='b2', width=accuracy**2)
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

(sec-method)=
## 1. The method

An ellipse has five parameters: two for the centre, two semi-axes, and an
angle. A plain [Hough transform](https://en.wikipedia.org/wiki/Hough_transform)
needs a five-dimensional array of votes. Xie and Ji use one dimension.

1. Take a pair of edge points. Assume that they are the two ends of the major
   axis. The pair gives the centre, the semi-axis $a$, and the angle.
2. Only the other semi-axis, $b$, is unknown. Each third point gives one value
   of $b$. That is its vote.
3. If many points vote for the same $b$, there is an ellipse.

The pair is the black line, and the third point is the large dot:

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

For a third point at distance $d$ from the centre, let $\tau$ be the angle
between the direction to the point and the axis of the pair. The coordinates of
the point along and across that axis are $u = d\cos\tau$ and $v = d\sin\tau$.
The point is on the ellipse if $u^2/a^2 + v^2/b^2 = 1$. Solve for $b^2$:

```{code-cell} ipython3
a_, b_, d_, tau = sp.symbols('a b d tau', positive=True)
u_, v_ = d_ * sp.cos(tau), d_ * sp.sin(tau)
b2_solved = sp.solve(sp.Eq(u_**2 / a_**2 + v_**2 / b_**2, 1), b_**2)[0]
# Equation 5 of the paper.
b2_paper = a_**2 * d_**2 * sp.sin(tau)**2 / (a_**2 - d_**2 * sp.cos(tau)**2)
assert sp.simplify(b2_solved - b2_paper) == 0
b2_paper
```

The same formula shows when $b$ is shorter than $a$:

```{code-cell} ipython3
gap = a_**2 * (d_**2 - a_**2) / (a_**2 - d_**2 * sp.cos(tau)**2)
assert sp.simplify(b2_paper - a_**2 - gap) == 0
gap
```

This is $b^2 - a^2$. The code requires the denominator to be positive, so the
sign is that of $d - a$. A point votes for $b < a$ exactly when $d < a$.

(sec-paper)=
## 2. The paper and the code

The paper gives two conditions on $d$, in different places:

- Section 3: the distance from the third point to the centre "should be less
  than" the distance from either end of the pair to the centre. That is
  $d < a$.
- Step 6 of the procedure: the distance must be "greater than the required
  least distance for a pair of pixels to be considered". Step 4 uses almost the
  same words for the distance between the two points of the pair.

| | paper | `hough_ellipse` |
| --- | --- | --- |
| least distance between the pair | step 4 | `min_size` |
| least $d$ | step 6 | `min_size` |
| greatest $d$ | $a$ (section 3) | none |
| what the votes count | the length of the minor axis (step 8) | $b^2$ |
| after a detection | remove its pixels (step 12) | nothing |

The code is a literal reading of step 6, in which the two least distances are
the same number. The paper does not say that they must be equal, or how to
select them. So the paper alone does not show that the code is wrong. The
documentation does: it says that `min_size` is the "minimal major axis length",
and [](#sec-min-size) shows an ellipse that is lost although it is longer than
`min_size`.

### What the parameters measure

`min_size` is compared with the full length of the pair, and with $d$, which is
a radius. The documentation says "minimal major axis length". Its notes say that
points must be "at least half of `min_size` apart". Look at
the shortest pair that the algorithm uses, on an ellipse with semi-axes 14
and 7:

```{code-cell} ipython3
image = ellipse_image((44, 48), (21, 23), 14, 7, 0.3)
rows = []
for min_size in (4, 6, 8):
    found = detect(image, **current(min_size, 1))
    rows.append({'min_size': min_size,
                 'shortest pair used (full length)': 2 * found['a'].min()})
pd.DataFrame(rows).round(2)
```

The shortest pair is longer than `min_size`, not half of it. The note is wrong.

`max_size` is documented as the "maximal minor axis length". The code compares
it with the semi-axis:

```{code-cell} ipython3
result = hough_ellipse(image, threshold=4, min_size=4, max_size=8)
shorter_axis = 2 * np.minimum(result['a'], result['b'])
assert shorter_axis.max() > 8
print('max_size=8; greatest full length of the shorter axis:', shorter_axis.max().round(2))
```

`accuracy` is documented as the "bin size on the minor axis". The code uses bins
of width $w$ = `accuracy ** 2` in $b^2$. Because $d(b^2) = 2b\,db$, the width in
$b$ is about $w / 2b$. It is large near $b = 0$:

```{code-cell} ipython3
accuracy = 2
edges = np.sqrt(accuracy**2 * np.arange(200))
lower = np.array([0, 2, 4, 7, 14, 20])
index = np.searchsorted(edges, lower, side='right') - 1
widths = pd.DataFrame({'b': lower, 'width of its bin, in b': np.diff(edges)[index]})
widths.round(2)
```

(sec-min-size)=
## 3. `min_size` rejects the voters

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

`min_size` has two uses in the code: the least length of the pair, and the least
$d$ of a voting point. Give each its own value:

```{code-cell} ipython3
rows = []
for min_length in (4, 9, 22):
    for d_min in (4, 9):
        found = detect(issue_image, threshold=15, min_length=min_length, d_min=d_min,
                       inside=False, bins='b2', width=9)
        rows.append({'least length of pair': min_length, 'least d': d_min,
                     'ellipses found': len(found)})
two_uses = pd.DataFrame(rows)
assert ((two_uses['ellipses found'] > 0) == (two_uses['least d'] == 4)).all()
two_uses
```

The limit on the pair does no harm, even at 22. The limit on $d$ loses the
ellipse. The points of the ellipse nearest to the centre are the ends of the
minor axis. For the point $(a \cos t, b \sin t)$ of the ellipse:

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

The black line is the pair. The dashed circle has radius `min_size`. Points
inside it may not vote. When `min_size` reaches $a$, which is half the length of
the ellipse, no point of the exact ellipse is left. The six points at
`min_size=12` are there because the outline is rounded to pixels.

(sec-short-a)=
## 4. The "major" axis can be the shorter one

The code has no upper limit on $d$. By [](#sec-method), a point with $d > a$
votes for $b > a$. Count the results with $b > a$, for one ellipse at 12
angles, with $a$ the semi-axis along the pair:

```{code-cell} ipython3
def angles(n):
    """n angles, evenly spaced over a half turn, that avoid the image axes."""
    return -np.pi / 2 + np.pi * (np.arange(n) + 0.5) / n


rows = []
for inside in (False, True):
    found = pd.concat([
        detect(ellipse_image((44, 44), (21, 22), 12, 7, theta), threshold=4,
               **(current(8, 2) | dict(inside=inside))) for theta in angles(12)])
    rows.append({'voting points': 'd > min_size' + (' and d < a' if inside else ''),
                 'results': len(found), 'b > a': (found['b'] > found['a']).sum()})
longer_b = pd.DataFrame(rows)
assert longer_b['b > a'].iloc[0] > 0 and longer_b['b > a'].iloc[1] == 0
longer_b
```

With $d < a$ there are none, as the algebra requires.

This is separate from another effect. The compiled code exchanges `a` and `b` on
output if the angle of the pair is negative, to suit
`skimage.draw.ellipse_perimeter`. The table in [](#sec-hough-helpers) gives the
fraction of pairs.
A user sees both effects together:

```{code-cell} ipython3
shorter = total = 0
for theta in angles(12):
    result = hough_ellipse(ellipse_image((44, 44), (21, 22), 12, 7, theta),
                           threshold=4, accuracy=2, min_size=8)
    shorter += (result['a'] < result['b']).sum()
    total += len(result)
print(f'hough_ellipse: a < b in {shorter} of {total} results')
```

(sec-thin)=
## 5. The rule in the issue is not enough

[@skimage7632] suggests $0 < d < a$. Apply it, and change nothing else. The image
has an ellipse with semi-axes 14 and 7:

```{code-cell} ipython3
fix_rule = dict(d_min=0, inside=True)
thin_image = ellipse_image((44, 44), (21, 22), 14, 7, angles(12)[4])
old_bins = detect(thin_image, min_length=6, bins='b2', width=4, **fix_rule)
old_bins.head(3).round(2)
```

The best result is wrong: $b$ is 0. Compare the votes for this pair with the
votes for the pair nearest to the true axis:

```{code-cell} ipython3
def votes_for(image, result, width):
    """Values of b that the points with 0 < d < a give, for the pair in `result`."""
    points = np.argwhere(image).astype(float)
    along = result['a'] * np.array([np.cos(result['theta']), np.sin(result['theta'])])
    ends = np.array([result['ci'], result['cj']]) + np.array([[1], [-1]]) * along
    index = [np.flatnonzero(np.abs(points - end).max(1) < 1e-6)[0] for end in ends]
    a, d, b2 = pair_votes(points, index[:1], index[1:])
    return np.sqrt(b2[(d > 0) & (d < a) & np.isfinite(b2)])


def nearest_true(found, a, b, theta):
    """The result with most votes that has the true semi-axes."""
    turn = np.abs((found['theta'] - theta + np.pi / 2) % np.pi - np.pi / 2)
    return found[(np.abs(found['a'] - a) < 1.5) & (np.abs(found['b'] - b) < 1.5)
                 & (turn < 0.15)].iloc[0]


true_pair = nearest_true(old_bins, 14, 7, angles(12)[4])
false_pair = old_bins.iloc[0]
assert false_pair['b'] < 2 and false_pair['votes'] > true_pair['votes']

b_edges = np.sqrt(4.0 * np.arange(58))
fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.1), width_ratios=(1, 1.4, 1.4))
points = np.argwhere(thin_image)
axes[0].scatter(points[:, 1], points[:, 0], s=7, marker='s', color=GRID)
for pair, colour, name in ((true_pair, C_ONE, 'true pair'), (false_pair, C_TWO, 'false pair')):
    along = pair['a'] * np.array([np.cos(pair['theta']), np.sin(pair['theta'])])
    axes[0].plot(pair['cj'] + along[1] * np.array([-1, 1]),
                 pair['ci'] + along[0] * np.array([-1, 1]), color=colour, linewidth=2)
axes[0].set(aspect='equal', xticks=[], yticks=[], title='the two pairs')
axes[0].invert_yaxis()
for spine in axes[0].spines.values():
    spine.set_visible(False)
for ax, pair, colour, name in ((axes[1], true_pair, C_ONE, 'true pair'),
                               (axes[2], false_pair, C_TWO, 'false pair')):
    counts, _ = np.histogram(votes_for(thin_image, pair, 4), bins=b_edges)
    ax.stairs(counts, b_edges, fill=True, color=colour, edgecolor='white')
    ax.set(xlabel='b (pixels)', xlim=(0, 15),
           ylim=(0, false_pair['votes'] * 1.15),
           title=f'{name}: most votes in one bin, {counts.max()}')
axes[1].set_ylabel('votes')
fig.tight_layout()
```

Each bar has the width of its bin. The true pair gets votes near $b = 7$, where
the bins are narrow, and pixel rounding spreads the votes over many bins. The
false pair joins two points on nearly the same side of the ellipse. The points
between them are close to the line, so they vote for a small $b$. The first bin,
from 0 to 2, takes them all.

(sec-uniform)=
### Is it the shape of the bins, or their width?

Bins in $b$ of width 1 are also wider at $b = 7$ than the present bins there. To
separate the two effects, keep the rule $0 < d < a$, and vary the width of each
kind of bin. Each row counts correct best results, for the ellipses of
[](#sec-hough-corpus) with 2% noise pixels:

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
        found = detect(image, threshold=8, **rule)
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

```{code-cell} ipython3
rows = []
for bins, bin_widths in (('b2', (1, 4, 9, 16, 25)), ('b', (0.25, 0.5, 1, 1.5, 2))):
    for width in bin_widths:
        counts = score(0.02, min_length=12, bins=bins, width=width, **fix_rule)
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
first bin is 4 wide, twice the width of the first bin in the figure above. Wider bins in $b^2$ help,
but the best here is 17 of 30. Bins in $b$ can also be too wide: width 2 gives
17.

(sec-hough-corpus)=
## 6. Four rules on the same images

The corpus has 5 ellipses at 6 angles, without noise and with 2% of all pixels
set at random. The rules combine two choices. The bins are the present ones with
`accuracy=2`, or bins of width 1 in $b$:

```{code-cell} ipython3
RULES = {
    'current': (False, 'b2'),
    'rule of the issue': (True, 'b2'),
    'bins in b': (False, 'b'),
    'both changes': (True, 'b'),
}
MIN_SIZES = (6, 12, 20)

rows = []
for noise in (0, 0.02):
    for name, (new_rule, bins) in RULES.items():
        for min_size in MIN_SIZES:
            limits = fix_rule if new_rule else dict(d_min=min_size, inside=False)
            counts = score(
                noise, min_length=min_size, bins=bins,
                width=4 if bins == 'b2' else 1, **limits)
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
styles = {'current': (MUTED, 'o', '-'), 'rule of the issue': (C_TWO, 's', '-'),
          'bins in b': (C_THREE, '^', '--'), 'both changes': (C_ONE, 'D', '-')}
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

- The current rule finds nothing correct at `min_size=20`. With noise, it is
  also poor at 6 and 12: 5 and 10 of 30.
- The rule of the issue, alone, is worse than the current rule at 6 and 12.
- Bins in $b$, alone, correct the results at `min_size=6`, but not at 12 or 20.
- With both changes, `min_size` has no effect on the number correct.

Now look at the wrong best results. Count those with $b = 0$, which means that
the most votes are in the first bin:

```{code-cell} ipython3
wrong = scores.groupby(['noise', 'rule'])[['wrong', 'wrong_b0']].sum()
wrong = wrong.reindex(list(RULES), level='rule')
wrong.rename(columns={'wrong': 'wrong best results', 'wrong_b0': 'of these, b = 0'})
```

Each row covers the three values of `min_size`, so 90 images. With noise, the
first bin wins in all 90 wrong results for the rule of the issue, and in 42 of 47
for the current rule. It wins in none of the wrong results for bins in $b$. The
wide first bin is therefore a problem for the current rule too.

(sec-coffee)=
## 7. A photograph

The gallery finds the rim of a cup with `min_size=100`:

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
photo_args = dict(min_length=100, max_b=120, threshold=250)
photo_found = {
    'current': detect(edges_photo, d_min=100, inside=False, bins='b2', width=400,
                      **photo_args),
    'rule of the issue': detect(edges_photo, bins='b2', width=400, **fix_rule,
                                **photo_args),
    'both changes': detect(edges_photo, bins='b', width=2, **fix_rule, **photo_args)}
photo_best = pd.DataFrame({k: v.iloc[0] for k, v in photo_found.items()}).T
assert abs(photo_best.loc['current', 'votes'] - gallery['accumulator'].max()) <= 1
photo_best['results'] = [len(v) for v in photo_found.values()]
photo_best['pairs with b > a'] = [(v['b'] > v['a']).sum() for v in photo_found.values()]
photo_best.round(2)
```

All three find the same rim. The current rule finds it from a pair on the
*minor* axis, in all 7 results. The paper allows this, but it is not what the
documentation says. The other two find it from the major axis, with more votes.

The rule of the issue works here without a change of bins. With `accuracy=20`,
the bins are 400 wide in $b^2$, and the ellipse is large.

```{code-cell} ipython3
fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.9))
points = np.argwhere(edges_photo)
for ax, name, d_min in zip(axes, ('current', 'both changes'), (100, 0)):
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

(sec-cost)=
## 8. What the fix costs

More points vote, so more results pass the same threshold. These are the results
per image at `threshold=8` and `min_size=6`:

```{code-cell} ipython3
cost = scores[scores['min_size'] == 6].pivot(
    index='rule', columns='noise', values='results per image').reindex(list(RULES))
cost.round(0)
```

A threshold chosen for the current code is therefore too low for the new rule. A
higher threshold removes most of the extra results. With both changes and 2%
noise:

```{code-cell} ipython3
def sweep(thresholds, **rule):
    """Results per image, and correct best results, for each threshold."""
    counts = np.zeros((len(thresholds), 2))
    for image, truth in corpus(0.02):
        found = detect(image, threshold=min(thresholds), **rule)
        right = bool(is_correct(found.iloc[0], truth))
        for row, threshold in enumerate(thresholds):
            n = (found['votes'] > threshold).sum()
            counts[row] += n / 30, right and n > 0
    return pd.DataFrame(counts, columns=['results per image', 'correct best, of 30'],
                        index=pd.Index(thresholds, name='threshold'))


by_threshold = sweep((8, 12, 16, 20, 24, 28), min_length=6, bins='b', width=1, **fix_rule)
by_threshold.round(1)
```

The best result is still correct for 29 of 30 images at a threshold of 28.

(sec-ways)=
## 9. Ways forward

`skimage` keeps its results, and documents the problem. `skimage2` gets the fix.

### The fix, for `skimage2`

Make both changes together:

- a point votes if $0 < d < a$, and `min_size` limits only the pair;
- the bins are equal in $b$, with width `accuracy`.

[@skimage4999] proposes both. It also compares `min_size` with the semi-axis
$a$, not the full length. That is a separate change of meaning.

### The workaround, for `skimage`

The documentation can tell users to select a small `min_size`. That is not
enough with noise: [](#sec-hough-corpus) gives 5 of 30 at `min_size=6` and
`accuracy=2`. Vary `accuracy` too, and use three different sets of noise pixels:

```{code-cell} ipython3
rules = {f'current, accuracy={k}': current(6, k) for k in (2, 3, 4, 5, 6)}
rules['both changes, width 1'] = dict(min_length=6, bins='b', width=1, **fix_rule)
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
`accuracy=4`, the current code is nearly as good as the fix on this corpus. At
2 it is much worse, and at 6 it is worse again. These values were measured only
for ellipses of this size.

## 10. What not to do

- Do not apply $0 < d < a$ alone. On the corpus, at `min_size` 6 and 12,
  it is worse than the current code ([](#sec-hough-corpus)).
- Do not test only on the photograph. There, $0 < d < a$ looks
  sufficient ([](#sec-coffee)).
- Do not keep old thresholds after the change ([](#sec-cost)).

## 11. Summary

| problem | cause | fix | section |
| --- | --- | --- | --- |
| a clear ellipse is lost when `min_size` nears half its length | `min_size` is also a lower limit on $d$ | $0 < d$ | [](#sec-min-size) |
| the semi-axis along the pair is the shorter one | no upper limit on $d$ | $d < a$ | [](#sec-short-a) |
| false thin ellipses win | bins equal in $b^2$ are wide near $b = 0$ | bins equal in $b$ | [](#sec-thin) |
| `min_size`, `max_size` and `accuracy` do not mean what the documentation says | mixed lengths, semi-axes and squares | correct the documentation or the code | [](#sec-paper) |

Limits:

- The corpus has one ellipse in each image, five sizes, and six angles. The
  ellipses are complete, with no gaps. Only the last table uses more than one
  set of noise pixels.
- The rules were tested with `detect`, which differs from the compiled function
  for a few pairs in each hundred ([](#sec-hough-helpers)).
- `detect` returns the lower edge of the best bin as $b$, as the compiled code
  does. Another choice, such as the centre of the bin, was not tested.
- Not tested: the time that the new rule takes in compiled code, images with
  more than one ellipse, and step 12 of the paper, which removes the pixels of
  each ellipse that it finds.
