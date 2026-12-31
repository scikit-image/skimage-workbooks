---
title: 'The test images of Xie and Ji'
date: '2026-12-31'
bibliography:
  - ../library.bib
kernelspec:
  display_name: Python 3 (ipykernel)
  language: python
  name: python3
---

:::{changelog}
2026-12-31 | claude-code:claude-opus-5-6 | Create workbook
:::

Xie and Ji [@xie2002new_efficient] test their method on six synthetic images. Their
Figure 2 shows the images, and their Table 1 gives the true and the detected
ellipses. This notebook draws the images again, and asks whether the method gives
the same table. [](./on_hough_ellipse.md) explains the method.

Coordinates here are those of the paper: $x$ is the column, $y$ is the row, and
$\alpha$ is in degrees, from $x$ toward $y$.

+++

## Setup

```{code-cell} ipython3
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import xie_ji_figures as xjf
```

```{code-cell} ipython3
# The "Detected" rows of Table 1: x0, y0, alpha, a, b.
COLUMNS = ['x0', 'y0', 'alpha', 'a', 'b']
DETECTED = {
    'a': [(99.5, 124.5, 60.2, 99.7, 51)],
    'b': [(149.5, 122, 54.8, 56.3, 37)],
    'c': [(130, 101.5, 119.6, 70.8, 56)],
    'd': [(100, 120, 59.5, 39.4, 30), (150, 100, 135, 69.3, 40)],
    'e': [(100, 120, 59.5, 39.4, 30), (150, 100, 135, 69.3, 40), (125, 125, 90, 99, 50)],
    'f': [(100, 100, 31, 29.2, 20), (120, 150, 45, 49.5, 30), (150, 120, 90, 59, 30),
          (120, 150, 45, 69.3, 45), (150, 150, 120.1, 79.8, 50)],
}
```

(sec-xj-images)=
## 1. The images

The code is in `xie_ji_figures.py`:

:::{literalinclude} xie_ji_figures.py
:start-at: def offsets
:end-before: def compare
:::

```{code-cell} ipython3
images = {name: xjf.figure_2(name, rng=0) for name in 'abcdef'}

fig, axes = plt.subplots(2, 3, figsize=(8.4, 5.9))
for ax, (name, image) in zip(axes.flat, images.items()):
    ax.imshow(image, cmap='gray', interpolation='nearest')
    ax.set(xticks=[], yticks=[], title=f'{name}: {image.sum()} pixels')
fig.tight_layout()
```

### How close they are

The PDF of the paper holds each image at its full size, 256 by 256. We compared our
images with those, pixel by pixel. We do not copy the paper here, so this notebook
does not run the comparison. To run it, use
`python xie_ji_figures.py path/to/paper.pdf`. It gave:

| figure | pixels in the paper | our pixels | in both |
| --- | --- | --- | --- |
| a | 522 | 522 | 522 |
| d | 641 | 643 | 641 |
| e | 1156 | 1157 | 1155 |
| f | 1648 | 1650 | 1647 |

- **Figures a, d, e and f** use the "Actual" parameters of the table. The points are
  half a degree apart. The offset of each point from the centre is truncated toward
  zero. We found this rule by trying others; figure a then agrees in every pixel.
  The few differences in the others are at offsets that are whole numbers in exact
  arithmetic, where rounding decides the pixel.
- **The separate pixels** in these four figures have a regular pattern. The paper does
  not mention them.
- **Figures b and c** do not follow this rule. We measured their ellipses from the
  figures. About 80% of our ellipse pixels are in the paper, and none is more than 1
  pixel away. The line in b is also measured. The noise in c is random: only the
  number of noise pixels, 329, is from the paper.
- **The table and figure b do not agree.** The table gives $y_0 = 125$ as the actual
  centre. In the figure it is about 122.1. The detected value, 122.0, agrees with the
  figure. So 125 is probably a misprint.

+++

(sec-xj-method)=
## 2. The method

`all_votes` finds the best $b$ for every pair of pixels that is longer than
`least_pair`. A third pixel votes if it is nearer to the centre than the ends of the
pair. The bins are 1 pixel wide. The result gives the *upper* edge of the best bin,
for a reason given in [](#sec-xj-pairs).

```{code-cell} ipython3
def all_votes(points, least_pair=50, least_b=0):
    """Array with a row for each pair: votes, x0, y0, alpha, a, b."""
    points = points.astype(float)

    def pairs_from(index):
        """Rows for the pairs of one pixel with each later pixel."""
        second = points[index + 1:]
        step = second - points[index]
        a2 = (step ** 2).sum(1) / 4
        keep = a2 > (least_pair / 2) ** 2
        second, step, a2 = second[keep], step[keep], a2[keep]
        a = np.sqrt(a2)
        centre = (second + points[index]) / 2
        # u is the distance along the axis; d is the distance from the centre.
        axis = step / (2 * a[:, None])
        u = axis @ points.T - (axis * centre).sum(1)[:, None]
        d2 = ((points ** 2).sum(1) - 2 * centre @ points.T
              + (centre ** 2).sum(1)[:, None])
        row, col = np.nonzero(d2 < a2[:, None] - 1e-6)
        u2 = u[row, col] ** 2
        # Equation 5 of the paper, with d^2 sin^2(tau) = d^2 - u^2.
        b = np.sqrt(np.maximum(a2[row] * (d2[row, col] - u2), 0) / (a2[row] - u2))
        votes = b > max(least_b, 1e-3)
        n_bins = int(a.max(initial=0)) + 2
        # The small number keeps a whole-number b in the bin that it starts.
        hist = np.bincount(row[votes] * n_bins + (b[votes] + 1e-9).astype(int),
                           minlength=len(second) * n_bins).reshape(-1, n_bins)
        alpha = np.rad2deg(np.arctan2(step[:, 1], step[:, 0])) % 180
        return np.column_stack([hist.max(1), centre, alpha, a, hist.argmax(1) + 1])

    with ThreadPoolExecutor(4) as pool:
        return np.concatenate(list(pool.map(pairs_from, range(len(points) - 1))))


def most_votes(table):
    """The row with the most votes."""
    return table[table[:, 0].argmax()]


def remove(points, found, distance):
    """The points that are further than `distance` from the ellipse in `found`."""
    _, x0, y0, alpha, a, b = found
    x, y = xjf.offsets(alpha, a, b, 1000)
    apart = np.hypot(points[:, 0, None] - x0 - x, points[:, 1, None] - y0 - y)
    return points[apart.min(1) > distance]


def find(points, n, distance, table=None, **limits):
    """The best ellipse, n times; remove its pixels each time."""
    found = []
    for _ in range(n):
        if table is None:
            table = all_votes(points, **limits)
        found.append(most_votes(table))
        points = remove(points, found[-1], distance)
        table = None
    return np.array(found)
```

This differs from the steps in the paper in one way: it takes the pair with the *most*
votes, not the first pair with enough votes. [](#sec-xj-first) shows why. The caller
gives the number of ellipses.

Calculate the votes for all pairs in each image once, for use below:

```{code-cell} ipython3
points = {name: np.argwhere(image)[:, ::-1] for name, image in images.items()}
votes = {name: all_votes(p) for name, p in points.items()}
pd.Series({name: len(v) for name, v in votes.items()}, name='pairs')
```

(sec-xj-pairs)=
## 3. The table gives pixel pairs

Each detected row is a pair of pixels, so $2x_0$, $2y_0$ and the steps between the two
pixels are whole numbers. The table gives $\alpha$ and $a$ to one decimal place. List
the pairs that round to each row, and see if both ends are pixels in our image:

```{code-cell} ipython3
def pairs_for(row):
    """Pairs of whole-number pixels that round to `row` of Table 1."""
    x0, y0, alpha, a, _ = row
    dx, dy = np.meshgrid(np.arange(-200, 201), np.arange(0, 201))
    fits = ((np.abs(np.hypot(dx, dy) / 2 - a) < 0.0501)
            & (np.abs(np.rad2deg(np.arctan2(dy, dx)) - alpha) < 0.0501)
            & ((2 * x0 - dx) % 2 == 0) & ((2 * y0 - dy) % 2 == 0))
    step = np.column_stack([dx[fits], dy[fits]])
    return (np.array([x0, y0]) + np.array([[-0.5], [0.5]])[:, None] * step).astype(int)


rows = []
for name, detected in DETECTED.items():
    for row in detected:
        ends = pairs_for(row)
        assert ends.shape[1] == 1
        (first,), (second,) = ends
        table = votes[name]
        same = (np.abs(table[:, 1:3] - row[:2]) < 0.01).all(1) & (
            np.abs(table[:, 3:5] - row[2:4]) < 0.0501).all(1)
        rows.append({'figure': name, 'first end': tuple(first.tolist()),
                     'second end': tuple(second.tolist()),
                     'both in our image': bool(images[name][ends[..., 1], ends[..., 0]].all()),
                     'votes': int(table[same, 0].max()) if same.any() else None,
                     'our b': table[same, 5].max() if same.any() else None,
                     'b in Table 1': row[4]})
pair_table = pd.DataFrame(rows).set_index('figure')
in_def = pair_table.loc[list('def')]
assert in_def['both in our image'].all() and (in_def['our b'] == in_def['b in Table 1']).all()
pair_table
```

- Exactly one pair fits each row.
- For figures d, e and f, both ends are pixels in our image, in all ten rows. The
  $b$ in the table is the upper edge of our best bin, in all ten.
- For figures b and c, both ends are in our image too, but the $b$ in the table is the
  *lower* edge of our best bin. We do not know why these differ.
- In figure a, one end is not a pixel in our image. Our image agrees with the printed
  figure in every pixel, so this row is not from the printed figure.

+++

(sec-xj-results)=
## 4. Our results and Table 1

Now find the ellipses, without the table. The paper does not say which pixels are "on" a
detected ellipse. Here they are those within 0.75 pixels; the next section tries other
distances. In figure b, ignore votes for $b < 5$, for a reason given below.

```{code-cell} ipython3
def matches(found, row):
    """Which values in `found` round to those in a row of Table 1."""
    return np.abs(found[1:] - np.array(row)) < 0.0501


def nearest(found, row):
    """The result with the centre and semi-axes nearest to `row`."""
    use = [1, 2, 4, 5]
    return found[np.abs(found[:, use] - np.array(row)[[0, 1, 3, 4]]).sum(1).argmin()]


rows = []
n_exact = 0
for name, detected in DETECTED.items():
    limits = dict(least_b=5) if name == 'b' else {}
    found = find(points[name], len(detected), 0.75,
                 table=None if limits else votes[name], **limits)
    for actual, row in zip(xjf.ACTUAL[name], detected):
        ours = nearest(found, row)
        same = matches(ours, row).all()
        n_exact += same and name in 'def'
        for source, values in (('actual', actual), ('detected, paper', row),
                               ('detected, here', ours[1:].round(1))):
            rows.append(dict(zip(COLUMNS, values)) | {
                'figure': name, 'row': source,
                'same as paper': ('yes' if same else 'no') if 'here' in source else ''})
results = pd.DataFrame(rows).set_index(['figure', 'row'])
assert n_exact == 10
results
```

**Figures d, e and f:** all ten rows agree with the paper, in all five values.

**Figure a:** our result is nearer to the actual ellipse than that in the paper. By
[](#sec-xj-pairs), the paper's row cannot come from the printed figure.

**Figure b:** the centre, $\alpha$ and $a$ agree. Only $b$ differs, by 1: the paper gives
the lower edge of the bin here.

**Figure c:** all values are within 1 of those in the paper. The pair in the paper is also
in our image, but another pair has a few more votes. Our ellipse and noise are not
exactly those of the figure.

+++

### The line in figure b

Without the limit on $b$, the best result in figure b is the line:

```{code-cell} ipython3
pd.DataFrame([most_votes(votes['b'])], columns=['votes'] + COLUMNS).round(1)
```

The pixels of a line vote for an ellipse with $b$ near 0. The paper says that there were
no false detections, but does not say how it avoids this one.

+++

### The errors in $a$

In the paper, the detected $a$ in figures d, e and f is always less than the actual $a$,
by 0.2 to 1.0. The drawing explains most of this. One end of the major axis is at the
offset $(a \cos\alpha, a \sin\alpha)$ from the centre, and the drawing truncates that
to a pixel. Compare the distance to that pixel with the detected $a$:

```{code-cell} ipython3
rows = []
for name in 'def':
    for actual, row in zip(xjf.ACTUAL[name], DETECTED[name]):
        alpha, a = np.deg2rad(actual[2]), actual[3]
        end = a * np.array([np.cos(alpha), np.sin(alpha)])
        # Rounding first keeps offsets that are whole numbers.
        end = np.trunc(end.round(9))
        rows.append({'figure': name, 'alpha': actual[2], 'actual a': a,
                     'distance to drawn end': np.hypot(*end), 'detected a, paper': row[3]})
ends = pd.DataFrame(rows).set_index('figure')
ends['same'] = (ends['distance to drawn end'] - ends['detected a, paper']).abs() < 0.0501
assert (ends['same'] == (ends['alpha'] != 90)).all()
ends.round(2)
```

They are the same in eight of ten rows. So those errors are from the drawing, and not
from the method. In the other two rows the axis is vertical, and the best pair is 1
pixel shorter at each end than the drawn axis.

+++

(sec-xj-open)=
## 5. Choices that the paper does not give

+++

### The distance for removal

Count the rows that agree with the paper, for figures d, e and f:

```{code-cell} ipython3
rows = []
for distance in (0.5, 0.75, 1, 1.5, 2):
    row = {'distance': distance}
    for name in 'def':
        found = find(points[name], len(DETECTED[name]), distance, table=votes[name])
        row[name] = sum(any(matches(f, r).all() for f in found) for r in DETECTED[name])
    rows.append(row)
by_distance = pd.DataFrame(rows).set_index('distance')
by_distance['all, of 10'] = by_distance.sum(axis=1)
assert by_distance.loc[0.75, 'all, of 10'] == 10
by_distance
```

We selected 0.75 because it gives all ten. That is not evidence that the authors used it.
At larger distances, removal takes pixels that a smaller ellipse shares with one found
earlier.

This one needs no choice of distance. Remove nothing, and take the pair with the most
votes near each actual ellipse:

```{code-cell} ipython3
def best_near(table, actual):
    """The row with most votes that is near an actual ellipse."""
    x0, y0, alpha, a, b = actual
    turn = np.abs((table[:, 3] - alpha + 90) % 180 - 90)
    near = ((np.hypot(table[:, 1] - x0, table[:, 2] - y0) < 6) & (turn < 12)
            & (np.abs(table[:, 4] - a) < 6) & (np.abs(table[:, 5] - b) < 6))
    return most_votes(table[near])


agree = [matches(best_near(votes[name], actual), row).all()
         for name in 'def' for actual, row in zip(xjf.ACTUAL[name], DETECTED[name])]
assert all(agree)
print(f'{sum(agree)} of {len(agree)} rows agree with the paper')
```

(sec-xj-first)=
### The first pair, or the best pair?

The steps in the paper accept the *first* pair with more votes than a threshold. Do that
for figure d, for pixels in raster order. The smaller ellipse gets at most 128 votes, so a
threshold must be less than that to find both:

```{code-cell} ipython3
def find_first(points, threshold, table, distance=0.75, most=6):
    """The first pair with more than `threshold` votes, repeatedly."""
    found = []
    while len(found) < most and (table[:, 0] > threshold).any():
        found.append(table[(table[:, 0] > threshold).argmax()])
        points = remove(points, found[-1], distance)
        table = all_votes(points)
    return np.array(found)


rows = []
for threshold in (60, 80, 100, 120, 127):
    found = find_first(points['d'], threshold, votes['d'])
    rows.append({'threshold': threshold, 'detected': len(found),
                 'rows that agree': sum(any(matches(f, r).all() for f in found)
                                        for r in DETECTED['d'])})
first_rule = pd.DataFrame(rows).set_index('threshold')
assert first_rule['rows that agree'].max() < 2
first_rule
```

No threshold tested gives both rows. The best pair gives both. So the authors probably
used the pair with the most votes, or another order of pixels.

+++

## 6. Summary

| figure | image | detection |
| --- | --- | --- |
| a | same as the figure, in every pixel | nearer to the actual ellipse than the paper |
| b | ellipse and line measured from the figure | same as the paper, but $b$ differs by 1 |
| c | ellipse measured, noise random | within 1 of the paper |
| d, e, f | same as the figure, except for 2 to 4 pixels | same as the paper, in all ten rows |

- The method works as the paper says, on these images.
- The $b$ in the table is the upper edge of the bin, for figures d, e and f.
- The best pair explains the table. The first pair, as in the steps, does not.

Limits:

- The paper does not give the least length of a pair. We used 50.
- We give the number of ellipses. The paper uses a threshold.
- Figure a has one ellipse, and only c has noise. These images do not test noise with
  several ellipses.
