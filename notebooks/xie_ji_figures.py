"""Draw images like those in Figure 2 of Xie and Ji (2002).

The parameters are those of Table 1 of the paper, except where noted. To compare
the images with those in a copy of the paper (needs ``pdfimages``, from Poppler)::

    python xie_ji_figures.py path/to/paper.pdf
"""

import numpy as np

SHAPE = (256, 256)

# x0, y0, alpha (degrees), a, b: the "Actual" rows of Table 1.
ACTUAL = {
    'a': [(100, 125, 60, 100, 50)],
    'b': [(150, 125, 55, 57, 38)],
    'c': [(130, 101, 120, 70, 56)],
    'd': [(100, 120, 60, 40, 30), (150, 100, 135, 70, 40)],
    'e': [(100, 120, 60, 40, 30), (150, 100, 135, 70, 40), (125, 125, 90, 100, 50)],
    'f': [(100, 100, 30, 30, 20), (120, 150, 45, 50, 30), (150, 120, 90, 60, 30),
          (120, 150, 45, 70, 45), (150, 150, 120, 80, 50)],
}

# Figures b and c are not drawn from the parameters in the table. These are
# measured from the figures.
MEASURED = {
    'b': [(149.4, 122.1, 55.0, 56.0, 37.1)],
    'c': [(129.75, 101.4, 119.8, 70.6, 56.1)],
}
LINE_B = ((155, 35), (124, 208))  # x, y of each end
N_NOISE_C = 329


def offsets(alpha, a, b, n):
    """Offsets (x, y) from the centre, for n points around an ellipse."""
    t = 2 * np.pi * np.arange(n) / n
    u, v = a * np.cos(t), b * np.sin(t)
    alpha = np.deg2rad(alpha)
    return (u * np.cos(alpha) - v * np.sin(alpha),
            u * np.sin(alpha) + v * np.cos(alpha))


def draw_truncated(image, x0, y0, alpha, a, b):
    """Draw as in Figures a, d, e and f: half-degree steps, offsets truncated."""
    x, y = offsets(alpha, a, b, 720)
    image[y0 + np.trunc(y).astype(int), x0 + np.trunc(x).astype(int)] = True


def draw_rounded(image, x0, y0, alpha, a, b):
    """Draw with each point rounded to the nearest pixel."""
    x, y = offsets(alpha, a, b, 360)
    image[np.round(y0 + y).astype(int), np.round(x0 + x).astype(int)] = True


def draw_dots(image):
    """Draw the 16 separate pixels that are in Figures a, d, e and f."""
    k = np.array([0, 1, 4, 5, 8, 9, 12, 13])
    image[14 + 8 * k, 220 - 16 * k] = True
    image[141 + 8 * k, 222 - 16 * k] = True


def figure_2(name, rng=None):
    """Image like Figure 2 (`name`); row is y, column is x."""
    image = np.zeros(SHAPE, dtype=bool)
    if name in MEASURED:
        for ellipse in MEASURED[name]:
            draw_rounded(image, *ellipse)
    else:
        for ellipse in ACTUAL[name]:
            draw_truncated(image, *ellipse)
        draw_dots(image)
    if name == 'b':
        (x1, y1), (x2, y2) = LINE_B
        y = np.arange(y1, y2 + 1)
        image[y, np.round(np.interp(y, (y1, y2), (x1, x2))).astype(int)] = True
    if name == 'c':
        rng = np.random.default_rng(rng)
        free = np.flatnonzero(~image)
        image.flat[rng.choice(free, N_NOISE_C, replace=False)] = True
    return image


def compare(pdf):
    """Print the agreement between `figure_2` and the images in `pdf`."""
    import subprocess
    import tempfile
    from pathlib import Path

    from scipy.ndimage import distance_transform_edt
    from skimage.io import imread

    with tempfile.TemporaryDirectory() as folder:
        subprocess.run(['pdfimages', '-png', '-f', '3', '-l', '3', str(pdf),
                        str(Path(folder) / 'x')], check=True)
        for index, name in enumerate('abcdef'):
            stored = imread(Path(folder) / f'x-{index:03d}.png')
            if stored.ndim == 3:
                stored = stored[..., :3].mean(axis=-1)
            # The images are stored upside down in the PDF.
            printed = np.flipud(stored) > 127
            ours = figure_2(name, rng=0)
            line = (f'{name}: printed {printed.sum()}, ours {ours.sum()}, '
                    f'both {(printed & ours).sum()}')
            if name in MEASURED:
                curve = np.zeros(SHAPE, dtype=bool)
                draw_rounded(curve, *MEASURED[name][0])
                apart = distance_transform_edt(~printed)[curve]
                line += (f'; ellipse: {(apart == 0).mean():.0%} of our pixels are in '
                         f'the figure, the furthest is {apart.max():.1f} away')
            print(line)


if __name__ == '__main__':
    import sys

    compare(sys.argv[1])
