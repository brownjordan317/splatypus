#!/usr/bin/env python3
"""Compose the hand-held capture figure: per view, the input photo (cropped to the object by its mask), the first pass
and the final recipe in colour, and the final recipe shaded (geometry without texture). Every render panel of a row
shares one crop, the union of their object pixels, so the panels stay comparable.

    python3 paper/scripts/handheld.py PREPARED FRAMES RENDER_DIR OUTPUT.png
"""

import sys
from pathlib import Path

import cv2
import numpy as np

prepared, frames, renders, output = (
    Path(sys.argv[1]),
    [int(f) for f in sys.argv[2].split(',')],
    Path(sys.argv[3]),
    sys.argv[4],
)
H, GAP, ASPECT = 360, 8, 1.3  # panel height, gap (pixels) and width / height


def crop_to(image, box, aspect):
    """Crop box (x0, y0, x1, y1) widened to `aspect` (w/h) with a 4% margin, padded white, resized to height H."""
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    h = (y1 - y0) * 1.08
    w = (x1 - x0) * 1.08
    if w / h < aspect:
        w = h * aspect
    else:
        h = w / aspect
    pad = int(max(w, h))
    big = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    x, y = int(round(cx - w / 2)) + pad, int(round(cy - h / 2)) + pad
    return cv2.resize(
        big[y : y + int(round(h)), x : x + int(round(w))], (int(round(H * aspect)), H), interpolation=cv2.INTER_AREA
    )


def crop_photo(image, box, aspect):
    """A window of `aspect` around the object box that stays inside the photo (no padding), resized to height H."""
    ih, iw = image.shape[:2]
    x0, y0, x1, y1 = box
    h = max((y1 - y0) * 1.08, (x1 - x0) * 1.08 / aspect)
    w = h * aspect
    if w > iw:
        w, h = iw, iw / aspect
    if h > ih:
        h, w = ih, ih * aspect
    x = int(round(min(max((x0 + x1) / 2 - w / 2, 0), iw - w)))
    y = int(round(min(max((y0 + y1) / 2 - h / 2, 0), ih - h)))
    return cv2.resize(image[y : y + int(h), x : x + int(w)], (int(round(H * aspect)), H), interpolation=cv2.INTER_AREA)


def object_box(images):
    ys, xs = np.where(np.any(np.stack([np.any(i < 245, axis=2) for i in images]), axis=0))
    return xs.min(), ys.min(), xs.max(), ys.max()


rows = []
for f in frames:
    d = renders / f'f{f}'
    panels = [cv2.imread(str(d / f'rc_{k}.png')) for k in ('base_colour', 'final_colour', 'final')]
    box = object_box(panels)
    aspect = ASPECT  # one aspect for every panel, so the rows line up
    photo = cv2.imread(str(prepared / 'frames' / f'{f:08d}.png'))
    mask = cv2.imread(str(prepared / 'masks_supplied' / f'{f:08d}.png'), cv2.IMREAD_GRAYSCALE)
    ys, xs = np.where(mask > 127)
    row = [crop_photo(photo, (xs.min(), ys.min(), xs.max(), ys.max()), aspect)] + [
        crop_to(p, box, aspect) for p in panels
    ]
    gap = np.full((H, GAP, 3), 255, np.uint8)
    rows.append(np.hstack(sum([[p, gap] for p in row], [])[:-1]))
width = max(r.shape[1] for r in rows)
rows = [cv2.copyMakeBorder(r, 0, 0, 0, width - r.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for r in rows]
out = np.vstack(sum([[r, np.full((GAP, width, 3), 255, np.uint8)] for r in rows], [])[:-1])
cv2.imwrite(output, out)
print(output, out.shape)
