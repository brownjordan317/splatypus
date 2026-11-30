#!/usr/bin/env python3
"""Paper figure panels: one photo and each pipeline stage's depth for it, colour-mapped and shaded.

    python3 paper/scripts/stage_panels.py RUN FRAME OUTDIR PREFIX CX CY ZOOM LABEL=DEPTH_DIR ...

Writes OUTDIR/PREFIX_photo.png and OUTDIR/PREFIX_<LABEL>.png (whole frame, WIDTH px wide), and the same with a _zoom
suffix: a ZOOM x crop about (CX, CY) given as fractions of the frame. Colour = depth (viridis, near = bright), histogram-equalised
on one scale for every stage: depth is mapped through the quantiles of the stage named by RANGE_FROM (default the last
listed), over the whole frame for the whole-frame panels and over the crop for the zooms, so the colours spread where
the depth is. Brightness follows the surface's normal shading (as
runs/tnt_diag/depth_stages.py) so seams and bumps stay visible; white = no depth. Labels are set in LaTeX.
"""
import os
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, '.')
from recon.common.camera import frame_intrinsics

WIDTH = 640

run, frame, out, prefix = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
cx, cy, zoom = float(sys.argv[5]), float(sys.argv[6]), float(sys.argv[7])
items = [a.split('=', 1) for a in sys.argv[8:]]
out.mkdir(parents=True, exist_ok=True)
K = frame_intrinsics(run / 'poses/sparse_txt')[frame]
photo_path = run / 'lens/frames' / f'{frame:08d}.png'
if not photo_path.is_file():
    photo_path = Path(f'runs/real/dtu_benchmark/{run.parent.name}/frames/{frame:08d}.png')
photo = cv2.imread(str(photo_path))
H, W = photo.shape[:2]
v, u = np.mgrid[:H, :W].astype(np.float32)
rays = np.stack(((u + .5 - K[0, 2]) / K[0, 0], (v + .5 - K[1, 2]) / K[1, 1], np.ones_like(u)), -1)


def resized(depth: np.ndarray) -> np.ndarray:
    return depth if depth.shape == (H, W) else cv2.resize(depth, (W, H), interpolation=cv2.INTER_NEAREST)


def colour_map(depth: np.ndarray, light: np.ndarray, rng) -> np.ndarray:
    v = 1 - np.interp(depth, rng, np.linspace(0, 1, len(rng)))           # near = bright
    colour = cv2.applyColorMap((v * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS).astype(np.float32)
    img = colour * (.45 + .65 * light[..., None])
    img[~(depth > 0)] = 255
    return np.clip(img, 0, 255).astype(np.uint8)


def shade(depth: np.ndarray):
    depth = resized(depth)
    p = rays * depth[..., None]
    n = np.cross(np.gradient(p, axis=1), np.gradient(p, axis=0))
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
    r = rays / np.linalg.norm(rays, axis=-1, keepdims=True)
    return depth, np.abs((n * r).sum(-1)) ** 1.5


zw, zh = round(W / zoom), round(H / zoom)
x0 = int(np.clip(cx * W - zw / 2, 0, W - zw)); y0 = int(np.clip(cy * H - zh / 2, 0, H - zh))
crop = (slice(y0, y0 + zh), slice(x0, x0 + zw))


def save(name: str, img: np.ndarray, zoomed: np.ndarray | None = None) -> None:
    h = round(H * WIDTH / W)
    cv2.imwrite(str(out / f'{prefix}_{name}.png'), cv2.resize(img, (WIDTH, h), interpolation=cv2.INTER_AREA))
    z = img[crop] if zoomed is None else zoomed
    cv2.imwrite(str(out / f'{prefix}_{name}_zoom.png'), cv2.resize(z, (WIDTH, h), interpolation=cv2.INTER_AREA))


save('photo', photo)
source = dict(items).get(os.environ.get('RANGE_FROM', items[-1][0]))
ref = resized(np.load(Path(source) / f'{frame:08d}_grounded.npy').astype(np.float32))
valid = ref > 0
q = np.linspace(1, 99, 50)
whole = np.percentile(ref[valid], q); part = np.percentile(ref[crop][valid[crop]], q)
for label, d in items:
    f = Path(d) / f'{frame:08d}_grounded.npy'
    if not f.is_file():
        print('missing', f)
        continue
    depth, light = shade(np.load(f).astype(np.float32))
    save(label, colour_map(depth, light, whole), colour_map(depth[crop], light[crop], part))
print('wrote', len(items) + 1, 'panels for', prefix)
