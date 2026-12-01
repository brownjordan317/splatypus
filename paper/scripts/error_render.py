#!/usr/bin/env python3
"""Paper figure panels: where a Tanks and Temples mesh is wrong (precision) and what it misses (recall), seen from one
of the benchmark's cameras, for several methods side by side.

    python3 paper/scripts/error_render.py EVAL_DIR SCENE FRAME OUT_PREFIX LABEL=SCORER_OUT_DIR ...

SCORER_OUT_DIR holds <SCENE>.precision.ply and <SCENE>.recall.ply from Gomez et al.'s uniform-sampling scorer
(third_party/TNTUniScanEvals, --save_point_clouds): the method's surface samples aligned to the laser scan and cropped,
and the laser points. Distances are recomputed here (nearest neighbour, as the scorer does) and coloured with the scene's
threshold tau (EVAL_DIR/<SCENE>.json's "dTau" if present, else the benchmark's published value): precision panels colour
the method's samples, blue-grey within tau, orange to red from tau to 3 tau and beyond; recall panels colour the laser
points, light grey where the method came within tau, red where it did not. The camera is frame FRAME of the benchmark's
own trajectory (EVAL_DIR/<SCENE>_COLMAP_SfM.log carried into the laser frame by <SCENE>_trans.txt), with a nominal focal
length; points are z-buffered splats. Writes OUT_PREFIX_<LABEL>_precision.png and OUT_PREFIX_<LABEL>_recall.png.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

TAU = {'Barn': 0.01, 'Caterpillar': 0.005, 'Courthouse': 0.025, 'Ignatius': 0.003, 'Meetingroom': 0.01, 'Truck': 0.005}
W, H, F = 960, 540, 0.62 * 960

ev, scene, frame, out = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4]
items = [a.split('=', 1) for a in sys.argv[5:]]
tau = TAU[scene]
lines = [l.split() for l in (ev / f'{scene}_COLMAP_SfM.log').read_text().splitlines() if l.strip()]
poses = [np.array(lines[i + 1 : i + 5], float) for i in range(0, len(lines), 5)]
T = np.loadtxt(ev / f'{scene}_trans.txt')
c2w = T @ poses[frame]
scale = np.cbrt(np.linalg.det(T[:3, :3]))
R = (c2w[:3, :3] / scale).T
t = -R @ c2w[:3, 3]  # world (laser) -> camera


def render(X, colours, size=2):
    Xc = X @ R.T + t
    z = Xc[:, 2]
    ok = z > 1e-3
    u = F * Xc[ok, 0] / z[ok] + W / 2
    v = F * Xc[ok, 1] / z[ok] + H / 2
    z = z[ok]
    col = colours[ok]
    order = np.argsort(-z)
    u, v, col = u[order], v[order], col[order]
    img = np.full((H, W, 3), 255, np.uint8)
    for dy in range(size):
        for dx in range(size):
            x = np.round(u).astype(int) + dx
            y = np.round(v).astype(int) + dy
            m = (x >= 0) & (x < W) & (y >= 0) & (y < H)
            img[y[m], x[m]] = col[m]
    return img


def ramp(d):
    """BGR: within tau blue-grey; tau..3 tau orange -> red; beyond, dark red."""
    c = np.empty((len(d), 3), np.float32)
    good = d <= tau
    c[good] = (190, 170, 150)
    s = np.clip((d[~good] - tau) / (2 * tau), 0, 1)[:, None]
    c[~good] = (1 - s) * np.array((52, 104, 235)) + s * np.array((40, 30, 180))
    return c.astype(np.uint8)


for label, d in items:
    pred = np.asarray(o3d.io.read_point_cloud(str(Path(d) / f'{scene}.precision.ply')).points)
    gt = np.asarray(o3d.io.read_point_cloud(str(Path(d) / f'{scene}.recall.ply')).points)
    dp, _ = cKDTree(gt).query(pred, workers=-1)
    dr, _ = cKDTree(pred).query(gt, workers=-1)
    print(f'{label}: precision {100 * np.mean(dp < tau):.1f}  recall {100 * np.mean(dr < tau):.1f} (recomputed)')
    cv2.imwrite(f'{out}_{label}_precision.png', render(pred, ramp(dp)))
    rc = np.where((dr <= tau)[:, None], np.array((215, 215, 215), np.uint8), np.array((40, 40, 210), np.uint8))
    cv2.imwrite(f'{out}_{label}_recall.png', render(gt, rc))
