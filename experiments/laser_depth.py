#!/usr/bin/env python3
"""Render a Tanks and Temples laser scan into every frame of a run as a depth candidate of chosen quality.

    python3 experiments/laser_depth.py RUN METRICS.json SCENE_DIR SCENE LIKE_DIR OUT_DIR [--noise S] [--seed N] [--limit K]

2026-11-27, the judge's "better models help" test (the user: show evidence that a better depth model is used): a synthetic
"future model" whose quality is a dial. The laser is carried into our frame with the scorer's fitted transform
(METRICS = metrics/tnt.json of a mesh scored on the same cameras), cropped to the benchmark volume and z-buffered into
each frame with a 3 x 3 minimum filter, exactly as gap_trace.py builds its truth. --noise S multiplies the depth by
(1 + S n), n a smooth unit-variance field per frame (white noise blurred over 1/16 of the image height, so the error is
spatially correlated like a learned model's, not averaged away by training), independent between frames. 0 = no depth.
Diagnosis on development scenes only: laser depth never enters the recipe.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation

from recon.common.camera import frame_intrinsics

p = argparse.ArgumentParser()
for name in ('run', 'metrics', 'scene_dir', 'scene', 'like', 'out'):
    p.add_argument(name)
p.add_argument('--noise', type=float, default=0.0)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--limit', type=int, default=0)
a = p.parse_args()
run, like, out = Path(a.run), Path(a.like), Path(a.out)
T = np.array(json.loads(Path(a.metrics).read_text())['transform'])
gt = o3d.io.read_point_cloud(str(Path(a.scene_dir) / f'{a.scene}.ply'))
gt = o3d.visualization.read_selection_polygon_volume(str(Path(a.scene_dir) / f'{a.scene}.json')).crop_point_cloud(gt)
P = (np.asarray(gt.points) - T[:3, 3]) @ np.linalg.inv(T[:3, :3]).T  # laser -> our frame
K = frame_intrinsics(run / 'poses/sparse_txt')
lines = [l for l in open(run / 'poses/sparse_txt/images.txt') if not l.startswith('#')]
poses = {}
for i in range(0, len(lines) - 1, 2):
    q = lines[i].split()
    if len(q) >= 10:
        poses[int(Path(q[9]).stem)] = (
            Rotation.from_quat([float(q[2]), float(q[3]), float(q[4]), float(q[1])]).as_matrix(),
            np.array(list(map(float, q[5:8]))),
        )
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(a.seed)
paths = sorted(like.glob('*_grounded.npy'))
if a.limit:
    paths = paths[: a.limit]
cover, ratios = [], []
for path in paths:
    f = int(path.name[:8])
    ref = np.load(path)
    H, W = ref.shape
    R, t = poses[f]
    k = K[f]
    X = P @ R.T + t
    z = X[:, 2]
    ok = z > 1e-6
    u = np.round(X[ok, 0] / z[ok] * k[0, 0] + k[0, 2] - 0.5).astype(int)
    v = np.round(X[ok, 1] / z[ok] * k[1, 1] + k[1, 2] - 0.5).astype(int)
    z = z[ok]
    m = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    zb = np.full(H * W, np.inf)
    np.minimum.at(zb, v[m] * W + u[m], z[m])
    truth = cv2.erode(np.where(np.isfinite(zb), zb, 1e9).reshape(H, W).astype(np.float32), np.ones((3, 3), np.uint8))
    depth = np.where(truth < 1e8, truth, 0).astype(np.float32)
    if a.noise > 0:
        n = cv2.GaussianBlur(rng.standard_normal((H, W)).astype(np.float32), (0, 0), H / 16)
        depth *= 1 + a.noise * n / max(float(n.std()), 1e-12)
    np.save(out / path.name, depth)
    cover.append(float((depth > 0).mean()))
    both = (depth > 0) & (ref > 0)
    if both.any():
        ratios.append(float(np.median(depth[both] / ref[both])))
summary = {
    'method': 'laser scan z-buffered into each frame (experiments/laser_depth.py), diagnosis only',
    'noise': a.noise,
    'seed': a.seed,
    'frames': len(paths),
    'coverage': float(np.mean(cover)),
    'median_ratio_to_like': float(np.median(ratios)) if ratios else None,
}
(out / 'candidate.json').write_text(json.dumps(summary, indent=1) + '\n')
print(json.dumps(summary))
