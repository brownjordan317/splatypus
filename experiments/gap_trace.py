#!/usr/bin/env python3
"""Where are the thin gaps lost? (2026-11-13, after the swap test: PGSR's depth keeps the gaps between the Truck's bed slats and
the thin rack bars, ours bridges them.) Report only; uses the laser scan, so diagnosis on a dev scene, never a pipeline input.

The laser scan is carried into our frame with the scorer's fitted transform (metrics/tnt.json of a scored mesh on the same
cameras), cropped to the benchmark volume and z-buffered into each sampled frame (3 x 3 minimum, so laser points behind a
surface do not leak through between its points). Pixel classes, from the laser depth t and the nearest laser depth within a
9 x 9 window n:
  behind-edge  t > 1.1 n: background seen past a nearby nearer surface (slat gaps, beyond silhouettes)
  in-front     t < 0.9 x the farthest in the window: thin parts and edges standing in front of something
  flat         neither
Per source and class: right (since 2026-11-13 within the benchmark's own tau in metres - 5 mm on Truck, 3 mm on Ignatius,
via the scorer's alignment scale - so the trace measures what the F-score does; --tol X: within a relative X of depth), bridged (behind-edge only: d within 5% of n, the near surface carried
across the gap), wrong otherwise, and empty (no depth). With --base NAME (2026-11-13, the user: a helper that wins at edges
but loses elsewhere is the judge's to rescue), also each source's "adds": the share of the class where it is right and the
base (the fit) is not - the most a judge choosing per pixel between the two could gain - and "loses": right for the base
but not for it.
gap_trace.py RUN SCORED_METRICS_JSON SCENE_DIR SCENE NAME=DEPTH_DIR[:SUFFIX] ..."""

import json, sys
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

run, metrics, scene_dir, scene = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
args = sys.argv[5:]
base = None
tol = None  # default (2026-11-13): the benchmark's own tau in metres
if '--tol' in args:
    i = args.index('--tol')
    tol = float(args[i + 1])
    del args[i : i + 2]
if '--base' in args:
    i = args.index('--base')
    base = args[i + 1]
    del args[i : i + 2]
sources = []
for x in args:
    name, rest = x.split('=', 1)
    d, _, suffix = rest.partition(':')
    sources.append((name, Path(d), suffix or '_grounded.npy'))
T = np.array(json.loads(metrics.read_text())['transform'])
scale = float(np.cbrt(np.linalg.det(T[:3, :3])))  # our units -> metres
TAU = {
    'Barn': 0.01,
    'Caterpillar': 0.005,
    'Church': 0.025,
    'Courthouse': 0.025,
    'Ignatius': 0.003,
    'Meetingroom': 0.01,
    'Truck': 0.005,
}
tau_units = TAU[scene] / scale  # the F-score threshold in our units (used when --tol is not given)
gt = o3d.io.read_point_cloud(str(scene_dir / f'{scene}.ply'))
gt = o3d.visualization.read_selection_polygon_volume(str(scene_dir / f'{scene}.json')).crop_point_cloud(gt)
P = np.asarray(gt.points)
P = (P - T[:3, 3]) @ np.linalg.inv(T[:3, :3]).T  # laser -> our frame (T maps ours to the laser, with scale)
cam = [l.split() for l in open(run / 'poses/sparse_txt/cameras.txt') if l.strip() and not l.startswith('#')][0]
w0, h0, f0, cx0, cy0 = int(cam[2]), int(cam[3]), *map(float, cam[4:7])
lines = [l for l in open(run / 'poses/sparse_txt/images.txt') if not l.startswith('#')]
poses = {}
for i in range(0, len(lines) - 1, 2):
    q = lines[i].split()
    if len(q) >= 10:
        from scipy.spatial.transform import Rotation

        poses[int(Path(q[9]).stem)] = (
            Rotation.from_quat([float(q[2]), float(q[3]), float(q[4]), float(q[1])]).as_matrix(),
            np.array(list(map(float, q[5:8]))),
        )
frames = sorted(poses)[::5]
W, H = 1200, 675
k = W / w0
fx, cx, cy = f0 * k, cx0 * k, cy0 * k
stats = {
    name: {c: np.zeros(4) for c in ('behind-edge', 'in-front', 'flat')} for name, _, _ in sources
}  # right, bridged, wrong, empty
oracle = {c: np.zeros(2) for c in ('behind-edge', 'in-front', 'flat')}  # right in any source, pixels
pair = {
    name: {c: np.zeros(2) for c in ('behind-edge', 'in-front', 'flat')} for name, _, _ in sources
}  # adds, loses (vs base)
counts = {c: 0 for c in ('behind-edge', 'in-front', 'flat')}
for f in frames:
    R, t = poses[f]
    X = P @ R.T + t
    z = X[:, 2]
    ok = z > 0.05
    u = np.round(X[ok, 0] / z[ok] * fx + cx).astype(int)
    v = np.round(X[ok, 1] / z[ok] * fx + cy).astype(int)
    z = z[ok]
    m = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    zb = np.full(H * W, np.inf)
    np.minimum.at(zb, v[m] * W + u[m], z[m])
    zb = zb.reshape(H, W)
    has = np.isfinite(zb)
    truth = cv2.erode(np.where(has, zb, 1e9).astype(np.float32), np.ones((3, 3), np.uint8))
    covered = cv2.dilate(has.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    near = cv2.erode(truth, np.ones((9, 9), np.uint8))
    far = cv2.dilate(np.where(truth < 1e8, truth, 0).astype(np.float32), np.ones((9, 9), np.uint8))
    valid = covered & (truth < 1e8)
    cls = {'behind-edge': valid & (truth > 1.1 * near), 'in-front': valid & (truth < 0.9 * far)}
    cls['in-front'] &= ~cls['behind-edge']
    cls['flat'] = valid & ~cls['behind-edge'] & ~cls['in-front']
    for c in counts:
        counts[c] += int(cls[c].sum())
    right_of = {}
    for name, d, suffix in sources:
        path = d / f'{f:08d}{suffix}'
        if not path.is_file():
            continue
        dep = np.load(path).astype(np.float32)
        if dep.shape != (H, W):
            h, w = dep.shape
            vv, uu = np.mgrid[:H, :W].astype(np.float32)
            dep = cv2.remap(dep, (uu + 0.5) * w / W - 0.5, (vv + 0.5) * h / H - 0.5, cv2.INTER_NEAREST)
        for c, mask in cls.items():
            dd, tt, nn = dep[mask], truth[mask], near[mask]
            empty = dd <= 0
            right = ~empty & (
                (np.abs(np.log(np.maximum(dd, 1e-9) / tt)) < tol) if tol is not None else (np.abs(dd - tt) < tau_units)
            )
            bridged = (
                ~empty & ~right & (np.abs(np.log(np.maximum(dd, 1e-9) / nn)) < 0.05)
                if c == 'behind-edge'
                else np.zeros_like(right)
            )
            stats[name][c] += [right.sum(), bridged.sum(), (~empty & ~right & ~bridged).sum(), empty.sum()]
            right_of[name, c] = right
    if base is not None and any(k[0] == base for k in right_of):
        for name, _, _ in sources:
            for c in cls:
                if (name, c) in right_of:
                    r, b = right_of[name, c], right_of[base, c]
                    pair[name][c] += [(r & ~b).sum(), (b & ~r).sum()]
    for c, mask in cls.items():  # oracle: right in at least one source (a perfect judge)
        rs = [right_of[k] for k in right_of if k[1] == c]
        if rs:
            oracle[c] += [np.logical_or.reduce(rs).sum(), int(mask.sum())]
print(
    f'{scene}: right = '
    + (f'within {tol:g} of depth' if tol is not None else f'within tau {TAU[scene] * 1000:g} mm')
    + f'; {len(frames)} frames; pixels with laser depth: '
    + ', '.join(f'{c} {n:,}' for c, n in counts.items())
)
print(f"{'source':22s}" + ''.join(f'{c:>36s}' for c in counts))
print(f"{'':22s}" + ''.join(f"{'right bridged wrong empty':>36s}" for _ in counts))
for name, _, _ in sources:
    row = ''
    for c in counts:
        s = stats[name][c]
        n = max(s.sum(), 1)
        row += f'{"":8s}{100 * s[0] / n:5.1f} {100 * s[1] / n:7.1f} {100 * s[2] / n:5.1f} {100 * s[3] / n:5.1f}'
    print(f'{name:22s}' + row)
print(
    'ceiling - right in at least one source (what a perfect per-pixel judge of these sources reaches): '
    + ', '.join(f'{c} {100 * o[0] / max(o[1], 1):.1f}' for c, o in oracle.items())
)
if base is not None:
    print(f'vs {base} (share of each class): adds = right where {base} is not, loses = the reverse')
    for name, _, _ in sources:
        if name == base:
            continue
        row = ''
        for c in counts:
            n = max(stats[name][c].sum(), 1)
            row += f'{"":8s}adds {100 * pair[name][c][0] / n:5.1f} loses {100 * pair[name][c][1] / n:5.1f}'
        print(f'{name:22s}' + row)
