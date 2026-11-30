"""Per-point depth uncertainty of the camera solve's sparse points, in closed form (2026-11-12; the user: the most efficient
per-point uncertainty - the covariance a Kalman filter would carry, here from bundle adjustment's own geometry).

With the cameras held fixed, a point's covariance is sigma^2 (sum_i J_i^T J_i)^-1, J_i the 2x3 Jacobian of its projection in
observing view i (u = f x/z + cx, v = f y/z + cy, c = R X + t), sigma its own mean reprojection error (as COLMAP reports it).
Its depth standard deviation in view j is sqrt(r_j^T Sigma r_j), r_j the view's optical axis (the third row of R_j), divided
by the depth to give a relative uncertainty. Everything is one vectorised pass over the observations (no bundle adjustment
is run). A point seen from nearly the same direction everywhere (a short baseline) gets a large depth uncertainty, a point
seen from wide angles a small one; the reprojection error scales both. Used as per-observation weights (1 / variance) in
place of fixed track-length and error cut-offs.

Each image is projected with its own camera (2026-11-13: DTU's calibrated model has one PINHOLE camera per image, fx and fy
apart; reading every image with the first camera's SIMPLE_PINHOLE parameters put all its observations out of frame).
SIMPLE_PINHOLE / SIMPLE_RADIAL / RADIAL give (f, f, cx, cy), PINHOLE / OPENCV / FULL_OPENCV (fx, fy, cx, cy); lens distortion is
ignored, as our working frames are undistorted.

load(model_dir) -> dict of arrays: point ids, X (P, 3), per observation: point index, image id, frame number, u, v, depth,
relative depth sigma; and 'size' (W, H) of the first camera."""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def intrinsics(cam: list[str]) -> tuple[float, float, float, float]:
    """(fx, fy, cx, cy) of a cameras.txt line, split."""
    p = list(map(float, cam[4:]))
    if cam[1] in ('PINHOLE', 'OPENCV', 'FULL_OPENCV', 'OPENCV_FISHEYE'):
        return p[0], p[1], p[2], p[3]
    return p[0], p[0], p[1], p[2]                                       # SIMPLE_PINHOLE, SIMPLE_RADIAL, RADIAL, ...


def load(model: Path, min_track: int = 2) -> dict:
    cams = {int(c[0]): c for c in (l.split() for l in open(model / 'cameras.txt') if l.strip() and not l.startswith('#'))}
    first = next(iter(cams.values()))
    W, H = int(first[2]), int(first[3])
    Rs, ts, frame_of, cam_of = {}, {}, {}, {}
    lines = [l for l in open(model / 'images.txt') if not l.startswith('#')]
    for i in range(0, len(lines) - 1, 2):
        q = lines[i].split()
        if len(q) >= 10:
            k = int(q[0])
            Rs[k] = Rotation.from_quat([float(q[2]), float(q[3]), float(q[4]), float(q[1])]).as_matrix()
            ts[k] = np.array(list(map(float, q[5:8]))); frame_of[k] = int(Path(q[9]).stem); cam_of[k] = intrinsics(cams[int(q[8])])
    pts, errs, ob_pt, ob_img = [], [], [], []
    for l in open(model / 'points3D.txt'):
        if l.startswith('#') or not l.strip():
            continue
        q = l.split()
        track = sorted(set(int(x) for x in q[8::2]))
        if len(track) < min_track:
            continue
        idx = len(pts)
        pts.append(list(map(float, q[1:4]))); errs.append(float(q[7]))
        ob_pt += [idx] * len(track); ob_img += track
    X, err = np.array(pts), np.array(errs)
    ob_pt, ob_img = np.array(ob_pt), np.array(ob_img)
    ids = sorted(Rs); pos = {k: i for i, k in enumerate(ids)}
    R = np.stack([Rs[k] for k in ids])[[pos[k] for k in ob_img]]          # (O, 3, 3)
    t = np.stack([ts[k] for k in ids])[[pos[k] for k in ob_img]]
    fx, fy, cx, cy = np.stack([cam_of[k] for k in ids])[[pos[k] for k in ob_img]].T          # each observation's own camera
    c = np.einsum('oij,oj->oi', R, X[ob_pt]) + t                            # camera coordinates
    z = c[:, 2]
    front = z > 1e-9
    # d(u, v)/dc = f/z [[1, 0, -x/z], [0, 1, -y/z]];  J = d(u, v)/dX = d(u, v)/dc R
    dc = np.zeros((len(c), 2, 3))
    dc[:, 0, 0] = fx / np.where(front, z, 1)
    dc[:, 1, 1] = fy / np.where(front, z, 1)
    dc[:, 0, 2] = -fx * c[:, 0] / np.where(front, z, 1) ** 2
    dc[:, 1, 2] = -fy * c[:, 1] / np.where(front, z, 1) ** 2
    J = np.einsum('oij,ojk->oik', dc, R) * front[:, None, None]
    info = np.zeros((len(X), 3, 3))
    np.add.at(info, ob_pt, np.einsum('oji,ojk->oik', J, J))               # sum of J^T J per point
    cov = np.linalg.pinv(info) * (np.maximum(err, 1e-3) ** 2)[:, None, None]
    axis = R[:, 2, :]                                                       # optical axis of each observing view (world)
    var_z = np.einsum('oi,oij,oj->o', axis, cov[ob_pt], axis)
    u, v = fx * c[:, 0] / np.where(front, z, 1) + cx - .5, fy * c[:, 1] / np.where(front, z, 1) + cy - .5
    inside = front & (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)
    return {'X': X, 'error': err, 'point': ob_pt[inside], 'image': ob_img[inside],
            'frame': np.array([frame_of[k] for k in ob_img[inside]]), 'u': u[inside], 'v': v[inside], 'depth': z[inside],
            'rel_sigma': np.sqrt(np.maximum(var_z[inside], 0)) / z[inside], 'size': (W, H)}


if __name__ == '__main__':
    import sys, time
    t0 = time.time(); d = load(Path(sys.argv[1]))
    s = d['rel_sigma']
    print(f"{len(d['X']):,} points, {len(s):,} observations in {time.time() - t0:.1f} s; relative depth sigma median {np.median(s):.2e}, "
          f"p10 {np.percentile(s, 10):.2e}, p90 {np.percentile(s, 90):.2e}")
