#!/usr/bin/env python3
"""Paper figure panels: the reconstruction coming together, every 3D stage seen from one virtual camera.

    python3 paper/scripts/journey.py RUN FRAME OUTDIR PREFIX [--back B] [--sfm-back B2] [--photos DIR]
        [--depth DIR] [--points LABEL=PLY ...] [--mesh LABEL=PLY ...]

The virtual camera is photo FRAME's camera pulled back from the scene centre (the median sparse point) by --back; the
structure-from-motion panel pulls back further (--sfm-back) so the cameras show. Writes OUTDIR/PREFIX_<panel>.png:
  photos   a contact sheet of the input photos
  sfm      sparse points in their colours and every camera as a frustum
  depth    FRAME's depth (from --depth) as a histogram-equalised colour map, near = bright
  <LABEL>  each point cloud (colours, z-buffered splats) and each mesh (ray cast, shaded by normals from the camera;
           with vertex colours also <LABEL>_colour: the mesh's colours, lightly shaded)
Point clouds and meshes are PLY files the pipeline wrote; nothing here changes a result.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from recon.common.colmap import parse_model

ap = argparse.ArgumentParser()
ap.add_argument('run', type=Path)
ap.add_argument('frame', type=int)
ap.add_argument('out', type=Path)
ap.add_argument('prefix')
ap.add_argument('--back', type=float, default=1.3)
ap.add_argument('--sfm-back', type=float, default=2.2)
ap.add_argument('--lift', type=float, default=0.0, help='raise the virtual camera along its up axis, in scene radii')
ap.add_argument('--sfm-lift', type=float, help='lift for the structure-from-motion panel only (default --lift)')
ap.add_argument('--photos', type=Path)
ap.add_argument('--depth', type=Path)
ap.add_argument('--points', nargs='*', default=[])
ap.add_argument('--mesh', nargs='*', default=[])
ap.add_argument('--cloud', nargs='*', default=[], help='LABEL=DEPTH_DIR: every frame back-projected, photo colours')
ap.add_argument('--stride', type=int, default=3)
ap.add_argument('--sheet', help='comma-separated frame numbers for the contact sheet (default: 12 evenly spaced)')
ap.add_argument('--landscape', action='store_true', help='crop every panel to the central 4:3 band (portrait videos)')
ap.add_argument('--cloud-mask', type=Path, help='keep only pixels inside these masks (<frame>.png) in --cloud')
ap.add_argument('--width', type=int, default=800)
a = ap.parse_args()
a.out.mkdir(parents=True, exist_ok=True)

K_all, sparse, frames = parse_model(a.run / 'poses/sparse_txt')
byn = {n: (R, t) for n, R, t, _ in frames}
R0, t0 = byn[a.frame]
K0 = np.array(K_all[a.frame], float)
W0, H0 = int(round(K0[0, 2] * 2)), int(round(K0[1, 2] * 2))
pts = np.array(list(sparse.values()))
centre = np.median(pts, 0)
c0 = -R0.T @ t0
radius = np.linalg.norm(c0 - centre)
scale = a.width / W0
W, H = a.width, int(round(H0 * scale))
K = K0.copy()
K[:2] *= scale


def camera(back: float, lift: float | None = None):
    """World-to-camera (R, t) of the virtual view: same orientation as FRAME, centre pulled back and lifted."""
    up = -R0[1]  # image up in world coordinates
    c = centre + (c0 - centre) * back + up * (a.lift if lift is None else lift) * radius
    fwd = centre - c
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd])
    return R, -R @ c


def project(X, R, t):
    Xc = X @ R.T + t
    z = Xc[:, 2]
    uv = Xc[:, :2] / np.maximum(z[:, None], 1e-9) @ K[:2, :2].T + K[:2, 2]
    return uv, z


def splat(X, colours, R, t, size=2, bg=255):
    img = np.full((H, W, 3), bg, np.uint8)
    zbuf = np.full((H, W), np.inf)
    uv, z = project(X, R, t)
    ok = z > 0
    uv, z, colours = uv[ok], z[ok], colours[ok]
    order = np.argsort(-z)  # far first; nearer points overwrite
    uv, z, colours = uv[order], z[order], colours[order]
    for dy in range(-(size // 2), size - size // 2):
        for dx in range(-(size // 2), size - size // 2):
            u = np.round(uv[:, 0]).astype(int) + dx
            v = np.round(uv[:, 1]).astype(int) + dy
            m = (u >= 0) & (u < W) & (v >= 0) & (v < H)
            img[v[m], u[m]] = colours[m]
    return img


def save(name, img):
    if a.landscape and img.shape[0] > img.shape[1] * 3 // 4:
        h = img.shape[1] * 3 // 4
        y0 = (img.shape[0] - h) // 2
        img = img[y0 : y0 + h]
    cv2.imwrite(str(a.out / f'{a.prefix}_{name}.png'), img)
    print('wrote', name)


# photos: contact sheet
if a.photos:
    files = sorted(a.photos.glob('*.png'))
    pick = (
        [a.photos / f'{int(x):08d}.png' for x in a.sheet.split(',')]
        if a.sheet
        else files[:: max(1, len(files) // 12)][:12]
    )
    th = [cv2.resize(cv2.imread(str(f)), (W // 4, H // 3), interpolation=cv2.INTER_AREA) for f in pick]
    th += [np.full_like(th[0], 255)] * (12 - len(th))
    save('photos', np.vstack([np.hstack(th[r * 4 : (r + 1) * 4]) for r in range(3)]))

# structure from motion: sparse points and camera frusta
R, t = camera(a.sfm_back, a.sfm_lift)
rgb = []
for line in (a.run / 'poses/sparse_txt/points3D.txt').read_text().splitlines():
    if line and not line.startswith('#'):
        f = line.split()
        rgb.append([int(f[6]), int(f[5]), int(f[4])])  # BGR
img = splat(pts, np.clip(np.array(rgb, float) * 1.7 + 25, 0, 255).astype(np.uint8), R, t, size=3)
s = 0.06 * radius
for n, Rf, tf, _ in frames:
    c = -Rf.T @ tf
    Kf = np.array(K_all[n], float)
    corners = [
        np.array([(x - Kf[0, 2]) / Kf[0, 0], (y - Kf[1, 2]) / Kf[1, 1], 1.0])
        for x, y in ((0, 0), (W0, 0), (W0, H0), (0, H0))
    ]
    P = np.array([c] + [c + Rf.T @ (d * s) for d in corners])
    uv, z = project(P, R, t)
    if np.all(z > 0):
        q = [tuple(int(v) for v in p) for p in np.round(uv)]
        colour = (40, 90, 230) if n == a.frame else (60, 60, 60)
        for i in range(1, 5):
            cv2.line(img, q[0], q[i], colour, 1, cv2.LINE_AA)
            cv2.line(img, q[i], q[i % 4 + 1], colour, 1, cv2.LINE_AA)
save('sfm', img)

# one frame's depth
if a.depth:
    d = np.load(a.depth / f'{a.frame:08d}_grounded.npy').astype(np.float32)
    ok = d > 0
    q = np.percentile(d[ok], np.linspace(1, 99, 50))  # histogram-equalised, near = bright
    v = 1 - np.interp(d, q, np.linspace(0, 1, 50))
    col = cv2.applyColorMap((v * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
    col[~ok] = 255
    save('depth', cv2.resize(col, (W, H), interpolation=cv2.INTER_AREA))

R, t = camera(a.back)
np.savez(a.out / f'{a.prefix}_camera.npz', R=R, t=t, K=K, W=W, H=H)  # for render_gaussians.py
for item in a.points:
    label, path = item.split('=', 1)
    pc = o3d.io.read_point_cloud(path)
    X = np.asarray(pc.points)
    C = (
        (np.asarray(pc.colors)[:, ::-1] * 255).astype(np.uint8)
        if pc.has_colors()
        else np.full((len(X), 3), 90, np.uint8)
    )
    save(label, splat(X, C, R, t, size=2))

for item in a.cloud:  # per-frame depth back-projected into one coloured cloud
    label, ddir = item.split('=', 1)
    X, C = [], []
    for n, Rf, tf, _ in frames:
        f = Path(ddir) / f'{n:08d}_grounded.npy'
        ph = cv2.imread(str(a.photos / f'{n:08d}.png')) if a.photos else None
        if not f.is_file() or ph is None:
            continue
        dep = np.load(f).astype(np.float32)
        Kf = np.array(K_all[n], float)
        if dep.shape != ph.shape[:2]:
            dep = cv2.resize(dep, (ph.shape[1], ph.shape[0]), interpolation=cv2.INTER_NEAREST)
        vv, uu = np.mgrid[: dep.shape[0] : a.stride, : dep.shape[1] : a.stride]
        z = dep[vv, uu]
        ok = z > 0
        if a.cloud_mask is not None:
            mk = cv2.imread(str(a.cloud_mask / f'{n:08d}.png'), cv2.IMREAD_GRAYSCALE)
            ok &= (
                cv2.resize(mk, (dep.shape[1], dep.shape[0]), interpolation=cv2.INTER_NEAREST)[vv, uu] > 127
                if mk is not None
                else False
            )
        uu, vv, z = uu[ok], vv[ok], z[ok]
        Pc = np.stack(((uu + 0.5 - Kf[0, 2]) / Kf[0, 0] * z, (vv + 0.5 - Kf[1, 2]) / Kf[1, 1] * z, z), 1)
        X.append((Pc - tf) @ Rf)
        C.append(ph[vv, uu])
    save(label, splat(np.concatenate(X), np.concatenate(C), R, t, size=1))

c = -R.T @ t
v, u = np.mgrid[:H, :W].astype(np.float32)
d = np.stack(((u + 0.5 - K[0, 2]) / K[0, 0], (v + 0.5 - K[1, 2]) / K[1, 1], np.ones_like(u)), -1) @ R
d /= np.linalg.norm(d, axis=-1, keepdims=True)
rays = np.concatenate((np.broadcast_to(c, d.shape), d), -1).reshape(-1, 6).astype(np.float32)
for item in a.mesh:
    label, path = item.split('=', 1)
    m = o3d.io.read_triangle_mesh(path)
    tri = np.asarray(m.triangles)
    vcol = np.asarray(m.vertex_colors) if m.has_vertex_colors() else None
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(m))
    del m
    h = sc.cast_rays(o3d.core.Tensor(rays))
    n = h['primitive_normals'].numpy()
    hit = np.isfinite(h['t_hit'].numpy())
    shade = np.abs((n * d.reshape(-1, 3)).sum(1))
    img = np.full(H * W, 255.0)
    img[hit] = 40 + 200 * shade[hit]
    save(label, np.repeat(img.reshape(H, W, 1), 3, 2).astype(np.uint8))
    if vcol is not None:  # the mesh's own colours (sampled from the photos), lightly shaded
        ids = h['primitive_ids'].numpy()[hit].astype(np.int64)
        uv = h['primitive_uvs'].numpy()[hit]
        corners = tri[ids]
        c = (
            vcol[corners[:, 0]] * (1 - uv[:, :1] - uv[:, 1:])
            + vcol[corners[:, 1]] * uv[:, :1]
            + vcol[corners[:, 2]] * uv[:, 1:]
        )
        out = np.full((H * W, 3), 255.0)
        out[hit] = c[:, ::-1] * 255 * (0.6 + 0.5 * shade[hit, None])
        save(label + '_colour', np.clip(out, 0, 255).reshape(H, W, 3).astype(np.uint8))
