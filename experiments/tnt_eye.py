"""Headlight shading of TnT meshes from real cameras beside the photo. tnt_eye.py RUN OUT.png FRAMES(comma) LABEL=MESH ..."""

import os, sys, cv2, numpy as np, open3d as o3d
from pathlib import Path
from recon.common.camera import frame_intrinsics
from recon.common.trajectory import load_poses

run = Path(sys.argv[1])
out = sys.argv[2]
frames = [int(x) for x in sys.argv[3].split(',')]
items = [a.split('=', 1) for a in sys.argv[4:]]
poses = load_poses(run / 'poses/export/trajectory.csv')
Ks = frame_intrinsics(run / 'poses/sparse_txt')
W, H = [
    int(x)
    for x in next(
        l for l in (run / 'poses/sparse_txt/cameras.txt').read_text().splitlines() if l and l[0] != '#'
    ).split()[2:4]
]
scenes = []
for l, p in items:
    if not Path(p).is_file():
        print('missing, skipped:', l)
        continue
    m = o3d.io.read_triangle_mesh(p)
    print(l, len(m.triangles), 'faces')
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(m))
    scenes.append((l, sc))
    del m
rows = []
for f in frames:
    R, c = poses[f]
    K = Ks[f]
    v, u = np.mgrid[:H, :W].astype(np.float32)
    d = np.stack(((u + 0.5 - K[0, 2]) / K[0, 0], (v + 0.5 - K[1, 2]) / K[1, 1], np.ones_like(u)), -1) @ R.T
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    rays = np.concatenate((np.broadcast_to(c, d.shape), d), -1).reshape(-1, 6).astype(np.float32)
    photo = cv2.imread(str(Path(os.environ.get('PHOTOS', run / 'lens/frames')) / f'{f:08d}.png'))
    photo = cv2.resize(photo, (W, H))
    panels = [photo.copy()]
    cv2.putText(panels[0], f'photo {f}', (10, 28), 0, 0.8, (255, 255, 255), 2)
    for l, sc in scenes:
        h = sc.cast_rays(o3d.core.Tensor(rays))
        n = h['primitive_normals'].numpy().astype(np.float64)
        t = h['t_hit'].numpy()
        ok = np.isfinite(t)
        s = np.abs((n * d.reshape(-1, 3)).sum(1))
        img = np.full(H * W, 255.0)
        img[ok] = 40 + 200 * s[ok]
        img = np.repeat(img.reshape(H, W, 1), 3, 2).astype(np.uint8)
        if os.environ.get('MISS'):
            img.reshape(-1, 3)[~ok] = [int(x) for x in os.environ['MISS'].split(',')]
            cv2.putText(img, l, (10, 28), 0, 0.8, 0, 2)
            panels.append(img)
    top = np.hstack([cv2.resize(p, (W // 2, H // 2), interpolation=cv2.INTER_AREA) for p in panels])
    zx, zy = [float(v) for v in os.environ.get('ZOOM', '.5,.5').split(',')]
    x0, y0 = max(int(zx * W) - W // 6, 0), max(int(zy * H) - H // 6, 0)
    crop = np.hstack(
        [
            cv2.resize(p[y0 : y0 + H // 3, x0 : x0 + W // 3], (W // 2, H // 2), interpolation=cv2.INTER_NEAREST)
            for p in panels
        ]
    )
    rows += [top, crop]
cv2.imwrite(out, np.vstack(rows))
print(out)
