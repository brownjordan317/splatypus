#!/usr/bin/env python3
"""Paper figure panels: trained Gaussians seen from journey.py's virtual camera (gsplat, run in the Gaussian venv).

    ~/.venvs/me566-pgsr/bin/python paper/scripts/render_gaussians.py GAUSSIANS.ply CAMERA.npz OUTDIR PREFIX [--landscape]

Writes PREFIX_gaussians.png (the colour render) and PREFIX_splats.png (each Gaussian shrunk to half size, opaque, shaded
by its normal, i.e. its shortest axis, so the individual flattened primitives show). Activations as gaussian_refine.py:
exp(scales), sigmoid(opacities), spherical-harmonic colours of degree 3.
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from gsplat import rasterization
from plyfile import PlyData

ply, cam, out, prefix = Path(sys.argv[1]), np.load(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
LANDSCAPE = '--landscape' in sys.argv[5:]  # crop to the central 4:3 band, as journey.py --landscape
v = PlyData.read(str(ply))['vertex']
col = lambda *n: torch.tensor(np.stack([np.asarray(v[x]) for x in n], 1), dtype=torch.float32, device='cuda')
means, quats = col('x', 'y', 'z'), F.normalize(col('rot_0', 'rot_1', 'rot_2', 'rot_3'), dim=-1)
scales, opac = torch.exp(col('scale_0', 'scale_1', 'scale_2')), torch.sigmoid(col('opacity')[:, 0])
rest = col(*[f'f_rest_{i}' for i in range(45)]).reshape(-1, 3, 15).transpose(1, 2)
sh = torch.cat([col('f_dc_0', 'f_dc_1', 'f_dc_2')[:, None], rest], 1)
view = torch.eye(4, device='cuda')
view[:3, :3] = torch.tensor(cam['R'])
view[:3, 3] = torch.tensor(cam['t'])
K = torch.tensor(cam['K'], dtype=torch.float32, device='cuda')
W, H = int(cam['W']), int(cam['H'])
img, alpha, _ = rasterization(means, quats, scales, opac, sh, view[None], K[None], W, H, sh_degree=3)
img = img + (1 - alpha)  # white background


def write(name, image):
    a = (image[0].clamp(0, 1).cpu().numpy()[..., ::-1] * 255).astype(np.uint8)
    if LANDSCAPE and a.shape[0] > a.shape[1] * 3 // 4:
        h = a.shape[1] * 3 // 4
        y0 = (a.shape[0] - h) // 2
        a = a[y0 : y0 + h]
    cv2.imwrite(str(out / f'{prefix}_{name}.png'), a)


write('gaussians', img)
# normals: each Gaussian's shortest axis, from its rotation
w, x, y, z = quats.unbind(-1)
Rm = torch.stack(
    [
        1 - 2 * (y * y + z * z),
        2 * (x * y - w * z),
        2 * (x * z + w * y),
        2 * (x * y + w * z),
        1 - 2 * (x * x + z * z),
        2 * (y * z - w * x),
        2 * (x * z - w * y),
        2 * (y * z + w * x),
        1 - 2 * (x * x + y * y),
    ],
    -1,
).reshape(-1, 3, 3)
normal = Rm[torch.arange(len(means)), :, scales.argmin(-1)]
c = -view[:3, :3].T @ view[:3, 3]
ray = F.normalize(means - c, dim=-1)
shade = (40 + 200 * (normal * ray).sum(-1).abs()) / 255
keep = opac > 0.5
img, alpha, _ = rasterization(
    means[keep],
    quats[keep],
    scales[keep] * 0.5,
    torch.ones_like(opac[keep]),
    shade[keep, None].repeat(1, 3),
    view[None],
    K[None],
    W,
    H,
)
img = img + (1 - alpha)
write('splats', img)
print('wrote', prefix, int(keep.sum()), 'of', len(means), 'Gaussians in the splat view')
