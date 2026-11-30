"""Photometric evidence for depth hypotheses from full-resolution images.

A pixel's depth hypothesis places a small patch in 3D, either fronto-parallel
to the reference camera or tilted to a given surface normal (the slanted
support planes of PatchMatch stereo, Bleyer et al., BMVC 2011); projecting it into neighbouring views and comparing the
image patches by normalized cross-correlation (NCC) scores how well the
images support that depth, the matching cost of plane-sweep stereo (Collins,
CVPR 1996) and PatchMatch MVS (Schoenberger et al., ECCV 2016). The best few
neighbours are averaged so one occluded view does not veto a correct depth.
A single patch is weak evidence where models differ by a millimetre or two,
so scores are pooled over a window before comparing hypotheses.
"""
from __future__ import annotations

from pathlib import Path

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def bilinear(image: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Bilinear samples of a (H, W) image at pixel coordinates x, y of any shape."""
    height, width = image.shape
    grid = torch.stack((x / (width - 1) * 2 - 1, y / (height - 1) * 2 - 1), -1)
    return F.grid_sample(image[None, None], grid.reshape(1, 1, -1, 2), align_corners=True).reshape(x.shape)


class Images:
    """Grayscale frames at full resolution, matched to frame numbers by file stem.

    gray is keyed by position in numbers, like the K, R, t dictionaries of the
    callers, so frame numbers with gaps (unregistered or held-out frames) work.
    """

    def __init__(self, directory: Path, numbers: list[int], working_width: int, device: str):
        files = {int(path.stem): path for path in directory.iterdir()
                 if path.suffix.lower() in ('.png', '.jpg', '.jpeg') and path.stem.isdigit()}
        missing = [number for number in numbers if number not in files]
        if missing:
            raise FileNotFoundError(f'No full-resolution image for frames {missing[:5]} in {directory}')
        self.gray = {}
        for index, number in enumerate(numbers):
            image = cv2.imread(str(files[number]), cv2.IMREAD_GRAYSCALE)
            self.gray[index] = torch.as_tensor(image, dtype=torch.float32, device=device)
        self.scale = next(iter(self.gray.values())).shape[1] / working_width


_NORMAL_THREADS = ThreadPoolExecutor(8)


def camera_normals(depth: np.ndarray, K: np.ndarray, smooth: int = 5, strips: int = 8) -> np.ndarray:
    """Per-pixel camera-space surface normals (H, W, 3) of a depth map, facing the camera.

    Depth is smoothed over valid pixels first, so a normal describes the local
    surface rather than per-pixel noise. Pixels without depth get (0, 0, -1).

    After the blur every step is per pixel (central differences need one row of context), so horizontal strips are
    computed on threads, one channel at a time, with the same float64 operations in the same order as the earlier
    whole-image version (np.cross's products and differences, the norm's left-to-right sum of squares): byte-identical
    output on 86 Tanks and Temples and DTU depth maps, about 7x faster (2026-11-12; it was 129 s of the plane search's 168 s).
    """
    valid = (depth > 0).astype(np.float32)
    weight = cv2.blur(valid, (smooth, smooth))
    smoothed = cv2.blur(depth * valid, (smooth, smooth)) / np.maximum(weight, 1e-6)
    height, width = depth.shape
    out = np.empty((height, width, 3), np.float32)
    cols = np.arange(width, dtype=np.float32)
    default = (0., 0., -1.)

    def strip(r0, r1):
        lo, hi = max(r0 - 1, 0), min(r1 + 1, height)           # one row of context each side
        rows = np.arange(lo, hi, dtype=np.float32)[:, None]
        s = smoothed[lo:hi]
        x = (cols[None, :] - K[0, 2]) / K[0, 0] * s
        p = (x, (rows - K[1, 2]) / K[1, 1] * s, s.astype(x.dtype))   # as np.stack: depth promoted to the others' type
        top, n_rows = r0 - lo, r1 - r0
        first, last = max(r0, 1), min(r1, height - 1)           # rows with both vertical neighbours
        a, b = [], []
        for c in p:
            d = np.zeros((n_rows, width), c.dtype)
            np.subtract(c[top:top + n_rows, 2:], c[top:top + n_rows, :-2], out=d[:, 1:-1])
            a.append(d)
            e = np.zeros((n_rows, width), c.dtype)
            if last > first:
                np.subtract(c[first - lo + 1:last - lo + 1], c[first - lo - 1:last - lo - 1], out=e[first - r0:last - r0])
            b.append(e)
        n = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]   # np.cross
        length = np.sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2])                                # np.linalg.norm
        scale = np.maximum(length, 1e-12)
        n = [np.where(length > 0, c / scale, default[k]) for k, c in enumerate(n)]
        q = [c[top:top + n_rows] for c in p]
        flip = n[0] * q[0] + n[1] * q[1] + n[2] * q[2] > 0
        low = weight[r0:r1] < .5
        for k in range(3):
            c = np.where(flip, -n[k], n[k])
            c[low] = default[k]
            out[r0:r1, :, k] = c
    bounds = np.linspace(0, height, strips + 1).astype(int)
    list(_NORMAL_THREADS.map(lambda i: strip(bounds[i], bounds[i + 1]), range(strips)))
    return out


def ncc_scores(images: Images, reference: int, others: list[int], K: dict, R: dict, t: dict,
               depth: torch.Tensor, u: torch.Tensor, v: torch.Tensor, radius: int = 4,
               best: int = 3, normals: torch.Tensor | None = None, cache: dict | None = None) -> torch.Tensor:
    """Mean of the best NCCs over neighbouring views for each pixel's depth hypothesis.

    u, v are working-frame pixels; K are working-frame intrinsics, scaled here to
    the full-resolution images; R, t are world-to-camera. normals (N, 3), in the
    reference camera, tilt each patch to the surface; without them patches are
    fronto-parallel. Returns (N,), in [-1, 1].

    cache: a dict kept by the caller across calls for the same reference, pixels and radius (a plane sweep's depth
    hypotheses): the reference patch, its rays and its centred values do not depend on the depth, so they are computed
    once and reused - the same tensors, so the scores are bit for bit those of separate calls (2026-11-25).
    """
    device = depth.device
    s = images.scale
    if cache is not None and cache:
        Ki, full_u, full_v, rays, centred, centred_norm = (cache[k] for k in
                                                           ('Ki', 'full_u', 'full_v', 'rays', 'centred', 'centred_norm'))
    else:
        Ki = K[reference].clone()
        Ki[:2] *= s
        full_u, full_v = (u + .5) * s - .5, (v + .5) * s - .5
        steps = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
        dy, dx = torch.meshgrid(steps, steps, indexing='ij')
        px, py = full_u[:, None] + dx.reshape(-1), full_v[:, None] + dy.reshape(-1)   # (N, P)
        patch = bilinear(images.gray[reference], px, py)
        rays = torch.stack(((px - Ki[0, 2]) / Ki[0, 0], (py - Ki[1, 2]) / Ki[1, 1], torch.ones_like(px)), -1)
        centred = patch - patch.mean(1, keepdim=True)
        centred_norm = centred.norm(dim=1)
        del px, py, patch
        if cache is not None:
            cache.update(Ki=Ki, full_u=full_u, full_v=full_v, rays=rays, centred=centred, centred_norm=centred_norm)
    if normals is None:
        camera = rays * depth[:, None, None]
    else:
        # Intersect each patch ray with the plane through the centre point with this normal.
        centre_ray = torch.stack(((full_u - Ki[0, 2]) / Ki[0, 0], (full_v - Ki[1, 2]) / Ki[1, 1],
                                  torch.ones_like(full_u)), -1)
        offset = (normals * centre_ray).sum(-1) * depth                    # n . X0
        along = (rays * normals[:, None]).sum(-1)                           # n . r
        scale = offset[:, None] / torch.where(along.abs() > 1e-3, along, torch.full_like(along, 1e-3))
        scale = torch.where(scale > 0, scale, depth[:, None].expand_as(scale))
        camera = rays * scale[..., None]
    world = (camera - t[reference]) @ R[reference]                      # world = R^T (x - t)
    scores = []
    for other in others:
        Ko = K[other].clone()
        Ko[:2] *= s
        projected = world @ R[other].T + t[other]
        z = projected[..., 2].clamp(min=1e-6)
        target = bilinear(images.gray[other], Ko[0, 0] * projected[..., 0] / z + Ko[0, 2],
                          Ko[1, 1] * projected[..., 1] / z + Ko[1, 2])
        target = target - target.mean(1, keepdim=True)
        scores.append((centred * target).sum(1) / (centred_norm * target.norm(dim=1) + 1e-3))
    stacked = torch.stack(scores)
    return stacked.topk(min(best, len(scores)), dim=0).values.mean(0)


def pool(values: np.ndarray, valid: np.ndarray, window: int) -> np.ndarray:
    """Windowed mean of sparse per-pixel values (H, W) over the pixels where valid."""
    weight = cv2.blur(valid.astype(np.float32), (window, window))
    total = cv2.blur(np.where(valid, values, 0).astype(np.float32), (window, window))
    return np.where(weight > 0, total / np.maximum(weight, 1e-6), np.nan)
