"""The masks alone bound the object when the landmarks cannot: the box holds all of it, below the cameras too."""
from pathlib import Path

import cv2
import numpy as np

from recon.surface.weighted_tsdf import hull_box

W, H, F = 160, 120, 140.
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]])


def look_at(centre: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World-to-camera rotation and translation for a camera at centre looking at the origin."""
    z = -centre / np.linalg.norm(centre)
    x = np.cross(z, [0., 0., 1.]); x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])
    return R, -R @ centre


def test_hull_box_contains_an_object_below_every_camera(tmp_path: Path):
    """A unit sphere at the origin, filmed from above only (elevations 20-60 degrees)."""
    (tmp_path / 'masks').mkdir()
    frames, intrinsics = [], {}
    surface = np.random.default_rng(0).normal(size=(4000, 3))
    surface /= np.linalg.norm(surface, axis=1, keepdims=True)
    for n in range(24):
        azimuth, elevation = 2 * np.pi * n / 24, np.radians(20 + 40 * (n % 3) / 2)
        R, t = look_at(5 * np.array([np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth),
                                     np.sin(elevation)]))
        camera = surface @ R.T + t
        uv = (camera[:, :2] / camera[:, 2:] * F + [W / 2, H / 2]).astype(np.int32)
        mask = np.zeros((H, W), np.uint8)
        cv2.fillConvexPoly(mask, cv2.convexHull(uv), 255)
        cv2.imwrite(str(tmp_path / 'masks' / f'{n:08d}.png'), mask)
        frames.append((n, R, t, None))
        intrinsics[n] = K
    low, high = hull_box(tmp_path, intrinsics, frames, margin=0.)
    assert (low <= -1).all() and (high >= 1).all()
    assert (high - low).max() < 4                       # bounded near the object, not the cameras' 10-unit spread
