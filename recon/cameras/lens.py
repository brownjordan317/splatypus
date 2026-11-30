"""Radial lens distortion: estimated in the camera solve, then removed so every later stage sees a pinhole camera.

The solve can map with COLMAP's RADIAL camera (focal, principal point, k1, k2: x_d = x (1 + k1 r^2 + k2 r^4) in
normalised coordinates, the same polynomial as OpenCV's with no tangential terms). Afterwards the frames, the
full-resolution photos and the masks are resampled to an undistorted pinhole camera, and the model's 2D
observations are undistorted to match, so the rest of the pipeline is unchanged. Without it, a lens's distortion
is absorbed into bent poses and focal: on Tanks and Temples' Truck, re-adjusting with the radial terms halved the
camera error against the reference trajectory (8 to 4 mm median), and on MobileBrick's phone it is small but
consistent (k1 +0.02 to +0.04).

The new camera keeps the image size and principal point (the centre) and takes the one focal at which every output
pixel has a source pixel (OpenCV's getOptimalNewCameraMatrix with alpha 0, the larger of its two focals), so there
are no empty borders. COLMAP puts pixel centres at +0.5 and OpenCV at integers; both are handled here.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np


def distort(points: np.ndarray, focal: float, centre: np.ndarray, k1: float, k2: float) -> np.ndarray:
    """COLMAP RADIAL projection of ideal pixel positions (COLMAP convention), for tests and checks."""
    normal = (points - centre) / focal
    r2 = (normal**2).sum(-1, keepdims=True)
    return normal * (1 + k1 * r2 + k2 * r2**2) * focal + centre


def opencv(K: np.ndarray) -> np.ndarray:
    """A COLMAP-convention camera matrix in OpenCV's pixel convention."""
    K = K.astype(np.float64).copy()
    K[:2, 2] -= 0.5
    return K


def new_camera(focal: float, width: int, height: int, k1: float, k2: float) -> float:
    """Focal of the undistorted pinhole camera (principal point at the centre, no empty borders)."""
    K = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1.0]])
    new, _ = cv2.getOptimalNewCameraMatrix(
        opencv(K), np.array([k1, k2, 0, 0.0]), (width, height), 0, (width, height), centerPrincipalPoint=True
    )
    return float(max(new[0, 0], new[1, 1]))


def undistort_points(
    points: np.ndarray, focal: float, new_focal: float, width: int, height: int, k1: float, k2: float
) -> np.ndarray:
    """Distorted pixel positions (COLMAP convention) to the undistorted pinhole camera's."""
    if not len(points):
        return points.reshape(0, 2)
    K = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1.0]])
    P = np.array([[new_focal, 0, width / 2], [0, new_focal, height / 2], [0, 0, 1.0]])
    out = cv2.undistortPoints(
        (points - 0.5).reshape(-1, 1, 2).astype(np.float64),
        opencv(K),
        np.array([k1, k2, 0, 0.0]),
        P=opencv(P),
        criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-10),
    )
    return out.reshape(-1, 2) + 0.5


THREADS = 8  # images are independent and OpenCV releases the GIL: the same pixels in less wall time (2026-11-12)


def resize_image_dir(source: Path, target: Path, width: int, height: int) -> int:
    """Resize every image in `source` to width x height (area averaging, as prepare.py makes working frames), so
    working frames are undistorted at full resolution and resampled once."""
    target.mkdir(parents=True, exist_ok=True)
    paths = [path for path in sorted(source.iterdir()) if path.suffix.lower() in ('.png', '.jpg', '.jpeg')]

    def one(path):
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        cv2.imwrite(str(target / path.name), cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA))

    with ThreadPoolExecutor(THREADS) as pool:
        list(pool.map(one, paths))
    return len(paths)


def undistort_image_dir(
    source: Path, target: Path, focal_ratio: float, new_focal_ratio: float, k1: float, k2: float, nearest: bool = False
) -> int:
    """Resample every image in `source` to the undistorted camera; focals are given relative to image width so one
    lens serves every resolution. Masks are resampled nearest-neighbour."""
    target.mkdir(parents=True, exist_ok=True)
    paths = [path for path in sorted(source.iterdir()) if path.suffix.lower() in ('.png', '.jpg', '.jpeg')]
    maps = {}

    def remap_for(width, height):
        if (width, height) not in maps:  # computed once per size; a racing duplicate computes identical maps
            K = np.array([[focal_ratio * width, 0, width / 2], [0, focal_ratio * width, height / 2], [0, 0, 1.0]])
            P = np.array(
                [[new_focal_ratio * width, 0, width / 2], [0, new_focal_ratio * width, height / 2], [0, 0, 1.0]]
            )
            maps[width, height] = cv2.initUndistortRectifyMap(
                opencv(K), np.array([k1, k2, 0, 0.0]), None, opencv(P), (width, height), cv2.CV_32FC1
            )
        return maps[width, height]

    def one(path):
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        mx, my = remap_for(image.shape[1], image.shape[0])
        out = cv2.remap(
            image, mx, my, cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        cv2.imwrite(str(target / path.name), out)

    with ThreadPoolExecutor(THREADS) as pool:
        list(pool.map(one, paths))
    return len(paths)


def radial_camera(model: Path) -> tuple[int, int, float, float, float]:
    """(width, height, focal, k1, k2) of a text model's single RADIAL or SIMPLE_RADIAL (k2 = 0) camera, principal
    point at the centre."""
    lines = [l.split() for l in (model / 'cameras.txt').read_text().splitlines() if l.strip() and not l.startswith('#')]
    if len(lines) != 1 or lines[0][1] not in ('RADIAL', 'SIMPLE_RADIAL'):
        raise ValueError(f'Expected one RADIAL or SIMPLE_RADIAL camera in {model}')
    fields = lines[0]
    width, height = int(fields[2]), int(fields[3])
    focal, cx, cy, k1, k2 = map(float, (fields[4:9] if fields[1] == 'RADIAL' else fields[4:8] + ['0']))
    if abs(cx - width / 2) > 1e-6 or abs(cy - height / 2) > 1e-6:
        raise ValueError('The lens model keeps the principal point at the centre')
    return width, height, focal, k1, k2


def undistort_model(source: Path, target: Path) -> dict:
    """A RADIAL text model as a SIMPLE_PINHOLE one: same poses and points, 2D observations undistorted."""
    width, height, focal, k1, k2 = radial_camera(source)
    new_focal = new_camera(focal, width, height, k1, k2)
    target.mkdir(parents=True, exist_ok=True)
    (target / 'cameras.txt').write_text(
        f'1 SIMPLE_PINHOLE {width} {height} {new_focal!r} {width / 2!r} {height / 2!r}\n'
    )
    out, pose_line = [], True
    for line in (source / 'images.txt').read_text().splitlines():
        if line.startswith('#') or (not line.strip() and pose_line):
            out.append(line)
            continue
        if not pose_line:
            fields = line.split()
            if fields:
                values = np.array(fields, dtype=object).reshape(-1, 3)
                points = undistort_points(values[:, :2].astype(np.float64), focal, new_focal, width, height, k1, k2)
                line = ' '.join(
                    f'{float(x)!r} {float(y)!r} {point_id}' for (x, y), point_id in zip(points, values[:, 2])
                )
        out.append(line)
        pose_line = not pose_line
    (target / 'images.txt').write_text('\n'.join(out) + '\n')
    (target / 'points3D.txt').write_text((source / 'points3D.txt').read_text())
    model = 'RADIAL' if k2 else 'SIMPLE_RADIAL'
    lens = {
        'model': model,
        'width': width,
        'height': height,
        'focal': focal,
        'k1': k1,
        'k2': k2,
        'undistorted_focal': new_focal,
    }
    (target / 'lens.json').write_text(json.dumps(lens, indent=2) + '\n')
    return lens
