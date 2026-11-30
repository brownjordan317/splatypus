"""Neighbouring views for multi-view checks."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def neighbours(rotations: np.ndarray, translations: np.ndarray, count: int,
               band: tuple[float, float] | None = None, shared: np.ndarray | None = None,
               pool: int = 3) -> list[list[int]]:
    """For each frame, the neighbouring frames to compare it with (excluding itself).

    rotations and translations are world-to-camera, as in COLMAP models. By
    default the frames with the most similar viewing direction are taken. With
    band=(low, high) degrees, frames whose direction differs by an angle in the
    band are preferred, closest to its middle first: a depth change only moves a
    patch across neighbouring views in proportion to the angle between them, so
    near-duplicate views cannot resolve millimetre differences. Frames outside
    the band fill in when it holds fewer than count.

    With shared (frames x frames, the share of each frame's sparse points the other also observes, from
    `covisibility`), only the pool x count frames that share the most are candidates, and the band then orders them
    (2026-11-14: on large walk-arounds such as Tanks and Temples Barn, direction alone picks frames from far along the
    path that see a median 8% of the frame's points; PGSR likewise limits its neighbours by distance as well as angle).
    """
    directions = rotations[:, 2, :]                    # camera z axis in world (row 3 of world-to-camera)
    centres = -np.einsum('nji,nj->ni', rotations, translations)
    result = []
    for index in range(len(rotations)):
        angle = np.degrees(np.arccos(np.clip(directions @ directions[index], -1, 1)))
        baseline = np.linalg.norm(centres - centres[index], axis=1)
        angle[index] = np.inf
        angle[baseline < 1e-6] = np.inf               # identical positions give no parallax
        if shared is not None:
            score = shared[index].astype(float).copy()
            score[~np.isfinite(angle)] = -1
            keep = np.argsort(-score)[:pool * count]
            outside = np.ones(len(angle), bool)
            outside[keep] = False
            angle[outside] = np.inf
        order = np.argsort(angle)
        if band is not None:
            low, high = band
            inside = [j for j in np.argsort(np.abs(angle - (low + high) / 2))
                      if low <= angle[j] <= high]
            order = inside + [j for j in order if j not in inside]
        result.append([int(j) for j in order[:count] if np.isfinite(angle[j])])
    return result


def covisibility(model: Path, numbers: list[int]) -> np.ndarray:
    """Share of each frame's sparse points (COLMAP images.txt tracks) that each other frame also observes; rows and
    columns follow `numbers` (frame numbers, the image names' stems)."""
    lines = [line for line in (Path(model) / 'images.txt').read_text().splitlines() if line and not line.startswith('#')]
    points = {}
    for head, observations in zip(lines[::2], lines[1::2]):
        ids = np.array(observations.split()[2::3], dtype=np.int64)
        points[int(Path(head.split()[9]).stem)] = set(ids[ids >= 0].tolist())
    sets = [points.get(n, set()) for n in numbers]
    shared = np.zeros((len(sets), len(sets)), np.float32)
    for i, a in enumerate(sets):
        if a:
            shared[i] = [len(a & b) / len(a) for b in sets]
    return shared
