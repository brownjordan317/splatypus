#!/usr/bin/env python3
"""Link per-photo specular candidates (recon.depth.specular_detect) into objects across the whole capture, and correct them
offline (experimental).

A candidate's own depth cannot place it: inside glass or chrome the depth follows the reflection. So each candidate is placed
in 3D by its rim, the ring of pixels just outside its mask, which lies on the solid frame around it. Candidates whose rims
share most of their 3D patches (most of the larger rim, same label) are the same object.

Each object is then checked against every photo, not just the ones that detected it: its rim points are projected into each
photo, and the photo counts as seeing the object when most of those points land in the image unhidden (the photo's own depth
there is not clearly in front of them; "clearly" is 3 robust deviations of the rim's own depth residuals between photos that
detected it). An object is kept when it was detected in most of the photos that see it, and in at least two (the
multi-view rule: one photo's word never decides). For a kept object, a photo that sees it but missed it gets its mask from the
projected rim (the filled hull of the rim points, minus anything clearly in front of the object); a detection the object's rim does not support is dropped.

Output: <frame>_objects.npz (masks n x H x W, object ids, filled: whether the mask came from the projected rim), objects.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from recon.common.camera import frame_intrinsics
from recon.common.progress import bar, done
from recon.common.trajectory import load_poses


def rim_of(mask: np.ndarray, depth: np.ndarray, ring: int = 6) -> np.ndarray:
    """Pixels just outside the mask that have depth."""
    dilated = cv2.dilate(mask.astype(np.uint8), np.ones((2 * ring + 1,) * 2, np.uint8)) > 0
    return dilated & ~mask & (depth > 0)


def hull_mask(points_xy: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """The filled convex hull of 2D points."""
    m = np.zeros(shape, np.uint8)
    if len(points_xy) >= 3:
        cv2.fillConvexPoly(m, cv2.convexHull(np.round(points_xy).astype(np.int32)), 1)
    return m > 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--detect-dir', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--trajectory', type=Path, required=True)
    parser.add_argument('--depth-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--voxel-px', type=float, default=8.0, help='Rim patch size in pixels at the median depth')
    args = parser.parse_args()
    from scipy import sparse
    from recon.depth.consensus import scaled_keys

    t0 = time.time()
    poses, K = load_poses(args.trajectory), frame_intrinsics(args.model)
    frames = sorted(
        f
        for f in poses
        if (args.detect_dir / f'{f:08d}_detect.npz').is_file() and (args.depth_dir / f'{f:08d}_grounded.npy').is_file()
    )
    depth = {f: np.load(args.depth_dir / f'{f:08d}_grounded.npy').astype(np.float32) for f in frames}
    H, W = depth[frames[0]].shape
    v, u = np.mgrid[:H, :W].astype(np.float32)
    focal = float(np.median([K[f][0, 0] for f in frames]))
    median_depth = float(np.median([np.median(depth[f][depth[f] > 0]) for f in frames[::8]]))
    voxel = args.voxel_px * median_depth / focal
    origin = np.min([c for _, c in poses.values()], 0) - 4096 * voxel

    def world(f, rows, cols):
        k, (R, c), z = K[f], poses[f], depth[f][rows, cols]
        return np.stack(((cols + 0.5 - k[0, 2]) / k[0, 0] * z, (rows + 0.5 - k[1, 2]) / k[1, 1] * z, z), -1) @ R.T + c

    # 1. every candidate's rim in 3D
    candidates = []  # (frame, index in its file, phrase, score, rim points)
    for f in bar(frames, desc='Candidate rims', unit='frame'):
        d = np.load(args.detect_dir / f'{f:08d}_detect.npz')
        for i, (m, ph, s) in enumerate(zip(d['masks'], d['phrases'], d['scores'])):
            if m.mean() > 0.5:  # most of the photo: not an object
                continue
            rows, cols = np.nonzero(rim_of(m, depth[f]))
            if len(rows) < 30:
                continue
            pick = np.random.default_rng(len(candidates)).permutation(len(rows))[:400]
            candidates.append((f, i, str(ph), float(s), world(f, rows[pick], cols[pick])))
    # 2. link candidates that share most of their rim patches
    # no candidates (a scene with nothing glassy, e.g. DTU scan63, 2026-11-12) links to no objects and writes empty masks
    if candidates:
        rows_, cols_ = [], []
        for j, c in enumerate(candidates):
            k = np.unique(scaled_keys(c[4], origin, voxel, np.zeros(len(c[4]), np.int64)))
            rows_.append(np.full(len(k), j))
            cols_.append(k)
        keys = np.concatenate(cols_)
        index = np.unique(keys, return_inverse=True)[1]
        member = sparse.csr_matrix(
            (np.ones(len(keys), np.float32), (np.concatenate(rows_), index)), shape=(len(candidates), index.max() + 1)
        )
        size = np.asarray(member.sum(1)).ravel()
        shared = (member @ member.T).tocoo()
        parent = list(range(len(candidates)))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for i, j, n in zip(shared.row, shared.col, shared.data):
            # most of the LARGER rim must be shared, and the label must match: sharing most of the smaller one let a
            # detection covering a whole cab absorb its windows and chain them into one object seen from nowhere (2026-11-11)
            if i < j and n * 2 > max(size[i], size[j]) and candidates[i][2] == candidates[j][2]:
                parent[find(i)] = find(j)
    objects = {}
    for j in range(len(candidates)):
        objects.setdefault(find(j), []).append(j)
    t_link = time.time() - t0

    # 3. check each object against every photo
    def project(f, pts):
        R, c = poses[f]
        k = K[f]
        local = (pts - c) @ R
        z = local[:, 2]
        x = local[:, 0] / np.maximum(z, 1e-9) * k[0, 0] + k[0, 2]
        y = local[:, 1] / np.maximum(z, 1e-9) * k[1, 1] + k[1, 2]
        inside = (z > 0) & (x >= 0) & (x < W) & (y >= 0) & (y < H)
        seen = np.zeros(len(pts), np.float32)
        seen[inside] = depth[f][y[inside].astype(int), x[inside].astype(int)]
        return x, y, z, inside, seen

    residuals = []
    for members in objects.values():
        if len({candidates[j][0] for j in members}) < 2:
            continue
        pts = np.concatenate([candidates[j][4] for j in members])
        for f in {candidates[j][0] for j in members}:
            _, _, z, inside, seen = project(f, pts)
            ok = inside & (seen > 0)
            residuals.append(((z[ok] - seen[ok]) / z[ok]))
    r = np.concatenate(residuals) if residuals else np.zeros(1)
    tolerance = 3 * 1.4826 * float(np.median(np.abs(r - np.median(r))))
    kept, out = [], {f: ([], [], []) for f in frames}
    for oid, (root, members) in enumerate(objects.items()):
        detected = {}
        for j in members:
            detected.setdefault(candidates[j][0], []).append(j)
        if len(detected) < 2:
            continue
        pts = np.concatenate([candidates[j][4] for j in members])
        sees = []
        for f in frames:
            x, y, z, inside, seen = project(f, pts)
            unhidden = inside & ~((seen > 0) & (seen < z * (1 - tolerance)))
            if unhidden.mean() > 0.5:
                sees.append((f, x[unhidden], y[unhidden], float(np.min(z[unhidden]))))
        seen_frames = {f for f, _, _, _ in sees}
        hits = len(set(detected) & seen_frames)
        if not seen_frames or hits * 2 <= len(seen_frames):
            continue
        phrases = [candidates[j][2] for j in members]
        kept.append(
            {
                'object': oid,
                'phrase': max(set(phrases), key=phrases.count),
                'detected_in': len(detected),
                'seen_by': len(seen_frames),
                'filled_in': len(seen_frames - set(detected)),
            }
        )
        for f, x, y, nearest in sees:
            if f in detected:
                d = np.load(args.detect_dir / f'{f:08d}_detect.npz')['masks']
                m = np.zeros((H, W), bool)
                for j in detected[f]:
                    m |= d[candidates[j][1]]
                filled = False
            else:
                m = hull_mask(np.stack([x, y], 1), (H, W))
                # whatever is clearly nearer than the object's nearest rim point is in front of it (a person walking past)
                m &= ~((depth[f] > 0) & (depth[f] < nearest * (1 - tolerance)))
                rim = rim_of(m, depth[f])
                m &= ~rim
                filled = True
            if m.any():
                out[f][0].append(m)
                out[f][1].append(oid)
                out[f][2].append(filled)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for f, (ms, ids, filled) in out.items():
        np.savez_compressed(
            args.output_dir / f'{f:08d}_objects.npz',
            masks=np.array(ms, bool).reshape(-1, H, W),
            ids=np.array(ids, int),
            filled=np.array(filled, bool),
        )
    report = {
        'candidates': len(candidates),
        'linked_objects': len(objects),
        'kept_objects': len(kept),
        'tolerance': tolerance,
        'seconds': {'link': t_link, 'total': time.time() - t0},
        'objects': kept,
    }
    (args.output_dir / 'objects.json').write_text(json.dumps(report, indent=1) + '\n')
    done(
        f"{len(candidates):,} candidates -> {len(objects):,} linked -> {len(kept)} kept across views "
        f"({sum(o['filled_in'] for o in kept)} masks filled in from neighbours); {time.time() - t0:.0f} s"
    )


if __name__ == '__main__':
    main()
