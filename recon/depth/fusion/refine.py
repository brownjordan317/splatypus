#!/usr/bin/env python3
"""Fine-tune fused object depth against full-resolution images (plane sweep).

After the model choice (recon.depth.fusion.filter), each object pixel's depth
is swept over a narrow band of relative offsets around it. Every offset is
scored photometrically against neighbouring views
(recon.depth.fusion.photometric), the scores are averaged over a window (cost
aggregation, as in local stereo; Scharstein and Szeliski, IJCV 2002), a
quadratic penalty keeps depth near the chosen model's, and the best offset is
refined to sub-step precision with a parabola through its neighbours. A pixel
moves only if the images prefer the new depth to the old one by a margin, so
textureless regions keep the model depth. Neighbours are taken 10-35 degrees
away by default: at a few degrees, as in densely sampled captures, a
millimetre of depth moves a patch by a fraction of a pixel.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from recon.common.colmap import parse_model
from recon.common.progress import bar, done, spinner
from recon.depth.fusion.photometric import Images, camera_normals, ncc_scores, pool
from recon.depth.fusion.views import neighbours


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--masks-dir', type=Path, required=True)
    parser.add_argument('--depth-dir', type=Path, required=True, help='Fused depth to refine')
    parser.add_argument('--images', type=Path, required=True, help='Full-resolution frames (numbered files)')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--range', type=float, default=0.006, help='Largest relative depth change tried')
    parser.add_argument('--steps', type=int, default=13, help='Depths tried across the band (odd)')
    parser.add_argument('--window', type=int, default=15, help='Cost aggregation window in working pixels')
    parser.add_argument(
        '--penalty', type=float, default=0.02, help='Score cost of moving the full range away from the model depth'
    )
    parser.add_argument(
        '--margin', type=float, default=0.01, help='Required score gain over the model depth before a pixel moves'
    )
    parser.add_argument(
        '--slanted',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='Tilt patches to the surface normal of the fused depth',
    )
    parser.add_argument(
        '--passes', type=int, default=1, help='Sweeps per frame, each around the previous result (the band re-centres)'
    )
    parser.add_argument('--neighbours', type=int, default=6)
    parser.add_argument(
        '--angle-band',
        type=float,
        nargs=2,
        metavar=('LOW', 'HIGH'),
        default=(10.0, 35.0),
        help='Prefer neighbours whose viewing direction differs by this many degrees; '
        'close views cannot resolve millimetre depth changes',
    )
    parser.add_argument('--radius', type=int, default=4)
    parser.add_argument('--stride', type=int, default=2)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if args.steps < 3 or args.steps % 2 == 0:
        parser.error('--steps must be odd and at least 3')
    device = args.device
    intrinsics, _, frames = parse_model(args.model)
    numbers = [number for number, *_ in frames]
    T = lambda value: torch.as_tensor(value, dtype=torch.float32, device=device)
    K = {i: T(intrinsics[number]) for i, number in enumerate(numbers)}
    R = {i: T(rotation) for i, (_, rotation, _, _) in enumerate(frames)}
    t = {i: T(translation) for i, (_, _, translation, _) in enumerate(frames)}
    near = neighbours(
        np.stack([f[1] for f in frames]), np.stack([f[2] for f in frames]), args.neighbours, tuple(args.angle_band)
    )
    available = [i for i, number in enumerate(numbers) if (args.depth_dir / f'{number:08d}_grounded.npy').is_file()]
    width = np.load(args.depth_dir / f'{numbers[available[0]]:08d}_grounded.npy').shape[1]
    with spinner('Loading full-resolution images'):
        images = Images(args.images, numbers, width, device)
    offsets = np.linspace(-args.range, args.range, args.steps)
    centre = args.steps // 2
    penalty = args.penalty * (offsets / args.range) ** 2

    def scores(depth: np.ndarray, index: int, number: int):
        """The GPU part of one sweep: NCC of the object pixels at every depth tried (None if the frame has none)."""
        mask = (cv2.imread(str(args.masks_dir / f'{number:08d}.png'), cv2.IMREAD_GRAYSCALE) > 127) & (depth > 0)
        grid = np.zeros_like(mask)
        grid[:: args.stride, :: args.stride] = True
        v, u = np.nonzero(mask & grid)
        if not len(u):
            return None
        base = T(depth[v, u])
        normals = T(camera_normals(depth, intrinsics[number])[v, u]) if args.slanted else None
        shared, tu, tv = {}, T(u), T(v)  # the reference patch, computed once for all offsets
        return (
            mask,
            grid,
            v,
            u,
            [
                ncc_scores(
                    images,
                    index,
                    near[index],
                    K,
                    R,
                    t,
                    base * float(np.exp(offset)),
                    tu,
                    tv,
                    args.radius,
                    normals=normals,
                    cache=shared,
                )
                .cpu()
                .numpy()
                for offset in offsets
            ],
        )

    def sweep(depth: np.ndarray, index: int, number: int, scored=None) -> np.ndarray:
        """One plane sweep of the frame's object pixels around their current depth (`scored`: its GPU part, if done)."""
        scored = scored if scored is not None else scores(depth, index, number)
        if scored is None:
            return depth
        mask, grid, v, u, ncc = scored
        height, width = depth.shape
        cost = np.empty((args.steps, height, width), np.float32)
        for k, score in enumerate(ncc):
            values = np.zeros((height, width), np.float32)
            values[v, u] = score
            cost[k] = pool(values, mask & grid, args.window) - penalty[k]
        cost = np.nan_to_num(cost, nan=-np.inf)
        best = cost.argmax(0)
        inner = np.clip(best, 1, args.steps - 2)
        left = np.take_along_axis(cost, (inner - 1)[None], 0)[0]
        middle = np.take_along_axis(cost, inner[None], 0)[0]
        right = np.take_along_axis(cost, (inner + 1)[None], 0)[0]
        curvature = left - 2 * middle + right
        with np.errstate(all='ignore'):
            shift = np.where(curvature < 0, 0.5 * (left - right) / curvature, 0)
        shift = np.where((best == inner) & np.isfinite(shift), np.clip(shift, -0.5, 0.5), 0)
        change = offsets[best] + shift * (offsets[1] - offsets[0])
        gain = cost.max(0) - cost[centre]
        moved = mask & np.isfinite(gain) & (gain > args.margin)
        return np.where(moved, depth * np.exp(change), depth).astype(np.float32)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    reports = []

    def finish(index, number, original, depth):
        object_pixels = (cv2.imread(str(args.masks_dir / f'{number:08d}.png'), cv2.IMREAD_GRAYSCALE) > 127) & (
            original > 0
        )
        changed = object_pixels & (depth != original)
        np.save(args.output_dir / f'{number:08d}_grounded.npy', depth)
        ratio = np.abs(np.log(np.where(changed, depth / np.where(changed, original, 1), 1)))
        return {
            'frame': number,
            'object_pixels': int(object_pixels.sum()),
            'moved': int(changed.sum()),
            'median_change_pct': float(np.median(ratio[changed]) * 100) if changed.any() else 0.0,
        }

    with torch.inference_mode():
        if args.passes == 1:
            # Frames are independent with one pass: each frame's CPU work (pooling, choosing, saving) runs on a worker
            # while the GPU scores the next frame. The same operations in the same order per frame, so the output is
            # bit for bit what the sequential loop wrote (2026-11-12; about 30% of a frame was CPU work).
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(1) as worker:
                pending = []
                for index in bar(available, desc='Photometric refinement', unit='frame'):
                    number = numbers[index]
                    depth = np.load(args.depth_dir / f'{number:08d}_grounded.npy').astype(np.float32)
                    scored = scores(depth, index, number)
                    pending.append(
                        worker.submit(
                            lambda i=index, n=number, d=depth, s=scored: finish(
                                i, n, d.copy(), sweep(d, i, n, s) if s is not None else d
                            )
                        )
                    )
                reports = [f.result() for f in pending]
        else:
            for index in bar(available, desc='Photometric refinement', unit='frame'):
                number = numbers[index]
                depth = np.load(args.depth_dir / f'{number:08d}_grounded.npy').astype(np.float32)
                original = depth.copy()
                for _ in range(args.passes):
                    depth = sweep(depth, index, number)
                reports.append(finish(index, number, original, depth))
    moved = sum(row['moved'] for row in reports) / max(sum(row['object_pixels'] for row in reports), 1)
    summary = {
        'method': 'aggregated photometric plane sweep around fused depth',
        'range': args.range,
        'passes': args.passes,
        'steps': args.steps,
        'window': args.window,
        'penalty': args.penalty,
        'margin': args.margin,
        'moved_fraction': moved,
        'frames': len(reports),
        'per_frame': reports,
    }
    (args.output_dir / 'hybrid_depth.json').write_text(json.dumps(summary, indent=2) + '\n')
    done(f'Photometric refinement: {moved:.0%} of object pixels moved')


if __name__ == '__main__':
    main()
