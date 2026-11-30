#!/usr/bin/env python3
"""π³X depth over the whole capture, in our cameras' frame: a seed for the plane search (experimental, research use only).

π³X (Wang et al., "π³: Scalable Permutation-Equivariant Visual Geometry Learning", 2025; https://github.com/yyfz233/Pi3;
code BSD-3-Clause, Pi3X weights CC BY-NC 4.0) sees many frames in one pass, so its frames agree with each other, and it
keeps thin parts: on Tanks and Temples Truck the side mirror reaches the mesh only when the search is seeded with it
(2026-11-08; F 62.40 with it, 56.83 without, and no mirror).

A capture too large for one pass is split into interleaved groups (every Nth frame), so each pass spans the whole
capture and together they cover every frame. One global scale per group, from its camera centres fitted to ours
(Umeyama, TPAMI 1991), keeps that agreement; fitting each frame on its own would not. --order picks interleaved passes
(the default), consecutive runs or reversed runs, so the same capture can be read in several orders and compared. Photos are read at full resolution and
resized once to π³'s input size. Writes <frame>_grounded.npy on the working grid and candidate.json.
Promoted from runs/tnt_diag/ff_depth.py. Runs in the main environment with third_party/pi3 on the path.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from recon.common.progress import done
from recon.common.trajectory import load_poses

PI3 = Path(__file__).resolve().parents[3] / 'third_party' / 'pi3'


def model_grid(width: int, height: int, pixels: int = 255000) -> tuple[int, int]:
    """π³'s uniform input size (pi3/utils/basic.py load_images_as_tensor): about `pixels`, sides multiples of 14."""
    scale = math.sqrt(pixels / (width * height))
    k, m = round(width * scale / 14), round(height * scale / 14)
    while (k * 14) * (m * 14) > pixels:
        if k / m > width / height:
            k -= 1
        else:
            m -= 1
    return max(1, k) * 14, max(1, m) * 14


def ordered_groups(count: int, per_pass: int, order: str) -> list[list[int]]:
    """Frame indices per forward pass. interleaved: every Nth frame, each pass spanning the whole capture (global consistency);
    consecutive: runs of neighbouring frames overlapping by a quarter (local consistency, the sequence as it was shot);
    reversed: the consecutive runs, each fed back to front."""
    if order == 'interleaved':
        return interleaved_groups(count, per_pass)
    step = max(1, per_pass * 3 // 4)
    starts = list(range(0, max(count - per_pass, 0) + 1, step))
    if starts[-1] + per_pass < count:
        starts.append(count - per_pass)
    runs = [list(range(s, min(s + per_pass, count))) for s in starts]
    return [r[::-1] for r in runs] if order == 'reversed' else runs


def interleaved_groups(count: int, per_pass: int) -> list[list[int]]:
    """Indices of `count` frames in groups of at most `per_pass`: every Nth frame, so each group spans the capture."""
    groups = max(1, math.ceil(count / per_pass))
    return [list(range(start, count, groups)) for start in range(groups)]


def centre_scale(ours: np.ndarray, theirs: np.ndarray) -> tuple[float, float]:
    """Scale taking `theirs` camera centres onto `ours` (Umeyama), and the median residual after the fit."""
    a, b = theirs - theirs.mean(0), ours - ours.mean(0)
    u, d, vt = np.linalg.svd(b.T @ a / len(a))
    flip = np.diag([1, 1, np.sign(np.linalg.det(u @ vt))])
    scale = float(np.trace(np.diag(d) @ flip) / (a**2).sum(1).mean())
    return scale, float(np.median(np.linalg.norm(scale * a @ (u @ flip @ vt).T - b, axis=1)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('images', type=Path, help='Full-resolution photos (<frame>.png)')
    parser.add_argument('--trajectory', type=Path, required=True, help='Our cameras (trajectory.csv)')
    parser.add_argument('--frames', type=Path, required=True, help='Working frames: the grid the depth is written on')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument(
        '--per-pass',
        type=int,
        default=84,
        help='Most frames in one forward pass (84 fit a 24 GB card at Truck\'s frame size)',
    )
    parser.add_argument(
        '--order',
        choices=('interleaved', 'consecutive', 'reversed'),
        default='interleaved',
        help='How frames are grouped into passes; a frame in several passes keeps the median of its depths',
    )
    parser.add_argument('--checkpoint', default='yyfz233/Pi3X')
    args = parser.parse_args()
    sys.path.insert(0, str(PI3))
    from pi3.models.pi3x import Pi3X

    ours = load_poses(args.trajectory)
    paths = sorted(
        x for x in args.images.iterdir() if x.suffix.lower() in ('.png', '.jpg', '.jpeg') and int(x.stem) in ours
    )
    if not paths:
        parser.error(f'No photos of registered frames in {args.images}')
    height, width = cv2.imread(str(next(iter(sorted(args.frames.glob('*.png')))))).shape[:2]
    source_h, source_w = cv2.imread(str(paths[0])).shape[:2]
    grid_w, grid_h = model_grid(source_w, source_h)
    network = Pi3X.from_pretrained(args.checkpoint).eval()
    network.disable_multimodal()
    network = network.cuda()
    # The camera head's SVD creates cuSOLVER's handle on first use, after a pass has filled the card; on 2026-11-25 (Truck,
    # make construct) that creation failed (CUSOLVER_STATUS_INTERNAL_ERROR). A tiny SVD now creates it while memory is free;
    # the handle is reused, so the outputs are unchanged.
    torch.linalg.svd(torch.eye(3, device='cuda')[None])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report, stacks = [], {}
    for indices in ordered_groups(len(paths), args.per_pass, args.order):
        chosen = [paths[i] for i in indices]
        images = np.stack(
            [
                cv2.resize(
                    cv2.cvtColor(cv2.imread(str(x)), cv2.COLOR_BGR2RGB), (grid_w, grid_h), interpolation=cv2.INTER_AREA
                )
                for x in chosen
            ]
        )
        tensor = torch.from_numpy(images.astype(np.float32) / 255).permute(0, 3, 1, 2)[None].cuda()
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            predicted = network(imgs=tensor)
        depth = predicted['local_points'][0].float()[..., 2].cpu().numpy()
        centres = predicted['camera_poses'][0].float().cpu().numpy()[:, :3, 3]
        del predicted, tensor
        torch.cuda.empty_cache()
        frames = [int(x.stem) for x in chosen]
        scale, residual = centre_scale(np.array([ours[f][1] for f in frames]), centres)
        for i, frame in enumerate(frames):
            z = cv2.resize(depth[i], (width, height), interpolation=cv2.INTER_LINEAR)
            stacks.setdefault(frame, []).append(np.where(z > 0, z * scale, 0).astype(np.float32))
        report.append(
            {
                'frames': len(frames),
                'first': frames[0],
                'last': frames[-1],
                'scale': scale,
                'centre_residual_median': residual,
            }
        )
    for frame, zs in stacks.items():
        np.save(
            args.output_dir / f'{frame:08d}_grounded.npy',
            np.median(np.stack(zs), 0).astype(np.float32) if len(zs) > 1 else zs[0],
        )
    (args.output_dir / 'candidate.json').write_text(
        json.dumps({'order': args.order, 'passes': report}, indent=2) + '\n'
    )
    done(f'π³X depth for {len(paths)} frames in {len(report)} pass(es) -> {args.output_dir}')


if __name__ == '__main__':
    main()
