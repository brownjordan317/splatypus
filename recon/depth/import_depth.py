#!/usr/bin/env python3
"""Bring any depth model's output into the pipeline as one more depth candidate.

A new depth network needs no code in this project: run it on the run's working frames, save one depth map per frame,
and import the folder. Each map is resized to the working grid and grounded exactly as the built-in networks' are: a
robust scale-and-shift fit to the camera solve's sparse points observed in that frame (`recon.depth.grounding.ground`,
in depth or in inverse depth for disparity-like models), and a frame whose fit misses those points by more than
--max-relative-error (3% by default, as DA3 and VGGT) is left out. The result is the format every candidate uses,
<frame>_grounded.npy in map units plus candidate.json, so it can be passed straight to the final pass:

    python3 -m recon.depth.import_depth RUN/prepared MY_DEPTH --model RUN/poses/sparse_txt --output-dir RUN/depth/mine
    make recipe RUN=... RECIPE_PRIORS='mine=RUN/depth/mine'

Input: MY_DEPTH/<frame>.{npy,npz,png,tif,tiff,exr}, one per frame of SEQUENCE/frames (the same 8-digit stem), at any
resolution and scale. 16-bit PNG and TIFF are read as raw values (the fit removes their units); .npz takes its first
array. Zero, negative and non-finite values mean "no depth". Frames without a file are simply not candidates there.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from recon.common.colmap import parse_model
from recon.depth.grounding import ground, object_anchors, point_table

SUFFIXES = ('.npy', '.npz', '.png', '.tif', '.tiff', '.exr')


def read_depth(path: Path) -> np.ndarray:
    """A depth map as float32, with 0 wherever the value is not a positive finite number."""
    if path.suffix == '.npy':
        depth = np.load(path)
    elif path.suffix == '.npz':
        with np.load(path) as archive:
            depth = archive[archive.files[0]]
    else:
        depth = cv2.imread(str(path), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_UNCHANGED)
        if depth is None:
            raise ValueError(f'Cannot read {path}')
    depth = np.squeeze(np.asarray(depth, dtype=np.float32))
    if depth.ndim != 2:
        raise ValueError(f'{path}: expected one channel, got shape {depth.shape}')
    return np.where(np.isfinite(depth) & (depth > 0), depth, 0).astype(np.float32)


def find_depth(directory: Path, number: int) -> Path | None:
    for suffix in SUFFIXES:
        path = directory / f'{number:08d}{suffix}'
        if path.is_file():
            return path
    return None


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        'sequence', type=Path, help='Prepared sequence (frames/ sets the working grid, masks/ the anchors)'
    )
    parser.add_argument('depth_dir', type=Path, help='One depth map per frame, named <frame>.<npy|npz|png|tif|exr>')
    parser.add_argument('--model', type=Path, required=True, help='The run\'s COLMAP text model (poses/sparse_txt)')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument(
        '--space',
        choices=('depth', 'inverse'),
        default='depth',
        help='What the model predicts up to scale and shift: depth, or inverse depth (disparity)',
    )
    parser.add_argument(
        '--regions', type=int, default=1, help='Separate scale fits per image region (as --grounding-regions)'
    )
    parser.add_argument(
        '--max-relative-error',
        type=float,
        default=0.03,
        help='Leave out a frame whose fit misses its sparse points by more than this (median, relative)',
    )
    parser.add_argument('--name', help='Label stored in candidate.json (default: the depth folder name)')
    args = parser.parse_args(argv)
    _, points, frames = parse_model(args.model)
    points = point_table(points)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    for number, rotation, translation, observations in frames:
        frame = cv2.imread(str(args.sequence / 'frames' / f'{number:08d}.png'), cv2.IMREAD_UNCHANGED)
        source = find_depth(args.depth_dir, number)
        if frame is None or source is None:
            reports.append(
                {'frame': number, 'rejected': True, 'reason': 'no working frame' if frame is None else 'no depth file'}
            )
            continue
        height, width = frame.shape[:2]
        depth = read_depth(source)
        if depth.shape != (height, width):
            # nearest keeps "no depth" pixels from bleeding into their neighbours
            depth = cv2.resize(depth, (width, height), interpolation=cv2.INTER_NEAREST)
        mask = cv2.imread(str(args.sequence / 'masks' / f'{number:08d}.png'), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            mask = np.full((height, width), 255, np.uint8)
        try:
            coords, target = object_anchors(observations, points, rotation, translation, mask)
            valid = (
                depth[
                    np.clip(np.rint(coords[:, 1]).astype(int), 0, height - 1),
                    np.clip(np.rint(coords[:, 0]).astype(int), 0, width - 1),
                ]
                > 0
            )
            if valid.sum() < 30:
                raise ValueError(f'Only {int(valid.sum())} sparse points fall on predicted depth')
            # ground() fits in the space the map is affine in and returns depth either way
            grounded, report = ground(depth, args.space, coords[valid], target[valid], args.regions)
            grounded = np.where(depth > 0, grounded, 0).astype(np.float32)
            rejected = (not np.isfinite(report['relative_anchor_error'])) or report[
                'relative_anchor_error'
            ] > args.max_relative_error
        except ValueError as error:
            report, rejected = {'reason': str(error)}, True
        if not rejected:
            np.save(args.output_dir / f'{number:08d}_grounded.npy', grounded)
        reports.append(
            {
                'frame': number,
                'rejected': bool(rejected),
                'source': source.name,
                **{k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in report.items()},
            }
        )
    kept = sum(not row['rejected'] for row in reports)
    summary = {
        'model': args.name or args.depth_dir.name,
        'imported_from': str(args.depth_dir),
        'space': args.space,
        'regions': args.regions,
        'max_relative_error': args.max_relative_error,
        'frames': len(reports),
        'kept': kept,
        'per_frame': reports,
    }
    (args.output_dir / 'candidate.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(f'{summary["model"]}: {kept}/{len(reports)} frames grounded -> {args.output_dir}')
    return summary


if __name__ == '__main__':
    main()
