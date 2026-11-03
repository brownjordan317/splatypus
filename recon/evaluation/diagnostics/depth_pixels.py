#!/usr/bin/env python3
"""Depth error in pixels: how far each depth source sits from the reference, against the pixel footprint (diagnostic).

A benchmark threshold only means something relative to what one pixel covers: Tanks and Temples scores Truck at
5 mm, about one pixel's footprint at our working resolution, while a MobileBrick object is seen at a fraction of
a millimetre per pixel. So each source's per-pixel z error is reported both in millimetres and in footprints
(|z - z_ref| * f / z_ref, the error in pixels of depth at that distance). The reference is rendered into the
run's own cameras by `oracle_depth.reference_in_map`, placed by surface fit to our object mesh, on object-mask
pixels the reference covers.

With --breakdown SOURCE, that source's pixel error is also split by what might explain it: image texture (grey
gradient magnitude, 5 px box mean), viewing angle (ray against the reference surface normal), distance to the
nearest depth edge (reference silhouette or a jump of over 2% in reference depth) and distance from the image
centre (as a share of the half-diagonal: uncorrected lens distortion grows outwards). Each factor is cut at its
pooled quartiles; per bin it reports the median error and the share of all pixels over 2 px that fall in it.

  python3 -m recon.evaluation.diagnostics.depth_pixels jeep audi convertible big_ben
  python3 -m recon.evaluation.diagnostics.depth_pixels jeep audi convertible big_ben --sources gaussian --breakdown gaussian
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from recon.common.camera import frame_intrinsics
from recon.common.trajectory import load_poses
from recon.evaluation.diagnostics.oracle_depth import reference_in_map, render_depth
from recon.evaluation.metrics.mesh import similarity

SOURCES = ('da3', 'moge_scene', 'vggt', 'patchmatch', 'fused', 'fused_refined', 'consistent', 'gaussian',
           'gaussian_geo', 'gaussian_from_judge')


def footprint_errors(depth: np.ndarray, reference: np.ndarray, focal: float, keep: np.ndarray) -> np.ndarray:
    """|z - z_ref| in pixels of depth at the reference distance, on `keep` pixels where both have depth."""
    valid = keep & (depth > 0) & (reference > 0)
    return np.abs(depth[valid] - reference[valid]) * focal / reference[valid]


def reference_normals(scene, K: np.ndarray, rotation: np.ndarray, center: np.ndarray, height: int,
                      width: int) -> tuple[np.ndarray, np.ndarray]:
    """Per pixel, the cosine between the viewing ray and the reference surface normal, and the reference z-depth."""
    v, u = np.mgrid[:height, :width].astype(np.float32)
    directions = np.stack(((u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)), -1) @ rotation.T
    rays = np.concatenate((np.broadcast_to(center, directions.shape), directions), -1).reshape(-1, 6)
    hit = scene.cast_rays(o3d.core.Tensor(rays.astype(np.float32)))
    t = hit['t_hit'].numpy()
    unit = rays[:, 3:] / np.linalg.norm(rays[:, 3:], axis=1, keepdims=True)
    cosine = np.abs((hit['primitive_normals'].numpy() * unit).sum(1))
    return cosine.reshape(height, width), np.where(np.isfinite(t), t, 0).reshape(height, width).astype(np.float32)


def factors(image: np.ndarray, reference: np.ndarray, cosine: np.ndarray, K: np.ndarray) -> dict[str, np.ndarray]:
    """Per-pixel candidate explanations of depth error (see the module docstring)."""
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gradient = np.hypot(cv2.Sobel(grey, cv2.CV_32F, 1, 0), cv2.Sobel(grey, cv2.CV_32F, 0, 1))
    hit = reference > 0
    padded = np.pad(reference, 1, mode='edge')
    neighbours = np.stack([padded[1 + dy:padded.shape[0] - 1 + dy, 1 + dx:padded.shape[1] - 1 + dx]
                           for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1))])
    jump = np.abs(neighbours - reference).max(0) > .02 * np.maximum(reference, 1e-9)
    edge = (~hit) | jump | (neighbours == 0).any(0)
    height, width = reference.shape
    v, u = np.mgrid[:height, :width]
    return {'texture': cv2.blur(gradient, (5, 5)),
            'angle_deg': np.degrees(np.arccos(np.clip(cosine, 0, 1))),
            'edge_px': cv2.distanceTransform((~edge).astype(np.uint8), cv2.DIST_L2, 3),
            'radius': np.hypot(u - K[0, 2], v - K[1, 2]) / np.hypot(width / 2, height / 2)}


def breakdown(errors: np.ndarray, values: dict[str, np.ndarray], gross: float = 2.) -> dict:
    """Median error and share of gross (> `gross` px) pixels per quartile bin of each factor."""
    report = {}
    bad = errors > gross
    for name, value in values.items():
        edges = np.quantile(value, [0, .25, .5, .75, 1])
        bins = np.clip(np.searchsorted(edges, value, side='right') - 1, 0, 3)
        report[name] = [{'from': float(edges[b]), 'to': float(edges[b + 1]),
                         'median_px': float(np.median(errors[bins == b])),
                         'gross_share_pct': float(bad[bins == b].sum() / max(bad.sum(), 1) * 100)} for b in range(4)]
    return report


def summary(values: np.ndarray) -> dict:
    return {'median': float(np.median(values)), 'p90': float(np.percentile(values, 90)),
            **{f'within_{t}': float((values <= t).mean() * 100) for t in (.5, 1, 2)}}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('scenes', nargs='+')
    p.add_argument('--runs', type=Path, default=Path('runs/real/dev_sources/mesh'), help='<runs>/<scene>/gaussian')
    p.add_argument('--data', type=Path, default=Path('runs/real/mobilebrick_dataset/test'))
    p.add_argument('--masks', type=Path, default=Path('runs/real/mobilebrick_benchmark'))
    p.add_argument('--sources', nargs='+', default=SOURCES)
    p.add_argument('--breakdown', help='Split this source\'s error by texture, angle, edge distance and radius')
    p.add_argument('--output', type=Path, default=Path('runs/real/dev_sources/depth_pixels.json'))
    a = p.parse_args()
    report = {}
    pooled = {s: ([], []) for s in a.sources}
    explained = ([], {})
    for scene in a.scenes:
        run = a.runs / scene / 'gaussian'
        trajectory, pose_dir = run / 'poses/export/trajectory.csv', a.data / scene / 'pose'
        mm_per_unit = similarity(trajectory, pose_dir)[3] * 1000
        world = reference_in_map(trajectory, pose_dir, a.data / scene / 'mesh/gt_mesh.ply', run / 'mesh/object.ply')
        poses, intrinsics = load_poses(trajectory), frame_intrinsics(run / 'poses/sparse_txt')
        errors = {s: ([], []) for s in a.sources}
        footprint = []
        for frame in sorted(poses):
            first = run / 'depth' / a.sources[0] / f'{frame:08d}_grounded.npy'
            if not first.is_file():
                continue
            shape = np.load(first).shape
            mask = cv2.imread(str(a.masks / scene / 'masks' / f'{frame:08d}.png'), cv2.IMREAD_GRAYSCALE)
            mask = cv2.resize(mask, shape[::-1], interpolation=cv2.INTER_NEAREST) > 127
            K = intrinsics[frame]
            if a.breakdown:
                cosine, reference = reference_normals(world, K, *poses[frame], *shape)
            else:
                reference = render_depth(world, K, *poses[frame], *shape)
            focal = (K[0, 0] + K[1, 1]) / 2
            seen = mask & (reference > 0)
            footprint.append(reference[seen] / focal * mm_per_unit)
            for s in a.sources:
                path = run / 'depth' / s / f'{frame:08d}_grounded.npy'
                if not path.is_file():
                    continue
                depth = np.load(path)
                valid = seen & (depth > 0)
                errors[s][0].append(footprint_errors(depth, reference, focal, seen))
                errors[s][1].append(np.abs(depth[valid] - reference[valid]) * mm_per_unit)
                if s == a.breakdown:
                    image = cv2.imread(str(a.masks / scene / 'frames' / f'{frame:08d}.png'))
                    explained[0].append(errors[s][0][-1])
                    for name, value in factors(image, reference, cosine, K).items():
                        explained[1].setdefault(name, []).append(value[valid])
        footprint = np.concatenate(footprint)
        report[scene] = {'footprint_mm_median': float(np.median(footprint)), 'sources': {}}
        for s, (px, mm) in errors.items():
            if not px:
                continue
            px, mm = np.concatenate(px), np.concatenate(mm)
            pooled[s][0].append(px); pooled[s][1].append(mm)
            report[scene]['sources'][s] = {'pixels': summary(px), 'mm_median': float(np.median(mm)),
                                           'coverage_pct': float(len(px) / len(footprint) * 100)}
        print(f"{scene}: one pixel = {report[scene]['footprint_mm_median']:.3f} mm (median)", flush=True)
    report['pooled'] = {s: {'pixels': summary(np.concatenate(px)), 'mm_median': float(np.median(np.concatenate(mm)))}
                        for s, (px, mm) in pooled.items() if px}
    if a.breakdown and explained[0]:
        report['breakdown'] = {'source': a.breakdown, **breakdown(
            np.concatenate(explained[0]), {k: np.concatenate(v) for k, v in explained[1].items()})}
    a.output.write_text(json.dumps(report, indent=2) + '\n')
    print(f"{'source':22s}{'px median':>10s}{'px p90':>8s}{'<=0.5px':>9s}{'<=1px':>7s}{'<=2px':>7s}{'mm med':>8s}")
    for s, r in report['pooled'].items():
        q = r['pixels']
        print(f"{s:22s}{q['median']:10.2f}{q['p90']:8.2f}{q['within_0.5']:8.1f}%{q['within_1']:6.1f}%"
              f"{q['within_2']:6.1f}%{r['mm_median']:8.3f}")
    for name, bins in report.get('breakdown', {}).items():
        if name != 'source':
            print(f"{name:12s}" + ''.join(f"  [{b['from']:.3g}, {b['to']:.3g}] {b['median_px']:.2f} px ({b['gross_share_pct']:.0f}%)"
                                          for b in bins))


if __name__ == '__main__':
    main()
