#!/usr/bin/env python3
"""Object TSDF with per-pixel confidence weights (dense GPU grid).

Open3D's VoxelBlockGrid weights every depth pixel equally. Here each pixel's
contribution to the truncated signed distance average (Curless and Levoy,
SIGGRAPH 1996) is weighted by how much it is trusted:

  agreement  exp(-(d_a - d_b)^2 / (sigma d)^2) for two independent depth
             models a, b at that pixel: where VGGT and DA3 agree the fused
             depth is likely right;
  angle      cos(angle between viewing ray and surface normal), floored:
             grazing views give noisier depth;
  confirmed  1 where a check marked the pixel confirmed (--confirmed-dir, e.g.
             PatchMatch's geometric pass), --unconfirmed-weight elsewhere.

The grid covers only the object's bounds (landmarks plus a margin), so it can
be dense and fine. Every frame projects every voxel centre into the image
(nearest pixel). Voxels far behind the observed surface are skipped as
occluded. The surface is extracted by marching cubes (scikit-image) where the
at least --min-views frames observed it (weights change the average, not which
surface exists), coloured from the averaged image
colour, and written as a 32-bit PLY.

--fill-from N marks frames numbered N and above as fill - views from another source, such as a generative model,
that may add surface but must not alter it. They fuse into a volume of their own, and the result takes their
values only in voxels no other frame's ray reached, so everything the photographs observed, surface and free
space alike, is exactly what the photographs say. Voxels behind an observed surface are also unreached, so a
fill pixel whose depth lies behind the real surface on its own ray - one that looks through what the
photographs saw - is dropped before fusion: without that, fill frames grow a second skin inside the object.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import torch

from recon.common.colmap import parse_model
from recon.common.ply import write_ply
from recon.common.progress import bar, done
from recon.depth.fusion.photometric import camera_normals
from recon.surface.tsdf import depth_validity

# Above this many voxels the landmark box is bounded by the masks too. Every MobileBrick grid is far below
# (the largest, castle, 53 M), so ordinary runs are unchanged; it catches boxes inflated by stray landmarks.
HULL_VOXELS = 100e6


def object_box(landmarks: Path, margin: float) -> tuple[np.ndarray, np.ndarray]:
    points = np.asarray(o3d.io.read_point_cloud(str(landmarks)).points)
    return np.quantile(points, 0.001, 0) - margin, np.quantile(points, 0.999, 0) + margin


def hull_box(
    sequence: Path, intrinsics: dict, frames: list, margin: float, cells: int = 192, share: float = 0.9, grow: int = 15
) -> tuple[np.ndarray, np.ndarray] | None:
    """The object's box from its masks alone (a coarse visual hull), for when the landmarks cannot give one.

    A cells^3 grid, a cube three times the cameras' widest spread, keeps the points that most frames (over half) see in front of them
    and inside the image, and that fall inside the dilated mask in at least share of those; None if none do."""
    centres = np.array([-rotation.T @ translation for _, rotation, translation, _ in frames])
    middle, spread = (centres.min(0) + centres.max(0)) / 2, (centres.max(0) - centres.min(0)).max()
    low, high = middle - 1.5 * spread, middle + 1.5 * spread  # the object may lie below every camera
    axes = [np.linspace(lo, hi, cells) for lo, hi in zip(low, high)]
    points = np.stack(np.meshgrid(*axes, indexing='ij'), -1).reshape(-1, 3)
    seen, inside = np.zeros(len(points), np.int32), np.zeros(len(points), np.int32)
    kernel = np.ones((2 * grow + 1,) * 2, np.uint8)
    for number, rotation, translation, _ in frames:
        mask = cv2.imread(str(sequence / 'masks' / f'{number:08d}.png'), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue
        mask = cv2.dilate((mask > 127).astype(np.uint8), kernel) > 0
        camera = points @ rotation.T + translation
        K = intrinsics[number]
        with np.errstate(divide='ignore', invalid='ignore'):
            u = np.round(K[0, 0] * camera[:, 0] / camera[:, 2] + K[0, 2])
            v = np.round(K[1, 1] * camera[:, 1] / camera[:, 2] + K[1, 2])
        visible = (camera[:, 2] > 0) & (u >= 0) & (v >= 0) & (u < mask.shape[1]) & (v < mask.shape[0])
        seen += visible
        inside[visible] += mask[v[visible].astype(int), u[visible].astype(int)]
    kept = points[(seen > len(frames) / 2) & (inside >= share * seen)]
    if not len(kept):
        return None
    step = (high - low) / (cells - 1)
    return kept.min(0) - step - margin, kept.max(0) + step + margin


def real_surface(tsdf, views, shape, low, voxel, min_views):
    """The surface the real frames fused, as a ray-casting scene (None when they produced none)."""
    from skimage.measure import marching_cubes

    volume = tsdf.reshape(*shape).cpu().numpy()
    valid = (views.reshape(*shape) >= min_views).cpu().numpy()
    if not valid.any() or volume[valid].min() > 0 or volume[valid].max() < 0:
        return None
    vertices, faces, _, _ = marching_cubes(volume, level=0.0, mask=valid, allow_degenerate=False)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(
        o3d.core.Tensor((vertices * voxel + low).astype(np.float32)), o3d.core.Tensor(faces.astype(np.uint32))
    )
    return scene


def surface_depth(scene, K, rotation, translation, size):
    """Camera-z depth of the first surface hit per pixel; infinity where the ray meets none."""
    height, width = size
    if scene is None:
        return np.full(size, np.inf, np.float32)
    v, u = np.mgrid[:height, :width].astype(np.float32)
    directions = np.stack(((u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)), -1) @ rotation
    origin = np.broadcast_to(-rotation.T @ translation, directions.shape)
    rays = np.concatenate([origin, directions], -1).reshape(-1, 6).astype(np.float32)
    # Directions have unit camera z, so the hit distance along them is the camera-z depth directly.
    hit = scene.cast_rays(o3d.core.Tensor(rays))['t_hit'].numpy().reshape(size)
    return np.where(np.isfinite(hit), hit, np.inf).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sequence', type=Path)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--depth-dir', type=Path, required=True, help='Depth to fuse (object pixels are used)')
    parser.add_argument('--landmarks', type=Path, required=True, help='Object landmarks for the grid bounds')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--voxel', type=float, default=0.02)
    parser.add_argument(
        '--truncation',
        type=float,
        default=0.06,
        help='Narrower than the scene TSDF (0.12): the weights keep noise down, so the band can be tighter',
    )
    parser.add_argument('--margin', type=float, default=0.2, help='Grid margin around the landmarks (map units)')
    parser.add_argument(
        '--agreement',
        nargs=2,
        type=Path,
        metavar=('DEPTH_A', 'DEPTH_B'),
        help='Two independent depth models; weight pixels by their agreement',
    )
    parser.add_argument('--agreement-sigma', type=float, default=0.01, help='Relative depth difference scale')
    parser.add_argument('--angle-weight', action='store_true', help='Weight by viewing angle to the surface')
    parser.add_argument(
        '--confirmed-dir', type=Path, help='<frame>_confirmed.npy masks (recon.depth.multiview.patchmatch --seed-dir)'
    )
    parser.add_argument('--unconfirmed-weight', type=float, default=0.2, help='Weight of pixels not confirmed')
    parser.add_argument(
        '--min-views',
        type=int,
        default=3,
        help='Frames that must observe a voxel for it to hold surface (unweighted, as in the '
        'scene TSDF), so low confidence changes the average but never deletes surface',
    )
    parser.add_argument(
        '--weight-floor',
        type=float,
        default=0.05,
        help='Smallest pixel weight, so every observation still counts a little',
    )
    parser.add_argument(
        '--dilate',
        type=int,
        default=-1,
        help='Use only object pixels, dilated by this many pixels; -1 (default) keeps the whole '
        'image so background depth carves free space around the object',
    )
    parser.add_argument(
        '--robust-passes',
        type=int,
        default=2,
        help='2 or more: re-fuse, weighting each observation by its agreement with the '
        'previous pass (iteratively reweighted averaging)',
    )
    parser.add_argument(
        '--robust-scale', type=float, default=0.5, help='Disagreement scale for the robust passes, in truncation units'
    )
    parser.add_argument('--discontinuity-tau', type=float, default=0.03)
    parser.add_argument('--min-depth', type=float, default=0.5)
    parser.add_argument('--max-depth', type=float, default=30.0)
    parser.add_argument(
        '--fill-from', type=int, help='Frames numbered this and above only fill voxels no other frame observed'
    )
    parser.add_argument(
        '--export-field', type=Path, help='Also write the fused field as .npz for recon.surface.watertight'
    )
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    device = args.device
    intrinsics, _, frames = parse_model(args.model)
    low, high = object_box(args.landmarks, args.margin)
    shape = np.ceil((high - low) / args.voxel).astype(int) + 1
    if np.prod(shape) > HULL_VOXELS:
        # Landmarks on the floor and few on a plain object blow the box up; take it from the masks instead.
        hull = hull_box(args.sequence, intrinsics, frames, args.margin)
        if hull is not None:
            low, high = np.maximum(low, hull[0]), np.minimum(high, hull[1])
            shape = np.ceil((high - low) / args.voxel).astype(int) + 1
            print(f'Landmark box over {HULL_VOXELS / 1e6:.0f} M voxels; bounded by the masks to {shape}')
    if np.prod(shape) > 400e6:
        parser.error(f'Grid {shape} too large; raise --voxel')
    axes = [torch.arange(n, device=device, dtype=torch.float32) * args.voxel + float(o) for n, o in zip(shape, low)]
    centres = torch.stack(torch.meshgrid(*axes, indexing='ij'), -1).reshape(-1, 3)
    kernel = np.ones((2 * max(args.dilate, 0) + 1,) * 2, np.uint8)

    def prepare(number, rotation, translation, behind):
        """One frame's filtered depth, pixel weights and colour - the same in every robust pass."""
        path = args.depth_dir / f'{number:08d}_grounded.npy'
        if not path.is_file():
            return None
        depth = np.load(path).astype(np.float32)
        # Same pixel filter as the scene TSDF: drop depth jumps (flying pixels) and out-of-range depth.
        depth = np.where(
            depth_validity(depth, args.min_depth, args.max_depth, args.discontinuity_tau), depth, 0
        ).astype(np.float32)
        if behind is not None:
            # A fill pixel whose depth lies behind the real surface on its own ray looks through what
            # the photographs observed, so it contradicts them; it is dropped rather than averaged.
            depth = np.where(depth > behind(number, rotation, translation, depth.shape) + args.truncation, 0, depth)
        mask = cv2.imread(str(args.sequence / 'masks' / f'{number:08d}.png'), cv2.IMREAD_GRAYSCALE) > 127
        if args.dilate >= 0:
            depth = np.where(cv2.dilate(mask.astype(np.uint8), kernel) > 0, depth, 0)
        K = intrinsics[number]
        pixel_weight = (depth > 0).astype(np.float32)
        if args.agreement:
            first, second = (
                np.load(d / f'{number:08d}_grounded.npy') if (d / f'{number:08d}_grounded.npy').is_file() else None
                for d in args.agreement
            )
            if first is not None and second is not None:
                both = (first > 0) & (second > 0)
                relative = np.where(both, np.log(np.maximum(first, 1e-6) / np.maximum(second, 1e-6)), 1.0)
                pixel_weight *= np.exp(-((relative / args.agreement_sigma) ** 2))
        if args.confirmed_dir is not None:
            confirmed = args.confirmed_dir / f'{number:08d}_confirmed.npy'
            if confirmed.is_file():
                pixel_weight *= np.where(np.load(confirmed), 1.0, args.unconfirmed_weight).astype(np.float32)
        if args.angle_weight:
            normals = camera_normals(depth, K)
            height, width = depth.shape
            v, u = np.mgrid[:height, :width].astype(np.float32)
            rays = np.stack(((u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)), -1)
            rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
            pixel_weight *= np.clip(-(normals * rays).sum(-1), 0.1, 1)
        image = cv2.cvtColor(cv2.imread(str(args.sequence / 'frames' / f'{number:08d}.png')), cv2.COLOR_BGR2RGB)
        return depth, pixel_weight, image

    def fuse(selected, behind=None):
        # Each frame's preparation (loading, the pixel filter, agreement and angle weights, the image) does not
        # depend on the pass, so it is done once and reused: it was repeated for every robust pass.
        prepared = [
            (number, rotation, translation, prepare(number, rotation, translation, behind))
            for number, rotation, translation, _ in bar(selected, desc='Weighted TSDF (frames)', unit='frame')
        ]
        previous = None
        for robust_pass in range(args.robust_passes):
            tsdf = torch.zeros(len(centres), device=device)
            weight = torch.zeros(len(centres), device=device)
            views = torch.zeros(len(centres), device=device, dtype=torch.int16)
            colour = torch.zeros(len(centres), 3, device=device)
            used = 0
            for number, rotation, translation, frame in prepared:
                if frame is None:
                    continue
                depth, pixel_weight, image = frame
                K = intrinsics[number]
                D, Wt = torch.as_tensor(depth, device=device), torch.as_tensor(pixel_weight, device=device)
                C = torch.as_tensor(image, device=device, dtype=torch.float32) / 255
                R, t, Kt = (torch.as_tensor(x, dtype=torch.float32, device=device) for x in (rotation, translation, K))
                camera = centres @ R.T + t
                z = camera[:, 2]
                u = torch.round(Kt[0, 0] * camera[:, 0] / z.clamp(min=1e-6) + Kt[0, 2]).long()
                v = torch.round(Kt[1, 1] * camera[:, 1] / z.clamp(min=1e-6) + Kt[1, 2]).long()
                height, width = depth.shape
                inside = (z > 0) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
                index = torch.nonzero(inside).squeeze(1)
                observed = D[v[index], u[index]]
                sdf = observed - z[index]
                keep = (observed > 0) & (sdf > -args.truncation)
                index, sdf = index[keep], sdf[keep]
                w = Wt[v[index], u[index]].clamp(min=args.weight_floor)
                value = torch.clamp(sdf / args.truncation, max=1.0)
                if previous is not None:
                    # Robust pass: observations far from the previous estimate count less, so a few
                    # off frames cannot pull a surface that accurate frames agree on.
                    w = w * torch.exp(-(((value - previous[index]) / args.robust_scale) ** 2)).clamp(
                        min=args.weight_floor
                    )
                total = weight[index] + w
                tsdf[index] = torch.where(
                    total > 0, (tsdf[index] * weight[index] + value * w) / total.clamp(min=1e-9), tsdf[index]
                )
                colour[index] = torch.where(
                    total[:, None] > 0,
                    (colour[index] * weight[index, None] + C[v[index], u[index]] * w[:, None])
                    / total.clamp(min=1e-9)[:, None],
                    colour[index],
                )
                weight[index] = total
                views[index] += 1
                used += 1
            if robust_pass + 1 < args.robust_passes:
                previous = tsdf.clone()
        return tsdf, weight, views, colour, used

    if args.fill_from is None:
        tsdf, weight, views, colour, used = fuse(frames)
        filled = 0
    else:
        tsdf, weight, views, colour, used = fuse([f for f in frames if f[0] < args.fill_from])
        scene = real_surface(tsdf, views, shape, low, args.voxel, args.min_views)

        def behind(number, rotation, translation, size):
            return surface_depth(scene, intrinsics[number], rotation, translation, size)

        fill = fuse([f for f in frames if f[0] >= args.fill_from], behind)
        unobserved = (views == 0) & (fill[2] > 0)
        tsdf, weight = torch.where(unobserved, fill[0], tsdf), torch.where(unobserved, fill[1], weight)
        views, colour = torch.where(unobserved, fill[2], views), torch.where(unobserved[:, None], fill[3], colour)
        filled, used = int(unobserved.sum()), used + fill[4]
    from skimage.measure import marching_cubes

    volume = tsdf.reshape(*shape).cpu().numpy()
    valid = (views.reshape(*shape) >= args.min_views).cpu().numpy()
    vertices, faces, _, _ = marching_cubes(volume, level=0.0, mask=valid, allow_degenerate=False)
    vertices = vertices * args.voxel + low
    grid = colour.reshape(*shape, 3).cpu().numpy()
    nearest = np.clip(np.round((vertices - low) / args.voxel).astype(int), 0, shape - 1)
    colours = grid[nearest[:, 0], nearest[:, 1], nearest[:, 2]]
    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(vertices), o3d.utility.Vector3iVector(faces[:, ::-1].copy())
    )
    mesh.compute_vertex_normals()
    write_ply(args.output, vertices, colours, np.asarray(mesh.vertex_normals), faces[:, ::-1])
    report = {
        'method': 'confidence-weighted dense object TSDF',
        'grid': shape.tolist(),
        'voxel': args.voxel,
        'truncation': args.truncation,
        'agreement': bool(args.agreement),
        'agreement_sigma': args.agreement_sigma,
        'confirmed_dir': str(args.confirmed_dir) if args.confirmed_dir else None,
        'unconfirmed_weight': args.unconfirmed_weight,
        'angle_weight': args.angle_weight,
        'min_views': args.min_views,
        'weight_floor': args.weight_floor,
        'robust_passes': args.robust_passes,
        'robust_scale': args.robust_scale,
        'frames': used,
        'fill_from': args.fill_from,
        'fill_voxels': filled,
        'faces': int(len(faces)),
    }
    if args.export_field is not None:
        # The same field this stage meshes, so a later stage can close it without re-integrating depth
        # (recon.surface.watertight); re-integrating with a plain average loses this stage's weighting.
        args.export_field.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            args.export_field,
            tsdf=volume.astype(np.float32),
            views=views.reshape(*shape).cpu().numpy().astype(np.int16),
            colour=grid.astype(np.float32),
            low=low.astype(np.float64),
            voxel=np.float64(args.voxel),
            truncation=np.float64(args.truncation),
            min_views=np.int32(args.min_views),
        )
    args.output.with_suffix('.json').write_text(json.dumps(report, indent=2) + '\n')
    done(f"Weighted TSDF: {used} frames, grid {'x'.join(map(str, shape))}, {len(faces):,} faces")


if __name__ == '__main__':
    main()
