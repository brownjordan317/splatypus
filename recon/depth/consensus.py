#!/usr/bin/env python3
"""Keep or drop depth by one decision over the whole scene: every view votes, and the votes are pooled in 3D (experimental).

recon.depth.consistency judges each pixel of each frame on its own, from 24 reference views, and one view's vote counts
in full whether it faces the surface or grazes it. On Tanks and Temples Truck that deletes 73% of the depth, 86% of the
driver's door, before anything is fitted to it (2026-11-08). Here:

* every pixel is projected into every view (up to --max-views, spread evenly), not a sample of them;
* a vote is weighted by how squarely that view faces the surface at the point (the cosine between the ray and the
  normal of the depth), so grazing and back-facing views say little or nothing;
* a vote is soft. With r the relative difference between what the view observed there and the point's depth, support is
  exp(-r^2 / 2 sigma^2) and, where the view observed something farther (it looked through the point), the remainder is a
  violation. A view that observed something nearer is occluded and has no say. sigma is measured on this scene (the
  spread of r between neighbouring views), so no tolerance is carried between scenes;
* the votes of all frames' pixels are summed per 3D voxel (--voxel-px wide at the median depth), and each voxel gets one
  decision: kept unless its violations outweigh its support. A surface patch therefore stands or falls together.

The support / free-space-violation vote follows visibility-based depth-map fusion (Merrell et al., "Real-Time
Visibility-Based Fusion of Depth Maps", ICCV 2007); this is an independent GPU implementation. Output has the layout of
recon.depth.consistency (<frame>_grounded.npy, consistency.json).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from recon.common.camera import frame_intrinsics
from recon.common.progress import bar, done
from recon.common.trajectory import load_poses


def to_camera(depth: torch.Tensor, K: torch.Tensor, stride: int = 1) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pixel rows, columns and camera-frame points of a depth map's valid pixels, every `stride` pixels."""
    mask = depth > 0
    if stride > 1:
        keep = torch.zeros_like(mask)
        keep[::stride, ::stride] = True
        mask &= keep
    v, u = torch.nonzero(mask, as_tuple=True)
    z = depth[v, u]
    return v, u, torch.stack(((u + 0.5 - K[0, 2]) * z / K[0, 0], (v + 0.5 - K[1, 2]) * z / K[1, 1], z), 1)


def camera_normals(depth: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """Per-pixel camera-frame normals of a depth map, turned towards the camera (H x W x 3)."""
    h, w = depth.shape
    v, u = torch.meshgrid(torch.arange(h, device=depth.device), torch.arange(w, device=depth.device), indexing='ij')
    points = torch.stack(((u + 0.5 - K[0, 2]) * depth / K[0, 0], (v + 0.5 - K[1, 2]) * depth / K[1, 1], depth), -1)
    across = torch.zeros_like(points)
    down = torch.zeros_like(points)
    across[:, 1:-1] = points[:, 2:] - points[:, :-2]
    down[1:-1] = points[2:] - points[:-2]
    normal = torch.nn.functional.normalize(torch.cross(across, down, dim=-1), dim=-1)
    return torch.where((normal * points).sum(-1, keepdim=True) > 0, -normal, normal)


def view_votes(
    points: torch.Tensor,
    normals: torch.Tensor,
    depth: torch.Tensor,
    K: torch.Tensor,
    rotation: torch.Tensor,
    centre: torch.Tensor,
    sigma: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Soft support and violation of world points (with world normals) in one view; each is weighted by the facing cosine."""
    offset = points - centre
    camera = offset @ rotation
    z = camera[:, 2]
    safe = torch.clamp(z, min=1e-6)
    u = (K[0, 0] * camera[:, 0] / safe + K[0, 2]).floor().long()
    v = (K[1, 1] * camera[:, 1] / safe + K[1, 2]).floor().long()
    h, w = depth.shape
    inside = (z > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    observed = torch.zeros_like(z)
    observed[inside] = depth[v[inside], u[inside]]
    seen = inside & (observed > 0)
    residual = torch.where(seen, (observed - z) / safe, torch.zeros_like(z))
    facing = (-(normals * torch.nn.functional.normalize(offset, dim=1)).sum(1)).clamp(min=0)
    agree = torch.exp(-0.5 * (residual / sigma) ** 2)
    weight = facing * seen
    return weight * agree, weight * (1 - agree) * (residual > 0)


def measure_sigma(frames, depths, intrinsics, poses, device, nearest: int = 8, samples: int = 200000) -> float:
    """The scene's own agreement scale: a robust spread of the relative depth difference between neighbouring views."""
    centres = torch.stack([poses[f][1] for f in frames])
    residuals = []
    for index in np.linspace(0, len(frames) - 1, min(32, len(frames))).round().astype(int):
        frame = frames[index]
        _, _, points = to_camera(depths[frame], intrinsics[frame], 4)
        rotation, centre = poses[frame]
        world = points @ rotation.T + centre
        near = torch.argsort(torch.norm(centres - centre, dim=1))[1 : nearest + 1]
        for other in near.tolist():
            r_other, c_other = poses[frames[other]]
            K = intrinsics[frames[other]]
            other_depth = depths[frames[other]]
            camera = (world - c_other) @ r_other
            z = torch.clamp(camera[:, 2], min=1e-6)
            u, v = (
                (K[0, 0] * camera[:, 0] / z + K[0, 2]).floor().long(),
                (K[1, 1] * camera[:, 1] / z + K[1, 2]).floor().long(),
            )
            ok = (camera[:, 2] > 0) & (u >= 0) & (u < other_depth.shape[1]) & (v >= 0) & (v < other_depth.shape[0])
            seen = other_depth[v[ok], u[ok]]
            residual = (seen[seen > 0] - z[ok][seen > 0]) / z[ok][seen > 0]
            residuals.append(residual[residual.abs() < 0.05])
    residual = torch.cat(residuals)
    if len(residual) > samples:
        residual = residual[torch.randperm(len(residual), device=residual.device)[:samples]]
    return float(1.4826 * residual.abs().median())


def voxel_keys(points: np.ndarray, origin: np.ndarray, size: float) -> np.ndarray:
    """One integer per 3D voxel."""
    cells = np.floor((points - origin) / size).astype(np.int64)
    return (cells[:, 0] << 42) | (cells[:, 1] << 21) | cells[:, 2]


def scaled_keys(points: np.ndarray, origin: np.ndarray, base: float, levels: np.ndarray) -> np.ndarray:
    """One integer per 3D patch whose size varies per point: level L is a cube base * 2^L wide. Patches of different
    levels never pool together."""
    size = base * 2.0 ** levels[:, None]
    cells = np.floor((points - origin) / size).astype(np.int64)
    return (levels.astype(np.int64) << 60) | (cells[:, 0] << 40) | (cells[:, 1] << 20) | cells[:, 2]


def pooled_keep(keys: np.ndarray, support: np.ndarray, violation: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unique voxels and each one's decision: kept unless the violations of all its pixels outweigh their support."""
    unique, inverse = np.unique(keys, return_inverse=True)
    return unique, np.bincount(inverse, violation, len(unique)) <= np.bincount(inverse, support, len(unique))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--trajectory', type=Path, required=True)
    parser.add_argument('--depth-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument(
        '--max-views',
        type=int,
        default=400,
        help='Voting views, spread evenly (default: every view of a normal capture)',
    )
    parser.add_argument(
        '--stride',
        type=int,
        default=2,
        help='Vote with every Nth pixel in each direction; every pixel still gets its voxel\'s decision',
    )
    parser.add_argument('--voxel-px', type=float, default=8.0, help='Voxel width in pixels at the median depth')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    poses = load_poses(args.trajectory)
    intrinsics = frame_intrinsics(args.model)
    frames = [f for f in sorted(poses) if (args.depth_dir / f'{f:08d}_grounded.npy').is_file()]
    if len(frames) < 3:
        parser.error('Need at least three registered frames with depth')
    device = args.device
    tensor = lambda x: torch.as_tensor(x, dtype=torch.float32, device=device)
    depths = {}
    for f in bar(frames, desc='Loading depth', unit='frame'):
        d = np.load(args.depth_dir / f'{f:08d}_grounded.npy', allow_pickle=False)
        depths[f] = tensor(np.where(np.isfinite(d) & (d > 0), d, 0).astype('float32'))
    K = {f: tensor(intrinsics[f]) for f in frames}
    pose = {f: (tensor(poses[f][0]), tensor(poses[f][1])) for f in frames}
    voters = [
        frames[i]
        for i in np.unique(np.linspace(0, len(frames) - 1, min(args.max_views, len(frames))).round().astype(int))
    ]
    with torch.inference_mode():
        sigma = measure_sigma(frames, depths, K, pose, device)
        focal = float(np.median([float(K[f][0, 0]) for f in frames[:32]]))
        median_depth = float(torch.median(depths[frames[len(frames) // 2]][depths[frames[len(frames) // 2]] > 0]))
        voxel = args.voxel_px * median_depth / focal
        origin = np.min([pose[f][1].cpu().numpy() for f in frames], 0) - 4096 * voxel  # keeps the cell indices positive

        def keys_of(frame, v, u, world, z):
            return voxel_keys(world.cpu().numpy(), origin, voxel)

        all_keys, all_support, all_violation = [], [], []
        for f in bar(frames, desc='Whole-scene vote', unit='frame'):
            rotation, centre = pose[f]
            v, u, camera = to_camera(depths[f], K[f], args.stride)
            world = camera @ rotation.T + centre
            normals = camera_normals(depths[f], K[f])[v, u] @ rotation.T
            support, violation = torch.zeros(len(u), device=device), torch.zeros(len(u), device=device)
            for other in voters:
                if other == f:
                    continue
                view_support, view_violation = view_votes(world, normals, depths[other], K[other], *pose[other], sigma)
                support += view_support
                violation += view_violation
            all_keys.append(keys_of(f, v, u, world, camera[:, 2]))
            all_support.append(support.cpu().numpy())
            all_violation.append(violation.cpu().numpy())
        unique, keep = pooled_keep(
            np.concatenate(all_keys),
            np.concatenate(all_support).astype(np.float64),
            np.concatenate(all_violation).astype(np.float64),
        )
        del all_keys, all_support, all_violation
        args.output_dir.mkdir(parents=True, exist_ok=True)
        reports = []
        for f in bar(frames, desc='Applying the decisions', unit='frame'):
            rotation, centre = pose[f]
            v, u, camera = to_camera(depths[f], K[f])
            keys = keys_of(f, v, u, camera @ rotation.T + centre, camera[:, 2])
            found = np.searchsorted(unique, keys).clip(0, len(unique) - 1)
            known = unique[found] == keys
            rejected = known & ~keep[found]  # a voxel no vote reached has no evidence against it
            out = depths[f].cpu().numpy().copy()
            out[v.cpu().numpy()[rejected], u.cpu().numpy()[rejected]] = 0
            np.save(args.output_dir / f'{f:08d}_grounded.npy', out)
            reports.append({'frame': int(f), 'valid_pixels': int(len(keys)), 'rejected_pixels': int(rejected.sum())})
    total = sum(r['valid_pixels'] for r in reports)
    rejected = sum(r['rejected_pixels'] for r in reports)
    summary = {
        'method': 'whole-scene pooled visibility vote',
        'frames': len(reports),
        'voting_views': len(voters),
        'sigma': sigma,
        'voxel': voxel,
        'rejected_fraction': rejected / max(total, 1),
        'per_frame': reports,
    }
    (args.output_dir / 'consistency.json').write_text(json.dumps(summary, indent=2) + '\n')
    done(
        f"Whole-scene check: {summary['rejected_fraction']:.1%} of depth pixels rejected (sigma {sigma:.4f}, voxel {voxel:.4f}, {len(voters)} views)"
    )


if __name__ == '__main__':
    main()
