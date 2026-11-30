#!/usr/bin/env python3
"""Export coloured scene and object point clouds from the fused depth maps.

Every valid depth pixel is back-projected with its image colour and a normal
taken from the depth map, facing its camera. A pixel survives only if at least
--min-views reference views see a surface at the same depth, the same rule
that keeps one-view slivers out of the scene mesh. Survivors are averaged into
voxels, isolated points are dropped, and the object cloud is selected by the
same visible mask vote that extracts the object mesh.

Requiring several views to agree on a pixel's depth before keeping it is the
same rule as COLMAP's stereo fusion (min_num_pixels; Schoenberger et al.,
ECCV 2016); this is an independent GPU implementation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import torch

from recon.common.camera import frame_intrinsics
from recon.common.ply import write_ply
from recon.common.progress import bar, done, spinner
from recon.common.trajectory import load_poses
from recon.depth.consistency import project_votes
from recon.surface.object import object_bounds, visible_mask_votes
from recon.surface.tsdf import depth_validity


def voxel_average(points: torch.Tensor, attributes: torch.Tensor, voxel: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean position and attributes of the points falling in each voxel."""
    keys = torch.floor(points / voxel).long()
    _, inverse, counts = torch.unique(keys, dim=0, return_inverse=True, return_counts=True)
    values = torch.cat((points, attributes), 1)
    sums = torch.zeros(len(counts), values.shape[1], device=values.device, dtype=values.dtype)
    sums.index_add_(0, inverse, values)
    means = sums / counts[:, None]
    return means[:, :3], means[:, 3:]


def depth_normals(camera: torch.Tensor) -> torch.Tensor:
    """Per-pixel camera-space normals of an HxWx3 point map, facing the camera."""
    dx = torch.zeros_like(camera)
    dy = torch.zeros_like(camera)
    dx[:, 1:-1] = camera[:, 2:] - camera[:, :-2]
    dy[1:-1] = camera[2:] - camera[:-2]
    normals = torch.nn.functional.normalize(torch.cross(dx, dy, dim=2), dim=2)
    flip = (normals * camera).sum(2, keepdim=True) > 0
    return torch.where(flip, -normals, normals)


def frame_points(
    frame: int,
    depth: torch.Tensor,
    color: torch.Tensor,
    K: torch.Tensor,
    rotation: torch.Tensor,
    center: torch.Tensor,
    depths: dict,
    intrinsics: dict,
    poses: dict,
    references: list[int],
    min_views: int,
    tolerance: float,
    voxel: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    height, width = depth.shape
    v, u = torch.meshgrid(
        torch.arange(height, device=depth.device), torch.arange(width, device=depth.device), indexing='ij'
    )
    camera = torch.stack(((u - K[0, 2]) * depth / K[0, 0], (v - K[1, 2]) * depth / K[1, 1], depth), 2)
    normals = depth_normals(camera)
    valid = (depth > 0) & torch.isfinite(normals).all(2) & (normals.abs().sum(2) > 0)
    points = camera[valid] @ rotation.T + center
    supports = torch.zeros(len(points), dtype=torch.int32, device=depth.device)
    for other in references:
        if other == frame:
            continue
        other_rotation, other_center = poses[other]
        support, _ = project_votes(points, depths[other], intrinsics[other], other_rotation, other_center, tolerance)
        supports += support
    keep = supports >= min_views
    attributes = torch.cat((color[valid][keep], normals[valid][keep] @ rotation.T), 1)
    return voxel_average(points[keep], attributes, voxel)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sequence', type=Path)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--trajectory', type=Path, required=True)
    parser.add_argument(
        '--depth-dir', type=Path, required=True, help='Consistency-filtered depth that is back-projected'
    )
    parser.add_argument(
        '--vote-depth-dir', type=Path, required=True, help='Unfiltered depth used for mask-vote visibility'
    )
    parser.add_argument('--masks-dir', type=Path, required=True)
    parser.add_argument('--bounds-cloud', type=Path, required=True)
    parser.add_argument('--scene-output', type=Path, required=True)
    parser.add_argument('--object-output', type=Path, required=True)
    parser.add_argument(
        '--resolution',
        type=int,
        default=500,
        help='Object point spacing is the object diagonal divided by this, so '
        'clouds have similar point counts whatever the map scale',
    )
    parser.add_argument(
        '--scene-factor', type=float, default=4.0, help='Scene point spacing as a multiple of the object spacing'
    )
    parser.add_argument(
        '--min-views', type=int, default=3, help='Other views that must see each point at the same depth'
    )
    parser.add_argument('--reference-views', type=int, default=24)
    parser.add_argument('--tolerance', type=float, default=0.01, help='Relative depth difference counted as agreement')
    parser.add_argument('--min-ratio', type=float, default=0.8, help='Object mask-vote ratio')
    parser.add_argument('--discontinuity-tau', type=float, default=0.03)
    parser.add_argument('--min-depth', type=float, default=0.5)
    parser.add_argument('--max-depth', type=float, default=30.0)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    if (
        args.resolution < 1
        or args.scene_factor < 1
        or args.min_views < 1
        or not 0 < args.tolerance < 1
        or not 0 < args.min_ratio <= 1
    ):
        parser.error('Invalid voxel, view, tolerance, or ratio settings')
    device = args.device
    box = object_bounds(args.bounds_cloud, 0.0)
    args.voxel = float(np.linalg.norm(box.get_extent())) / args.resolution
    args.scene_voxel = args.voxel * args.scene_factor
    poses_np = load_poses(args.trajectory)
    intrinsics_np = frame_intrinsics(args.model)
    frames = [frame for frame in sorted(poses_np) if (args.depth_dir / f'{frame:08d}_grounded.npy').is_file()]
    if len(frames) < 2:
        parser.error('Need at least two registered frames with depth')
    as_tensor = lambda value: torch.as_tensor(value, dtype=torch.float32, device=device)
    depths = {}
    for frame in bar(frames, desc='Loading depth', unit='frame'):
        depth = np.load(args.depth_dir / f'{frame:08d}_grounded.npy', allow_pickle=False)
        depth = depth.astype('float32')
        valid = depth_validity(depth, args.min_depth, args.max_depth, args.discontinuity_tau)
        depths[frame] = as_tensor(np.where(valid, depth, 0))
    intrinsics = {frame: as_tensor(intrinsics_np[frame]) for frame in frames}
    poses = {frame: (as_tensor(poses_np[frame][0]), as_tensor(poses_np[frame][1])) for frame in frames}
    count = min(args.reference_views, len(frames))
    references = [frames[index] for index in np.unique(np.linspace(0, len(frames) - 1, count).round().astype(int))]
    point_chunks, attribute_chunks = [], []
    with torch.inference_mode():
        for frame in bar(frames, desc='Point cloud', unit='frame'):
            image = cv2.imread(str(args.sequence / 'frames' / f'{frame:08d}.png'), cv2.IMREAD_COLOR)
            if image is None or image.shape[:2] != depths[frame].shape:
                raise ValueError(f'Frame/depth mismatch {frame}')
            color = as_tensor(cv2.cvtColor(image, cv2.COLOR_BGR2RGB) / 255.0)
            rotation, center = poses[frame]
            points, attributes = frame_points(
                frame,
                depths[frame],
                color,
                intrinsics[frame],
                rotation,
                center,
                depths,
                intrinsics,
                poses,
                references,
                args.min_views,
                args.tolerance,
                args.voxel,
            )
            point_chunks.append(points)
            attribute_chunks.append(attributes)
        points, attributes = voxel_average(torch.cat(point_chunks), torch.cat(attribute_chunks), args.voxel)
    del depths
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points.cpu().double().numpy()))
    attributes = attributes.cpu().double().numpy()
    cloud.colors = o3d.utility.Vector3dVector(attributes[:, :3])
    cloud.normals = o3d.utility.Vector3dVector(attributes[:, 3:])
    fused = len(cloud.points)
    with spinner('Removing isolated points'):
        cloud, _ = cloud.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    cloud.normalize_normals()
    scene = cloud.voxel_down_sample(args.scene_voxel)
    scene.normalize_normals()
    write_ply(args.scene_output, np.asarray(scene.points), np.asarray(scene.colors), np.asarray(scene.normals))

    box = object_bounds(args.bounds_cloud, 0.4)  # same crop margin as the object mesh
    inside = np.asarray(box.get_point_indices_within_bounding_box(cloud.points), dtype=int)
    candidates = cloud.select_by_index(inside)
    positives, visible = visible_mask_votes(
        np.asarray(candidates.points),
        args.masks_dir,
        args.vote_depth_dir,
        poses_np,
        intrinsics_np,
        relative_tolerance=0.06,
        absolute_tolerance=0.12,
    )
    ratio = positives / np.maximum(visible, 1)
    selected = np.flatnonzero((positives >= 2) & (ratio >= args.min_ratio))
    if not len(selected):
        raise ValueError('No points received enough object-mask votes')
    obj = candidates.select_by_index(selected)
    obj, _ = obj.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    write_ply(args.object_output, np.asarray(obj.points), np.asarray(obj.colors), np.asarray(obj.normals))
    report = {
        'method': 'multi-view-supported depth back-projection, voxel averaged',
        'frames': len(frames),
        'reference_views': len(references),
        'object_voxel': args.voxel,
        'min_views': args.min_views,
        'tolerance': args.tolerance,
        'fused_points': fused,
        'scene_voxel': args.scene_voxel,
        'scene_points': len(scene.points),
        'object_points': len(obj.points),
        'object_min_ratio': args.min_ratio,
    }
    args.scene_output.with_suffix('.json').write_text(json.dumps(report, indent=2) + '\n')
    done(f'Point clouds: scene {len(scene.points):,} points, object {len(obj.points):,} points')


if __name__ == '__main__':
    main()
