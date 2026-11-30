#!/usr/bin/env python3
"""Tanks and Temples evaluation (training scenes), ported to current Open3D.

Port of the benchmark's python_toolbox/evaluation (run.py, registration.py,
evaluation.py; https://github.com/isl-org/TanksAndTemples, MIT, Copyright (c)
2017 Arno Knapitsch, Jaesik Park, Qian-Yi Zhou, Vladlen Koltun), in the variant
2DGS ships (scripts/eval_tnt), which scores mesh vertices plus face centres. The
original calls Open3D's removed `o3d.registration` API; the steps are unchanged:

1. our camera centres are registered to the scene's reference COLMAP trajectory
   (<scene>_COLMAP_SfM.log, moved by <scene>_trans.txt) by RANSAC over frame
   correspondences with scale (6 points, 0.2 threshold);
2. three ICP refinements with scale against the ground-truth cloud inside the
   crop volume (<scene>.json): voxel tau at threshold 80 tau, voxel tau/2 at 20 tau,
   then uniform subsampling at 2 tau;
3. both clouds are cropped, voxel-downsampled at tau/2, and precision, recall and
   F-score are the shares of points within tau of the other cloud.

tau is the benchmark's per-scene threshold (metres). Frames are matched by order:
frame i of our run is image i of the scene's image set, as in the reference log.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import open3d as o3d

from recon.common.trajectory import load_poses

TAU = {
    'Barn': 0.01,
    'Caterpillar': 0.005,
    'Church': 0.025,
    'Courthouse': 0.025,
    'Ignatius': 0.003,
    'Meetingroom': 0.01,
    'Truck': 0.005,
}
MAX_POINTS = 4e6
registration = o3d.pipelines.registration


def read_log(path: Path) -> list[np.ndarray]:
    """Camera-to-world matrices of a Redwood .log trajectory."""
    lines = [line for line in path.read_text().splitlines() if line.strip()]
    return [np.array([[float(v) for v in lines[i + j].split()] for j in range(1, 5)]) for i in range(0, len(lines), 5)]


def points_of(cloud_or_mesh: Path) -> o3d.geometry.PointCloud:
    """Mesh vertices plus face centres (as in 2DGS's evaluation), or a point cloud as is."""
    mesh = o3d.io.read_triangle_mesh(str(cloud_or_mesh))
    if len(mesh.triangles):
        vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
        points = np.concatenate([vertices, vertices[faces].mean(axis=1)])
        return o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    return o3d.io.read_point_cloud(str(cloud_or_mesh))


def crop_and_downsample(cloud, volume, method: str, voxel: float = 0.01, transform=np.eye(4)):
    cloud = copy.deepcopy(cloud)
    cloud.transform(transform)
    cloud = volume.crop_point_cloud(cloud)
    if method == 'voxel':
        return cloud.voxel_down_sample(voxel)
    if len(cloud.points) > MAX_POINTS:
        return cloud.uniform_down_sample(int(round(len(cloud.points) / MAX_POINTS)))
    return cloud


def refine(source, target, initial, volume, method: str, voxel: float, threshold: float, iterations: int):
    s = crop_and_downsample(source, volume, method, voxel, initial)
    t = crop_and_downsample(target, volume, method, voxel)
    result = registration.registration_icp(
        s,
        t,
        threshold,
        np.eye(4),
        registration.TransformationEstimationPointToPoint(True),
        registration.ICPConvergenceCriteria(1e-6, 1e-6, iterations),
    )
    return result.transformation @ initial


def trajectory_alignment(ours: dict[int, np.ndarray], reference: list[np.ndarray], gt_transform: np.ndarray):
    frames = [index for index in range(len(reference)) if index in ours]
    source = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.array([ours[f] for f in frames])))
    target = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.array([reference[f][:3, 3] for f in frames])))
    target.transform(gt_transform)
    pairs = o3d.utility.Vector2iVector(np.array([[i, i] for i in range(len(frames))]))
    # RANSAC samples at random, so without a fixed seed each run starts ICP from a slightly different alignment and the
    # F-score varies by about 0.002 between runs of the same mesh (2026-11-12); a fixed seed makes scoring reproducible
    o3d.utility.random.seed(0)
    result = registration.registration_ransac_based_on_correspondence(
        source,
        target,
        pairs,
        0.2,
        registration.TransformationEstimationPointToPoint(True),
        6,
        criteria=registration.RANSACConvergenceCriteria(100000, 0.999),
    )
    return result.transformation, len(frames)


def crop_bounds(trajectory: Path, scene_dir: Path, scene: str) -> np.ndarray:
    """The benchmark's crop volume as an axis-aligned box in our own map frame.

    Only step 1 of the protocol is used (RANSAC over camera centres against the reference trajectory), which
    needs no mesh, so this can bound the TSDF before meshing. The box is the polygon's extent along the two
    free axes and [axis_min, axis_max] along the orthogonal one, with its eight corners carried into our
    frame; being axis-aligned there, it is a superset of the true volume, never a crop of scored surface.
    """
    ours = {frame: center for frame, (_, center) in load_poses(trajectory).items()}
    reference = read_log(scene_dir / f'{scene}_COLMAP_SfM.log')
    gt_transform = np.loadtxt(scene_dir / f'{scene}_trans.txt')
    transform, _ = trajectory_alignment(ours, reference, gt_transform)
    crop = json.loads((scene_dir / f'{scene}.json').read_text())
    polygon = np.asarray(crop['bounding_polygon'], dtype=np.float64)
    axis = int(crop['orthogonal_axis'].lower().replace('x', '0').replace('y', '1').replace('z', '2'))
    low, high = polygon.min(0), polygon.max(0)
    low[axis], high[axis] = min(crop['axis_min'], crop['axis_max']), max(crop['axis_min'], crop['axis_max'])
    corners = np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])])
    ours_frame = (corners - transform[:3, 3]) @ np.linalg.inv(transform[:3, :3]).T
    return np.stack([ours_frame.min(0), ours_frame.max(0)])


def evaluate(mesh: Path, trajectory: Path, scene_dir: Path, scene: str) -> dict:
    tau = TAU[scene]
    ours = {frame: center for frame, (_, center) in load_poses(trajectory).items()}
    reference = read_log(scene_dir / f'{scene}_COLMAP_SfM.log')
    gt_transform = np.loadtxt(scene_dir / f'{scene}_trans.txt')
    volume = o3d.visualization.read_selection_polygon_volume(str(scene_dir / f'{scene}.json'))
    source, target = points_of(mesh), o3d.io.read_point_cloud(str(scene_dir / f'{scene}.ply'))
    transform, matched = trajectory_alignment(ours, reference, gt_transform)
    transform = refine(source, target, transform, volume, 'voxel', tau, 80 * tau, 20)
    transform = refine(source, target, transform, volume, 'voxel', tau / 2, 20 * tau, 20)
    transform = refine(source, target, transform, volume, 'uniform', 0, 2 * tau, 20)
    s = copy.deepcopy(source)
    s.transform(transform)
    s = volume.crop_point_cloud(s).voxel_down_sample(tau / 2)
    t = volume.crop_point_cloud(copy.deepcopy(target)).voxel_down_sample(tau / 2)
    to_target = np.asarray(s.compute_point_cloud_distance(t))
    to_source = np.asarray(t.compute_point_cloud_distance(s))
    precision = float(np.mean(to_target < tau)) if len(to_target) else 0.0
    recall = float(np.mean(to_source < tau)) if len(to_source) else 0.0
    fscore = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        'scene': scene,
        'tau_m': tau,
        'precision': precision * 100,
        'recall': recall * 100,
        'fscore': fscore * 100,
        'matched_frames': matched,
        'reference_frames': len(reference),
        'transform': transform.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('mesh', type=Path, nargs='?', help='Omit with --print-bounds')
    parser.add_argument(
        '--print-scale',
        action='store_true',
        help='Metres per map unit from the trajectory alignment, to set a voxel from the scene tau',
    )
    parser.add_argument(
        '--print-bounds',
        action='store_true',
        help="The crop volume as a box in our map frame, for recon.surface.tsdf --bounds",
    )
    parser.add_argument('--trajectory', type=Path, required=True)
    parser.add_argument(
        '--scene-dir', type=Path, required=True, help='Folder with <scene>.ply, .json, _trans.txt, _COLMAP_SfM.log'
    )
    parser.add_argument('--scene', choices=TAU, help='Default: the scene folder name')
    parser.add_argument('--output', type=Path, help='Required without --print-bounds')
    args = parser.parse_args()
    scene = args.scene or args.scene_dir.name
    if args.print_scale:
        ours = {frame: center for frame, (_, center) in load_poses(args.trajectory).items()}
        transform, _ = trajectory_alignment(
            ours,
            read_log(args.scene_dir / f'{scene}_COLMAP_SfM.log'),
            np.loadtxt(args.scene_dir / f'{scene}_trans.txt'),
        )
        print(f'{float(np.linalg.norm(transform[:3, :3], axis=1).mean()):.6f} {TAU[scene]:.6f}')
        return
    if args.print_bounds:
        print(' '.join(f'{value:.6f}' for value in crop_bounds(args.trajectory, args.scene_dir, scene).ravel()))
        return
    if args.mesh is None or args.output is None:
        parser.error('a mesh and --output are required without --print-bounds')
    report = evaluate(args.mesh, args.trajectory, args.scene_dir, args.scene or args.scene_dir.name)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'transform'}, indent=2))


if __name__ == '__main__':
    main()
