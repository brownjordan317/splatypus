"""recon.surface.tsdf --extra: frames from another set are fused after the real ones and add surface where none was."""

import subprocess
import sys

import cv2
import numpy as np
import open3d as o3d


def write_set(root, depths, model_name='sparse_txt', frames_dir=None):
    (root / 'depth').mkdir(parents=True, exist_ok=True)
    frames = frames_dir or root / 'frames'
    frames.mkdir(parents=True, exist_ok=True)
    model = root / model_name
    model.mkdir(parents=True, exist_ok=True)
    h, w = depths[0].shape
    (model / 'cameras.txt').write_text(f'1 PINHOLE {w} {h} 40 40 {w / 2} {h / 2}\n')
    lines, rows = [], ['frame,qw,qx,qy,qz,tx,ty,tz']
    for i, depth in enumerate(depths):
        x = 0.02 * (i - 2)  # small sideways steps, all looking down +z
        np.save(root / 'depth' / f'{i:08d}_grounded.npy', depth.astype(np.float32))
        cv2.imwrite(str(frames / f'{i:08d}.png'), np.full((h, w, 3), 128, np.uint8))
        lines += [f'{i + 1} 1 0 0 0 {-x} 0 0 1 {i:08d}.png', '0.0 0.0 -1']
        rows.append(f'{i},1,0,0,0,{x},0,0')
    (model / 'images.txt').write_text('\n'.join(lines) + '\n')
    (model / 'points3D.txt').write_text('')
    (root / 'trajectory.csv').write_text('\n'.join(rows) + '\n')


def fuse(tmp_path, extra):
    out = tmp_path / ('with.ply' if extra else 'without.ply')
    command = [
        sys.executable,
        '-m',
        'recon.surface.tsdf',
        str(tmp_path / 'seq'),
        '--model',
        str(tmp_path / 'real' / 'sparse_txt'),
        '--trajectory',
        str(tmp_path / 'real' / 'trajectory.csv'),
        '--depth-dir',
        str(tmp_path / 'real' / 'depth'),
        '--output',
        str(out),
        '--voxel',
        '.02',
        '--device',
        'cpu',
        '--min-depth',
        '.1',
        '--bounds',
        '-1',
        '-1',
        '0',
        '1',
        '1',
        '2',
    ]
    if extra:
        command += ['--extra', str(tmp_path / 'fill')]
    subprocess.run(command, check=True, capture_output=True)
    return np.asarray(o3d.io.read_triangle_mesh(str(out)).vertices)


def test_extra_frames_fill_a_gap(tmp_path):
    h, w = 48, 64
    wall = np.ones((h, w), np.float32)
    gap = wall.copy()
    gap[:, 26:38] = 0  # every real frame misses the same strip of wall
    write_set(tmp_path / 'real', [gap] * 5, frames_dir=tmp_path / 'seq' / 'frames')
    patch = np.zeros((h, w), np.float32)
    patch[:, 20:44] = 1  # the fill sees the strip (and a little either side)
    write_set(tmp_path / 'fill', [patch] * 5)
    before, after = fuse(tmp_path, False), fuse(tmp_path, True)
    in_gap = lambda v: np.count_nonzero(np.abs(v[:, 0]) < 0.03)
    assert in_gap(after) > in_gap(before)
    assert np.abs(after[:, 2] - 1).max() < 0.03  # the filled strip lies on the wall, not off it


def test_bounds_cloud_limits_the_mesh_to_the_cloud_box(tmp_path):
    h, w = 48, 64
    wall = np.ones((h, w), np.float32)
    write_set(tmp_path / 'real', [wall] * 5, frames_dir=tmp_path / 'seq' / 'frames')
    cloud = o3d.geometry.PointCloud(
        o3d.utility.Vector3dVector(np.random.default_rng(0).uniform([-0.1, -0.1, 0.9], [0.1, 0.1, 1.1], (500, 3)))
    )
    o3d.io.write_point_cloud(str(tmp_path / 'landmarks.ply'), cloud)
    out = tmp_path / 'boxed.ply'
    subprocess.run(
        [
            sys.executable,
            '-m',
            'recon.surface.tsdf',
            str(tmp_path / 'seq'),
            '--model',
            str(tmp_path / 'real' / 'sparse_txt'),
            '--trajectory',
            str(tmp_path / 'real' / 'trajectory.csv'),
            '--depth-dir',
            str(tmp_path / 'real' / 'depth'),
            '--output',
            str(out),
            '--voxel',
            '.005',
            '--device',
            'cpu',
            '--min-depth',
            '.1',
            '--bounds-cloud',
            str(tmp_path / 'landmarks.ply'),
        ],
        check=True,
        capture_output=True,
    )
    v = np.asarray(o3d.io.read_triangle_mesh(str(out)).vertices)
    # the cloud's box is +-0.13 (15% wider each side); the grid keeps whole blocks of 16 voxels (0.08), and the wall
    # itself spans about +-0.8
    assert len(v) and np.abs(v[:, :2]).max() < 0.13 + 0.08 + 1e-6
