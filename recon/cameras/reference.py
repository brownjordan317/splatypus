#!/usr/bin/env python3
"""Replace estimated COLMAP poses with a dataset's reference poses.

The reference camera-to-world poses are expressed at the estimated model's
scale (map units differ from metres), so depth and fusion settings tuned in
map units still apply. Points are re-triangulated from the existing verified
matches with the reference poses held fixed. Use it to separate pose error from
depth and fusion error. With --refine, the poses are then bundle-adjusted to the photos with the intrinsics fixed
(2026-11-08, DTU scan37, mean reprojection over all observations at 800 px: estimated cameras 0.768 px, reference
0.826, refined 0.804; the estimated mesh looks sharper but comes out 1.7% small, so this keeps the reference size).

Cameras come from the estimated run's database, at the resolution its features
were detected at; with INTRINSICS=dataset those are the dataset's own cameras,
so the result has reference poses and reference intrinsics. A run with a radial lens (radial_txt) keeps the
estimated lens, since Tanks and Temples publishes poses but no intrinsics, and its model is undistorted as the pose stage does. The final text
model is rescaled to the prepared sequence's frames, as the pose stage does.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import subprocess
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from recon.evaluation.metrics.mesh import similarity
from recon.cameras.sfm import rescale_text_model

CAMERA_MODELS = {0: 'SIMPLE_PINHOLE', 1: 'PINHOLE'}


def database_cameras(database: Path) -> str:
    """cameras.txt lines for the cameras stored in a COLMAP database."""
    with sqlite3.connect(database) as connection:
        rows = connection.execute('SELECT camera_id, model, width, height, params FROM cameras').fetchall()
    lines = []
    for camera_id, model, width, height, params in rows:
        if model not in CAMERA_MODELS:
            raise ValueError(f'Unsupported COLMAP camera model {model}')
        values = ' '.join(repr(float(value)) for value in np.frombuffer(params, dtype=np.float64))
        lines.append(f'{camera_id} {CAMERA_MODELS[model]} {width} {height} {values}')
    return '\n'.join(lines) + '\n'


def reference_images(images: list, pose_dir: Path, scale: float, skip_missing: bool = False) -> list[str]:
    """COLMAP images.txt lines with each database image's reference pose (pose_dir/NNNNNN.txt, camera-to-world, metres),
    converted to world-to-camera in the estimated map's units (metres / scale). With skip_missing, an image without a pose
    file is left out (unregistered); otherwise it raises, as before."""
    lines = []
    for image_id, name, camera_id in images:
        path = pose_dir / f'{int(Path(name).stem):06d}.txt'
        if skip_missing and not path.is_file():
            continue
        c2w = np.loadtxt(path)
        rotation = c2w[:3, :3].T  # world-to-camera
        center = c2w[:3, 3] / scale  # metres to estimated map units
        translation = -rotation @ center
        qx, qy, qz, qw = Rotation.from_matrix(rotation).as_quat()
        lines.append(f'{image_id} {qw} {qx} {qy} {qz} {" ".join(map(str, translation))} {camera_id} {name}\n\n')
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--estimated',
        type=Path,
        required=True,
        help='Estimated pose folder (database.db, sparse_txt, export/trajectory.csv)',
    )
    parser.add_argument('--pose-dir', type=Path, required=True, help='Reference NNNNNN.txt camera-to-world')
    parser.add_argument('--frames', type=Path, required=True, help='Images the database features were detected on')
    parser.add_argument(
        '--sequence', type=Path, required=True, help='Prepared sequence whose frames/ the output model is scaled to'
    )
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--colmap', type=Path, default=Path('colmap'))
    parser.add_argument(
        '--skip-missing',
        action='store_true',
        help='Leave photos without a reference pose file out of the model, as unregistered frames (2026-11-30: '
        'Tanks and Temples Courthouse, whose reference trajectory misregisters frames 291-401 and 794-880)',
    )
    parser.add_argument(
        '--refine',
        action='store_true',
        help='After triangulating, bundle-adjust the poses (and the points) to the photos with the intrinsics '
        'held fixed (the focal sets the object\'s size; a free principal point only trades off against '
        'rotation, and gained nothing on scan37)',
    )
    args = parser.parse_args()
    _, _, _, scale, _ = similarity(args.estimated / 'export/trajectory.csv', args.pose_dir)
    args.output.mkdir(parents=True, exist_ok=True)
    database = args.output / 'database.db'
    shutil.copy2(args.estimated / 'database.db', database)
    connection = sqlite3.connect(database)
    images = connection.execute('SELECT image_id, name, camera_id FROM images').fetchall()
    connection.close()
    init = args.output / 'reference_init'
    init.mkdir(exist_ok=True)
    # a run with a radial lens keeps its refined lens in radial_txt; the database only holds the initial guess
    radial = args.estimated / 'radial_txt'
    (init / 'cameras.txt').write_text(
        (radial / 'cameras.txt').read_text() if radial.is_dir() else database_cameras(database)
    )
    lines = reference_images(images, args.pose_dir, scale, args.skip_missing)
    (init / 'images.txt').write_text(''.join(lines))
    (init / 'points3D.txt').write_text('')
    env = os.environ.copy()
    sparse = args.output / 'sparse' / '0'
    sparse.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            str(args.colmap),
            'point_triangulator',
            '--database_path',
            str(database),
            '--image_path',
            str(args.frames),
            '--input_path',
            str(init),
            '--output_path',
            str(sparse),
        ],
        check=True,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
    )
    if args.refine:
        refined = args.output / 'sparse' / 'refined'
        refined.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                str(args.colmap),
                'bundle_adjuster',
                '--input_path',
                str(sparse),
                '--output_path',
                str(refined),
                '--BundleAdjustment.refine_focal_length',
                '0',
                '--BundleAdjustment.refine_principal_point',
                '0',
                '--BundleAdjustment.refine_extra_params',
                '0',
                '--BundleAdjustment.refine_extrinsics',
                '1',
            ],
            check=True,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
        )
        sparse = refined
    text = args.output / 'sparse_txt'
    text.mkdir(exist_ok=True)
    subprocess.run(
        [
            str(args.colmap),
            'model_converter',
            '--input_path',
            str(sparse),
            '--output_path',
            str(text),
            '--output_type',
            'TXT',
        ],
        check=True,
        env=env,
        stdout=subprocess.DEVNULL,
    )
    if radial.is_dir():  # as the pose stage does: a pinhole model with undistorted observations
        from recon.cameras.lens import undistort_model

        undistorted = args.output / 'undistorted_txt'
        undistort_model(text, undistorted)
        shutil.rmtree(text)
        undistorted.rename(text)
    working_width = cv2.imread(str(sorted((args.sequence / 'frames').glob('*.png'))[0])).shape[1]
    camera_width = int(
        next(
            line for line in (text / 'cameras.txt').read_text().splitlines() if line and not line.startswith('#')
        ).split()[2]
    )
    if camera_width != working_width:
        rescale_text_model(text, working_width / camera_width)
    summary = json.loads((args.estimated / 'summary.json').read_text())
    summary.update(
        model='reference poses'
        + (', bundle-adjusted with focal fixed' if args.refine else '')
        + ', re-triangulated LightGlue matches',
        map_units_per_metre=1 / scale,
        registered_model=str(sparse),
    )
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
