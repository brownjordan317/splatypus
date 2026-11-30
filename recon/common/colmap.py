"""Read COLMAP text models and per-image camera matrices."""

from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from recon.common.camera import frame_intrinsics


def parse_model(path):
    intrinsics = frame_intrinsics(path)
    points = {}
    for line in (path / 'points3D.txt').read_text().splitlines():
        if line and not line.startswith('#'):
            fields = line.split()
            points[int(fields[0])] = np.array([float(x) for x in fields[1:4]])
    lines = [line for line in (path / 'images.txt').read_text().splitlines() if line and not line.startswith('#')]
    frames = []
    for pose_line, track_line in zip(lines[::2], lines[1::2]):
        fields = pose_line.split()
        quaternion = np.array([float(x) for x in fields[1:5]])
        R = Rotation.from_quat(np.r_[quaternion[1:], quaternion[0]]).as_matrix()
        t = np.array([float(x) for x in fields[5:8]])
        observations = np.asarray(track_line.split(), dtype=float).reshape(-1, 3)
        frames.append((int(Path(fields[9]).stem), R, t, observations))
    return intrinsics, points, sorted(frames, key=lambda fields: fields[0])
