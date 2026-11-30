import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np


def _model(root: Path) -> Path:
    """Three frames each seeing landmark 1 at pixel (2, 2) and landmark 2 at pixel (7, 7)."""
    model = root / 'model'
    model.mkdir()
    lines = []
    for k in range(3):
        lines.append(f'{k + 1} 1 0 0 0 0 0 {k} 1 {k:08d}.png')
        lines.append('2 2 1 7 7 2')
    (model / 'images.txt').write_text('\n'.join(lines) + '\n')
    track = ' '.join(f'{k + 1} 0' for k in range(3))
    (model / 'points3D.txt').write_text(f'1 0 0 1 255 0 0 0.5 {track}\n2 5 5 5 0 255 0 0.5 {track}\n')
    return model


def _masks(directory: Path, white: bool) -> None:
    directory.mkdir(parents=True)
    for k in range(3):
        mask = np.full((10, 10), 255 if white else 0, np.uint8)
        mask[:4, :4] = 255                              # only landmark 1 lies inside the object
        cv2.imwrite(str(directory / f'{k:08d}.png'), mask)


def _landmarks(output: Path) -> int:
    header = (output / 'landmarks.ply').read_text().splitlines()
    return int(next(line for line in header if line.startswith('element vertex')).split()[-1])


def test_object_landmarks_follow_the_given_masks_not_the_sequence_placeholders(tmp_path):
    model = _model(tmp_path)
    sequence = tmp_path / 'prepared'
    _masks(sequence / 'masks', white=True)             # make construct's all-white placeholders for scene depth
    _masks(sequence / 'masks_supplied', white=False)   # the capture's object masks
    run = lambda out, *extra: subprocess.run([sys.executable, '-m', 'recon.cameras.export', str(model), str(out),
                                              '--sequence', str(sequence), *extra], check=True, capture_output=True)
    run(tmp_path / 'placeholder')
    run(tmp_path / 'object', '--masks', str(sequence / 'masks_supplied'))
    assert _landmarks(tmp_path / 'placeholder') == 2
    assert _landmarks(tmp_path / 'object') == 1
