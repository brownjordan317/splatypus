import numpy as np
import pytest

from recon.cameras.reference import reference_images


def test_reference_images_skips_photos_without_a_pose(tmp_path):
    c2w = np.eye(4)
    c2w[:3, 3] = [2.0, 0.0, 0.0]
    np.savetxt(tmp_path / '000000.txt', c2w)
    np.savetxt(tmp_path / '000002.txt', c2w)
    images = [(1, '00000000.png', 1), (2, '00000001.png', 1), (3, '00000002.png', 1)]
    lines = reference_images(images, tmp_path, scale=2.0, skip_missing=True)
    assert [line.split()[-1] for line in lines] == ['00000000.png', '00000002.png']
    # world-to-camera translation of a camera at x = 2 m, map scale 2 m per unit: t = -R c = (-1, 0, 0)
    assert np.allclose([float(v) for v in lines[0].split()[5:8]], [-1.0, 0.0, 0.0])
    with pytest.raises(OSError):
        reference_images(images, tmp_path, scale=2.0)
