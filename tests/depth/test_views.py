import numpy as np

from recon.depth.fusion.views import covisibility, neighbours


def _ring(n=12):
    """Cameras on a circle looking at the centre (world-to-camera)."""
    rotations, translations = [], []
    for k in range(n):
        a = 2 * np.pi * k / n
        centre = np.array([np.cos(a), np.sin(a), 0.0]) * 5
        z = -centre / np.linalg.norm(centre)
        x = np.cross([0, 0, 1.0], z)
        x /= np.linalg.norm(x)
        rot = np.stack([x, np.cross(z, x), z])
        rotations.append(rot)
        translations.append(-rot @ centre)
    return np.array(rotations), np.array(translations)


def test_covisible_neighbours_come_from_frames_sharing_points():
    rotations, translations = _ring()
    shared = np.zeros((12, 12), np.float32)
    shared[0, [6, 7, 8]] = 0.9  # frame 0 shares points only with 6-8
    near = neighbours(rotations, translations, 2, (10.0, 35.0), shared, pool=1)
    assert set(near[0]) <= {6, 7, 8}
    assert set(neighbours(rotations, translations, 2, (10.0, 35.0))[0]) == {1, 11}


def test_covisibility_reads_tracks(tmp_path):
    (tmp_path / 'images.txt').write_text(
        '# header\n'
        '1 1 0 0 0 0 0 0 1 00000000.png\n1 1 10 2 2 11 3 3 -1\n'
        '2 1 0 0 0 0 0 0 1 00000001.png\n1 1 10 2 2 12\n'
    )
    shared = covisibility(tmp_path, [0, 1])
    assert np.allclose(shared, [[1.0, 0.5], [0.5, 1.0]])
