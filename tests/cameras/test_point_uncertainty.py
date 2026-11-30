import numpy as np
from scipy.spatial.transform import Rotation

from recon.cameras.point_uncertainty import load


def write_model(tmp_path, cameras, images, points):
    (tmp_path / 'cameras.txt').write_text('# cameras\n' + ''.join(' '.join(map(str, c)) + '\n' for c in cameras))
    lines = ['# images']
    for k, cam, R, t, name in images:
        q = Rotation.from_matrix(R).as_quat()                     # x, y, z, w
        lines += [f'{k} {q[3]} {q[0]} {q[1]} {q[2]} {t[0]} {t[1]} {t[2]} {cam} {name}', '']
    (tmp_path / 'images.txt').write_text('\n'.join(lines) + '\n')
    (tmp_path / 'points3D.txt').write_text('# points\n' + ''.join(
        f'{i} {X[0]} {X[1]} {X[2]} 0 0 0 0.5 ' + ' '.join(f'{k} 0' for k in track) + '\n' for i, (X, track) in enumerate(points)))


def project(X, R, t, fx, fy, cx, cy):
    c = R @ X + t
    return fx * c[0] / c[2] + cx - .5, fy * c[1] / c[2] + cy - .5, c[2]


def test_each_image_uses_its_own_pinhole_camera(tmp_path):
    # two images, each with its own PINHOLE camera and fx != fy (DTU's calibrated model): the observation must be the
    # projection with that image's camera, not the first camera's (which put DTU's observations out of frame)
    cams = [(1, 'PINHOLE', 800, 600, 900., 880., 400., 300.), (2, 'PINHOLE', 800, 600, 1000., 990., 390., 310.)]
    R1, R2 = np.eye(3), Rotation.from_euler('y', 10, degrees=True).as_matrix()
    t1, t2 = np.zeros(3), np.array([-.5, 0, 0])
    X = np.array([.1, -.05, 4.])
    write_model(tmp_path, cams, [(1, 1, R1, t1, '00000000.png'), (2, 2, R2, t2, '00000001.png')], [(X, [1, 2])])
    d = load(tmp_path)
    assert len(d['frame']) == 2
    for frame, R, t, cam in ((0, R1, t1, cams[0]), (1, R2, t2, cams[1])):
        o = d['frame'] == frame
        u, v, z = project(X, R, t, *cam[4:])
        assert np.allclose(d['u'][o], u) and np.allclose(d['v'][o], v) and np.allclose(d['depth'][o], z)


def test_a_shared_simple_pinhole_camera_reads_one_focal_length(tmp_path):
    cams = [(1, 'SIMPLE_PINHOLE', 800, 600, 950., 400., 300.)]
    R2 = Rotation.from_euler('x', 8, degrees=True).as_matrix()
    X = np.array([-.2, .1, 5.])
    write_model(tmp_path, cams, [(1, 1, np.eye(3), np.zeros(3), '00000003.png'), (2, 1, R2, np.array([0, .4, 0]), '00000004.png')],
                [(X, [1, 2])])
    d = load(tmp_path)
    o = d['frame'] == 4
    u, v, _ = project(X, R2, np.array([0, .4, 0]), 950., 950., 400., 300.)
    assert np.allclose(d['u'][o], u) and np.allclose(d['v'][o], v)
    assert d['size'] == (800, 600) and np.all(d['rel_sigma'] > 0)
