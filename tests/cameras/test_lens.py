import cv2
import numpy as np

from recon.cameras.lens import distort, new_camera, undistort_image_dir, undistort_model, undistort_points


def test_undistort_points_inverts_colmap_radial():
    width, height, focal, k1, k2 = 1920, 1080, 1160.0, -0.05, 0.03
    new_focal = new_camera(focal, width, height, k1, k2)
    rng = np.random.default_rng(0)
    ideal = rng.uniform([0, 0], [width, height], (200, 2))
    # Ideal positions in the new camera -> rays -> distorted pixels in the old camera -> back again.
    centre = np.array([width / 2, height / 2])
    rays = (ideal - centre) / new_focal
    distorted = distort(rays * focal + centre, focal, centre, k1, k2)
    back = undistort_points(distorted, focal, new_focal, width, height, k1, k2)
    assert np.abs(back - ideal).max() < 1e-4


def test_no_distortion_is_the_identity():
    points = np.array([[10.5, 20.5], [960.0, 540.0], [1900.25, 1000.75]])
    assert np.isclose(new_camera(1000.0, 1920, 1080, 0, 0), 1000.0)
    assert np.allclose(undistort_points(points, 1000.0, 1000.0, 1920, 1080, 0, 0), points, atol=1e-6)


def test_every_edge_pixel_of_the_new_camera_has_a_source_pixel():
    width, height, focal = 1920, 1080, 1000.0
    centre = np.array([width / 2, height / 2])
    u = np.linspace(0.5, width - 0.5, 50)
    v = np.linspace(0.5, height - 0.5, 30)
    edge = np.concatenate(
        [
            np.stack([u, np.full_like(u, 0.5)], 1),
            np.stack([u, np.full_like(u, height - 0.5)], 1),
            np.stack([np.full_like(v, 0.5), v], 1),
            np.stack([np.full_like(v, width - 0.5), v], 1),
        ]
    )
    for k1, k2 in ((-0.05, 0.02), (0.04, -0.05)):  # barrel (Truck) and pincushion (MobileBrick)
        new_focal = new_camera(focal, width, height, k1, k2)
        source = distort((edge - centre) / new_focal * focal + centre, focal, centre, k1, k2)
        assert (source >= -0.5).all() and (source[:, 0] <= width + 0.5).all() and (source[:, 1] <= height + 0.5).all()


def test_undistort_model_keeps_poses_and_moves_observations(tmp_path):
    source = tmp_path / 'radial'
    source.mkdir()
    (source / 'cameras.txt').write_text('# c\n1 RADIAL 200 100 150 100 50 -0.05 0.01\n')
    (source / 'images.txt').write_text(
        '# i\n1 1 0 0 0 0 0 0 1 00000000.png\n190.0 90.0 7 100.0 50.0 -1\n2 1 0 0 0 1 0 0 1 00000001.png\n\n'
    )
    (source / 'points3D.txt').write_text('7 0 0 1 128 128 128 0.5 1 0\n')
    lens = undistort_model(source, tmp_path / 'pinhole')
    camera = (tmp_path / 'pinhole/cameras.txt').read_text().split()
    assert camera[1] == 'SIMPLE_PINHOLE' and float(camera[4]) == lens['undistorted_focal']
    lines = (tmp_path / 'pinhole/images.txt').read_text().splitlines()
    assert lines[1] == '1 1 0 0 0 0 0 0 1 00000000.png' and lines[3].endswith('00000001.png')
    values = lines[2].split()
    assert values[2] == '7' and values[5] == '-1'
    assert np.allclose([float(values[3]), float(values[4])], [100.0, 50.0])  # the centre does not move
    assert float(values[0]) != 190.0
    assert (tmp_path / 'pinhole/points3D.txt').read_text() == '7 0 0 1 128 128 128 0.5 1 0\n'


def test_undistort_image_dir_keeps_size_and_mask_values(tmp_path):
    source, target = tmp_path / 'in', tmp_path / 'out'
    source.mkdir()
    mask = np.zeros((60, 80), np.uint8)
    mask[20:40, 30:50] = 255
    cv2.imwrite(str(source / '00000000.png'), mask)
    assert undistort_image_dir(source, target, 1.2, 1.25, -0.05, 0.01, nearest=True) == 1
    out = cv2.imread(str(target / '00000000.png'), cv2.IMREAD_UNCHANGED)
    assert out.shape == mask.shape and set(np.unique(out)) <= {0, 255}


def test_simple_radial_model_and_resize(tmp_path):
    from recon.cameras.lens import resize_image_dir

    source = tmp_path / 'simple'
    source.mkdir()
    (source / 'cameras.txt').write_text('1 SIMPLE_RADIAL 200 100 150 100 50 -0.05\n')
    (source / 'images.txt').write_text('1 1 0 0 0 0 0 0 1 00000000.png\n190.0 90.0 7\n')
    (source / 'points3D.txt').write_text('')
    lens = undistort_model(source, tmp_path / 'pinhole')
    assert lens['model'] == 'SIMPLE_RADIAL' and lens['k2'] == 0
    images = tmp_path / 'full'
    images.mkdir()
    cv2.imwrite(str(images / '00000000.png'), np.full((80, 120, 3), 200, np.uint8))
    assert resize_image_dir(images, tmp_path / 'small', 60, 40) == 1
    assert cv2.imread(str(tmp_path / 'small/00000000.png')).shape == (40, 60, 3)
