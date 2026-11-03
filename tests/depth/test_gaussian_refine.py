"""Helpers of the planar-Gaussian refinement that run without gsplat."""
import numpy as np
import torch

from recon.depth.gaussian_refine import depth_normals, quaternion_from_normal, rotation_matrices, ssim


def rotate_z(quaternion: np.ndarray) -> np.ndarray:
    w, x, y, z = quaternion
    return np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])


def test_quaternions_turn_the_z_axis_onto_each_normal():
    normals = np.array([[0, 0, 1.], [0, 0, -1.], [1, 0, 0.], [0, .6, .8]])
    for normal, quaternion in zip(normals, quaternion_from_normal(normals)):
        assert np.allclose(np.linalg.norm(quaternion), 1)
        assert np.allclose(rotate_z(quaternion), normal, atol=1e-6)


def test_ssim_is_one_for_identical_images_and_lower_for_noise():
    image = torch.rand(3, 32, 32)
    assert torch.isclose(ssim(image, image), torch.tensor(1.), atol=1e-4)
    assert ssim(image, torch.rand(3, 32, 32)) < .5


def test_rotation_matrices_match_the_quaternion_z_axis():
    normals = np.array([[0, 0, 1.], [1, 0, 0.], [0, .6, .8]])
    rotation = rotation_matrices(torch.tensor(quaternion_from_normal(normals), dtype=torch.float32))
    assert torch.allclose(rotation @ rotation.transpose(1, 2), torch.eye(3).expand(3, 3, 3), atol=1e-5)
    assert torch.allclose(rotation[:, :, 2], torch.tensor(normals, dtype=torch.float32), atol=1e-5)


def test_depth_normals_of_a_tilted_plane_face_the_camera():
    K = torch.tensor([[100., 0, 32], [0, 100., 24], [0, 0, 1]])
    normal = torch.tensor([0., .6, -.8])                     # plane n·X = -4, seen from the origin
    v, u = torch.meshgrid(torch.arange(48.), torch.arange(64.), indexing='ij')
    ray = torch.stack(((u - 32) / 100, (v - 24) / 100, torch.ones_like(u)), -1)
    depth = -4 / (ray @ normal)
    estimated = depth_normals(depth, K)[5:-5, 5:-5]
    assert torch.allclose(estimated, normal.expand_as(estimated), atol=1e-4)



def test_axis_angle_matrices_match_scipy_and_have_a_gradient_at_zero():
    import torch
    from scipy.spatial.transform import Rotation
    from recon.depth.gaussian_refine import axis_angle_matrices
    vectors = np.array([[0., 0., 0.], [.3, -.2, .1], [0., 0., 1.5]])
    got = axis_angle_matrices(torch.tensor(vectors, dtype=torch.float64)).numpy()
    assert np.allclose(got, Rotation.from_rotvec(vectors).as_matrix(), atol=1e-9)
    zero = torch.zeros(1, 3, dtype=torch.float64, requires_grad=True)
    axis_angle_matrices(zero)[0, 0, 1].backward()
    assert torch.isfinite(zero.grad).all() and zero.grad.abs().sum() > 0


def test_refined_viewmats_identity_and_translation_in_radius_units():
    import torch
    from recon.depth.gaussian_refine import refined_viewmats
    base = torch.eye(4, dtype=torch.float64)[None].repeat(2, 1, 1)
    base[1, :3, 3] = torch.tensor([1., 2., 3.], dtype=torch.float64)
    delta = torch.zeros(2, 6, dtype=torch.float64)
    assert torch.allclose(refined_viewmats(base, delta, 5.), base)
    delta[0, 3:] = torch.tensor([.1, 0., 0.], dtype=torch.float64)
    assert torch.allclose(refined_viewmats(base, delta, 5.)[0, :3, 3], torch.tensor([.5, 0., 0.], dtype=torch.float64))


def test_write_refined_cameras_round_trips(tmp_path):
    from scipy.spatial.transform import Rotation
    from recon.common.trajectory import load_poses
    from recon.depth.gaussian_refine import write_refined_cameras
    model = tmp_path / 'model'
    model.mkdir()
    (model / 'cameras.txt').write_text('1 SIMPLE_PINHOLE 100 80 90 50 40\n')
    (model / 'points3D.txt').write_text('')
    (model / 'images.txt').write_text('# header\n1 1 0 0 0 0 0 0 1 00000000.png\n\n2 1 0 0 0 1 0 0 1 00000001.png\n10 20 -1\n')
    trajectory = tmp_path / 'trajectory.csv'
    trajectory.write_text('frame,status,tx,ty,tz,qx,qy,qz,qw,matches\n0,tracked,0,0,0,0,0,0,1,5\n1,tracked,-1,0,0,0,0,0,1,6\n')
    view = np.tile(np.eye(4), (2, 1, 1))
    view[0, :3, :3] = Rotation.from_rotvec([0, .2, 0]).as_matrix()
    view[0, :3, 3] = [.5, 0, 0]
    view[1, :3, 3] = [1, 0, 0]
    write_refined_cameras(model, trajectory, [0, 1], view, tmp_path / 'out')
    lines = (tmp_path / 'out/sparse_txt/images.txt').read_text().splitlines()
    assert lines[0] == '# header' and lines[4] == '10 20 -1' and lines[3].endswith('00000001.png')
    poses = load_poses(tmp_path / 'out/trajectory.csv')
    assert np.allclose(poses[0][0], view[0, :3, :3].T) and np.allclose(poses[0][1], -view[0, :3, :3].T @ view[0, :3, 3])
    assert np.allclose(poses[1][1], [-1, 0, 0])
    assert (tmp_path / 'out/trajectory.csv').read_text().splitlines()[1].endswith(',5')
