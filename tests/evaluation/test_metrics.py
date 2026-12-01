"""Scoring alignment."""

import numpy as np


def test_refine_alignment_recovers_scale_and_shift():
    from recon.evaluation.metrics.mesh import refine_alignment

    rng = np.random.default_rng(0)
    reference = rng.uniform(-0.05, 0.05, (20000, 3)) * [1, 1, 0.3]
    moved = reference[::2] * 1.02 + [0.001, -0.0005, 0.0008]
    aligned, scale = refine_alignment(moved, reference, (0.01, 0.003))
    assert abs(scale - 1 / 1.02) < 2e-3
    np.testing.assert_allclose(aligned, reference[::2], atol=5e-4)


def test_pose_similarity_recovers_rotation_from_orientations(tmp_path):
    import numpy as np
    from scipy.spatial.transform import Rotation
    from recon.evaluation.metrics.mesh import pose_similarity

    rng = np.random.default_rng(0)
    true_rotation = Rotation.from_euler('xyz', [10, -20, 30], degrees=True).as_matrix()
    scale, offset = 2.5, np.array([0.3, -0.1, 0.7])
    rows = ['frame,status,tx,ty,tz,qx,qy,qz,qw']
    (tmp_path / 'pose').mkdir()
    for frame in range(12):
        centre = rng.normal(size=3)
        orientation = Rotation.random(random_state=frame).as_matrix()
        reference = np.eye(4)
        reference[:3, :3] = true_rotation @ orientation
        reference[:3, 3] = scale * true_rotation @ centre + offset
        np.savetxt(tmp_path / 'pose' / f'{frame:06d}.txt', reference)
        q = Rotation.from_matrix(orientation).as_quat()
        rows.append(f'{frame},tracked,{centre[0]},{centre[1]},{centre[2]},{q[0]},{q[1]},{q[2]},{q[3]}')
    (tmp_path / 'trajectory.csv').write_text('\n'.join(rows) + '\n')
    center, target, rotation, fitted_scale, errors = pose_similarity(tmp_path / 'trajectory.csv', tmp_path / 'pose')
    assert np.allclose(rotation.T, true_rotation, atol=1e-9)
    assert abs(fitted_scale - scale) < 1e-9
    assert errors.max() < 1e-9


def test_dtu_grid_sampling_matches_dtueval_python_per_triangle_grid():
    """sample_grid reproduces DTUeval-python's sample_single_tri (vertices + grid points with a + b < 1 per triangle)."""
    import numpy as np
    import open3d as o3d
    from recon.evaluation.metrics.dtu import sample_grid

    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [5, 5, 5], [7, 5, 5], [5, 5.5, 5]])),
        o3d.utility.Vector3iVector(np.array([[0, 1, 2], [3, 4, 5]])),
    )
    points = sample_grid(mesh, 0.2)
    expected = [np.asarray(mesh.vertices)]
    for tri in np.asarray(mesh.vertices)[np.asarray(mesh.triangles)]:  # the reference loop, one triangle at a time
        v1, v2 = tri[1] - tri[0], tri[2] - tri[0]
        l1, l2, a2 = np.linalg.norm(v1), np.linalg.norm(v2), np.linalg.norm(np.cross(v1, v2))
        thr = 0.2 * np.sqrt(l1 * l2 / a2)
        n1, n2 = np.floor(l1 / thr), np.floor(l2 / thr)
        c = np.mgrid[: int(n1) + 1, : int(n2) + 1].astype(float) + 0.5
        c[0] /= max(n1, 1e-7)
        c[1] /= max(n2, 1e-7)
        k = np.transpose(c, (1, 2, 0))
        k = k[k.sum(-1) < 1]
        expected.append(v1 * k[:, :1] + v2 * k[:, 1:] + tri[0])
    expected = np.concatenate(expected)
    assert len(points) == len(expected)
    key = lambda x: x[np.lexsort(x.T[::-1])]
    np.testing.assert_allclose(key(points), key(expected), atol=1e-12)
