import numpy as np
import open3d as o3d

from recon.surface.preview import read_ply
from recon.surface.simplify import clean_faces, simplify, unseen_pieces


def _noisy_sphere(tmp_path, noise):
    mesh = o3d.geometry.TriangleMesh.create_sphere(1.0, resolution=150)
    v = np.asarray(mesh.vertices)
    v *= (1 + np.random.default_rng(0).normal(0, noise, len(v)))[:, None]
    mesh.vertices = o3d.utility.Vector3dVector(v)
    mesh.vertex_colors = o3d.utility.Vector3dVector(np.full((len(v), 3), .5))
    source = tmp_path / 'sphere.ply'
    o3d.io.write_triangle_mesh(str(source), mesh, write_ascii=False)
    return source, len(mesh.triangles)


def test_noisy_sphere_loses_faces_not_shape_and_stays_closed_across_chunks(tmp_path):
    noise = 0.004                                         # about a fifth of the sphere's edge length
    source, total = _noisy_sphere(tmp_path, noise)
    report = simplify(source, tmp_path / 'light.ply', faces_per_chunk=total // 6)     # several chunks, welded seams
    assert report['chunks'] > 1 and report['faces'] < total / 2
    small = o3d.io.read_triangle_mesh(str(tmp_path / 'light.ply'))
    assert small.is_watertight()
    points = np.asarray(small.sample_points_uniformly(100000).points)
    assert np.abs(np.linalg.norm(points, axis=1) - 1).max() < report['budget_max'] + 4 * noise   # shape kept
    vertices, _ = read_ply(tmp_path / 'light.ply')
    assert set(np.unique(vertices['red'])) <= {127, 128}


def test_clean_faces_drops_degenerate_faces_and_folds():
    t = np.array([[0, 1, 2], [0, 2, 1], [3, 3, 4], [1, 2, 3]])
    assert clean_faces(t).tolist() == [[1, 2, 3]]


def test_unseen_inner_shell_is_dropped_and_seen_shell_kept(tmp_path):
    outer = o3d.geometry.TriangleMesh.create_sphere(1.0, resolution=20)
    inner = o3d.geometry.TriangleMesh.create_sphere(0.5, resolution=20)
    xyz = np.concatenate([np.asarray(outer.vertices), np.asarray(inner.vertices)])
    tri = np.concatenate([np.asarray(outer.triangles), np.asarray(inner.triangles) + len(outer.vertices)])
    model = tmp_path / 'model'
    model.mkdir()
    (model / 'cameras.txt').write_text('1 SIMPLE_PINHOLE 64 48 40 32 24\n')
    lines, rows = [], []
    for i, angle in enumerate(np.linspace(0, 2 * np.pi, 8, endpoint=False)):
        C = 4 * np.array([np.cos(angle), np.sin(angle), 0.])
        z = -C / 4
        x = np.cross([0, 0, 1.], z); x /= np.linalg.norm(x)
        R = np.stack([x, np.cross(z, x), z], 1)                 # camera to world
        rows.append((i, R, C))
    import scipy.spatial.transform as st
    images = []
    for i, R, C in rows:
        q = st.Rotation.from_matrix(R.T).as_quat()              # world to camera, x y z w
        tvec = -R.T @ C
        images.append(f'{i + 1} {q[3]} {q[0]} {q[1]} {q[2]} {tvec[0]} {tvec[1]} {tvec[2]} 1 {i:08d}.png\n0 0 -1\n')
    (model / 'images.txt').write_text(''.join(images))
    (model / 'points3D.txt').write_text('')
    trajectory = tmp_path / 'trajectory.csv'
    rows_csv = ['frame,tx,ty,tz,qx,qy,qz,qw']
    for i, R, C in rows:
        q = st.Rotation.from_matrix(R).as_quat()
        rows_csv.append(f'{i},{C[0]},{C[1]},{C[2]},{q[0]},{q[1]},{q[2]},{q[3]}')
    trajectory.write_text('\n'.join(rows_csv) + '\n')
    drop = unseen_pieces(xyz, tri, model, trajectory)
    assert not drop[:len(outer.triangles)].any() and drop[len(outer.triangles):].all()


def test_the_pool_shrinks_when_memory_after_the_mesh_does_not_hold_half_the_cores(monkeypatch):
    from recon.surface import simplify
    monkeypatch.delenv('SIMPLIFY_WORKERS', raising=False)
    monkeypatch.setattr(simplify.os, 'cpu_count', lambda: 32)
    monkeypatch.setattr(simplify, 'free_memory_gb', lambda: 100.)
    assert simplify.pool_size(0.) == 16                                   # half the cores
    monkeypatch.setattr(simplify, 'free_memory_gb', lambda: 30.)
    assert simplify.pool_size(5.) == int((30 - 15) // simplify.WORKER_GB)  # what is left after the mesh's copy
    assert simplify.pool_size(20.) == 1                                    # never none
    monkeypatch.setenv('SIMPLIFY_WORKERS', '3')
    assert simplify.pool_size(5.) == 3
