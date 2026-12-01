"""Mesh cleanup should remove debris without deleting the main surface."""

from pathlib import Path
import tempfile
import unittest
import numpy as np
import open3d as o3d

from recon.surface.clean import clean


class CleanMeshTests(unittest.TestCase):
    def test_keeps_main_component_and_removes_isolated_triangle(self):
        box = o3d.geometry.TriangleMesh.create_box()
        vertices = np.vstack((np.asarray(box.vertices), [[5, 0, 0], [6, 0, 0], [5, 1, 0]]))
        faces = np.vstack((np.asarray(box.triangles), [[8, 9, 10]]))
        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(vertices)
        mesh.triangles = o3d.utility.Vector3iVector(faces)
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'source.ply'
            output = Path(tmp) / 'clean.ply'
            self.assertTrue(o3d.io.write_triangle_mesh(str(source), mesh))
            result = clean(source, output, min_component_triangles=5, smooth_iterations=0)
            self.assertEqual(result['kept_components'], 1)
            self.assertEqual(len(o3d.io.read_triangle_mesh(str(output)).triangles), 12)


if __name__ == '__main__':
    unittest.main()


def test_triangle_components_match_open3d_edge_connectivity():
    import open3d as o3d
    from recon.surface.components import triangle_components

    # Two triangles sharing an edge, one touching them only at a vertex, one isolated.
    vertices = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [2, 1, 0], [2, 2, 0], [5, 5, 0], [6, 5, 0], [5, 6, 0]], float
    )
    triangles = np.array([[0, 1, 2], [1, 3, 2], [3, 4, 5], [6, 7, 8]])
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices), o3d.utility.Vector3iVector(triangles))
    expected_ids, expected_sizes, _ = mesh.cluster_connected_triangles()
    labels, sizes = triangle_components(triangles)
    np.testing.assert_array_equal(sizes[labels], np.asarray(expected_sizes)[np.asarray(expected_ids)])


def test_min_fraction_drops_pieces_small_next_to_the_main_surface(tmp_path: Path):
    big = o3d.geometry.TriangleMesh.create_sphere(resolution=20)
    small = o3d.geometry.TriangleMesh.create_box().translate([5, 0, 0])
    source, output = tmp_path / 'source.ply', tmp_path / 'clean.ply'
    o3d.io.write_triangle_mesh(str(source), big + small)
    kept = clean(source, output, min_component_triangles=1, smooth_iterations=0)
    assert kept['kept_components'] == 2
    dropped = clean(source, output, min_component_triangles=1, smooth_iterations=0, min_fraction=0.05)
    assert dropped['kept_components'] == 1
    assert len(o3d.io.read_triangle_mesh(str(output)).triangles) == len(big.triangles)


def test_hole_filling_keeps_vertex_positions(tmp_path: Path):
    sphere = o3d.geometry.TriangleMesh.create_sphere(resolution=20)
    sphere.remove_triangles_by_index([0, 1])
    source, output = tmp_path / 'source.ply', tmp_path / 'clean.ply'
    o3d.io.write_triangle_mesh(str(source), sphere)
    clean(source, output, min_component_triangles=1, smooth_iterations=0, hole_size=1.0)
    result = o3d.io.read_triangle_mesh(str(output))
    assert len(result.triangles) > len(sphere.triangles)
    assert np.allclose(np.linalg.norm(np.asarray(result.vertices), axis=1), 1, atol=1e-5)


class ViewSupportTest(unittest.TestCase):
    def test_a_piece_on_the_seen_surface_is_supported_and_a_floater_is_not(self):
        from recon.surface.clean import view_support

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'model').mkdir()
            (root / 'depth').mkdir()
            (root / 'model/cameras.txt').write_text('1 SIMPLE_PINHOLE 100 100 100 50 50\n')
            (root / 'model/images.txt').write_text(
                ''.join(f'{i + 1} 1 0 0 0 0 0 0 1 {i:08d}.png\n1 1 -1\n' for i in range(4))
            )
            (root / 'trajectory.csv').write_text(
                'frame,tx,ty,tz,qx,qy,qz,qw\n' + ''.join(f'{i},0,0,0,0,0,0,1\n' for i in range(4))
            )
            for i in range(4):
                np.save(root / f'depth/{i:08d}_grounded.npy', np.full((100, 100), 2.0, np.float32))
            vertices = np.array([[0, 0, 2.0], [0.1, 0, 2.0], [0, 0.1, 2.0], [0, 0, 1.0], [0.1, 0, 1.0], [0, 0.1, 1.0]])
            faces = np.array([[0, 1, 2], [3, 4, 5]])
            ids = np.array([0, 1])
            share = view_support(
                vertices, faces, ids, np.array([0, 1]), root / 'depth', root / 'model', root / 'trajectory.csv'
            )
            self.assertEqual(share[0], 1.0)
            self.assertEqual(share[1], 0.0)
            with self.assertRaises(FileNotFoundError):
                view_support(
                    vertices, faces, ids, np.array([0, 1]), root / 'missing', root / 'model', root / 'trajectory.csv'
                )


def test_vertex_components_join_through_shared_vertices():
    import numpy as np
    from recon.surface.components import vertex_components

    triangles = np.array([[0, 1, 2], [2, 3, 4], [5, 6, 7], [8, 9, 10], [8, 10, 11]])  # 0-1 share a vertex only
    labels, sizes = vertex_components(triangles)
    assert labels[0] == labels[1] and labels[2] != labels[0] and labels[3] == labels[4]
    assert sorted(sizes.tolist()) == [1, 2, 2] and sizes.sum() == len(triangles)


def test_border_strip_filling_matches_whole_mesh_filling():
    from recon.surface.clean import fill_small_holes, boundary_vertices

    sphere = o3d.geometry.TriangleMesh.create_sphere(resolution=30)
    sphere.remove_triangles_by_index([100, 101, 400])  # two small holes
    triangles = np.asarray(sphere.triangles).copy()
    assert boundary_vertices(triangles, len(sphere.vertices)).sum() > 0
    whole = o3d.t.geometry.TriangleMesh.from_legacy(sphere).fill_holes(hole_size=1.0).to_legacy()
    strip = fill_small_holes(o3d.geometry.TriangleMesh(sphere), 1.0)
    assert len(strip.triangles) == len(whole.triangles)
    assert not boundary_vertices(np.asarray(strip.triangles), len(strip.vertices)).any()


def test_duplicate_triangles_match_open3d():
    from recon.surface.clean import duplicate_triangles

    rng = np.random.default_rng(1)
    triangles = rng.integers(0, 12, (400, 3))
    triangles = triangles[
        (triangles[:, 0] != triangles[:, 1])
        & (triangles[:, 1] != triangles[:, 2])
        & (triangles[:, 0] != triangles[:, 2])
    ]
    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(rng.random((12, 3))), o3d.utility.Vector3iVector(triangles)
    )
    mesh.remove_duplicated_triangles()
    assert len(triangles) - duplicate_triangles(triangles).sum() == len(mesh.triangles)


def test_merged_mesh_pieces_are_sized_in_full_resolution_faces(tmp_path: Path):
    """After recon.surface.tsdf --simplify a flat piece has few faces; the density file restores its size."""
    big = o3d.geometry.TriangleMesh.create_box(1, 1, 1)  # 12 faces, area 6
    small = o3d.geometry.TriangleMesh.create_sphere(0.05, resolution=10).translate((3, 0, 0))
    mesh = big + small
    source = tmp_path / 'scene.ply'
    o3d.io.write_triangle_mesh(str(source), mesh)
    out = clean(source, tmp_path / 'by_faces.ply', min_component_triangles=100, smooth_iterations=0)
    assert not out['sized_by_density'] and out['faces'] == len(small.triangles)  # by faces: the 12-face box goes
    np.save(tmp_path / 'scene.density.npy', np.full(len(mesh.vertices), 1000.0, np.float32))  # 1000 faces per unit area
    out = clean(source, tmp_path / 'by_area.ply', min_component_triangles=100, smooth_iterations=0)
    assert out['sized_by_density'] and out['faces'] == len(big.triangles)  # box: 6000 faces' worth; sphere: about 31


def test_view_support_on_the_gpu_matches_the_numpy_loop(tmp_path: Path):
    import pytest

    torch = pytest.importorskip('torch')
    if not torch.cuda.is_available():
        pytest.skip('no GPU')
    from recon.surface.clean import view_support

    rng = np.random.default_rng(1)
    (tmp_path / 'model').mkdir()
    (tmp_path / 'depth').mkdir()
    (tmp_path / 'model/cameras.txt').write_text('1 PINHOLE 160 120 150 150 80 60\n')
    frames = 6
    (tmp_path / 'model/images.txt').write_text(
        ''.join(f'{i + 1} 1 0 0 0 0 0 0 1 {i:08d}.png\n1 1 -1\n' for i in range(frames))
    )
    (tmp_path / 'trajectory.csv').write_text(
        'frame,tx,ty,tz,qx,qy,qz,qw\n' + ''.join(f'{i},{0.05 * i},0,0,0,0,0,1\n' for i in range(frames))
    )
    for i in range(frames):
        depth = (2 + 0.3 * rng.random((120, 160))).astype(np.float32)
        depth[rng.random((120, 160)) < 0.2] = 0
        np.save(tmp_path / f'depth/{i:08d}_grounded.npy', depth)
    pieces = 40
    centres = np.c_[rng.uniform(-0.5, 0.5, (pieces, 2)), rng.uniform(1.8, 2.6, pieces)]
    vertices = np.concatenate([c + 0.02 * rng.standard_normal((30, 3)) for c in centres])
    faces = np.arange(len(vertices)).reshape(-1, 3)
    ids = np.repeat(np.arange(pieces), 10)
    args = (
        vertices,
        faces,
        ids,
        np.arange(pieces),
        tmp_path / 'depth',
        tmp_path / 'model',
        tmp_path / 'trajectory.csv',
    )
    gpu, cpu = view_support(*args, gpu=True), view_support(*args, gpu=False)
    assert np.array_equal(gpu, view_support(*args, gpu=True))  # repeatable
    assert np.abs(gpu - cpu).max() < 0.05  # float64 vs float32: borderline points only


def test_hole_caps_close_small_holes_like_vtk_and_leave_large_openings():
    import open3d as o3d
    from recon.surface.clean import boundary_vertices, cap_small_holes, fill_small_holes

    sphere = o3d.geometry.TriangleMesh.create_sphere(1.0, 60)
    v, f = np.asarray(sphere.vertices), np.asarray(sphere.triangles)
    drop = np.zeros(len(f), bool)
    for centre in ([1, 0, 0], [0, 1, 0], [0, 0, 1]):  # three small holes, one triangle fan each
        nearest = np.argmin(np.linalg.norm(v - centre, axis=1))
        drop |= (f == nearest).any(1)
    drop |= v[f][:, :, 2].mean(1) < -0.6  # one large opening at the bottom
    f = f[~drop]
    caps = cap_small_holes(f, v, 0.2)
    closed = np.concatenate([f, caps])
    border = boundary_vertices(closed, len(v))
    assert not border[v[:, 2] > -0.4].any()  # small holes closed
    assert border[v[:, 2] < -0.5].any()  # the large opening stays open
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(f))
    vtk = np.asarray(fill_small_holes(mesh, 0.2).triangles)
    assert len(vtk) - len(f) == len(caps)  # same number of cap triangles as VTK
    n = lambda t: np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    centres = v[caps].mean(1)
    assert (np.einsum('ij,ij->i', n(caps), centres) > 0).all()  # caps face outwards like the sphere
