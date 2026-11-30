import numpy as np
import open3d as o3d

from recon.common.ply import read_mesh, read_ply_arrays, write_ply


def _same(a, b):
    assert np.array_equal(np.asarray(a.vertices), np.asarray(b.vertices))
    assert np.array_equal(np.asarray(a.triangles), np.asarray(b.triangles))
    assert np.array_equal(np.asarray(a.vertex_normals), np.asarray(b.vertex_normals))
    assert np.allclose(np.asarray(a.vertex_colors), np.asarray(b.vertex_colors), atol=1e-12)


def test_read_mesh_matches_open3d_on_our_ply(tmp_path):
    rng = np.random.default_rng(0)
    sphere = o3d.geometry.TriangleMesh.create_sphere(1.0, 20)
    sphere.compute_vertex_normals()
    colours = rng.integers(0, 256, (len(sphere.vertices), 3)).astype(np.uint8)
    path = tmp_path / 'm.ply'
    write_ply(
        path, np.asarray(sphere.vertices), colours, np.asarray(sphere.vertex_normals), np.asarray(sphere.triangles)
    )
    assert read_ply_arrays(path) is not None
    _same(read_mesh(path), o3d.io.read_triangle_mesh(str(path)))


def test_read_mesh_matches_open3d_on_open3d_ply(tmp_path):
    sphere = o3d.geometry.TriangleMesh.create_sphere(1.0, 12)
    sphere.compute_vertex_normals()
    sphere.paint_uniform_color([0.2, 0.4, 0.6])
    path = tmp_path / 'o.ply'
    o3d.io.write_triangle_mesh(str(path), sphere)
    _same(read_mesh(path), o3d.io.read_triangle_mesh(str(path)))


def test_read_ply_arrays_declines_ascii(tmp_path):
    sphere = o3d.geometry.TriangleMesh.create_sphere(1.0, 6)
    path = tmp_path / 'a.ply'
    o3d.io.write_triangle_mesh(str(path), sphere, write_ascii=True)
    assert read_ply_arrays(path) is None
    assert len(read_mesh(path).triangles) == len(sphere.triangles)
