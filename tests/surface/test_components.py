"""orient_faces winds faces as libigl's bfs_orient does, without its memory."""
import igl
import numpy as np
import open3d as o3d

from recon.surface.components import orient_faces


def test_orient_faces_matches_bfs_orient():
    sphere = np.asarray(o3d.geometry.TriangleMesh.create_sphere(1, 30).triangles).astype(np.int64)
    box = np.asarray(o3d.geometry.TriangleMesh.create_box().subdivide_midpoint(2).triangles).astype(np.int64)
    fin = np.array([[0, 1, 1000], [1, 0, 1001], [0, 1, 1002]])                 # an edge with three faces
    faces = np.vstack([box + 2000, sphere, fin])
    flipped = np.random.default_rng(1).random(len(faces)) < .4
    faces[flipped] = faces[flipped][:, ::-1]
    assert (orient_faces(faces) == igl.bfs_orient(faces)[0]).all()


def test_crop_mesh_matches_open3d_crop():
    from recon.surface.components import crop_mesh
    sphere = o3d.geometry.TriangleMesh.create_sphere(1, 40)
    v, f = np.asarray(sphere.vertices), np.asarray(sphere.triangles)
    n = len(v)
    # Duplicated vertices, a duplicated triangle (also rotated), a reversed one (kept), a degenerate one.
    vertices = np.vstack([v, v[5:6], v[9:10]])
    faces = np.vstack([f, f[3:4], f[3:4][:, [1, 2, 0]], f[4:5][:, ::-1], [[1, 1, 2]], [[n, 6, 7]], [[n + 1, 5, 7]]])
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices), o3d.utility.Vector3iVector(faces))
    mesh.vertex_colors = o3d.utility.Vector3dVector(np.random.default_rng(0).random((len(vertices), 3)))
    mesh.compute_vertex_normals()
    box = o3d.geometry.AxisAlignedBoundingBox([-.5, -2, -2], [2, 2, 2])
    expected, got = mesh.crop(box), crop_mesh(mesh, box)
    for name in ('vertices', 'triangles', 'vertex_colors', 'vertex_normals'):
        a, b = np.asarray(getattr(expected, name)), np.asarray(getattr(got, name))
        assert a.shape == b.shape and (a == b).all(), name


def test_triangle_components_labels_do_not_depend_on_the_sort():
    from recon.surface.components import triangle_components
    import recon.surface.components as module
    faces = np.asarray(o3d.geometry.TriangleMesh.create_box().subdivide_midpoint(3).triangles)
    faces = np.vstack([faces, faces + 1000])
    labels, sizes = triangle_components(faces)
    module_sort = module._sort_order
    try:
        module._sort_order = lambda h: np.argsort(h.view(np.int64), kind='quicksort')[::1]
        again = triangle_components(faces)
    finally:
        module._sort_order = module_sort
    assert (labels == again[0]).all() and (sizes == again[1]).all() and len(sizes) == 2
