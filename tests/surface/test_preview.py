import numpy as np
import open3d as o3d

from recon.surface.preview import preview, read_ply


def test_preview_reaches_the_face_target_and_keeps_the_shape(tmp_path):
    mesh = o3d.geometry.TriangleMesh.create_sphere(1.0, resolution=120)
    mesh.vertex_colors = o3d.utility.Vector3dVector(np.full((len(mesh.vertices), 3), 0.5))
    source = tmp_path / 'sphere.ply'
    o3d.io.write_triangle_mesh(str(source), mesh, write_ascii=False)
    total = len(mesh.triangles)
    report = preview(source, tmp_path / 'small.ply', faces=total // 10)
    assert abs(report['faces'] - total // 10) < 0.25 * total // 10
    vertices, triangles = read_ply(tmp_path / 'small.ply')
    radius = np.linalg.norm(np.stack([vertices['x'], vertices['y'], vertices['z']], 1), axis=1)
    assert np.abs(radius - 1).max() < 0.05 and triangles.max() < len(vertices)
    assert (vertices['red'] == 128).all() or (vertices['red'] == 127).all()
    small = o3d.io.read_triangle_mesh(str(tmp_path / 'small.ply'))
    assert len(small.triangles) == report['faces']
