"""The viewer loads meshes and clouds with their colours, and shades uncoloured ones."""

import numpy as np
import open3d as o3d

from recon.apps.view_ply import load


def test_loads_coloured_mesh_and_cloud_and_shades_plain_mesh(tmp_path):
    mesh = o3d.geometry.TriangleMesh.create_box()
    plain = tmp_path / 'plain.ply'
    o3d.io.write_triangle_mesh(str(plain), mesh)
    mesh.vertex_colors = o3d.utility.Vector3dVector(np.tile([[1.0, 0.0, 0.0]], (len(mesh.vertices), 1)))
    o3d.io.write_triangle_mesh(str(tmp_path / 'box.ply'), mesh)
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.random.default_rng(0).random((50, 3))))
    cloud.colors = o3d.utility.Vector3dVector(np.tile([[0.0, 0.0, 1.0]], (50, 1)))
    o3d.io.write_point_cloud(str(tmp_path / 'cloud.ply'), cloud)
    box, summary = load(tmp_path / 'box.ply')
    assert summary == '12 faces' and np.allclose(np.asarray(box.vertex_colors), [1, 0, 0])
    points, summary = load(tmp_path / 'cloud.ply')
    assert summary == '50 points' and np.allclose(np.asarray(points.colors), [0, 0, 1])
    shaded, _ = load(plain)
    assert shaded.has_vertex_colors() and np.ptp(np.asarray(shaded.vertex_colors)) > 0


def test_ply_files_go_to_cloudcompare_when_installed(tmp_path, monkeypatch):
    from recon.apps import view_ply

    mesh = o3d.geometry.TriangleMesh.create_box()
    o3d.io.write_triangle_mesh(str(tmp_path / 'box.ply'), mesh, write_ascii=False)
    assert view_ply.ply_size(tmp_path / 'box.ply') == '12 faces'
    monkeypatch.setattr(
        view_ply.shutil, 'which', lambda name: '/usr/bin/CloudCompare' if name == 'CloudCompare' else None
    )
    assert view_ply.external_viewer(tmp_path / 'box.ply') == ['/usr/bin/CloudCompare', str(tmp_path / 'box.ply')]
    assert view_ply.external_viewer(tmp_path / 'box.ply', prefer_open3d=True) is None
    assert view_ply.external_viewer(tmp_path / 'model.glb') is None
    monkeypatch.setattr(view_ply.shutil, 'which', lambda name: None)
    assert view_ply.external_viewer(tmp_path / 'box.ply') is None


def test_snap_terminal_variables_are_dropped_and_originals_restored():
    from recon.apps.view_ply import clean_environment

    env = {
        'PATH': '/usr/bin',
        'GTK_PATH': '/snap/code/279/usr/lib/gtk-3.0',
        'SNAP': '/snap/code/279',
        'XDG_DATA_DIRS': '/snap/code/279/usr/share:/usr/share',
        'XDG_DATA_DIRS_VSCODE_SNAP_ORIG': '/usr/share',
        'GDK_BACKEND_VSCODE_SNAP_ORIG': '',
    }
    assert clean_environment(env) == {'PATH': '/usr/bin', 'XDG_DATA_DIRS': '/usr/share'}
