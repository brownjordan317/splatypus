import numpy as np
import open3d as o3d
import pytest

from recon.surface.taubin import filter_smooth_taubin


def _mesh(seed, faces=4000, vertices=1500):
    rng = np.random.default_rng(seed)
    tri = rng.integers(0, vertices, (faces, 3))
    tri[:40, 1] = tri[:40, 0]                       # degenerate triangles: a vertex its own neighbour
    tri[40:80] = tri[80:120][:, [1, 2, 0]]          # repeated triangles, rotated
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(rng.normal(size=(vertices + 7, 3))),
                                     o3d.utility.Vector3iVector(tri))   # the last 7 vertices have no neighbours
    mesh.vertex_normals = o3d.utility.Vector3dVector(rng.normal(size=(vertices + 7, 3)))
    mesh.vertex_colors = o3d.utility.Vector3dVector(rng.random((vertices + 7, 3)))
    return mesh


def _bits(a):
    return np.asarray(a).view(np.uint64)


@pytest.mark.parametrize('seed', [0, 1])
def test_taubin_matches_open3d_bit_for_bit(seed):
    reference = _mesh(seed).filter_smooth_taubin(number_of_iterations=5, lambda_filter=.5, mu=-.53)
    ours = filter_smooth_taubin(_mesh(seed), 5, .5, -.53)
    for name in ('vertices', 'vertex_normals', 'vertex_colors'):
        assert np.array_equal(_bits(getattr(reference, name)), _bits(getattr(ours, name))), name


def test_taubin_can_leave_the_normals():
    mesh = _mesh(2)
    before = np.asarray(mesh.vertex_normals).copy()
    reference = _mesh(2).filter_smooth_taubin(number_of_iterations=3, lambda_filter=.5, mu=-.53)
    filter_smooth_taubin(mesh, 3, .5, -.53, normals=False)
    assert np.array_equal(np.asarray(mesh.vertex_normals), before)
    assert np.array_equal(_bits(mesh.vertices), _bits(reference.vertices))
    assert np.array_equal(_bits(mesh.vertex_colors), _bits(reference.vertex_colors))
