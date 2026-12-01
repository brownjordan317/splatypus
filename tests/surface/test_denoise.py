"""Bilateral normal filtering flattens noise on faces and keeps a cube's edges sharp."""

import numpy as np
import open3d as o3d

from recon.surface.denoise import denoise


def noisy_cube(seed=0):
    box = o3d.geometry.TriangleMesh.create_box(1, 1, 1).subdivide_midpoint(4)
    clean = np.asarray(box.vertices).copy()
    return clean, clean + np.random.default_rng(seed).normal(0, 0.01, clean.shape), np.asarray(box.triangles)


def test_flat_faces_come_out_flatter():
    clean, vertices, faces = noisy_cube()
    top = np.isclose(clean[:, 2], 1) & np.all((clean[:, :2] > 0.05) & (clean[:, :2] < 0.95), 1)  # inside the top face
    out, _ = denoise(vertices, faces)
    assert np.abs(out[top, 2] - 1).mean() < 0.6 * np.abs(vertices[top, 2] - 1).mean()


def test_edges_are_not_rounded_off():
    _, vertices, faces = noisy_cube()
    out, _ = denoise(vertices, faces)
    corner = np.argmin(np.linalg.norm(vertices - [1, 1, 1], axis=1))
    # Taubin-style smoothing pulls a cube corner inward; bilateral filtering should keep it near where it was.
    assert np.linalg.norm(out[corner] - [1, 1, 1]) < 0.05


def test_no_face_is_turned_inside_out():
    from recon.surface.denoise import face_geometry

    _, vertices, faces = noisy_cube(3)
    out, oriented = denoise(vertices, faces)
    before, after = face_geometry(vertices, oriented)[1], face_geometry(out, oriented)[1]
    assert ((before * after).sum(1) < 0).mean() < 0.001


def reference(vertices, faces, spatial=1.0, range_=0.2, normal_iterations=4, vertex_iterations=10):
    """The first version (whole face-pair table via a sparse product, NumPy), kept to check the chunked one."""
    import igl
    from scipy import sparse
    from recon.surface.denoise import face_geometry

    faces = igl.bfs_orient(np.ascontiguousarray(faces, dtype=np.int64))[0]
    centres, normals, areas = face_geometry(vertices, faces)
    edge = np.linalg.norm(vertices[faces] - vertices[np.roll(faces, 1, axis=1)], axis=2).mean()
    rows = np.repeat(np.arange(len(faces)), 3)
    incidence = sparse.csr_matrix((np.ones(len(rows)), (rows, faces.reshape(-1))), shape=(len(faces), len(vertices)))
    shared = (incidence @ incidence.T).tocoo()
    i, j = shared.row[shared.row != shared.col], shared.col[shared.row != shared.col]
    for _ in range(normal_iterations):
        d = np.linalg.norm(centres[i] - centres[j], axis=1)
        n = np.linalg.norm(normals[i] - normals[j], axis=1)
        w = areas[j] * np.exp(-((d / (spatial * edge)) ** 2) / 2) * np.exp(-((n / range_) ** 2) / 2)
        b = areas[:, None] * normals
        np.add.at(b, i, w[:, None] * normals[j])
        normals = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-20)
    v = vertices.copy()
    counts = np.bincount(faces.reshape(-1), minlength=len(v)).astype(float)[:, None]
    for _ in range(vertex_iterations):
        c = v[faces].mean(1)
        before = face_geometry(v, faces)[1]
        moved = np.zeros_like(v)
        for k in range(3):
            np.add.at(moved, faces[:, k], normals * ((c - v[faces[:, k]]) * normals).sum(1, keepdims=True))
        cand = v + moved / np.maximum(counts, 1)
        for _ in range(20):
            flipped = (face_geometry(cand, faces)[1] * before).sum(1) < 0
            if not flipped.any():
                break
            frozen = np.zeros(len(v), bool)
            frozen[faces[flipped].reshape(-1)] = True
            cand[frozen] = v[frozen]
        v = cand
    return v, faces


def test_chunked_filter_matches_the_whole_pair_table(monkeypatch):
    import recon.surface.denoise as module

    monkeypatch.setattr(module, '_SLICE', 257)  # many slices of per-face geometry
    _, vertices, faces = noisy_cube(5)
    faces = np.vstack([faces, [[0, 0, 1]]])  # a degenerate face, a vertex listed twice
    expected, oriented = reference(vertices, faces)
    out, faces_out = module.denoise(vertices, faces, device='cpu', chunk=100)  # many neighbour chunks
    assert (faces_out == oriented).all()
    assert np.abs(out - expected).max() < 1e-12
