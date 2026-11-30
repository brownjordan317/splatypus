"""Fast connected-component labels for triangle meshes."""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import open3d as o3d
import torch


def triangle_components(triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Label triangles connected through shared edges, as Open3D's
    cluster_connected_triangles does, and return (labels, component sizes)."""
    triangles = np.asarray(triangles, dtype=np.int64)
    count = len(triangles)
    if not count:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    edges = np.sort(triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    codes = edges[:, 0] * (int(triangles.max()) + 1) + edges[:, 1]
    owners = np.repeat(np.arange(count), 3)
    # Labels depend only on which triangles are linked, not on the order of equal codes, so any sort gives the same
    # result; on the GPU when one is free (2026-11-25: 32 -> 23 s on Truck's 110M faces).
    order = _sort_order(codes.view(np.uint64))
    codes, owners = codes[order], owners[order]
    # Consecutive equal codes are the same edge; link the triangles that share it.
    shared = codes[1:] == codes[:-1]
    graph = coo_matrix((np.ones(int(shared.sum()), np.int8),
                        (owners[:-1][shared], owners[1:][shared])), shape=(count, count))
    # SciPy numbers components 0..n-1, so labels index the size table directly.
    _, labels = connected_components(graph, directed=False)
    return labels, np.bincount(labels)


def vertex_components(triangles: np.ndarray, vertex_count: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Label triangles connected through shared vertices, and return (labels, component sizes).

    Unlike `triangle_components`, two triangles touching at a single vertex are joined. The graph is over vertices
    with two links per triangle in 32-bit indices, so no edge table is built or sorted: on Tanks and Temples Truck
    (100M faces) 7.9 s and no memory beyond the mesh, against 32 s and 12 GB more for the edge labels, which put Barn
    (250M faces) out of RAM. 0.07% of Truck's faces change side of a 100-face cutoff (pieces hanging on by one vertex).
    """
    triangles = np.asarray(triangles)
    if not len(triangles):
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    count = int(triangles.max()) + 1 if vertex_count is None else vertex_count
    index = np.int32 if count < 2 ** 31 else np.int64
    rows = np.concatenate([triangles[:, 0], triangles[:, 1]]).astype(index, copy=False)
    cols = np.concatenate([triangles[:, 1], triangles[:, 2]]).astype(index, copy=False)
    graph = coo_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(count, count))
    del rows, cols
    _, labels = connected_components(graph, directed=False)
    del graph
    labels = labels[triangles[:, 0]]
    # Only components that hold triangles, renumbered in order: what np.unique(labels, return_inverse=True) gives,
    # without sorting every triangle's label (2026-11-25; the labels are already 0..n-1).
    used = np.zeros(int(labels.max()) + 1, bool)
    used[labels] = True
    labels = (np.cumsum(used) - 1)[labels]
    return labels, np.bincount(labels)


def orient_faces(faces: np.ndarray) -> np.ndarray:
    """Faces wound consistently across shared edges, as libigl's bfs_orient: faces are linked through edges shared
    by exactly two faces (libigl's orientable patches; an edge with three or more faces splits pieces), in each piece
    the lowest-numbered face keeps its winding and the rest follow it through a breadth-first tree; flipped faces are
    reversed ([a, b, c] -> [c, b, a]).

    bfs_orient's adjacency needs about 30 GB more than the mesh at Tanks and Temples Truck size (110M faces), past the
    46 GB cap (2026-11-25). Here faces are linked by sorting their edges, one breadth-first tree from a virtual root
    covers every piece, and each face's flip relative to its piece's first face is found by pointer jumping (the
    winding relation composes by XOR along the tree). Pieces that cannot be oriented, and edges shared by more than
    faces' tree, which may be taken in another order than bfs_orient's, so a few faces there may differ from it."""
    from scipy.sparse.csgraph import breadth_first_order
    faces = np.asarray(faces)
    count = len(faces)
    if not count:
        return faces.copy()
    # Edge links: equal sorted edges are shared; only edges shared by exactly two faces link them.
    edges = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    codes = edges[:, 0].astype(np.int64) * (int(faces.max()) + 1) + edges[:, 1]
    del edges
    order = _sort_order(codes.view(np.uint64))                  # links depend only on which edges are equal
    codes = codes[order]
    owners = (order // 3).astype(np.int64)
    del order
    equal = codes[1:] == codes[:-1]
    del codes
    pair = equal.copy()
    pair[1:] &= ~equal[:-1]                                                       # not the second link of a run
    pair[:-1] &= ~equal[1:]                                                       # nor followed by a third face
    del equal
    a, b = owners[:-1][pair], owners[1:][pair]
    del owners, pair
    _, labels = connected_components(coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(count, count)), directed=False)
    # A virtual root (index count) linked to the first face of every piece makes one tree cover them all.
    first = np.full(int(labels.max()) + 1, count, np.int64)
    np.minimum.at(first, labels, np.arange(count))
    root = np.full(len(first), count, np.int64)
    graph = coo_matrix((np.ones(len(a) + len(first), np.int8), (np.concatenate([a, root]), np.concatenate([b, first]))),
                       shape=(count + 1, count + 1)).tocsr()
    del a, b
    _, parent = breadth_first_order(graph, count, directed=False, return_predecessors=True)
    del graph
    parent = parent[:count].astype(np.int64)
    parent[parent == count] = -1                                                  # pieces' first faces
    # Winding relation to the parent: consistent faces cross their shared edge in opposite directions.
    child = np.flatnonzero(parent >= 0)
    flip = np.zeros(count, bool)
    for part in range(0, len(child), 1 << 23):
        c = child[part:part + (1 << 23)]
        mine, theirs = faces[c], faces[parent[c]]
        same = np.zeros(len(c), bool)
        for k in range(3):
            u, v = mine[:, k], mine[:, (k + 1) % 3]
            for m in range(3):
                same |= (theirs[:, m] == u) & (theirs[:, (m + 1) % 3] == v)
        flip[c] = same
    # Pointer jumping: flip relative to the piece's first face is the XOR of the relations up the tree.
    up = np.where(parent >= 0, parent, np.arange(count))
    while True:                                         # a piece's first face points at itself with flip False
        nxt = up[up]
        if (nxt == up).all():
            break
        flip ^= flip[up]
        up = nxt
    out = faces.copy()
    out[flip] = out[flip][:, ::-1]
    return out


def _hash_rows(words: np.ndarray) -> np.ndarray:
    """A 64-bit mix of each row of uint64 words (splitmix64 steps); equal rows hash equal."""
    h = np.zeros(len(words), np.uint64)
    with np.errstate(over='ignore'):
        for k in range(words.shape[1]):
            x = h ^ (words[:, k] + np.uint64(0x9E3779B97F4A7C15) * np.uint64(k + 1))
            x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            h = x ^ (x >> np.uint64(31))
    return h


def _sort_order(h: np.ndarray) -> np.ndarray:
    try:
        if torch.cuda.is_available():
            order = torch.sort(torch.from_numpy(h.view(np.int64)).cuda(), stable=True)[1].cpu().numpy()
            # Hand the sort's memory back: left in torch's cache (15 GB at Truck size) it looked taken to the
            # denoiser's device check, which then chose the CPU (Truck 693 s instead of ~120 s, 2026-11-26).
            torch.cuda.empty_cache()
            return order
    except RuntimeError:                                         # the card is full: the same order on the CPU
        torch.cuda.empty_cache()
    return np.argsort(h.view(np.int64), kind='stable')


def _keep_first(words: np.ndarray):
    """For rows of uint64 `words`, the first occurrence of each distinct row in input order, and every row's index
    among those first occurrences (what an unordered_map keeping first insertions gives). Rows are bucketed by a
    hash; only rows whose hash is shared are compared exactly, so a mesh without duplicates costs one sort."""
    count = len(words)
    h = _hash_rows(words)
    order = _sort_order(h)
    hs = h[order]
    same = hs[1:] == hs[:-1]
    if not same.any():
        return np.arange(count), np.arange(count)
    shared = np.zeros(count, bool); shared[1:] |= same; shared[:-1] |= same
    subset = np.sort(order[shared])                                  # colliding rows, input order
    keys = np.ascontiguousarray(words[subset]).view(np.dtype((np.void, 8 * words.shape[1]))).ravel()
    _, first_local, inverse = np.unique(keys, return_index=True, return_inverse=True)
    representative = np.arange(count)
    representative[subset] = subset[first_local[inverse.ravel()]]
    first = np.flatnonzero(representative == np.arange(count))
    return first, np.searchsorted(first, representative)


def crop_mesh(mesh, box):
    """Open3D's TriangleMesh.crop(box), the same arrays bit for bit, in NumPy (2026-11-25: 102 -> 30 s on Tanks and
    Temples Truck, 114M faces). Open3D keeps the vertices inside the box and the triangles with all three corners
    inside, then cleans up in this order: duplicated vertices merged (first occurrence kept), duplicated triangles
    removed (same up to rotation, winding kept), unreferenced vertices removed, degenerate triangles removed."""
    v = np.asarray(mesh.vertices); f = np.asarray(mesh.triangles)
    has_c, has_n = mesh.has_vertex_colors(), mesh.has_vertex_normals()
    c = np.asarray(mesh.vertex_colors) if has_c else None; n = np.asarray(mesh.vertex_normals) if has_n else None
    lo, hi = np.asarray(box.min_bound), np.asarray(box.max_bound)
    inside = np.flatnonzero(np.all((v >= lo) & (v <= hi), 1))
    remap = np.full(len(v), -1, np.int64); remap[inside] = np.arange(len(inside))
    t = remap[f]; t = t[(t >= 0).all(1)]
    v, c, n = v[inside], (c[inside] if has_c else None), (n[inside] if has_n else None)
    # RemoveDuplicatedVertices
    first, index = _keep_first(np.ascontiguousarray(v).view(np.uint64))
    if len(first) < len(v):
        v, t = v[first], index[t]
        c = c[first] if has_c else None; n = n[first] if has_n else None
    # RemoveDuplicatedTriangles: same triangle up to rotation (winding kept)
    # ties (equal indices) - Open3D's branches: if t0<=t1: (t0<=t2 ? t0t1t2 : t2t0t1) else (t1<=t2 ? t1t2t0 : t2t0t1)
    a, b, cc = t[:, 0], t[:, 1], t[:, 2]
    canon = np.where((a <= b)[:, None], np.where((a <= cc)[:, None], t, t[:, [2, 0, 1]]),
                     np.where((b <= cc)[:, None], t[:, [1, 2, 0]], t[:, [2, 0, 1]]))
    first, _ = _keep_first(np.ascontiguousarray(canon).view(np.uint64))
    t = t[first]
    # RemoveUnreferencedVertices
    used = np.zeros(len(v), bool); used[t] = True
    if not used.all():
        remap = np.cumsum(used) - 1; t = remap[t]; v = v[used]
        c = c[used] if has_c else None; n = n[used] if has_n else None
    # RemoveDegenerateTriangles
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 2] != t[:, 0])]
    out = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(t.astype(np.int32)))
    if has_c: out.vertex_colors = o3d.utility.Vector3dVector(c)
    if has_n: out.vertex_normals = o3d.utility.Vector3dVector(n)
    return out
