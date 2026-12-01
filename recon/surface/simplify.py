"""Lighter copy of a scene mesh: faces merged wherever the shape stays within what the photos resolve.

The fused scene meshes sample the surface at half the best view's pixel footprint (the sampling rule of the TSDF), so
flat walls and ground carry as many faces as detail: Tanks and Temples Barn has 253M faces, more than desktop viewers
(and nvdiffrast's rasteriser, in Gomez et al.'s virtual-scanning evaluation) can load (2026-11-16, the user). Steps:

1. Trim (with --model and --trajectory): background the cameras are not aimed at (`look_at_keep`).
2. Exact cleanup: degenerate faces (a repeated corner) and duplicate faces (the same three corners) are dropped.
3. Simplification per region (spatial chunks of about CHUNK_FACES faces, borders fixed, seams welded): quadric edge
   collapse (Garland and Heckbert 1997) through pyfqmr (MIT; Fast-Quadric-Mesh-Simplification, Sven Forstmann), no
   collapse costing more than the region's pixel footprint squared (2 x its median edge, NYQUIST 0.5 in
   recon.surface.tsdf). pyfqmr's quadric error sums squared distances over every merged plane, so the surface moves far
   less than a footprint: measured p99 0.13-0.15 tau on Truck and Ignatius. A bound from the surface's own scatter was
   tried and dropped (2026-11-16, docs/LOG.md): the fused surface is smoother than the footprint bound's displacement.
4. Unseen shells (with the cameras): connected pieces no camera ray reaches at the working resolution (walls the
   TSDF leaves inside closed objects) are dropped whole; a piece with any seen face stays whole, so no hole opens.

Vertex colours are carried over from the nearest original vertex. Peak memory follows the chunk, not the mesh.

Peer scoring: the 2DGS-variant Tanks and Temples metric samples vertices and face centres, so a lighter mesh scores
lower recall there; Gomez et al.'s uniform evaluation is density-invariant (docs/LOG.md 2026-11-16).

    python3 -m recon.surface.simplify MESH.ply [--model SPARSE_TXT --trajectory TRAJECTORY.csv] [--output MESH_light.ply]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from recon.surface.preview import read_ply

CHUNK_FACES = 1_000_000  # faces per region: the noise and footprint are measured per region, so smaller follows
# the surface more closely; border edges stay fixed (about 0.4% of a region's faces)
ITERATIONS = 100  # pyfqmr passes; the error cap is reached at the last one whatever the count


def convergence(centres: np.ndarray, axes: np.ndarray) -> np.ndarray:
    """Least-squares point nearest to every line centre + t axis."""
    A, b = np.zeros((3, 3)), np.zeros(3)
    for c, a in zip(centres, axes):
        P = np.eye(3) - np.outer(a, a)
        A += P
        b += P @ c
    return np.linalg.lstsq(A, b, rcond=None)[0]


WORKER_GB = (
    3 * 0.5 * CHUNK_FACES / 1e6
)  # a worker holds up to two regions in flight plus one result, 0.5 GB per M faces
MAIN_PER_FILE = 3.0  # the main process holds the mesh about 3x its file size (Barn 2026-11-18:
# 7.6 GB mesh, 16 workers, passed 46 GB)


def free_memory_gb() -> float:
    """Memory this process may still use: the lesser of the system's available memory and its cgroup's headroom
    (systemd-run -p MemoryMax caps the queue's jobs)."""
    free = float('inf')
    try:
        for line in open('/proc/meminfo'):
            if line.startswith('MemAvailable:'):
                free = int(line.split()[1]) / 2**20
    except OSError:
        pass
    try:
        group = open('/proc/self/cgroup').read().strip().split('::')[-1]
        root = Path('/sys/fs/cgroup') / group.lstrip('/')
        for d in (root, *root.parents):
            limit = d / 'memory.max'
            if limit.exists() and limit.read_text().strip() != 'max':
                free = min(free, (int(limit.read_text()) - int((d / 'memory.current').read_text())) / 2**30)
    except (OSError, ValueError, IndexError):
        pass
    return free


def pool_size(mesh_gb: float = 0.0) -> int:
    """Workers for a mesh of this file size: half the cores, fewer where the memory left after the main process's copy
    of the mesh does not hold them (SIMPLIFY_WORKERS overrides)."""
    if os.environ.get('SIMPLIFY_WORKERS'):
        return max(1, int(os.environ['SIMPLIFY_WORKERS']))
    cores = max(1, (os.cpu_count() or 2) // 2)
    room = free_memory_gb() - MAIN_PER_FILE * mesh_gb
    return int(max(1, min(cores, room // WORKER_GB)))


def worker_pool(mesh_gb: float = 0.0):
    """Process pool sized by pool_size, each worker single-threaded (spawned workers read the environment at start;
    16 workers each running a full BLAS/OpenMP thread pool made the trim only 2x faster, 2026-11-16)."""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    names = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')
    saved = {k: os.environ.get(k) for k in names}
    os.environ.update({k: '1' for k in names})
    try:
        workers = pool_size(mesh_gb)
        pool = ProcessPoolExecutor(
            workers, mp_context=get_context('spawn')
        )  # fork from a threaded process can deadlock
        pool.submit(int).result()  # start the workers while the variables hold
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return pool, workers


def _keep_chunk(job):
    """look_at_keep for one chunk of vertices (a worker's share)."""
    p, R, C, limit, K, width, height = job
    k = np.zeros(len(p), bool)
    for i in range(len(R)):
        todo = np.flatnonzero(~k)
        if not len(todo):
            break
        q = (p[todo] - C[i]) @ R[i]
        z = q[:, 2]
        ok = (z > 0) & (z <= limit[i])
        z = np.maximum(z, 1e-9)
        u = K[i][0, 0] * q[:, 0] / z + K[i][0, 2]
        v = K[i][1, 1] * q[:, 1] / z + K[i][1, 2]
        k[todo[ok & (u >= 0) & (u < width) & (v >= 0) & (v < height)]] = True
    return k


def look_at_keep(xyz, model: Path, trajectory: Path, chunk: int = 1_000_000, mesh_gb: float = 0.0) -> np.ndarray:
    """Vertices some camera sees inside its image no deeper than the point the cameras look at (2026-11-16).

    c is the point nearest every optical axis; camera i keeps what lies in its image up to its distance d_i to c along
    its axis. The object's far side is kept by the cameras on the other side; background behind or beside the object,
    beyond every camera's look-at distance, is dropped. On the four Tanks and Temples development scenes it removed
    5-32% of the faces and no scored surface (F unchanged; docs/LOG.md). When the axes are near parallel (a facade
    shot from one side) c is far away and nothing is trimmed. Vertex chunks run on half the cores (Ignatius: 143 s in
    one process, 2026-11-16)."""
    from recon.common.camera import frame_intrinsics
    from recon.common.trajectory import load_poses

    poses = load_poses(Path(trajectory))
    K = frame_intrinsics(Path(model))
    width, height = [
        int(x)
        for x in next(
            line for line in (Path(model) / 'cameras.txt').read_text().splitlines() if line and line[0] != '#'
        ).split()[2:4]
    ]
    frames = [f for f in poses if f in K]
    R = np.array([poses[f][0] for f in frames])  # camera to world
    C = np.array([poses[f][1] for f in frames])
    axes = R[:, :, 2]
    limit = np.einsum('ij,ij->i', convergence(C, axes) - C, axes)
    Ks = np.array([K[f] for f in frames])
    if not len(xyz):
        return np.zeros(0, bool)
    jobs = (
        (np.asarray(xyz[s : s + chunk], np.float64), R, C, limit, Ks, width, height) for s in range(0, len(xyz), chunk)
    )
    pool, _ = worker_pool(mesh_gb)
    with pool:
        return np.concatenate(list(pool.map(_keep_chunk, jobs)))


def edge_spacing(xyz: np.ndarray, triangles: np.ndarray) -> float:
    """Median edge length: the local grid spacing of a marching-cubes mesh."""
    a, b = xyz[triangles[:, 0]], xyz[triangles[:, 1]]
    return float(np.median(np.linalg.norm(a - b, axis=1)))


def simplify_piece(xyz: np.ndarray, triangles: np.ndarray, threshold: float):
    """Quadric collapse of one piece with its open borders fixed and no collapse costing more than threshold."""
    import pyfqmr

    aggressiveness = math.log(threshold / 1e-9) / math.log(ITERATIONS + 3) if threshold > 1e-9 else 0.0
    simplifier = pyfqmr.Simplify()
    simplifier.setMesh(np.ascontiguousarray(xyz, np.float64), np.ascontiguousarray(triangles, np.int32))
    simplifier.simplify_mesh(
        target_count=1, aggressiveness=aggressiveness, preserve_border=True, max_iterations=ITERATIONS, verbose=False
    )
    vertices, faces, _ = simplifier.getMesh()
    return np.asarray(vertices, np.float64), np.asarray(faces, np.int64)


def clean_faces(triangles: np.ndarray) -> np.ndarray:
    """Drop faces with a repeated corner, and every face whose three corners another face also uses.

    Faces on the same three corners are a zero-thickness fold (quadric collapse leaves some on noisy input); dropping
    one copy would leave its edges with three faces, dropping both closes the surface (tests/surface/test_simplify.py)."""
    t = np.asarray(triangles)
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
    _, inverse, count = np.unique(np.sort(t, 1), axis=0, return_inverse=True, return_counts=True)
    return t[count[inverse.reshape(-1)] == 1]


def bounded_piece(xyz: np.ndarray, triangles: np.ndarray):
    """Quadric collapse of one region with no collapse costing more than the region's pixel footprint squared."""
    footprint = 2 * edge_spacing(xyz, triangles)
    v, f = simplify_piece(xyz, triangles, footprint**2)
    return v, f, {'footprint': footprint}


def unseen_pieces(xyz: np.ndarray, triangles: np.ndarray, model: Path, trajectory: Path) -> np.ndarray:
    """Faces of connected pieces that no camera ray reaches (at the cameras' working resolution); True = drop."""
    import open3d as o3d
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from recon.common.camera import frame_intrinsics
    from recon.common.trajectory import load_poses

    poses = load_poses(Path(trajectory))
    K = frame_intrinsics(Path(model))
    width, height = [
        int(x)
        for x in next(
            line for line in (Path(model) / 'cameras.txt').read_text().splitlines() if line and line[0] != '#'
        ).split()[2:4]
    ]
    mesh = o3d.t.geometry.TriangleMesh()
    mesh.vertex.positions = o3d.core.Tensor(np.asarray(xyz, np.float32))
    mesh.triangle.indices = o3d.core.Tensor(np.asarray(triangles, np.int32))
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(mesh)
    seen = np.zeros(len(triangles), bool)
    u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    for f in poses:
        if f not in K:
            continue
        R, C = poses[f]
        d = (
            np.stack([(u - K[f][0, 2]) / K[f][0, 0], (v - K[f][1, 2]) / K[f][1, 1], np.ones_like(u)], -1).reshape(-1, 3)
            @ R.T
        )
        rays = np.concatenate([np.broadcast_to(C, d.shape), d], 1).astype(np.float32)
        hit = scene.cast_rays(o3d.core.Tensor(rays))['primitive_ids'].numpy()
        seen[hit[hit != scene.INVALID_ID]] = True
    n = len(xyz)
    t = np.asarray(triangles)
    graph = coo_matrix(
        (np.ones(2 * len(t), np.int8), (np.concatenate([t[:, 0], t[:, 1]]), np.concatenate([t[:, 1], t[:, 2]]))),
        shape=(n, n),
    )
    _, label = connected_components(graph, directed=False)
    piece = label[t[:, 0]]
    seen_piece = np.zeros(label.max() + 1, bool)
    seen_piece[piece[seen]] = True
    return ~seen_piece[piece]


def _region(job):
    """One region for the worker pool: simplified vertices (float32), faces, colours from the nearest original vertex."""
    from scipy.spatial import cKDTree

    xyz, local, rgb = job
    v, f, info = bounded_piece(xyz, local)
    colours = rgb[cKDTree(xyz).query(v)[1]].astype(np.uint8) if rgb is not None else None
    return v.astype(np.float32), f, colours, info['footprint']


def simplify_tile(xyz: np.ndarray, triangles: np.ndarray, rgb: np.ndarray | None):
    """Merge one TSDF tile's piece as step 3 does a region (open borders fixed, so neighbouring tiles still meet).

    For recon.surface.tsdf --simplify, run in its worker pool. Also returns the piece's original faces per unit area,
    which cleanup uses to size floating pieces in full-resolution faces (recon.surface.clean)."""
    a, b, c = (xyz[triangles[:, k]].astype(np.float64) for k in range(3))
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum()
    triangles = clean_faces(triangles)
    v, f, colours, _ = _region((np.asarray(xyz, np.float64), triangles, rgb))
    return v, f.astype(np.int32), colours, len(triangles) / max(area, 1e-30)


def chunks(centres: np.ndarray, faces_per_chunk: int) -> np.ndarray:
    """Chunk id per face: a regular grid over the face centres, sized for about faces_per_chunk faces per cell."""
    count = max(1, int(np.ceil(len(centres) / faces_per_chunk)))
    low, high = centres.min(0), centres.max(0)
    extent = np.maximum(high - low, 1e-12)
    # cells along each axis in proportion to its extent, product about `count`
    share = extent / extent.prod() ** (1 / 3)
    cells = np.maximum(1, np.round(share * count ** (1 / 3))).astype(int)
    ijk = np.minimum(((centres - low) / extent * cells).astype(int), cells - 1)
    return (ijk[:, 0] * cells[1] + ijk[:, 1]) * cells[2] + ijk[:, 2]


def simplify(
    path: Path,
    output: Path,
    faces_per_chunk: int = CHUNK_FACES,
    model: Path | None = None,
    trajectory: Path | None = None,
    merge: bool = True,
) -> dict:
    """Steps 1-4 of the module docstring; merge=False skips step 3 (a mesh recon.surface.tsdf --simplify already merged:
    a second pass would take the merged mesh's longer edges for the footprint and move the surface further)."""
    started = time.time()
    mesh_gb = path.stat().st_size / 2**30
    steps, mark = {}, [started]

    def step(name):
        now = time.time()
        steps[name] = round(now - mark[0], 1)
        mark[0] = now

    vertices, triangles = read_ply(path)
    step('read')
    names = vertices.dtype.names
    colour = all(k in names for k in ('red', 'green', 'blue'))
    xyz_all = np.stack([vertices['x'], vertices['y'], vertices['z']], 1)
    tri = np.asarray(triangles)
    source_faces = len(tri)
    if model is not None and trajectory is not None:
        keep = look_at_keep(xyz_all, model, trajectory, mesh_gb=mesh_gb)
        tri = tri[keep[tri].all(1)]
    trimmed_faces = len(tri)
    step('trim')
    tri = clean_faces(tri)
    cleaned_faces = len(tri)
    step('cleanup')
    centres = np.zeros((len(tri), 3), np.float32)
    for s in range(0, len(tri), 20_000_000):
        t = tri[s : s + 20_000_000]
        centres[s : s + len(t)] = (xyz_all[t[:, 0]] + xyz_all[t[:, 1]] + xyz_all[t[:, 2]]) / 3
    cell = chunks(centres, faces_per_chunk)
    del centres
    order = np.argsort(cell, kind='stable')
    bounds = np.flatnonzero(np.diff(cell[order])) + 1
    out_vertices, out_colours, out_faces, budgets, offset = [], [], [], [], 0
    if not merge:  # one region per chunk, returned as it is
        order, bounds = np.arange(len(tri)), np.array([], np.int64)

    def regions():
        for group in np.split(order, bounds):
            t = tri[group]
            used, local = np.unique(t, return_inverse=True)
            rgb = np.stack([np.asarray(vertices[k][used]) for k in ('red', 'green', 'blue')], 1) if colour else None
            yield np.asarray(xyz_all[used], np.float64), local.reshape(-1, 3), rgb

    # Regions are independent (borders fixed), so they run in parallel; results come back in order, so the output is
    # the same as one at a time. Half the cores: each worker holds about 0.5 GB per million faces.
    if not merge:
        results = ((xyz.astype(np.float32), local, rgb, float('nan')) for xyz, local, rgb in regions())
    else:
        # Pool.imap reads the whole input at once (Barn, 2026-11-16: every region in memory, 26 GB, slower than one
        # at a time), so at most two regions per worker are in flight; results still come back in order.
        from collections import deque

        pool, workers = worker_pool(mesh_gb)

        def bounded():
            queue = deque()
            for job in regions():
                queue.append(pool.submit(_region, job))
                if len(queue) >= 2 * workers:
                    yield queue.popleft().result()
            while queue:
                yield queue.popleft().result()

        results = bounded()
    try:
        for v, f, rgb, footprint in results:
            budgets.append(footprint)
            out_vertices.append(v)
            if colour:
                out_colours.append(rgb)
            out_faces.append(f + offset)
            offset += len(v)
    finally:
        if merge:
            pool.shutdown()
    step('merge')
    xyz = np.concatenate(out_vertices)
    faces = np.concatenate(out_faces)
    # weld the seams: chunk borders were kept fixed, so shared vertices have identical coordinates
    unique, inverse = np.unique(xyz, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    first = np.full(len(unique), -1, np.int64)
    first[inverse[::-1]] = np.arange(len(xyz))[::-1]
    faces = inverse[faces]
    faces = clean_faces(faces)
    simplified_faces = len(faces)
    step('weld')
    if model is not None and trajectory is not None:
        faces = faces[~unseen_pieces(unique, faces, model, trajectory)]
        used = np.zeros(len(unique), bool)
        used[faces] = True
        index = np.cumsum(used) - 1
        first, unique, faces = first[used], unique[used], index[faces]
    record = np.empty(
        len(unique),
        np.dtype(
            [('x', '<f4'), ('y', '<f4'), ('z', '<f4')]
            + ([('red', 'u1'), ('green', 'u1'), ('blue', 'u1')] if colour else [])
        ),
    )
    record['x'], record['y'], record['z'] = unique.T
    if colour:
        rgb = np.concatenate(out_colours)[first]
        record['red'], record['green'], record['blue'] = rgb.T
    face = np.empty(len(faces), np.dtype([('n', 'u1'), ('v', '<i4', 3)]))
    face['n'], face['v'] = 3, faces
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, 'wb') as f:
        props = ''.join(f'property float {k}\n' for k in 'xyz') + (
            ''.join(f'property uchar {k}\n' for k in ('red', 'green', 'blue')) if colour else ''
        )
        f.write(
            (
                f'ply\nformat binary_little_endian 1.0\nelement vertex {len(record)}\n{props}'
                f'element face {len(face)}\nproperty list uchar int vertex_indices\nend_header\n'
            ).encode('ascii')
        )
        record.tofile(f)
        face.tofile(f)
    step('unseen_and_write')
    report = {
        'source_faces': int(source_faces),
        'after_trim': int(trimmed_faces),
        'after_cleanup': int(cleaned_faces),
        'after_simplify': int(simplified_faces),
        'faces': int(len(face)),
        'vertices': int(len(record)),
        'chunks': len(budgets),
        'budget_median': float(np.nanmedian(budgets)) if merge else None,
        'budget_min': float(np.nanmin(budgets)) if merge else None,
        'budget_max': float(np.nanmax(budgets)) if merge else None,
        'seconds': round(time.time() - started, 1),
        'step_seconds': steps,
        'workers': workers if merge else None,
    }
    output.with_suffix('.json').write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('mesh', type=Path)
    parser.add_argument('--output', type=Path, help='Default: <mesh>_light.ply beside it')
    parser.add_argument('--model', type=Path, help='COLMAP text model; with --trajectory, trims background first')
    parser.add_argument('--trajectory', type=Path)
    parser.add_argument(
        '--trim-only',
        action='store_true',
        help='Trim and clean only, no merging: for a mesh recon.surface.tsdf --simplify already merged',
    )
    args = parser.parse_args()
    output = args.output or args.mesh.with_name(args.mesh.stem + '_light.ply')
    print(
        json.dumps(
            simplify(args.mesh, output, model=args.model, trajectory=args.trajectory, merge=not args.trim_only),
            indent=2,
        )
    )
    print(output)


if __name__ == '__main__':
    main()
