#!/usr/bin/env python3
"""Remove floating TSDF fragments, fill small tears, and optionally smooth.

The result is written with 32-bit float positions and normals plus uchar
vertex colours (see recon/common/ply.py).

Hole filling is Open3D's TriangleMesh.fill_holes; smoothing is Taubin's
lambda/mu filter (Taubin, SIGGRAPH 1995) as implemented by Open3D.
"""

from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
import open3d as o3d

from recon.common.camera import frame_intrinsics
from recon.common.trajectory import load_poses
from recon.surface.components import vertex_components
from recon.surface.taubin import filter_smooth_taubin
from recon.common.ply import read_mesh, write_mesh
from recon.common.progress import done

o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)


def view_support(
    vertices: np.ndarray,
    faces: np.ndarray,
    ids: np.ndarray,
    pieces: np.ndarray,
    depth_dir: Path,
    model: Path,
    trajectory: Path,
    per_piece: int = 200,
    tolerance: float = 0.01,
    gpu: bool = True,
) -> np.ndarray:
    """For each of `pieces`, the share of the frames seeing it whose depth agrees with it (within `tolerance`, relative).

    Real surface is found by many depth maps; a floater, a few frames' depth error, by few. As a share of the frames
    that can see the piece, the measure does not depend on the length of the capture."""
    rng = np.random.default_rng(0)
    order = np.argsort(ids, kind='stable')
    starts, ends = np.searchsorted(ids[order], pieces), np.searchsorted(ids[order], pieces, side='right')
    picked = [order[a:b][rng.permutation(b - a)[:per_piece]] for a, b in zip(starts, ends)]
    owner = np.repeat(np.arange(len(pieces)), [len(x) for x in picked])
    points = vertices[faces[np.concatenate(picked), 0]].astype(np.float32)
    agree, seen = np.zeros(len(points)), np.zeros(len(points))
    poses, intrinsics = load_poses(trajectory), frame_intrinsics(model)
    if not any((depth_dir / f'{frame:08d}_grounded.npy').is_file() for frame in poses):
        raise FileNotFoundError(f'No depth for view support in {depth_dir}')
    # Each piece's bounding sphere is tested against a frame first, so only the points of pieces the frame can see
    # are projected (Barn, 66,640 pieces x 410 frames: 177 s projecting every point into every frame).
    counts = np.bincount(owner, minlength=len(pieces))
    centre = (
        np.stack([np.bincount(owner, points[:, k], len(pieces)) for k in range(3)], 1) / np.maximum(counts, 1)[:, None]
    )
    radius = np.zeros(len(pieces))
    np.maximum.at(radius, owner, np.linalg.norm(points - centre[owner], axis=1))
    # The per-point projection runs on the GPU when there is one (Barn, 410 frames: 138 s as a NumPy loop on one core,
    # 15 s here, 2026-11-24), in float64, so a point exactly on a pixel or tolerance border can land on the other side
    # than in the float32 loop (Barn: 2 of 50,869 pieces).
    try:
        import torch

        device = 'cuda' if gpu and torch.cuda.is_available() else None
    except ImportError:
        device = None
    if device and torch.cuda.mem_get_info()[0] < 4 * points.nbytes + 2**30:
        device = None  # too little free GPU memory for the points: CPU loop
    if device:
        gpu_points = torch.from_numpy(points).to(device).double()
        gpu_agree = torch.zeros(len(points), dtype=torch.float64, device=device)
        gpu_seen = torch.zeros_like(gpu_agree)
    for frame, (rotation, center) in poses.items():
        path = depth_dir / f'{frame:08d}_grounded.npy'
        if not path.is_file():
            continue
        depth = np.load(path, mmap_mode='r')
        K = intrinsics[frame]
        centre_camera = (centre - center) @ rotation
        centre_depth = np.maximum(centre_camera[:, 2], 1e-9)
        margin = radius * max(K[0, 0], K[1, 1]) / centre_depth
        maybe = (centre_camera[:, 2] + radius > 1e-3) & (
            (centre_camera[:, 2] <= radius)
            | (
                (centre_camera[:, 0] / centre_depth * K[0, 0] + K[0, 2] >= -margin)
                & (centre_camera[:, 0] / centre_depth * K[0, 0] + K[0, 2] < depth.shape[1] + margin)
                & (centre_camera[:, 1] / centre_depth * K[1, 1] + K[1, 2] >= -margin)
                & (centre_camera[:, 1] / centre_depth * K[1, 1] + K[1, 2] < depth.shape[0] + margin)
            )
        )
        if not maybe.any():
            continue
        idx = np.nonzero(maybe[owner])[0]
        if device:
            gpu_index = torch.from_numpy(idx).to(device)
            gpu_depth = torch.from_numpy(np.ascontiguousarray(depth, np.float32)).to(device)
            # float64 and explicit sums, not a GPU matrix product: cuBLAS may sum in a different order from run to run,
            # which flipped borderline points (Barn: 50,867 vs 50,869 pieces kept between two identical runs)
            x = gpu_points[gpu_index] - torch.from_numpy(center.astype(np.float64)).to(device)
            rotation64 = rotation.astype(np.float64)
            cam = [
                x[:, 0] * float(rotation64[0, k])
                + x[:, 1] * float(rotation64[1, k])
                + x[:, 2] * float(rotation64[2, k])
                for k in range(3)
            ]
            z = cam[2]
            front = z > 1e-3
            u = torch.full_like(gpu_index, -1)
            v = torch.full_like(gpu_index, -1)
            u[front] = torch.clamp(cam[0][front] / z[front] * float(K[0, 0]) + float(K[0, 2]), -1, 1e6).long()
            v[front] = torch.clamp(cam[1][front] / z[front] * float(K[1, 1]) + float(K[1, 2]), -1, 1e6).long()
            inside = front & (u >= 0) & (v >= 0) & (u < gpu_depth.shape[1]) & (v < gpu_depth.shape[0])
            observed = torch.zeros_like(z)
            observed[inside] = gpu_depth[v[inside], u[inside]].double()
            gpu_seen.index_add_(0, gpu_index, (observed > 0).double())
            gpu_agree.index_add_(0, gpu_index, ((observed > 0) & ((observed - z).abs() <= tolerance * z)).double())
            continue
        camera = (points[idx] - center.astype(np.float32)) @ rotation.astype(np.float32)
        z = camera[:, 2]
        front = z > 1e-3
        u = np.full(len(z), -1, np.int64)
        v = np.full(len(z), -1, np.int64)
        u[front] = np.clip(camera[front, 0] / z[front] * K[0, 0] + K[0, 2], -1, 1e6).astype(np.int64)
        v[front] = np.clip(camera[front, 1] / z[front] * K[1, 1] + K[1, 2], -1, 1e6).astype(np.int64)
        inside = front & (u >= 0) & (v >= 0) & (u < depth.shape[1]) & (v < depth.shape[0])
        observed = np.zeros(len(z), np.float32)
        observed[inside] = depth[v[inside], u[inside]]
        seen[idx] += observed > 0
        agree[idx] += (observed > 0) & (np.abs(observed - z) <= tolerance * z)
    if device:
        agree, seen = gpu_agree.cpu().numpy(), gpu_seen.cpu().numpy()
    return np.bincount(owner, weights=agree, minlength=len(pieces)) / np.maximum(
        np.bincount(owner, weights=seen, minlength=len(pieces)), 1
    )


def boundary_vertices(triangles: np.ndarray, vertex_count: int) -> np.ndarray:
    """Mask of vertices on an edge only one triangle uses (open borders and holes).

    Edges are counted as entries of a sparse vertex x vertex matrix (duplicates summed on conversion), so no edge table
    is sorted (Tanks and Temples Barn, 270M faces)."""
    from scipy.sparse import coo_matrix

    index = np.int32 if vertex_count < 2**31 else np.int64
    pairs = [(triangles[:, i], triangles[:, j]) for i, j in ((0, 1), (1, 2), (2, 0))]
    rows = np.concatenate([np.minimum(a, b) for a, b in pairs]).astype(index, copy=False)
    cols = np.concatenate([np.maximum(a, b) for a, b in pairs]).astype(index, copy=False)
    counts = coo_matrix((np.ones(len(rows), np.uint16), (rows, cols)), shape=(vertex_count, vertex_count)).tocsr()
    del rows, cols
    single = counts.data == 1
    on = np.zeros(vertex_count, bool)
    on[np.repeat(np.arange(vertex_count), np.diff(counts.indptr))[single]] = True
    on[counts.indices[single]] = True
    return on


def duplicate_triangles(triangles: np.ndarray) -> np.ndarray:
    """Mask of triangles repeating an earlier one with the same corners in the same cyclic order (as Open3D's
    remove_duplicated_triangles). A 64-bit hash finds candidates; only colliding hashes are compared exactly, so no
    hash map of the whole mesh is built (Barn, 270M faces: 116 s in Open3D)."""
    t = np.asarray(triangles, np.int64)
    first = np.argmin(t, 1)
    rows = np.arange(len(t))
    canonical = np.stack([t[rows, first], t[rows, (first + 1) % 3], t[rows, (first + 2) % 3]], 1)
    del t, first, rows
    with np.errstate(over='ignore'):
        unsigned = canonical.astype(np.uint64)
        hashes = (
            unsigned[:, 0] * np.uint64(0x9E3779B97F4A7C15)
            ^ unsigned[:, 1] * np.uint64(0xC2B2AE3D27D4EB4F)
            ^ unsigned[:, 2] * np.uint64(0x165667B19E3779F9)
        )
    del unsigned
    sorted_hashes = np.sort(hashes)
    repeated = sorted_hashes[1:][sorted_hashes[1:] == sorted_hashes[:-1]]
    del sorted_hashes
    out = np.zeros(len(canonical), bool)
    if not len(repeated):
        return out
    repeated = np.unique(repeated)
    pos = np.searchsorted(repeated, hashes)
    pos[pos >= len(repeated)] = 0
    candidates = np.nonzero(repeated[pos] == hashes)[0]
    sub = canonical[candidates]
    _, first_seen = np.unique(sub, axis=0, return_index=True)
    keep = np.zeros(len(candidates), bool)
    keep[first_seen] = True
    out[candidates[~keep]] = True
    return out


def fill_small_holes(mesh, hole_size: float):
    """Open3D's fill_holes (VTK's vtkFillHolesFilter) run only on the triangles touching an open border.

    Run on the whole mesh it held a second full copy (Tanks and Temples Barn, 265M faces: out of RAM). A hole's cap
    is built from its own border vertices, so filling the border strip alone gives the same caps; caps of the strip's
    artificial outer edge use vertices inside the original mesh and are dropped."""
    triangles = np.asarray(mesh.triangles)
    border = boundary_vertices(triangles, len(mesh.vertices))
    if not border.any():
        return mesh
    strip = border[triangles].any(1)
    marked = np.zeros(len(mesh.vertices), bool)
    marked[triangles[strip]] = True
    used = np.flatnonzero(marked).astype(triangles.dtype)  # = np.unique(triangles[strip]), without the sort
    del marked
    local = np.full(len(mesh.vertices), -1, np.int64)
    local[used] = np.arange(len(used))
    sub = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.asarray(mesh.vertices)[used]), o3d.utility.Vector3iVector(local[triangles[strip]])
    )
    tensor_mesh = o3d.t.geometry.TriangleMesh.from_legacy(sub)
    filled = tensor_mesh.fill_holes(hole_size=hole_size)
    points = filled.vertex.positions.cpu().numpy()
    if len(points) < len(used) or not np.allclose(points[: len(used)], np.asarray(sub.vertices)):
        raise RuntimeError('fill_holes reordered the vertices')
    result = filled.triangle.indices.cpu().numpy().astype(np.int64)
    before = local[triangles[strip]]
    if len(result) < len(before) or not np.array_equal(np.sort(result[: len(before)], 1), np.sort(before, 1)):
        raise RuntimeError('fill_holes reordered the triangles')
    caps = result[len(before) :]
    caps = caps[(caps < len(used)).all(1)]
    caps = caps[border[used][caps].all(1)]
    if len(caps):
        mesh.triangles = o3d.utility.Vector3iVector(np.concatenate([triangles, used[caps]]))
    return mesh


def cap_small_holes(triangles: np.ndarray, vertices: np.ndarray, hole_size: float) -> np.ndarray:
    """Cap triangles for every hole whose boundary is one simple loop with bounding-sphere radius under hole_size.

    A fast stand-in for VTK's vtkFillHolesFilter (2026-11-24; 150 s of Barn's cleanup on one core): boundary edges are
    the edges one triangle uses (counted on the strip of triangles touching an open border, where every edge between
    two border vertices has all its triangles), loops are their connected components where each vertex has one
    boundary edge in and one out, the radius is the largest distance from the loop's box centre, and each loop is
    fanned from its smallest vertex with the orientation opposite its boundary edges, matching the surface."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    border = boundary_vertices(triangles, len(vertices))
    if not border.any():
        return np.zeros((0, 3), np.int64)
    strip = triangles[border[triangles].any(1)].astype(np.int64)
    edge_start = strip.reshape(-1)
    edge_end = strip[:, [1, 2, 0]].reshape(-1)
    both = border[edge_start] & border[edge_end]
    edge_start, edge_end = edge_start[both], edge_end[both]
    key = np.minimum(edge_start, edge_end) * len(vertices) + np.maximum(edge_start, edge_end)
    uniq, inverse, counts = np.unique(key, return_inverse=True, return_counts=True)
    single = counts[inverse] == 1
    edge_start, edge_end = edge_start[single], edge_end[single]  # boundary half-edges a -> b, as their triangles run
    if not len(edge_start):
        return np.zeros((0, 3), np.int64)
    nodes, local = np.unique(np.concatenate([edge_start, edge_end]), return_inverse=True)
    local_start, local_end = local[: len(edge_start)], local[len(edge_start) :]
    out = np.bincount(local_start, minlength=len(nodes))
    inn = np.bincount(local_end, minlength=len(nodes))
    n, label = connected_components(
        coo_matrix((np.ones(len(local_start)), (local_start, local_end)), shape=(len(nodes),) * 2), directed=False
    )
    simple = np.ones(n, bool)
    np.logical_and.at(simple, label, (out == 1) & (inn == 1))
    positions = vertices[nodes].astype(np.float64)
    box_low = np.full((n, 3), np.inf)
    box_high = np.full((n, 3), -np.inf)
    np.minimum.at(box_low, label, positions)
    np.maximum.at(box_high, label, positions)
    radius = np.zeros(n)
    np.maximum.at(radius, label, np.linalg.norm(positions - (box_low + box_high)[label] / 2, axis=1))
    size = np.bincount(label, minlength=n)
    fill = simple & (radius < hole_size) & (size >= 3)
    anchor = np.full(n, np.iinfo(np.int64).max)
    np.minimum.at(anchor, label, nodes)
    edge_loop = label[local_start]
    take = fill[edge_loop] & (edge_start != anchor[edge_loop]) & (edge_end != anchor[edge_loop])
    return np.stack([anchor[edge_loop][take], edge_end[take], edge_start[take]], 1)


def clean(
    source: Path,
    output: Path,
    min_component_triangles: int = 1000,
    smooth_iterations: int = 5,
    min_fraction: float = 0.0,
    hole_size: float = 0.0,
    support: dict | None = None,
    hole_method: str = 'vtk',
):
    seconds, t0 = {}, time.perf_counter()

    def step(name):
        nonlocal t0
        now = time.perf_counter()
        seconds[name] = round(now - t0, 1)
        t0 = now

    mesh = read_mesh(source)
    step('read')
    if not len(mesh.triangles):
        raise ValueError(f'Empty mesh: {source}')
    ids, sizes = vertex_components(np.asarray(mesh.triangles), len(mesh.vertices))
    if not len(sizes):
        raise ValueError('No connected components')
    step('components')
    density_file = source.with_suffix('.density.npy')
    if density_file.is_file():
        # A mesh merged while it was extracted (recon.surface.tsdf --simplify): its face counts no longer measure
        # size, so each piece counts the faces the full-resolution mesh had there - area x that tile's faces per area.
        density = np.load(density_file)
        if len(density) != len(mesh.vertices):
            raise ValueError(f'{density_file} does not match {source}')
        v, f = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
        area = 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
        sizes = np.bincount(ids, area * density[f[:, 0]], len(sizes))
    # Keeping tiny isolated sheets produces floating debris in Blender. Scene
    # meshes also drop pieces small relative to the main surface: those are
    # depth outliers that a few views agreed on, floating off the surface.
    cutoff = min(max(min_component_triangles, int(min_fraction * sizes.max())), int(sizes.max()))
    kept = sizes >= cutoff
    if support:
        # Pieces this small are checked against the depth; the main surface never is.
        small = np.nonzero(kept & (sizes < support['fraction'] * sizes.max()))[0]
        if len(small):
            share = view_support(
                np.asarray(mesh.vertices),
                np.asarray(mesh.triangles),
                ids,
                small,
                support['depth_dir'],
                support['model'],
                support['trajectory'],
            )
            kept[small[share < support['min_share']]] = False
        step('view_support')
    mesh.remove_triangles_by_mask(~kept[ids])
    mesh.remove_unreferenced_vertices()
    mesh.remove_degenerate_triangles()
    mesh.remove_triangles_by_mask(duplicate_triangles(np.asarray(mesh.triangles)))
    step('remove')
    if hole_size > 0:
        if hole_method == 'caps':
            caps = cap_small_holes(np.asarray(mesh.triangles), np.asarray(mesh.vertices), hole_size)
            if len(caps):
                mesh.triangles = o3d.utility.Vector3iVector(np.concatenate([np.asarray(mesh.triangles), caps]))
        else:
            mesh = fill_small_holes(mesh, hole_size)
        step('holes')
    if smooth_iterations:
        # Open3D's filter_smooth_taubin, bit for bit, without its per-vertex hash sets (Meetingroom's 131M vertices did
        # not fit 46 GB); the normals it would smooth are recomputed below, so they are left out.
        mesh = filter_smooth_taubin(mesh, smooth_iterations, 0.5, -0.53, normals=False)
    mesh.compute_vertex_normals()
    step('smooth_and_normals')
    write_mesh(output, mesh)
    step('write')
    summary = {
        'source_components': len(sizes),
        'kept_components': int(kept.sum()),
        'source_faces': int(round(sizes.sum())),
        'faces': len(mesh.triangles),
        'sized_by_density': density_file.is_file(),
        'vertices': len(mesh.vertices),
        'smoothing_iterations': smooth_iterations,
        'hole_size': hole_size,
        'step_seconds': seconds,
    }
    output.with_suffix('.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--min-component-triangles', type=int, default=1000)
    parser.add_argument(
        '--min-fraction', type=float, default=0.0, help='Also drop pieces smaller than this fraction of the largest'
    )
    parser.add_argument(
        '--hole-size', type=float, default=0.0, help='Fill holes up to this size in map units (0 = off)'
    )
    parser.add_argument(
        '--min-support',
        type=float,
        default=0.0,
        help='Drop pieces under --support-fraction of the largest unless this share of the frames seeing them '
        'has depth agreeing with them (needs --depth-dir, --model, --trajectory)',
    )
    parser.add_argument('--support-fraction', type=float, default=0.05)
    parser.add_argument('--depth-dir', type=Path)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--trajectory', type=Path)
    parser.add_argument('--smooth-iterations', type=int, default=5)
    parser.add_argument(
        '--hole-method',
        choices=('vtk', 'caps'),
        default='vtk',
        help='vtk: Open3D/VTK fill_holes on the border strip; caps: our array loop capper (faster)',
    )
    args = parser.parse_args()
    summary = clean(
        args.source,
        args.output,
        args.min_component_triangles,
        args.smooth_iterations,
        args.min_fraction,
        args.hole_size,
        {
            'min_share': args.min_support,
            'fraction': args.support_fraction,
            'depth_dir': args.depth_dir,
            'model': args.model,
            'trajectory': args.trajectory,
        }
        if args.min_support > 0
        else None,
        args.hole_method,
    )
    done(
        f"Mesh cleanup: kept {summary['kept_components']} of {summary['source_components']} pieces, {summary['faces']:,} faces"
    )


if __name__ == '__main__':
    main()
