#!/usr/bin/env python3
"""Fuse full-image depth maps into a sparse static-scene TSDF.

Volumetric TSDF fusion (Curless and Levoy, SIGGRAPH 1996) on Open3D's
VoxelBlockGrid spatial hash (Dong et al., "ASH", TPAMI 2023). The
compute_unique_block_coordinates / integrate / extract_triangle_mesh sequence
follows Open3D's tensor reconstruction example
(examples/python/t_reconstruction_system/integrate.py,
https://github.com/isl-org/Open3D; MIT). Capacity sizing, prefetching and the
discontinuity check are this project's.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from recon.common.camera import frame_intrinsics
from recon.common.trajectory import load_poses
from recon.common.progress import bar, done, spinner


def depth_validity(depth: np.ndarray, min_depth: float, max_depth: float, discontinuity_tau: float) -> np.ndarray:
    valid = np.isfinite(depth) & (depth > min_depth) & (depth < max_depth)
    safe = np.where(valid, depth, 0).astype('float32')
    # A missing neighbour is not a zero-depth surface. Normalize the local
    # stencil by its valid samples before measuring depth discontinuities.
    weight = cv2.GaussianBlur(valid.astype('float32'), (3, 3), 0, borderType=cv2.BORDER_REPLICATE)
    average = cv2.GaussianBlur(safe, (3, 3), 0, borderType=cv2.BORDER_REPLICATE) / np.maximum(weight, 1e-6)
    gx = cv2.Sobel(average, cv2.CV_32F, 1, 0, ksize=3) / 8
    gy = cv2.Sobel(average, cv2.CV_32F, 0, 1, ksize=3) / 8
    relative_jump = np.hypot(gx, gy) / np.maximum(safe, 1e-6)
    return valid & (relative_jump <= discontinuity_tau)


BLOCK_RESOLUTION = 16
# tsdf + weight + RGB color, float32, per voxel.
NYQUIST = 0.5  # two grid samples per best-view pixel footprint
BAND_SIGMAS = 2.0  # --band-scatter: the band holds +-2 sigma of single views (about 95%)
BYTES_PER_BLOCK = BLOCK_RESOLUTION**3 * (1 + 1 + 3) * 4
# Hash-map slots per expected block. Open3D's CUDA hash map corrupts memory rather than failing as it fills (audi at 51%
# load; 2026-11-17, Barn reference cameras with densified Gaussians: an illegal memory access in a tile 32% full, sized
# 3x), so keep each map under about 17% load.
HASH_HEADROOM = 6
EXTRA_OFFSET = 10**7  # frame ids of --extra frame sets start here (real frames are below it)


def frame_blocks(
    depth: np.ndarray,
    valid: np.ndarray,
    K: np.ndarray,
    rotation: np.ndarray,
    center: np.ndarray,
    block_size: float,
    truncation: float,
    stride: int = 4,
    bounds: np.ndarray | None = None,
) -> np.ndarray:
    """Block keys within the truncation band of one frame's surface samples."""
    v, u = np.nonzero(valid[::stride, ::stride])
    z = depth[::stride, ::stride][v, u].astype('float64')
    u = u * stride
    v = v * stride
    camera = np.column_stack(((u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z))
    world = camera @ rotation.T + center
    if bounds is not None:
        world = world[np.all((world >= bounds[0] - truncation) & (world <= bounds[1] + truncation), axis=1)]
    keys = []
    # Corners of the truncation cube cover every block a sample can touch.
    for corner in np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3):
        index = np.floor((world + corner * truncation) / block_size).astype(np.int64)
        index += 1 << 20
        keys.append((index[:, 0] << 42) | (index[:, 1] << 21) | index[:, 2])
    return np.unique(np.concatenate(keys))


def frame_extent(
    depth: np.ndarray, K: np.ndarray, rotation: np.ndarray, center: np.ndarray, stride: int = 8
) -> np.ndarray | None:
    """World-frame box enclosing one frame's surface samples, or None if it has none."""
    v, u = np.nonzero(depth[::stride, ::stride] > 0)
    if not len(u):
        return None
    z = depth[::stride, ::stride][v, u].astype('float64')
    u, v = u * stride, v * stride
    camera = np.column_stack(((u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z))
    world = camera @ rotation.T + center
    return np.stack([world.min(0), world.max(0)])


def vertex_normals(vertices: np.ndarray, triangles: np.ndarray, chunk: int = 1 << 24) -> np.ndarray:
    """Unit vertex normals as Open3D's compute_vertex_normals: the sum of the unnormalised (area-weighted) normals of
    the faces at each vertex, normalised; zero where a vertex has no face area. On the GPU when its free memory holds
    the sums and a face chunk (Barn, 146M vertices: about 3.5 GB), else, or if that still runs short, on the CPU in
    face chunks; nothing here is sized for one card (2026-11-24)."""
    try:
        import torch

        device = 'cuda' if torch.cuda.is_available() else None
    except ImportError:
        device = None
    if device:
        torch.cuda.empty_cache()
        need = len(vertices) * 3 * 4 * 2 + chunk * 120  # sums and positions (float32), one face chunk
        if torch.cuda.mem_get_info()[0] > 1.2 * need:
            try:
                points = torch.from_numpy(vertices).to(device)
                total = torch.zeros((len(vertices), 3), dtype=torch.float32, device=device)
                for start in range(0, len(triangles), chunk):
                    t = torch.from_numpy(np.ascontiguousarray(triangles[start : start + chunk])).to(device).long()
                    p0 = points[t[:, 0]]
                    n = torch.cross(points[t[:, 1]] - p0, points[t[:, 2]] - p0, dim=1)
                    for k in range(3):
                        total.index_add_(0, t[:, k], n)
                    del t, p0, n
                del points
                length = total.norm(dim=1, keepdim=True)
                total.div_(length.clamp_(min=1e-30))
                total[length[:, 0] <= 1e-30] = 0
                out = total.cpu().numpy()
                del total, length
                torch.cuda.empty_cache()
                return out
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
    total = np.zeros((len(vertices), 3))
    step = max(chunk, len(triangles) // 4 + 1)  # few chunks: each bincount allocates all vertices
    for start in range(0, len(triangles), step):
        t = triangles[start : start + step]
        p0 = vertices[t[:, 0]].astype(np.float64)
        n = np.cross(vertices[t[:, 1]] - p0, vertices[t[:, 2]] - p0)
        for k in range(3):
            for axis in range(3):
                total[:, axis] += np.bincount(t[:, k], n[:, axis], len(vertices))
    length = np.linalg.norm(total, axis=1, keepdims=True)
    return np.divide(total, length, out=np.zeros_like(total), where=length > 0).astype(np.float32)


def owned(centres, box, outer):
    """Triangles a tile owns under --seams centroid: centroid in the half-open box [low, high), closed where the box
    meets the outer bounds, so every triangle has exactly one owner among tiles that partition the bounds."""
    high = box[1]
    top = (centres < high) | ((centres <= high) & (high >= outer[1]))
    return ((centres >= box[0]) & top).all(1)


def clip_piece(
    vertices: np.ndarray,
    triangles: np.ndarray,
    colours: np.ndarray | None,
    box: np.ndarray,
    outer: np.ndarray | None = None,
):
    """A tile's extracted surface clipped to its box as compact arrays (float32 positions, int32 triangles, 8-bit
    colour), or None if nothing is left: vertices inside the box (bounds inclusive, as Open3D's crop), triangles whose
    three corners are kept, unreferenced vertices dropped. With `outer` (the bounds the tiles partition), triangles
    are kept by centroid instead (`owned`): a triangle crossing a tile border belongs to one tile rather than to neither,
    which left a strip about a voxel wide along every border (2026-11-25, the user: tiling lines visible)."""
    if not len(triangles):
        return None
    if outer is not None:
        corners = vertices.astype(np.float64)[triangles]
        kept = triangles[owned(corners.mean(1), box, outer)]
        del corners
    else:
        inside = np.all((vertices >= box[0]) & (vertices <= box[1]), axis=1)
        kept = triangles[inside[triangles].all(1)]
    if not len(kept):
        return None
    used = np.unique(kept)
    index = np.full(len(vertices), -1, np.int64)
    index[used] = np.arange(len(used))
    colour = (
        np.zeros((len(used), 3), np.uint8)
        if colours is None
        else (colours[used].astype(np.float64) * 255).round().astype(np.uint8)
    )
    return vertices[used].astype(np.float32), index[kept].astype(np.int32), colour


def clip_piece_gpu(vertices, triangles, colours, box: np.ndarray, outer: np.ndarray | None = None):
    """clip_piece on torch CUDA tensors (the extracted mesh shared from Open3D without a copy), with the same float64
    comparisons and the same rounding, so the arrays are identical; only the clipped piece crosses to the CPU
    (2026-11-25: the CPU clip and the full copies were 60 s of Barn's tile loop)."""
    import torch

    if not len(triangles):
        return None
    low = torch.as_tensor(box[0], dtype=torch.float64, device=vertices.device)
    high = torch.as_tensor(box[1], dtype=torch.float64, device=vertices.device)
    triangles = triangles.long()
    if outer is not None:
        top = torch.as_tensor(outer[1], dtype=torch.float64, device=vertices.device)
        corners = vertices.double()[triangles]
        centres = corners.mean(1)
        del corners
        kept = triangles[((centres >= low) & ((centres < high) | ((centres <= high) & (high >= top)))).all(1)]
        del centres
    else:
        wide = vertices.double()
        inside = ((wide >= low) & (wide <= high)).all(1)
        del wide
        kept = triangles[inside[triangles].all(1)]
    if not len(kept):
        return None
    used = torch.unique(kept)  # sorted, as np.unique
    index = torch.full((len(vertices),), -1, dtype=torch.int64, device=vertices.device)
    index[used] = torch.arange(len(used), device=vertices.device)
    colour = (
        torch.zeros((len(used), 3), dtype=torch.uint8)
        if colours is None
        else (colours[used].double() * 255).round().to(torch.uint8).cpu()
    )
    return vertices[used].float().cpu().numpy(), index[kept].int().cpu().numpy(), colour.numpy()


def blocks_in_box_gpu(keys, block_size: float, box: np.ndarray):
    """Mask of the block keys (torch CUDA int tensor) whose block meets the box, as the CPU filter computes it."""
    import torch

    corner = keys.double() * block_size
    low = torch.as_tensor(box[0], dtype=torch.float64, device=keys.device)
    high = torch.as_tensor(box[1], dtype=torch.float64, device=keys.device)
    return ((corner + block_size >= low) & (corner <= high)).all(1)


# The float colour of each 8-bit value exactly as the CPU computes it (uint8 -> float32, / 255). Frames are read, kept
# and uploaded as 8 bits and widened on the GPU by looking this up: a quarter of the transfer, and exact, where torch's
# division by a scalar multiplies by the reciprocal and differs in the last bit for 126 of the 256 values (2026-11-25).
COLOUR_LEVELS = np.arange(256, dtype=np.uint8).astype('float32') / 255.0


def frame_cells(
    depth: np.ndarray, K: np.ndarray, rotation: np.ndarray, center: np.ndarray, origin: np.ndarray, cell: float
) -> np.ndarray:
    """The distinct cells (integer x, y, z of a grid of `cell` from `origin`) holding any of one frame's depth points;
    every valid pixel counts, so no surface the frame can fuse is missed."""
    v, u = np.nonzero(depth > 0)
    if not len(u):
        return np.zeros((0, 3), np.int32)
    z = depth[v, u].astype('float64')
    camera = np.column_stack(((u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z))
    world = camera @ rotation.T + center
    ijk = np.floor((world - origin) / cell).astype(np.int64) + (1 << 20)  # packed into one key: unique by rows is slow
    keys = np.unique((ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2])
    mask = (1 << 21) - 1
    return (np.stack([keys >> 42, (keys >> 21) & mask, keys & mask], 1) - (1 << 20)).astype(np.int32)


def camera_bounds(centres: np.ndarray, scale: float) -> np.ndarray:
    """A cube around the camera centres' mean, half-size `scale` x the farthest camera's distance from it.

    The region of interest of a walk-around capture, from the cameras alone: 3D Gaussian Splatting's scene radius
    (Kerbl et al., SIGGRAPH 2023, `getNerfppNorm`: 1.1 x the largest camera distance from their mean, which 2DGS and
    PGSR also mesh in). On the four Tanks and Temples development scenes the benchmark's crop volume lies inside the cube at
    scale 1.1 (its farthest face is 0.51-1.01 x the camera radius), so meshing needs no benchmark data (2026-11-15).
    """
    middle = centres.mean(0)
    half = scale * float(np.linalg.norm(centres - middle, axis=1).max())
    return np.stack([middle - half, middle + half])


def surface_footprints(frames, cell: float, stride: int = 8, noise: bool = False, scatter: bool = False) -> tuple:
    """The finest pixel footprint any frame gives each surface cell.

    frames yields (depth, K, rotation, center) with rotation camera-to-world. Every stride-th pixel is placed in the
    world and binned into cubic cells of side `cell`; a cell keeps the smallest footprint (depth / focal length, the
    size of one pixel on the surface) among the frames that see it. Returns the cell centres and those footprints.
    The finest detail a surface can be reconstructed at is set by its best photo, not its average one: a median
    over all pixels is mostly background and distant views and came out the same on every Tanks and Temples scene
    (2026-11-15), while the closest views of the Ignatius statue sample it 3x finer.

    With `noise`, a cell's voxel (NYQUIST x its value) is also at least the size whose default 4-voxel truncation band
    holds +-BAND_SIGMAS x its single-view scatter along the viewing rays (`ray_spread`). Views that disagree by more
    than the band put opposite signs into the same voxels and the zero crossing breaks into holes (2026-11-19: Barn's
    glancing roof with late multi-view depth, 29.8% of its laser points over a hole at ~3 mm voxels; recall 43 against
    56 at one coarse voxel, while fine voxels keep the walls 5.5 points more precise). Coarsening the voxel there,
    rather than widening the band at the fine voxel (`--band-scatter`), keeps memory down: Barn with the wide band
    exceeded 46 GB. Cells with fewer than 8 points or one frame keep their footprint. (Until 2026-11-19 evening this
    used the fused spread across the plane over sqrt(frames), which read about 6 mm on that roof and changed nothing.)

    With `scatter`, a third array holds each cell's single-view scatter along the viewing rays (`ray_spread`): how far
    one view's depth strays from the cell's plane, measured as the fusion measures it, along that view's ray (0 where
    unmeasured). It sets --band-scatter's band.
    """
    keys, sizes, points, owners, centres = [], [], [], [], []
    for index, (depth, K, rotation, center) in enumerate(frames):
        if depth is None:
            continue
        v, u = np.nonzero(depth[::stride, ::stride] > 0)
        if not len(u):
            continue
        z = depth[::stride, ::stride][v, u].astype('float64')
        u, v = u * stride, v * stride
        world = np.column_stack(((u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z)) @ rotation.T + center
        keys.append(np.floor(world / cell).astype(np.int64))
        sizes.append(z / np.sqrt(K[0, 0] * K[1, 1]))
        if noise or scatter:
            points.append(world)
            owners.append(np.full(len(z), len(centres), np.int64))
            centres.append(center)
    if not keys:
        raise ValueError('No valid depth to measure the pixel footprint')
    unique, inverse = np.unique(np.concatenate(keys), axis=0, return_inverse=True)
    inverse = inverse.ravel()
    best = np.full(len(unique), np.inf)
    np.minimum.at(best, inverse, np.concatenate(sizes))
    if noise or scatter:
        owner = np.concatenate(owners)
        spread = ray_spread(np.concatenate(points), np.asarray(centres)[owner], owner, inverse, len(unique))
    if noise:
        best = np.maximum(best, BAND_SIGMAS * spread / 4 / NYQUIST)
    if scatter:
        return (unique + 0.5) * cell, best, spread
    return (unique + 0.5) * cell, best


def ray_spread(
    points: np.ndarray, cameras: np.ndarray, owners: np.ndarray, cells: np.ndarray, count: int
) -> np.ndarray:
    """Per cell: the robust spread (1.4826 x median absolute value) of its points' offsets from the cell's best-fit
    plane, measured along each point's own viewing ray (perpendicular offset / |cos| of the ray to the plane normal),
    as a TSDF measures distance. A view meeting the surface at a glancing angle misses it by far more along its ray
    than across the plane (2026-11-19, Barn's roof: about 6 mm across the plane, 20-45 mm along glancing rays against
    the laser), so a band sized from the plane spread stays too narrow there. 0 where the cell has fewer than 8 points
    or one frame."""
    n = np.bincount(cells, minlength=count).astype(np.float64)
    mean = np.stack([np.bincount(cells, points[:, k], count) for k in range(3)], 1) / np.maximum(n, 1)[:, None]
    offsets = points - mean[cells]
    cov = np.zeros((count, 3, 3))
    for i in range(3):
        for j in range(i, 3):
            cov[:, i, j] = cov[:, j, i] = np.bincount(cells, offsets[:, i] * offsets[:, j], count)
    normal = np.linalg.eigh(cov)[1][:, :, 0]
    ray = points - cameras
    ray /= np.maximum(np.linalg.norm(ray, axis=1, keepdims=True), 1e-12)
    cosine = np.abs((ray * normal[cells]).sum(1))
    along = np.abs((offsets * normal[cells]).sum(1)) / np.maximum(cosine, 1e-3)
    order = np.lexsort((along, cells))
    sorted_cells, sorted_along = cells[order], along[order]
    first = np.searchsorted(sorted_cells, np.arange(count))
    middle = first + (n.astype(np.int64) - 1) // 2
    median = np.where(n > 0, sorted_along[np.clip(middle, 0, len(sorted_along) - 1)], 0.0)
    frames = np.bincount(np.unique(np.column_stack((cells, owners)), axis=0)[:, 0], minlength=count)
    return np.where((n >= 8) & (frames >= 2), 1.4826 * median, 0.0)


def band_growth(truncation: float, voxel: float) -> float:
    """How many more blocks a band of `truncation` touches than the default 4-voxel band: a surface's band spans
    2 x truncation plus up to one block along its normal."""
    block = voxel * BLOCK_RESOLUTION
    return (2 * truncation + block) / (8 * voxel + block)


def tile_voxels(
    centres: np.ndarray, footprints: np.ndarray, bounds: np.ndarray | None, splits: int, scale: float, fallback: float
) -> list[float]:
    """Per tile of `tile_boxes(bounds, splits)` (one tile, the whole box, without bounds), `scale` x the median best-view
    footprint of the surface cells inside it, or `fallback` for a tile without surface."""
    if bounds is None or splits <= 1:
        inside = (
            np.ones(len(centres), bool) if bounds is None else np.all((centres >= bounds[0]) & (centres < bounds[1]), 1)
        )
        return [scale * float(np.median(footprints[inside])) if inside.any() else fallback]
    cell = (np.asarray(centres) - bounds[0]) / (bounds[1] - bounds[0]) * splits
    inside = np.all((cell >= 0) & (cell < splits), 1)
    index = cell[inside].astype(np.int64) @ np.array(
        [splits * splits, splits, 1]
    )  # tile_boxes order: x, then y, then z
    values = footprints[inside]
    order = np.argsort(index, kind='stable')
    index, values = index[order], values[order]
    result = [fallback] * splits**3
    groups, first = np.unique(index, return_index=True)
    for group, chunk in zip(groups, np.split(values, first[1:])):
        result[int(group)] = scale * float(np.median(chunk))
    return result


def tile_boxes(bounds: np.ndarray, splits: int) -> list[np.ndarray]:
    """`splits` cuts per axis over a world-frame box."""
    edges = [np.linspace(bounds[0][axis], bounds[1][axis], splits + 1) for axis in range(3)]
    boxes = []
    for i in range(splits):
        for j in range(splits):
            for k in range(splits):
                boxes.append(
                    np.array(
                        [[edges[0][i], edges[1][j], edges[2][k]], [edges[0][i + 1], edges[1][j + 1], edges[2][k + 1]]]
                    )
                )
    return boxes


def estimate_block_keys(frames, load_depth, intrinsics, poses, voxel, truncation, bounds=None) -> np.ndarray:
    """Every block key the frames' truncation bands touch (frame_blocks' packing), estimated from samples."""

    def keys(frame_id):
        depth = load_depth(frame_id)
        if depth is None:
            return np.zeros(0, np.int64)
        rotation, center = poses[frame_id]
        return frame_blocks(
            depth,
            depth > 0,
            intrinsics[frame_id],
            rotation,
            center,
            voxel * BLOCK_RESOLUTION,
            truncation,
            bounds=bounds,
        )

    blocks = np.zeros(0, np.int64)
    with ThreadPoolExecutor(8) as pool:
        for frame_keys in pool.map(keys, frames):
            blocks = np.union1d(blocks, frame_keys)
    return blocks


def block_corners(keys: np.ndarray, block_size: float) -> np.ndarray:
    """World-frame minimum corner of each packed block key (the inverse of frame_blocks' packing)."""
    mask = (1 << 21) - 1
    index = np.column_stack((keys >> 42, (keys >> 21) & mask, keys & mask)) - (1 << 20)
    return index * block_size


def tile_block_counts(corners: np.ndarray, boxes: list[np.ndarray], block_size: float) -> np.ndarray:
    """Blocks overlapping each tile, the same overlap test the integration uses to keep a block in a tile."""
    return np.array(
        [int(np.count_nonzero(np.all((corners + block_size >= box[0]) & (corners <= box[1]), axis=1))) for box in boxes]
    )


def octants(box: np.ndarray) -> list[np.ndarray]:
    """The eight equal octants of an axis-aligned box ([low, high])."""
    middle = (box[0] + box[1]) / 2
    result = []
    for octant in range(8):
        pick = np.array([(octant >> axis) & 1 for axis in range(3)], bool)
        result.append(np.stack([np.where(pick, middle, box[0]), np.where(pick, box[1], middle)]))
    return result


def adaptive_tiles(
    bounds: np.ndarray,
    corners: np.ndarray,
    block_size: float,
    cells: tuple[np.ndarray, np.ndarray],
    scale: float,
    fallback: float,
    max_blocks: int,
    floor: int = 100000,
) -> tuple[list[np.ndarray], list[float], list[int], list[float]]:
    """Octree tiles for a grid whose voxel follows the surface's own resolution.

    Start from the whole box; a tile's voxel is `scale` x the median best-view footprint of its surface cells
    (`fallback` without any), its capacity HASH_HEADROOM times its blocks (counted at `block_size`, the sizing grid) scaled by
    (sizing voxel / tile voxel)^2. A tile over `max_blocks` splits into its eight octants, so finely sampled
    regions get small tiles and background stays in a few large coarse ones. With a third cell array (single-view
    scatter, `surface_footprints(scatter=True)`), a tile's truncation band is the wider of 4 voxels and BAND_SIGMAS x
    the median scatter of its cells, and its capacity grows with the band (`band_growth`). Returns boxes, voxels,
    capacities and truncation bands.
    """
    base_voxel = block_size / BLOCK_RESOLUTION
    centres, footprints = cells[:2]
    spread = cells[2] if len(cells) > 2 else np.zeros(len(centres))
    boxes, voxels, capacity, bands = [], [], [], []
    stack = [(bounds, corners, centres, footprints, spread, 0)]
    while stack:
        box, tile_corners, tile_centres, tile_footprints, tile_spread, depth = stack.pop()
        voxel = scale * float(np.median(tile_footprints)) if len(tile_footprints) else fallback
        band = max(4 * voxel, BAND_SIGMAS * float(np.median(tile_spread))) if len(tile_spread) else 4 * voxel
        need = max(
            floor,
            int(np.ceil(HASH_HEADROOM * len(tile_corners) * (base_voxel / voxel) ** 2 * band_growth(band, voxel))),
        )
        # depth cap 16, was 8 (2026-11-30): Courthouse with reference cameras kept a tile of 20.3 GiB at depth 8 and
        # stopped. A tile at the cap and over max_blocks always failed the budget check below, so a deeper cap changes no
        # run that finished before; it only lets dense regions of very large scenes split further.
        if need <= max_blocks or depth >= 16:
            boxes.append(box)
            voxels.append(voxel)
            capacity.append(need)
            bands.append(band)
            continue
        for low, high in octants(box):
            touch = np.all((tile_corners + block_size >= low) & (tile_corners <= high), 1)
            inside = np.all((tile_centres >= low) & (tile_centres < high), 1)
            stack.append(
                (
                    np.stack([low, high]),
                    tile_corners[touch],
                    tile_centres[inside],
                    tile_footprints[inside],
                    tile_spread[inside],
                    depth + 1,
                )
            )
    return boxes, voxels, capacity, bands


def vertex_density(vertices: np.ndarray, densities: list) -> np.ndarray:
    """Each vertex's tile's original (full-resolution) faces per unit area, from the tile boxes holding it.

    A vertex on a shared tile face takes the first box listed; neighbouring tiles' densities differ by their voxel."""
    result = np.full(len(vertices), np.nan, np.float32)
    for box, density in densities:
        if box is None:
            result[:] = density
            continue
        inside = np.isnan(result) & np.all((vertices >= box[0] - 1e-9) & (vertices <= box[1] + 1e-9), axis=1)
        result[inside] = density
    if np.isnan(result).any():  # outside every box (rounding at the cut): the median tile's
        result[np.isnan(result)] = np.nanmedian(result) if np.isfinite(result).any() else 1.0
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sequence', type=Path)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--trajectory', type=Path, required=True)
    parser.add_argument('--depth-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--voxel', type=float, default=0.02)
    parser.add_argument(
        '--simplify',
        action='store_true',
        help='Merge each tile\'s piece as it is extracted (recon.surface.simplify step 3, footprint bound, borders '
        'fixed) on CPU workers while the GPU fuses the next tile, so the full-resolution mesh is never built; '
        'writes OUTPUT.density.npy, each vertex\'s tile\'s original faces per unit area, for cleanup',
    )
    parser.add_argument(
        '--adaptive-voxel',
        action='store_true',
        help='Voxel from each region\'s own resolution, overriding --voxel: half the median, over the surface '
        'cells of each tile (or of the whole box), of the finest pixel footprint (depth / focal length) any '
        'frame gives that cell - two grid samples per best-view pixel (sampling theorem), so near, closely '
        'photographed surface gets a fine grid and background a coarse one. No setting to tune',
    )
    parser.add_argument(
        '--voxel-noise',
        action='store_true',
        help='With --adaptive-voxel, each region\'s voxel no finer than the size whose 4-voxel band holds +-2 sigma '
        'of its single-view depth scatter along the viewing rays, as well as half its pixel footprint (off; '
        'under test 2026-11-19)',
    )
    parser.add_argument(
        '--band-scatter',
        action='store_true',
        help='With --adaptive-voxel, widen each tile\'s truncation band to cover its single-view depth scatter '
        '(2 x the median spread of its cells\' points about their local plane), never below 4 voxels: views '
        'that disagree by more than the band break the surface into holes (Barn\'s glancing roof, '
        '2026-11-19). Off; under test',
    )
    parser.add_argument(
        '--sdf-trunc',
        type=float,
        help='Truncation band in map units (default 4 voxels: a fixed 0.12 was 6 voxels at the default voxel '
        'but 30 at a fine one, and 4 won on dev, MobileBrick validation and DTU, 2026-11-02)',
    )
    # centroid since 2026-11-26: every Tanks and Temples dev scene, both protocols, within 0.07 F of inside, and the
    # border strips (the user's tiling lines) gone by eye (docs/LOG.md).
    parser.add_argument(
        '--seams',
        choices=('inside', 'centroid'),
        default='centroid',
        help='Which triangles a tile keeps: all three corners inside its box (a triangle crossing a border '
        'is kept by neither tile) or its centroid in the box (kept by exactly one)',
    )
    parser.add_argument(
        '--tiles',
        type=int,
        default=0,
        help='With --bounds, mesh in this many cuts per axis and merge, so GPU memory is per tile '
        'and the voxel is no longer memory-bound; 0 picks the fewest cuts that fit',
    )
    parser.add_argument(
        '--bounds-cloud',
        type=Path,
        help='Integrate only inside the box of this point cloud (its 1st-99th percentiles, widened by '
        '15%% of the extent each side), e.g. the object landmarks: the fine object mesh\'s box',
    )
    parser.add_argument(
        '--bounds',
        type=float,
        nargs=6,
        metavar=('X0', 'Y0', 'Z0', 'X1', 'Y1', 'Z1'),
        help='Integrate only inside this world-frame box. A large capture spends its whole voxel '
        'budget on the full scene; bounding it to the region of interest buys a much finer '
        'voxel from the same memory (the grid is sparse, so memory grows as 1 / voxel^2)',
    )
    parser.add_argument(
        '--bounds-cameras',
        type=float,
        metavar='SCALE',
        help='Integrate only inside a cube around the camera centres, half-size SCALE x the farthest '
        "camera's distance from their mean (1.1 is 3DGS's scene radius): a walk-around capture's region "
        'of interest from its own cameras',
    )
    parser.add_argument(
        '--block-count', type=int, default=0, help='Voxel-block capacity; 0 sizes it from the depth maps'
    )
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--discontinuity-tau', type=float, default=0.03)
    parser.add_argument(
        '--max-grazing',
        type=float,
        default=0.0,
        help='Instead of --discontinuity-tau, drop pixels whose surface is seen at more than this many degrees '
        'from its normal: a relative depth step per pixel above tan(angle) / focal length (PGSR\'s depth '
        'filter: 80; 0 = off). Follows each frame\'s focal length, where the fixed tau does not',
    )
    parser.add_argument('--min-depth', type=float, default=0.5)
    parser.add_argument('--max-depth', type=float, default=30.0)
    parser.add_argument('--max-frames', type=int)
    parser.add_argument(
        '--min-views',
        type=float,
        default=3.0,
        help='Keep surface only where at least this many frames observed it; '
        'surface seen by one or two frames is mostly floaters and '
        'ray-aligned shards at the edge of the capture',
    )
    parser.add_argument(
        '--extra',
        type=Path,
        action='append',
        default=[],
        help='Extra frame set (repeatable): DIR/trajectory.csv, DIR/sparse_txt, DIR/depth, DIR/frames, '
        'fused after the real frames, numbered (k + 1) * 10^7 + i',
    )
    args = parser.parse_args()
    clock, seconds, extract_s = time.perf_counter(), {}, 0.0
    profile, pairs, lap_clock = ({} if os.environ.get('TSDF_PROFILE') else None), 0, [time.perf_counter()]

    def lap(name: str) -> None:
        # TSDF_PROFILE=1: where the per-tile frame loop spends its time (synchronising the GPU, so a little slower)
        if profile is None:
            return
        o3d.core.cuda.synchronize()
        now = time.perf_counter()
        profile[name] = profile.get(name, 0.0) + now - lap_clock[0]
        lap_clock[0] = now

    def step(name: str) -> None:
        nonlocal clock
        now = time.perf_counter()
        seconds[name] = round(now - clock, 1)
        clock = now

    default_trunc = args.sdf_trunc is None
    if default_trunc:
        args.sdf_trunc = 4 * args.voxel
    if (
        args.voxel <= 0
        or args.sdf_trunc <= 0
        or args.block_count < 0
        or args.discontinuity_tau <= 0
        or args.min_depth <= 0
        or args.max_depth <= args.min_depth
    ):
        parser.error('Invalid voxel, depth, or discontinuity settings')
    if args.band_scatter and not args.adaptive_voxel:
        parser.error('--band-scatter needs --adaptive-voxel')
    if args.device == 'cuda' and not o3d.core.cuda.is_available():
        parser.error('Open3D CUDA is unavailable; use --device cpu')
    poses = load_poses(args.trajectory)
    intrinsics = frame_intrinsics(args.model)
    sources = {}  # frame id -> (depth dir, image dir, file frame number)
    for k, extra in enumerate(args.extra):
        offset = (k + 1) * EXTRA_OFFSET
        extra_k = frame_intrinsics(extra / 'sparse_txt')
        for frame_id, pose in load_poses(extra / 'trajectory.csv').items():
            poses[offset + frame_id] = pose
            intrinsics[offset + frame_id] = extra_k[frame_id]
            sources[offset + frame_id] = (extra / 'depth', extra / 'frames', frame_id)
    device = o3d.core.Device('CUDA:0' if args.device == 'cuda' else 'CPU:0')
    truncation_voxels = args.sdf_trunc / args.voxel

    def load_depth(frame_id):
        """Validated depth with rejected pixels zeroed, or None if the frame has none."""
        depth_dir, _, number = sources.get(frame_id, (args.depth_dir, None, frame_id))
        depth_path = depth_dir / f'{number:08d}_grounded.npy'
        if not depth_path.is_file():
            return None  # depth stage rejected this frame
        depth = np.load(depth_path, allow_pickle=False).astype('float32')
        tau = args.discontinuity_tau
        if args.max_grazing:
            K = intrinsics[frame_id]
            tau = np.tan(np.deg2rad(args.max_grazing)) / np.sqrt(K[0, 0] * K[1, 1])
        valid = depth_validity(depth, args.min_depth, args.max_depth, tau)
        return np.where(valid, depth, 0).astype('float32')

    def load(frame_id):
        metric = load_depth(frame_id)
        if metric is None:
            return None
        _, image_dir, number = sources.get(frame_id, (None, args.sequence / 'frames', frame_id))
        image = cv2.imread(str(image_dir / f'{number:08d}.png'), cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != metric.shape:
            raise ValueError(f'Frame/depth mismatch {frame_id}')
        color = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # 8-bit; widened to float only where it is used
        return metric, color, int(np.count_nonzero(metric))

    frame_ids = sorted(f for f in poses if f not in sources)[: args.max_frames] + sorted(sources)
    bounds = np.array(args.bounds, dtype=np.float64).reshape(2, 3) if args.bounds else None
    if args.bounds_cloud is not None:
        cloud = np.asarray(o3d.io.read_point_cloud(str(args.bounds_cloud)).points)
        if not len(cloud):
            parser.error(f'No points in {args.bounds_cloud}')
        low, high = np.percentile(cloud, 1, 0), np.percentile(cloud, 99, 0)
        bounds = np.stack([low - 0.15 * (high - low), high + 0.15 * (high - low)])
    if args.bounds_cameras is not None:
        bounds = camera_bounds(np.array([poses[f][1] for f in frame_ids if f not in sources]), args.bounds_cameras)
    if bounds is not None:
        bounds = np.stack([bounds.min(0), bounds.max(0)])
    cells = None
    if args.adaptive_voxel:
        with spinner('Measuring best-view pixel footprints'):
            real = [f for f in frame_ids if f not in sources]
            first = pixel_size = None
            for f in real:
                first = load_depth(f)
                if first is not None:
                    pixel_size = np.median(first[first > 0]) / np.sqrt(intrinsics[f][0, 0] * intrinsics[f][1, 1])
                    break
            if pixel_size is None:
                parser.error('No valid depth to measure the pixel footprint')
            # cells of 16 typical pixels: fine enough to separate near from far surface, coarse enough to hold
            # observations from several frames
            cells = surface_footprints(
                ((load_depth(f), intrinsics[f], *poses[f]) for f in real),
                16 * pixel_size,
                noise=args.voxel_noise,
                scatter=args.band_scatter,
            )
            if bounds is not None:
                inside = np.all((cells[0] >= bounds[0]) & (cells[0] < bounds[1]), 1)
                cells = tuple(x[inside] for x in cells)
        args.voxel = tile_voxels(*cells[:2], None, 1, NYQUIST, args.voxel)[0]
        if default_trunc:
            args.sdf_trunc = 4 * args.voxel
        truncation_voxels = args.sdf_trunc / args.voxel
    block_count = args.block_count
    block_size = args.voxel * BLOCK_RESOLUTION
    keys = None
    if not block_count:
        # Open3D's CUDA hash map silently drops inserts and corrupts the volume
        # well before it is full (see HASH_HEADROOM), so keep load under ~17%.
        # The old fixed 100000 stays the floor; small voxels need far more.
        with spinner('Sizing the TSDF volume'):
            keys = estimate_block_keys(frame_ids, load_depth, intrinsics, poses, args.voxel, args.sdf_trunc, bounds)
        block_count = max(100000, HASH_HEADROOM * len(keys))
    budget = None
    if args.device == 'cuda':
        import torch

        free, _ = torch.cuda.mem_get_info()
        budget = 0.8 * free
        # A tile also needs room beyond its blocks: integrating a frame and extracting the tile's mesh allocate
        # their own buffers, and an out-of-memory there surfaces as the same illegal memory access. Tanks and
        # Temples tiles finished at up to 10.2 GiB and failed at 13.3-17.0 GiB of blocks, with 22 GiB free.
        tile_budget = 0.4 * free
        if block_count * BYTES_PER_BLOCK > budget and args.tiles == 1:
            parser.error(
                f'TSDF needs about {block_count * BYTES_PER_BLOCK / 2**30:.1f} GiB but '
                f'{free / 2**30:.1f} GiB GPU memory is free; use a larger --voxel or allow tiling'
            )
    # Tiling: memory grows with the surface area in the grid, so cutting the box into t^3 tiles cuts the
    # requirement by about t^2 and the voxel stops being memory-bound. Only the tile changes; every frame
    # that can reach it is still integrated, so a tile's surface is the same as the untiled one.
    splits = args.tiles
    if not splits and budget is not None:
        splits = (
            1
            if block_count * BYTES_PER_BLOCK <= budget
            else int(np.ceil(np.sqrt(block_count * BYTES_PER_BLOCK / tile_budget)))
        )
    splits = max(1, splits)
    if splits > 1 and bounds is None:
        # Tiling needs a box to cut, so take the one the depth maps occupy; the grid is sized from the
        # depth anyway, and this keeps tiling available on a plain large scene with no region of interest.
        with spinner('Bounding the depth for tiling'):
            extent = [
                frame_extent(depth, intrinsics[f], *poses[f])
                for f, depth in ((f, load_depth(f)) for f in frame_ids)
                if depth is not None
            ]
            extent = [box for box in extent if box is not None]
        if extent:
            bounds = np.stack([np.min([b[0] for b in extent], 0), np.max([b[1] for b in extent], 0)])
        else:
            splits = 1
    adaptive = cells is not None and not args.tiles and budget is not None and bounds is not None and keys is not None
    if adaptive:
        boxes, voxels, tile_capacity, bands = adaptive_tiles(
            bounds,
            block_corners(keys, block_size),
            block_size,
            cells,
            NYQUIST,
            args.voxel,
            int(tile_budget // BYTES_PER_BLOCK),
        )
        if len(boxes) == 1:
            boxes = [bounds]
        print(
            f'TSDF in {len(boxes)} octree tiles, voxel {min(voxels):.5f}-{max(voxels):.5f}, '
            + (
                f'band {min(b / v for b, v in zip(bands, voxels)):.1f}-{max(b / v for b, v in zip(bands, voxels)):.1f} voxels, '
                if args.band_scatter
                else ''
            )
            + f'up to {max(tile_capacity) * BYTES_PER_BLOCK / 2**30:.1f} GiB each'
        )
        if max(tile_capacity) * BYTES_PER_BLOCK > tile_budget:
            parser.error(
                f'The busiest tile needs {max(tile_capacity) * BYTES_PER_BLOCK / 2**30:.1f} GiB; free GPU memory and retry'
            )
    else:
        boxes = tile_boxes(bounds, splits) if (bounds is not None and splits > 1) else [bounds]
        # Each tile is sized from the blocks that actually fall in it. Surface is not spread evenly over the box, so
        # an equal share (block_count / splits^2) overflowed the dense tiles, and Open3D's CUDA hash map corrupts
        # memory rather than failing when it does (Tanks and Temples Ignatius at tau/2: illegal memory access).
        # With an automatic split, cut finer until the busiest tile fits.
        tile_capacity = [block_count]
        if len(boxes) > 1:
            if keys is None:
                tile_capacity = [max(100000, int(np.ceil(block_count / splits**2)))] * len(boxes)
            else:
                corners = block_corners(keys, block_size)
                while True:
                    tile_capacity = [
                        max(100000, HASH_HEADROOM * n) for n in tile_block_counts(corners, boxes, block_size)
                    ]
                    if cells is not None:  # surface area in blocks grows as 1 / voxel^2
                        voxels = tile_voxels(*cells[:2], bounds, splits, NYQUIST, args.voxel)
                        tile_capacity = [
                            max(100000, int(np.ceil(c * (args.voxel / v) ** 2))) for c, v in zip(tile_capacity, voxels)
                        ]
                    if args.tiles or budget is None or max(tile_capacity) * BYTES_PER_BLOCK <= tile_budget:
                        break
                    if max(tile_capacity) <= 100000:
                        # Every tile is already at the 100000-block floor, so cutting finer cannot shrink it: the GPU has too
                        # little free memory (2026-11-09: another process held some, and this loop spun for two days).
                        parser.error(
                            f'Each tile needs at least {100000 * BYTES_PER_BLOCK / 2**30:.1f} GiB but only '
                            f'{tile_budget / 2**30:.1f} GiB is available per tile; free GPU memory and retry'
                        )
                    splits += 1
                    boxes = tile_boxes(bounds, splits)
            print(
                f'TSDF in {len(boxes)} tiles ({splits} per axis), '
                f'up to {max(tile_capacity) * BYTES_PER_BLOCK / 2**30:.1f} GiB each'
            )
            if budget is not None and max(tile_capacity) * BYTES_PER_BLOCK > tile_budget:
                parser.error(
                    f'The busiest tile needs {max(tile_capacity) * BYTES_PER_BLOCK / 2**30:.1f} GiB; use more --tiles'
                )
    if not adaptive:
        voxels = (
            tile_voxels(*cells[:2], bounds, splits, NYQUIST, args.voxel)
            if cells is not None and len(boxes) > 1
            else [args.voxel] * len(boxes)
        )
        bands = [None] * len(boxes)
    cache: dict[int, tuple] = {}
    extents: dict[int, np.ndarray] = {}
    # Each frame's surface as the coarse cells its depth points fall in (2026-11-24). A frame's whole-depth box meets
    # nearly every tile of a walk-around, so each tile re-uploaded and re-blocked about four times the frames that
    # touch it (Barn: 25,723 integrating pairs, 390 s of 431 spent on the rest). A tile now visits a frame only if one
    # of its points lies within the tile's box widened by the truncation band and a block diagonal: a frame skipped
    # this way would have had no block inside the tile, so the fused volume is unchanged.
    occupancy: dict[int, np.ndarray] = {}
    occupancy_origin = bounds[0] if bounds is not None else None
    occupancy_cell = float(np.max(bounds[1] - bounds[0])) / 256 if bounds is not None else None
    occupied = [None, None, 0]  # every frame's cells concatenated, with their frame ids
    cache_peak = [0]  # the largest grid allocated since the GPU cache was last emptied
    gpu_frames: dict = {}  # frame id -> (depth, colour) images on the GPU, least recently used first
    # how many uploaded frames to keep: TSDF_GPU_FRAMES, else as many as fit in 5% of the GPU memory free now (set on the
    # first upload, from that frame's size), so the cache follows the card and the capture
    gpu_frame_limit = int(os.environ['TSDF_GPU_FRAMES']) if os.environ.get('TSDF_GPU_FRAMES') else None
    gpu_free_at_start = None
    gpu = None  # torch, when the volume is on the GPU and torch can share its memory
    try:
        import torch

        if torch.cuda.is_available():
            gpu_free_at_start = torch.cuda.mem_get_info()[0]
            if args.device == 'cuda' and not os.environ.get('TSDF_CPU_HELPERS'):
                from torch.utils import dlpack

                gpu = torch
                colour_levels = torch.from_numpy(COLOUR_LEVELS).cuda()
    except ImportError:
        pass

    def shared(tensor):
        """An Open3D CUDA tensor as a torch tensor on the same memory."""
        return dlpack.from_dlpack(tensor.to_dlpack())

    def colour_image(rgb):
        """Float colour image on the volume's device from an 8-bit one (numpy, or a torch tensor already uploaded)."""
        if gpu is None:
            return o3d.t.geometry.Image(o3d.core.Tensor(COLOUR_LEVELS[rgb], device=device))
        return o3d.t.geometry.Image(
            o3d.core.Tensor.from_dlpack(dlpack.to_dlpack(colour_levels[rgb.long()].contiguous()))
        )

    retried: set[int] = set()  # indices of tiles queued again after a failure with the cache full

    def frame(frame_id):
        """Depth, colour and world extent, loaded once and kept for every tile."""
        if frame_id not in cache:
            loaded = load(frame_id)
            cache[frame_id] = loaded
            if loaded is not None:
                rotation, center = poses[frame_id]
                extents[frame_id] = frame_extent(loaded[0], intrinsics[frame_id], rotation, center)
                if occupancy_cell is not None:
                    occupancy[frame_id] = frame_cells(
                        loaded[0], intrinsics[frame_id], rotation, center, occupancy_origin, occupancy_cell
                    )
        return cache[frame_id]

    counts = []
    skipped = 0
    blocks_used = 0
    meshes = []
    densities = []  # (box, original faces per unit area) of each simplified piece
    reader = ThreadPoolExecutor(4)
    if args.simplify:
        from recon.surface.simplify import simplify_tile, worker_pool

        merger, workers = worker_pool()

        def settle(limit):
            # pieces wait in the pool's queue as copies: keep at most `limit` pending
            pending = [i for i, m in enumerate(meshes) if not isinstance(m, tuple)]
            for i in pending[: max(0, len(pending) - limit)]:
                vertices, faces, colours, density = meshes[i].result()
                meshes[i] = (vertices, faces, colours)
                densities[i] = (densities[i], density)

    sizing = block_corners(keys, block_size) if keys is not None else None  # the loop reuses the name keys
    sizing_voxel = block_size / BLOCK_RESOLUTION
    boxes, voxels, tile_capacity, bands = list(boxes), list(voxels), list(tile_capacity), list(bands)
    if len(tile_capacity) < len(boxes):
        tile_capacity = [block_count] * len(boxes)
    # --seams centroid: the tiles partition the box their union spans; octants that replace a tile partition it too.
    seam_bounds = (
        np.array([np.min([b[0] for b in boxes], 0), np.max([b[1] for b in boxes], 0)])
        if args.seams == 'centroid' and len(boxes) > 1
        else None
    )
    for tile_index, box in enumerate(boxes):
        # boxes grows while it is walked: a tile that runs out of GPU memory is replaced by its eight octants, so the
        # split follows what the GPU actually holds rather than an estimate of integration and extraction buffers
        # (2026-11-15, Barn on reference poses: out of memory inside a tile the estimate said fits).
        try:
            voxel = voxels[tile_index]
            trunc = 4 * voxel if (cells is not None and default_trunc) else args.sdf_trunc
            if args.band_scatter and bands[tile_index] is not None:
                trunc = bands[tile_index]
            truncation_voxels = trunc / voxel
            capacity = tile_capacity[tile_index] if len(boxes) > 1 else block_count
            # Open3D's cached allocator reuses a freed grid for any request no larger, so the cache is emptied only
            # when this tile needs a bigger grid than any since the last release (2026-11-24: releasing after every
            # tile cost 45 s of Barn's 386; never releasing failed at tile 337 of 400).
            if capacity > cache_peak[0]:
                o3d.core.cuda.release_cache()
                cache_peak[0] = capacity
            volume = o3d.t.geometry.VoxelBlockGrid(
                ['tsdf', 'weight', 'color'],
                [o3d.core.Dtype.Float32] * 3,
                [[1], [1], [3]],
                voxel_size=voxel,
                block_resolution=BLOCK_RESOLUTION,
                block_count=capacity,
                device=device,
            )
            lap('tile_alloc')
            if len(boxes) > 1:  # only the frames whose surface can touch this tile
                reach = [
                    f
                    for f in frame_ids
                    if frame(f) is not None
                    and extents.get(f) is not None
                    and np.all(extents[f][1] + trunc >= box[0])
                    and np.all(extents[f][0] - trunc <= box[1])
                ]
                if occupancy_cell is not None and not os.environ.get('TSDF_NO_OCCUPANCY'):
                    margin = trunc + np.sqrt(3) * voxel * BLOCK_RESOLUTION + occupancy_cell
                    low = np.floor((box[0] - margin - occupancy_origin) / occupancy_cell)
                    high = np.floor((box[1] + margin - occupancy_origin) / occupancy_cell)
                    # each frame's cells as a 64^3 bitmap (4 x 4 x 4 cells per bit, outside the box clamped to its
                    # border, so still conservative): one slice per tile instead of scanning every cell (2026-11-24)
                    if occupied[0] is None or occupied[2] != len(occupancy):
                        ids = sorted(occupancy)
                        bitmap = np.zeros((len(ids), 64, 64, 64), bool)
                        for row, f in enumerate(ids):
                            c = np.clip(occupancy[f] // 4, 0, 63)
                            bitmap[row, c[:, 0], c[:, 1], c[:, 2]] = True
                        occupied[:] = [np.array(ids), bitmap, len(occupancy)]
                    lo = np.clip(low.astype(np.int64) // 4, 0, 63)
                    hi = np.clip(high.astype(np.int64) // 4, 0, 63)
                    near = occupied[1][:, lo[0] : hi[0] + 1, lo[1] : hi[1] + 1, lo[2] : hi[2] + 1].any(axis=(1, 2, 3))
                    hit = set(occupied[0][near].tolist())
                    reach = [f for f in reach if f in hit]
            else:
                reach = frame_ids
            lap('tile_reach')
            integrated = False
            label = f'TSDF fusion ({tile_index + 1}/{len(boxes)})' if len(boxes) > 1 else 'TSDF fusion'
            if not reach:
                continue
            # CPU loading overlaps GPU integration; frames still integrate in order.
            prefetch = 8
            loads = [reader.submit(frame, frame_id) for frame_id in reach[:prefetch]]
            for index, frame_id in enumerate(bar(reach, desc=label, unit='frame')):
                if index + prefetch < len(reach):
                    loads.append(reader.submit(frame, reach[index + prefetch]))
                lap('other')
                loaded = loads[index].result()
                lap('load_wait')
                loads[index] = None
                if loaded is None:
                    skipped += 1
                    continue
                metric, color, valid_count = loaded
                K = intrinsics[frame_id]
                rotation, center = poses[frame_id]
                extrinsic = np.eye(4)
                extrinsic[:3, :3] = rotation.T
                extrinsic[:3, 3] = -rotation.T @ center
                # neighbouring octree tiles see mostly the same frames: keep the most recent uploads on the GPU
                # (TSDF_GPU_FRAMES, default 64, about 6 MB each at 1200 x 675) instead of uploading per tile
                if frame_id in gpu_frames:
                    depth_image, color_stored = gpu_frames.pop(frame_id)
                else:
                    depth_image = o3d.t.geometry.Image(o3d.core.Tensor(metric, device=device))
                    color_stored = gpu.from_numpy(color).cuda() if gpu is not None else color  # kept as 8 bits
                color_image = colour_image(color_stored)
                if gpu_frame_limit is None:
                    frame_bytes = metric.nbytes + color.nbytes
                    gpu_frame_limit = int(0.05 * gpu_free_at_start // frame_bytes) if gpu_free_at_start else 0
                gpu_frames[frame_id] = (depth_image, color_stored)
                while len(gpu_frames) > gpu_frame_limit:
                    gpu_frames.pop(next(iter(gpu_frames)))
                K_tensor = o3d.core.Tensor(K, device=device)
                E_tensor = o3d.core.Tensor(extrinsic, device=device)
                lap('upload')
                try:
                    blocks = volume.compute_unique_block_coordinates(
                        depth_image,
                        K_tensor,
                        E_tensor,
                        depth_scale=1.0,
                        depth_max=args.max_depth,
                        trunc_voxel_multiplier=truncation_voxels,
                    )
                except RuntimeError as error:
                    # Open3D raises rather than returning nothing when a frame touches no block (its valid depth all
                    # lies beyond depth_max or outside the grid), so one degenerate frame used to abort the fusion.
                    if 'No block is touched' not in str(error):
                        raise
                    skipped += 1
                    continue
                lap('blocks')
                if not len(blocks):  # nothing of this frame lands in the grid
                    continue
                if box is not None and gpu is not None:  # the same test on the GPU, no round trip
                    keys = shared(blocks)
                    inside = blocks_in_box_gpu(keys, voxel * BLOCK_RESOLUTION, box)
                    if not bool(inside.any()):
                        continue
                    blocks = o3d.core.Tensor.from_dlpack(dlpack.to_dlpack(keys[inside].contiguous()))
                elif box is not None:
                    keys = blocks.cpu().numpy()  # block coordinates live on the GPU
                    corner = keys * (voxel * BLOCK_RESOLUTION)
                    inside = np.all((corner + voxel * BLOCK_RESOLUTION >= box[0]) & (corner <= box[1]), axis=1)
                    if not inside.any():
                        continue
                    blocks = o3d.core.Tensor(keys[inside], device=blocks.device)
                lap('filter')
                integrated = True
                volume.integrate(
                    blocks,
                    depth_image,
                    color_image,
                    K_tensor,
                    K_tensor,
                    E_tensor,
                    depth_scale=1.0,
                    depth_max=args.max_depth,
                    trunc_voxel_multiplier=truncation_voxels,
                )
                lap('integrate')
                pairs += 1
            if len(boxes) > 1:
                if not integrated:  # a tile no frame reaches holds no blocks, and extraction rejects that
                    del volume
                    continue
                blocks_used += int(volume.hashmap().size())
                if os.environ.get('TSDF_DEBUG'):
                    import torch

                    print(
                        f'tile {tile_index + 1}: voxel {voxel:.5f}, blocks {int(volume.hashmap().size())} of '
                        f'{tile_capacity[tile_index]}, GPU free {torch.cuda.mem_get_info()[0] / 2**30:.1f} GiB',
                        flush=True,
                    )
                lap('frames_tail')
                extract_start = time.perf_counter()
                if os.environ.get('TSDF_LEGACY_CROP'):
                    piece = volume.extract_triangle_mesh(weight_threshold=args.min_views).to_legacy()
                    extract_s += time.perf_counter() - extract_start
                    lap('tile_extract')
                    arrays = None
                    if len(piece.triangles):
                        # Blocks straddle a tile edge, so clip each piece to its own box; neighbours meet there.
                        piece = piece.crop(o3d.geometry.AxisAlignedBoundingBox(box[0], box[1]))
                        if len(piece.triangles):
                            # compact arrays (float32 positions, 8-bit colour): the legacy mesh holds float64 throughout
                            # and adding pieces one by one copied the growing whole each time (Barn, 183 tiles: out of RAM)
                            arrays = (
                                np.asarray(piece.vertices, np.float32),
                                np.asarray(piece.triangles, np.int32),
                                (np.asarray(piece.vertex_colors) * 255).round().astype(np.uint8),
                            )
                else:
                    # The same clip as Open3D's TriangleMesh.crop, on the extracted arrays: vertices inside the box
                    # (bounds inclusive), triangles whose three corners are kept. crop also ran its whole-mesh tidy-up
                    # on every tile (Barn: 129 s of 386 tiles); the cleanup stage removes degenerate and duplicate
                    # triangles for the joined mesh anyway (2026-11-24).
                    piece = volume.extract_triangle_mesh(weight_threshold=args.min_views)
                    extract_s += time.perf_counter() - extract_start
                    lap('tile_extract')
                    if gpu is not None:
                        arrays = clip_piece_gpu(
                            shared(piece.vertex.positions),
                            shared(piece.triangle.indices),
                            shared(piece.vertex.colors) if 'colors' in piece.vertex else None,
                            box,
                            seam_bounds,
                        )
                    else:
                        arrays = clip_piece(
                            piece.vertex.positions.cpu().numpy(),
                            piece.triangle.indices.cpu().numpy(),
                            piece.vertex.colors.cpu().numpy() if 'colors' in piece.vertex else None,
                            box,
                            seam_bounds,
                        )
                if arrays is not None:
                    if args.simplify:
                        meshes.append(merger.submit(simplify_tile, *arrays))
                        densities.append(box)
                        settle(2 * workers)
                    else:
                        meshes.append(arrays)
                del piece, arrays
                lap('tile_crop_arrays')
                del volume
                lap('tile_release')
        except RuntimeError as error:
            volume = None
            if tile_index not in retried and ('out of memory' in str(error) or 'cuda' in str(error).lower()):
                # first failure of this tile: empty the cache and fuse the same tile again at the end, so a full
                # cache does not change the tiling (and with it the mesh)
                o3d.core.cuda.release_cache()
                cache_peak[0] = 0
                retried.add(len(boxes))
                boxes.append(box)
                voxels.append(voxel)
                bands.append(bands[tile_index])
                tile_capacity.append(tile_capacity[tile_index])
                gpu_frames.clear()
                print(
                    f'Tile {tile_index + 1}: GPU memory short with the cache full; retrying it after a release '
                    f'({str(error).splitlines()[0][:160]})'
                )
                continue
            # A second failure of the same tile, out of memory or any other CUDA error (2026-11-27: Meetingroom's retried
            # tiles failed with cudaErrorInvalidDevice and stopped the fusion), splits it into octants, each a smaller grid.
            if (
                not ('out of memory' in str(error) or 'cuda' in str(error).lower())
                or box is None
                or np.max(box[1] - box[0]) < 2 * voxel * BLOCK_RESOLUTION
            ):
                raise
            gpu_frames.clear()
            o3d.core.cuda.release_cache()
            cache_peak[0] = 0
            children = octants(box)
            boxes.extend(children)
            voxels.extend([voxel] * 8)
            bands.extend([bands[tile_index]] * 8)
            if sizing is None:  # no block keys: a quarter of the parent's (surface area per octant)
                tile_capacity.extend([max(100000, tile_capacity[tile_index] // 4)] * 8)
            else:
                growth = band_growth(trunc, voxel)
                tile_capacity.extend(
                    max(100000, int(np.ceil(HASH_HEADROOM * n * (sizing_voxel / voxel) ** 2 * growth)))
                    for n in tile_block_counts(sizing, children, sizing_voxel * BLOCK_RESOLUTION)
                )
            print(
                f'Tile {tile_index + 1} failed again ({str(error).splitlines()[0][:160]}); fusing its eight octants instead'
            )
    step('setup_and_tiles')
    seconds['of_which_extract'] = round(extract_s, 1)
    if profile:
        seconds['loop_profile'] = {k: round(v, 1) for k, v in profile.items()}
        seconds['tile_frame_pairs'] = pairs
    reader.shutdown()
    if args.simplify:
        settle(0)
        merger.shutdown()
    # Valid-pixel counts belong to the frames, not to any one tile: the first tile may reach only a few.
    counts = [loaded[2] for loaded in cache.values() if loaded is not None]
    if len(counts) < 2:
        raise ValueError('Need at least two full-scene frames')
    direct = None
    if meshes and len(set(voxels)) > 1 and not args.simplify and not os.environ.get('TSDF_LEGACY_WRITE'):
        # Tiles on different grids share no vertices, so nothing is merged: write the joined arrays as they are
        # (float32 positions, 8-bit colour, area-weighted vertex normals as Open3D's compute_vertex_normals) instead of
        # converting 146M vertices to Open3D's float64 mesh and back (Barn: assembly 75 s, normals 6, write 24).
        offsets = np.cumsum([0] + [len(v) for v, _, _ in meshes[:-1]])
        direct = (
            np.concatenate([v for v, _, _ in meshes]),
            np.concatenate([t + o for (_, t, _), o in zip(meshes, offsets)]),
            np.concatenate([c for _, _, c in meshes]),
        )
        del meshes
    elif meshes:
        offsets = np.cumsum([0] + [len(v) for v, _, _ in meshes[:-1]])
        vertices = np.concatenate([v for v, _, _ in meshes])
        triangles = np.concatenate([t + o for (_, t, _), o in zip(meshes, offsets)])
        colours = np.concatenate([c for _, _, c in meshes])
        del meshes
        mesh = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(vertices.astype(np.float64)), o3d.utility.Vector3iVector(triangles)
        )
        del vertices, triangles
        mesh.vertex_colors = o3d.utility.Vector3dVector(colours.astype(np.float64) / 255)
        del colours
        if len(set(voxels)) == 1:  # same-grid neighbours share vertices along their cut; different grids never do
            mesh = mesh.merge_close_vertices(voxels[0] / 4)
    else:
        with spinner('Extracting the TSDF surface'):
            blocks_used = int(volume.hashmap().size())
            mesh = volume.extract_triangle_mesh(weight_threshold=args.min_views).to_legacy()
        if args.simplify and len(mesh.triangles):
            from recon.surface.simplify import simplify_tile

            v, f, c, density = simplify_tile(
                np.asarray(mesh.vertices, np.float32),
                np.asarray(mesh.triangles, np.int32),
                (np.asarray(mesh.vertex_colors) * 255).round().astype(np.uint8),
            )
            mesh = o3d.geometry.TriangleMesh(
                o3d.utility.Vector3dVector(v.astype(np.float64)), o3d.utility.Vector3iVector(f)
            )
            mesh.vertex_colors = o3d.utility.Vector3dVector(c.astype(np.float64) / 255)
            densities = [(None, density)]
    if direct is not None:
        gpu_frames.clear()  # free what the fusion held before the normals use the GPU
        o3d.core.cuda.release_cache()
        if not len(direct[1]):
            raise ValueError('Full-scene TSDF produced no mesh')
        step('assemble')
        normals = vertex_normals(direct[0], direct[1])
        step('normals')
        from recon.common.ply import write_ply

        write_ply(args.output, direct[0], direct[2], normals, direct[1])
        vertex_total, face_total = len(direct[0]), len(direct[1])
        del direct, normals
        step('write')
    else:
        if not len(mesh.triangles):
            raise ValueError('Full-scene TSDF produced no mesh')
        step('assemble')
        mesh.compute_vertex_normals()
        step('normals')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if not o3d.io.write_triangle_mesh(str(args.output), mesh):
            raise OSError(args.output)
        vertex_total, face_total = len(mesh.vertices), len(mesh.triangles)
        step('write')
    if args.simplify:
        np.save(args.output.with_suffix('.density.npy'), vertex_density(np.asarray(mesh.vertices), densities))
    report = {
        'method': 'full-image sparse voxel-block TSDF',
        'frames': len(counts),
        'frames_without_depth': skipped,
        'valid_depth_pixels': sum(counts),
        'median_valid_pixels_per_frame': float(np.median(counts)),
        'voxel_map_units': args.voxel,
        'sdf_trunc_map_units': args.sdf_trunc,
        'tile_voxels_map_units': {'min': min(voxels), 'median': float(np.median(voxels)), 'max': max(voxels)}
        if args.adaptive_voxel
        else None,
        'tile_list': [
            {
                'box': None if b is None else np.asarray(b).tolist(),
                'voxel': float(v),
                'band': None if t is None else float(t),
            }
            for b, v, t in zip(boxes, voxels, bands)
        ]
        if args.adaptive_voxel
        else None,
        'min_depth_map_units': args.min_depth,
        'max_depth_map_units': args.max_depth,
        'block_count_capacity': block_count,
        'blocks_used': blocks_used,
        'tiles': len(boxes),
        'device': args.device,
        'discontinuity_tau_relative_per_pixel': args.discontinuity_tau,
        'vertices': vertex_total,
        'faces': face_total,
        'simplified': args.simplify,
        'step_seconds': seconds,
    }
    args.output.with_suffix('.json').write_text(json.dumps(report, indent=2) + '\n')
    done(f"TSDF fusion: {report['frames']} frames, {report['faces']:,} faces")


if __name__ == '__main__':
    main()
