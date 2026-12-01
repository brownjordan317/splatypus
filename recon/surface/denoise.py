#!/usr/bin/env python3
"""Feature-preserving mesh denoising: bilateral normal filtering, then vertices moved to match the normals.

Fused depth carries a millimetre of view-to-view disagreement, so flat panels come out covered in small bumps and
pits (docs/PIPELINE.md), and Taubin smoothing removes them only by also rounding every crease. Bilateral
filtering of face normals (Zheng, Fu, Au and Tai, "Bilateral Normal Filtering for Mesh Denoising", IEEE TVCG
2011; reimplemented here from the paper) averages each face's normal with its neighbours', weighted both by
distance and by how alike the normals already are, so faces across a crease barely mix: flat regions flatten
while edges stay sharp. The vertices are then moved to agree with the filtered normals, each pulled onto the
planes of its incident faces (Sun, Rosin, Martin and Langbein, "Fast and Effective Feature-Preserving Mesh
Denoising", IEEE TVCG 2007).

Neighbours are faces sharing a vertex; the spatial scale is the mean edge length (--spatial in those units) and
the range scale --range in normal difference. Vertex colours are carried through unchanged.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
import os

os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')  # before any CUDA allocation
import torch

from recon.common.ply import read_ply_arrays, write_ply
from recon.surface.components import orient_faces
from recon.common.progress import done, spinner


def face_geometry(vertices: np.ndarray, faces: np.ndarray):
    corners = vertices[faces]
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    area = np.linalg.norm(cross, axis=1) / 2
    normal = cross / np.maximum(2 * area, 1e-20)[:, None]
    return corners.mean(1), normal, area


_SLICE = 1 << 22  # faces per slice for per-face geometry; keeps the (faces, 3, 3) corner array to ~300 MB


def _slices(count):
    return (slice(first, min(first + _SLICE, count)) for first in range(0, count, _SLICE))


def _geometry(vertices, faces):
    """face_geometry in torch, a slice of faces at a time: centres, unit normals, areas."""
    count = len(faces)
    centres = torch.empty((count, 3), dtype=vertices.dtype, device=vertices.device)
    normals, areas = torch.empty_like(centres), torch.empty(count, dtype=vertices.dtype, device=vertices.device)
    for part in _slices(count):
        corners = vertices[faces[part]]
        cross = torch.linalg.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        areas[part] = torch.linalg.vector_norm(cross, dim=1) / 2
        normals[part] = cross / torch.clamp(2 * areas[part], min=1e-20)[:, None]
        centres[part] = corners.mean(1)
    return centres, normals, areas


def _normals(vertices, faces):
    normals = torch.empty((len(faces), 3), dtype=vertices.dtype, device=vertices.device)
    for part in _slices(len(faces)):
        corners = vertices[faces[part]]
        cross = torch.linalg.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        normals[part] = cross / torch.clamp(torch.linalg.vector_norm(cross, dim=1), min=1e-20)[:, None]
    return normals


def _mean_edge(vertices, faces):
    total = 0.0
    for part in _slices(len(faces)):
        f = faces[part]
        total += float(torch.linalg.vector_norm(vertices[f] - vertices[torch.roll(f, 1, dims=1)], dim=2).sum())
    return total / (3 * len(faces))


class Neighbours:
    """Faces sharing at least one vertex with each face, i != j, produced a chunk of faces at a time.

    The whole face-to-face table is about 12 pairs per face (1.3 billion on Tanks and Temples Truck, 110M faces), which
    the sparse product of the old version (incidence @ incidence.T) could not hold in 46 GB. Here only a vertex -> face
    index (3 entries per face) is kept, and each chunk's pairs are listed from it. A face reached through several shared
    vertices is listed once per pair of matching corners; `share` is that count, so dividing by it gives every
    neighbour once, the same sum as the unique pairs (2026-11-25)."""

    def __init__(self, faces, vertex_count, chunk):
        flat = faces.reshape(-1)
        order = torch.argsort(flat, stable=True)
        self.faces, self.chunk = faces, chunk
        self.incident = (order // 3).to(torch.int32 if len(faces) < 2**31 else torch.int64)
        del order
        self.start = torch.zeros(vertex_count + 1, dtype=torch.int64, device=faces.device)
        self.start[1:] = torch.cumsum(torch.bincount(flat, minlength=vertex_count), 0)

    def __iter__(self):
        faces = self.faces
        for first in range(0, len(faces), self.chunk):
            rows = torch.arange(first, min(first + self.chunk, len(faces)), device=faces.device)
            corner = faces[rows].reshape(-1)
            begin, count = self.start[corner], self.start[corner + 1] - self.start[corner]
            owner = torch.repeat_interleave(rows.repeat_interleave(3), count)
            offset = torch.arange(int(count.sum()), device=faces.device) - torch.repeat_interleave(
                torch.cumsum(count, 0) - count, count
            )
            j = self.incident[torch.repeat_interleave(begin, count) + offset].long()
            keep = j != owner
            i, j = owner[keep], j[keep]
            share = (faces[i][:, :, None] == faces[j][:, None, :]).sum((1, 2))
            yield i, j, share


def filter_normals(vertices, faces, neighbours, spatial, sigma_r, iterations):
    """Filtered face normals; sigma_s is `spatial` mean edge lengths. The face arrays are made here, so only two of
    the (faces, 3) float64 arrays are alive at once (2.6 GB each at Tanks and Temples Truck size)."""
    sigma_s = spatial * _mean_edge(vertices, faces)
    centres, normals, areas = _geometry(vertices, faces)
    for _ in range(iterations):
        blended = areas[:, None] * normals  # the face itself, weight 1 in range
        for i, j, share in neighbours:
            distance = torch.linalg.vector_norm(centres[i] - centres[j], dim=1)
            difference = torch.linalg.vector_norm(normals[i] - normals[j], dim=1)
            weight = (
                areas[j] * torch.exp(-((distance / sigma_s) ** 2) / 2) * torch.exp(-((difference / sigma_r) ** 2) / 2)
            )
            blended.index_add_(0, i, (weight / share)[:, None] * normals[j])
        blended /= torch.clamp(torch.linalg.vector_norm(blended, dim=1, keepdim=True), min=1e-20)
        normals = blended  # in place: two face arrays at a time, not three
        del blended
    return normals


def update_vertices(vertices, faces, target, iterations):
    """Sun et al. 2007: move each vertex onto the average of its incident faces' planes.

    A step can carry a vertex past its neighbours and turn a thin triangle inside out - 1.4% of faces on jeep,
    seen as dark specks and as doubled roughness - so any move that flips one of the vertex's triangles against
    where that triangle faced before the step is undone for that iteration."""
    vertices = vertices.clone()
    counts = torch.bincount(faces.reshape(-1), minlength=len(vertices)).to(vertices.dtype)[:, None]
    for _ in range(iterations):
        before = _normals(vertices, faces)
        moved = torch.zeros_like(vertices)
        for part in _slices(len(faces)):
            f, t = faces[part], target[part]
            centres = vertices[f].mean(1)
            for corner in range(3):
                index = f[:, corner]
                moved.index_add_(0, index, t * ((centres - vertices[index]) * t).sum(1, keepdim=True))
        candidate = vertices + moved / torch.clamp(counts, min=1)
        del moved
        # Freezing a flipped face's vertices can leave a neighbour half-moved and flipped in turn, so repeat until
        # no face is inside out.
        for _ in range(20):
            flipped = torch.cat(
                [(_normals(candidate, faces[part]) * before[part]).sum(1) < 0 for part in _slices(len(faces))]
            )
            if not bool(flipped.any()):
                break
            frozen = torch.zeros(len(vertices), dtype=torch.bool, device=vertices.device)
            frozen[faces[flipped].reshape(-1)] = True
            candidate[frozen] = vertices[frozen]
        vertices = candidate
    return vertices


def _device(faces: int, vertices: int) -> tuple[str, int]:
    """The GPU when the mesh's arrays fit its free memory, with neighbour chunks sized to what is left; else the CPU.

    Resident at the peak (the normal filter): faces (int64) and the vertex -> face index (int32), 36 bytes a face;
    centres, normals, the blended sum (3 float64 each) and areas, 80; the vertices and their copy, 48 a vertex."""
    resident = faces * 116 + vertices * 48
    per_pair = 200  # one listed neighbour's float64 work
    if torch.cuda.is_available():
        cached = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()  # torch's own cache is free to us
        free = (torch.cuda.mem_get_info()[0] + cached) * 0.85 - resident
        if free > 2**30:
            return 'cuda', max(1024, int(free / per_pair / 20))  # ~20 listed pairs per face
    return 'cpu', 1 << 20


def denoise(
    vertices, faces, spatial=1.0, range_=0.2, normal_iterations=4, vertex_iterations=10, device=None, chunk=None
):
    """Returns the moved vertices and the faces, consistently oriented first: these meshes have about 1% of
    faces wound against their neighbours, and a flipped normal among the neighbours would steer the filter.

    Runs in torch (float64) on the GPU when the mesh fits, else on the CPU, in face chunks so memory stays linear in the
    mesh (2026-11-25; the first version's face-pair table did not fit Tanks and Temples). Same filter as before; only
    the order of summation differs."""
    faces = orient_faces(np.ascontiguousarray(faces, dtype=np.int64))
    name, chunk_ = _device(len(faces), len(vertices))
    device, chunk = device or name, chunk or (chunk_ if device in (None, name) else 1 << 20)
    global last_device
    last_device = device
    try:
        return _denoise(vertices, faces, spatial, range_, normal_iterations, vertex_iterations, device, chunk), faces
    except torch.OutOfMemoryError as error:
        if device == 'cpu':
            raise
        torch.cuda.empty_cache()  # the estimate was short: same filter on the CPU
        print(f'denoise: GPU out of memory ({str(error).splitlines()[0]}); running on the CPU', flush=True)
        last_device = 'cpu (GPU out of memory)'
        return _denoise(vertices, faces, spatial, range_, normal_iterations, vertex_iterations, 'cpu', 1 << 20), faces


last_device = None  # where the last denoise() ran, for the summary


def _denoise(vertices, faces, spatial, range_, normal_iterations, vertex_iterations, device, chunk):
    v = torch.from_numpy(np.ascontiguousarray(vertices, dtype=np.float64)).to(device)
    f = torch.from_numpy(faces).to(device)
    with torch.no_grad():
        neighbours = Neighbours(f, len(v), chunk)  # first: its sort is the largest temporary
        target = filter_normals(v, f, neighbours, spatial, range_, normal_iterations)
        del neighbours
        if device != 'cpu':
            torch.cuda.empty_cache()
        out = update_vertices(v, f, target, vertex_iterations)
    return out.cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('mesh', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--spatial', type=float, default=1.0, help='Spatial scale, in mean edge lengths')
    # Chosen by eye on jeep's hood and convertible's cockpit: 0.35 with 10 / 20 iterations merged the hood's studs
    # into ridges, because a reconstructed stud is a low bump the size of the noise; these keep them as bumps.
    parser.add_argument('--range', type=float, default=0.2, help='Normal-difference scale; smaller keeps more creases')
    parser.add_argument('--normal-iterations', type=int, default=4)
    parser.add_argument('--vertex-iterations', type=int, default=10)
    args = parser.parse_args()
    # Each array is dropped once used (Meetingroom, 250M faces, was killed at the 46 GB cap writing its result,
    # 2026-11-26): the source normals are never read, and the normals mesh keeps no triangle normals.
    arrays = read_ply_arrays(args.mesh)
    if arrays is None:
        mesh = o3d.io.read_triangle_mesh(str(args.mesh))
        arrays = {'vertices': np.asarray(mesh.vertices), 'triangles': np.asarray(mesh.triangles)}
        if mesh.has_vertex_colors():
            arrays['colors'] = np.asarray(mesh.vertex_colors)
        del mesh
    vertices, faces = arrays['vertices'], arrays['triangles']
    colours = arrays['colors'] if 'colors' in arrays else np.full((len(vertices), 3), 0.7)
    del arrays
    with spinner(f'Denoising {len(faces):,} faces'):
        out, faces = denoise(vertices, faces, args.spatial, args.range, args.normal_iterations, args.vertex_iterations)
    moved = np.linalg.norm(out - vertices, axis=1)
    moved_median, moved_p99 = float(np.median(moved)), float(np.percentile(moved, 99))
    del moved, vertices
    faces = faces.astype(np.int32)
    result = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(out), o3d.utility.Vector3iVector(faces))
    result.compute_vertex_normals()
    result.triangle_normals = o3d.utility.Vector3dVector()
    write_ply(args.output, out, colours, np.asarray(result.vertex_normals), faces)
    args.output.with_suffix('.json').write_text(
        json.dumps(
            {
                'method': 'bilateral normal filtering (Zheng et al. 2011) + vertex update (Sun et al. 2007)',
                'spatial': args.spatial,
                'range': args.range,
                'normal_iterations': args.normal_iterations,
                'vertex_iterations': args.vertex_iterations,
                'faces': int(len(faces)),
                'device': last_device,
                'moved_median': moved_median,
                'moved_p99': moved_p99,
            },
            indent=2,
        )
        + '\n'
    )
    done(f'Denoised {len(faces):,} faces, vertices moved median {moved_median:.5f}')


if __name__ == '__main__':
    main()
