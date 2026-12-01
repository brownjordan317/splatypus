"""Light viewing copy of a large mesh, for desktop viewers (not for scoring).

Leak-free Tanks and Temples meshes run to hundreds of millions of faces (Barn: 130M vertices, 253M faces, 6.4 GB),
more than Blender or MeshLab can open on a 62 GB machine. This reads the binary PLY in place (memory-mapped, never
whole into Open3D), merges vertices on a voxel grid (vertex clustering: each cell's vertices become their mean, as
Open3D's `simplify_vertex_clustering`, Rossignac and Borrel 1993), and keeps the faces whose corners land in three
different cells. The voxel is chosen from the mesh itself to reach the requested face count: faces scale with the
inverse square of the cell size, so one measured pass corrects the first guess.

Scoring always uses the full mesh: the Tanks and Temples metric samples vertices and face centres, so a coarser mesh
loses recall (docs/LOG.md, 2026-11-15).

    python3 -m recon.surface.preview MESH.ply [--faces 5000000] [--output MESH_preview.ply]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

PLY_TYPES = {
    'float': 'f4',
    'float32': 'f4',
    'double': 'f8',
    'float64': 'f8',
    'uchar': 'u1',
    'uint8': 'u1',
    'char': 'i1',
    'int8': 'i1',
    'short': 'i2',
    'int16': 'i2',
    'ushort': 'u2',
    'uint16': 'u2',
    'int': 'i4',
    'int32': 'i4',
    'uint': 'u4',
    'uint32': 'u4',
}


def read_ply(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Memory-mapped vertex records and (n, 3) triangle indices of a binary little-endian triangle PLY."""
    with open(path, 'rb') as f:
        header = []
        while True:
            line = f.readline().decode('ascii').strip()
            header.append(line)
            if line == 'end_header':
                break
        offset = f.tell()
    assert 'format binary_little_endian 1.0' in header, 'binary little-endian PLY only'
    elements, current = [], None
    for line in header:
        words = line.split()
        if words[0] == 'element':
            current = [words[1], int(words[2]), []]
            elements.append(current)
        elif words[0] == 'property':
            current[2].append(words[1:])
    (vname, vcount, vprops), (fname, fcount, fprops) = elements[:2]
    assert vname == 'vertex' and fname == 'face' and len(fprops) == 1 and fprops[0][0] == 'list'
    vertex_type = np.dtype([(p[1], '<' + PLY_TYPES[p[0]]) for p in vprops])
    count_type, index_type = PLY_TYPES[fprops[0][1]], PLY_TYPES[fprops[0][2]]
    face_type = np.dtype([('n', '<' + count_type), ('v', '<' + index_type, 3)])
    vertices = np.memmap(path, vertex_type, 'r', offset, (vcount,))
    faces = np.memmap(path, face_type, 'r', offset + vcount * vertex_type.itemsize, (fcount,))
    assert fcount == 0 or (faces['n'][:1000] == 3).all(), 'triangles only'
    return vertices, faces['v']


def cluster(xyz: np.ndarray, triangles: np.ndarray, voxel: float, chunk: int = 20_000_000):
    """Cell id per vertex, and the triangles (as cell ids) whose corners fall in three different cells."""
    low = np.array([xyz[:, k].min() for k in range(3)], np.float64)
    cells = np.empty(len(xyz), np.int64)
    for s in range(0, len(xyz), chunk):
        ijk = np.floor((np.asarray(xyz[s : s + chunk], np.float64) - low) / voxel).astype(np.int64)
        cells[s : s + chunk] = (ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2]
    keys, cells = np.unique(cells, return_inverse=True)
    kept = []
    for s in range(0, len(triangles), chunk):
        t = cells[np.asarray(triangles[s : s + chunk])]
        kept.append(t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])])
    t = np.concatenate(kept) if kept else np.zeros((0, 3), np.int64)
    # one copy of each cell triangle, orientation kept (rotate the smallest index first)
    r = np.argmin(t, 1)
    t = np.stack([t[np.arange(len(t)), (r + k) % 3] for k in range(3)], 1)
    t = np.unique(t, axis=0)
    return cells, len(keys), t


def preview(path: Path, output: Path, faces: int = 5_000_000) -> dict:
    vertices, triangles = read_ply(path)
    xyz = np.stack([vertices['x'], vertices['y'], vertices['z']], 1)
    extent = float(np.ptp(xyz[:: max(1, len(xyz) // 1_000_000)], 0).max())
    voxel = None
    if len(triangles) <= faces:
        cells, count, t = np.arange(len(xyz)), len(xyz), np.asarray(triangles)
    else:
        sample = np.asarray(triangles[:: max(1, len(triangles) // 1_000_000)])
        edge = float(np.median(np.linalg.norm(xyz[sample[:, 0]].astype(np.float64) - xyz[sample[:, 1]], axis=1)))
        voxel = edge * np.sqrt(len(triangles) / faces)
        for _ in range(3):  # faces ~ 1 / voxel^2: measure, correct
            cells, count, t = cluster(xyz, triangles, voxel)
            if abs(len(t) - faces) < 0.25 * faces:
                break
            voxel *= np.sqrt(len(t) / faces)
    weight = np.bincount(cells, minlength=count).astype(np.float64)
    mean = lambda v: np.bincount(cells, np.asarray(v, np.float64), count) / weight
    out = [mean(vertices[k]).astype(np.float32) for k in ('x', 'y', 'z')]
    names = vertices.dtype.names
    colour = all(k in names for k in ('red', 'green', 'blue'))
    if colour:
        out += [np.clip(np.round(mean(vertices[k])), 0, 255).astype(np.uint8) for k in ('red', 'green', 'blue')]
    vertex_type = np.dtype(
        [('x', '<f4'), ('y', '<f4'), ('z', '<f4')]
        + ([('red', 'u1'), ('green', 'u1'), ('blue', 'u1')] if colour else [])
    )
    record = np.empty(count, vertex_type)
    for name, values in zip(vertex_type.names, out):
        record[name] = values
    face = np.empty(len(t), np.dtype([('n', 'u1'), ('v', '<i4', 3)]))
    face['n'], face['v'] = 3, t
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, 'wb') as f:
        props = ''.join(f'property float {k}\n' for k in 'xyz') + (
            ''.join(f'property uchar {k}\n' for k in ('red', 'green', 'blue')) if colour else ''
        )
        f.write(
            (
                f'ply\nformat binary_little_endian 1.0\nelement vertex {count}\n{props}'
                f'element face {len(t)}\nproperty list uchar int vertex_indices\nend_header\n'
            ).encode('ascii')
        )
        record.tofile(f)
        face.tofile(f)
    return {
        'source_faces': int(len(triangles)),
        'faces': int(len(t)),
        'vertices': int(count),
        'voxel': voxel,
        'voxel_share_of_extent': None if voxel is None else voxel / extent,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('mesh', type=Path)
    parser.add_argument('--faces', type=int, default=5_000_000, help='Target face count of the copy (about)')
    parser.add_argument('--output', type=Path, help='Default: <mesh>_preview.ply beside it')
    args = parser.parse_args()
    output = args.output or args.mesh.with_name(args.mesh.stem + '_preview.ply')
    print(preview(args.mesh, output, args.faces))
    print(output)


if __name__ == '__main__':
    main()
