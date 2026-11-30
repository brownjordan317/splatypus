"""Compact binary PLY output for final meshes and point clouds.

Open3D writes positions and normals as 64-bit doubles. Blender, MeshLab and
CloudCompare all expect 32-bit floats, and doubles double the file size for no
gain at millimetre scale. Colours are written as uchar red/green/blue, which
Blender imports as a colour attribute.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


_BLOCK = 1 << 22


def write_ply(
    path: Path,
    points: np.ndarray,
    colors: np.ndarray | None = None,
    normals: np.ndarray | None = None,
    triangles: np.ndarray | None = None,
) -> None:
    """Write float32 xyz (+ normals), uchar rgb in [0, 1] input, and int32 faces."""
    points = np.asarray(points, dtype='<f4').reshape(-1, 3)
    fields = [('x', '<f4'), ('y', '<f4'), ('z', '<f4')]
    if normals is not None and len(normals):
        fields += [('nx', '<f4'), ('ny', '<f4'), ('nz', '<f4')]
    if colors is not None and len(colors):
        fields += [('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]
    if 'nx' in [name for name, _ in fields]:
        normals = np.asarray(normals).reshape(-1, 3)
    if colors is not None and len(colors):
        colors = np.asarray(colors)
    names = {'<f4': 'float', 'u1': 'uchar'}
    header = ['ply', 'format binary_little_endian 1.0', f'element vertex {len(points)}']
    header += [f'property {names[kind]} {name}' for name, kind in fields]
    has_faces = triangles is not None and len(triangles)
    if has_faces:
        header += [f'element face {len(triangles)}', 'property list uchar int vertex_indices']
    header.append('end_header')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Written in row blocks, the same bytes as one block: a whole-mesh record array and its tobytes() copy were
    # two more copies of a 250M-face mesh (Meetingroom's denoising, 2026-11-26).
    with path.open('wb') as stream:
        stream.write(('\n'.join(header) + '\n').encode('ascii'))
        for start in range(0, len(points), _BLOCK):
            end = min(start + _BLOCK, len(points))
            vertices = np.empty(end - start, dtype=fields)
            vertices['x'], vertices['y'], vertices['z'] = points[start:end].T
            if 'nx' in vertices.dtype.names:
                vertices['nx'], vertices['ny'], vertices['nz'] = np.asarray(normals[start:end], dtype='<f4').T
            if 'red' in vertices.dtype.names:
                c = colors[start:end]
                rgb = c if c.dtype == np.uint8 else np.clip(np.round(c * 255), 0, 255).astype('u1')
                vertices['red'], vertices['green'], vertices['blue'] = rgb.T
            stream.write(vertices.tobytes())
        if has_faces:
            triangles = np.asarray(triangles).reshape(-1, 3)
            for start in range(0, len(triangles), _BLOCK):
                block = triangles[start : start + _BLOCK]
                faces = np.empty(len(block), dtype=[('count', 'u1'), ('indices', '<i4', (3,))])
                faces['count'], faces['indices'] = 3, block
                stream.write(faces.tobytes())


PLY_TYPES = {
    'float': '<f4',
    'float32': '<f4',
    'double': '<f8',
    'float64': '<f8',
    'uchar': 'u1',
    'uint8': 'u1',
    'char': 'i1',
    'int8': 'i1',
    'ushort': '<u2',
    'uint16': '<u2',
    'short': '<i2',
    'int16': '<i2',
    'uint': '<u4',
    'uint32': '<u4',
    'int': '<i4',
    'int32': '<i4',
}


def read_ply_arrays(path: Path) -> dict | None:
    """Read a binary little-endian triangle PLY straight into NumPy arrays, or None if the layout is not one we read.

    Handles what `write_ply` writes (and any PLY with fixed-size vertex properties and a face list of triangles):
    a memory copy instead of Open3D's per-element parser (Barn's 284M-face mesh: 29 s in Open3D). Returns
    'vertices' (float64, n x 3), optional 'normals' (float64), 'colors' (float64 in [0, 1]) and 'triangles' (int32).
    """
    with Path(path).open('rb') as stream:
        header = []
        while True:
            line = stream.readline()
            if not line:
                return None
            header.append(line.decode('ascii', 'replace').strip())
            if header[-1] == 'end_header':
                break
        offset = stream.tell()
    if header[0] != 'ply' or 'format binary_little_endian 1.0' not in header:
        return None
    elements, current = [], None
    for line in header:
        words = line.split()
        if words[:1] == ['element']:
            current = [words[1], int(words[2]), []]
            elements.append(current)
        elif words[:1] == ['property'] and current is not None:
            if words[1] == 'list':
                current[2].append((words[4], 'list', words[2], words[3]))
            elif words[1] in PLY_TYPES:
                current[2].append((words[2], PLY_TYPES[words[1]]))
            else:
                return None
    names = [e[0] for e in elements]
    if names not in (['vertex'], ['vertex', 'face']):
        return None
    vertex_props = elements[0][2]
    if any(len(p) != 2 for p in vertex_props):
        return None
    vertex_type = np.dtype([(p[0], p[1]) for p in vertex_props])
    count = elements[0][1]
    raw = np.fromfile(path, dtype=vertex_type, count=count, offset=offset)
    if len(raw) != count:
        return None
    out = {'vertices': np.stack([raw['x'], raw['y'], raw['z']], 1).astype(np.float64)}
    fields = raw.dtype.names
    if {'nx', 'ny', 'nz'} <= set(fields):
        out['normals'] = np.stack([raw['nx'], raw['ny'], raw['nz']], 1).astype(np.float64)
    if {'red', 'green', 'blue'} <= set(fields):
        rgb = np.stack([raw['red'], raw['green'], raw['blue']], 1)
        out['colors'] = rgb / 255.0 if rgb.dtype == np.uint8 else rgb.astype(np.float64)
    out['triangles'] = np.zeros((0, 3), np.int32)
    if len(elements) == 2:
        props = elements[1][2]
        if (
            len(props) != 1
            or props[0][1] != 'list'
            or PLY_TYPES.get(props[0][2]) != 'u1'
            or PLY_TYPES.get(props[0][3]) not in ('<i4', '<u4')
        ):
            return None
        faces = np.fromfile(
            path,
            dtype=[('count', 'u1'), ('indices', PLY_TYPES[props[0][3]], (3,))],
            count=elements[1][1],
            offset=offset + count * vertex_type.itemsize,
        )
        if len(faces) != elements[1][1] or (faces['count'] != 3).any():
            return None
        out['triangles'] = faces['indices'].astype(np.int32, copy=False)
    return out


def read_mesh(path: Path):
    """A legacy Open3D TriangleMesh from a PLY, through `read_ply_arrays` when it can, else Open3D's reader."""
    import open3d as o3d

    arrays = read_ply_arrays(path) if str(path).lower().endswith('.ply') else None
    if arrays is None:
        return o3d.io.read_triangle_mesh(str(path))
    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(arrays['vertices']), o3d.utility.Vector3iVector(arrays['triangles'])
    )
    if 'normals' in arrays:
        mesh.vertex_normals = o3d.utility.Vector3dVector(arrays['normals'])
    if 'colors' in arrays:
        mesh.vertex_colors = o3d.utility.Vector3dVector(arrays['colors'])
    return mesh


def write_mesh(path: Path, mesh) -> None:
    """Write a legacy Open3D TriangleMesh with 32-bit floats."""
    write_ply(
        path,
        np.asarray(mesh.vertices),
        np.asarray(mesh.vertex_colors),
        np.asarray(mesh.vertex_normals),
        np.asarray(mesh.triangles),
    )


def write_cloud(path: Path, cloud) -> None:
    """Write a legacy Open3D PointCloud with 32-bit floats."""
    write_ply(path, np.asarray(cloud.points), np.asarray(cloud.colors), np.asarray(cloud.normals))
