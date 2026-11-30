#!/usr/bin/env python3
"""Open a mesh or point cloud in a native viewer, in its own colours.

    make view_ply PLY=runs/tnt_diag/fix/Barn_cvplanar_freea0.5/mesh/scene.ply
    python3 -m recon.apps.view_ply path/to/file.{ply,glb,obj} [--open3d]

PLY files open in CloudCompare when it is installed (2026-11-16): it stores a mesh compactly, so the full leak-free
Tanks and Temples meshes open without decimation (Barn, 253M faces: 5.6 GB of memory, 32 s to load), where Blender
reached 51 GB and Open3D's double-precision copy needs about 13 GB plus the GPU buffers. Drawing a mesh that size
still needs several GB of GPU memory, so the largest ones are best opened while no training holds the GPU.
Textured .glb/.obj models, or any file with --open3d or without CloudCompare, open in Open3D:

The viewer (Open3D's O3DVisualizer) renders on the GPU with OpenGL, so full
meshes and multi-million-point clouds stay interactive without decimation.
Meshes show their vertex colours, or their texture for .glb/.obj models;
point clouds show their point colours. Uncoloured geometry is shaded by
height. The settings panel (lighting, point size, background) is on the right;
mouse: left drag rotates, right drag pans, wheel zooms.
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import numpy as np
import open3d as o3d


def height_colours(points: np.ndarray) -> np.ndarray:
    z = points[:, 2]
    t = (z - z.min()) / max(float(np.ptp(z)), 1e-12)
    return np.stack((t, 0.3 + 0.4 * (1 - abs(2 * t - 1)), 1 - t), axis=1)


def load(path: Path):
    """(name, geometry, summary) for the viewer: a textured model, a mesh or a point cloud."""
    if path.suffix.lower() in ('.glb', '.gltf', '.obj'):
        model = o3d.io.read_triangle_model(str(path))
        if len(model.meshes):
            faces = sum(len(item.mesh.triangles) for item in model.meshes)
            return model, f'{faces:,} faces, textured'
    mesh = o3d.io.read_triangle_mesh(str(path))
    if len(mesh.triangles):
        if not mesh.has_vertex_colors():
            mesh.vertex_colors = o3d.utility.Vector3dVector(height_colours(np.asarray(mesh.vertices)))
        if not mesh.has_vertex_normals():
            mesh.compute_vertex_normals()
        return mesh, f'{len(mesh.triangles):,} faces'
    cloud = o3d.io.read_point_cloud(str(path))
    if not len(cloud.points):
        raise ValueError(f'No geometry in {path}')
    if not cloud.has_colors():
        cloud.colors = o3d.utility.Vector3dVector(height_colours(np.asarray(cloud.points)))
    return cloud, f'{len(cloud.points):,} points'


def ply_size(path: Path) -> str:
    """Element counts from a PLY header, without reading the data."""
    counts = {}
    with open(path, 'rb') as f:
        for raw in f:
            line = raw.decode('ascii', 'replace').split()
            if line[:1] == ['element'] and len(line) == 3:
                counts[line[1]] = int(line[2])
            if line[:1] == ['end_header']:
                break
    if counts.get('face'):
        return f"{counts['face']:,} faces"
    return f"{counts.get('vertex', 0):,} points"


SNAP_LEAKS = (
    'GTK_PATH',
    'GTK_EXE_PREFIX',
    'GTK_IM_MODULE_FILE',
    'GDK_PIXBUF_MODULE_FILE',
    'GDK_PIXBUF_MODULEDIR',
    'GIO_MODULE_DIR',
    'GSETTINGS_SCHEMA_DIR',
    'LOCPATH',
)


def clean_environment(environment: dict) -> dict:
    """The environment without what a snap-packaged parent (VS Code's terminal) injects.

    2026-11-16: from VS Code's snap terminal, CloudCompare loaded the snap's own libraries through GTK_PATH and friends
    and died with `symbol lookup error: /snap/core20/.../libpthread.so.0: undefined symbol: __libc_pthread_init`.
    The snap keeps the user's original values as NAME_VSCODE_SNAP_ORIG; those are restored."""
    clean = {k: v for k, v in environment.items() if k not in SNAP_LEAKS and not k.startswith('SNAP')}
    for key, value in environment.items():
        if key.endswith('_VSCODE_SNAP_ORIG'):
            name = key[: -len('_VSCODE_SNAP_ORIG')]
            clean.pop(key, None)
            if value:
                clean[name] = value
            else:
                clean.pop(name, None)
    return clean


def external_viewer(path: Path, prefer_open3d: bool = False) -> list[str] | None:
    """The CloudCompare command for a PLY file, or None to use Open3D."""
    if prefer_open3d or path.suffix.lower() != '.ply':
        return None
    viewer = shutil.which('CloudCompare') or shutil.which('cloudcompare')
    return [viewer, str(path)] if viewer else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('path', type=Path)
    parser.add_argument('--point-size', type=int, default=2)
    parser.add_argument('--open3d', action='store_true', help='Use Open3D even when CloudCompare is installed')
    args = parser.parse_args()
    if not args.path.is_file():
        parser.error(f'No such file: {args.path}')
    command = external_viewer(args.path, args.open3d)
    if command:
        print(f'{args.path.name}: {ply_size(args.path)}, opening in CloudCompare')
        os.execve(command[0], command, clean_environment(dict(os.environ)))
    geometry, summary = load(args.path)
    print(f'{args.path.name}: {summary}')
    o3d.visualization.draw(
        geometry,
        title=f'{args.path.name}: {summary}',
        show_skybox=False,
        bg_color=(1.0, 1.0, 1.0, 1.0),
        point_size=args.point_size,
        show_ui=True,
        width=1600,
        height=1000,
    )


if __name__ == '__main__':
    main()
