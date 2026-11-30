"""Taubin smoothing identical to Open3D's `filter_smooth_taubin`, in a fraction of its memory.

Open3D (0.20.0, MIT licence) keeps a `std::unordered_set` per vertex for the whole filter - about 20 GB on Tanks and
Temples Truck's 56M-vertex object mesh, which put Meetingroom's 131M vertices past the 46 GB cap (2026-11-26).
`taubin.cpp` rebuilds each vertex's set from the same insertions with the same libstdc++, reads it once in its
iteration order (the order Open3D sums the neighbours in) and keeps only a CSR index list. The arithmetic follows
Open3D's `smoothing::ApplyIndexedLaplacianUpdate` operation for operation; tests/surface/test_taubin.py checks the
output bit for bit against Open3D. No Open3D code is copied (THIRD_PARTY_NOTICES.md).

The C++ is compiled with the system g++ on first use and cached under ~/.cache/me566.
"""

from __future__ import annotations
import ctypes, hashlib, os, subprocess
from pathlib import Path
import numpy as np

_SOURCE = Path(__file__).with_name('taubin.cpp')
# Open3D's wheel does not contract a*b+c into fused multiply-adds here; neither may we (checked by the test).
_FLAGS = ['-O2', '-fopenmp', '-shared', '-fPIC', '-ffp-contract=off', '-fno-fast-math']
_lib = None


def _library():
    global _lib
    if _lib is None:
        key = hashlib.sha256(_SOURCE.read_bytes() + ' '.join(_FLAGS).encode()).hexdigest()[:16]
        target = Path(os.environ.get('XDG_CACHE_HOME', Path.home() / '.cache')) / 'me566' / f'taubin-{key}.so'
        if not target.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_suffix(f'.{os.getpid()}.tmp')
            subprocess.run(['g++', *_FLAGS, str(_SOURCE), '-o', str(partial)], check=True)
            partial.replace(target)
        lib = ctypes.CDLL(str(target))
        p = ctypes.c_void_p
        i = ctypes.c_int64
        lib.taubin_adjacency.argtypes = [p, i, i, p, p]
        lib.taubin_adjacency.restype = i
        lib.taubin_pass.argtypes = [i, p, p, p, p, p, p, p, p, ctypes.c_double]
        lib.taubin_pass.restype = None
        _lib = lib
    return _lib


def _ptr(a):
    return None if a is None else a.ctypes.data


def adjacency(triangles: np.ndarray, vertex_count: int) -> tuple[np.ndarray, np.ndarray]:
    """CSR neighbour lists (offsets, neighbours) in Open3D's adjacency_list_ iteration order."""
    tri = np.ascontiguousarray(triangles, np.int32)
    offsets = np.empty(vertex_count + 1, np.int64)
    neighbours = np.empty(6 * len(tri), np.int32)
    used = _library().taubin_adjacency(_ptr(tri), len(tri), vertex_count, _ptr(offsets), _ptr(neighbours))
    del tri
    return offsets, neighbours[:used].copy()


def filter_smooth_taubin(
    mesh, number_of_iterations: int = 1, lambda_filter: float = 0.5, mu: float = -0.53, normals: bool = True
):
    """Open3D's mesh.filter_smooth_taubin(...) (scope All) applied in place; returns the mesh.

    normals=False leaves the vertex normals as they are (for a caller about to recompute them), which saves their
    two passes per iteration and their buffers; positions and colours are unchanged by it."""
    lib = _library()
    vertices = np.asarray(mesh.vertices)
    offsets, neighbours = adjacency(np.asarray(mesh.triangles), len(vertices))
    attributes = []
    if normals and mesh.has_vertex_normals():
        attributes.append(np.asarray(mesh.vertex_normals))
    if mesh.has_vertex_colors():
        attributes.append(np.asarray(mesh.vertex_colors))
    current = [np.ascontiguousarray(vertices, np.float64)] + [np.ascontiguousarray(a, np.float64) for a in attributes]
    spare = [np.empty_like(a) for a in current]

    def run(factor):
        b = (current[1], spare[1]) if len(current) > 1 else (None, None)
        c = (current[2], spare[2]) if len(current) > 2 else (None, None)
        lib.taubin_pass(
            len(vertices),
            _ptr(offsets),
            _ptr(neighbours),
            _ptr(current[0]),
            _ptr(spare[0]),
            _ptr(b[0]),
            _ptr(b[1]),
            _ptr(c[0]),
            _ptr(c[1]),
            float(factor),
        )
        current[:], spare[:] = spare[:], current[:]

    for _ in range(number_of_iterations):
        run(lambda_filter)
        run(mu)
    del spare
    vertices[:] = current[0]
    for target, value in zip(attributes, current[1:]):
        target[:] = value
    return mesh
