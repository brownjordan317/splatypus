"""Missing depth must not look like a measured depth discontinuity."""
import numpy as np

from recon.surface.tsdf import depth_validity, frame_blocks


def test_missing_neighbor_does_not_reject_flat_surface():
    depth = np.full((15, 15), 2., np.float32)
    depth[7, 7] = 0
    valid = depth_validity(depth, .5, 30., .03)
    assert not valid[7, 7]
    assert valid[6:9, 6:9].sum() == 8


def test_actual_depth_step_is_rejected():
    depth = np.full((15, 15), 2., np.float32)
    depth[:, 8:] = 3.
    valid = depth_validity(depth, .5, 30., .03)
    assert not valid[7, 7]
    assert not valid[7, 8]
    assert valid[7, 3]
    assert valid[7, 12]


def test_frame_blocks_cover_every_surface_block_and_truncation_band():
    depth = np.ones((64, 64), np.float32)
    K = np.array([[100., 0, 32], [0, 100., 32], [0, 0, 1]])
    keys = frame_blocks(depth, depth > 0, K, np.eye(3), np.zeros(3),
                        block_size=.1, truncation=.02, stride=1)
    # The plane z=1 spans x,y in [-0.32, 0.31]; widened by the 0.02 truncation
    # band that is [-0.34, 0.33], 8x8 block columns. Along z the band crosses
    # the 0.9..1.0 / 1.0..1.1 block boundary, so two layers.
    assert len(keys) == 8 * 8 * 2
    assert len(np.unique(keys)) == len(keys)


def test_camera_bounds_is_a_cube_around_the_cameras():
    from recon.surface.tsdf import camera_bounds
    centres = np.array([[0., 0., 0.], [2., 0., 0.], [1., 1., 0.]])
    box = camera_bounds(centres, 1.1)
    middle = centres.mean(0)
    half = 1.1 * np.linalg.norm(centres - middle, axis=1).max()
    assert np.allclose(box, [middle - half, middle + half])
    assert np.all((centres >= box[0]) & (centres <= box[1]))



def test_surface_footprints_keep_the_best_view_of_each_cell():
    from recon.surface.tsdf import surface_footprints, tile_voxels
    K = np.array([[100., 0, 4], [0, 100., 4], [0, 0, 1]])
    R = np.eye(3)
    near = np.full((9, 9), 2.)                       # the same wall seen from 2 and from 4 units away
    far = np.full((9, 9), 4.)
    c, sizes = surface_footprints([(near, K, R, np.zeros(3)), (far, K, R, np.array([0., 0, -2]))], cell=1., stride=1)
    assert np.allclose(sizes, 2. / 100)              # every wall cell keeps the near view's footprint
    from recon.surface.tsdf import tile_boxes
    centres = np.array([[-5., -5, 5], [-4., -5, 6], [5., 5, 25]])
    footprints = np.array([.02, .04, .2])
    bounds = np.array([[-10., -10, 0], [10, 10, 40]])
    voxels = tile_voxels(centres, footprints, bounds, 2, .5, fallback=1.)
    boxes = tile_boxes(bounds, 2)
    assert np.all((centres[0] >= boxes[0][0]) & (centres[0] < boxes[0][1])) and np.isclose(voxels[0], .5 * .03)
    assert np.all((centres[2] >= boxes[7][0]) & (centres[2] < boxes[7][1])) and np.isclose(voxels[7], .5 * .2)
    assert voxels[1:7] == [1.] * 6
    assert np.isclose(tile_voxels(c, sizes, None, 1, .5, 1.)[0], .5 * 2 / 100)


def test_voxel_noise_coarsens_only_cells_whose_views_disagree():
    from recon.surface.tsdf import surface_footprints
    K = np.array([[100., 0, 8], [0, 100., 8], [0, 0, 1]])
    R = np.eye(3)
    rng = np.random.default_rng(0)
    flat = [(np.full((16, 16), 2.5), K, R, np.zeros(3)) for _ in range(4)]   # inside one cell layer
    noisy = [(2.5 + rng.normal(0, .05, (16, 16)), K, R, np.zeros(3)) for _ in range(4)]
    _, plain = surface_footprints(flat, cell=1., stride=1, noise=True)
    assert np.allclose(plain, 2.5 / 100)                         # agreeing views: the footprint alone
    _, rough = surface_footprints(noisy, cell=1., stride=1, noise=True)
    assert abs(np.median(rough) - 2 * .05 / 4 / .5) < .015        # voxel (x NYQUIST) = 2 sigma / 4: band holds +-2 sigma
    _, off = surface_footprints(noisy, cell=1., stride=1)
    assert np.median(off) < .03                                  # without the option, unchanged


def test_adaptive_tiles_split_only_where_the_grid_is_fine():
    from recon.surface.tsdf import adaptive_tiles
    rng = np.random.default_rng(0)
    bounds = np.array([[0., 0, 0], [8, 8, 8]])
    near = rng.uniform(0, 1, (4000, 3))                 # a closely photographed corner: fine footprints, many blocks
    far = rng.uniform(4, 8, (400, 3))
    corners = np.concatenate([near, far])
    cells = (corners + .01, np.concatenate([np.full(len(near), .01), np.full(len(far), .1)]))
    boxes, voxels, capacity, _ = adaptive_tiles(bounds, corners, .16, cells, .5, 1., max_blocks=20000, floor=10)
    assert len(boxes) > 1 and max(capacity) <= 20000
    assert np.isclose(min(voxels), .005) and max(voxels) >= .05
    volumes = {float(np.prod(b[1] - b[0])) for b in boxes}
    assert len(volumes) > 1                             # tiles of different sizes, not a uniform grid


def test_band_scatter_widens_the_band_only_where_single_views_disagree():
    from recon.surface.tsdf import adaptive_tiles, surface_footprints
    K = np.array([[100., 0, 8], [0, 100., 8], [0, 0, 1]])
    rng = np.random.default_rng(0)
    noisy = [(2.5 + rng.normal(0, .05, (16, 16)), K, np.eye(3), np.zeros(3)) for _ in range(4)]
    _, _, spread = surface_footprints(noisy, cell=1., stride=1, scatter=True)
    assert abs(np.median(spread) - .05) < .01                    # one view's scatter, not divided by sqrt(frames)
    bounds = np.array([[0., 0, 0], [8, 8, 8]])
    centres = np.array([[1., 1, 1], [7., 7, 7]])
    corners = np.array([[1., 1, 1], [7., 7, 7]])
    calm = (centres, np.full(2, .01), np.zeros(2))
    rough = (centres, np.full(2, .01), np.full(2, .05))
    _, voxels, cap_calm, bands_calm = adaptive_tiles(bounds, corners, .16, calm, .5, 1., max_blocks=10 ** 9, floor=1)
    _, _, cap_rough, bands_rough = adaptive_tiles(bounds, corners, .16, rough, .5, 1., max_blocks=10 ** 9, floor=1)
    assert np.isclose(bands_calm[0], 4 * voxels[0])            # never below the default 4 voxels
    assert np.isclose(bands_rough[0], .1)                       # 2 x the single-view scatter
    assert cap_rough[0] > cap_calm[0]                           # a wider band reserves more blocks


def test_ray_spread_reads_glancing_scatter_along_the_ray():
    from recon.surface.tsdf import ray_spread
    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 1, (4000, 2))
    points = np.column_stack((xy, rng.normal(0, .01, len(xy))))          # plane z = 0, 1 cm scatter across it
    owners = np.arange(len(points)) % 4
    steep = np.radians(80)
    cameras = points + np.array([np.sin(steep), 0, np.cos(steep)]) * 10    # every ray 80 degrees off the normal
    glancing = ray_spread(points, cameras, owners, np.zeros(len(points), np.int64), 1)[0]
    frontal = ray_spread(points, points + np.array([0, 0, 10.]), owners, np.zeros(len(points), np.int64), 1)[0]
    assert abs(frontal - .01) < .002
    assert abs(glancing - .01 / np.cos(steep)) < .01                     # about 5.8 cm along the glancing rays


def test_octants_tile_the_box_exactly():
    from recon.surface.tsdf import octants
    box = np.array([[0., -1, 2], [4, 1, 6]])
    parts = octants(box)
    assert len(parts) == 8
    assert np.isclose(sum(np.prod(b[1] - b[0]) for b in parts), np.prod(box[1] - box[0]))
    assert np.allclose(np.min([b[0] for b in parts], 0), box[0]) and np.allclose(np.max([b[1] for b in parts], 0), box[1])


def test_vertex_density_follows_the_tile_box_holding_each_vertex():
    from recon.surface.tsdf import vertex_density
    boxes = [(np.array([[0., 0, 0], [1, 1, 1]]), 4.), (np.array([[1., 0, 0], [2, 1, 1]]), 1.)]
    v = np.array([[.5, .5, .5], [1.5, .5, .5], [1., .5, .5], [5., 5, 5]])
    assert vertex_density(v, boxes).tolist() == [4., 1., 4., 4.]      # shared face: first box; outside: median
    assert vertex_density(v, [(None, 3.)]).tolist() == [3.] * 4


def test_frame_cells_hold_every_depth_point():
    import numpy as np
    from recon.surface.tsdf import frame_cells
    rng = np.random.default_rng(0)
    depth = rng.uniform(1, 5, (40, 60)).astype(np.float32)
    depth[rng.random((40, 60)) < .3] = 0
    K = np.array([[50., 0, 30], [0, 50., 20], [0, 0, 1]])
    rotation, center, origin, cell = np.eye(3), np.array([.3, -.2, .1]), np.array([-4., -4., -1.]), .25
    cells = frame_cells(depth, K, rotation, center, origin, cell)
    v, u = np.nonzero(depth > 0)
    z = depth[v, u].astype('float64')
    world = np.column_stack(((u - 30) * z / 50, (v - 20) * z / 50, z)) + center
    expected = np.unique(np.floor((world - origin) / cell).astype(np.int32), axis=0)
    assert np.array_equal(cells, expected)


def test_clip_piece_keeps_what_open3d_crop_keeps():
    import numpy as np
    import open3d as o3d
    from recon.surface.tsdf import clip_piece
    mesh = o3d.geometry.TriangleMesh.create_sphere(1., 40)
    mesh.vertex_colors = o3d.utility.Vector3dVector(np.random.default_rng(0).random((len(mesh.vertices), 3)))
    box = np.array([[-.3, -2, -.5], [2, .4, 2]])
    cropped = mesh.crop(o3d.geometry.AxisAlignedBoundingBox(box[0], box[1]))
    v, f, c = clip_piece(np.asarray(mesh.vertices, np.float32), np.asarray(mesh.triangles, np.int32),
                         np.asarray(mesh.vertex_colors, np.float32), box)
    ours = np.sort(np.sort(v[f].reshape(len(f), -1), 1), 0)
    theirs = np.asarray(cropped.vertices, np.float32)[np.asarray(cropped.triangles)]
    theirs = np.sort(np.sort(theirs.reshape(len(theirs), -1), 1), 0)
    assert np.array_equal(ours, theirs)


def test_vertex_normals_match_open3d():
    import numpy as np
    import open3d as o3d
    from recon.surface.tsdf import vertex_normals
    mesh = o3d.geometry.TriangleMesh.create_torus()
    v, f = np.asarray(mesh.vertices, np.float32), np.asarray(mesh.triangles, np.int32)
    mesh.compute_vertex_normals()
    assert np.allclose(vertex_normals(v, f, chunk=97), np.asarray(mesh.vertex_normals), atol=1e-5)


def _cuda():
    try:
        import torch
        return torch if torch.cuda.is_available() else None
    except ImportError:
        return None


def test_gpu_clip_matches_cpu_clip():
    import pytest
    torch = _cuda()
    if torch is None:
        pytest.skip('no CUDA')
    from recon.surface.tsdf import clip_piece, clip_piece_gpu
    rng = np.random.default_rng(0)
    box = np.array([[-.3, -.2, -.1], [.4, .5, .25]])
    vertices = rng.uniform(-1, 1, (20000, 3)).astype(np.float32)
    vertices[:300] = box[0].astype(np.float32)          # on the bounds (as float32, so just in or out)
    vertices[300:600] = box[1].astype(np.float32)
    triangles = rng.integers(0, len(vertices), (60000, 3)).astype(np.int32)
    colours = rng.uniform(0, 1, (len(vertices), 3)).astype(np.float32)
    colours[:50] = (np.arange(150).reshape(50, 3) + .5) / 255            # exact halves: round to even
    cpu = clip_piece(vertices, triangles, colours, box)
    gpu = clip_piece_gpu(torch.from_numpy(vertices).cuda(), torch.from_numpy(triangles).cuda(),
                         torch.from_numpy(colours).cuda(), box)
    for x, y in zip(cpu, gpu):
        assert x.dtype == y.dtype and np.array_equal(x, y)
    assert clip_piece_gpu(torch.from_numpy(vertices).cuda(), torch.from_numpy(triangles).cuda(), None, box)[2].sum() == 0


def test_gpu_block_filter_and_colour_levels_match_cpu():
    import pytest
    torch = _cuda()
    if torch is None:
        pytest.skip('no CUDA')
    from recon.surface.tsdf import COLOUR_LEVELS, blocks_in_box_gpu
    keys = np.random.default_rng(1).integers(-400, 400, (50000, 3)).astype(np.int32)
    size, box = 0.0137 * 16, np.array([[-1.3, -2.0, -.7], [2.1, 1.0, 3.3]])
    corner = keys * size
    cpu = np.all((corner + size >= box[0]) & (corner <= box[1]), axis=1)
    assert np.array_equal(cpu, blocks_in_box_gpu(torch.from_numpy(keys).cuda(), size, box).cpu().numpy())
    image = np.random.default_rng(2).integers(0, 256, (67, 120, 3)).astype(np.uint8)
    widened = torch.from_numpy(COLOUR_LEVELS).cuda()[torch.from_numpy(image).cuda().long()].cpu().numpy()
    assert np.array_equal(widened, image.astype('float32') / 255.)


def test_centroid_seams_give_every_crossing_triangle_one_owner():
    """With --seams centroid, two tiles that split a surface keep every triangle exactly once, including those that
    cross the border, which the inside rule drops from both (the tiling lines)."""
    import open3d as o3d
    from recon.surface.tsdf import clip_piece
    mesh = o3d.geometry.TriangleMesh.create_sphere(1, 40)
    vertices, triangles = np.asarray(mesh.vertices, np.float32), np.asarray(mesh.triangles, np.int32)
    outer = np.array([[-1.5, -1.5, -1.5], [1.5, 1.5, 1.5]])
    left, right = np.array([[-1.5, -1.5, -1.5], [.1, 1.5, 1.5]]), np.array([[.1, -1.5, -1.5], [1.5, 1.5, 1.5]])
    owned = [clip_piece(vertices, triangles, None, box, outer)[1] for box in (left, right)]
    assert len(owned[0]) + len(owned[1]) == len(triangles)
    inside = [clip_piece(vertices, triangles, None, box)[1] for box in (left, right)]
    assert len(inside[0]) + len(inside[1]) < len(triangles)          # the strip the inside rule leaves


def test_centroid_seams_gpu_matches_cpu():
    import pytest
    import torch
    if not torch.cuda.is_available():
        pytest.skip('needs CUDA')
    import open3d as o3d
    from recon.surface.tsdf import clip_piece, clip_piece_gpu
    mesh = o3d.geometry.TriangleMesh.create_sphere(1, 40)
    vertices, triangles = np.asarray(mesh.vertices, np.float32), np.asarray(mesh.triangles, np.int32)
    colours = np.random.default_rng(0).random((len(vertices), 3)).astype(np.float32)
    outer = np.array([[-1.5, -1.5, -1.5], [1.5, 1.5, 1.5]])
    for box in (np.array([[-1.5, -1.5, -1.5], [.1, 1.5, 1.5]]), np.array([[.1, -1.5, -1.5], [1.5, 1.5, 1.5]])):
        cpu = clip_piece(vertices, triangles, colours, box, outer)
        gpu = clip_piece_gpu(torch.from_numpy(vertices).cuda(), torch.from_numpy(triangles).cuda(),
                             torch.from_numpy(colours).cuda(), box, outer)
        assert all((a == b).all() for a, b in zip(cpu, gpu))
