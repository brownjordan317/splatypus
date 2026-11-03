"""Tiling helpers of the TSDF stage."""
import numpy as np

from recon.surface.tsdf import block_corners, frame_blocks, frame_extent, tile_block_counts, tile_boxes


def test_tile_boxes_partition_the_volume_without_gaps_or_overlap():
    bounds = np.array([[0., 0., 0.], [2., 4., 6.]])
    boxes = tile_boxes(bounds, 2)
    assert len(boxes) == 8
    volume = sum(float(np.prod(box[1] - box[0])) for box in boxes)
    assert np.isclose(volume, float(np.prod(bounds[1] - bounds[0])))
    assert np.allclose(np.min([b[0] for b in boxes], axis=0), bounds[0])
    assert np.allclose(np.max([b[1] for b in boxes], axis=0), bounds[1])
    assert len({tuple(np.round(box[0], 6)) for box in boxes}) == 8      # distinct corners, so no overlap


def test_tile_boxes_of_one_split_is_the_whole_box():
    bounds = np.array([[-1., -2., -3.], [1., 2., 3.]])
    (box,) = tile_boxes(bounds, 1)
    assert np.allclose(box, bounds)


def test_frame_extent_covers_the_back_projected_surface():
    K = np.array([[50., 0, 16], [0, 50., 12], [0, 0, 1.]])
    depth = np.full((24, 32), 3., dtype='float32')
    extent = frame_extent(depth, K, np.eye(3), np.array([1., 2., 3.]), stride=1)
    assert extent is not None
    assert np.allclose(extent[0][2], 6.) and np.allclose(extent[1][2], 6.)     # the plane sits at z = 3 + 3
    assert extent[0][0] < 1. < extent[1][0]                                    # spans the camera centre in x
    assert np.all(extent[1] - extent[0] >= 0)


def test_frame_extent_is_none_without_valid_depth():
    K = np.eye(3)
    assert frame_extent(np.zeros((8, 8), dtype='float32'), K, np.eye(3), np.zeros(3)) is None


def test_block_corners_invert_the_key_packing_including_negative_coordinates():
    K = np.array([[50., 0, 16], [0, 50., 12], [0, 0, 1.]])
    depth = np.full((24, 32), 3., dtype='float32')
    centre = np.array([-1.3, 0.4, -7.])
    keys = frame_blocks(depth, depth > 0, K, np.eye(3), centre, .25, .1, stride=1)
    corners = block_corners(keys, .25)
    assert np.allclose(corners / .25, np.round(corners / .25))                 # on the block lattice
    assert corners[:, 2].min() < -4. + .1 and corners[:, 2].max() + .25 > -4.   # the plane at z = -7 + 3


def test_tile_block_counts_follow_where_the_surface_is():
    # 90 blocks crowded into one corner of the box and 10 in the opposite one: an equal share per tile
    # would give each of the 8 tiles 12.5, far short of the busy tile's 90.
    corners = np.concatenate([np.full((90, 3), .1), np.full((10, 3), 1.8)])
    boxes = tile_boxes(np.array([[0., 0, 0], [2., 2, 2]]), 2)
    counts = tile_block_counts(corners, boxes, .05)
    assert counts.max() == 90 and counts.sum() == 100
