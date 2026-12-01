import numpy as np

from recon.depth.specular_objects import hull_mask, rim_of


def test_the_rim_is_a_ring_outside_the_mask_where_there_is_depth():
    mask = np.zeros((40, 40), bool)
    mask[15:25, 15:25] = True
    depth = np.ones((40, 40), np.float32)
    depth[:, :18] = 0
    rim = rim_of(mask, depth, ring=3)
    assert not (rim & mask).any() and rim[14, 20] and not rim[20, 13]


def test_the_hull_of_projected_points_fills_the_inside():
    points = np.array([[5.0, 5], [30, 5], [30, 20], [5, 20]])
    m = hull_mask(points, (32, 40))
    assert m[12, 17] and not m[25, 35]
