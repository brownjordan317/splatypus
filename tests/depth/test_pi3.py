import numpy as np

from recon.depth.multiview.pi3 import centre_scale, interleaved_groups, model_grid


def test_groups_cover_every_frame_once_and_span_the_capture():
    groups = interleaved_groups(251, 84)
    assert len(groups) == 3 and max(map(len, groups)) <= 84
    assert sorted(i for g in groups for i in g) == list(range(251))
    assert all(g[-1] - g[0] > 240 for g in groups)
    assert interleaved_groups(49, 84) == [list(range(49))]


def test_scale_is_recovered_through_a_rotation_and_shift():
    theirs = np.random.default_rng(0).normal(size=(30, 3))
    rotation = np.array([[0, -1.0, 0], [1, 0, 0], [0, 0, 1]])
    scale, residual = centre_scale(2.5 * theirs @ rotation.T + np.array([3.0, -1, 7]), theirs)
    assert abs(scale - 2.5) < 1e-6 and residual < 1e-6


def test_the_input_grid_is_in_multiples_of_14_within_the_pixel_budget():
    w, h = model_grid(1920, 1080)
    assert w % 14 == 0 and h % 14 == 0 and w * h <= 255000


def test_consecutive_and_reversed_runs_cover_every_frame_in_order():
    from recon.depth.multiview.pi3 import ordered_groups

    runs = ordered_groups(251, 84, 'consecutive')
    assert sorted({i for r in runs for i in r}) == list(range(251))
    assert all(r == sorted(r) and r[-1] - r[0] == len(r) - 1 for r in runs)
    back = ordered_groups(251, 84, 'reversed')
    assert [r[::-1] for r in back] == runs
