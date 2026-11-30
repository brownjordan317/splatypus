import torch

from recon.depth.anchor import anchor_frame


def _setup():
    K = torch.tensor([[10., 0, 4.5], [0, 10., 4.5], [0, 0, 1]])
    pose = (torch.eye(3), torch.zeros(3))
    return K, pose


def test_pixels_inside_their_own_evidence_are_kept_without_votes():
    K, pose = _setup()
    depth = torch.full((10, 10), 5.)
    evidence = torch.full((10, 10), 5.)
    out, report = anchor_frame(depth, evidence, K, pose, [], .01)
    assert torch.equal(out, depth) and report['outside_evidence'] == 0


def test_fitted_depth_no_view_has_evidence_for_is_dropped():
    K, pose = _setup()
    depth = torch.full((10, 10), 5.)
    evidence = torch.zeros(10, 10)                       # sky: nothing matched here or anywhere
    other = (torch.zeros(10, 10), K, *pose)
    out, report = anchor_frame(depth, evidence, K, pose, [other], .01)
    assert (out == 0).all() and report['rejected_pixels'] == 100


def test_fitted_depth_another_view_matched_is_kept_and_seen_through_depth_is_dropped():
    K, pose = _setup()
    depth = torch.full((10, 10), 5.)
    evidence = torch.zeros(10, 10)
    agrees = (torch.full((10, 10), 5.02), K, *pose)      # within 1%: support
    farther = (torch.full((10, 10), 8.), K, *pose)       # sees through
    out, _ = anchor_frame(depth, evidence, K, pose, [agrees], .01)
    assert (out == 5.).all()
    out, _ = anchor_frame(depth, evidence, K, pose, [agrees, farther, farther], .01)
    assert (out == 0).all()
