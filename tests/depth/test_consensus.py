import numpy as np
import torch

from recon.depth.consensus import camera_normals, pooled_keep, scaled_keys, view_votes, voxel_keys

K = torch.tensor([[50.0, 0, 32], [0, 50, 24], [0, 0, 1]])
I = torch.eye(3)
Z = torch.zeros(3)


def test_a_view_that_agrees_supports_and_one_that_saw_past_violates():
    points, normals = torch.tensor([[0, 0, 1.0]]), torch.tensor([[0, 0, -1.0]])
    support, violation = view_votes(points, normals, torch.ones(48, 64), K, I, Z, 0.01)
    assert support.item() > 0.99 and violation.item() < 0.01
    support, violation = view_votes(points, normals, torch.full((48, 64), 2.0), K, I, Z, 0.01)
    assert support.item() < 0.01 and violation.item() > 0.99


def test_an_occluded_or_back_facing_view_has_no_say():
    points = torch.tensor([[0, 0, 1.0]])
    # the view observed something nearer: occluded
    support, violation = view_votes(points, torch.tensor([[0, 0, -1.0]]), torch.full((48, 64), 0.5), K, I, Z, 0.01)
    assert support.item() < 0.01 and violation.item() == 0
    # the surface faces away from the view
    support, violation = view_votes(points, torch.tensor([[0, 0, 1.0]]), torch.full((48, 64), 2.0), K, I, Z, 0.01)
    assert support.item() == 0 and violation.item() == 0


def test_a_grazing_view_counts_for_little():
    points = torch.tensor([[0, 0, 1.0]])
    square = view_votes(points, torch.tensor([[0, 0, -1.0]]), torch.full((48, 64), 2.0), K, I, Z, 0.01)[1].item()
    grazing = torch.nn.functional.normalize(torch.tensor([[1.0, 0, -0.1]]), dim=1)
    glance = view_votes(points, grazing, torch.full((48, 64), 2.0), K, I, Z, 0.01)[1].item()
    assert glance < 0.15 * square


def test_normals_of_a_flat_wall_face_the_camera():
    normal = camera_normals(torch.ones(48, 64), K)[24, 32]
    assert torch.allclose(normal, torch.tensor([0, 0, -1.0]), atol=1e-3)


def test_one_decision_per_voxel_outweighs_a_lone_bad_pixel():
    points = np.array([[0.01, 0, 0], [0.02, 0, 0], [0.03, 0, 0], [5.01, 0, 0]])
    keys = voxel_keys(points, np.array([-1.0, -1, -1]), 0.5)
    assert keys[0] == keys[1] == keys[2] != keys[3]
    # one pixel of the first voxel is voted out alone, but the patch's total support keeps it
    unique, keep = pooled_keep(keys, np.array([3.0, 3, 0, 0]), np.array([0.0, 0, 4, 5]))
    assert keep[np.searchsorted(unique, keys[2])]
    assert not keep[np.searchsorted(unique, keys[3])]


def test_patches_of_different_levels_never_pool():          # scaled_keys is used by recon.depth.specular_objects
    points = np.array([[.1, .1, .1], [.1, .1, .1]])
    keys = scaled_keys(points, np.zeros(3), .05, np.array([0, 1]))
    assert keys[0] != keys[1]
