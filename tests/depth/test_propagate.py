import numpy as np
import pytest

torch = pytest.importorskip('torch')

from recon.depth.multiview.propagate import (
    Search,
    agreement,
    plane_cost,
    plane_cost_torch,
    rays,
    resize_depth,
    view_matrices,
)

SIZE = 96
K = np.array([[80.0, 0, 47.5], [0, 80.0, 47.5], [0, 0, 1]])


def scene(device='cpu'):
    """A textured wall at depth 2 seen by three cameras side by side."""
    rng = np.random.default_rng(0)
    texture = rng.uniform(0, 255, (400, 400)).astype(np.float32)
    import cv2

    texture = cv2.GaussianBlur(texture, (0, 0), 1.2) * 3

    def view(tx):
        v, u = np.mgrid[:SIZE, :SIZE].astype(np.float32)
        wall_x = (u - K[0, 2]) / K[0, 0] * 2 - tx
        wall_y = (v - K[1, 2]) / K[1, 1] * 2
        return cv2.remap(
            texture, (wall_x * 80 + 200).astype(np.float32), (wall_y * 80 + 200).astype(np.float32), cv2.INTER_LINEAR
        )

    shifts = (0.0, 0.3, -0.3)
    images = torch.as_tensor(np.stack([view(s) for s in shifts]), device=device)
    R, t = np.eye(3), np.zeros(3)
    matrices = np.stack([view_matrices(K, R, t, K, R, np.array([s, 0, 0])) for s in shifts[1:]])
    return images, torch.as_tensor(matrices, device=device)


def wall(depth, device='cpu'):
    normal = torch.zeros(SIZE, SIZE, 3, device=device)
    normal[..., 2] = -1
    return normal, torch.full((SIZE, SIZE), -float(depth), device=device)


def test_the_true_plane_costs_least():
    images, matrices = scene()
    middle = slice(25, 70)
    right = plane_cost_torch(images[0], images[1:], matrices, K, *wall(2.0), 2, 2)[middle, middle].mean()
    wrong = plane_cost_torch(images[0], images[1:], matrices, K, *wall(2.4), 2, 2)[middle, middle].mean()
    assert right < 0.1 < wrong


def test_a_good_plane_spreads_to_pixels_that_started_wrong():
    torch.manual_seed(0)
    images, matrices = scene()
    search = Search(images[0], images[1:], matrices, K, 2)
    search.args = (*search.args,)
    depth = torch.full((SIZE, SIZE), 2.5)
    depth[44:52, 44:52] = 2.0
    normal = wall(2.0)[0]
    costs = lambda n, c: plane_cost_torch(images[0], images[1:], matrices, K, n, c, 2, 2)
    import recon.depth.multiview.propagate as module

    original, module.plane_cost = module.plane_cost, lambda *a, **k: plane_cost_torch(*a[:6], a[6], 2)
    try:
        search.offer_depth(depth, normal)
        for distance in (1, 4, 16, 1):
            search.iterate(distance, 0.01, 0.05)
    finally:
        module.plane_cost = original
    assert (search.depth[25:70, 25:70] - 2).abs().median() < 0.02


def test_agreement_counts_views_that_see_the_same_point():
    depth = torch.full((SIZE, SIZE), 2.0)
    pose = (torch.eye(3), torch.zeros(3))
    count = agreement(depth, [depth, depth * 1.5], K, pose, [pose, pose], 0.01)
    assert count.min() == 1


def test_resize_needs_half_the_cell_valid():
    depth = torch.tensor([[2.0, 2.0], [0.0, 0.0]])
    assert resize_depth(depth, (1, 1)).item() == 2
    assert resize_depth(torch.tensor([[2.0, 0.0], [0.0, 0.0]]), (1, 1)).item() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a GPU')
def test_the_kernel_matches_the_plain_version():
    triton = pytest.importorskip('triton')
    images, matrices = scene('cuda')
    extra = torch.cat((matrices, matrices.flip(0)))
    sources = torch.cat((images[1:], images[1:].flip(0))).contiguous()
    normal, offset = wall(2.05, 'cuda')
    fast = plane_cost(images[0], sources, extra, K, normal, offset, 2)
    plain = plane_cost_torch(images[0], sources, extra, K, normal, offset, 2, 3)
    assert (fast - plain).abs()[12:-12, 12:-12].max() < 1e-2


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a GPU')
def test_the_bilateral_kernel_matches_the_plain_version():
    pytest.importorskip('triton')
    images, matrices = scene('cuda')
    extra = torch.cat((matrices, matrices.flip(0)))
    sources = torch.cat((images[1:], images[1:].flip(0))).contiguous()
    normal, offset = wall(2.05, 'cuda')
    fast = plane_cost(images[0], sources, extra, K, normal, offset, 2, bilateral=20.0)
    plain = plane_cost_torch(images[0], sources, extra, K, normal, offset, 2, 3, 20.0)
    # windows the weights leave with almost one sample are ill-conditioned, and round differently in each version
    assert torch.quantile((fast - plain).abs()[12:-12, 12:-12].flatten(), 0.99) < 1e-2


def test_bilateral_weights_still_find_the_true_plane():
    images, matrices = scene()
    middle = slice(25, 70)
    right = plane_cost_torch(images[0], images[1:], matrices, K, *wall(2.0), 2, 2, 20.0)[middle, middle].mean()
    wrong = plane_cost_torch(images[0], images[1:], matrices, K, *wall(2.4), 2, 2, 20.0)[middle, middle].mean()
    assert right < 0.15 < wrong
