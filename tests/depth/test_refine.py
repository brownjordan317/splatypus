import numpy as np
import torch

from recon.depth.judge.refine import RefineNet, boundaries, upsample_grid


def test_an_untrained_head_returns_the_coarse_choice():
    torch.manual_seed(0)
    B, C, H, W = 1, 3, 16, 20
    probability = torch.softmax(torch.randn(B, C + 1, H, W), 1)
    depth = 1 + .01 * torch.rand(B, C, H, W)
    depth[:, 2, :, :5] = 0                                   # one candidate missing in part of the frame
    probability[:, 2, :, :5] = 0
    probability = probability / probability.sum(1, keepdim=True)
    out = RefineNet()(probability, depth, torch.rand(B, 3, 2 * H, 2 * W), torch.ones(B, H, W, dtype=torch.bool))
    assert torch.allclose(out, probability, atol=1e-4)
    assert (out[:, 2, :, :5] == 0).all()


def test_upsampling_lands_on_the_grid_pixels():
    grid = torch.arange(12.).reshape(1, 1, 3, 4)
    up = upsample_grid(grid, 4, 11, 15)
    assert up.shape == (1, 1, 11, 15)
    assert torch.equal(up[0, 0, ::4, ::4], grid[0, 0])
    assert torch.equal(up[0, 0, :, -1], up[0, 0, :, -3])        # repeated past the last grid pixel


def test_boundaries_mark_silhouettes_and_steps_only():
    depth = np.zeros((10, 10), np.float32)
    depth[2:8, 2:8] = 1
    depth[2:8, 5:8] = 1.1                                     # a 10% step inside the object
    edge = boundaries(depth)
    assert edge[2, 4] and edge[4, 1] and edge[4, 4] and edge[4, 5]
    assert not edge[4, 3] and not edge[0, 0]
