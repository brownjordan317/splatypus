#!/usr/bin/env python3
"""Our own multi-view stereo: slanted planes spread from pixel to pixel, started from the depth we already have.

Each pixel holds a plane (normal n, offset c = n . X in its camera), so a neighbour's plane can be tried at a pixel
unchanged. A plane is scored by NCC of a window against several views under the plane's homography, averaging the best
few so one occluded view does not veto it. Each iteration every pixel tries the planes of pixels at a growing distance and
two random nudges of its own, and keeps whichever scores best. Unlike the plane sweep (recon.depth.fusion.refine),
which searches a narrow band pixel by pixel, a good plane can travel across weak texture.

COLMAP's PatchMatch starts from random depth and needs many iterations. Here the seeds compete instead: every --seeds
source is a hypothesis at every pixel and only what the photos prefer survives, so no source is trusted over another.
A second round starts each frame from its neighbours' results, carried across by projection, the way a stream of
frames can start from the last one. A pixel is kept if enough other views agree with it.

Slanted support planes: Bleyer et al., BMVC 2011. Propagation and random refinement: PatchMatch (Barnes et al., 2009),
Gipuma (Galliani et al., ICCV 2015), COLMAP (Schoenberger et al., ECCV 2016), ACMH (Xu and Tao, CVPR 2019). All
reimplemented from the papers; the Triton kernel is ours.

Output: <frame>_grounded.npy (0 = rejected) on the seeds' grid, and candidate.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from recon.common.colmap import parse_model
from recon.common.progress import bar, done
from recon.depth.fusion.photometric import camera_normals
from recon.depth.fusion.views import covisibility, neighbours

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

WINDOW = 5  # samples per window side
NO_MATCH = 1.0  # the cost of a view that says nothing (NCC of zero)


def view_matrices(
    K: np.ndarray, R: np.ndarray, t: np.ndarray, Ks: np.ndarray, Rs: np.ndarray, ts: np.ndarray
) -> np.ndarray:
    """(12,) A and b such that a pixel p on a plane maps to A p + b s in the other view, s = (n . K^-1 p) / c."""
    relative = Rs @ R.T
    return np.concatenate(((Ks @ relative @ np.linalg.inv(K)).ravel(), Ks @ (ts - relative @ t))).astype(np.float32)


def plane_cost_torch(
    reference: torch.Tensor,
    sources: torch.Tensor,
    matrices: torch.Tensor,
    K: np.ndarray,
    normal: torch.Tensor,
    offset: torch.Tensor,
    step: int,
    best: int,
    bilateral: float = 0.0,
) -> torch.Tensor:
    """Cost (H, W) of each pixel's plane: 1 - NCC, mean of the `best` views. The plain version of the kernel below.

    bilateral > 0 weights each window sample by its grey-level similarity to the centre (Gaussian, this sigma in grey
    levels) and its distance (Gaussian, sigma the window radius), as COLMAP's PatchMatch does, so a window on an
    object's edge is matched mostly on the side the centre pixel belongs to."""
    height, width = reference.shape
    device = reference.device
    v, u = torch.meshgrid(torch.arange(height, device=device), torch.arange(width, device=device), indexing='ij')
    u, v = u.reshape(-1).float(), v.reshape(-1).float()
    side = (torch.arange(WINDOW, device=device).float() - WINDOW // 2) * step
    dy, dx = torch.meshgrid(side, side, indexing='ij')
    x, y = u[:, None] + dx.reshape(-1), v[:, None] + dy.reshape(-1)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    n, c = normal.reshape(-1, 3), offset.reshape(-1)

    def sample(image, px, py):
        grid = torch.stack((px / (width - 1) * 2 - 1, py / (height - 1) * 2 - 1), -1)
        return F.grid_sample(image[None, None], grid[None], align_corners=True, padding_mode='border')[0, 0]

    a = sample(reference, x, y)
    w = torch.ones_like(a)
    if bilateral > 0:
        radius = (WINDOW // 2) * step
        w = torch.exp(
            -((a - a[:, WINDOW * WINDOW // 2 : WINDOW * WINDOW // 2 + 1]) ** 2) / (2 * bilateral**2)
            - (dx.reshape(-1) ** 2 + dy.reshape(-1) ** 2) / (2 * radius**2)
        )
    w = w / w.sum(1, keepdim=True)
    a = a - (w * a).sum(1, keepdim=True)
    spread = (w * a.square()).sum(1).sqrt()
    along = n[:, :1] * (x - cx) / fx + n[:, 1:2] * (y - cy) / fy + n[:, 2:3]
    s = along / c[:, None]
    costs = []
    for image, m in zip(sources, matrices):
        A, b = m[:9].reshape(3, 3), m[9:]
        qx = A[0, 0] * x + A[0, 1] * y + A[0, 2] + b[0] * s
        qy = A[1, 0] * x + A[1, 1] * y + A[1, 2] + b[1] * s
        qz = A[2, 0] * x + A[2, 1] * y + A[2, 2] + b[2] * s
        px, py = qx / qz, qy / qz
        inside = ((qz > 0) & (px >= 0) & (py >= 0) & (px <= width - 1) & (py <= height - 1)).all(1)
        o = sample(image, px, py)
        o = o - (w * o).sum(1, keepdim=True)
        ncc = (w * a * o).sum(1) / (spread * (w * o.square()).sum(1).sqrt() + 1e-3)
        costs.append(torch.where(inside, 1 - ncc, torch.full_like(ncc, NO_MATCH)))
    cost = torch.stack(costs).topk(min(best, len(costs)), dim=0, largest=False).values
    cost = cost.sum(0)
    if len(costs) < best:
        cost = cost + (best - len(costs)) * NO_MATCH
    cost = cost / best
    centre = s[:, WINDOW * WINDOW // 2]
    facing = along[:, WINDOW * WINDOW // 2] < 0
    return torch.where((centre > 0) & facing & (spread > 1), cost, torch.full_like(cost, 2.0)).reshape(height, width)


if triton is not None:

    @triton.jit
    def _plane_cost(
        reference,
        sources,
        matrices,
        normal,
        offset,
        output,
        height,
        width,
        views,
        fx,
        fy,
        cx,
        cy,
        step,
        bilateral,
        BLOCK: tl.constexpr,
        SLOTS: tl.constexpr,
        SIDE: tl.constexpr,
        BILATERAL: tl.constexpr,
    ):
        index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        live = index < height * width
        u = (index % width).to(tl.float32)
        v = (index // width).to(tl.float32)
        slot = tl.arange(0, SLOTS)
        used = slot < SIDE * SIDE
        x = u[:, None] + ((slot % SIDE - SIDE // 2) * step).to(tl.float32)[None, :]
        y = v[:, None] + ((slot // SIDE - SIDE // 2) * step).to(tl.float32)[None, :]
        weight = used[None, :].to(tl.float32) + tl.zeros((BLOCK, SLOTS), tl.float32)
        xi = tl.minimum(tl.maximum(x, 0.0), width - 1.0).to(tl.int32)
        yi = tl.minimum(tl.maximum(y, 0.0), height - 1.0).to(tl.int32)
        a = tl.load(reference + yi * width + xi, mask=live[:, None] & used[None, :], other=0.0)
        if BILATERAL:
            middle = (slot == SIDE * SIDE // 2)[None, :].to(tl.float32)
            centre_value = tl.sum(a * middle, 1)
            ox = ((slot % SIDE - SIDE // 2) * step).to(tl.float32)[None, :]
            oy = ((slot // SIDE - SIDE // 2) * step).to(tl.float32)[None, :]
            radius = (SIDE // 2) * step * 1.0
            weight = weight * tl.exp(
                -(a - centre_value[:, None]) * (a - centre_value[:, None]) / (2 * bilateral * bilateral)
                - (ox * ox + oy * oy) / (2 * radius * radius)
            )
        count = tl.sum(weight, 1)
        mean_a = tl.sum(a * weight, 1) / count
        a = a - mean_a[:, None]
        spread = tl.sqrt(tl.sum(weight * a * a, 1) / count)
        nx = tl.load(normal + index * 3, mask=live, other=0.0)
        ny = tl.load(normal + index * 3 + 1, mask=live, other=0.0)
        nz = tl.load(normal + index * 3 + 2, mask=live, other=1.0)
        c = tl.load(offset + index, mask=live, other=1.0)
        along = nx[:, None] * ((x - cx) / fx) + ny[:, None] * ((y - cy) / fy) + nz[:, None]
        s = along / c[:, None]
        first = tl.full((BLOCK,), 1.0, tl.float32)
        second = first
        third = first
        for view in range(views):
            m = matrices + view * 12
            qx = tl.load(m) * x + tl.load(m + 1) * y + tl.load(m + 2) + tl.load(m + 9) * s
            qy = tl.load(m + 3) * x + tl.load(m + 4) * y + tl.load(m + 5) + tl.load(m + 10) * s
            qz = tl.load(m + 6) * x + tl.load(m + 7) * y + tl.load(m + 8) + tl.load(m + 11) * s
            px = qx / qz
            py = qy / qz
            good = (qz > 0) & (px >= 0) & (py >= 0) & (px <= width - 1.0) & (py <= height - 1.0)
            outside = tl.sum((used[None, :] & (good == 0)).to(tl.int32), 1)
            px = tl.minimum(tl.maximum(px, 0.0), width - 1.0)
            py = tl.minimum(tl.maximum(py, 0.0), height - 1.0)
            x0 = tl.minimum(px.to(tl.int32), width - 2)
            y0 = tl.minimum(py.to(tl.int32), height - 2)
            wx = px - x0.to(tl.float32)
            wy = py - y0.to(tl.float32)
            image = sources + view.to(tl.int64) * height * width
            at = y0 * width + x0
            load = live[:, None] & used[None, :]
            o = (1 - wy) * (
                (1 - wx) * tl.load(image + at, mask=load, other=0.0)
                + wx * tl.load(image + at + 1, mask=load, other=0.0)
            ) + wy * (
                (1 - wx) * tl.load(image + at + width, mask=load, other=0.0)
                + wx * tl.load(image + at + width + 1, mask=load, other=0.0)
            )
            mean_o = tl.sum(o * weight, 1) / count
            o = o - mean_o[:, None]
            ncc = (tl.sum(weight * a * o, 1) / count) / (spread * tl.sqrt(tl.sum(weight * o * o, 1) / count) + 1e-3)
            cost = tl.where(outside == 0, 1 - ncc, 1.0)
            # Keep the three lowest.
            high = tl.maximum(first, cost)
            first = tl.minimum(first, cost)
            low = tl.minimum(second, high)
            high = tl.maximum(second, high)
            second = low
            third = tl.minimum(third, high)
        total = (first + second + third) / 3.0
        centre = SIDE * SIDE // 2
        pick = (slot == centre)[None, :].to(tl.float32)
        along_c = tl.sum(along * pick, 1)
        s_c = tl.sum(s * pick, 1)
        total = tl.where((s_c > 0) & (along_c < 0) & (spread > 1), total, 2.0)
        tl.store(output + index, total, mask=live)


def plane_cost(reference, sources, matrices, K, normal, offset, step, best=3, bilateral=0.0) -> torch.Tensor:
    """Cost of each pixel's plane, on the kernel where it can run. The kernel keeps the three best views."""
    if triton is None or reference.device.type != 'cuda' or best != 3:
        return plane_cost_torch(reference, sources, matrices, K, normal, offset, step, best, bilateral)
    height, width = reference.shape
    output = torch.empty_like(reference)
    block = 64
    _plane_cost[(triton.cdiv(height * width, block),)](
        reference,
        sources,
        matrices,
        normal.contiguous(),
        offset.contiguous(),
        output,
        height,
        width,
        len(sources),
        float(K[0, 0]),
        float(K[1, 1]),
        float(K[0, 2]),
        float(K[1, 2]),
        step,
        float(bilateral),
        BLOCK=block,
        SLOTS=32,
        SIDE=WINDOW,
        BILATERAL=bilateral > 0,
        num_warps=4,
    )
    return output


def rays(K: np.ndarray, height: int, width: int, device) -> torch.Tensor:
    v, u = torch.meshgrid(torch.arange(height, device=device), torch.arange(width, device=device), indexing='ij')
    return torch.stack(
        (
            (u - float(K[0, 2])) / float(K[0, 0]),
            (v - float(K[1, 2])) / float(K[1, 1]),
            torch.ones_like(u, dtype=torch.float32),
        ),
        -1,
    ).float()


def plane_depth(normal: torch.Tensor, offset: torch.Tensor, ray: torch.Tensor) -> torch.Tensor:
    return offset / (normal * ray).sum(-1).clamp(max=-1e-4)


class Search:
    """One frame's planes and their costs."""

    def __init__(self, reference, sources, matrices, K, step, margin=0.0, bilateral=0.0):
        self.args = reference, sources, matrices, K
        self.step = step
        self.margin = margin
        self.bilateral = bilateral
        self.ray = rays(K, *reference.shape, reference.device)
        self.normal = torch.zeros(*reference.shape, 3, device=reference.device)
        self.normal[..., 2] = -1
        self.offset = -torch.ones(reference.shape, device=reference.device)
        self.cost = torch.full(reference.shape, 3.0, device=reference.device)

    def offer(self, normal: torch.Tensor, offset: torch.Tensor, where: torch.Tensor | None = None) -> None:
        """Each pixel takes the offered plane if it scores better."""
        cost = plane_cost(*self.args, normal, offset, self.step, bilateral=self.bilateral)
        take = cost < self.cost - self.margin
        if where is not None:
            take &= where
        self.cost = torch.where(take, cost, self.cost)
        self.offset = torch.where(take, offset, self.offset)
        self.normal = torch.where(take[..., None], normal, self.normal)

    def offer_depth(self, depth: torch.Tensor, normal: torch.Tensor) -> None:
        self.offer(normal, depth * (normal * self.ray).sum(-1), depth > 0)

    def iterate(self, distance: int, depth_noise: float, normal_noise: float) -> None:
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            shift = (dy * distance, dx * distance)
            self.offer(torch.roll(self.normal, shift, (0, 1)), torch.roll(self.offset, shift, (0, 1)))
        for depth_only in (True, False):
            depth = plane_depth(self.normal, self.offset, self.ray)
            normal = (
                self.normal
                if depth_only
                else F.normalize(self.normal + normal_noise * torch.randn_like(self.normal), dim=-1)
            )
            depth = depth * torch.exp(depth_noise * torch.randn_like(depth))
            self.offer(normal, depth * (normal * self.ray).sum(-1))

    @property
    def depth(self) -> torch.Tensor:
        return plane_depth(self.normal, self.offset, self.ray)


def carry(depth: torch.Tensor, K: np.ndarray, world_from_camera, to_camera, Kt: np.ndarray) -> torch.Tensor:
    """Depth of another frame projected into this one, nearest surface winning. 0 where nothing lands."""
    height, width = depth.shape
    ray = rays(K, height, width, depth.device)
    keep = depth > 0
    points = ray[keep] * depth[keep][:, None]
    R, t = world_from_camera
    Rt, tt = to_camera
    moved = (points - t) @ R @ Rt.T + tt
    z = moved[:, 2]
    u = (moved[:, 0] / z * float(Kt[0, 0]) + float(Kt[0, 2])).round().long()
    v = (moved[:, 1] / z * float(Kt[1, 1]) + float(Kt[1, 2])).round().long()
    inside = (z > 0) & (u >= 0) & (v >= 0) & (u < width) & (v < height)
    result = torch.full((height * width,), float('inf'), device=depth.device)
    result.scatter_reduce_(0, v[inside] * width + u[inside], z[inside], 'amin')
    return torch.where(torch.isinf(result), torch.zeros_like(result), result).reshape(height, width)


def agreement(depth: torch.Tensor, others: list[torch.Tensor], K, pose, other_poses, tolerance: float) -> torch.Tensor:
    """How many other views' depth agrees with each pixel's point, within `tolerance` (relative)."""
    height, width = depth.shape
    R, t = pose
    points = (rays(K, height, width, depth.device) * depth[..., None] - t) @ R
    count = torch.zeros_like(depth)
    for other, (Ro, to) in zip(others, other_poses):
        moved = points @ Ro.T + to
        z = moved[..., 2].clamp(min=1e-6)
        u = (moved[..., 0] / z * float(K[0, 0]) + float(K[0, 2])).round().long()
        v = (moved[..., 1] / z * float(K[1, 1]) + float(K[1, 2])).round().long()
        inside = (u >= 0) & (v >= 0) & (u < width) & (v < height)
        seen = other[v.clamp(0, height - 1), u.clamp(0, width - 1)]
        count += (inside & (seen > 0) & ((seen - z).abs() <= tolerance * z)).float()
    return count


def resize_depth(depth: torch.Tensor, shape: tuple[int, int]) -> torch.Tensor:
    """Depth brought to another grid by averaging the valid pixels each cell covers (at least half must be valid)."""
    if tuple(depth.shape) == tuple(shape):
        return depth
    valid = (depth > 0).float()[None, None]
    total = F.interpolate(depth[None, None] * valid, size=shape, mode='area')
    share = F.interpolate(valid, size=shape, mode='area')
    return torch.where(share >= 0.5, total / share.clamp(min=1e-6), torch.zeros_like(total))[0, 0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sequence', type=Path, help='Prepared sequence (frames/), unless --images is given')
    parser.add_argument('--model', type=Path, required=True, help='Registered model (sparse_txt)')
    parser.add_argument(
        '--seeds',
        type=Path,
        nargs='+',
        required=True,
        help='Depth folders (<frame>_grounded.npy) that compete as starts',
    )
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument(
        '--images',
        type=Path,
        help='Read these photos instead (for example the originals); depth comes back to the seeds\' grid',
    )
    parser.add_argument('--sources', type=int, default=6, help='Views a window is matched in; the best three count')
    parser.add_argument('--angle-band', type=float, nargs=2, default=(10.0, 35.0), metavar=('LOW', 'HIGH'))
    parser.add_argument(
        '--neighbour-select',
        choices=('band', 'covisible'),
        default='covisible',
        help='Sources by angle alone, or by angle among the frames sharing the most sparse points '
        '(as the Gaussian pass since 2026-11-15)',
    )
    parser.add_argument('--iterations', type=int, default=6)
    parser.add_argument(
        '--carry-iterations', type=int, default=2, help='Iterations after neighbours\' results are carried in (0 = off)'
    )
    parser.add_argument(
        '--distances', type=int, nargs='+', default=(1, 4, 16), help='How far planes travel, cycled through iterations'
    )
    parser.add_argument('--step', type=int, default=2, help='Pixels between window samples')
    parser.add_argument('--depth-noise', type=float, default=0.02, help='Relative depth nudge, halved each iteration')
    parser.add_argument('--normal-noise', type=float, default=0.3, help='Normal nudge, reduced each iteration')
    parser.add_argument('--max-cost', type=float, default=0.7, help='Pixels costing more are dropped')
    parser.add_argument('--min-agree', type=int, default=2, help='Other views that must agree for a pixel to be kept')
    parser.add_argument('--tolerance', type=float, default=0.01, help='Relative depth agreement between views')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument(
        '--bilateral',
        type=float,
        default=0.0,
        help='Weight window samples by grey-level similarity to the centre '
        '(this sigma, in grey levels) and distance, as COLMAP does; 0 = equal weights',
    )
    parser.add_argument(
        '--hold-out-every',
        type=int,
        default=0,
        help='Leave every Nth frame out, as the Gaussian pass does, so those photos can judge the result independently',
    )
    parser.add_argument('--hold-out-offset', type=int, default=4)
    parser.add_argument(
        '--margin',
        type=float,
        default=0.0,
        help='A plane must beat the current one by this much to replace it: '
        'with many candidates and a noisy score, some wrong plane otherwise wins by chance',
    )
    parser.add_argument(
        '--costs-of',
        type=Path,
        help='Also write the photo cost of this depth (<frame>_other_cost.npy) and of the '
        'result (<frame>_cost.npy) on the seeds\' grid, so another depth can be kept where the photos favour it',
    )
    args = parser.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(args.seed)
    started = time.time()
    intrinsics, _, frames = parse_model(args.model)
    numbers = [f[0] for f in frames]
    Rn, tn = np.stack([f[1] for f in frames]), np.stack([f[2] for f in frames])
    held_out = set(range(args.hold_out_offset, len(frames), args.hold_out_every)) if args.hold_out_every else set()
    shared = covisibility(args.model, numbers) if args.neighbour_select == 'covisible' else None
    near = neighbours(Rn, tn, args.sources + len(held_out), tuple(args.angle_band), shared)
    near = [[j for j in others if j not in held_out][: args.sources] for others in near]
    directory = args.images or args.sequence / 'frames'
    files = {int(path.stem): path for path in directory.iterdir() if path.stem.isdigit()}
    gray = torch.stack(
        [torch.as_tensor(cv2.imread(str(files[n]), cv2.IMREAD_GRAYSCALE), dtype=torch.float32) for n in numbers]
    ).to(device)
    height, width = gray.shape[1:]
    grid = np.load(args.seeds[0] / f'{numbers[0]:08d}_grounded.npy').shape
    scale = np.array([[width / grid[1], 0, 0], [0, height / grid[0], 0], [0, 0, 1.0]])
    Ks = []
    for n in numbers:
        K = scale @ intrinsics[n]
        K[0, 2] = (intrinsics[n][0, 2] + 0.5) * width / grid[1] - 0.5
        K[1, 2] = (intrinsics[n][1, 2] + 0.5) * height / grid[0] - 0.5
        Ks.append(K)
    poses = [
        (torch.as_tensor(R, dtype=torch.float32, device=device), torch.as_tensor(t, dtype=torch.float32, device=device))
        for R, t in zip(Rn, tn)
    ]
    matrices = [
        torch.as_tensor(
            np.stack([view_matrices(Ks[i], Rn[i], tn[i], Ks[j], Rn[j], tn[j]) for j in near[i]]), device=device
        )
        for i in range(len(numbers))
    ]

    def seed_depth(folder: Path, number: int) -> torch.Tensor | None:
        path = folder / f'{number:08d}_grounded.npy'
        if not path.is_file():
            return None
        depth = torch.as_tensor(np.load(path), dtype=torch.float32, device=device)
        depth = F.interpolate(depth[None, None], size=(height, width), mode='nearest')[0, 0]
        return depth

    def normals(depth: torch.Tensor, K) -> torch.Tensor:
        return torch.as_tensor(camera_normals(depth.cpu().numpy(), K), device=device)

    def nudge(search: Search, iterations: int, offset_iteration: int = 0) -> None:
        for k in range(iterations):
            i = k + offset_iteration
            search.iterate(
                args.distances[k % len(args.distances)], args.depth_noise * 0.5**i, args.normal_noise * 0.7**i
            )

    def result(search: Search) -> torch.Tensor:
        return torch.where(search.cost <= args.max_cost, search.depth, torch.zeros_like(search.cost))

    depths, planes = [], []
    with torch.inference_mode():
        for i, number in enumerate(bar(numbers, desc='Plane search', unit='frame')):
            if i in held_out:
                depths.append(torch.zeros(height, width))
                planes.append(None)
                continue
            search = Search(
                gray[i], gray[near[i]].contiguous(), matrices[i], Ks[i], args.step, args.margin, args.bilateral
            )
            for folder in args.seeds:
                depth = seed_depth(folder, number)
                if depth is not None:
                    search.offer_depth(depth, normals(depth, Ks[i]))
            nudge(search, args.iterations)
            depths.append(result(search).cpu())
            planes.append((search.normal.half().cpu(), search.offset.cpu(), search.cost.half().cpu()))
            if args.costs_of:
                args.output_dir.mkdir(parents=True, exist_ok=True)
                other = seed_depth(args.costs_of, number)
                judged = Search(
                    gray[i], gray[near[i]].contiguous(), matrices[i], Ks[i], args.step, bilateral=args.bilateral
                )
                judged.offer_depth(other, normals(other, Ks[i]))
                for name, cost in (('other_cost', judged.cost), ('cost', search.cost)):
                    cost = F.interpolate(cost.clamp(max=2)[None, None], size=grid, mode='area')[0, 0]
                    np.save(args.output_dir / f'{number:08d}_{name}.npy', cost.cpu().numpy().astype(np.float16))
        first_pass = time.time() - started
        if args.carry_iterations:
            updated = []
            for i, number in enumerate(bar(numbers, desc='Carrying across frames', unit='frame')):
                if i in held_out:
                    updated.append(depths[i])
                    continue
                search = Search(
                    gray[i], gray[near[i]].contiguous(), matrices[i], Ks[i], args.step, args.margin, args.bilateral
                )
                search.normal, search.offset, search.cost = (
                    planes[i][0].float().to(device),
                    planes[i][1].to(device),
                    planes[i][2].float().to(device),
                )
                for j in near[i]:
                    carried = carry(depths[j].to(device), Ks[j], poses[j], poses[i], Ks[i])
                    search.offer_depth(carried, search.normal)
                nudge(search, args.carry_iterations, args.iterations - args.carry_iterations)
                updated.append(result(search).cpu())
            depths = updated
        args.output_dir.mkdir(parents=True, exist_ok=True)
        kept = []
        for i, number in enumerate(bar(numbers, desc='Checking across views', unit='frame')):
            if i in held_out:
                continue
            depth = depths[i].to(device)
            others = [depths[j].to(device) for j in near[i]]
            count = agreement(depth, others, Ks[i], poses[i], [poses[j] for j in near[i]], args.tolerance)
            depth = torch.where((count >= args.min_agree) & (depth > 0), depth, torch.zeros_like(depth))
            kept.append(float((depth > 0).float().mean()))
            np.save(
                args.output_dir / f'{number:08d}_grounded.npy',
                resize_depth(depth, grid).cpu().numpy().astype(np.float32),
            )
    summary = {
        'method': 'plane propagation from competing seeds',
        'seeds': [str(s) for s in args.seeds],
        'frames': len(numbers),
        'size': [width, height],
        'seconds': time.time() - started,
        'first_pass_seconds': first_pass,
        'median_coverage': float(np.median(kept)),
        'settings': {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items() if k not in ('seeds',)},
    }
    (args.output_dir / 'candidate.json').write_text(json.dumps(summary, indent=2) + '\n')
    done(
        f"Plane search: {len(numbers)} frames in {summary['seconds']:.0f} s, median coverage {summary['median_coverage']:.0%}"
    )


if __name__ == '__main__':
    main()
