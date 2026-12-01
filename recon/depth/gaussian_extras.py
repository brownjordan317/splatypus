"""Optional parts of the Gaussian pass (recon.depth.gaussian_refine), kept out of its main file so the default path
reads on its own. Everything here is off by default; each piece is switched on by one command-line option:

- pose refinement (`--pose-from`): axis_angle_matrices, refined_viewmats, write_refined_cameras;
- novel in-between views (`--novel-views`): CameraSet, between_cameras;
- held-out scoring (`--hold-out-every`): held_out_harm, and the settling tests fit_settled / paired_settled (`--stop`);
- the photometric judge's gate (`--prior-judge photometric|both`): photometric_gate, gradient_image;
- per-source calibration of the gates: calibrate_sources;
- snapshot ensembles (`--snapshots`): snapshot_schedule, export_snapshot;
- the peer ablations of the paper's Fig. 6: mip_filter (Mip-Splatting's 3D filter), pca_neighbours / pca_losses
  (PCAsplat), Appearance (VastGaussian / GOF decoupled appearance).

Moved here unchanged on 2026-11-30; recon.depth.gaussian_refine re-exports every name, so existing imports still work.
Credits are in THIRD_PARTY_NOTICES.md, as before.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F

if TYPE_CHECKING:  # annotations only; importing at run time would be circular
    from recon.depth.gaussian_refine import Gaussians, Gaussians3D, Priors, Views


def fit_settled(previous: torch.Tensor, current: torch.Tensor) -> bool:
    """Whether the photometric fit has stopped improving: the drop in mean loss from one pass over the training views to
    the next is no larger than the standard error of that difference (the passes' own spread over views). Used to switch
    the multi-view and normal terms on per scene (--multiview-from settled) instead of at a fixed iteration."""
    if len(previous) < 2 or len(current) < 2:
        return False
    drop = float(previous.mean() - current.mean())
    error = float(torch.sqrt(previous.var() / len(previous) + current.var() / len(current)))
    return drop <= error


def paired_settled(previous: torch.Tensor, current: torch.Tensor) -> bool:
    """Whether per-photo errors on the same photos have stopped improving: the mean drop from one measurement to the next
    is no larger than its standard error (a paired test, so the photos' own differences in difficulty cancel)."""
    if len(previous) != len(current) or len(current) < 2:
        return False
    drop = previous - current
    return float(drop.mean()) <= float(drop.std() / len(drop) ** 0.5)


def axis_angle_matrices(vectors: torch.Tensor) -> torch.Tensor:
    """(N, 3) axis-angle vectors to (N, 3, 3) rotations (Rodrigues), differentiable at zero."""
    angle = vectors.norm(dim=-1, keepdim=True)
    axis = vectors / angle.clamp(min=1e-12)
    x, y, z = axis.unbind(-1)
    zero = torch.zeros_like(x)
    cross = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape(-1, 3, 3)
    sin, cos = torch.sin(angle)[..., None], torch.cos(angle)[..., None]
    eye = torch.eye(3, device=vectors.device).expand_as(cross)
    # Near zero use the first-order form, whose gradient is exact there.
    small = (angle < 1e-6)[..., None]
    return torch.where(
        small,
        eye
        + torch.stack(
            (
                zero,
                -vectors[:, 2],
                vectors[:, 1],
                vectors[:, 2],
                zero,
                -vectors[:, 0],
                -vectors[:, 1],
                vectors[:, 0],
                zero,
            ),
            -1,
        ).reshape(-1, 3, 3),
        eye + sin * cross + (1 - cos) * cross @ cross,
    )


def refined_viewmats(base: torch.Tensor, delta: torch.Tensor, radius: float) -> torch.Tensor:
    """World-to-camera matrices with a per-camera correction (rotation, translation / radius) applied on the left."""
    correction = torch.cat(
        (torch.cat((axis_angle_matrices(delta[:, :3]), delta[:, 3:, None] * radius), 2), base[:, 3:]), 1
    )
    return correction @ base


def write_refined_cameras(
    model: Path, trajectory: Path, numbers: list[int], viewmats: np.ndarray, output: Path
) -> None:
    """The input COLMAP text model and trajectory with each frame's pose replaced by its refined one."""
    from scipy.spatial.transform import Rotation
    import csv

    pose = {number: viewmats[i] for i, number in enumerate(numbers)}
    (output / 'sparse_txt').mkdir(parents=True, exist_ok=True)
    for name in ('cameras.txt', 'points3D.txt'):
        (output / 'sparse_txt' / name).write_text((model / name).read_text())
    lines = (model / 'images.txt').read_text().splitlines()
    out, pose_line = [], True
    for line in lines:
        if line.startswith('#') or not line.strip() and pose_line:
            out.append(line)
            continue
        if pose_line:
            fields = line.split()
            number = int(Path(fields[9]).stem)
            if number in pose:
                qx, qy, qz, qw = Rotation.from_matrix(pose[number][:3, :3]).as_quat()
                fields[1:8] = [repr(float(v)) for v in (qw, qx, qy, qz, *pose[number][:3, 3])]
            line = ' '.join(fields)
        out.append(line)
        pose_line = not pose_line
    (output / 'sparse_txt' / 'images.txt').write_text('\n'.join(out) + '\n')
    with trajectory.open(newline='') as stream:
        reader = csv.DictReader(stream)
        fields, rows = reader.fieldnames, list(reader)
    for row in rows:
        number = int(row['frame'])
        if number in pose:
            rotation = pose[number][:3, :3].T  # camera-to-world
            centre = -rotation @ pose[number][:3, 3]
            row.update(zip(('tx', 'ty', 'tz'), map(repr, map(float, centre))))
            row.update(zip(('qx', 'qy', 'qz', 'qw'), map(repr, map(float, Rotation.from_matrix(rotation).as_quat()))))
    with (output / 'trajectory.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def held_out_harm(gaussians: 'Gaussians', views: 'Views', frames: list[int]) -> np.ndarray:
    """Per Gaussian, the summed gradient of the held-out photos' L1 error (in pixels) by its opacity logit."""
    harm = torch.zeros(len(gaussians.opacities), device=gaussians.means.device)
    for index in frames:
        image = gaussians(views, index)['image']
        target = views.images[index]
        with torch.no_grad():  # the photo's exposure, which the fit never saw
            x, y = image.flatten(), target.flatten()
            gain = ((x - x.mean()) * (y - y.mean())).sum() / ((x - x.mean()) ** 2).sum().clamp(min=1e-8)
            offset = y.mean() - gain * x.mean()
        error = (gain * image + offset - target).abs().sum() / 3
        harm += torch.autograd.grad(error, gaussians.opacities)[0].reshape(-1).detach()
    return harm.cpu().numpy()


class CameraSet:
    """Cameras with no photos, renderable like Views (viewmats, K, width, height)."""

    def __init__(self, viewmats: torch.Tensor, K: torch.Tensor, width: int, height: int):
        self.viewmats, self.K, self.width, self.height = viewmats, K, width, height


def between_cameras(views: 'Views', train: list[int]) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]:
    """A camera halfway between each pair of consecutive training cameras (rotation by spherical interpolation, centre
    by the midpoint): views no photo was taken from, where the fit's geometry can be judged by how its renders look."""
    from scipy.spatial.transform import Rotation, Slerp

    mats, Ks, pairs = [], [], []
    for a, b in zip(train[:-1], train[1:]):
        Ra, Rb = views.rotations[a], views.rotations[b]
        ca, cb = -Ra.T @ views.translations[a], -Rb.T @ views.translations[b]
        R = Slerp([0, 1], Rotation.from_matrix(np.stack([Ra, Rb])))([0.5]).as_matrix()[0]
        m = np.eye(4)
        m[:3, :3] = R
        m[:3, 3] = -R @ ((ca + cb) / 2)
        mats.append(m)
        Ks.append(((views.K[a] + views.K[b]) / 2).cpu().numpy())
        pairs.append((views.numbers[a], views.numbers[b]))
    return np.stack(mats), np.stack(Ks), pairs


@torch.no_grad()
def mip_filter(gaussians: 'Gaussians', views: 'Views', frames: list[int], chunk: int = 1 << 20) -> torch.Tensor:
    """Each Gaussian's 3D filter size (Mip-Splatting's compute_3D_filter, reimplemented): the finest pixel footprint any
    training camera gives it, depth / focal at the nearest camera that has it in front and inside its image (15% margin,
    as Mip-Splatting), times sqrt(0.2) (Mip-Splatting's filter variance of 0.2 pixel^2). Gaussians no camera sees get
    the largest footprint found."""
    means = gaussians.means.detach()
    best = torch.full((len(means),), float('inf'), device=means.device)
    for start in range(0, len(means), chunk):
        x = means[start : start + chunk]
        for i in frames:
            view, K = views.viewmats[i], views.K[i]
            cam = x @ view[:3, :3].T + view[:3, 3]
            z = cam[:, 2]
            u = K[0, 0] * cam[:, 0] / z.clamp(min=1e-9) + K[0, 2]
            v = K[1, 1] * cam[:, 1] / z.clamp(min=1e-9) + K[1, 2]
            inside = (
                (z > 1e-6)
                & (u > -0.15 * views.width)
                & (u < 1.15 * views.width)
                & (v > -0.15 * views.height)
                & (v < 1.15 * views.height)
            )
            size = torch.where(inside, z / torch.maximum(K[0, 0], K[1, 1]), torch.full_like(z, float('inf')))
            best[start : start + chunk] = torch.minimum(best[start : start + chunk], size)
    seen = torch.isfinite(best)
    best[~seen] = best[seen].max() if seen.any() else 0.0
    return best * math.sqrt(0.2)


def pca_neighbours(means: torch.Tensor, k: int) -> torch.Tensor:
    """Indices of each Gaussian centre's k nearest centres, itself included (PCAsplat's neighbourhood)."""
    from scipy.spatial import cKDTree

    points = means.detach().float().cpu().numpy()
    _, index = cKDTree(points).query(points, k=k, workers=-1)
    return torch.as_tensor(index, device=means.device)


def pca_losses(
    gaussians: 'Gaussians3D', neighbours: torch.Tensor, gamma: float = 1e-3, batch: int | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """PCAsplat's local-PCA regulariser (arXiv 2610.11011, eqs. 2-4; reimplemented, code unreleased): the covariance of
    each centre's neighbourhood, its smallest eigenvalue (spread off the local surface) plus gamma x the gap between the
    two in-plane eigenvalues (even tangent coverage), and 1 - |Gaussian normal . neighbourhood normal|. Acting on the
    centres, it reaches Gaussians no view currently supervises. The neighbourhood normal is detached (a target). With
    `batch`, a random subset of that many Gaussians estimates the same means (the eigen solve over all of them each step
    made training 4x slower)."""
    rows = torch.arange(len(neighbours), device=neighbours.device)
    if batch and batch < len(rows):
        rows = torch.randperm(len(rows), device=rows.device)[:batch]
    x = gaussians.means[neighbours[rows]]  # B, k, 3
    d = x - x.mean(1, keepdim=True)
    cov = d.transpose(1, 2) @ d / neighbours.shape[1]
    values, vec = torch.linalg.eigh(cov.double())  # eigenvalue gradients stay finite; the eigenvector is only a target
    values = values.float()
    eigen = (values[:, 0] + gamma * (values[:, 2] - values[:, 1]).abs()).mean()
    normals = gaussians._normals()[rows]
    alignment = (1 - (normals * vec[:, :, 0].float().detach()).sum(-1).abs()).mean()
    return eigen, alignment


class Appearance(torch.nn.Module):
    """Decoupled appearance (VastGaussian, Lin et al., CVPR 2024, as GOF and Geometry-Grounded GS use it; our own
    implementation): a per-photo embedding and a small CNN read the render at 1/32 resolution and return a per-pixel,
    per-channel gain map, upsampled to full size and applied to the render in the L1 term only. Lighting and exposure
    that vary across a photo (clouds, vignetting, auto-exposure) are fitted there instead of bending the geometry. The
    last layer starts at zero, so the gain starts at 1."""

    def __init__(self, frames: int, features: int = 64):
        super().__init__()
        self.embedding = torch.nn.Embedding(frames, features)
        torch.nn.init.normal_(self.embedding.weight, std=1e-2)
        layers, width = [torch.nn.Conv2d(3 + features, 256, 3, padding=1), torch.nn.ReLU()], 256
        for _ in range(4):
            layers += [
                torch.nn.Upsample(scale_factor=2, mode='bilinear'),
                torch.nn.Conv2d(width, width // 2, 3, padding=1),
                torch.nn.ReLU(),
            ]
            width //= 2
        last = torch.nn.Conv2d(width, 3, 3, padding=1)
        torch.nn.init.zeros_(last.weight)
        torch.nn.init.zeros_(last.bias)
        self.net = torch.nn.Sequential(*layers, last)

    def forward(self, image: torch.Tensor, frame: int) -> torch.Tensor:
        height, width = image.shape[-2:]
        small = F.interpolate(
            image[None], size=(max(height // 32, 1), max(width // 32, 1)), mode='bilinear', antialias=True
        )
        e = self.embedding.weight[frame][None, :, None, None].expand(1, -1, *small.shape[-2:])
        gain = self.net(torch.cat([small, e], 1))
        return torch.exp(F.interpolate(gain, size=(height, width), mode='bilinear'))[0]


def snapshot_schedule(count: int, growth_end: int, iterations: int) -> set[int]:
    """Steps (1-based, after the step) of a snapshot ensemble: `count` evenly spaced points from the end of growth to the
    end of training, the last being the final step (snapshot ensembling, Huang et al., ICLR 2017, without its cyclic
    learning rate: here the snapshots are the late states of one ordinary run)."""
    if count <= 0:
        return set()
    start = min(max(growth_end, 0), iterations)
    return {start + round((iterations - start) * (k + 1) / count) for k in range(count)}


def export_snapshot(gaussians: 'Gaussians', views, directory: Path) -> None:
    """Write every frame's depth as the final export does, mid-training (through the working camera if training uses
    larger photos), then restore the training camera."""
    directory.mkdir(parents=True, exist_ok=True)
    saved = views.K, views.width, views.height
    if views.work_size is not None:
        views.K, (views.width, views.height) = views.work_K, views.work_size
    try:
        with torch.no_grad():
            for index, number in enumerate(views.numbers):
                depth = gaussians.depth_only(views, index, export=True)
                np.save(directory / f'{number:08d}_grounded.npy', depth.cpu().numpy().astype(np.float32))
    finally:
        views.K, views.width, views.height = saved


def calibrate_sources(priors: 'Priors', views: 'Views', model: Path, tolerance: float, bins: int = 10) -> torch.Tensor:
    """Per source, the chance its depth is right as a function of its gate, measured on this scene's own reliable sparse
    points (2026-11-27, any-model judge): a point counts where its track has 3+ photos and its reprojection error is under
    the scene's median; a source is right there when its depth is within `tolerance` of the point's. Returns
    (sources, bins) probabilities, Laplace-smoothed. Laser-free. The sources are grounded to these points by one scale and
    shift per photo, so all of them agree a little better there than elsewhere; the ranking between sources is what is used."""
    rows = [l.split() for l in (model / 'points3D.txt').read_text().splitlines() if l and not l.startswith('#')]
    error = np.array([float(r[7]) for r in rows])
    keep = {
        int(r[0]): np.array([float(x) for x in r[1:4]])
        for r, e in zip(rows, error)
        if e <= np.median(error) and (len(r) - 8) // 2 >= 3
    }
    lines = [l for l in (model / 'images.txt').read_text().splitlines() if l and not l.startswith('#')]
    seen = {
        int(Path(a.split()[9]).stem): [int(x) for x in b.split()[2::3] if int(x) in keep]
        for a, b in zip(lines[::2], lines[1::2])
    }
    right = torch.zeros(len(priors.names), bins, dtype=torch.float64)
    total = torch.zeros_like(right)
    for i, n in enumerate(views.numbers):
        ids = seen.get(n, [])
        if not ids:
            continue
        X = torch.tensor(np.stack([keep[k] for k in ids]), dtype=torch.float32)
        V, K = views.viewmats[i].cpu(), views.K[i].cpu()
        c = X @ V[:3, :3].T + V[:3, 3]
        u = (K[0, 0] * c[:, 0] / c[:, 2] + K[0, 2]).round().long()
        v = (K[1, 1] * c[:, 1] / c[:, 2] + K[1, 2]).round().long()
        ok = (c[:, 2] > 0) & (u >= 0) & (u < views.width) & (v >= 0) & (v < views.height)
        u, v, z = u[ok], v[ok], c[ok, 2]
        d = priors.depth[:, i, v, u].float()
        g = priors.static[:, i, v, u].float()
        has = d > 0
        b = (g * bins).long().clamp(max=bins - 1)
        hit = ((d - z).abs() <= tolerance * z) & has
        for s_ in range(len(priors.names)):
            total[s_].index_add_(0, b[s_][has[s_]], torch.ones(int(has[s_].sum()), dtype=torch.float64))
            right[s_].index_add_(0, b[s_][hit[s_]], torch.ones(int(hit[s_].sum()), dtype=torch.float64))
    return (right + 1) / (total + 2)


def gradient_image(gray: torch.Tensor) -> torch.Tensor:
    """Sobel gradient magnitude of (N, H, W) grey images (the descriptor sweep's sharpest cost minimum, 2026-11-12)."""
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=gray.device) / 8
    out = []
    for g in gray:  # one photo at a time keeps the memory to one image
        x = F.pad(g[None, None], (1, 1, 1, 1), mode='replicate')
        gx, gy = F.conv2d(x, kx[None, None])[0, 0], F.conv2d(x, kx.T[None, None])[0, 0]
        out.append(torch.sqrt(gx**2 + gy**2 + 1e-12))
    return torch.stack(out)


def photometric_gate(
    cost: torch.Tensor, depth: torch.Tensor, tolerance: float, samples: int = 4_000
) -> tuple[torch.Tensor, float | None, list[float]]:
    """Per candidate and pixel, how close its photometric cost is to the best candidate's there: exp(-(gap / 3 sigma)^2).

    sigma is the scene's own cost noise: the robust spread of the cost difference between two candidates whose depths
    agree within `tolerance` at a pixel (they see the same surface, so their costs differ only by noise). A candidate
    worse than the best by more than that noise loses its vote at that pixel. Returns the gate (S, N, H, W, half
    precision; 1 where the cost is missing, so the caller keeps its geometric gate there), sigma, and each candidate's
    share of the pixels it wins. Works one photo at a time.
    """
    S, N = cost.shape[:2]
    rng = torch.Generator().manual_seed(0)
    gaps = []
    for i in range(N):
        c, d = cost[:, i].float(), torch.stack([depth[s][i] for s in range(S)]).float()
        for a_ in range(S):
            for b_ in range(a_ + 1, S):
                same = (
                    torch.isfinite(c[a_])
                    & torch.isfinite(c[b_])
                    & (d[a_] > 0)
                    & (d[b_] > 0)
                    & ((d[a_] - d[b_]).abs() <= tolerance * d[b_])
                )
                g = (c[a_] - c[b_])[same]
                if len(g) > samples:
                    g = g[torch.randperm(len(g), generator=rng)[:samples]]
                gaps.append(g)
    gaps = torch.cat(gaps) if gaps else torch.zeros(0)
    sigma = float(1.4826 * gaps.abs().median()) if len(gaps) >= 100 else None
    if sigma is not None and sigma <= 0:
        sigma = None
    gate = torch.ones(cost.shape, dtype=torch.float16)
    wins, total = torch.zeros(S), 0.0
    for i in range(N):
        c = cost[:, i].float()
        filled = torch.where(torch.isfinite(c), c, torch.full_like(c, float('inf')))
        best, winner = filled.min(0)
        has = torch.isfinite(best)
        total += float(has.sum())
        wins += torch.stack([((winner == s) & has).sum() for s in range(S)]).float()
        if sigma:
            gap = filled - best[None]
            g = torch.exp(-((gap / (3 * sigma)) ** 2))
            gate[:, i] = torch.where(torch.isfinite(gap), g, torch.ones_like(g)).half()
    return gate, sigma, (wins / max(total, 1.0)).tolist()
