#!/usr/bin/env python3
"""Refine our reconstruction against every photo with planar Gaussians (PGSR's architecture, our implementation).

PGSR (Chen et al., "PGSR: Planar-based Gaussian Splatting for Efficient and High-Fidelity
Surface Reconstruction", TVCG 2024) optimises flat Gaussians so that renderings match
the photos while depth stays consistent within each view and across neighbouring
views. Started from our reconstruction it improved our meshes (DTU chamfer −7%,
MobileBrick jeep F@1 +3.7), but its code is research-only and runs as a separate
program. This module reimplements the ideas; no PGSR code is used. Rendering is
gsplat's 2D-Gaussian (surfel) rasteriser (Ye et al., gsplat, Apache-2.0), which also
returns rendered normals and normals from its depth (Huang et al., 2DGS, SIGGRAPH 2024).

Per iteration, for a random training view and (from --geo-from) a random neighbour:
  photometric  0.8 L1 + 0.2 (1 − SSIM) against the photo;
  normal       1 − rendered normal · depth normal (2DGS's depth-normal consistency);
  geometric    a pixel's rendered depth is projected into the neighbour, its depth
               there back-projected and projected home; the round-trip error in
               pixels, weighted by exp(−error) and used where under --geo-threshold;
  ncc          7×7 patches warped into the neighbour by the homography of the local
               plane (rendered normal and depth), 1 − NCC weighted like the geometric
               term (PGSR's multi-view photometric consistency).
Gaussians start at our dense points (object and scene clouds), oriented along normals
estimated from the cloud, sized from their nearest neighbours, coloured from the cloud.
Cameras are our COLMAP model at the working frames (full intrinsic matrix, so no crop).
From --densify-from to --densify-until, every --densify-every iterations, Gaussians whose
mean screen-space gradient (gsplat's 2DGS gradient, scaled to pixels) exceeds
--grad-threshold are split in their plane if large or cloned if small, and nearly
transparent ones are pruned (3DGS's adaptive density control, Kerbl et al., SIGGRAPH 2023).
From --exposure-from (default 300; 0 = off), each photo also gets a learned gain and offset, applied to the render
in the L1 term (exp(a) * render + b, SSIM on the render itself, and only while 1 - SSIM < 0.5), so exposure that
varies between photos is not fitted as geometry (PGSR's exposure compensation, reimplemented: same form, its
learning rate 0.001, betas 0.9 / 0.99; PGSR starts it at iteration 1000).
With --pose-from N, every camera's pose is refined by the same photometric and multi-view losses from iteration N
on: a rotation (axis-angle) and translation (in units of the scene radius) per camera, left-multiplied onto the
solved pose, through gsplat's pose gradients (camera refinement as in BARF, Lin et al., ICCV 2021, and the
pose-optimisation option of gsplat's trainer; implemented here). The refined cameras are written beside the
depth, OUTPUT/poses/sparse_txt and OUTPUT/poses/trajectory.csv, since the depth only fits them.
With --hold-out-every N, every Nth photo takes no part in the fit. Afterwards each one is rendered, matched to the
photo by one gain and offset, and the L1 error differentiated by every Gaussian's opacity logit, written to
OUTPUT/held_out.npz: a positive sum means lowering that Gaussian's opacity would bring the render closer to photos
it never trained on, the mark of something that should not be there. The fit's own photos cannot show this, since
it has already fitted them.
Each held-out photo is also rendered and saved, exposure-matched, as OUTPUT/held_out/<frame>_render.npy, so where
the geometry is wrong can be seen in views the fit never saw.

Output: OUTPUT/<frame>_grounded.npy (rendered median depth, where accumulated opacity
passes 0.5, as 2DGS meshes; --export expected for the alpha-weighted mean; only where
the alpha exceeds 0.5) and hybrid_depth.json, the format our cross-view check and
object TSDF read. Runs in an environment with gsplat (make setup-gaussians).
"""

from __future__ import annotations

import argparse
import json
import os
import math
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import torch
import torch.nn.functional as F

from recon.common.colmap import parse_model
from recon.depth.fusion.views import covisibility, neighbours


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


def held_out_errors(gaussians: 'Gaussians', views: 'Views', frames: list[int]) -> torch.Tensor:
    """Each held-out photo's photometric error as the fit renders it (0.8 L1 + 0.2 (1 - SSIM), the training loss), after
    matching the render to the photo's exposure by a least-squares gain and offset (the fit never learnt that photo's)."""
    errors = []
    with torch.no_grad():
        for index in frames:
            image, target = gaussians(views, index)['image'], views.images[index]
            x, y = image.flatten(), target.flatten()
            gain = ((x - x.mean()) * (y - y.mean())).sum() / ((x - x.mean()) ** 2).sum().clamp(min=1e-8)
            matched = (gain * image + y.mean() - gain * x.mean()).clamp(0, 1)
            errors.append(0.8 * (matched - target).abs().mean() + 0.2 * (1 - ssim(matched, target)))
    return torch.stack(errors).float()


FUSED_SSIM = False  # --fused-ssim: the same SSIM in one CUDA kernel (fused-ssim, Mallick et al., Taming 3DGS, 2024)


def ssim(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Mean SSIM of two (3, H, W) images with an 11×11 Gaussian window (sigma 1.5, C1 = 0.01², C2 = 0.03²)."""
    if FUSED_SSIM:
        from fused_ssim import fused_ssim

        return fused_ssim(a[None], b[None], padding='same')
    g = torch.exp(-((torch.arange(11, device=a.device) - 5.0) ** 2) / (2 * 1.5**2))
    window = (g[:, None] * g[None]) / g.sum() ** 2
    window = window.expand(3, 1, 11, 11)
    blur = lambda x: F.conv2d(x[None], window, padding=5, groups=3)[0]
    mu_a, mu_b = blur(a), blur(b)
    var_a, var_b, cov = blur(a * a) - mu_a**2, blur(b * b) - mu_b**2, blur(a * b) - mu_a * mu_b
    c1, c2 = 0.01**2, 0.03**2
    return (((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2))).mean()


def quaternion_from_normal(normals: np.ndarray) -> np.ndarray:
    """(w, x, y, z) rotations taking the z axis onto each normal."""
    z = np.array([0.0, 0.0, 1.0])
    axis = np.cross(z, normals)
    sin = np.linalg.norm(axis, axis=1)
    cos = normals @ z
    angle = np.arctan2(sin, cos)
    axis = np.where(sin[:, None] > 1e-8, axis / np.maximum(sin[:, None], 1e-12), [1.0, 0.0, 0.0])
    return np.concatenate([np.cos(angle / 2)[:, None], axis * np.sin(angle / 2)[:, None]], 1)


class Photos:
    """(N, 3, H, W) 8-bit photos that index as float in [0, 1], converted only where indexed."""

    def __init__(self, data: torch.Tensor):
        self.data = data
        self.shape = data.shape

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, index) -> torch.Tensor:
        return self.data[index].float() / 255


class Views:
    """Our cameras and photos on the GPU."""

    def __init__(
        self,
        sequence: Path,
        model: Path,
        device: str,
        principal_shift: float = 0.0,
        masks: Path | None = None,
        images_dir: Path | None = None,
    ):
        intrinsics, _, frames = parse_model(model)
        self.numbers = [number for number, *_ in frames]
        self.K = torch.tensor(np.stack([intrinsics[n] for n in self.numbers]), dtype=torch.float32, device=device)
        # A shift of the principal point, for Gaussians fitted in another camera frame: the 2DGS / PGSR workspace
        # (twodgs.write_workspace) puts it half a pixel from ours, and PGSR's Gaussians render as its own export with 0.5.
        self.K[:, :2, 2] += principal_shift
        view = np.tile(np.eye(4), (len(frames), 1, 1))
        for i, (_, rotation, translation, _) in enumerate(frames):
            view[i, :3, :3], view[i, :3, 3] = rotation, translation
        self.viewmats = torch.tensor(view, dtype=torch.float32, device=device)  # world-to-camera
        self.rotations = np.stack([f[1] for f in frames])
        self.translations = np.stack([f[2] for f in frames])
        # The photos stay 8-bit on the GPU and become float one index at a time (`Photos`): the same values as
        # converting all at once, at a quarter of the memory (Courthouse's 1106 photos needed 10 GiB as float, 2026-11-27).
        photos = None
        for i, number in enumerate(self.numbers):
            rgb = cv2.cvtColor(
                cv2.imread(str((images_dir or sequence / 'frames') / f'{number:08d}.png')), cv2.COLOR_BGR2RGB
            )
            if photos is None:
                photos = torch.empty((len(self.numbers), *rgb.shape), dtype=torch.uint8, device=device)
            photos[i] = torch.from_numpy(rgb)
        self.images = Photos(photos.permute(0, 3, 1, 2))  # (N, 3, H, W)
        # The model's intrinsics are for the working frames. Training on larger photos (--train-images, 2026-11-12: the
        # original photos at full resolution) scales them exactly (COLMAP convention: pixel centres at +0.5, so focal and
        # principal point scale together); the working camera is kept for export, so meshing sees the usual depth size.
        self.work_K, self.work_size = self.K.clone(), None
        work = cv2.imread(str(sequence / 'frames' / f'{self.numbers[0]:08d}.png'))
        if images_dir is not None and work is not None and work.shape[1] != self.images.shape[-1]:
            self.work_size = (work.shape[1], work.shape[0])
            self.K[:, :2] *= self.images.shape[-1] / work.shape[1]
        self.gray = torch.cat([self.images[i : i + 16].mean(1) for i in range(0, len(self.images), 16)])  # (N, H, W)
        self.height, self.width = self.images.shape[-2:]
        self.masks = None
        if masks is not None:
            layers = [cv2.imread(str(masks / f'{number:08d}.png'), cv2.IMREAD_GRAYSCALE) for number in self.numbers]
            if any(layer is None for layer in layers):
                raise FileNotFoundError(f'A mask is missing from {masks}')
            self.masks = (torch.tensor(np.stack(layers), device=device).float() / 255 > 0.5).float()  # (N, H, W)
        centres = -np.einsum('nji,nj->ni', self.rotations, self.translations)
        self.radius = 1.1 * float(np.max(np.linalg.norm(centres - centres.mean(0), axis=1)))
        self._scaled = {1.0: self.gray}

    def gray_scaled(self, scale: float) -> torch.Tensor:
        """Grey images resampled by `scale` (area averaging), cached."""
        if scale not in self._scaled:
            size = (round(self.height * scale), round(self.width * scale))
            self._scaled[scale] = F.interpolate(self.gray[:, None], size=size, mode='area')[:, 0]
        return self._scaled[scale]

    def gradient_weight(self, index: int) -> torch.Tensor:
        """(1 - normalised image gradient)², low at edges (PGSR's weighting of its single-view loss)."""
        image = self.images[index]
        gx = (image[:, 1:-1, 2:] - image[:, 1:-1, :-2]).abs().mean(0)
        gy = (image[:, 2:, 1:-1] - image[:, :-2, 1:-1]).abs().mean(0)
        grad = torch.maximum(gx, gy)
        grad = (grad - grad.min()) / (grad.max() - grad.min() + 1e-8)
        grad = F.pad(grad[None, None], (1, 1, 1, 1), value=1.0)[0, 0]
        return (1 - grad).clamp(0, 1) ** 2


class Gaussians(torch.nn.Module):
    def __init__(
        self,
        xyz: np.ndarray,
        rgb: np.ndarray,
        normals: np.ndarray,
        spacing: np.ndarray,
        device: str,
        opacity: float = 0.9,
        size_factor: float = 0.7,
    ):
        super().__init__()
        t = lambda x: torch.nn.Parameter(torch.tensor(x, dtype=torch.float32, device=device))
        self.means = t(xyz)
        self.quats = t(quaternion_from_normal(normals))
        size = np.log(np.clip(spacing * size_factor, 1e-6, None))
        self.scales = t(np.stack([size, size, size - 4], 1))  # flat: the third axis is ignored by 2DGS
        self.opacities = t(np.full(len(xyz), math.log(opacity / (1 - opacity))))  # logit
        # View-dependent colour as spherical harmonics (degree up to 3, as 3DGS and PGSR): without it, highlights
        # can only be explained by bending the surface.
        self.sh0 = t(((np.clip(rgb, 0.02, 0.98) - 0.5) / SH_C0)[:, None, :])
        self.shN = t(np.zeros((len(xyz), 15, 3)))
        self.sh_degree = 0
        # One foreground logit per Gaussian, supervised by the 2D masks and composited like colour
        # (the identity-feature idea of Gaussian Grouping, Ye et al. 2024, and SAGA, Cen et al. 2023;
        # implemented here rather than ported). It is a read-out: the label render detaches the geometry,
        # so no mask can move a surfel and the reconstruction stays exactly what it would be without it.
        self.labels = t(np.zeros((len(xyz), 1)))

    export = 'median'

    def render(self, views: Views, index: list[int], mode: str = 'RGB+ED'):
        from gsplat import rasterization_2dgs

        colors = torch.cat([self.sh0, self.shN], 1)
        return rasterization_2dgs(
            self.means,
            F.normalize(self.quats, dim=-1),
            torch.exp(self.scales),
            torch.sigmoid(self.opacities),
            colors,
            views.viewmats[index],
            views.K[index],
            views.width,
            views.height,
            render_mode=mode,
            sh_degree=self.sh_degree,
            absgrad=getattr(self, 'absgrad', False),
        )

    def render_labels(self, views: Views, index: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        """Alpha-composite the foreground probability, with the geometry held fixed.

        Occlusion is the reason this beats a visual hull: the rasteriser decides which Gaussian each
        pixel sees, so a surfel on the table is supervised as background in the views that see it, while
        one buried under the object receives no gradient instead of being wrongly kept by a silhouette
        cone that cannot know it is hidden.
        """
        from gsplat import rasterization_2dgs

        rendered, alphas, *_ = rasterization_2dgs(
            self.means.detach(),
            F.normalize(self.quats, dim=-1).detach(),
            torch.exp(self.scales).detach(),
            torch.sigmoid(self.opacities).detach(),
            torch.sigmoid(self.labels)[None].expand(len(index), -1, -1),  # features need a camera axis
            views.viewmats[index],
            views.K[index],
            views.width,
            views.height,
            render_mode='RGB',
            sh_degree=None,
        )
        return rendered[..., 0], alphas[..., 0]

    def forward(self, views: Views, index: int) -> dict:
        colors, alphas, normals, surf_normals, _, _, meta = self.render(views, [index])
        surface = surf_normals if surf_normals.dim() == 3 else surf_normals[0]  # no camera axis for one camera
        return {
            'image': colors[0, ..., :3].permute(2, 0, 1),
            'depth': colors[0, ..., 3],
            'alpha': alphas[0, ..., 0],
            'normal': normals[0],
            'depth_normal': surface,
            'gradient': meta['gradient_2dgs'],
            'means2d': meta['means2d'],
            'radii': meta['radii'][0],
            'regulariser': torch.zeros((), device=self.means.device),
        }

    def depth_only(self, views: Views, index: int, export: bool = False, opaque: bool = False) -> torch.Tensor:
        colors, alphas, _, _, _, median, _ = self.render(views, [index], mode='ED')
        depth = median[0, ..., 0] if (export and self.export == 'median') else colors[0, ..., 0]
        return torch.where(alphas[0, ..., 0] > 0.5, depth, torch.zeros_like(depth)) if (export or opaque) else depth


def rotation_matrices(quats: torch.Tensor) -> torch.Tensor:
    w, x, y, z = F.normalize(quats, dim=-1).unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ),
        -1,
    ).reshape(-1, 3, 3)


def load_gaussians(path: Path, device: str, center=np.zeros(3), radius: float = 1.0) -> 'Gaussians3D':
    """Trained 3D Gaussians from a 3DGS-layout PLY (PGSR's point_cloud.ply), moved out of a normalised frame."""
    from plyfile import PlyData

    vertex = PlyData.read(str(path))['vertex']
    column = lambda *names: np.stack([np.asarray(vertex[n]) for n in names], 1).astype(np.float32)
    rest = column(*[f'f_rest_{i}' for i in range(45)]).reshape(-1, 3, 15).transpose(0, 2, 1)  # channel-major
    t = lambda x: torch.nn.Parameter(torch.tensor(np.ascontiguousarray(x), dtype=torch.float32, device=device))
    gaussians = Gaussians3D.__new__(Gaussians3D)
    torch.nn.Module.__init__(gaussians)
    gaussians.means = t(column('x', 'y', 'z') * radius + center)
    gaussians.quats = t(column('rot_0', 'rot_1', 'rot_2', 'rot_3'))
    gaussians.scales = t(column('scale_0', 'scale_1', 'scale_2') + math.log(radius))
    gaussians.opacities = t(column('opacity')[:, 0])
    gaussians.sh0, gaussians.shN = t(column('f_dc_0', 'f_dc_1', 'f_dc_2')[:, None]), t(rest)
    gaussians.sh_degree, gaussians.flat_weight = 3, 100.0
    # __init__ is bypassed above, so the label logit it creates has to be made here too, or a loaded
    # file cannot be segmented (solve_labels on it would fail on the missing attribute).
    gaussians.labels = t(np.zeros((len(gaussians.means), 1)))
    return gaussians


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


def save_gaussians(gaussians: 'Gaussians', path: Path) -> None:
    """Write the fitted Gaussians in the 3DGS PLY layout, which `load_gaussians` reads back."""
    from plyfile import PlyData, PlyElement

    with torch.no_grad():
        means = gaussians.means.cpu().numpy()
        normals = np.zeros_like(means)
        sh0 = gaussians.sh0[:, 0].cpu().numpy()
        shN = gaussians.shN.permute(0, 2, 1).reshape(len(means), -1).cpu().numpy()  # channel-major, as 3DGS
        opacities = gaussians.opacities.cpu().numpy().reshape(-1, 1)
        scales = gaussians.scales.cpu().numpy()
        quats = F.normalize(gaussians.quats, dim=-1).cpu().numpy()
    names = ['x', 'y', 'z', 'nx', 'ny', 'nz', 'f_dc_0', 'f_dc_1', 'f_dc_2']
    names += [f'f_rest_{i}' for i in range(shN.shape[1])]
    names += ['opacity', 'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3']
    columns = np.concatenate([means, normals, sh0, shN, opacities, scales, quats], 1).astype(np.float32)
    array = np.empty(len(columns), dtype=[(name, 'f4') for name in names])
    for index, name in enumerate(names):
        array[name] = columns[:, index]
    path.parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(array, 'vertex')]).write(str(path))


def depth_normals(depth: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """Camera-frame normals (H, W, 3) from central differences of a z-depth map, facing the camera."""
    height, width = depth.shape
    v, u = torch.meshgrid(
        torch.arange(height, device=depth.device), torch.arange(width, device=depth.device), indexing='ij'
    )
    points = backproject(depth, K, u.float(), v.float())
    dx = torch.zeros_like(points)
    dy = torch.zeros_like(points)
    dx[:, 1:-1] = points[:, 2:] - points[:, :-2]
    dy[1:-1] = points[2:] - points[:-2]
    normal = F.normalize(torch.cross(dx, dy, dim=-1), dim=-1)
    return torch.where(((normal * points).sum(-1, keepdim=True) > 0), -normal, normal)


class Gaussians3D(Gaussians):
    """Flattened 3D Gaussians with PGSR-style plane depth, on gsplat's 3D rasteriser.

    Each Gaussian's normal is the axis of its smallest scale, turned to face the camera; a second
    render blends the camera-frame normal and the plane distance |n·X|, and the plane depth is
    distance / |n · ray| (PGSR's unbiased depth). A scale loss on the smallest axis keeps them flat.
    """

    export = 'plane'

    def __init__(
        self, xyz, rgb, normals, spacing, device, opacity=0.3, size_factor=0.7, flat_weight=100.0, isotropic=False
    ):
        super().__init__(xyz, rgb, normals, spacing, device, opacity, size_factor)
        self.flat_weight = flat_weight
        with torch.no_grad():
            if isotropic:  # as 3DGS / PGSR: round, unrotated
                self.scales[:, 2] = self.scales[:, 0]
                self.quats.copy_(torch.tensor([1.0, 0, 0, 0], device=device).expand_as(self.quats))
            else:  # the third (normal) axis starts thin, not ignored
                self.scales[:, 2] = self.scales[:, 0] - 2.3  # about a tenth of the in-plane size

    filter3d = None  # --mip-filter: per-Gaussian smallest resolvable size (world units), set by mip_filter()
    ray_colour = False  # --ray-colour: also return AmbiSuR's ray-colour variance

    def _effective(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Scales and opacities as rendered. With the 3D filter (Mip-Splatting, Yu et al., CVPR 2024; reimplemented, not
        ported), each Gaussian is convolved with an isotropic Gaussian of its smallest resolvable size and its opacity scaled
        by sqrt(det before / det after) so its integral is kept. Our adaptation for flattened Gaussians: only the two in-plane
        axes are filtered, so the plane stays thin and its normal defined."""
        scales, opacities = torch.exp(self.scales), torch.sigmoid(self.opacities)
        f = self.filter3d
        if f is None or len(f) != len(scales):
            return scales, opacities
        s2 = scales * scales
        inplane = torch.ones_like(s2).scatter_(1, s2.argmin(1, keepdim=True), 0.0)
        filtered = s2 + inplane * (f * f)[:, None]
        return filtered.sqrt(), opacities * torch.sqrt(s2.prod(1) / filtered.prod(1))

    def _normals(self) -> torch.Tensor:
        rotation = rotation_matrices(self.quats)
        smallest = torch.exp(self.scales).argmin(-1)
        return torch.gather(rotation, 2, smallest[:, None, None].expand(-1, 3, 1))[..., 0]  # column = axis

    def _plane(self, views: Views, index: int, geometry_only: bool = False):
        from gsplat import rasterization

        view = views.viewmats[index]
        camera = self.means @ view[:3, :3].T + view[:3, 3]
        normal = self._normals() @ view[:3, :3].T
        normal = torch.where((normal * camera).sum(-1, keepdim=True) > 0, -normal, normal)  # face the camera
        distance = (normal * camera).sum(-1, keepdim=True).abs()
        quats = F.normalize(self.quats, dim=-1)
        scales, opacities = self._effective()
        geometry, alphas, meta = rasterization(
            self.means,
            quats,
            scales,
            opacities,
            torch.cat([normal, distance], -1)[None],
            view[None],
            views.K[index][None],
            views.width,
            views.height,
            render_mode='RGB',
            packed=False,
        )
        alpha = alphas[0, ..., 0]
        blended = geometry[0, ..., :3]
        n = F.normalize(blended, dim=-1)
        height, width = alpha.shape
        v, u = torch.meshgrid(
            torch.arange(height, device=alpha.device), torch.arange(width, device=alpha.device), indexing='ij'
        )
        K = views.K[index]
        ray = torch.stack(((u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], torch.ones_like(alpha)), -1)
        # Both blends unnormalised, so the weights cancel (normalising the normal alone shrinks the depth by |Σwn|/α).
        depth = geometry[0, ..., 3] / (blended * ray).sum(-1).abs().clamp(min=1e-6)
        depth = torch.where(alpha > 1e-3, depth, torch.zeros_like(depth))
        return depth, n, alpha, meta

    def forward(self, views: Views, index: int) -> dict:
        from gsplat import rasterization

        colors = torch.cat([self.sh0, self.shN], 1)
        scales, opacities = self._effective()
        image, alphas, meta = rasterization(
            self.means,
            F.normalize(self.quats, dim=-1),
            scales,
            opacities,
            colors,
            views.viewmats[index][None],
            views.K[index][None],
            views.width,
            views.height,
            sh_degree=self.sh_degree,
            render_mode='RGB',
            packed=False,
            absgrad=getattr(self, 'absgrad', False),
        )
        depth, n_camera, alpha, plane_meta = self._plane(views, index)
        rotation = views.viewmats[index][:3, :3]
        normal = n_camera @ rotation  # camera -> world
        depth_normal = depth_normals(depth, views.K[index]) @ rotation
        flat = torch.exp(self.scales).min(-1).values
        out = {
            'image': image[0].permute(2, 0, 1),
            'depth': depth,
            'alpha': alpha,
            'normal': normal * alpha[..., None],
            'depth_normal': depth_normal,
            'gradient': meta['means2d'],
            'geometry_gradient': plane_meta['means2d'],
            'radii': meta['radii'][0],
            'regulariser': self.flat_weight * flat.mean(),
        }
        if self.ray_colour:
            out['ray_colour'] = self._ray_colour(views, index, scales.detach(), opacities.detach())
        return out

    def _ray_colour(self, views: Views, index: int, scales: torch.Tensor, opacities: torch.Tensor) -> torch.Tensor:
        """AmbiSuR's ray-colour consistency (arXiv 2605.12494, eqs. 6-7; reimplemented): the blend-weighted variance of the
        Gaussians' own view-dependent colours along each ray, sum_i w_i |c_i - C|^2 with C the rendered colour, summed over
        pixels. Only the colours get gradients, so a ray is pushed to be explained by Gaussians that agree in colour
        rather than by a mix that averages out, which is what lets geometry hide behind colour."""
        from gsplat import rasterization
        from gsplat.cuda._wrapper import spherical_harmonics

        view = views.viewmats[index]
        centre = -view[:3, :3].T @ view[:3, 3]
        colours = torch.cat([self.sh0, self.shN], 1)[:, : (self.sh_degree + 1) ** 2]
        c = torch.clamp_min(spherical_harmonics(self.sh_degree, self.means.detach() - centre, colours) + 0.5, 0.0)
        moments, alphas, _ = rasterization(
            self.means.detach(),
            F.normalize(self.quats, dim=-1).detach(),
            scales,
            opacities,
            torch.cat([c, c * c], -1)[None],
            view[None],
            views.K[index][None],
            views.width,
            views.height,
            render_mode='RGB',
            packed=False,
        )
        first, second = moments[0, ..., :3], moments[0, ..., 3:]
        blend = first.detach()
        return (
            second.sum(-1) - 2 * (blend * first).sum(-1) + (blend * blend).sum(-1) * alphas[0, ..., 0].detach()
        ).sum()

    def depth_only(self, views: Views, index: int, export: bool = False, opaque: bool = False) -> torch.Tensor:
        depth, _, alpha, _ = self._plane(views, index)
        return torch.where(alpha > 0.5, depth, torch.zeros_like(depth)) if (export or opaque) else depth


SH_C0 = 0.28209479177387814
NAMES = ('means', 'quats', 'scales', 'opacities', 'sh0', 'shN', 'labels')  # order matches the optimiser's
# param groups, which rebuild() zips against: a parameter missing here survives densification at its old
# length and the rasteriser then rejects it against the new Gaussian count.


def solve_labels(gaussians: 'Gaussians', views: Views, bias: float = 1.0) -> torch.Tensor:
    """Assign each Gaussian a foreground label in closed form, instead of fitting one by gradient descent.

    FlashSplat's observation (Shen et al., ECCV 2024, "2D to 3D Gaussian Splatting Segmentation Solved
    Optimally"; formulation reimplemented here, none of its code used): the rendered mask is a *linear*
    function of the per-Gaussian labels, so the optimal binary assignment decouples - a Gaussian belongs
    to the object when its alpha-blending weight accumulated over foreground pixels exceeds its weight
    over background pixels, scaled by a bias that trades precision for recall.

    Those accumulated weights need no change to the rasteriser: rendering R = sum_i w_i l_i makes dR/dl_i
    exactly the blending weight w_i, so one backward pass of sum_pixels (mask - bias (1 - mask)) R per view
    yields the whole decision statistic, summed over views as the gradient accumulates. The sigmoid on the
    labels only multiplies each Gaussian's gradient by a positive constant, which cannot change the sign,
    so the existing render is reused unaltered.
    """
    if views.masks is None:
        raise ValueError('solve_labels needs masks (--labels)')
    gaussians.labels.grad = None
    with torch.enable_grad():
        for index in range(len(views.numbers)):
            rendered, alpha = gaussians.render_labels(views, [index])
            mask = views.masks[index]
            weight = torch.where(mask > 0.5, torch.ones_like(mask), -float(bias) * torch.ones_like(mask))
            (rendered[0] * weight * (alpha[0] > 0.01)).sum().backward()
    statistic = gaussians.labels.grad[:, 0].clone()
    gaussians.labels.grad = None
    return (statistic > 0).float()


def rebuild(gaussians: 'Gaussians', optimiser: torch.optim.Adam, keep: torch.Tensor, added: dict | None = None) -> None:
    """Keep the masked Gaussians, append `added`, and carry Adam's moments over (zero for new ones)."""
    for group, name in zip(optimiser.param_groups, NAMES):
        old = group['params'][0]
        extra = added[name] if added else old[:0]
        new = torch.nn.Parameter(torch.cat([old.data[keep], extra.detach()]))
        state = optimiser.state.pop(old, None)
        if state:
            for key in ('exp_avg', 'exp_avg_sq'):
                state[key] = torch.cat([state[key][keep], torch.zeros_like(extra)])
            optimiser.state[new] = state
        group['params'] = [new]
        setattr(gaussians, name, new)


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


def reset_opacity(gaussians: 'Gaussians', optimiser: torch.optim.Adam, ceiling: float = 0.01) -> None:
    """Cap every opacity at `ceiling` and clear its Adam moments (3DGS / PGSR's opacity reset): Gaussians that
    the images need regain opacity within a few hundred steps, and the rest - floaters, and surfels left
    stacked in front of the true surface - fall under the pruning threshold."""
    with torch.no_grad():
        logit = math.log(ceiling / (1 - ceiling))
        gaussians.opacities.data.clamp_(max=logit)
        state = optimiser.state.get(gaussians.opacities)
        if state:
            state['exp_avg'].zero_()
            state['exp_avg_sq'].zero_()


def densify(
    gaussians: 'Gaussians',
    optimiser: torch.optim.Adam,
    gradient: torch.Tensor,
    threshold: float,
    split_size: float,
    min_opacity: float,
    abs_gradient: torch.Tensor | None = None,
    abs_threshold: float = 0.0,
    too_big: torch.Tensor | None = None,
    abs_split_only: torch.Tensor | None = None,
    world_prune: float = 0.0,
) -> tuple[int, int, int]:
    """Clone small and split large Gaussians whose mean screen gradient exceeds `threshold` - or, with
    `abs_threshold`, whose mean absolute gradient exceeds it (AbsGS, Ye et al. 2024, as PGSR uses: summed
    per-pixel gradients cancel where a Gaussian covers detail it cannot fit, absolute ones do not); prune
    transparent ones and those flagged `too_big` on screen.

    PGSR's narrower rules (third_party/PGSR scene/gaussian_model.py, densify_and_split / densify_and_prune), each optional:
    `abs_split_only` (a per-Gaussian mask, PGSR: wider than 20 px on screen) lets the absolute gradient only split large
    Gaussians in that mask, never clone; `world_prune` prunes Gaussians larger than that world size (PGSR: 0.1 x extent)."""
    with torch.no_grad():
        grow = gradient > threshold
        size = torch.exp(gaussians.scales).max(1).values
        if abs_gradient is not None and abs_threshold > 0:
            absolute = abs_gradient > abs_threshold
            grow |= absolute if abs_split_only is None else absolute & abs_split_only & (size > split_size)
        large, small = grow & (size > split_size), grow & (size <= split_size)
        # Split: two surfels at random points of the parent's plane, 1.6× smaller.
        rotation = rotation_matrices(gaussians.quats[large])
        scale = torch.exp(gaussians.scales[large])
        if not isinstance(gaussians, Gaussians3D):
            scale = scale * torch.tensor([1.0, 1.0, 0.0], device=scale.device)  # surfels: stay in the plane
        children = []
        for _ in range(2):
            offset = torch.randn_like(scale) * scale
            children.append(gaussians.means[large] + (rotation @ offset[..., None])[..., 0])
        added = {
            'means': torch.cat(children + [gaussians.means[small]]),
            'quats': torch.cat([gaussians.quats[large]] * 2 + [gaussians.quats[small]]),
            'scales': torch.cat([gaussians.scales[large] - math.log(1.6)] * 2 + [gaussians.scales[small]]),
            'opacities': torch.cat([gaussians.opacities[large]] * 2 + [gaussians.opacities[small]]),
            'sh0': torch.cat([gaussians.sh0[large]] * 2 + [gaussians.sh0[small]]),
            'shN': torch.cat([gaussians.shN[large]] * 2 + [gaussians.shN[small]]),
            'labels': torch.cat([gaussians.labels[large]] * 2 + [gaussians.labels[small]]),
        }
        keep = ~large & (torch.sigmoid(gaussians.opacities) > min_opacity)
        if too_big is not None:
            keep &= ~too_big
        if world_prune > 0:
            keep &= size <= world_prune
        pruned = int((~keep).sum()) - int(large.sum())
    rebuild(gaussians, optimiser, keep, added)
    return int(large.sum()), int(small.sum()), pruned


class Priors:
    """Depth from several sources, each gated per pixel (after HD-VGGT's feature modulation).

    Static gate: how far a source's depth at a pixel is supported by the same source in
    neighbouring views (projected point lands within --prior-tolerance of the neighbour's depth)
    rather than contradicted (the neighbour sees through it): supports / (supports + violations),
    0.5 where no neighbour observes it. Dynamic gate, per iteration: exp(-(e / sigma)^2) of the
    source's relative difference e from the rendered depth. The prior term is the gate-weighted mean
    of min(e, clip) over sources and pixels, so a source that is wrong somewhere loses its vote there.
    """

    def __init__(
        self,
        views: 'Views',
        sources: list[tuple[str, Path]],
        near: list[list[int]],
        tolerance: float,
        sequence: Path,
        device: str,
        segments: Path | None = None,
        anchor: Path | None = None,
        judge: str = 'geometric',
        descriptor: str = 'grey',
        depth_dtype: torch.dtype = torch.float16,
    ):
        # Every source's depth for every photo, and its static gate, live in pinned CPU memory at half precision; only the
        # photos a step needs are copied to the GPU (2026-11-11: with nine sources on Truck, full-precision GPU copies would
        # take about 15 GB before any Gaussian). Relative depth error from half precision is about 5e-4, under the 0.5% gate.
        self.names = [name for name, _ in sources]
        self.device = device
        frames = len(views.numbers)
        shape = (len(sources), frames, views.height, views.width)
        pin = torch.cuda.is_available()
        # Half precision rounds each target to 1 part in 2048: at Truck's depths (8-16 map units) the steps are 3.8 mm apart,
        # up to 1.9 mm of rounding against a 5 mm scoring tolerance (2026-11-12); --prior-precision float keeps them exact
        self.depth = torch.zeros(shape, dtype=depth_dtype, pin_memory=pin)
        for s, (_, directory) in enumerate(sources):
            for i, number in enumerate(views.numbers):
                path = directory / f'{number:08d}_grounded.npy'
                if path.is_file():
                    self.depth[s, i] = torch.from_numpy(to_size(np.load(path).astype(np.float32), views)).to(
                        self.depth.dtype
                    )
        for i, n in enumerate(views.numbers):  # object pixels only
            mask = torch.from_numpy(
                to_size(cv2.imread(str(sequence / 'masks' / f'{n:08d}.png'), cv2.IMREAD_GRAYSCALE), views) > 127
            )
            self.depth[:, i] *= mask
        # Segments (recon.depth.specular_objects masks, e.g. glass found by SAM 3 and confirmed across views): inside each, a
        # candidate's own scale and offset are not trusted, only its shape. Each candidate is shifted and scaled there to the
        # strongest scale around it: a robust line fit to the anchor depth (the pass's seed) on a ring just outside the
        # segment, re-fitted to the fit's own depth every --prior-realign steps. Trust inside an object is the candidate's
        # cross-view agreement pooled over that object in every photo of it. A window a monocular model gets right in shape but at the wrong depth is moved into its frame; whether it
        # then earns weight is still decided by its agreement across views (the static gate below). Asked by the user 2026-11-11.
        self.inside = None
        self.aligned = 0
        self.objects = []  # per photo: [(object id, mask, ring)]
        if segments is not None and anchor is not None:
            self.raw = self.depth.clone()  # candidates as their models gave them, kept for realignment
            self.inside = torch.zeros((frames, views.height, views.width), dtype=torch.bool, pin_memory=pin)
            for i, n in enumerate(views.numbers):
                path = segments / f'{n:08d}_objects.npz'
                found = []
                if path.is_file():
                    d = np.load(path)
                    for m, oid in zip(d['masks'], d['ids']):
                        m = (
                            cv2.resize(m.astype(np.uint8), (views.width, views.height), interpolation=cv2.INTER_NEAREST)
                            > 0
                        )
                        ring = (cv2.dilate(m.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0) & ~m
                        found.append((int(oid), m, ring))
                        self.inside[i] |= torch.from_numpy(m)
                self.objects.append(found)
            for i, n in enumerate(views.numbers):
                base = anchor / f'{n:08d}_grounded.npy'
                if base.is_file():
                    self.align(i, to_size(np.load(base).astype(np.float32), views))
        self.static = torch.full(shape, 0.5, dtype=torch.float16, pin_memory=pin)
        v, u = torch.meshgrid(
            torch.arange(views.height, device=device), torch.arange(views.width, device=device), indexing='ij'
        )
        u, v = u.float(), v.float()
        for s in range(len(sources)):
            for i in range(frames):
                d = self.depth[s, i].to(device).float()
                if not (d > 0).any():
                    continue
                world = (backproject(d, views.K[i], u, v) - views.viewmats[i][:3, 3]) @ views.viewmats[i][:3, :3]
                support = torch.zeros_like(d)
                violation = torch.zeros_like(d)
                for j in near[i]:
                    camera = world @ views.viewmats[j][:3, :3].T + views.viewmats[j][:3, 3]
                    uj, vj, zj = project(camera, views.K[j])
                    inside = (zj > 0) & (uj >= 0) & (uj <= views.width - 1) & (vj >= 0) & (vj <= views.height - 1)
                    other = self.depth[s, j].to(device).float()
                    observed = torch.zeros_like(d)
                    observed[inside] = other[vj[inside].round().long(), uj[inside].round().long()]
                    seen = inside & (observed > 0) & (d > 0)
                    support += (seen & ((observed - zj).abs() <= tolerance * zj)).float()
                    violation += (seen & (observed > zj * (1 + tolerance))).float()
                total = support + violation
                gate = torch.where(total > 0, support / total.clamp(min=1), torch.full_like(d, 0.5)) * (d > 0)
                self.static[s, i] = gate.half().cpu()
        self.static *= self.depth > 0
        self.object_gates = {}
        if self.inside is not None:
            # trust inside an object is pooled over the object across every photo of it, per candidate: a candidate that
            # gets a window right agrees with itself there even if it is soft elsewhere, so its photo-wide gate says little
            sums = {}
            for i, found in enumerate(self.objects):
                for oid, m, _ in found:
                    mt = torch.from_numpy(m)
                    for s_ in range(len(sources)):
                        valid = mt & (self.depth[s_, i] > 0)
                        if valid.any():
                            a_, b_ = sums.get((s_, oid), (0.0, 0))
                            sums[(s_, oid)] = (
                                a_ + float(self.static[s_, i][valid].float().sum()),
                                b_ + int(valid.sum()),
                            )
            for (s_, oid), (total, count) in sums.items():
                self.object_gates[(s_, oid)] = total / max(count, 1)
            for i, found in enumerate(self.objects):
                for oid, m, _ in found:
                    mt = torch.from_numpy(m)
                    for s_ in range(len(sources)):
                        g = self.object_gates.get((s_, oid))
                        if g is not None:
                            self.static[s_, i][mt & (self.depth[s_, i] > 0)] = g
        self.photo_report = None
        if judge != 'geometric':
            # the photos judge the candidates (asked by the user 2026-11-12): each candidate's patch matching cost against the
            # neighbouring photos decides its gate; inside glass / chrome outlines the photos show reflections, so the
            # geometric gate stays there, as it does where no neighbour sees the pixel
            started = time.time()
            image = views.gray if descriptor == 'grey' else gradient_image(views.gray)
            self.geometric = self.static.clone()  # kept: every re-judging starts again from it
            self.judge, self.image, self.near, self.tolerance = judge, image, near, tolerance
            cost = photometric_costs(self.depth, image, views.K, views.viewmats, near, device)
            photo, noise, won = photometric_gate(cost, self.depth, tolerance)
            use = torch.isfinite(cost) & (self.depth > 0)
            if self.inside is not None:
                use &= ~self.inside[None]
            del cost
            for i in range(frames):  # one photo at a time: full-precision copies of every photo are large
                judged = photo[:, i] if judge == 'photometric' else self.static[:, i] * photo[:, i]
                self.static[:, i] = torch.where(use[:, i], judged, self.static[:, i])
            self.photo_report = {
                'judge': judge,
                'descriptor': descriptor,
                'cost_noise': noise,
                'seconds': time.time() - started,
                'judged_share': float(use.float().mean() / (self.depth > 0).float().mean().clamp(min=1e-9)),
                'best_share': dict(zip(self.names, won)),
            }

    def rejudge(self, views: 'Views', fit: torch.Tensor, tolerance: float) -> tuple[torch.Tensor, dict]:
        """Judge every candidate and the current fit together by the photos, with the fit's geometry deciding which
        neighbours can see each pixel (2026-11-12, the user: photometric and geometric trust should build each other).

        The fit (its depth per photo, (N, H, W)) is one more candidate: a candidate the photos rate worse than the fit (or
        than another candidate) loses its pull there, and the fit's own gate, returned per photo, tells point_trust how far
        the photos confirm it. Candidate gates are re-made from the geometric gate each time, as at setup.
        """
        started = time.time()
        sources = [self.depth[s] for s in range(self.depth.shape[0])] + [fit]
        cost = photometric_costs(
            sources, self.image, views.K, views.viewmats, self.near, self.device, visible=fit, tolerance=tolerance
        )
        photo, noise, won = photometric_gate(cost, sources, self.tolerance)
        S = self.depth.shape[0]
        fit_gate = photo[S].clone()
        for i in range(self.depth.shape[1]):
            use = torch.isfinite(cost[:S, i]) & (self.depth[:, i] > 0)
            if self.inside is not None:
                use &= ~self.inside[i][None]
            judged = photo[:S, i] if self.judge == 'photometric' else self.geometric[:, i] * photo[:S, i]
            self.static[:, i] = torch.where(use, judged, self.geometric[:, i])
        if self.inside is not None:  # through glass the photos show reflections: no verdict on the fit
            fit_gate = torch.where(self.inside, torch.ones_like(fit_gate), fit_gate)
        report = {
            'cost_noise': noise,
            'best_share': dict(zip(self.names + ['fit'], won)),
            'seconds': time.time() - started,
            'fit_gate_mean': float(fit_gate[fit > 0].float().mean()) if (fit > 0).any() else None,
        }
        return fit_gate, report

    def align(self, i: int, anchor: np.ndarray) -> None:
        """Shift and scale every candidate inside each object of photo i to `anchor` on the ring around it (robust line fit)."""
        for oid, m, ring in self.objects[i]:
            ring = ring & (anchor > 0)
            if ring.sum() < 50:
                continue
            for s_ in range(self.raw.shape[0]):
                d = self.raw[s_, i].float().numpy()
                use = ring & (d > 0)
                if use.sum() < 50:
                    continue
                x, y = d[use].astype(np.float64), anchor[use].astype(np.float64)
                a_, b_ = np.polyfit(x, y, 1)
                for _ in range(2):
                    r = y - (a_ * x + b_)
                    keep = np.abs(r - np.median(r)) <= 3 * 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-12
                    if keep.sum() < 30:
                        break
                    a_, b_ = np.polyfit(x[keep], y[keep], 1)
                if a_ <= 0:
                    continue
                inner = m & (d > 0)
                current = self.depth[s_, i].float().numpy()
                current[inner] = a_ * d[inner] + b_
                self.depth[s_, i] = torch.from_numpy(np.where(current > 0, current, 0)).to(self.depth.dtype)
                self.aligned += 1

    def add_unsupported(self, name: str, depth: torch.Tensor) -> float:
        """Add `depth` ((N, H, W), one map per photo) as one more source, only where no other source has depth, with full
        static trust and no veto by the fit (--self-prior). Returns the share of pixels it covers."""
        covered = (self.depth > 0).any(0)
        layer = torch.where(covered, torch.zeros((), dtype=self.depth.dtype), depth.cpu().to(self.depth.dtype))
        pin = self.depth.is_pinned()

        def grow(t, fill):
            out = torch.empty((t.shape[0] + 1,) + tuple(t.shape[1:]), dtype=t.dtype, pin_memory=pin)
            out[:-1] = t
            out[-1] = fill
            return out

        self.depth = grow(self.depth, layer)
        self.static = grow(self.static, (layer > 0).to(self.static.dtype))
        if getattr(self, 'geometric', None) is not None:
            self.geometric = grow(self.geometric, (layer > 0).to(self.geometric.dtype))
        self.names = self.names + [name]
        noveto = (
            self.noveto
            if self.noveto is not None
            else torch.zeros(len(self.names) - 1, dtype=torch.bool, device=self.device)
        )
        self.noveto = torch.cat([noveto, torch.ones(1, dtype=torch.bool, device=self.device)])
        return float((layer > 0).float().mean())

    pixel_trust = None  # per photo, the trust of what each pixel sees (point_trust, trust_maps)
    fit_veto = True  # --fit-veto: the dynamic gate (closeness to the current fit) weighs pulls
    noveto = None  # --prior-noveto: per source, the fit may not hold this candidate back
    combine = 'mean'  # --prior-combine: every gated candidate pulls (mean) or one per pixel (best)

    def loss(self, index: int, rendered: torch.Tensor, sigma: float, clip: float) -> torch.Tensor:
        target = self.depth[:, index].to(self.device, non_blocking=True).float()
        static = self.static[:, index].to(self.device, non_blocking=True).float()
        valid = target > 0
        error = (rendered[None] - target).abs() / target.clamp(min=1e-6)
        dynamic = torch.exp(-((error.detach() / sigma) ** 2))
        if not self.fit_veto:
            # no preference for the current fit (user, 2026-11-12: the judge picks the best, no preference for any source):
            # with mutual trust the photos already compare every candidate with the fit, so the fit no longer vetoes them
            dynamic = torch.ones_like(dynamic)
        if self.inside is not None:
            # inside a segment the current fit is the suspect (a reflection), so it may not veto a candidate there; the
            # candidate's own agreement across views (static) still weighs it
            inside = self.inside[index].to(self.device, non_blocking=True)
            dynamic = torch.where(inside[None], torch.ones_like(dynamic), dynamic)
        if self.pixel_trust is not None:
            # where the points a pixel sees are trusted the fit decides and the candidates hardly pull; where they are not,
            # the candidates pull and the fit there may not veto them
            t = self.pixel_trust[index].to(self.device, non_blocking=True).float()[None]
            trusted_dynamic, trusted_static = dynamic**t, static * (1 - t)
            if self.noveto is not None:
                trusted_dynamic = torch.where(self.noveto[:, None, None], dynamic, trusted_dynamic)
                trusted_static = torch.where(self.noveto[:, None, None], static, trusted_static)
            dynamic, static = trusted_dynamic, trusted_static
        clipped = error.clamp(max=clip)
        if self.noveto is not None:
            # a no-veto source (2026-11-12): a candidate placed only where it is believed right while the fit is grossly off
            # (e.g. COLMAP PatchMatch where it disagrees with the fit beyond the scene's own level). The fit may not hold it
            # back: no closeness gate, no trust reduction, and no clip (the clipped pull has no gradient beyond `clip`, which
            # is exactly where the fit is wrong); a plain L1 pull instead.
            nv = self.noveto[:, None, None]
            dynamic = torch.where(nv, torch.ones_like(dynamic), dynamic)
            clipped = torch.where(nv, error, clipped)
        gate = (static * dynamic) * valid
        if self.combine == 'best':
            # one candidate per pixel (2026-11-27, the user: any depth model should drop in and the pipeline work the same).
            # With every gated candidate pulling, an added source dilutes the others' share of the normalised pull and drags
            # the fit towards a blend of candidates; here only the candidate with the strongest evidence from its own
            # neighbouring views (the static gate, independent of the current fit) pulls at a pixel, so a new source changes
            # only the pixels where its evidence beats every other candidate's. Ties go to the earlier --prior.
            score = torch.where(valid, static, torch.full_like(static, -1.0))
            gate = gate * torch.zeros_like(gate).scatter_(0, score.argmax(0, keepdim=True), 1.0)
        total = gate.sum()
        return (gate * clipped).sum() / total if total > 0 else rendered.sum() * 0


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


def dump_targets(
    priors: 'Priors',
    views: 'Views',
    out: Path,
    fit_dir: Path | None,
    sigma: float,
    model: Path | None = None,
    tolerance: float = 0.005,
) -> dict:
    """Write, per photo, the depth each way of combining candidates pulls the fit towards, without training (2026-11-27, the
    user: the judge's rule should not need full reruns to compare). `mean`: the weighted median of the candidates under
    gate = static x dynamic (the minimiser of the pass's weighted L1 pull); `best`: the candidate with the highest static
    gate. The dynamic gate needs the current fit; with FIT_DIR (a trained pass's depth, e.g. the final recipe's) it is
    computed against that, else taken as 1. Each target goes to OUT/<rule>/<frame>_grounded.npy (0 = no pull); scored
    against the laser by runs/tnt_diag/gap_trace.py. Returns each candidate's share of the pixels it wins under `best`."""
    wins = torch.zeros(len(priors.names), dtype=torch.float64)
    calib = calibrate_sources(priors, views, model, tolerance) if model is not None else None
    calib_wins = torch.zeros_like(wins)
    for rule in ('mean', 'best') + (('calib',) if calib is not None else ()):
        (out / rule).mkdir(parents=True, exist_ok=True)
    for i, n in enumerate(views.numbers):
        d = priors.depth[:, i].float()
        st = priors.static[:, i].float()
        valid = d > 0
        dyn = torch.ones_like(d)
        if fit_dir is not None and (fit_dir / f'{n:08d}_grounded.npy').is_file():
            f = torch.from_numpy(to_size(np.load(fit_dir / f'{n:08d}_grounded.npy').astype(np.float32), views))[None]
            dyn = torch.where(f > 0, torch.exp(-((((f - d).abs() / d.clamp(min=1e-6)) / sigma) ** 2)), dyn)
        g = st * dyn * valid
        order = torch.argsort(torch.where(valid, d, torch.full_like(d, float('inf'))), dim=0)
        ds, gs = d.gather(0, order), g.gather(0, order)
        cum, total = gs.cumsum(0), gs.sum(0)
        k = (cum < total[None] / 2).sum(0, keepdim=True).clamp(max=len(d) - 1)
        mean = torch.where(total > 0, ds.gather(0, k)[0], torch.zeros_like(total))
        score = torch.where(valid, st, torch.full_like(st, -1.0))
        win = score.argmax(0)
        best = torch.where(valid.any(0), d.gather(0, win[None])[0], torch.zeros_like(total))
        has = valid.any(0)
        wins += torch.bincount(win[has].flatten(), minlength=len(d)).double()
        np.save(out / 'mean' / f'{n:08d}_grounded.npy', mean.numpy().astype(np.float32))
        np.save(out / 'best' / f'{n:08d}_grounded.npy', best.numpy().astype(np.float32))
        if calib is not None:
            bins = calib.shape[1]
            p_right = calib.float().gather(1, (st * bins).long().clamp(max=bins - 1).flatten(1)).view_as(st)
            cw = torch.where(valid, p_right, torch.full_like(p_right, -1.0)).argmax(0)
            calib_wins += torch.bincount(cw[has].flatten(), minlength=len(d)).double()
            np.save(
                out / 'calib' / f'{n:08d}_grounded.npy',
                torch.where(has, d.gather(0, cw[None])[0], torch.zeros_like(total)).numpy().astype(np.float32),
            )
    report = {
        'names': priors.names,
        'best_win_share': (wins / wins.sum().clamp(min=1)).tolist(),
        'static_mean': [
            float(priors.static[s][priors.depth[s] > 0].float().mean()) if (priors.depth[s] > 0).any() else 0.0
            for s in range(len(priors.names))
        ],
        'fit': str(fit_dir) if fit_dir else None,
    }
    if calib is not None:
        report['calib_win_share'] = (calib_wins / calib_wins.sum().clamp(min=1)).tolist()
        report['calib_p_right'] = [[round(float(x), 3) for x in row] for row in calib]
    (out / 'targets.json').write_text(json.dumps(report, indent=1) + '\n')
    return report


def enclosed_membrane(depth: np.ndarray) -> np.ndarray:
    """`depth` with only its enclosed gaps filled smoothly from their edges (Telea): a gap that reaches the image border is
    open space past a silhouette, not a pane in a frame, and stays empty (2026-11-11: filling it grew a cap on Ignatius's
    head, as the head's surface was carried up into the sky and floaters there kept neutral trust)."""
    holes = (depth <= 0).astype(np.uint8)
    if not holes.any():
        return depth
    _, label = cv2.connectedComponents(holes, connectivity=4)
    edge = np.unique(np.r_[label[0], label[-1], label[:, 0], label[:, -1]])
    open_space = np.isin(label, edge[edge > 0])
    filled = cv2.inpaint(depth, holes, 5, cv2.INPAINT_TELEA)
    return np.where(open_space, 0, filled).astype(np.float32)


def point_trust(
    gaussians: 'Gaussians',
    views: 'Views',
    outlines: torch.Tensor | None = None,
    membrane_gaps: str = 'enclosed',
    photo_gate: torch.Tensor | None = None,
) -> tuple[torch.Tensor, float]:
    """Each Gaussian's trust from the whole sequence, and the tolerance it used (asked by the user, 2026-11-11).

    Every photo renders the current model's depth. A Gaussian whose centre projects into a photo is supported there when the
    rendered depth lands on it, and violated when the photo sees past it to something farther. Support only counts where
    the photo does not see the point through a glass or chrome outline (--prior-segments): a reflection's virtual image is
    consistent through the glass in every photo, so only photos that see the place directly can vouch for it, while any
    photo that sees past it counts against it. Trust is (support + 1) / (support + violation + 2): 0.5 with no evidence.
    The tolerance is 3 robust deviations of the depth residual of points against the photos that see them (scene-measured).

    With `photo_gate` (Priors.rejudge: per photo and pixel, how well the photos confirm the fit against the candidates),
    a photo's geometric support counts only as far as the photos confirm the fit at that pixel, and the rest counts as
    doubt; the tolerance is measured on photo-confirmed points only (2026-11-12, mutual trust).
    """
    with torch.no_grad():
        means = gaussians.means.detach()
        n, frames = len(means), len(views.numbers)

        def project_all(j, depth):
            camera = means @ views.viewmats[j][:3, :3].T + views.viewmats[j][:3, 3]
            u, v, z = project(camera, views.K[j])
            inside = (z > 0) & (u >= 0) & (u <= views.width - 1) & (v >= 0) & (v <= views.height - 1)
            uu, vv = u.round().long().clamp(0, views.width - 1), v.round().long().clamp(0, views.height - 1)
            return inside, uu, vv, z, depth[vv, uu]

        samples = []
        for j in range(0, frames, max(1, frames // 16)):
            inside, uu, vv, z, zr = project_all(j, gaussians.depth_only(views, j, export=True))
            confirmed = inside & (zr > 0)
            if photo_gate is not None:
                confirmed &= photo_gate[j].to(means.device, non_blocking=True)[vv, uu].float() > 0.5
            r = ((zr - z).abs() / z.clamp(min=1e-6))[confirmed]
            samples.append(r[r < 0.05])
        r = torch.cat(samples)
        tolerance = float(3 * 1.4826 * r.median()) if len(r) else 0.01
        support = torch.zeros(n, device=means.device)
        violation = torch.zeros(n, device=means.device)
        for j in range(frames):
            inside, uu, vv, z, zr = project_all(j, gaussians.depth_only(views, j, export=True))
            seen = inside & (zr > 0)
            direct = seen
            if outlines is not None:
                direct = seen & ~outlines[j].to(means.device, non_blocking=True)[vv, uu]
            agree = (direct & ((zr - z).abs() <= tolerance * z)).float()
            if photo_gate is not None:
                confirm = photo_gate[j].to(means.device, non_blocking=True)[vv, uu].float()
                support += agree * confirm
                violation += agree * (1 - confirm)
            else:
                support += agree
            violation += (seen & (zr > z * (1 + tolerance))).float()
        trust = (support + 1) / (support + violation + 2)
        # A point no photo supports directly is either a real surface seen only through its own outline (a pane of glass)
        # or a reflection's virtual image. The trusted points decide which, whatever depth models were given: in every photo
        # the trusted points' depth is rendered, its gaps are filled smoothly from their edges (a window's frame spans a
        # membrane across the glass), and an unsupported point lying on that membrane in most photos keeps neutral trust,
        # while one lying behind it keeps its low trust and fades (2026-11-11: real panes faded with the reflections).
        unsupported = support < 0.5
        if unsupported.any():
            from gsplat import rasterization_2dgs

            keep = (trust > 0.5) & (support > 0)
            opacity = torch.sigmoid(gaussians.opacities) * keep.reshape(
                gaussians.opacities.shape
            )  # opacities are flat here
            on = torch.zeros(n, device=means.device)
            behind = torch.zeros(n, device=means.device)
            for j in range(frames):
                _, alphas, _, _, _, median, _ = rasterization_2dgs(
                    means,
                    F.normalize(gaussians.quats, dim=-1),
                    torch.exp(gaussians.scales),
                    opacity,
                    torch.zeros((n, 1), device=means.device),
                    views.viewmats[[j]],
                    views.K[[j]],
                    views.width,
                    views.height,
                    render_mode='ED',
                    sh_degree=None,
                )
                trusted_depth = torch.where(
                    alphas[0, ..., 0] > 0.5, median[0, ..., 0], torch.zeros_like(median[0, ..., 0])
                )
                half = trusted_depth[::2, ::2].cpu().numpy().astype(np.float32)
                if (half <= 0).all():
                    continue
                if membrane_gaps == 'enclosed':
                    filled = enclosed_membrane(half)
                else:  # every gap, as before 2026-11-11 (grew a cap on Ignatius's head)
                    holes = (half <= 0).astype(np.uint8)
                    filled = cv2.inpaint(half, holes, 5, cv2.INPAINT_TELEA) if holes.any() else half
                membrane = torch.from_numpy(filled).to(means.device)
                inside, uu, vv, z, _ = project_all(j, trusted_depth)
                pick = inside & unsupported
                m = membrane[(vv // 2).clamp(max=membrane.shape[0] - 1), (uu // 2).clamp(max=membrane.shape[1] - 1)]
                ok = pick & (m > 0)
                on += (ok & ((z - m).abs() <= tolerance * m)).float()
                behind += (ok & (z > m * (1 + tolerance))).float()
            pane = unsupported & (on > behind)
            trust = torch.where(pane, torch.full_like(trust, 0.5), trust)
        return trust, tolerance


def trust_maps(gaussians: 'Gaussians', views: 'Views', trust: torch.Tensor) -> torch.Tensor:
    """Per photo, the trust of the surface each pixel sees (trust alpha-composited with the geometry held fixed), on the CPU."""
    from gsplat import rasterization_2dgs

    out = torch.zeros(
        (len(views.numbers), views.height, views.width), dtype=torch.float16, pin_memory=torch.cuda.is_available()
    )
    with torch.no_grad():
        for j in range(len(views.numbers)):
            rendered, alphas, *_ = rasterization_2dgs(
                gaussians.means,
                F.normalize(gaussians.quats, dim=-1),
                torch.exp(gaussians.scales),
                torch.sigmoid(gaussians.opacities),
                trust[None, :, None],
                views.viewmats[[j]],
                views.K[[j]],
                views.width,
                views.height,
                render_mode='RGB',
                sh_degree=None,
            )
            value = rendered[0, ..., 0] / alphas[0, ..., 0].clamp(min=1e-3)
            out[j] = torch.where(alphas[0, ..., 0] > 0.5, value, torch.full_like(value, 0.5)).half().cpu()
    return out


def trim(
    gaussians: 'Gaussians', optimiser: torch.optim.Adam, views: 'Views', min_views: int, tolerance: float = 0.01
) -> int:
    """Prune Gaussians on the visible surface of fewer than `min_views` training views (PGSR's multi-view trim).

    A Gaussian counts as seen by a view when its centre projects inside the image and lies within
    `tolerance` (relative) of that view's rendered median depth there.
    """
    with torch.no_grad():
        seen = torch.zeros(len(gaussians.means), device=gaussians.means.device)
        for index in range(len(views.numbers)):
            rendered = gaussians.depth_only(views, index, export=True)
            camera = gaussians.means @ views.viewmats[index][:3, :3].T + views.viewmats[index][:3, 3]
            u, v, z = project(camera, views.K[index])
            inside = (z > 0) & (u >= 0) & (u <= views.width - 1) & (v >= 0) & (v <= views.height - 1)
            depth = torch.zeros_like(z)
            depth[inside] = rendered[v[inside].round().long(), u[inside].round().long()]
            seen += (inside & (depth > 0) & ((depth - z).abs() <= tolerance * z)).float()
        keep = seen >= min_views
    rebuild(gaussians, optimiser, keep)
    return int((~keep).sum())


def load_points(paths: list[Path], max_points: int):
    clouds = [o3d.io.read_point_cloud(str(path)) for path in paths]
    cloud = clouds[0]
    for other in clouds[1:]:
        cloud += other
    if len(cloud.points) > max_points:
        cloud = cloud.random_down_sample(max_points / len(cloud.points))
    xyz = np.asarray(cloud.points)
    spacing = np.asarray(cloud.compute_nearest_neighbor_distance())
    if not cloud.has_normals():  # our clouds carry the depth maps' normals
        cloud.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(16))
    rgb = np.asarray(cloud.colors) if cloud.has_colors() else np.full_like(xyz, 0.5)
    return xyz, rgb, np.asarray(cloud.normals), spacing


def to_size(image: np.ndarray, views: 'Views') -> np.ndarray:
    """A working-size map (depth, mask) at the training size, nearest neighbour (no mixing across depth edges)."""
    if image.shape[:2] == (views.height, views.width):
        return image
    return cv2.resize(image, (views.width, views.height), interpolation=cv2.INTER_NEAREST)


def depth_seeds(
    views: 'Views', depth_dir: Path, sequence: Path, count: int, rng: np.random.Generator, region: str = 'object'
):
    """Surfels from our depth maps: back-projected object (or background) pixels with the depth map's normal."""
    from recon.depth.fusion.photometric import camera_normals

    per_frame = max(1, count // len(views.numbers))
    xyz, rgb, normals = [], [], []
    for index, number in enumerate(views.numbers):
        path = depth_dir / f'{number:08d}_grounded.npy'
        mask = cv2.imread(str(sequence / 'masks' / f'{number:08d}.png'), cv2.IMREAD_GRAYSCALE)
        if not path.is_file() or mask is None:
            continue
        depth, mask = to_size(np.load(path).astype(np.float32), views), to_size(mask, views)
        K = views.K[index].cpu().numpy().astype(np.float64)
        inside = mask > 127 if region == 'object' else mask <= 127
        v, u = np.nonzero(inside & (depth > 0))
        if not len(u):
            continue
        pick = rng.choice(len(u), min(per_frame, len(u)), replace=False)
        v, u = v[pick], u[pick]
        z = depth[v, u].astype(np.float64)
        camera = np.stack(((u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z), 1)
        R, t = views.rotations[index], views.translations[index]
        xyz.append((camera - t) @ R)  # camera -> world (R is world-to-camera)
        normals.append(camera_normals(depth, K)[v, u].astype(np.float64) @ R)
        rgb.append(views.images[index].permute(1, 2, 0).cpu().numpy()[v, u])
    xyz = np.concatenate(xyz)
    # Every frame seeds the same surface, so size surfels by their spacing among all seeds.
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz))
    spacing = np.asarray(cloud.compute_nearest_neighbor_distance())
    return xyz, np.concatenate(rgb), np.concatenate(normals), spacing


def gradient_image(gray: torch.Tensor) -> torch.Tensor:
    """Sobel gradient magnitude of (N, H, W) grey images (the descriptor sweep's sharpest cost minimum, 2026-11-12)."""
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=gray.device) / 8
    out = []
    for g in gray:  # one photo at a time keeps the memory to one image
        x = F.pad(g[None, None], (1, 1, 1, 1), mode='replicate')
        gx, gy = F.conv2d(x, kx[None, None])[0, 0], F.conv2d(x, kx.T[None, None])[0, 0]
        out.append(torch.sqrt(gx**2 + gy**2 + 1e-12))
    return torch.stack(out)


def photometric_costs(
    depth,
    image: torch.Tensor,
    K: torch.Tensor,
    viewmats: torch.Tensor,
    near: list[list[int]],
    device: str,
    best: int = 3,
    chunk: int = 1 << 16,
    visible: torch.Tensor | None = None,
    tolerance: float = 0.01,
) -> torch.Tensor:
    """Each candidate's photometric matching cost at each of its pixels: (S, N, H, W), NaN where no neighbour sees it.

    A 7×7 patch around the pixel is placed on the candidate's own local plane (its depth and the normal of its depth map)
    and warped into each neighbouring photo by that plane's homography; the cost there is 1 - NCC of the two patches.
    The pixel's cost is the mean of its best `best` neighbours, so a neighbour that is occluded or sees a highlight there
    does not count against it. The plane-homography patch follows PGSR's photometric term (multiview_losses); the
    best-k aggregation follows multi-view stereo practice (e.g. COLMAP's PatchMatch). Reimplemented, no code copied.

    `depth` is (S, N, H, W) or a list of S (N, H, W) maps. With `visible` (the current fit's depth per photo, (N, H, W)),
    geometry decides which neighbours may judge a pixel (2026-11-12, the user: the two should build each other's trust):
    a neighbour counts only where the point is not hidden behind the fit's surface there (its depth within `tolerance`
    of the fit's, or nearer); the best `best` of those count.
    """
    S, (N, H, W) = len(depth), depth[0].shape
    out = torch.full((S, N, H, W), float('nan'), dtype=torch.float16)
    off = (
        torch.stack(
            torch.meshgrid(torch.arange(-3, 4, device=device), torch.arange(-3, 4, device=device), indexing='xy'), -1
        )
        .reshape(-1, 2)
        .float()
    )
    for i in range(N):
        K_r, others = K[i], [j for j in near[i] if j != i]
        if not others:
            continue
        relatives = [viewmats[j] @ torch.linalg.inv(viewmats[i]) for j in others]
        a_image = image[i]
        fit = {j: visible[j].to(device).float() for j in others} if visible is not None else None
        for s in range(S):
            d = depth[s][i].to(device).float()
            valid = d > 0
            if not valid.any():
                continue
            normal = depth_normals(d, K_r)
            v_all, u_all = torch.nonzero(valid, as_tuple=True)
            result = torch.full((len(u_all),), float('nan'), device=device)
            for start in range(0, len(u_all), chunk):
                v, u = v_all[start : start + chunk], u_all[start : start + chunk]
                n = normal[v, u]
                point = backproject(d[v, u], K_r, u.float(), v.float())
                plane = (n * point).sum(-1, keepdim=True)
                pu, pv = u.float()[:, None] + off[:, 0], v.float()[:, None] + off[:, 1]
                rays = torch.stack(
                    ((pu - K_r[0, 2]) / K_r[0, 0], (pv - K_r[1, 2]) / K_r[1, 1], torch.ones_like(pu)), -1
                )
                facing = (rays * n[:, None]).sum(-1, keepdim=True)
                facing = torch.where(facing.abs() < 1e-6, torch.full_like(facing, -1e-6), facing)
                X = rays * (plane[:, :, None] / facing)  # patch points, reference camera
                a = sample(a_image, pu, pv)
                a = a - a.mean(1, keepdim=True)
                costs = []
                for j, rel in zip(others, relatives):
                    hu, hv, hz = project(X @ rel[:3, :3].T + rel[:3, 3], K[j])
                    inside = ((hz > 0) & (hu >= 0) & (hu <= W - 1) & (hv >= 0) & (hv <= H - 1)).all(1)
                    b = sample(image[j], hu, hv)
                    b = b - b.mean(1, keepdim=True)
                    c = 1 - (a * b).sum(1) / torch.sqrt((a * a).sum(1) * (b * b).sum(1) + 1e-8)
                    if fit is not None:  # patch centre (offset 0, 0) hidden behind the fit?
                        f = fit[j][hv[:, 24].round().long().clamp(0, H - 1), hu[:, 24].round().long().clamp(0, W - 1)]
                        inside = inside & ((f <= 0) | (hz[:, 24] <= f * (1 + tolerance)))
                    costs.append(torch.where(inside, c, torch.full_like(c, float('inf'))))
                costs = torch.stack(costs, 1).sort(1).values[:, :best]
                finite = torch.isfinite(costs)
                count = finite.sum(1)
                mean = torch.where(finite, costs, torch.zeros_like(costs)).sum(1) / count.clamp(min=1)
                result[start : start + chunk] = torch.where(count > 0, mean, torch.full_like(mean, float('nan')))
            plane_cost = torch.full((H, W), float('nan'), device=device)
            plane_cost[v_all, u_all] = result
            out[s, i] = plane_cost.half().cpu()
    return out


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


def backproject(depth: torch.Tensor, K: torch.Tensor, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return torch.stack(((u - K[0, 2]) / K[0, 0] * depth, (v - K[1, 2]) / K[1, 1] * depth, depth), -1)


def project(points: torch.Tensor, K: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    z = points[..., 2].clamp(min=1e-6)
    return K[0, 0] * points[..., 0] / z + K[0, 2], K[1, 1] * points[..., 1] / z + K[1, 2], points[..., 2]


def sample(image: torch.Tensor, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Bilinear samples of a (H, W) image at pixel coordinates (any shape)."""
    height, width = image.shape
    grid = torch.stack((2 * u / (width - 1) - 1, 2 * v / (height - 1) - 1), -1).reshape(1, -1, 1, 2)
    return F.grid_sample(image[None, None], grid, align_corners=True)[0, 0, :, 0].reshape(u.shape)


def multiview_losses(
    views: Views,
    ref: int,
    other: int,
    depth_ref,
    depth_other,
    normal_ref,
    alpha_ref,
    samples: int,
    threshold: float,
    stats: dict | None = None,
    patch_step: float = 2.0,
    all_pixels: bool = False,
    ncc_scale: float = 1.0,
    squared_ncc: bool = False,
    ref_any_alpha: bool = False,
):
    """PGSR-style geometric (round-trip pixels) and photometric (plane-homography NCC) losses.

    With all_pixels the geometric term uses every valid pixel (as PGSR) and only the NCC term is sampled.
    ncc_scale < 1 matches patches on a downscaled grey image, patch_step pixels apart there. (PGSR's ncc_scale 0.5
    is the opposite: a grey image at twice the training size, 1 px apart there, i.e. patch_step 0.5 here.)
    squared_ncc: PGSR's lncc cost 1 - cc², with patches whose cost is >= 0.9 (no correlation) left out.
    """
    device = depth_ref.device
    valid = (depth_ref > 0) if ref_any_alpha else (alpha_ref > 0.5) & (depth_ref > 0)  # PGSR: any rendered depth
    v, u = torch.nonzero(valid, as_tuple=True)
    if len(u) < 100:
        return None
    if not all_pixels:
        pick = torch.randperm(len(u), device=device)[:samples]
        u, v = u[pick], v[pick]
    u, v = u.float(), v.float()
    K_r, K_o = views.K[ref], views.K[other]
    relative = views.viewmats[other] @ torch.linalg.inv(views.viewmats[ref])  # ref camera -> other camera
    R, t = relative[:3, :3], relative[:3, 3]
    d = depth_ref[v.long(), u.long()]
    point = backproject(d, K_r, u, v)
    uo, vo, zo = project(point @ R.T + t, K_o)
    inside = (zo > 0) & (uo >= 0) & (uo <= views.width - 1) & (vo >= 0) & (vo <= views.height - 1)
    d_other = sample(depth_other, uo, vo)
    back = (backproject(d_other, K_o, uo, vo) - t) @ R  # other camera -> ref camera
    ur, vr, _ = project(back, K_r)
    error = torch.sqrt((ur - u) ** 2 + (vr - v) ** 2 + 1e-12)  # finite gradient at zero
    use = inside & (d_other > 0) & (error < threshold)
    count = int(use.sum())  # one GPU sync, shared by the gate and the log
    if stats is not None:
        stats['sampled'] += len(u)
        stats['used'] += count
        stats['error_median'].append(
            float(error[inside & (d_other > 0)].median()) if (inside & (d_other > 0)).any() else float('nan')
        )
    if count < 50:
        return None
    weight = torch.exp(-error).detach()
    geometric = (weight * error)[use].mean()
    if all_pixels:  # sample for the NCC term
        pick = torch.nonzero(use, as_tuple=True)[0]
        pick = pick[torch.randperm(len(pick), device=device)[:samples]]
        u, v, point, weight, use = u[pick], v[pick], point[pick], weight[pick], use[pick]
    # Plane through the point with the rendered normal (camera frame), homography ref -> other.
    n = normal_ref[v.long(), u.long()] @ views.viewmats[ref][:3, :3].T
    n = F.normalize(n, dim=-1)
    plane = (n * point).sum(-1, keepdim=True)  # n·X = plane
    offsets = (
        torch.stack(
            torch.meshgrid(torch.arange(-3, 4, device=device), torch.arange(-3, 4, device=device), indexing='xy'), -1
        )
        .reshape(-1, 2)
        .float()
        * patch_step
        / ncc_scale
    )
    pu, pv = u[:, None] + offsets[:, 0], v[:, None] + offsets[:, 1]
    rays = torch.stack(((pu - K_r[0, 2]) / K_r[0, 0], (pv - K_r[1, 2]) / K_r[1, 1], torch.ones_like(pu)), -1)
    facing = (rays * n[:, None]).sum(-1, keepdim=True)  # negative: normals face the camera
    facing = torch.where(facing.abs() < 1e-6, torch.full_like(facing, -1e-6), facing)
    scale = plane[:, :, None] / facing  # distance along each patch ray
    hu, hv, hz = project((rays * scale) @ R.T + t, K_o)
    gray = views.gray_scaled(ncc_scale)
    to = lambda x: (x + 0.5) * ncc_scale - 0.5  # full-resolution pixel -> scaled grid
    a = sample(gray[ref], to(pu), to(pv))
    b = sample(gray[other], to(hu), to(hv))
    a, b = a - a.mean(1, keepdim=True), b - b.mean(1, keepdim=True)
    if squared_ncc:  # PGSR's lncc: 1 - cc², and patches that do not correlate (loss >= 0.9) are left out
        cost = (1 - (a * b).sum(1) ** 2 / ((a * a).sum(1) * (b * b).sum(1) + 1e-8)).clamp(0, 2)
        use = use & (cost < 0.9)
        if use.sum() < 50:
            return geometric, None
    else:
        cost = (1 - (a * b).sum(1) / torch.sqrt((a * a).sum(1) * (b * b).sum(1) + 1e-8)).clamp(0, 2)
    photometric = (weight * cost)[use].mean()
    return geometric, photometric


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('sequence', type=Path, help='Prepared sequence (frames/)')
    parser.add_argument('--model', type=Path, required=True, help='Our COLMAP text model (sparse_txt)')
    parser.add_argument('--init-points', type=Path, nargs='+', required=True, help='Our point clouds (object, scene)')
    parser.add_argument(
        '--init-depth',
        type=Path,
        help='Seed the object from these depth maps (<frame>_grounded.npy) instead of the first point '
        'cloud; the other clouds (e.g. the scene) are still used',
    )
    parser.add_argument('--depth-seeds', type=int, default=300_000, help='Object surfels drawn from --init-depth')
    parser.add_argument(
        '--background-seeds',
        type=int,
        default=0,
        help='Background surfels drawn from --init-depth outside the masks (0: use the scene cloud)',
    )
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--iterations', type=int, default=3000)
    parser.add_argument('--max-points', type=int, default=300_000)
    parser.add_argument('--neighbours', type=int, default=6)
    parser.add_argument(
        '--neighbour-select',
        choices=('band', 'covisible'),
        default='covisible',
        help='Neighbours among the frames sharing the most sparse points, ordered by viewing angle (10-35 degrees '
        'preferred; default since 2026-11-15: Barn 17 -> 41 F, Caterpillar 18 -> 45, no dev scene worse), or by '
        'angle alone (band, the earlier default)',
    )
    parser.add_argument('--geo-from', type=int, default=500)
    parser.add_argument(
        '--multiview-from',
        choices=('fixed', 'settled', 'agreement'),
        default='fixed',
        help='Switch the multi-view and normal terms on at --geo-from / --normal-from (fixed), or once the '
        'photometric fit settles: the first pass over the training views whose mean loss drop is within its '
        'standard error (settled; 2026-11-19, PGSR starts both at 7000 of 30000), or once cross-view '
        'agreement, watched on a neighbour without training on it, settles by the same test (agreement)',
    )
    parser.add_argument(
        '--stop',
        choices=('fixed', 'agreement', 'heldout', 'watch'),
        default='fixed',
        help='End training at --iterations (fixed), or once cross-view depth agreement stops improving: after '
        'growth ends, the multi-view geometric term averaged over each pass through the training views, '
        'stopping at the first pass whose drop is within its standard error (fit_settled), --iterations '
        'the ceiling (agreement; 2026-11-26: DTU scan65/69 grew facets and lost contact creases between '
        '3,000 and 10,000 steps at equal Chamfer, while 10,000 won on Tanks and Temples; Truck stopped at '
        '2253 and lost 3.6 F, so not used), or once the held-out photos (--hold-out-every) stop improving: '
        'after growth, at each pass through the training views, their exposure-matched photometric error, '
        'stopping at the first pass whose paired drop is within its standard error (heldout). The step is '
        'saved as stopped_at for a second pass on every photo with that many --iterations; watch logs the '
        'held-out curve without stopping (diagnosis)',
    )
    parser.add_argument(
        '--self-prior',
        choices=('off', 'agreement'),
        default='off',
        help='Once cross-view depth agreement stops improving after growth (the --stop agreement test, used here '
        'without stopping), render the fit\'s depth for every photo and keep it as one more prior, named '
        'self, only where no other prior has depth, never vetoed by the fit: regions no candidate covers '
        '(untextured or occluded surface) keep the geometry they had once it settled instead of drifting '
        'into facets or thinning out with further steps (off; 2026-11-26, DTU scan65/69)',
    )
    parser.add_argument('--normal-weight', type=float, default=0.015)
    parser.add_argument('--normal-from', type=int, default=0, help='First iteration of the depth-normal loss')
    parser.add_argument('--geo-weight', type=float, default=0.03)
    parser.add_argument('--ncc-weight', type=float, default=0.15)
    parser.add_argument('--geo-threshold', type=float, default=1.0, help='Round-trip error (pixels) still used')
    parser.add_argument('--samples', type=int, default=102400)
    parser.add_argument(
        '--patch-step',
        type=float,
        default=0.5,
        help='Pixels between the 7×7 NCC patch samples (at --ncc-scale); 0.5 as PGSR (3.5-px patch)',
    )
    parser.add_argument(
        '--ncc-scale', type=float, default=1.0, help='Resolution of the grey images patches are matched on'
    )
    parser.add_argument(
        '--geo-all-pixels',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='Geometric term on every valid pixel (PGSR)',
    )
    parser.add_argument(
        '--pgsr-normal-loss',
        action=argparse.BooleanOptionalAction,
        default=True,
        help="L1 between rendered and depth normals weighted by (1 - image gradient)² (PGSR's single-view loss)",
    )
    parser.add_argument(
        '--squared-ncc',
        action=argparse.BooleanOptionalAction,
        default=True,
        help="PGSR's NCC cost: 1 - cc², leaving out patches that do not correlate (cost >= 0.9)",
    )
    parser.add_argument(
        '--position-lr',
        type=float,
        nargs=2,
        default=(1.6e-4, 1.6e-6),
        metavar=('START', 'END'),
        help='Position learning rate × scene radius, decayed exponentially (3DGS / PGSR defaults)',
    )
    parser.add_argument(
        '--train-images',
        type=Path,
        help='Train on these photos (<frame>.png, e.g. the full-resolution undistorted photos LENS/image) instead '
        'of the working frames; intrinsics are scaled to them and depth is still exported at the working size',
    )
    parser.add_argument(
        '--export-also',
        type=Path,
        help='Also write the depth in the other export mode (median <-> expected) to this folder, from the same Gaussians',
    )
    parser.add_argument(
        '--export-gaussians',
        type=Path,
        help='Also write the fitted Gaussians as a 3DGS-layout PLY (recon.surface.splat_views)',
    )
    parser.add_argument(
        '--principal-shift',
        type=float,
        default=0.0,
        help='Shift our principal point (pixels) for --init-gaussians fitted in another frame (PGSR: 0.5)',
    )
    parser.add_argument(
        '--init-gaussians',
        type=Path,
        help='Start from trained 3D Gaussians (3DGS / PGSR point_cloud.ply in a normalised frame) instead '
        'of seeding; with --init-frame LANDMARKS the frame is undone as twodgs.normalisation',
    )
    parser.add_argument(
        '--schedule-iterations',
        type=int,
        default=0,
        help='Decay the position learning rate over this many iterations instead of --iterations (to stop a '
        'run part-way through a longer schedule, e.g. at 7k of 30k; 0 = --iterations)',
    )
    parser.add_argument('--init-frame', type=Path, help='Landmarks the --init-gaussians frame was normalised by')
    parser.add_argument(
        '--trim-every', type=int, default=0, help='Multi-view trim every N iterations (PGSR: 1000; 0 = off)'
    )
    parser.add_argument('--trim-views', type=int, default=2, help='Prune Gaussians seen on the surface by fewer views')
    parser.add_argument(
        '--sh-degree', type=int, default=3, help='Spherical-harmonic colour degree, raised every 1000 iterations'
    )
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument(
        '--membrane-gaps',
        choices=('enclosed', 'all'),
        default='enclosed',
        help='Which gaps in the trusted depth the per-point trust\'s membrane spans: enclosed (a pane in its frame; '
        'the default since 2026-11-11) or all (also open space past a silhouette)',
    )
    parser.add_argument(
        '--log-every', type=int, default=0, help='Print loss terms and multi-view usage every N iterations'
    )
    parser.add_argument(
        '--prior',
        nargs=2,
        action='append',
        default=[],
        metavar=('NAME', 'DIR'),
        help='A depth source kept as a gated prior (repeat for several)',
    )
    parser.add_argument('--prior-weight', type=float, default=0.0)
    parser.add_argument(
        '--labels',
        type=Path,
        help='Object masks (<frame>.png) to supervise a per-Gaussian foreground label, for 3D '
        'segmentation after an unmasked reconstruction; the label never moves the geometry',
    )
    parser.add_argument('--label-weight', type=float, default=0.5)
    parser.add_argument('--label-from', type=int, default=500, help='Iteration the label loss starts at')
    parser.add_argument('--export-labels', type=Path, help='Write means and foreground probability as .npz')
    parser.add_argument(
        '--label-solver',
        choices=('fit', 'closed-form'),
        default='fit',
        help="fit trains the label by cross-entropy; closed-form solves it optimally in one "
        "pass per view (FlashSplat's formulation), which needs no label loss at all",
    )
    parser.add_argument(
        '--label-bias',
        type=float,
        default=1.0,
        help='Background weight in the closed-form solve; above 1 demands more foreground '
        'evidence (higher precision), below 1 keeps more surface (higher recall)',
    )
    parser.add_argument('--prior-sigma', type=float, default=0.005, help='Dynamic gate width (relative depth)')
    parser.add_argument(
        '--point-trust',
        type=int,
        default=0,
        help='Every N steps, each Gaussian\'s trust from the whole sequence (point_trust) guides the points: 0 off',
    )
    parser.add_argument(
        '--trust-fade',
        type=float,
        default=0.1,
        help='With --point-trust: weight of the fade on points seen past more than supported',
    )
    parser.add_argument(
        '--prior-realign',
        type=int,
        default=500,
        help='With --prior-segments: re-fit the alignment to the current fit every N steps (0: only at the start)',
    )
    parser.add_argument(
        '--prior-segments',
        type=Path,
        help='Object masks (<frame>_objects.npz, recon.depth.specular_objects): inside them each prior is shifted and '
        'scaled to --init-depth on the surrounding ring, and the current fit may not veto it',
    )
    parser.add_argument('--prior-clip', type=float, default=0.01, help='Cap on the per-pixel relative difference')
    parser.add_argument(
        '--prior-tolerance', type=float, default=0.005, help='Static gate: relative agreement across views'
    )
    parser.add_argument(
        '--anchor-share',
        type=float,
        default=0.0,
        help="Structure-from-motion anchors: the camera solve's sparse points pull the rendered depth (robust, each "
        'weighed by its own depth uncertainty); scaled at the first step to this share of the candidate pulls (0: off)',
    )
    parser.add_argument(
        '--vignette',
        choices=('off', 'learn'),
        default='off',
        help='Learn one radial brightness falloff for the camera (1 + a r^2 + b r^4) applied to the render',
    )
    parser.add_argument(
        '--edge-weight',
        choices=('off', 'adaptive'),
        default='off',
        help="Weigh the colour loss per image ring by the fit's own running colour error there",
    )
    parser.add_argument(
        '--prior-noveto',
        action='append',
        default=[],
        metavar='NAME',
        help='A --prior the fit may not hold back (no closeness gate, no trust reduction, no clip; repeatable)',
    )
    parser.add_argument(
        '--fit-veto',
        choices=('on', 'off'),
        default='on',
        help="Whether a candidate's pull is weighed by its closeness to the current fit (on), or not at all (off: "
        'the photos decide, through --prior-judge photometric and --rejudge-every)',
    )
    parser.add_argument(
        '--prior-combine',
        choices=('mean', 'best'),
        default='mean',
        help='How candidates share a pixel: every gated candidate pulls, weighted (mean), or only the one with the '
        "strongest cross-view evidence (best), so an added candidate cannot dilute or blend the others' pull",
    )
    parser.add_argument(
        '--dump-targets',
        type=Path,
        metavar='DIR',
        help='Write each candidate-combining rule\'s per-pixel pull target (mean, best) to DIR and exit before training',
    )
    parser.add_argument(
        '--dump-fit',
        type=Path,
        metavar='DIR',
        help='With --dump-targets: a trained depth standing in for the current fit',
    )
    parser.add_argument(
        '--prior-precision',
        choices=('half', 'float'),
        default='half',
        help='Storage of the candidate depths (the pull targets): half saves memory but rounds each to 1 part in 2048',
    )
    parser.add_argument(
        '--prior-judge',
        choices=('geometric', 'photometric', 'both'),
        default='geometric',
        help="What decides each candidate's gate: its agreement with itself across views (geometric), how well the "
        'photos match at its depth against the other candidates (photometric), or both multiplied',
    )
    parser.add_argument(
        '--rejudge-every',
        type=int,
        default=0,
        help='With --prior-judge photometric/both and --point-trust: every N steps (a multiple of --point-trust) the '
        'photos re-judge the candidates and the current fit together, the fit deciding which photos see each '
        'pixel, and point trust counts geometric support only as far as the photos confirm the fit (0: off)',
    )
    parser.add_argument(
        '--photo-descriptor',
        choices=('grey', 'gradient'),
        default='grey',
        help='Image the photometric judge matches patches on: grey, or its gradient magnitude',
    )
    parser.add_argument(
        '--prior-static',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='Use the cross-view static gate (off: every source pixel weighs 1)',
    )
    parser.add_argument(
        '--hold-out-every',
        type=int,
        default=0,
        help='Leave every Nth photo out of the fit and score each Gaussian on them (0 = off)',
    )
    parser.add_argument('--hold-out-offset', type=int, default=4)
    parser.add_argument(
        '--novel-views',
        action='store_true',
        help='Also render a camera halfway between each pair of consecutive '
        'training cameras: OUTPUT/novel/<k>_render.npy (RGB) and <k>_depth.npy, cameras in novel/cameras.npz',
    )
    parser.add_argument(
        '--pose-from',
        type=int,
        default=0,
        help='Refine every camera pose from this iteration (0 = off); cameras written to OUTPUT/poses',
    )
    parser.add_argument(
        '--pose-lr',
        type=float,
        default=1e-4,
        help='Adam step for the pose correction (radians; translation in scene radii)',
    )
    parser.add_argument(
        '--trajectory', type=Path, help='Trajectory to rewrite with refined poses (default MODEL/../export)'
    )
    parser.add_argument(
        '--exposure-from',
        type=int,
        default=300,
        help='Learn a gain and offset per photo from this iteration (PGSR: 1000 of 30k; 0 = off)',
    )
    parser.add_argument('--densify-from', type=int, default=500)
    parser.add_argument('--densify-until', type=int, default=1500, help='0 turns densification off')
    parser.add_argument(
        '--snapshots',
        type=int,
        default=0,
        help='Also export depth at this many evenly spaced steps after growth stops (the last is the final '
        'depth) into OUTPUT/snapshots/<step>/, for a snapshot ensemble (runs/tnt_diag/depth_median.py). '
        '0 = off',
    )
    parser.add_argument(
        '--fused-ssim',
        action='store_true',
        help='SSIM loss through the fused-ssim CUDA kernel (same window and constants; Taming 3DGS speed-up)',
    )
    parser.add_argument(
        '--selective-adam',
        action='store_true',
        help="gsplat's SelectiveAdam: Gaussians without a gradient this step keep their parameters and moments "
        '(Taming 3DGS speed-up; an approximation of Adam, measured before use)',
    )
    parser.add_argument('--densify-every', type=int, default=100)
    parser.add_argument(
        '--representation',
        choices=('surfel', 'planar', 'planar-isotropic'),
        default='planar',
        help='PGSR-style flattened 3D Gaussians with plane depth (default since 2026-11-16: higher Tanks and '
        'Temples F on every development scene and both protocols, DTU unchanged; docs/LOG.md), 2DGS '
        'surfels, or planar starting round and unrotated as PGSR does from SfM points',
    )
    parser.add_argument(
        '--opacity-reset-every',
        type=int,
        default=0,
        help='During densification, cap opacities at 0.01 every N iterations (PGSR / 3DGS: 3000; 0 = off)',
    )
    parser.add_argument(
        '--abs-grad-threshold',
        type=float,
        default=0.0,
        help='Also grow Gaussians whose mean absolute screen gradient exceeds this (PGSR: 0.0008; 0 = off)',
    )
    parser.add_argument(
        '--max-screen-size',
        type=float,
        default=0.0,
        help='After the first opacity reset, prune Gaussians wider than this many pixels (PGSR: 20; 0 = off)',
    )
    parser.add_argument(
        '--abs-split-pixels',
        type=float,
        default=0.0,
        help='Let the absolute gradient only split Gaussians wider than this many pixels on screen, never clone '
        '(PGSR: 20; 0 = it grows any Gaussian)',
    )
    parser.add_argument(
        '--world-prune',
        type=float,
        default=0.0,
        help='While densifying, prune Gaussians larger than this x scene radius (PGSR: 0.1; 0 = off)',
    )
    parser.add_argument(
        '--densify-all-losses',
        action='store_true',
        help='Densification statistics from the geometry render\'s screen gradients as well as the colour '
        'render\'s, as PGSR, whose single render carries every loss (planar Gaussians; diagnostic)',
    )
    parser.add_argument(
        '--geo-ref-any-alpha',
        action='store_true',
        help='Multi-view terms on every pixel with rendered depth, as PGSR, not only where alpha > 0.5 (diagnostic)',
    )
    parser.add_argument(
        '--geo-detach-other',
        action='store_true',
        help='No gradient into the neighbour view\'s depth through the multi-view terms (diagnostic)',
    )
    parser.add_argument(
        '--opaque-other',
        action='store_true',
        help='Multi-view terms read the neighbour view\'s depth only where it is opaque (alpha > 0.5, as the '
        'reference view and the export), not wherever any Gaussian covers it: after an opacity reset a '
        'translucent pixel\'s depth blends the near surface with the background seen through a gap',
    )
    parser.add_argument(
        '--mip-filter',
        action='store_true',
        help="Mip-Splatting's 3D filter on the in-plane axes: no Gaussian finer than its nearest view resolves",
    )
    parser.add_argument(
        '--ray-colour',
        type=float,
        default=0.0,
        help="AmbiSuR's ray-colour variance, summed over pixels, at this weight (theirs 1e-5; 0 = off)",
    )
    parser.add_argument(
        '--pca-weight',
        type=float,
        default=0.0,
        help="PCAsplat's local-PCA regulariser, this weight rising x10 by the end (theirs 1; 0 = off); starts with "
        "the multi-view terms; its normal term takes --normal-weight",
    )
    parser.add_argument(
        '--pca-neighbours', type=int, default=16, help='Neighbourhood size of --pca-weight (the paper gives none)'
    )
    parser.add_argument(
        '--appearance',
        choices=('off', 'cnn'),
        default='off',
        help='Decoupled appearance (VastGaussian / GOF): a per-photo gain map from a small CNN, in the L1 term',
    )
    parser.add_argument(
        '--min-opacity',
        type=float,
        default=0.005,
        help='Prune Gaussians below this opacity while densifying (3DGS / PGSR default 0.005; PGSR T&T script 0.05)',
    )
    parser.add_argument(
        '--grad-threshold', type=float, default=0.0002, help='Mean screen-space gradient that triggers growth'
    )
    parser.add_argument(
        '--split-size', type=float, default=0.01, help='Surfels larger than this × scene radius are split'
    )
    parser.add_argument(
        '--export',
        choices=('median', 'expected'),
        default='median',
        help='Depth written out: where accumulated opacity passes 0.5 (2DGS), or the alpha-weighted mean',
    )
    parser.add_argument('--init-opacity', type=float, default=0.9)
    parser.add_argument(
        '--init-size', type=float, default=0.7, help='Starting surfel radius / nearest-neighbour spacing'
    )
    args = parser.parse_args()
    if args.stop in ('heldout', 'watch') and not args.hold_out_every:
        parser.error('--stop heldout needs --hold-out-every')
    global FUSED_SSIM
    FUSED_SSIM = args.fused_ssim
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = 'cuda'
    started = time.time()
    views = Views(args.sequence, args.model, device, args.principal_shift, args.labels, args.train_images)
    shared = covisibility(args.model, views.numbers) if args.neighbour_select == 'covisible' else None
    near = neighbours(views.rotations, views.translations, args.neighbours, (10.0, 35.0), shared)
    if args.init_depth is not None:
        parts = [depth_seeds(views, args.init_depth, args.sequence, args.depth_seeds, rng)]
        if args.background_seeds > 0:
            parts.append(depth_seeds(views, args.init_depth, args.sequence, args.background_seeds, rng, 'background'))
        elif len(args.init_points) > 1:
            parts.append(load_points(args.init_points[1:], args.max_points))
        xyz, rgb, normals, spacing = (np.concatenate(values) for values in zip(*parts))
    else:
        xyz, rgb, normals, spacing = load_points(args.init_points, args.max_points)
    if args.init_gaussians is not None:
        from recon.evaluation.baselines.twodgs import normalisation

        center, radius = normalisation(args.init_frame) if args.init_frame is not None else (np.zeros(3), 1.0)
        gaussians = load_gaussians(args.init_gaussians, device, center, radius)
    else:
        if args.representation == 'surfel':
            gaussians = Gaussians(xyz, rgb, normals, spacing, device, args.init_opacity, args.init_size)
            gaussians.export = args.export
        else:  # PGSR's flattened 3D Gaussians with plane depth
            gaussians = Gaussians3D(
                xyz,
                rgb,
                normals,
                spacing,
                device,
                args.init_opacity,
                args.init_size,
                isotropic=args.representation == 'planar-isotropic',
            )
    horizon = args.schedule_iterations or args.iterations  # learning-rate decay length
    lr = lambda start, end, step: start * (end / start) ** min(step / horizon, 1)
    groups = [
        {'params': [gaussians.means], 'lr': args.position_lr[0] * views.radius, 'name': 'means'},
        {'params': [gaussians.quats], 'lr': 1e-3},
        {'params': [gaussians.scales], 'lr': 5e-3},
        {'params': [gaussians.opacities], 'lr': 5e-2},
        {'params': [gaussians.sh0], 'lr': 2.5e-3},
        {'params': [gaussians.shN], 'lr': 2.5e-3 / 20},
        {'params': [gaussians.labels], 'lr': 5e-2},
    ]
    if args.selective_adam:  # gsplat's SelectiveAdam (Taming 3DGS): only Gaussians with a gradient this step move
        from gsplat.optimizers import SelectiveAdam

        optimiser = SelectiveAdam(groups, eps=1e-15, betas=(0.9, 0.999))
    else:
        optimiser = torch.optim.Adam(groups, eps=1e-15)
    pose_delta = pose_optimiser = None
    base_viewmats = views.viewmats.clone()
    if args.pose_from:
        pose_delta = torch.zeros(len(views.numbers), 6, device=device, requires_grad=True)
        pose_optimiser = torch.optim.Adam([pose_delta], lr=args.pose_lr)
    exposure = exposure_optimiser = None
    # Lens vignetting and frame edges (2026-11-12): the same sparse point is about 14% darker near Truck's corners than at the
    # centre (9% on Ignatius), which the per-photo gain and offset cannot model. --vignette learn fits one radial falloff
    # 1 + a r^2 + b r^4 for the camera, applied to the render; --edge-weight adaptive weighs the colour loss per radius by
    # the fit's own running colour error there (median over radii / that radius, at most 1), so less reliable rings count less.
    yy, xx = torch.meshgrid(
        torch.arange(views.height, device=device, dtype=torch.float32),
        torch.arange(views.width, device=device, dtype=torch.float32),
        indexing='ij',
    )
    r2 = ((xx + 0.5 - views.width / 2) ** 2 + (yy + 0.5 - views.height / 2) ** 2) / (
        (views.width / 2) ** 2 + (views.height / 2) ** 2
    )
    vignette = vignette_optimiser = None
    # Structure-from-motion anchors (2026-11-12, the user: feed the classical methods to the judge): every sparse point of the
    # camera solve observed in a photo pulls the rendered depth at its pixel toward the point's depth, through a robust Cauchy
    # penalty on the difference in units of the point's own closed-form depth uncertainty (recon.cameras.point_uncertainty,
    # calibrated against the fit), so well-triangulated points pull hard and silhouette outliers cannot dominate. Its scale is
    # set once, at the first step, to --anchor-share times the candidate pulls' (or the colour loss's) size: no tuned weight.
    anchors, anchor_scale, anchor_log = {}, None, []
    if args.anchor_share > 0:
        from recon.cameras.point_uncertainty import load as load_points_uncertainty

        sp = load_points_uncertainty(args.model)
        k = views.width / sp['size'][0]  # training on larger photos scales the pixels
        index = {n: i for i, n in enumerate(views.numbers)}
        for fr in np.unique(sp['frame']):
            if int(fr) not in index:
                continue
            m = sp['frame'] == fr
            anchors[index[int(fr)]] = tuple(
                torch.tensor(x, dtype=torch.float32, device=device)
                for x in (
                    (sp['u'][m] + 0.5) * k - 0.5,
                    (sp['v'][m] + 0.5) * k - 0.5,
                    sp['depth'][m],
                    sp['rel_sigma'][m],
                )
            )
    if args.vignette == 'learn':
        vignette = torch.zeros(2, device=device, requires_grad=True)
        vignette_optimiser = torch.optim.Adam([vignette], lr=1e-3)
    ring = (r2.sqrt() * 10).long().clamp(max=9)  # 10 rings out to the corners
    ring_error, ring_weight = torch.full((10,), float('nan'), device=device), torch.ones(10, device=device)
    if args.exposure_from:
        exposure = torch.zeros(len(views.numbers), 2, device=device, requires_grad=True)
        exposure_optimiser = torch.optim.Adam([exposure], lr=1e-3, betas=(0.9, 0.99))
    appearance = appearance_optimiser = None
    if args.appearance == 'cnn':
        appearance = Appearance(len(views.numbers)).to(device)
        appearance_optimiser = torch.optim.Adam(appearance.parameters(), lr=1e-3)
    if (args.mip_filter or args.ray_colour or args.pca_weight) and not isinstance(gaussians, Gaussians3D):
        parser.error('--mip-filter, --ray-colour and --pca-weight need --representation planar')
    gaussians.ray_colour = args.ray_colour > 0
    pca_index, pca_start, pca_log = None, None, []
    priors = None
    if args.prior and args.prior_weight > 0:
        priors = Priors(
            views,
            [(name, Path(directory)) for name, directory in args.prior],
            near,
            args.prior_tolerance,
            args.sequence,
            device,
            args.prior_segments,
            args.init_depth if args.prior_segments else None,
            args.prior_judge,
            args.photo_descriptor,
            torch.float32 if args.prior_precision == 'float' else torch.float16,
        )
        if priors.photo_report:
            print(
                f"photometric judge: cost noise {priors.photo_report['cost_noise']}, judged {priors.photo_report['judged_share']:.0%} "
                f"of candidate pixels, best {priors.photo_report['best_share']}, {priors.photo_report['seconds']:.0f} s",
                flush=True,
            )
        if not args.prior_static:
            priors.static = (priors.depth > 0).half()
        priors.fit_veto = args.fit_veto == 'on'
        priors.combine = args.prior_combine
        if args.prior_noveto:
            unknown = set(args.prior_noveto) - set(priors.names)
            if unknown:
                parser.error(f'--prior-noveto names no --prior: {sorted(unknown)}')
            priors.noveto = torch.tensor([n in args.prior_noveto for n in priors.names], device=device)
    if args.dump_targets:
        if priors is None:
            parser.error('--dump-targets needs --prior')
        report = dump_targets(
            priors, views, args.dump_targets, args.dump_fit, args.prior_sigma, args.model, args.prior_tolerance
        )
        print('targets:', json.dumps(report), flush=True)
        return
    setup = time.time() - started
    order = []
    held_out = (
        set(range(args.hold_out_offset, len(views.numbers), args.hold_out_every)) if args.hold_out_every else set()
    )
    train = [i for i in range(len(views.numbers)) if i not in held_out]
    near = [[j for j in others if j not in held_out] for others in near]
    accum = torch.zeros(len(gaussians.means), device=device)
    count = torch.zeros_like(accum)
    accum_abs, biggest = torch.zeros_like(accum), torch.zeros_like(accum)
    gaussians.absgrad = args.abs_grad_threshold > 0
    grown = {'split': 0, 'cloned': 0, 'pruned': 0, 'opacity_resets': 0}
    stats = {
        'sampled': 0,
        'used': 0,
        'error_median': [],
        'terms': {'rgb': [], 'normal': [], 'geo': [], 'ncc': []},
        'active': 0,
        'steps': 0,
    }
    start_degree = gaussians.sh_degree  # loaded Gaussians keep theirs
    trust, trust_log, rejudge_log, fit_gate = None, [], [], None
    settled_at, pass_losses, last_pass, pass_steps = None, [], None, 0  # --multiview-from settled / agreement
    stopped_at, stop_losses, stop_last, stop_steps, stop_now = None, [], None, 0, False  # --stop
    heldout_curve, self_at, self_share = [], None, None
    snapshot_steps = snapshot_schedule(args.snapshots, args.densify_until, args.iterations)
    # GS_PROFILE=FIRST:LAST profiles those steps with torch.profiler and writes the per-operation table to
    # OUTPUT/profile.txt (2026-11-24: find where a training step's time goes before more speed work)
    window = [int(x) for x in os.environ['GS_PROFILE'].split(':')] if os.environ.get('GS_PROFILE') else None
    profiler = None
    for step in range(args.iterations):
        if stop_now:
            break
        if window and step == window[0]:
            profiler = torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                record_shapes=False,
            )
            profiler.__enter__()
        if profiler is not None and step == window[1]:
            torch.cuda.synchronize()
            profiler.__exit__(None, None, None)
            args.output_dir.mkdir(parents=True, exist_ok=True)
            table = profiler.key_averages().table(sort_by='cuda_time_total', row_limit=40)
            table_cpu = profiler.key_averages().table(sort_by='cpu_time_total', row_limit=25)
            (args.output_dir / 'profile.txt').write_text(
                f'steps {window[0]}-{window[1]}\n\nby GPU time\n{table}\n\nby CPU time\n{table_cpu}\n'
            )
            profiler = None
        optimiser.param_groups[0]['lr'] = lr(*args.position_lr, step) * views.radius
        if args.mip_filter and (
            gaussians.filter3d is None
            or len(gaussians.filter3d) != len(gaussians.means)
            or step % args.densify_every == 0
        ):
            gaussians.filter3d = mip_filter(
                gaussians, views, train
            )  # as Mip-Splatting: after growth and every 100 steps
        gaussians.sh_degree = max(start_degree, min(args.sh_degree, step // 1000))
        if not order:
            order = list(rng.permutation(train))
        ref = int(order.pop())
        if args.point_trust and step > 0 and step % args.point_trust == 0:
            if (
                args.rejudge_every
                and priors is not None
                and getattr(priors, 'judge', 'geometric') != 'geometric'
                and step % args.rejudge_every == 0
            ):
                with torch.no_grad():
                    fit = torch.stack(
                        [
                            gaussians.depth_only(views, i, export=True).to(priors.depth.dtype).cpu()
                            for i in range(len(views.numbers))
                        ]
                    )
                fit_gate, judged = priors.rejudge(
                    views, fit, trust_log[-1]['tolerance'] if trust_log else args.prior_tolerance * 2
                )
                del fit
                judged['step'] = step
                rejudge_log.append(judged)
                print(
                    f"rejudged at {step}: fit confirmed {judged['fit_gate_mean']}, best {judged['best_share']}, {judged['seconds']:.0f} s",
                    flush=True,
                )
            trust, trust_tol = point_trust(
                gaussians, views, priors.inside if priors is not None else None, args.membrane_gaps, fit_gate
            )
            trust_log.append(
                {
                    'step': step,
                    'tolerance': trust_tol,
                    'mean': float(trust.mean()),
                    'low_share': float((trust < 0.5).float().mean()),
                    'neutral_share': float((trust == 0.5).float().mean()),
                    'gaussians': len(trust),
                }
            )
            if priors is not None:
                priors.pixel_trust = trust_maps(gaussians, views, trust)
        if (
            priors is not None
            and priors.inside is not None
            and args.prior_realign
            and step > 0
            and step % args.prior_realign == 0
        ):
            # the alignment follows the fit: candidates are re-fitted to the fit's own depth on each object's ring
            with torch.no_grad():
                for i in range(len(views.numbers)):
                    if priors.objects[i]:
                        priors.align(i, gaussians.depth_only(views, i, export=True).float().cpu().numpy())
        if pose_delta is not None and step >= args.pose_from:
            views.viewmats = refined_viewmats(base_viewmats, pose_delta, views.radius)
        out = gaussians(views, ref)
        densifying = args.densify_from <= step < args.densify_until
        if densifying:
            out['gradient'].retain_grad()
            if args.densify_all_losses and 'geometry_gradient' in out:
                out['geometry_gradient'].retain_grad()
        image, depth, alpha = out['image'], out['depth'], out['alpha']
        normals_r, surface = out['normal'], out['depth_normal']
        target = views.images[ref]
        if vignette is not None:
            image = image * (1 + vignette[0] * r2 + vignette[1] * r2 * r2)
        structure = 1 - ssim(image, target)
        compensated = image
        if exposure is not None and step >= args.exposure_from and float(structure) < 0.5:
            compensated = torch.exp(exposure[ref, 0]) * image + exposure[ref, 1]
        if appearance is not None and step >= args.exposure_from:
            compensated = compensated * appearance(image.detach(), ref)
        if args.edge_weight == 'adaptive':
            residual = (compensated - target).abs().mean(0)
            with torch.no_grad():
                per_ring = torch.zeros(10, device=device).scatter_add_(
                    0, ring.flatten(), residual.flatten()
                ) / torch.bincount(ring.flatten(), minlength=10).clamp(min=1)
                ring_error = torch.where(torch.isnan(ring_error), per_ring, 0.99 * ring_error + 0.01 * per_ring)
                ring_weight = (ring_error.median() / ring_error.clamp(min=1e-9)).clamp(max=1)
            w = ring_weight[ring]
            rgb_loss = 0.8 * (w * residual).sum() / w.sum() + 0.2 * structure
        else:
            rgb_loss = 0.8 * (compensated - target).abs().mean() + 0.2 * structure
        if args.pgsr_normal_loss:
            normal_loss = (views.gradient_weight(ref) * (surface * alpha[..., None] - normals_r).abs().sum(-1)).mean()
        else:
            normal_loss = (alpha * (1 - (normals_r * surface).sum(-1))).mean()
        if args.multiview_from in ('settled', 'agreement'):
            normal_on = geo_on = settled_at is not None and step >= settled_at
            if settled_at is None:
                if args.multiview_from == 'settled':
                    pass_losses.append(rgb_loss.detach())
                elif near[ref]:  # watch cross-view agreement without training on it
                    with torch.no_grad():
                        other = int(near[ref][rng.integers(len(near[ref]))])
                        watched = multiview_losses(
                            views,
                            ref,
                            other,
                            depth.detach(),
                            gaussians.depth_only(views, other, opaque=args.opaque_other),
                            normals_r.detach(),
                            alpha.detach(),
                            args.samples,
                            args.geo_threshold,
                            None,
                            args.patch_step,
                            args.geo_all_pixels,
                            args.ncc_scale,
                            args.squared_ncc,
                            args.geo_ref_any_alpha,
                        )
                    if watched is not None:
                        pass_losses.append(watched[0].detach())
                pass_steps += 1
                if pass_steps == len(train):  # one pass over the training views
                    current = torch.stack(pass_losses).float() if pass_losses else torch.zeros(0)
                    pass_losses, pass_steps = [], 0
                    if last_pass is not None and fit_settled(last_pass, current):
                        settled_at = step + 1
                        print(
                            f'{"photometric fit" if args.multiview_from == "settled" else "cross-view agreement"} settled at '
                            f'{settled_at}: multi-view and normal terms on',
                            flush=True,
                        )
                    last_pass = current
        else:
            normal_on, geo_on = step >= args.normal_from, step >= args.geo_from
        loss = rgb_loss + (args.normal_weight if normal_on else 0.0) * normal_loss + out['regulariser']
        if 'ray_colour' in out:
            loss = loss + args.ray_colour * out['ray_colour']
        if args.pca_weight and geo_on:
            if pca_start is None:
                pca_start = step
            if pca_index is None or len(pca_index) != len(gaussians.means) or (step - pca_start) % 500 == 0:
                pca_index = pca_neighbours(gaussians.means, args.pca_neighbours)
            eigen, alignment = pca_losses(gaussians, pca_index, batch=1 << 16)
            weight = args.pca_weight * (
                1 + 9 * (step - pca_start) / max(args.iterations - pca_start, 1)
            )  # PCAsplat: 1 -> 10
            loss = loss + weight * eigen + args.normal_weight * alignment
            if step % 1000 == 0:
                pca_log.append({'step': step, 'eigen': float(eigen), 'alignment': float(alignment)})
        if views.masks is not None and args.label_weight > 0 and step >= args.label_from:
            # Binary cross-entropy of the composited foreground probability against the mask, wherever the
            # render has coverage. Every view votes, so a mask that eats part of the object in one frame is
            # outvoted instead of deleting that surface, which is what costs 12.6 points in object mode.
            label, label_alpha = gaussians.render_labels(views, [ref])
            covered = label_alpha[0] > 0.1
            if covered.any():
                loss = loss + args.label_weight * F.binary_cross_entropy(
                    label[0][covered].clamp(1e-6, 1 - 1e-6), views.masks[ref][covered]
                )
        if priors is not None:
            prior_loss = priors.loss(ref, depth, args.prior_sigma, args.prior_clip)
            loss = loss + args.prior_weight * prior_loss
        if anchors and ref in anchors:
            au, av, az, asg = anchors[ref]
            rendered_a = sample(depth, au, av)
            seen = (sample(alpha, au, av) > 0.5) & (rendered_a > 0)
            if bool(seen.any()):
                r = (rendered_a[seen] - az[seen]) / (az[seen] * asg[seen].clamp(min=1e-5))
                anchor_loss = torch.log1p(r * r).mean()
                if anchor_scale is None:  # once: match the size of the pulls
                    reference = (args.prior_weight * prior_loss) if priors is not None else rgb_loss
                    anchor_scale = (
                        args.anchor_share * float(reference.detach()) / max(float(anchor_loss.detach()), 1e-12)
                    )
                loss = loss + anchor_scale * anchor_loss
                if step % 500 == 0:
                    anchor_log.append({'step': step, 'median_abs_r': float(r.abs().median()), 'seen': int(seen.sum())})
        if trust is not None and len(trust) == len(gaussians.means) and args.trust_fade:
            # points the sequence sees past more often than it supports fade, so a mirror world does not stay as geometry
            loss = (
                loss
                + args.trust_fade
                * (torch.sigmoid(gaussians.opacities).squeeze(-1) * (1 - 2 * trust).clamp(min=0)).mean()
            )
        # Logged values are read back only when they will be printed: each float() of a CUDA tensor makes the
        # CPU wait for the GPU, and with --log-every 0 (the pipeline's default) they were synced and discarded
        # several times a step.
        logging = bool(args.log_every)
        if logging:
            stats['terms']['rgb'].append(float(rgb_loss))
            stats['terms']['normal'].append(float(normal_loss))
        if geo_on and near[ref]:
            stats['steps'] += 1
            other = int(near[ref][rng.integers(len(near[ref]))])
            depth_o = gaussians.depth_only(views, other, opaque=args.opaque_other)
            if args.geo_detach_other:
                depth_o = depth_o.detach()
            terms = multiview_losses(
                views,
                ref,
                other,
                depth,
                depth_o,
                normals_r,
                alpha,
                args.samples,
                args.geo_threshold,
                stats if logging else None,
                args.patch_step,
                args.geo_all_pixels,
                args.ncc_scale,
                args.squared_ncc,
                args.geo_ref_any_alpha,
            )
            if terms is not None:
                stats['active'] += 1
                if logging:
                    stats['terms']['geo'].append(float(terms[0]))
                loss = loss + args.geo_weight * terms[0]
                if (
                    args.stop == 'agreement' or (args.self_prior == 'agreement' and self_at is None)
                ) and step >= args.densify_until:
                    stop_losses.append(terms[0].detach())
                if terms[1] is not None:
                    if logging:
                        stats['terms']['ncc'].append(float(terms[1]))
                    loss = loss + args.ncc_weight * terms[1]
        if (
            args.stop != 'fixed' or (args.self_prior == 'agreement' and self_at is None)
        ) and step >= args.densify_until:
            stop_steps += 1
            if stop_steps == len(train):  # one pass over the training views
                current = torch.stack(stop_losses).float() if stop_losses else torch.zeros(0)
                stop_losses, stop_steps = [], 0
                if args.stop in ('heldout', 'watch'):
                    current = held_out_errors(gaussians, views, sorted(held_out))
                    heldout_curve.append({'step': step + 1, 'error': float(current.mean())})
                if (
                    args.self_prior == 'agreement'
                    and self_at is None
                    and args.stop in ('fixed', 'agreement')
                    and stop_last is not None
                    and fit_settled(stop_last, current)
                    and priors is not None
                ):
                    self_at = step + 1
                    with torch.no_grad():
                        fit_depth = torch.stack(
                            [gaussians.depth_only(views, i, export=True).cpu() for i in range(len(views.numbers))]
                        )
                    for i in held_out:
                        fit_depth[i] = 0
                    self_share = priors.add_unsupported('self', fit_depth)
                    del fit_depth
                    print(
                        f'cross-view agreement settled at {self_at}: the fit\'s depth kept as prior "self" on '
                        f'{self_share:.1%} of pixels (no other prior there)',
                        flush=True,
                    )
                if (
                    args.stop in ('agreement', 'heldout')
                    and stop_last is not None
                    and (paired_settled if args.stop == 'heldout' else fit_settled)(stop_last, current)
                ):
                    stopped_at, stop_now = step + 1, True
                    print(
                        f'{"held-out photos" if args.stop == "heldout" else "cross-view agreement"} stopped improving at {stopped_at}: training ends',
                        flush=True,
                    )
                stop_last = current
        if args.log_every and (step + 1) % args.log_every == 0:
            mean = lambda x: float(np.mean(x[-args.log_every :])) if x else float('nan')
            t = stats['terms']
            print(
                f"step {step + 1}: rgb {mean(t['rgb']):.4f} normal {mean(t['normal']):.4f} "
                f"geo {mean(t['geo']):.4f} ncc {mean(t['ncc']):.4f} | multi-view active {stats['active']}/{stats['steps']}, "
                f"samples used {stats['used'] / max(stats['sampled'], 1):.0%}, round-trip median "
                f"{np.nanmedian(stats['error_median'][-args.log_every :]) if stats['error_median'] else float('nan'):.2f} px, "
                f"opacity mean {float(torch.sigmoid(gaussians.opacities).mean()):.2f}, "
                f"{len(gaussians.means):,} Gaussians",
                flush=True,
            )
        optimiser.zero_grad(set_to_none=True)
        if exposure_optimiser is not None:
            exposure_optimiser.zero_grad(set_to_none=True)
        if vignette_optimiser is not None:
            vignette_optimiser.zero_grad(set_to_none=True)
        if appearance_optimiser is not None:
            appearance_optimiser.zero_grad(set_to_none=True)
        if pose_optimiser is not None:
            pose_optimiser.zero_grad(set_to_none=True)
        loss.backward()
        if trust is not None and len(trust) == len(gaussians.means) and gaussians.means.grad is not None:
            gaussians.means.grad *= (1.5 - trust)[:, None]  # supported points move less, unsupported ones more
        if densifying:
            with torch.no_grad():
                grad = out['gradient'].grad[0].clone()
                if (
                    args.densify_all_losses
                    and out.get('geometry_gradient') is not None
                    and out['geometry_gradient'].grad is not None
                ):
                    grad = grad + out['geometry_gradient'].grad[0]  # PGSR: one render carries every loss's gradient
                grad[:, 0] *= views.width / 2
                grad[:, 1] *= views.height / 2
                radii = out['radii']
                seen = (radii > 0).all(-1) if radii.dim() == 2 else radii > 0
                accum[seen] += grad.norm(dim=-1)[seen]
                count[seen] += 1
                if gaussians.absgrad:
                    absolute = out.get('means2d', out['gradient']).absgrad[0].clone()  # 2DGS keeps it on means2d
                    absolute[:, 0] *= views.width / 2
                    absolute[:, 1] *= views.height / 2
                    accum_abs[seen] += absolute.norm(dim=-1)[seen]
                if args.max_screen_size or args.abs_split_pixels:
                    extent = radii.max(-1).values if radii.dim() == 2 else radii
                    biggest = torch.maximum(biggest, extent.float())
        if args.selective_adam:
            moved = torch.zeros(len(gaussians.means), dtype=torch.bool, device=gaussians.means.device)
            for group in optimiser.param_groups:
                g = group['params'][0].grad
                if g is not None:
                    moved |= g.reshape(len(g), -1).abs().sum(-1) > 0
            for group in optimiser.param_groups:  # SelectiveAdam expects every parameter to carry a gradient
                if group['params'][0].grad is None:
                    group['params'][0].grad = torch.zeros_like(group['params'][0])
            optimiser.step(moved)
        else:
            optimiser.step()
        if exposure_optimiser is not None and exposure.grad is not None:
            exposure_optimiser.step()
        if vignette_optimiser is not None and vignette.grad is not None:
            vignette_optimiser.step()
        if appearance_optimiser is not None and step >= args.exposure_from:
            appearance_optimiser.step()
        if pose_optimiser is not None and pose_delta.grad is not None:
            pose_optimiser.step()
        if pose_delta is not None:
            views.viewmats = views.viewmats.detach()  # trimming and densification read poses without the graph
        if args.trim_every and (step + 1) % args.trim_every == 0 and step + 1 < args.iterations:
            grown['trimmed'] = grown.get('trimmed', 0) + trim(gaussians, optimiser, views, args.trim_views)
            accum = torch.zeros(len(gaussians.means), device=device)
            count = torch.zeros_like(accum)
            accum_abs, biggest = torch.zeros_like(accum), torch.zeros_like(accum)
        if densifying and (step + 1) % args.densify_every == 0:
            # As PGSR / 3DGS: screen-size pruning only once the first opacity reset has happened.
            past_reset = args.opacity_reset_every and step + 1 > args.opacity_reset_every
            counts = densify(
                gaussians,
                optimiser,
                accum / count.clamp(min=1),
                args.grad_threshold,
                args.split_size * views.radius,
                args.min_opacity,
                accum_abs / count.clamp(min=1),
                args.abs_grad_threshold,
                biggest > args.max_screen_size if (args.max_screen_size and past_reset) else None,
                biggest > args.abs_split_pixels if args.abs_split_pixels else None,
                args.world_prune * views.radius,
            )
            grown['split'] += counts[0]
            grown['cloned'] += counts[1]
            grown['pruned'] += counts[2]
            accum = torch.zeros(len(gaussians.means), device=device)
            count = torch.zeros_like(accum)
            accum_abs, biggest = torch.zeros_like(accum), torch.zeros_like(accum)
        if densifying and args.opacity_reset_every and (step + 1) % args.opacity_reset_every == 0:
            reset_opacity(gaussians, optimiser)
            grown['opacity_resets'] += 1
        if step + 1 in snapshot_steps:
            export_snapshot(gaussians, views, args.output_dir / 'snapshots' / f'{step + 1:06d}')
    if profiler is not None:  # the window ran past the last step: write what was recorded
        torch.cuda.synchronize()
        profiler.__exit__(None, None, None)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / 'profile.txt').write_text(
            f'steps {window[0]}-{args.iterations}\n\nby GPU time\n'
            + profiler.key_averages().table(sort_by='cuda_time_total', row_limit=40)
            + '\n'
        )
    trained = time.time() - started - setup
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pose_report = None
    if pose_delta is not None:
        with torch.no_grad():
            views.viewmats = refined_viewmats(base_viewmats, pose_delta, views.radius)
            final = views.viewmats.cpu().numpy().astype(np.float64)
            before = base_viewmats.cpu().numpy().astype(np.float64)
        trajectory = args.trajectory or args.model.parent / 'export/trajectory.csv'
        write_refined_cameras(args.model, trajectory, views.numbers, final, args.output_dir / 'poses')
        centre = lambda m: -np.einsum('nji,nj->ni', m[:, :3, :3], m[:, :3, 3])
        moved = np.linalg.norm(centre(final) - centre(before), axis=1)
        turned = np.degrees(
            np.arccos(np.clip((np.einsum('nij,nij->n', final[:, :3, :3], before[:, :3, :3]) - 1) / 2, -1, 1))
        )
        pose_report = {
            'from': args.pose_from,
            'lr': args.pose_lr,
            'centre_shift_median': float(np.median(moved)),
            'centre_shift_max': float(moved.max()),
            'rotation_deg_median': float(np.median(turned)),
            'rotation_deg_max': float(turned.max()),
            'radius': views.radius,
        }
    if views.work_size is not None:  # trained on larger photos: render the depth through the working camera
        views.K, (views.width, views.height) = views.work_K, views.work_size
    with torch.no_grad():
        for index, number in enumerate(views.numbers):
            depth = gaussians.depth_only(views, index, export=True)
            np.save(args.output_dir / f'{number:08d}_grounded.npy', depth.cpu().numpy().astype(np.float32))
        if args.export_also is not None and hasattr(gaussians, 'export'):
            # the same Gaussians' depth in the other export mode (2026-11-12): compares median and expected depth with
            # no training noise between them
            gaussians.export = 'median' if args.export == 'expected' else 'expected'
            args.export_also.mkdir(parents=True, exist_ok=True)
            for index, number in enumerate(views.numbers):
                depth = gaussians.depth_only(views, index, export=True)
                np.save(args.export_also / f'{number:08d}_grounded.npy', depth.cpu().numpy().astype(np.float32))
            gaussians.export = args.export
    if args.export_gaussians is not None:
        save_gaussians(gaussians, args.export_gaussians)
    if args.novel_views:
        mats, Ks, pairs = between_cameras(views, train)
        novel = CameraSet(
            torch.tensor(mats, dtype=torch.float32, device=device),
            torch.tensor(Ks, dtype=torch.float32, device=device),
            views.width,
            views.height,
        )
        (args.output_dir / 'novel').mkdir(exist_ok=True)
        np.savez(args.output_dir / 'novel/cameras.npz', viewmats=mats, K=Ks, pairs=np.array(pairs))
        with torch.no_grad():
            for k in range(len(mats)):
                colors, alphas, *_, median, _ = gaussians.render(novel, [k], mode='RGB+ED')
                depth = torch.where(alphas[0, ..., 0] > 0.5, median[0, ..., 0], torch.zeros_like(median[0, ..., 0]))
                np.save(
                    args.output_dir / f'novel/{k:05d}_render.npy',
                    colors[0, ..., :3].clamp(0, 1).cpu().numpy().astype(np.float16),
                )
                np.save(args.output_dir / f'novel/{k:05d}_depth.npy', depth.cpu().numpy().astype(np.float32))
    if held_out:
        harm = held_out_harm(gaussians, views, sorted(held_out))
        np.savez(
            args.output_dir / 'held_out.npz',
            means=gaussians.means.detach().cpu().numpy(),
            harm=harm,
            frames=np.array([views.numbers[i] for i in sorted(held_out)]),
        )
        # Each held-out photo as the fit renders it, matched to the photo's exposure: where the geometry is wrong,
        # a view the fit never saw shows it (held_out/<frame>_render.npy, (H, W, 3) in [0, 1]).
        (args.output_dir / 'held_out').mkdir(exist_ok=True)
        with torch.no_grad():
            for index in sorted(held_out):
                image, target = gaussians(views, index)['image'], views.images[index]
                x, y = image.flatten(), target.flatten()
                gain = ((x - x.mean()) * (y - y.mean())).sum() / ((x - x.mean()) ** 2).sum().clamp(min=1e-8)
                matched = (gain * image + y.mean() - gain * x.mean()).clamp(0, 1)
                np.save(
                    args.output_dir / 'held_out' / f'{views.numbers[index]:08d}_render.npy',
                    matched.permute(1, 2, 0).cpu().numpy().astype(np.float16),
                )
    if args.export_labels is not None:
        if args.label_solver == 'closed-form':
            solved = solve_labels(gaussians, views, args.label_bias)
            probability = solved.detach().cpu().numpy()
        else:
            with torch.no_grad():
                probability = torch.sigmoid(gaussians.labels[:, 0]).cpu().numpy()
        args.export_labels.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.export_labels, means=gaussians.means.detach().cpu().numpy(), foreground=probability)
        print(
            f'Labels: {float((probability > 0.5).mean()) * 100:.1f}% of {len(probability):,} '
            f'Gaussians foreground -> {args.export_labels}'
        )
    summary = {
        'method': 'planar Gaussian refinement (PGSR-style losses, gsplat 2DGS rasteriser)',
        'gaussians': len(xyz),
        'final_gaussians': len(gaussians.means),
        'densification': grown,
        'mip_filter': args.mip_filter,
        'ray_colour': args.ray_colour,
        'pca_weight': args.pca_weight,
        'pca_log': pca_log,
        'appearance': args.appearance,
        'snapshots': sorted(snapshot_steps),
        'priors': [list(x) for x in args.prior] if priors is not None else [],
        'prior_weight': args.prior_weight,
        'prior_static': args.prior_static,
        'prior_judge': args.prior_judge,
        'prior_precision': args.prior_precision,
        'fit_veto': args.fit_veto,
        'prior_combine': args.prior_combine,
        'prior_noveto': args.prior_noveto,
        'anchor_share': args.anchor_share,
        'anchor_scale': anchor_scale,
        'anchor_log': anchor_log[-5:],
        'vignette': args.vignette,
        'edge_weight': args.edge_weight,
        'vignette_learned': [float(x) for x in vignette.detach().cpu()] if vignette is not None else None,
        'ring_weight': [round(float(x), 3) for x in ring_weight.cpu()],
        'ring_error': [round(float(x), 4) for x in ring_error.cpu()],
        'photo_descriptor': args.photo_descriptor,
        'photometric_judge': priors.photo_report if priors else None,
        'prior_segments': str(args.prior_segments) if args.prior_segments else None,
        'priors_aligned': priors.aligned if priors is not None else 0,
        'prior_realign': args.prior_realign,
        'point_trust': trust_log,
        'rejudge': rejudge_log,
        'rejudge_every': args.rejudge_every,
        'membrane_gaps': args.membrane_gaps,
        'object_gates': (
            {f'{priors.names[s_]}:{oid}': round(g, 3) for (s_, oid), g in priors.object_gates.items()}
            if priors is not None
            else {}
        ),
        'prior_gate_means': {
            n: float(priors.static[k][priors.depth[k] > 0].float().mean()) for k, n in enumerate(priors.names)
        }
        if priors is not None
        else {},
        'multiview_from': args.multiview_from,
        'multiview_settled_at': settled_at,
        'iterations': args.iterations,
        'stop': args.stop,
        'stopped_at': stopped_at,
        'self_prior': args.self_prior,
        'self_prior_at': self_at,
        'self_prior_share': self_share,
        'heldout_curve': heldout_curve,
        'setup_s': setup,
        'train_s': trained,
        'export_s': time.time() - started - setup - trained,
        'weights': {'normal': args.normal_weight, 'geometric': args.geo_weight, 'ncc': args.ncc_weight},
        'frames': len(views.numbers),
        'poses': pose_report,
        'exposure': None
        if exposure is None
        else {
            'from': args.exposure_from,
            'gain_range': [float(torch.exp(exposure[:, 0]).min()), float(torch.exp(exposure[:, 0]).max())],
            'offset_range': [float(exposure[:, 1].min()), float(exposure[:, 1].max())],
        },
    }
    (args.output_dir / 'hybrid_depth.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
