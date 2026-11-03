#!/usr/bin/env python3
"""Refine the learned judge's choice from its evidence grid to every working pixel.

The judge (recon.depth.judge.train) decides once per grid cell, 8×8 pixels of a 1920×1440 photo. Most of
its remaining gross error sits on silhouettes and depth steps, inside cells where one source puts the
boundary in the right place and another does not, which no per-cell choice can express. This head starts
from the judge's upsampled probabilities and corrects them per working pixel, looking at each candidate's
working-resolution depth around the boundary and at the full-resolution photo.

Like the judge it treats candidates alike: one network scores each candidate from its own inputs (its
coarse probability, its depth relative to the judge's expected depth, its local depth step, whether it
has depth) plus the photo, with the mean and maximum over the other candidates' features alongside; its
output is added to the candidate's coarse log-probability, so an untrained head is the judge itself.
"None of these" keeps the judge's score.

  prepare  for each judge-data folder (recon.depth.judge.dataset output) and frame, render the true depth
           at working resolution (the reference placed as the dataset places it) and store it with the
           judge's coarse probabilities over the real candidates: <frame>_fine.npz;
  train    fit the head on random working-resolution crops, half of them centred on boundaries.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import torch
from torch import nn
import torch.nn.functional as F

from recon.common.colmap import parse_model
from recon.common.progress import bar, done

INPUTS = 5                    # coarse log-probability, none log-probability, relative depth, depth step, present
PHOTO = 16
WIDTH = 32


def upsample_grid(x: torch.Tensor, stride: int, height: int, width: int) -> torch.Tensor:
    """Grid values (B, C, h, w) on every stride-th pixel to the frame (B, C, height, width), aligned on
    those pixels and repeated past the last one (as recon.depth.judge.apply has always done)."""
    h, w = x.shape[-2:]
    size = ((h - 1) * stride + 1, (w - 1) * stride + 1)
    up = F.interpolate(x, size=size, mode='bilinear', align_corners=True)
    return F.pad(up, (0, width - size[1], 0, height - size[0]), mode='replicate')


def refine_inputs(probability: torch.Tensor, depth: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-candidate inputs (B, C, INPUTS, H, W) and presence (B, C, H, W) from the upsampled coarse
    probabilities (B, C + 1, H, W, last "none") and the candidates' working-resolution depth (B, C, H, W)."""
    present = depth > 0
    p = torch.where(present, probability[:, :-1], 0)
    expected = (p * depth).sum(1, keepdim=True) / p.sum(1, keepdim=True).clamp(min=1e-9)
    expected = torch.where(expected > 0, expected, depth.amax(1, keepdim=True)).clamp(min=1e-6)
    relative = ((depth - expected) / expected * 100).clamp(-5, 5)
    padded = F.pad(torch.where(present, depth, expected), (1, 1, 1, 1), mode='replicate')
    step = (F.max_pool2d(padded, 3, 1) + F.max_pool2d(-padded, 3, 1)) / expected * 100
    log = lambda x: torch.log(x.clamp(min=1e-4))
    inputs = torch.stack([log(probability[:, :-1]), log(probability[:, -1:]).expand_as(depth), relative,
                          step.clamp(max=5), present.float()], 2)
    return inputs * present[:, :, None], present


class PixelNorm(nn.Module):
    """Normalisation over the channels of each pixel alone. GroupNorm normalises over the whole image, so
    a head trained on object-centred crops met different statistics on whole frames, which are mostly
    background, and refined worse than the coarse choice it started from (held-out pick 0.826 mm against
    0.800, though better on the crops themselves)."""

    def __init__(self, channels: int):
        super().__init__()
        self.weight, self.bias = nn.Parameter(torch.ones(channels)), nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - x.mean(1, keepdim=True)) / (x.var(1, keepdim=True, unbiased=False) + 1e-5).sqrt()
        return x * self.weight[:, None, None] + self.bias[:, None, None]


def block(inputs: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(inputs, outputs, 3, padding=1), PixelNorm(outputs), nn.GELU(),
                         nn.Conv2d(outputs, outputs, 3, padding=1), PixelNorm(outputs), nn.GELU())


class RefineNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.photo = nn.Sequential(nn.Conv2d(3, PHOTO, 3, 2, 1), PixelNorm(PHOTO), nn.GELU(),
                                   nn.Conv2d(PHOTO, PHOTO, 3, padding=1), PixelNorm(PHOTO), nn.GELU())
        self.first = block(INPUTS + PHOTO + 1, WIDTH)
        self.down = block(3 * WIDTH, WIDTH)
        self.deep = block(WIDTH, WIDTH)
        self.up = block(2 * WIDTH, WIDTH)
        self.delta = nn.Conv2d(WIDTH, 1, 1)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)

    def forward(self, probability: torch.Tensor, depth: torch.Tensor, photo: torch.Tensor, mask: torch.Tensor
                ) -> torch.Tensor:
        """Refined probabilities (B, C + 1, H, W) from the upsampled coarse ones, candidate depth (B, C, H, W),
        the full-resolution photo (B, 3, 2H, 2W, RGB 0-1) and the object mask (B, H, W)."""
        inputs, present = refine_inputs(probability, depth)
        B, C, _, H, W = inputs.shape
        image = self.photo(photo)
        image = image if image.shape[-2:] == (H, W) else F.interpolate(image, size=(H, W), mode='bilinear')
        shared = torch.cat([image, mask[:, None].float()], 1)[:, None].expand(-1, C, -1, -1, -1)
        x = self.first(torch.cat([inputs, shared], 2).flatten(0, 1)).reshape(B, C, WIDTH, H, W)
        weight = present[:, :, None].float()
        mean = (x * weight).sum(1, keepdim=True) / weight.sum(1, keepdim=True).clamp(min=1)
        peak = x.masked_fill(~present[:, :, None], -1e4).amax(1, keepdim=True).clamp(min=-1e3)
        x = torch.cat([x, mean.expand_as(x), peak.expand_as(x)], 2).flatten(0, 1)
        x = self.down(x)
        y = self.deep(F.max_pool2d(x, 2, ceil_mode=True))
        x = self.up(torch.cat([x, F.interpolate(y, size=x.shape[-2:], mode='bilinear')], 1))
        delta = self.delta(x).reshape(B, C, H, W)
        logits = torch.where(present, torch.log(probability[:, :-1].clamp(min=1e-6)) + delta, float('-inf'))
        logits = torch.cat([logits, torch.log(probability[:, -1:].clamp(min=1e-6))], 1)
        return torch.softmax(logits, 1).nan_to_num(0)


def real_names(meta: dict) -> list[str]:
    return [n for n in meta['names'] if meta['kinds'][n] == 'real']


def candidate_depth(run: Path, name: str, number: int, shape: tuple[int, int]) -> np.ndarray:
    """A real candidate's working-resolution depth; zeros where the source has none for the frame."""
    path = run / 'depth' / name / f'{number:08d}_grounded.npy'
    return np.load(path).astype(np.float32) if path.is_file() else np.zeros(shape, np.float32)


def prepare(a: argparse.Namespace) -> None:
    from recon.depth.judge.apply import load_judge
    from recon.depth.judge.train import judge_inputs, load_frame, stack
    from recon.evaluation.diagnostics.oracle_depth import reference_mesh_in_map, render_depth
    net, config, _ = load_judge(a.coarse, a.device)
    assert not config['extra'], 'the coarse judge must use the grid evidence only'
    folders = sorted(f for f in a.data.iterdir() if (f / 'meta.json').is_file())
    checked = []
    for folder in bar(folders, desc='Fine truth', unit='set'):
        meta = json.loads((folder / 'meta.json').read_text())
        if all((folder / f'{n:08d}_fine.npz').is_file() for n in meta['frames']):
            continue
        run, source = Path(meta['run']), a.reference_root / folder.name
        intrinsics, _, frames = parse_model(run / 'poses/sparse_txt')
        cameras = {n: (intrinsics[n], R, t) for n, R, t, _ in frames}
        trajectory = run / 'poses/export/trajectory.csv'
        mesh = reference_mesh_in_map(trajectory, source / 'pose', source / 'mesh/gt_mesh.ply', run / 'mesh/object.ply')
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
        names = real_names(meta)
        chosen = [meta['names'].index(n) for n in names]
        for number in meta['frames']:
            K, R, t = cameras[number]
            height, width = cv2.imread(str(a.sequences / folder.name / 'masks' / f'{number:08d}.png'),
                                       cv2.IMREAD_GRAYSCALE).shape
            truth = render_depth(scene, K, R.T, -R.T @ t, height, width)
            path = folder / f'{number:08d}.npz'
            grid_truth = np.load(path)['truth']
            stored = grid_truth > 0
            checked.append(float(np.median(np.abs(truth[::meta['stride'], ::meta['stride']][stored] - grid_truth[stored])
                                           / grid_truth[stored])))
            batch = stack([load_frame(path, chosen)], a.device)
            with torch.inference_mode():
                inputs, present = judge_inputs(batch['own'], batch['pairs'], batch['depth'], batch['report'])
                logits, _ = net(inputs, batch['image'], present)
            probability = torch.softmax(logits, 1).nan_to_num(0)[0].cpu().numpy().astype(np.float16)
            np.savez_compressed(folder / f'{number:08d}_fine.npz', truth=truth, coarse=probability,
                                names=np.array(names))
    done(f'Fine truth for {len(folders)} sets; against the grid truth, median relative difference '
         f'{np.median(checked) if checked else 0:.2e}')


class Frames:
    """Held-out or training frames of the judge data that have fine truth."""

    def __init__(self, folders: list[Path], sequences: Path):
        self.items, self.sequences = [], sequences
        for folder in folders:
            meta = json.loads((folder / 'meta.json').read_text())
            self.items += [(folder, number, meta) for number in meta['frames']
                           if (folder / f'{number:08d}_fine.npz').is_file()]

    def load(self, index: int, crop: int | None, rng: np.random.Generator | None) -> dict | None:
        from recon.depth.judge.train import folder_photos
        folder, number, meta = self.items[index]
        fine = np.load(folder / f'{number:08d}_fine.npz')
        names = [str(n) for n in fine['names']]
        run = Path(meta['run'])
        mask = cv2.imread(str(self.sequences / folder.name / 'masks' / f'{number:08d}.png'), cv2.IMREAD_GRAYSCALE) > 127
        truth = fine['truth']
        height, width = truth.shape
        depth = np.stack([candidate_depth(run, n, number, truth.shape) for n in names])
        depth = np.where(mask[None], depth, 0)
        photo = cv2.imread(str(folder_photos(folder)[number]))
        if photo.shape[:2] != (2 * height, 2 * width):
            photo = cv2.resize(photo, (2 * width, 2 * height), interpolation=cv2.INTER_AREA)
        coarse = upsample_grid(torch.from_numpy(fine['coarse'].astype(np.float32))[None], meta['stride'],
                               height, width)[0].numpy()
        frame = {'depth': depth, 'truth': np.where(mask, truth, 0), 'mask': mask, 'coarse': coarse,
                 'photo': np.ascontiguousarray(photo[..., ::-1].transpose(2, 0, 1)), 'mm': meta['mm_per_unit']}
        if crop is None:
            return frame
        valid = (frame['truth'] > 0) & ((depth > 0).sum(0) >= 2)
        boundary = valid & (cv2.dilate(boundaries(frame['truth']).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
        pool = boundary if boundary.any() and rng.random() < .5 else valid
        ys, xs = np.nonzero(pool)
        if not len(ys) or min(height, width) < crop:
            return None
        k = rng.integers(len(ys))
        top = int(np.clip(ys[k] - crop // 2, 0, height - crop))
        left = int(np.clip(xs[k] - crop // 2, 0, width - crop))
        window = (slice(top, top + crop), slice(left, left + crop))
        out = {key: frame[key][(..., *window)] for key in ('depth', 'truth', 'mask', 'coarse')}
        out['photo'] = frame['photo'][:, 2 * top:2 * (top + crop), 2 * left:2 * (left + crop)]
        keep = rng.random(len(names)) < .8                        # random subsets, as the judge trains
        if keep.sum() < 2:
            keep[:2] = True
        out['depth'] = out['depth'][keep]
        out['coarse'] = np.concatenate([out['coarse'][:-1][keep], out['coarse'][-1:]])
        out['coarse'] /= np.maximum(out['coarse'].sum(0, keepdims=True), 1e-9)
        out['mm'] = frame['mm']
        return out


def boundaries(depth: np.ndarray, jump: float = .02) -> np.ndarray:
    """Pixels on a silhouette or a relative depth step over `jump` of a depth map."""
    edge = np.zeros(depth.shape, bool)
    for axis in (0, 1):
        a, b = np.take(depth, range(1, depth.shape[axis]), axis), np.take(depth, range(depth.shape[axis] - 1), axis)
        step = ((a > 0) != (b > 0)) | ((a > 0) & (b > 0) & (np.abs(a - b) > jump * np.maximum(a, b)))
        if axis == 0:
            edge[1:] |= step
            edge[:-1] |= step
        else:
            edge[:, 1:] |= step
            edge[:, :-1] |= step
    return edge


def to_batch(frames: list[dict], device: str) -> dict:
    C = max(len(f['depth']) for f in frames)
    pad = lambda x, n: np.concatenate([x, np.zeros((n, *x.shape[1:]), x.dtype)])
    out = {'depth': np.stack([pad(f['depth'], C - len(f['depth'])) for f in frames]),
           'coarse': np.stack([np.concatenate([pad(f['coarse'][:-1], C - len(f['depth'])), f['coarse'][-1:]])
                               for f in frames]),
           'truth': np.stack([f['truth'] for f in frames]), 'mask': np.stack([f['mask'] for f in frames])}
    out = {k: torch.from_numpy(np.ascontiguousarray(v)).to(device) for k, v in out.items()}
    out['photo'] = torch.from_numpy(np.stack([f['photo'] for f in frames])).to(device).float() / 255
    out['mm'] = torch.tensor([f['mm'] for f in frames], device=device)
    return out


def errors(batch: dict) -> torch.Tensor:
    error = (batch['depth'] - batch['truth'][:, None]).abs() * batch['mm'][:, None, None, None]
    return torch.where(batch['depth'] > 0, error, torch.inf)


def loss(probability: torch.Tensor, batch: dict) -> torch.Tensor:
    """Cross-entropy towards the candidates near the truth (exp(-error / 0.5 mm)), weighted up where the
    candidates disagree, on pixels with truth and at least two candidates."""
    error = errors(batch)
    present = batch['depth'] > 0
    labelled = (batch['truth'] > 0) & (present.sum(1) >= 2)
    target = torch.softmax(torch.where(present, -error.clamp(max=10) / .5, float('-inf')), 1).nan_to_num(0)
    p = probability[:, :-1]
    p = p / p.sum(1, keepdim=True).clamp(min=1e-9)
    ce = -(target * torch.log(p.clamp(min=1e-6))).sum(1)
    sorted_error = error.clamp(max=50).sort(1).values
    weight = (1 + 3 * (sorted_error[:, 1] - sorted_error[:, 0] > 1).float()) * labelled
    return (ce * weight).sum() / weight.sum().clamp(min=1)


def evaluate(net: RefineNet, frames: Frames, device: str) -> dict:
    """Pick error of the upsampled coarse choice and of the refined one on held-out frames, everywhere
    and on boundary pixels (within 8 working pixels of a silhouette or depth step of the truth)."""
    net.eval()
    sums = {key: [] for key in ('coarse', 'refined', 'oracle', 'coarse_edge', 'refined_edge', 'oracle_edge')}
    with torch.inference_mode():
        for index in range(len(frames.items)):
            frame = frames.load(index, None, None)
            batch = to_batch([frame], device)
            refined = net(batch['coarse'], batch['depth'], batch['photo'], batch['mask'])
            error = errors(batch).clamp(max=50)
            valid = (batch['truth'] > 0) & ((batch['depth'] > 0).sum(1) >= 2)
            near = torch.from_numpy(cv2.dilate(boundaries(frame['truth']).astype(np.uint8),
                                               np.ones((17, 17), np.uint8)) > 0).to(device)[None] & valid
            pick = lambda p: torch.gather(error, 1, torch.where(batch['depth'] > 0, p[:, :-1], -1).argmax(1)[:, None])[:, 0]
            for name, value in (('coarse', pick(batch['coarse'])), ('refined', pick(refined)), ('oracle', error.min(1).values)):
                sums[name].append(value[valid].cpu())
                sums[name + '_edge'].append(value[near].cpu())
    net.train()
    out = {}
    for key, values in sums.items():
        v = torch.cat(values).numpy()
        out[key] = {'median_mm': float(np.median(v)), 'mean_mm': float(v.mean()), 'over_3mm_pct': float((v > 3).mean() * 100)}
    return out


def train(a: argparse.Namespace) -> None:
    from recon.depth.multiview.da3_distill import set_split
    folders = sorted(f for f in a.data.iterdir() if (f / 'meta.json').is_file())
    train_names, held_names = set_split([f.name for f in folders], a.val_every)
    train_frames = Frames([f for f in folders if f.name in train_names], a.sequences)
    held = Frames([f for f in folders if f.name in held_names], a.sequences)
    held.items = held.items[::a.held_every]
    net = RefineNet().to(a.device)
    optimiser = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, a.lr, total_steps=a.steps, pct_start=.05)
    pool = ThreadPoolExecutor(8)

    def draw(seed: int) -> list[dict]:
        rng, out = np.random.default_rng(seed), []
        while len(out) < a.batch:
            frame = train_frames.load(int(rng.integers(len(train_frames.items))), a.crop, rng)
            if frame is not None:
                out.append(frame)
        return out

    queue = [pool.submit(draw, i) for i in range(16)]
    report = {'train_frames': len(train_frames.items), 'held_out_frames': len(held.items), 'steps': a.steps,
              'crop': a.crop, 'batch': a.batch, 'lr': a.lr, 'evaluations': []}
    started, losses = time.time(), []
    for step in bar(range(a.steps), desc='Training the refinement', unit='step'):
        frames = queue.pop(0).result()
        queue.append(pool.submit(draw, step + 16))
        batch = to_batch(frames, a.device)
        value = loss(net(batch['coarse'], batch['depth'], batch['photo'], batch['mask']), batch)
        optimiser.zero_grad()
        value.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        optimiser.step()
        schedule.step()
        losses.append(float(value.detach()))
        if (step + 1) % a.evaluate_every == 0 or step + 1 == a.steps:
            row = {'step': step + 1, 'seconds': time.time() - started, 'loss': float(np.mean(losses[-500:])),
                   **evaluate(net, held, a.device)}
            report['evaluations'].append(row)
            torch.save(net.state_dict(), a.output)
            a.output.with_suffix('.json').write_text(json.dumps(report, indent=2) + '\n')
            m = lambda k: row[k]['median_mm']
            print(f"step {step + 1}: refined {m('refined'):.3f} mm (coarse {m('coarse'):.3f}, oracle {m('oracle'):.3f}); "
                  f"boundaries refined {m('refined_edge'):.3f} (coarse {m('coarse_edge'):.3f}), over 3 mm "
                  f"{row['refined_edge']['over_3mm_pct']:.1f}% (coarse {row['coarse_edge']['over_3mm_pct']:.1f}%)")
    done(f'Refinement trained on {len(train_frames.items)} frames -> {a.output}')


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('mode', choices=('prepare', 'train'))
    p.add_argument('data', type=Path, help='Folder of judge-data folders')
    p.add_argument('--coarse', type=Path, help='prepare: the judge whose choice is refined')
    p.add_argument('--reference-root', type=Path, help='prepare: folder of <set>/mesh/gt_mesh.ply and <set>/pose')
    p.add_argument('--sequences', type=Path, required=True, help='Folder of prepared <set>/masks/')
    p.add_argument('--output', type=Path, help='train: refinement weights (.pt); a .json report goes beside it')
    p.add_argument('--steps', type=int, default=10000)
    p.add_argument('--batch', type=int, default=6)
    p.add_argument('--crop', type=int, default=192, help='Crop side in working pixels')
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--val-every', type=int, default=8, help='As recon.depth.judge.train')
    p.add_argument('--held-every', type=int, default=3, help='Evaluate on every n-th held-out frame')
    p.add_argument('--evaluate-every', type=int, default=2000)
    p.add_argument('--device', default='cuda')
    a = p.parse_args()
    prepare(a) if a.mode == 'prepare' else train(a)


if __name__ == '__main__':
    main()
