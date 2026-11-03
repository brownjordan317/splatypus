#!/usr/bin/env python3
"""Fuse depth candidates from any sources with the learned judge (recon.depth.judge.train).

The judge scores every candidate and "none of these" on the evidence grid; the scores are brought up to
the working frame and, at each object pixel,
the top candidate's depth is kept, averaged (by the judge's weights) only with candidates within --agree
of it (0: the top pick alone), so two different surfaces are never blended into a lump between them.
Where "none" outscores every candidate the pixel is marked in <frame>_none.png but still takes the top
candidate's depth, since an empty pixel can cost a whole part of the object downstream (space_shuttle
lost an 8% piece that way), and the cross-view check that follows removes depth no other view
supports. Writes <frame>_grounded.npy and
<frame>_confidence.npy (the judge's probability that the depth is within 1 mm, same names as
recon.depth.fusion.filter, so it drops in where the fused depth goes). Candidates' self-reports
(<frame>_selfcheck.npz beside their depth) are read when the weights were trained with them, and so
are the photo's appearance features (recon.depth.judge.appearance, with the projection saved in the
weights) and the full-resolution photo. Several --weights (an ensemble trained with different seeds and
the same inputs) average their probabilities and confidences. --refine takes the upsampled choice on to every working pixel
with recon.depth.judge.refine, which looks at each candidate's working-resolution depth and the
full-resolution photo where the grid's cells straddle a boundary.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from recon.common.colmap import parse_model
from recon.common.progress import bar, done
from recon.depth.fusion.photometric import Images
from recon.depth.fusion.views import neighbours
from recon.depth.judge.appearance import load_backbone, patch_features, photo_files, project
from recon.depth.judge.evidence import IMAGE_FEATURES, Capture, candidate_evidence, grid, image_evidence, self_report
from recon.depth.judge.network import JudgeNet
from recon.depth.judge.refine import RefineNet, upsample_grid
from recon.depth.judge.train import CANDIDATE_FEATURES, appearance_grid, appearance_kind, judge_inputs, photo_grid


def fuse(depth: np.ndarray, probability: np.ndarray, agree: float, margin: float = 0.
         ) -> tuple[np.ndarray, np.ndarray]:
    """Fused depth (H, W) and the "none" mask from candidate depth (C, H, W) and probabilities (C + 1, H, W);
    "none" pixels still get the top candidate's depth. With a margin,
    a pixel leaves the frame's anchor (the candidate with the highest mean probability over the frame)
    only for a candidate scoring at least `margin` more there."""
    present = depth > 0
    scores = np.where(present, probability[:-1], 0)
    top = scores.argmax(0)
    if margin > 0 and present.any():
        anchor = int(np.argmax(scores.sum((1, 2))))
        stay = present[anchor] & (np.take_along_axis(scores, top[None], 0)[0] - scores[anchor] < margin)
        top = np.where(stay, anchor, top)
    top_depth = np.take_along_axis(depth, top[None], 0)[0]
    near = present & (np.abs(depth - top_depth) <= agree * top_depth)
    weight = np.where(near, scores, 0)
    fused = (weight * depth).sum(0) / np.maximum(weight.sum(0), 1e-9)
    nothing = probability[-1] > scores.max(0)
    return np.where(present.any(0), fused, 0).astype(np.float32), nothing & present.any(0)


def load_judge(weights: Path, device: str) -> tuple[JudgeNet, dict, dict | None]:
    """A trained judge, its input configuration and its appearance projection (None without one)."""
    state = torch.load(weights, map_location=device, weights_only=False)
    if 'config' in state:
        config, projection, state = state['config'], state['projection'], state['state']
    else:                                                        # v1 (no self-reports) and v3 weights
        features = state['encoder.down1.0.weight'].shape[1] - len(IMAGE_FEATURES)
        config, projection = {'candidate_features': features, 'image_features': len(IMAGE_FEATURES),
                              'photo_features': 0, 'extra': []}, None
    net = JudgeNet(config['candidate_features'], config['image_features'],
                   photo_features=config['photo_features']).to(device).eval()
    net.load_state_dict(state)
    return net, config, projection


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('sequence', type=Path)
    p.add_argument('--colmap-model', type=Path, required=True)
    p.add_argument('--images', type=Path, required=True, help='Full-resolution photos')
    p.add_argument('--candidate', nargs=2, action='append', required=True, metavar=('NAME', 'DIR'))
    p.add_argument('--weights', type=Path, nargs='+', required=True, help='One judge, or an ensemble to average')
    p.add_argument('--stride', type=int, default=4, help='Evidence grid, as in training')
    p.add_argument('--agree', type=float, default=.003,
                   help='Relative depth within which candidates are averaged (0: the top pick alone)')
    p.add_argument('--margin', type=float, default=0.,
                   help='Leave the frame\'s most trusted candidate only for one scoring this much more')
    p.add_argument('--refine', type=Path, help='Refinement head (recon.depth.judge.refine) taking the choice to every pixel')
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--device', default='cuda')
    a = p.parse_args()
    intrinsics, _, frames = parse_model(a.colmap_model)
    numbers = [number for number, *_ in frames]
    K = {i: intrinsics[n] for i, n in enumerate(numbers)}
    R = {i: f[1] for i, f in enumerate(frames)}
    t = {i: f[2] for i, f in enumerate(frames)}
    masks = {i: cv2.imread(str(a.sequence / 'masks' / f'{n:08d}.png'), cv2.IMREAD_GRAYSCALE) > 127
             for i, n in enumerate(numbers)}
    height, width = masks[0].shape
    candidates = {}
    for name, folder in a.candidate:
        candidates[name] = {i: np.load(Path(folder) / f'{n:08d}_grounded.npy').astype(np.float32)
                            for i, n in enumerate(numbers) if (Path(folder) / f'{n:08d}_grounded.npy').is_file()}
    capture = Capture(numbers, K, R, t, Images(a.images, numbers, width, a.device), masks, candidates, a.device)
    near = neighbours(np.stack([R[i] for i in range(len(numbers))]), np.stack([t[i] for i in range(len(numbers))]),
                      6, (10., 35.))
    judges = [load_judge(path, a.device) for path in a.weights]
    _, config, projection = judges[0]
    if any(c != config for _, c, _ in judges[1:]):
        p.error('ensemble members must share their inputs (config)')
    with_reports = config['candidate_features'] == CANDIDATE_FEATURES
    kind = appearance_kind(config['extra'])
    if kind:
        backbone = load_backbone(a.device)
    refiner = None
    if a.refine:
        refiner = RefineNet().to(a.device).eval()
        refiner.load_state_dict(torch.load(a.refine, map_location=a.device))
    if config['extra'] or refiner is not None:
        files = photo_files(a.images)
    rows, cols = grid(height, width, a.stride)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    with torch.inference_mode():
        for index, number in enumerate(bar(numbers, desc='Judging depth', unit='frame')):
            own, pairs, depth_grid, region = candidate_evidence(capture, index, near[index], a.stride)
            photo = cv2.imread(str(a.sequence / 'frames' / f'{number:08d}.png'))
            T = lambda x: torch.as_tensor(x, dtype=torch.float32, device=a.device)[None]
            report = (T(np.stack([self_report(Path(folder), number, rows, cols) for _, folder in a.candidate]))
                      if with_reports else None)
            inputs, present = judge_inputs(T(own), T(pairs), T(depth_grid), report)
            image = image_evidence(photo, masks[index], rows, cols)
            if config['extra']:
                full = cv2.imread(str(files[number]))
            if kind:
                appearance = project(patch_features(backbone, full, a.device), projection)
                image = np.concatenate([image, appearance_grid(appearance, image.shape[-2:])])
            photo_in = (torch.from_numpy(photo_grid(full, image.shape[-2:])).to(a.device)[None].float() / 255
                        if config['photo_features'] else None)
            scored = [net(inputs, T(image), present, photo_in) for net, _, _ in judges]
            probability = torch.stack([torch.softmax(logits, 1).nan_to_num(0) for logits, _ in scored]).mean(0)
            confidence = torch.stack([torch.sigmoid(c) for _, c in scored]).mean(0)
            # The grid holds every stride-th pixel; upsample to the frame, aligned on those pixels.
            probability = upsample_grid(probability, a.stride, height, width)
            sure = upsample_grid(confidence[:, None], a.stride, height, width)[0, 0].cpu().numpy()
            depth = np.stack([candidates[name].get(index, np.zeros((height, width), np.float32)) for name in candidates])
            depth = np.where(masks[index][None], depth, 0)
            if refiner is not None:
                full = cv2.imread(str(files[number]))
                if full.shape[:2] != (2 * height, 2 * width):
                    full = cv2.resize(full, (2 * width, 2 * height), interpolation=cv2.INTER_AREA)
                rgb = torch.from_numpy(np.ascontiguousarray(full[..., ::-1].transpose(2, 0, 1))).to(a.device)[None]
                probability = refiner(probability, T(depth), rgb.float() / 255, T(masks[index]) > 0)
            probability = probability[0].cpu().numpy()
            fused, nothing = fuse(depth, probability, a.agree, a.margin)
            np.save(a.output_dir / f'{number:08d}_grounded.npy', fused)
            np.save(a.output_dir / f'{number:08d}_confidence.npy', np.where(fused > 0, sure, 0).astype(np.float32))
            cv2.imwrite(str(a.output_dir / f'{number:08d}_none.png'), nothing.astype(np.uint8) * 255)
            chosen = np.where(fused > 0, np.where(depth > 0, probability[:-1], 0).argmax(0), -1)
            reports.append({'frame': number, 'pixels': int((fused > 0).sum()), 'none': int(nothing.sum()),
                            'share': {name: float((chosen == c).sum() / max(1, (fused > 0).sum()))
                                      for c, name in enumerate(candidates)}})
    summary = {'method': 'learned judge', 'weights': [str(w) for w in a.weights], 'candidates': {n: d for n, d in a.candidate},
               'agree': a.agree, 'margin': a.margin, 'self_reports': with_reports,
               'inputs': config['extra'], 'refine': str(a.refine) if a.refine else None,
               'none_pixels': sum(r['none'] for r in reports),
               'share': {name: float(np.mean([r['share'][name] for r in reports])) for name in candidates},
               'per_frame': reports}
    (a.output_dir / 'hybrid_depth.json').write_text(json.dumps(summary, indent=2) + '\n')
    done(f"Judge: {len(reports)} frames; share {', '.join(f'{k} {v:.0%}' for k, v in summary['share'].items())}")


if __name__ == '__main__':
    main()
