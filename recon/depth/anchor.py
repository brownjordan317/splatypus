#!/usr/bin/env python3
"""Keep fitted depth only where the checked multi-view evidence supports it.

The Gaussian pass renders a depth at every pixel, sky and textureless regions
included, where no view found a match. There its depth is wherever the
background Gaussians settled, which changes from one training run to the next;
on Tanks and Temples Barn it decided a 12.7 F spread between identical runs
(docs/LOG.md, 2026-11-24). The cross-view check before fusion cannot catch it:
every render of one Gaussian sheet agrees with every other.

Here each fitted pixel is judged against the evidence depth (the checked
multi-view stereo depth the fit started from) instead. A pixel whose own frame
has evidence is kept. Elsewhere its 3D point is projected into the other views:
a view whose evidence lies at the same depth supports it, a view whose evidence
lies clearly farther along that ray has seen through it. The pixel is kept when
at least one view supports it and supports are not outnumbered by
see-throughs, the vote of `recon.depth.consistency` (Merrell et al., ICCV 2007)
with the pipeline's agreement tolerance. Sky never has evidence in any view,
so it never gains support; a surface one view missed but others matched does.

Several evidence directories may be given (2026-11-26): each frame's evidence is the first one's depth, filled where it
has none from the next, and so on. The plane search alone has no depth on large untextured surface (Tanks and Temples
Meetingroom's white walls, ceiling and carpet), so the anchor removed them; the cross-view-checked network depth
(consensus) covers such surface but not sky, which no checked source covers.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from recon.common.camera import frame_intrinsics
from recon.common.progress import bar, done
from recon.common.trajectory import load_poses
from recon.depth.consistency import project_votes


def anchor_frame(
    depth: torch.Tensor, evidence: torch.Tensor, K: torch.Tensor, pose: tuple, others: list[tuple], tolerance: float
) -> tuple[torch.Tensor, dict]:
    """Fitted depth of one frame with unsupported pixels (outside its own evidence) set to 0.

    others: (evidence depth, K, rotation, center) of the voting views.
    """
    rotation, center = pose
    open_ = (depth > 0) & ~(evidence > 0)
    v, u = torch.nonzero(open_, as_tuple=True)
    z = depth[v, u]
    camera = torch.stack(((u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z), 1)
    points = camera @ rotation.T + center
    supports = torch.zeros(len(z), dtype=torch.int32, device=depth.device)
    violations = torch.zeros_like(supports)
    for other_evidence, other_K, other_rotation, other_center in others:
        support, violation = project_votes(points, other_evidence, other_K, other_rotation, other_center, tolerance)
        supports += support
        violations += violation
    rejected = (supports == 0) | (violations > supports)
    out = depth.clone()
    out[v[rejected], u[rejected]] = 0
    return out, {
        'valid_pixels': int((depth > 0).sum()),
        'outside_evidence': int(len(z)),
        'rejected_pixels': int(rejected.sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--trajectory', type=Path, required=True)
    parser.add_argument('--depth-dir', type=Path, required=True, help='fitted depth (the Gaussian pass)')
    parser.add_argument(
        '--evidence-dir',
        type=Path,
        required=True,
        nargs='+',
        help='checked multi-view depth the fit started from; with several, each fills where the earlier have none',
    )
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument(
        '--tolerance',
        type=float,
        default=0.01,
        help='relative depth difference counted as agreement (the pipeline\'s CONSISTENCY_TOLERANCE)',
    )
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    if not 0 < args.tolerance < 1:
        parser.error('tolerance must lie in (0, 1)')
    poses = load_poses(args.trajectory)
    intrinsics = frame_intrinsics(args.model)
    frames = [f for f in sorted(poses) if (args.depth_dir / f'{f:08d}_grounded.npy').is_file()]
    if len(frames) < 2:
        parser.error('need at least two frames with fitted depth')

    def load(directory: Path, frame: int) -> torch.Tensor:
        path = directory / f'{frame:08d}_grounded.npy'
        if not path.is_file():
            return None
        depth = np.load(path, allow_pickle=False)
        return torch.from_numpy(np.where(np.isfinite(depth) & (depth > 0), depth, 0).astype('float32')).to(args.device)

    as_tensor = lambda value: torch.as_tensor(value, dtype=torch.float32, device=args.device)

    def merged(frame: int):
        out = None
        for directory in args.evidence_dir:
            depth = load(directory, frame)
            if depth is None:
                continue
            out = depth if out is None else torch.where(out > 0, out, depth)
        return out

    evidence = {f: merged(f) for f in bar(frames, desc='Loading evidence', unit='frame')}
    K = {f: as_tensor(intrinsics[f]) for f in frames}
    pose = {f: (as_tensor(poses[f][0]), as_tensor(poses[f][1])) for f in frames}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    with torch.inference_mode():
        for frame in bar(frames, desc='Evidence anchor', unit='frame'):
            depth = load(args.depth_dir, frame)
            own = evidence[frame] if evidence[frame] is not None else torch.zeros_like(depth)
            others = [(evidence[f], K[f], *pose[f]) for f in frames if f != frame and evidence[f] is not None]
            out, report = anchor_frame(depth, own, K[frame], pose[frame], others, args.tolerance)
            np.save(args.output_dir / f'{frame:08d}_grounded.npy', out.cpu().numpy())
            reports.append({'frame': frame, **report})
    total = sum(r['valid_pixels'] for r in reports)
    rejected = sum(r['rejected_pixels'] for r in reports)
    summary = {
        'method': 'fitted depth kept where its own or other views\' evidence supports it (recon.depth.anchor)',
        'depth_dir': str(args.depth_dir),
        'evidence_dir': [str(d) for d in args.evidence_dir],
        'tolerance': args.tolerance,
        'frames': len(reports),
        'rejected_fraction': rejected / max(total, 1),
        'outside_evidence_fraction': sum(r['outside_evidence'] for r in reports) / max(total, 1),
        'per_frame': reports,
    }
    (args.output_dir / 'hybrid_depth.json').write_text(json.dumps(summary, indent=1) + '\n')
    done(f'Evidence anchor: {summary["rejected_fraction"]:.1%} of fitted depth pixels rejected')


if __name__ == '__main__':
    main()
