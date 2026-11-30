#!/usr/bin/env python3
"""Pose-free feed-forward baseline: VGGT alone predicts every camera and depth map in one pass; written as a run that
our meshing and scorers read.

    python3 experiments/vggt_posefree.py SEQUENCE REFERENCE_RUN OUT_RUN [--max-frames N] [--conf-drop 50]

2026-11-28 (the user: fix the review points; a reviewer will want one pose-free row). VGGT-1B (Wang et al., CVPR 2025;
facebookresearch/vggt, its documented inference: load_and_preprocess_images, then pose_encoding_to_extri_intri for the
cameras and the depth head with its confidence) on every photo of SEQUENCE/frames (or --max-frames, evenly spaced), all in
one forward pass (on a 24 GB GPU the count is lowered until it fits). Pixels in the lowest --conf-drop percent of VGGT's
depth confidence are dropped, the default of VGGT's own demo (conf_thres 50). No COLMAP, no bundle adjustment, no other
network. For scoring only, the prediction is placed in REFERENCE_RUN's frame by one similarity (Umeyama) between VGGT's
camera centres and that run's for the same photos - the usual evaluation of pose-free methods (align the predicted
cameras, then score); the benchmark scorers then align as they do for every run. OUT_RUN gets poses/sparse_txt (one
PINHOLE camera per photo), poses/export/trajectory.csv, depth/vggt_posefree/<frame>_grounded.npy at the working size,
and links to REFERENCE_RUN's prepared/, lens/ and points/ where they exist. Depth outside the dataset's object masks
(SEQUENCE/masks; all white on Tanks and Temples) is dropped, as peers cull DTU meshes with them. Report only.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from recon.common.trajectory import load_poses

p = argparse.ArgumentParser()
p.add_argument('sequence', type=Path)
p.add_argument('reference', type=Path)
p.add_argument('out', type=Path)
p.add_argument('--max-frames', type=int, default=100000)
p.add_argument('--conf-drop', type=float, default=50.)
a = p.parse_args()

from huggingface_hub import snapshot_download
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri

ref = load_poses(a.reference / 'poses/export/trajectory.csv')
paths = sorted(x for x in (a.sequence / 'frames').glob('*.png') if int(x.stem) in ref)
H, W = cv2.imread(str(paths[0])).shape[:2]
network = VGGT.from_pretrained(snapshot_download('facebook/VGGT-1B', local_files_only=True)).cuda().eval()
network.track_head = None; network.point_head = None
n = min(a.max_frames, len(paths)); started = time.time()
while True:
    pick = [paths[i] for i in np.linspace(0, len(paths) - 1, n).round().astype(int)]
    try:
        images = load_and_preprocess_images([str(x) for x in pick]).cuda()
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            out = network(images)
        extrinsic, intrinsic = pose_encoding_to_extri_intri(out['pose_enc'], images.shape[-2:])
        depth, conf = out['depth'][0, ..., 0].float().cpu().numpy(), out['depth_conf'][0].float().cpu().numpy()
        extrinsic, intrinsic = extrinsic[0].float().cpu().numpy(), intrinsic[0].float().cpu().numpy()
        break
    except torch.OutOfMemoryError:
        del images; torch.cuda.empty_cache(); n = int(n * .75)
        print(f'out of memory, retrying with {n} photos', flush=True)
        if n < 8:
            raise
seconds = time.time() - started
h, w = images.shape[-2:]
frames = [int(x.stem) for x in pick]
# VGGT's extrinsic maps world to camera (OpenCV); centres c = -R^T t. Similarity to the reference centres (Umeyama).
R = extrinsic[:, :, :3]; t = extrinsic[:, :, 3]
c = -np.einsum('nji,nj->ni', R, t)
r = np.stack([ref[f][1] for f in frames])
mc, mr = c.mean(0), r.mean(0); X, Y = c - mc, r - mr
U, S, Vt = np.linalg.svd(Y.T @ X / len(c)); D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))
rot = U @ D @ Vt; scale = np.trace(np.diag(S) @ D) / (X ** 2).sum(1).mean()
centre_error = np.linalg.norm(scale * X @ rot.T - Y, axis=1)
model = a.out / 'poses/sparse_txt'; model.mkdir(parents=True, exist_ok=True); (a.out / 'poses/export').mkdir(parents=True, exist_ok=True)
dd = a.out / 'depth/vggt_posefree'; dd.mkdir(parents=True, exist_ok=True)
threshold = np.percentile(conf, a.conf_drop)
cams, imgs, traj = [], [], ['frame,status,tx,ty,tz,qx,qy,qz,qw,matches,inliers,landmarks,processing_ms']
for k, f in enumerate(frames):
    Rw = R[k] @ rot.T                                      # world (reference frame) to camera
    centre = scale * (c[k] - mc) @ rot.T + mr
    tw = -Rw @ centre
    K = intrinsic[k] * np.array([[W / w], [H / h], [1.]])  # VGGT pixels to the working size (whole image kept)
    cams.append(f'{k + 1} PINHOLE {W} {H} {K[0, 0]} {K[1, 1]} {K[0, 2]} {K[1, 2]}')
    q = Rotation.from_matrix(Rw).as_quat()                 # x, y, z, w
    imgs += [f'{k + 1} {q[3]} {q[0]} {q[1]} {q[2]} {tw[0]} {tw[1]} {tw[2]} {k + 1} {f:08d}.png', '0 0 -1']   # one observation with no 3D point: our parser drops empty lines
    qc = Rotation.from_matrix(Rw.T).as_quat()
    traj.append(f'{f},tracked,{centre[0]},{centre[1]},{centre[2]},{qc[0]},{qc[1]},{qc[2]},{qc[3]},0,0,0,0')
    d = cv2.resize(np.where(conf[k] >= threshold, depth[k] * scale, 0).astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST)
    mask = a.sequence / 'masks' / f'{f:08d}.png'           # the dataset's object masks (all white on Tanks and Temples)
    if mask.is_file():
        d *= cv2.resize(cv2.imread(str(mask), cv2.IMREAD_GRAYSCALE), (W, H), interpolation=cv2.INTER_NEAREST) > 127
    np.save(dd / f'{f:08d}_grounded.npy', d)
(model / 'cameras.txt').write_text('\n'.join(cams) + '\n')
(model / 'images.txt').write_text('\n'.join(imgs) + '\n')
(model / 'points3D.txt').write_text('')
(a.out / 'poses/export/trajectory.csv').write_text('\n'.join(traj) + '\n')
for e in ('prepared', 'lens', 'points'):
    if (a.reference / e).exists() and not (a.out / e).exists():
        (a.out / e).symlink_to((a.reference / e).resolve())
summary = {'method': 'VGGT-1B feed-forward cameras and depth, one pass (experiments/vggt_posefree.py)', 'photos': len(frames),
           'of': len(paths), 'input_size': [int(h), int(w)], 'seconds': seconds, 'conf_drop_percent': a.conf_drop,
           'similarity_scale': float(scale), 'centre_error_median': float(np.median(centre_error)),
           'centre_error_relative': float(np.median(centre_error) / np.linalg.norm(Y, axis=1).mean())}
(a.out / 'posefree.json').write_text(json.dumps(summary, indent=1) + '\n')
print(json.dumps(summary))
