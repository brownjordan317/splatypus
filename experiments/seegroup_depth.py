#!/usr/bin/env python3
"""SeeGroup (Wen et al., "SeeGroup: Multi-Layer Depth Estimation of Transparent Surfaces via Self-Determined Grouping", CVPR 2026;
BSD-3-Clause; checkpoint Hermera/SeeGroup) on a capture, as a candidate for the judge. SeeGroup predicts up to four depth
layers per pixel: on glass, the first layer is the glass itself and later ones what lies behind it. The model, its 518-px input
sizing and its layer ordering (sorted near to far, invalid layers masked by its own validity output) are SeeGroup's (model/,
test.py); the loop over photos is ours. Each photo's layers are fitted to our depth with one robust scale and offset (shared by
the layers), over pixels where ours exists. Writes OUTPUT/near/<frame>_grounded.npy (the nearest valid layer: the surface a
camera ray meets first, glass included) and OUTPUT/far/<frame>_grounded.npy (the farthest valid layer).
seegroup_depth.py IMAGES WORKING_FRAMES OUR_DEPTH OUTPUT"""
import json, sys, time
from pathlib import Path
import cv2, numpy as np, torch

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / 'third_party/SeeGroup'))
from model import init_model                                         # noqa: E402
from util.config import get_config_from_path                         # noqa: E402

images, frames, ours, out = (Path(x) for x in sys.argv[1:5])
(out / 'near').mkdir(parents=True, exist_ok=True); (out / 'far').mkdir(parents=True, exist_ok=True)
config = get_config_from_path(str(root / 'third_party/SeeGroup/config/val.py'))
config['local_rank'] = 0
config['pretrained_from'] = str(root / 'runs/models/seegroup/seegroup.pth')
t0 = time.time()
model = init_model(config).cuda().eval()
load = time.time() - t0
mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
working = sorted(frames.glob('*.png'))
H, W = cv2.imread(str(working[0])).shape[:2]
report, t1 = [], time.time()


def fit(x, y):
    a, b = np.polyfit(x, y, 1)
    for _ in range(2):
        r = y - (a * x + b)
        keep = np.abs(r - np.median(r)) <= 3 * 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-12
        a, b = np.polyfit(x[keep], y[keep], 1)
    return a, b, float(np.median(np.abs(y - (a * x + b)) / np.maximum(y, 1e-9)))


for path in working:
    n = int(path.stem)
    src = next(iter(sorted(images.glob(f'*{n:06d}.png'))), None) if not (images / f'{n:08d}.png').is_file() else images / f'{n:08d}.png'
    rgb = cv2.cvtColor(cv2.imread(str(src)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    x = torch.from_numpy(((rgb - mean) / std).transpose(2, 0, 1)).float()[None].cuda()
    with torch.inference_mode():
        r = model.forward_unscale({'image': x})
    depth = r['depth'][0]                                             # layers x h x w
    valid = r['valid_mask'][0] > 0
    sortable = depth.masked_fill(~valid, 1e5)
    layers, _ = sortable.sort(dim=0)
    layers = layers.masked_fill(layers >= 1e5, 0).cpu().numpy()
    count = (layers > 0).sum(0)
    near = layers[0]
    far = np.take_along_axis(layers, np.clip(count - 1, 0, None)[None], 0)[0]
    near, far = (cv2.resize(z, (W, H), interpolation=cv2.INTER_LINEAR) for z in (near, far))
    z = np.load(ours / f'{n:08d}_grounded.npy')
    m = (z > 0) & (near > 0)
    s = np.random.default_rng(n).permutation(np.flatnonzero(m))[:40000]
    a, b, e = fit(near.ravel()[s].astype(np.float64), z.ravel()[s].astype(np.float64))
    for name, layer in (('near', near), ('far', far)):
        v = a * layer + b
        np.save(out / name / f'{n:08d}_grounded.npy', np.where((layer > 0) & (v > 0), v, 0).astype(np.float32))
    report.append({'frame': n, 'scale': float(a), 'offset': float(b), 'fit_error': e, 'multi_layer_share': float((count > 1).mean())})
run = time.time() - t1
(out / 'candidate.json').write_text(json.dumps({'method': 'SeeGroup, per-frame robust fit to our depth', 'load_s': load, 'run_s': run,
                                                 'frames': report}, indent=1) + '\n')
print(f'SeeGroup: load {load:.0f} s, {len(working)} photos in {run:.0f} s ({run / len(working):.2f} s per photo); '
      f'fit error median {np.median([r["fit_error"] for r in report]):.4f}; pixels with more than one layer {np.median([r["multi_layer_share"] for r in report]) * 100:.1f}%')
