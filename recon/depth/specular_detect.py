#!/usr/bin/env python3
"""Candidate specular objects in every photo: SAM 3 (Meta, 2025; facebook/sam3, SAM License; Carion et al., "SAM 3: Segment
Anything with Concepts") concept segmentation with a few material words, on the full-resolution photos. Runs in its own
environment (~/.venvs/me566-sam3). The masks are candidates only: recon.depth.specular_objects links them across views and
decides which are kept.
Writes <frame>_detect.npz on the working grid: masks (bool, n x H x W), phrases, scores; detect.json with timings.

  python -m recon.depth.specular_detect IMAGES --frames WORKING --output-dir DIR [--phrases glass,mirror,chrome]
  python -m recon.depth.specular_detect IMAGES --frames WORKING --verify OBJECTS_DIR

--verify checks every mask recon.depth.specular_objects filled in from neighbouring views against its own photo: SAM 3 is
prompted with the fill's box (Sam3TrackerModel, box prompt), and the fill is kept, replaced by SAM's exact mask, only if the two
overlap by more than half (IoU); otherwise it is dropped. A fill drawn over something the depth does not hold (a person walking
past the static scene) does not survive. Writes <frame>_objects.npz back with the verified masks.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image


def verify(images: Path, objects: Path, H: int, W: int) -> None:
    from transformers import Sam3TrackerModel, Sam3TrackerProcessor

    t0 = time.time()
    model = Sam3TrackerModel.from_pretrained('facebook/sam3').cuda().eval()
    processor = Sam3TrackerProcessor.from_pretrained('facebook/sam3')
    kept = dropped = 0
    for path in sorted(objects.glob('*_objects.npz')):
        d = np.load(path)
        masks, ids, filled = list(d['masks']), list(d['ids']), list(d['filled'])
        todo = [k for k, fl in enumerate(filled) if fl]
        if not todo:
            continue
        frame = int(path.name[:8])
        image_path = (
            next(images.glob(f'*{frame:06d}.png'), None)
            if not (images / f'{frame:08d}.png').is_file()
            else images / f'{frame:08d}.png'
        )
        image = Image.open(image_path).convert('RGB')
        sx, sy = image.width / W, image.height / H
        boxes = []
        for k in todo:
            ys, xs = np.nonzero(masks[k])
            boxes.append(
                [float(xs.min() * sx), float(ys.min() * sy), float((xs.max() + 1) * sx), float((ys.max() + 1) * sy)]
            )
        inputs = processor(images=image, input_boxes=[boxes], return_tensors='pt').to('cuda')
        with torch.inference_mode():
            out = model(**inputs, multimask_output=False)
        sam = processor.post_process_masks(out.pred_masks.cpu(), inputs['original_sizes'])[0][:, 0].numpy()
        drop = []
        for k, m in zip(todo, sam):
            m = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
            iou = (m & masks[k]).sum() / max((m | masks[k]).sum(), 1)
            if iou > 0.5:
                masks[k] = m
                kept += 1
            else:
                drop.append(k)
                dropped += 1
        keep = [k for k in range(len(masks)) if k not in drop]
        np.savez_compressed(
            path,
            masks=np.array([masks[k] for k in keep], bool).reshape(-1, H, W),
            ids=np.array([ids[k] for k in keep], int),
            filled=np.array([filled[k] for k in keep], bool),
        )
    report = objects / 'objects.json'
    data = json.loads(report.read_text())
    data['verify'] = {'kept': kept, 'dropped': dropped, 'seconds': time.time() - t0}
    report.write_text(json.dumps(data, indent=1) + '\n')
    print(f'filled-in masks checked against their photos: {kept} kept, {dropped} dropped, {time.time() - t0:.0f} s')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('images', type=Path, help='Full-resolution photos (<frame>.png)')
    parser.add_argument('--frames', type=Path, required=True, help='Working frames: the grid the masks are written on')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--phrases', default='glass,mirror,chrome')
    parser.add_argument(
        '--threshold', type=float, default=0.4, help="SAM 3's own instance score cut (its examples use 0.5)"
    )
    parser.add_argument(
        '--verify', type=Path, help='Check the filled-in masks of recon.depth.specular_objects in this folder instead'
    )
    args = parser.parse_args()
    H, W = cv2.imread(str(next(iter(sorted(args.frames.glob('*.png')))))).shape[:2]
    if args.verify:
        verify(args.images, args.verify, H, W)
        return
    from transformers import Sam3Model, Sam3Processor

    t0 = time.time()
    model = Sam3Model.from_pretrained('facebook/sam3', torch_dtype=torch.float16).cuda().eval()
    processor = Sam3Processor.from_pretrained('facebook/sam3')
    load = time.time() - t0
    phrases = args.phrases.split(',')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    t1, count = time.time(), 0
    paths = sorted(args.images.glob('*.png'))
    # The photo is encoded once and its features reused for every phrase - forward() runs the same vision encoder when
    # given pixels - and photos are read and results saved on threads (2026-11-25; three encodings per photo before).
    from concurrent.futures import ThreadPoolExecutor

    reader, writer, prefetch = ThreadPoolExecutor(2), ThreadPoolExecutor(2), 4
    loads = [reader.submit(lambda q: Image.open(q).convert('RGB'), q) for q in paths[:prefetch]]
    saves = []
    for index, path in enumerate(paths):  # DTU names photos 000000.png, the working frames 00000000.png
        if index + prefetch < len(paths):
            loads.append(reader.submit(lambda q: Image.open(q).convert('RGB'), paths[index + prefetch]))
        image = loads[index].result()
        loads[index] = None
        masks, names, scores = [], [], []
        with torch.inference_mode():
            vision = None
            for phrase in phrases:
                inputs = processor(images=image, text=phrase, return_tensors='pt').to('cuda')
                inputs = {k: (v.half() if torch.is_floating_point(v) else v) for k, v in inputs.items()}
                pixels = inputs.pop('pixel_values')
                if vision is None:
                    vision = model.vision_encoder(pixels)
                out = model(vision_embeds=vision, **inputs)
                r = processor.post_process_instance_segmentation(
                    out, threshold=args.threshold, mask_threshold=0.5, target_sizes=[(H, W)]
                )[0]
                for m, s in zip(r['masks'].cpu().numpy(), r['scores'].float().cpu().numpy()):
                    if m.any():
                        masks.append(m > 0)
                        names.append(phrase)
                        scores.append(float(s))
        count += len(masks)
        saves.append(
            writer.submit(
                np.savez_compressed,
                args.output_dir / f'{int(path.stem):08d}_detect.npz',
                masks=np.array(masks, bool).reshape(-1, H, W),
                phrases=np.array(names),
                scores=np.array(scores, np.float32),
            )
        )
    for save in saves:
        save.result()
    run = time.time() - t1
    (args.output_dir / 'detect.json').write_text(
        json.dumps(
            {
                'model': 'facebook/sam3',
                'phrases': phrases,
                'threshold': args.threshold,
                'photos': len(paths),
                'detections': count,
                'load_s': load,
                'run_s': run,
            },
            indent=1,
        )
        + '\n'
    )
    print(
        f'{count} detections in {len(paths)} photos; load {load:.0f} s, {run:.0f} s ({run / len(paths):.2f} s per photo)'
    )


if __name__ == '__main__':
    main()
