#!/usr/bin/env python3
"""Render scanned objects into captures laid out as MobileBrick scenes, for judge (and distillation) training.

Each model - a Google Scanned Objects folder (recon.inputs.gso.download) or an OmniObject3D textured
scan (<category>/<object>/Object.usd from the Hugging Face copy of its scans), both colour only and so
given a random surface finish, or an Amazon Berkeley Objects glb (3dmodels/original/*/*.glb; its own
physically based materials) - is staged on a Poly Haven floor under a Poly Haven HDR environment
(recon.inputs.synthetic.polyhaven) and filmed by a handheld-style orbit (recon.inputs.synthetic.staging).

  render  one Blender session renders the models in the given order (recon.inputs.synthetic.render_blender),
          holding the GPU lock per object and staying at most --lead objects ahead of the pool's judge data;
  finish  per object, on the CPU: sensor noise and JPEG compression, and the true depth and mask ray-cast
          in the same cameras (recon.evaluation.diagnostics.oracle_depth) from the geometry Blender itself
          imported and exported, so the labels are exact whatever the format's axis conventions.

Output per object, as runs/real/mobilebrick_dataset/train/<scene>:

  image/<frame>.jpg  mask/<frame>.png  intrinsic/<frame>.txt  pose/<frame>.txt (OpenCV camera to world,
  metres)  gt_depth/<frame>.png (mm, object only)  mesh/gt_mesh.ply  render.json (every choice made)

The rendered scenes are training data only; none is a dev, test, DTU or Tanks and Temples scene.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from recon.common.progress import bar, done
from recon.evaluation.diagnostics.oracle_depth import render_depth
from recon.inputs.synthetic.staging import list_models, model_name

DATASETS = Path('/media/megrad/Data_Storage1/datasets')


def noisy_jpeg(rendered: np.ndarray, rng: np.random.Generator, quality: int) -> bytes:
    """Sensor noise (shot and read) and JPEG compression."""
    x = rendered.astype(np.float32) / 255
    noisy = x + rng.normal(size=x.shape).astype(np.float32) * np.sqrt(.00004 + .0004 * x)
    return cv2.imencode('.jpg', np.clip(noisy * 255 + .5, 0, 255).astype(np.uint8),
                        [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


def render(models: list[Path], a: argparse.Namespace) -> None:
    """Render the models in order in one Blender session."""
    a.output.mkdir(parents=True, exist_ok=True)
    queue = {'models': [str(m) for m in models], 'output': str(a.output), 'polyhaven': str(a.polyhaven),
             'frames': a.frames, 'samples': a.samples, 'lock': str(a.gpu_lock) if a.gpu_lock else None,
             'judge_data': str(a.judge_data) if a.judge_data else None, 'lead': a.lead}
    path = a.output / f'_queue_{abs(hash(tuple(queue['models']))) % 10 ** 8}.json'
    path.write_text(json.dumps(queue) + '\n')
    subprocess.run([a.blender, '-b', '--factory-startup', '--python',
                    str(Path(__file__).with_name('render_blender.py')), '--', str(path)],
                   check=True, stdout=subprocess.DEVNULL)
    path.unlink()


def finish(output: Path) -> dict:
    """Turn one object's Blender output (output/_render) into the MobileBrick-style scene."""
    renders = output / '_render'
    job = json.loads((renders / 'job.json').read_text())
    mesh = o3d.io.read_triangle_mesh(str(renders / 'geometry.ply'))
    mesh.remove_duplicated_vertices()
    mesh = o3d.geometry.TriangleMesh(mesh.vertices, mesh.triangles)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    K, (width, height) = np.array(job['K']), job['size']
    rng = np.random.default_rng(job['noise_seed'])
    for folder in ('image', 'mask', 'intrinsic', 'pose', 'gt_depth', 'mesh'):
        (output / folder).mkdir(exist_ok=True)
    for frame, pose in zip(job['frames'], job['cameras']):
        pose = np.array(pose)
        rendered = cv2.imread(str(renders / f'{frame:06d}.png'))
        (output / 'image' / f'{frame:06d}.jpg').write_bytes(noisy_jpeg(rendered, rng, job['jpeg_quality']))
        depth = render_depth(scene, K, pose[:3, :3], pose[:3, 3], height, width)
        cv2.imwrite(str(output / 'mask' / f'{frame:06d}.png'), (depth > 0).astype(np.uint8) * 255)
        cv2.imwrite(str(output / 'gt_depth' / f'{frame:06d}.png'), np.round(depth * 1000).astype(np.uint16))
        np.savetxt(output / 'intrinsic' / f'{frame:06d}.txt', K, fmt='%.8f')
        np.savetxt(output / 'pose' / f'{frame:06d}.txt', pose, fmt='%.8f')
    o3d.io.write_triangle_mesh(str(output / 'mesh/gt_mesh.ply'), mesh)
    record = {key: value for key, value in job.items() if key != 'cameras'}
    (output / 'render.json').write_text(json.dumps(record, indent=1) + '\n')
    for path in renders.iterdir():
        path.unlink()
    renders.rmdir()
    return record


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('mode', choices=('render', 'finish', 'both'), help="'both': render, then finish each")
    p.add_argument('--models', type=Path, default=DATASETS / 'google_scanned_objects',
                   help='GSO folder of model folders, ABO 3dmodels/original (glb files one level down) or '
                        'the OmniObject3D scans (<category>/<object>/Object.usd)')
    p.add_argument('--polyhaven', type=Path, default=DATASETS / 'polyhaven')
    p.add_argument('--output', type=Path, default=DATASETS / 'gso_captures')
    p.add_argument('--only', nargs='*', help='Model names, rendered in this order (default: every model)')
    p.add_argument('--frames', type=int, default=40)
    p.add_argument('--samples', type=int, default=24, help='Cycles samples (denoised; 64 differed by 1.3/255 on the object)')
    p.add_argument('--blender', default='blender')
    p.add_argument('--gpu-lock', type=Path, help='Lock file to hold per object while rendering (the Makefile GPU_LOCK)')
    p.add_argument('--judge-data', type=Path, help="The pool's judge data, for --lead")
    p.add_argument('--lead', type=int, default=10 ** 9, help='Render at most this many objects ahead of the judge data')
    a = p.parse_args()
    found = {model_name(m): m for m in list_models(a.models)}
    models = [found[n] for n in a.only] if a.only else list(found.values())
    if a.mode in ('render', 'both'):
        render(models, a)
    if a.mode in ('finish', 'both'):
        for model in bar(models, desc='Finishing captures', unit='object'):
            out = a.output / model_name(model)
            if (out / '_render/job.json').is_file() and not (out / 'render.json').is_file():
                finish(out)
    failed = [model_name(m) for m in models if (a.output / model_name(m) / '_render/failed.txt').is_file()]
    done(f'{len(models)} models -> {a.output}' + (f'; failed: {", ".join(failed)}' if failed else ''))


if __name__ == '__main__':
    main()
