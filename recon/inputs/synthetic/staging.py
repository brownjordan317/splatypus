"""How one rendered capture is staged and filmed: pure numpy, so Blender's own Python imports it too.

plan() turns a model's bounds into the whole job for recon.inputs.synthetic.render_blender - the Poly
Haven floor and HDR environment, the surface finish, the intrinsics and a handheld-style orbit (about
one turn, elevation wandering in 15-65 degrees, the distance breathing, aim and roll jittering) - every
draw from one generator seeded by the model's name, so a capture is reproducible.
"""
from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np

SIZE = (1920, 1440)
FOCAL = 1458.6                                              # MobileBrick's iPhone at this size
SOURCES = {'.glb': 'Amazon Berkeley Objects (CC BY 4.0, Amazon.com)',
           '.usd': 'OmniObject3D (CC BY 4.0, Wu et al., CVPR 2023)', '': 'Google Scanned Objects (CC BY 4.0, Google LLC)'}


def model_files(model: Path) -> tuple[str, str | None]:
    """(mesh, colour texture or None) of a GSO folder, an OmniObject3D USD or a glb file."""
    if model.suffix.lower() in ('.glb', '.gltf'):
        return str(model), None
    if model.suffix.lower() == '.usd':
        return str(model), str(model.parent / 'textures/Scan.jpg')
    return str(model / 'meshes/model.obj'), str(model / 'materials/textures/texture.png')


def model_name(model: Path) -> str:
    return model.parent.name if model.suffix.lower() == '.usd' else model.stem if model.suffix else model.name


def list_models(root: Path) -> list[Path]:
    """GSO model folders, ABO glbs (one level down) and OmniObject3D USDs (two levels down) under root."""
    return sorted([m for m in root.iterdir() if (m / 'meshes/model.obj').is_file()]
                  + list(root.glob('*/*.glb')) + list(root.glob('*/*/Object.usd')))


def smooth(rng: np.random.Generator, count: int, scale: float, knots: int = 6) -> np.ndarray:
    """A smooth random curve (count,) of about unit amplitude times scale."""
    return np.interp(np.linspace(0, knots - 1, count), np.arange(knots), rng.normal(size=knots)) * scale


def look_at(center: np.ndarray, target: np.ndarray, roll: float) -> np.ndarray:
    """OpenCV camera-to-world: z towards the target, y down, rolled about z."""
    z = target - center
    z /= np.linalg.norm(z)
    x = np.cross(z, [0., 0., 1.])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    c, s = np.cos(roll), np.sin(roll)
    x, y = c * x + s * y, -s * x + c * y
    pose = np.eye(4)
    pose[:3, :3] = np.stack([x, y, z], 1)
    pose[:3, 3] = center
    return pose


def orbit(low: np.ndarray, high: np.ndarray, K: np.ndarray, frames: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Handheld-style camera-to-world poses around the box low..high."""
    middle = (low + high) / 2
    radius = np.linalg.norm(high - low) / 2
    fill = rng.uniform(.6, .95)                           # share of the image height the object spans
    distance = radius / (fill * np.tan(np.arctan(SIZE[1] / 2 / K[1, 1])))
    turns = rng.uniform(.95, 1.25)
    t = np.linspace(0, 1, frames)
    azimuth = rng.uniform(0, 2 * np.pi) + 2 * np.pi * turns * t * rng.choice([-1, 1]) + smooth(rng, frames, .05)
    elevation = np.radians(np.clip(rng.uniform(25, 50) + smooth(rng, frames, 12, 4), 15, 65))
    reach = distance * (1 + smooth(rng, frames, .08))
    poses = []
    for i in range(frames):
        direction = np.array([np.cos(elevation[i]) * np.cos(azimuth[i]),
                              np.cos(elevation[i]) * np.sin(azimuth[i]), np.sin(elevation[i])])
        centre = middle + reach[i] * direction
        aim = middle + rng.normal(size=3) * radius * .05
        poses.append(look_at(centre, aim, np.radians(rng.normal(0, 2))))
    return poses


def choose(model: Path, polyhaven: Path, rng: np.random.Generator) -> dict:
    """The staging of one capture."""
    hdris = sorted((polyhaven / 'hdris').glob('*.hdr'))
    floors = sorted(f for f in (polyhaven / 'floors').iterdir() if (f / 'diffuse.jpg').is_file())
    floor = floors[rng.integers(len(floors))]
    glossy = rng.random() < .3
    return {'hdri': str(hdris[rng.integers(len(hdris))]), 'hdri_rotation': float(rng.uniform(0, 2 * np.pi)),
            'hdri_strength': float(rng.uniform(.7, 1.4)), 'brightness': float(rng.uniform(.3, .5)),
            'floor_diffuse': str(floor / 'diffuse.jpg'),
            'floor_rough': str(floor / 'rough.jpg') if (floor / 'rough.jpg').is_file() else None,
            'floor_tiles': float(rng.uniform(2, 6)), 'floor_rotation': float(rng.uniform(0, np.pi)),
            'roughness': float(rng.uniform(.15, .35) if glossy else rng.uniform(.4, .9)),
            'specular': float(rng.uniform(.4, .8) if glossy else rng.uniform(.2, .5)),
            **dict(zip(('mesh', 'texture'), model_files(model)))}


def plan(model: Path, low: np.ndarray, high: np.ndarray, polyhaven: Path, frames: int, samples: int) -> dict:
    """The full job for one model whose geometry spans low..high (world coordinates, Z up)."""
    rng = np.random.default_rng(zlib.crc32(model_name(model).encode()))
    staging = choose(model, polyhaven, rng)
    K = np.array([[FOCAL * rng.uniform(.95, 1.05), 0, SIZE[0] / 2 - .5 + rng.normal(0, 4)],
                  [0, 0, SIZE[1] / 2 - .5 + rng.normal(0, 4)], [0, 0, 1]])
    K[1, 1] = K[0, 0]
    poses = orbit(low, high, K, frames, rng)
    return {**staging, 'model': model_name(model), 'licence': f'{SOURCES[model.suffix.lower()]}; Poly Haven (CC0)',
            'size': list(SIZE), 'K': K.tolist(), 'samples': samples,
            'center': ((low + high) / 2).tolist(), 'floor_z': float(low[2]) - 1e-4,
            'floor_size': float(np.linalg.norm(high - low) * 40), 'jpeg_quality': int(rng.integers(85, 96)),
            'noise_seed': int(rng.integers(2 ** 31)), 'frames': list(range(frames)), 'cameras': [p.tolist() for p in poses]}
