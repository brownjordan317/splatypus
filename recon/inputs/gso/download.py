#!/usr/bin/env python3
"""Download every Google Scanned Objects model from Gazebo Fuel, for rendered judge training data.

Dataset: L. Downs et al., "Google Scanned Objects: A High-Quality Dataset of 3D Scanned Household
Items", ICRA 2022; every model is released under CC BY 4.0 (the Fuel listing carries each model's
licence, and one not under CC BY 4.0 is skipped). Each model lands extracted in <output>/<name>/
(meshes/model.obj with its texture in materials/textures/), with the listing in <output>/models.json.
Training use only.
"""
from __future__ import annotations

import argparse
import io
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from recon.common.progress import bar, done

API = 'https://fuel.gazebosim.org/1.0/GoogleResearch/models'
LICENCE = 'Creative Commons Attribution 4.0 International'


def listing() -> list[dict]:
    models, page = [], 1
    while True:
        response = requests.get(API, params={'per_page': 100, 'page': page}, timeout=60)
        if response.status_code in (204, 404) or not response.content:
            return models
        response.raise_for_status()
        batch = response.json()
        if not batch:
            return models
        models += batch
        page += 1


def fetch(model: dict, output: Path) -> str:
    folder = output / model['name']
    if (folder / 'meshes/model.obj').is_file():
        return 'kept'
    for attempt in range(4):
        try:
            response = requests.get(f"{API}/{model['name']}.zip", timeout=300)
            response.raise_for_status()
            zipfile.ZipFile(io.BytesIO(response.content)).extractall(folder)
            return 'fetched'
        except (requests.RequestException, zipfile.BadZipFile):
            if attempt == 3:
                return 'failed'


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--output', type=Path, default=Path('/media/megrad/Data_Storage1/datasets/google_scanned_objects'))
    p.add_argument('--workers', type=int, default=8)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    models = [m for m in listing() if m.get('license_name') == LICENCE]
    (a.output / 'models.json').write_text(json.dumps(models, indent=1) + '\n')
    with ThreadPoolExecutor(a.workers) as pool:
        results = list(bar(pool.map(lambda m: fetch(m, a.output), models), total=len(models),
                           desc='Google Scanned Objects', unit='model'))
    counts = {k: results.count(k) for k in ('fetched', 'kept', 'failed')}
    done(f'{len(models)} models -> {a.output} ({counts})')


if __name__ == '__main__':
    main()
