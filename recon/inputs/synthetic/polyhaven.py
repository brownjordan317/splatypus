#!/usr/bin/env python3
"""Download Poly Haven HDR environments and floor textures, to light and stage rendered captures.

Poly Haven (https://polyhaven.com) assets are CC0. Writes <output>/hdris/<id>.hdr (2k equirectangular)
and <output>/floors/<id>/{diffuse,rough}.jpg (2k), with each listing's metadata in <output>/<kind>.json.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from recon.common.progress import bar, done

API = 'https://api.polyhaven.com'


def save(url: str, path: Path) -> bool:
    if path.is_file():
        return True
    for _ in range(3):
        try:
            response = requests.get(url, timeout=300)
            response.raise_for_status()
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_suffix(path.suffix + '.part')
            partial.write_bytes(response.content)
            partial.rename(path)
            return True
        except requests.RequestException:
            pass
    return False


def hdri(asset: str, output: Path) -> bool:
    files = requests.get(f'{API}/files/{asset}', timeout=60).json()
    return save(files['hdri']['2k']['hdr']['url'], output / 'hdris' / f'{asset}.hdr')


def floor(asset: str, output: Path) -> bool:
    files = requests.get(f'{API}/files/{asset}', timeout=60).json()
    maps = {'diffuse': 'Diffuse', 'rough': 'Rough'}
    return all(save(files[key]['2k']['jpg']['url'], output / 'floors' / asset / f'{name}.jpg')
               for name, key in maps.items() if key in files) and 'Diffuse' in files


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--output', type=Path, default=Path('/media/megrad/Data_Storage1/datasets/polyhaven'))
    p.add_argument('--workers', type=int, default=8)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    for kind, query, fetch in (('hdris', {'t': 'hdris'}, hdri), ('floors', {'t': 'textures', 'c': 'floor'}, floor)):
        assets = requests.get(f'{API}/assets', params=query, timeout=60).json()
        (a.output / f'{kind}.json').write_text(json.dumps(assets, indent=1) + '\n')
        with ThreadPoolExecutor(a.workers) as pool:
            ok = list(bar(pool.map(lambda asset: fetch(asset, a.output), assets), total=len(assets),
                          desc=f'Poly Haven {kind}', unit='asset'))
        done(f'{sum(ok)} of {len(ok)} {kind} -> {a.output / kind}')


if __name__ == '__main__':
    main()
