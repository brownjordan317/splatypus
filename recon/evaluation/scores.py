#!/usr/bin/env python3
"""Every benchmark score in one table: runs/scores.csv (one row per scored mesh).

Walks runs/ for the official metrics files (DTU `*_dtu.json` from `make evaluate-dtu`, Tanks and Temples `tnt*.json`
from `recon.evaluation.metrics.tnt`) and keeps rows already in the table whose files are gone, so deleting a run never
loses its score. Columns: benchmark, scene, run (the path under runs/ that holds the metrics), file, the official
metrics (DTU chamfer / accuracy / completeness and shape chamfer in mm; TnT F-score, precision, recall in %), and the
file's date. Load it with `pandas.read_csv('runs/scores.csv')`.

  python3 -m recon.evaluation.scores            (rewrites runs/scores.csv)
  python3 -m recon.evaluation.scores --import OLD.json   (also takes rows from a {path: metrics} JSON)
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
from pathlib import Path

ROOT = Path('runs')
TABLE = ROOT / 'scores.csv'
FIELDS = [
    'benchmark',
    'scene',
    'run',
    'file',
    'chamfer_mm',
    'accuracy_mm',
    'completeness_mm',
    'shape_chamfer_mm',
    'fscore',
    'precision',
    'recall',
    'date',
    'present',
]
TNT = ('Barn', 'Caterpillar', 'Courthouse', 'Ignatius', 'Meetingroom', 'Truck')


def describe(path: Path, metrics: dict) -> dict | None:
    parts = path.parts
    run = str(Path(*parts[:-2])) if len(parts) > 2 else str(path.parent)
    if path.name.endswith('_dtu.json') or 'chamfer_mm' in metrics:
        scene = next((p for p in reversed(parts) if p.startswith('scan')), '')
        benchmark = 'DTU'
    elif path.name.startswith('tnt') or 'fscore' in metrics:
        scene = next((t for p in reversed(parts) for t in TNT if p.startswith(t)), '')
        benchmark = 'TanksAndTemples'
    else:
        return None
    row = {'benchmark': benchmark, 'scene': scene, 'run': run, 'file': path.name}
    for key in FIELDS[4:11]:
        if key in metrics and metrics[key] is not None:
            row[key] = round(float(metrics[key]), 4)
    return row


def collect(extra: list[Path]) -> list[dict]:
    rows = {}
    if TABLE.is_file():
        with TABLE.open(newline='') as stream:
            for row in csv.DictReader(stream):
                row['present'] = 'no'
                rows[(row['run'], row['file'])] = row
    for source in extra:
        for name, metrics in json.loads(source.read_text()).items():
            path = Path(name) if Path(name).parts[0] == 'runs' else ROOT / name
            row = describe(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path, metrics)
            if row and (row['run'], row['file']) not in rows:
                row.update(date='', present='no')
                rows[(row['run'], row['file'])] = row
    for path in ROOT.rglob('*.json'):
        if (
            'metrics' not in path.parts
            or path.parts[1] == 'models'
            or not (path.name.endswith('_dtu.json') or path.name.startswith('tnt'))
        ):
            continue
        try:
            row = describe(path.relative_to(ROOT), json.loads(path.read_text()))
        except (json.JSONDecodeError, OSError):
            continue
        if row:
            row.update(date=datetime.date.fromtimestamp(path.stat().st_mtime).isoformat(), present='yes')
            rows[(row['run'], row['file'])] = row
    return sorted(rows.values(), key=lambda r: (r['benchmark'], r['scene'], r['run'], r['file']))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--import', dest='extra', type=Path, nargs='*', default=[])
    args = parser.parse_args()
    rows = collect(args.extra)
    with TABLE.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, FIELDS, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    print(
        f'{len(rows)} scores in {TABLE} ({sum(r.get("present") == "yes" for r in rows)} with their run still on disk)'
    )


if __name__ == '__main__':
    main()
