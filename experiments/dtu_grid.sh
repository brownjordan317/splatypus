#!/bin/bash
# 2026-11-28, DTU like-for-like with peers (the user: fix the review points). Every final-recipe DTU mesh, all 15 scans,
# both protocols, rescored with DTUeval-python's own mesh sampling (recon.evaluation.metrics.dtu --sampling grid) next to
# the logged uniform-sampling scores; means over the 12 test scans and over all 15 (the peers' set). CPU only, scoring only.
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD
D=runs/real/dtu_dataset; OUT=runs/tnt_diag/speed/dtu_grid.txt
for proto in dtu_dev dtu_given; do for s in scan24 scan37 scan63 scan40 scan55 scan65 scan69 scan83 scan97 scan105 scan106 scan110 scan114 scan118 scan122; do
  case $s in scan24|scan37|scan63) R=runs/tnt_diag/local_dtu/$proto/$s/fssim;; *) R=runs/real/$proto/$s/run;; esac
  [ -s $R/metrics/object_dtu_grid.json ] || nice -n 10 python3 -m recon.evaluation.metrics.dtu $R/mesh/object.ply --reference $D/$s/reference \
    --trajectory $R/poses/export/trajectory.csv --pose-dir $D/$s/pose --output $R/metrics/object_dtu_grid.json --sampling grid > /dev/null 2>&1 \
    || echo "$proto $s FAILED"
done; done
python3 - > $OUT <<'PY'
import json
print('DTU, final recipe, uniform sampling (logged) vs DTUeval-python grid sampling: chamfer / shape mm')
for proto, name in (('dtu_dev', 'estimated'), ('dtu_given', 'calibrated')):
    rows = {}
    for s in 'scan24 scan37 scan63 scan40 scan55 scan65 scan69 scan83 scan97 scan105 scan106 scan110 scan114 scan118 scan122'.split():
        r = f'runs/tnt_diag/local_dtu/{proto}/{s}/fssim' if s in ('scan24', 'scan37', 'scan63') else f'runs/real/{proto}/{s}/run'
        u, g = (json.load(open(f'{r}/metrics/object_dtu{x}.json')) for x in ('', '_grid'))
        rows[s] = (u['chamfer_mm'], g['chamfer_mm'], u['shape_chamfer_mm'], g['shape_chamfer_mm'])
        print(f'  {name:<10} {s:<7} uniform {rows[s][0]:.3f} / {rows[s][2]:.3f}   grid {rows[s][1]:.3f} / {rows[s][3]:.3f}')
    for label, keys in (('test 12', [k for k in rows if k not in ('scan24', 'scan37', 'scan63')]), ('all 15', list(rows))):
        m = [sum(rows[k][i] for k in keys) / len(keys) for i in range(4)]
        print(f'  {name:<10} mean {label}: uniform {m[0]:.3f} / {m[2]:.3f}   grid {m[1]:.3f} / {m[3]:.3f}')
PY
cat $OUT
