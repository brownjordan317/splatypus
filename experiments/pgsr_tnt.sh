#!/bin/bash
# PGSR's own Tanks and Temples recipe, unchanged (third_party/PGSR scripts/run_tnt.py: train.py -r2 --ncc_scale 0.5
# --densify_abs_grad_threshold 0.00015 --opacity_cull_threshold 0.05 --exposure_compensation, 30k iterations; then
# scripts/render_tnt.py --num_cluster 1 --use_depth_filter, TSDF voxel = largest side of transforms.json's aabb_range
# / 2048, truncation 4 voxels), on arm U's inputs: the undistorted 1920 px frames and our solve's cameras (scaled
# from the 1200 px working size), SfM points as the start, the scorer's crop box as aabb_range (PGSR's T&T data
# derives it from the same crop). Scored with our scorer. Peer comparison, report only. ARM=G uses arm G (reference poses),
# ARM=LSF the radial-lens shared-focal run (its undistorted photos).
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
D=${TNT_ROOT:-/media/megrad/Data_Storage1/datasets/tanks_and_temples}
PY=$HOME/.venvs/me566-2dgs/bin/python
ARM=${ARM:-U}; TAG=$([ $ARM = U ] && echo PGSR || echo PGSR_$ARM)
for s in ${SCENES:-Truck}; do
  U=$PWD/runs/tnt_diag/$ARM/$s; O=$PWD/runs/tnt_diag/$TAG/$s; W=$O/ws; M=$O/model; E=$D/eval/$s; L=runs/tnt_diag/${TAG}_$s.log
  [ -f $O/metrics/tnt.json ] && { echo "$s scored"; continue; }
  mkdir -p $W/sparse/0 $O/metrics
  # The run's own full-size photos: the undistorted ones when the run solved its lens (LENS=radial).
  # Hard links where the run shares the workspace's drive; a full copy otherwise (runs moved to the data drive, 2026-11-27)
  src=$([ -d $U/lens/image ] && echo $U/lens/image || echo $U/prepared/full)
  [ -d $W/images ] || cp -al $src $W/images 2>/dev/null || { rm -rf "${W:?}/images"; cp -a $src $W/images; }
  B=$(python3 -m recon.evaluation.metrics.tnt --print-bounds --trajectory $U/poses/export/trajectory.csv --scene-dir $E --scene $s 2>/dev/null | tail -1)
  python3 - "$U" "$W" "$B" <<'EOF'
import json, sys
from pathlib import Path
U, W, B = Path(sys.argv[1]), Path(sys.argv[2]), [float(v) for v in sys.argv[3].split()]
from PIL import Image
width = Image.open(next((W / 'images').iterdir())).size[0]
lines = []
for line in (U / 'poses/sparse_txt/cameras.txt').read_text().splitlines():
    f = line.split()
    if not f or line.startswith('#'):
        continue
    k = width / int(f[2])
    lines.append(f'{f[0]} PINHOLE {round(int(f[2]) * k)} {round(int(f[3]) * k)} {float(f[4]) * k} {float(f[4]) * k} '
                 f'{float(f[5]) * k} {float(f[6]) * k}')
for d in (W / 'sparse/0', W / 'sparse'):
    (d / 'cameras.txt').write_text('\n'.join(lines) + '\n')
    for name in ('images.txt', 'points3D.txt'):
        (d / name).write_text((U / 'poses/sparse_txt' / name).read_text())
(W / 'transforms.json').write_text(json.dumps({'aabb_range': [[B[0], B[3]], [B[1], B[4]], [B[2], B[5]]]}) + '\n')
print('workspace', width, 'px, aabb', B)
EOF
  started=$(date +%s)
  if [ ! -f $M/point_cloud/iteration_30000/point_cloud.ply ]; then
    (cd third_party/PGSR && $PY train.py -s $W -m $M --quiet -r2 --ncc_scale 0.5 --data_device cuda \
      --densify_abs_grad_threshold 0.00015 --opacity_cull_threshold 0.05 --exposure_compensation) > $L 2>&1 \
      || { echo "$s PGSR train FAILED"; continue; }
  fi
  trained=$(date +%s)
  (cd third_party/PGSR && $PY scripts/render_tnt.py -m $M --data_device cuda --num_cluster 1 --use_depth_filter) >> $L 2>&1 \
    || { echo "$s PGSR mesh FAILED"; continue; }
  echo "$s PGSR train $(( trained - started )) s, mesh $(( $(date +%s) - trained )) s"
  python3 -m recon.evaluation.metrics.tnt $M/mesh/tsdf_fusion_post.ply --trajectory $U/poses/export/trajectory.csv \
    --scene-dir $E --scene $s --output $O/metrics/tnt.json >> $L 2>&1
  python3 -c "
import json; d=json.load(open('$O/metrics/tnt.json'))
print('$TAG %-10s F-score %5.2f precision %5.2f recall %5.2f'%('$s',d['fscore'],d['precision'],d['recall']))"
done
echo "$(date) pgsr done"
