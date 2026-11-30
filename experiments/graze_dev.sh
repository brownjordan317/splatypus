#!/bin/bash
# 2026-11-17: PGSR's 80-degree grazing filter is worth 0.4 F on Barn (reference cameras, barn_mesh_ablate.sh). Our TSDF already drops
# steep depth (relative step per pixel > 0.03 = about 87 degrees at f 720); --max-grazing 80 sets that step from each frame's focal
# length. Every dev scene and protocol, re-meshed from the depth of the current default (cvplanar), nothing else changed, so pairs
# differ by meshing alone. TnT: leak-free fusion, light copy (current simplify.py) of arm and baseline, Gomez uniform. DTU: official
# Chamfer through make evaluate-dtu (fine TSDF).
cd "$(dirname "$0")/.."
eval "$(sed -n '/^eval/,/^}$/p' experiments/cvseed_dev.sh | sed '/^tnt()/,$d')"
export PYTHONPATH=$PWD
U=$PWD/runs/tnt_diag/gomez_uniform
mesh_arm() {  # mesh_arm <run> <scene> <name> <depth dir> <extra tsdf args>: leak-free mesh as free_mesh, plus extra arguments
  local R=$1 s=$2 S=$O/$2_$3_freea0.5 G=$(realpath $4) A=$(realpath $1)
  [ -f $S/mesh/scene.ply ] && return 0
  mkdir -p $S/depth $S/metrics
  for e in prepared poses points lens; do [ -e $S/$e ] || ln -s $A/$e $S/$e; done
  for d in $A/depth/*; do x=$(basename $d); [ $x = consistent ] || [ -e $S/depth/$x ] || ln -s $d $S/depth/$x; done
  make --no-print-directory $(vars $S) TSDF_ARGS="--adaptive-voxel --bounds-cameras 1.1 --tiles 0 $5" OBJECT_DEPTH_INPUT=$G $S/mesh/scene.ply \
    > $L/graze_${s}_$3_mesh.log 2>&1 || { log "$s $3 mesh FAILED"; tail -3 $L/graze_${s}_$3_mesh.log; return 1; }
  rm -rf "${S:?}/work"
}
uni() {  # uni <run> <scene> <name>: light copy (current simplify.py) + Gomez uniform
  local A=$1 s=$2 S=$(realpath $O/$2_$3_freea0.5) n=$2_$3_g
  [ -f $S/mesh/scene_light2.ply ] || python3 -m recon.surface.simplify $S/mesh/scene.ply --model $A/poses/sparse_txt \
    --trajectory $A/poses/export/trajectory.csv --output $S/mesh/scene_light2.ply > /dev/null
  grep -q f-score $U/$n.log 2>/dev/null || {
    python3 experiments/trajectory_to_log.py $A/poses/export/trajectory.csv $U/${n}_traj.log
    (cd third_party/TNTUniScanEvals && python3 uniform_sampling_eval.py --dataset-dir $ROOT/eval/$s --traj-path $U/${n}_traj.log \
      --ply-path $S/mesh/scene_light2.ply --out-dir $U/$n) > $U/$n.log 2>&1; }
  log "$s $3 uniform $(grep -E '^(precision|recall|f-score)' $U/$n.log | tr '\n' ' ')"
}
for job in "runs/tnt_ref/Barn Barn ref_cvplanar" "runs/tnt_ref/Truck Truck ref_cvplanar" "runs/tnt_ref/Ignatius Ignatius ref_cvplanar" \
           "runs/tnt_ref/Caterpillar Caterpillar ref_cvplanar" "runs/tnt_test/Barn Barn cvplanar" "runs/tnt_diag/LSF/Truck Truck cvplanar_r2" \
           "runs/tnt_diag/LSF/Ignatius Ignatius cvplanar" "runs/tnt_test/Caterpillar Caterpillar cvplanar"; do
  set -- $job
  mesh_arm $1 $2 $3_graze80 $1/depth/$3 "--max-grazing 80" || continue
  uni $1 $2 $3_graze80
  uni $1 $2 $3
done
unset LENS
for s in scan24 scan37 scan63; do for proto in dtu_given dtu_dev; do
  B=runs/real/$proto/$s R=runs/real/$proto/$s/run; D=$PWD/$R/depth; G=$D/cvplanar; J=$B/cvplanar_graze80
  if ! ls $J/metrics/*_dtu.json > /dev/null 2>&1; then
    mkdir -p $J/depth; [ -e $J/poses ] || ln -s $PWD/$R/poses $J/poses
    for d in $(ls $D); do [ $d = consistent ] || [ -e $J/depth/$d ] || ln -s $D/$d $J/depth/$d; done
    make evaluate-dtu SCENE=$s RUN=$J DATA=runs/real/dtu_dataset SEQ_ROOT=runs/real/dtu_benchmark PER_FRAME_FOCAL= KEEP_INTERMEDIATE=1 TEXTURE= \
      OBJECT_DEPTH_INPUT=$G FINE_TSDF_ARGS="--voxel .003 --tiles 0 --max-grazing 80" > $L/graze_${proto}_${s}_mesh.log 2>&1 || { log "$proto $s mesh FAILED"; continue; }
    rm -rf "${J:?}/work"
  fi
  for n in cvplanar cvplanar_graze80; do f=$(ls $B/$n/metrics/*_dtu.json 2>/dev/null | head -1)
    [ -n "$f" ] && log "$proto $s $n $(python3 -c "import json;d=json.load(open('$f'));print({k:round(v,3) for k,v in d.items() if isinstance(v,float)})")"; done
done; done
log "graze_dev done"
