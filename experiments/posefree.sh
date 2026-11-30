#!/bin/bash
# Pose-free baseline (paper, "a pose-free baseline"): VGGT-1B alone predicts every camera and depth map in one forward
# pass (vggt_posefree.py), meshed with this pipeline's own consistency check, TSDF and cleanup as every run is, then scored
# like ours: Tanks and Temples with Gomez et al.'s uniform sampling (placed in our estimated run's frame by one similarity
# of camera centres, then the scorer's own alignment) and DTU Chamfer (uniform and grid sampling). Extracted 2026-11-30 from
# the queue script that ran it (fix_queue.sh, 2026-11-28); the commands are unchanged. Needs the estimated-camera runs it
# names (their prepared photos and lens) to exist.
cd "$(dirname "$0")/.."
log() { echo "$(date '+%H:%M:%S') $*"; }
export PYTHONPATH=$PWD HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ROOT=${TNT_ROOT:-/media/megrad/Data_Storage1/datasets/tanks_and_temples}; P=runs/tnt_diag/posefree; U=$PWD/runs/tnt_diag/gomez_uniform; mkdir -p $P
mesh() {  # mesh <out run> <sequence>: the pipeline's meshing commands (as make runs them), on VGGT's depth and cameras
  local T=$1 Q=$2
  [ -f $T/mesh/scene.ply ] && return
  flock /tmp/me566_gpu.lock python3 -m recon.depth.consistency --model $T/poses/sparse_txt --trajectory $T/poses/export/trajectory.csv \
    --depth-dir $T/depth/vggt_posefree --output-dir $T/depth/consistent --tolerance .01 &&
  flock /tmp/me566_gpu.lock python3 -m recon.surface.tsdf $Q --model $T/poses/sparse_txt --trajectory $T/poses/export/trajectory.csv \
    --depth-dir $T/depth/consistent --output $T/work/scene.ply --adaptive-voxel --bounds-cameras 1.1 --tiles 0 &&
  python3 -m recon.surface.clean $T/work/scene.ply $T/mesh/scene.ply --smooth-iterations 0 --min-component-triangles 100 --min-support .05 \
    --support-fraction .05 --depth-dir $T/depth/consistent --model $T/poses/sparse_txt --trajectory $T/poses/export/trajectory.csv \
    --hole-size .08 --hole-method vtk && rm -rf "${T:?}/work"
}
for e in "Truck runs/tnt_diag/LSF/Truck" "Ignatius runs/tnt_diag/LSF/Ignatius" "Caterpillar runs/tnt_test/Caterpillar" "Barn runs/tnt_test/Barn" \
         "Meetingroom runs/tnt_final/Meetingroom" "Courthouse runs/tnt_final/Courthouse"; do
  set -- $e; s=$1 R=$2 T=$P/$1 n=${1}_vggt_posefree_g
  [ -f $T/posefree.json ] || flock /tmp/me566_gpu.lock python3 experiments/vggt_posefree.py $R/lens $R $T > $P/$s.log 2>&1 || { log "$s vggt FAILED"; tail -3 $P/$s.log; continue; }
  mesh $T $R/lens >> $P/$s.log 2>&1 || { log "$s mesh FAILED"; tail -3 $P/$s.log; continue; }
  [ -f $T/mesh/scene_light2.ply ] || python3 -m recon.surface.simplify $T/mesh/scene.ply --model $T/poses/sparse_txt \
    --trajectory $T/poses/export/trajectory.csv --output $T/mesh/scene_light2.ply > /dev/null
  M=$PWD/$T/mesh/scene_light2.ply     # absolute before the subshell's cd (2026-11-30: a path after the cd pointed inside third_party)
  grep -q f-score $U/$n.log 2>/dev/null || {
    python3 experiments/trajectory_to_log.py $R/poses/export/trajectory.csv $U/${n}_traj.log
    (cd third_party/TNTUniScanEvals && python3 uniform_sampling_eval.py --dataset-dir $ROOT/eval/$s --traj-path $U/${n}_traj.log \
      --ply-path $M --out-dir $U/$n) > $U/$n.log 2>&1; }
  log "$s vggt_posefree $(python3 -c "import json;d=json.load(open('$T/posefree.json'));print(d['photos'],'of',d['of'],'photos')") $(grep -E '^(precision|recall|f-score)' $U/$n.log | tr '\n' ' ')"
done
for s in scan24 scan37 scan63 scan40 scan55 scan65 scan69 scan83 scan97 scan105 scan106 scan110 scan114 scan118 scan122; do
  R=runs/real/dtu_dev/$s/run Q=runs/real/dtu_benchmark/$s T=$P/$s D=runs/real/dtu_dataset
  [ -f $T/posefree.json ] || flock /tmp/me566_gpu.lock python3 experiments/vggt_posefree.py $Q $R $T > $P/$s.log 2>&1 || { log "$s vggt FAILED"; tail -3 $P/$s.log; continue; }
  mesh $T $Q >> $P/$s.log 2>&1 || { log "$s mesh FAILED"; tail -3 $P/$s.log; continue; }
  for g in uniform grid; do x=; [ $g = grid ] && x=_grid
    [ -s $T/metrics/scene_dtu$x.json ] || python3 -m recon.evaluation.metrics.dtu $T/mesh/scene.ply --reference $D/$s/reference \
      --trajectory $T/poses/export/trajectory.csv --pose-dir $D/$s/pose --output $T/metrics/scene_dtu$x.json --sampling $g > /dev/null 2>&1 || log "$s dtu $g FAILED"
  done
  log "$s vggt_posefree chamfer $(python3 -c "import json;print(*('%.3f'%json.load(open('$T/metrics/scene_dtu%s.json'%x))['chamfer_mm'] for x in ('','_grid')))" 2>/dev/null)"
done
log "posefree done"
systemctl --user reset-failed me566-campaign 2>/dev/null
