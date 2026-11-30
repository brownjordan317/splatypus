#!/bin/bash
cd "$(dirname "$0")/.."   # run from the repository root wherever it is called from
# 2026-11-16 (user approved running it): Gomez et al.'s uniform-sampling Tanks and Temples evaluation (third_party/TNTUniScanEvals,
# commit 141d571, arXiv 2604.07337; unmodified, run as published) on the meshes of surface_eval.sh, after it (memory). Our cameras as a .log.
while systemctl --user is-active -q me566-surfeval; do sleep 60; done
ROOT=${TNT_ROOT:-/media/megrad/Data_Storage1/datasets/tanks_and_temples}; O=runs/tnt_diag/fix; R=$PWD/runs/tnt_diag/gomez_uniform; mkdir -p $R
export PYTHONPATH=$PWD
ev() {  # ev <label> <mesh> <run> <scene>
  local mesh=$(realpath $2)
  grep -q "f-score" $R/$1.log 2>/dev/null || {
    python3 experiments/trajectory_to_log.py $3/poses/export/trajectory.csv $R/$1_traj.log
    (cd third_party/TNTUniScanEvals && python3 uniform_sampling_eval.py --dataset-dir $ROOT/eval/$4 --traj-path $R/$1_traj.log \
      --ply-path $mesh --out-dir $R/$1) > $R/$1.log 2>&1; }
  echo "$1 $(grep -E '^(precision|recall|f-score)' $R/$1.log | tr '\n' ' ')"
}
T=runs/tnt_diag/LSF/Truck; I=runs/tnt_diag/LSF/Ignatius; C=runs/tnt_test/Caterpillar; B=runs/tnt_test/Barn
ev Truck_full $O/Truck_cvplanar_r2_freea0.5/mesh/scene.ply $T Truck
ev Truck_light $O/Truck_cvplanar_r2_fix/mesh/scene_light.ply $T Truck
ev Truck_PGSR runs/tnt_diag/PGSR_LSF/Truck/model/mesh/tsdf_fusion_post.ply $T Truck
ev Ignatius_full $O/Ignatius_cvplanar_freea0.5/mesh/scene.ply $I Ignatius
ev Ignatius_light $O/Ignatius_cvplanar_fix/mesh/scene_light.ply $I Ignatius
ev Caterpillar_full $O/Caterpillar_cvplanar_freea0.5/mesh/scene.ply $C Caterpillar
ev Caterpillar_PGSR runs/tnt_diag/PGSR_TEST/Caterpillar/model/mesh/tsdf_fusion_post.ply $C Caterpillar
ev Barn_PGSR runs/tnt_diag/PGSR_TEST/Barn/model/mesh/tsdf_fusion_post.ply $B Barn
ev Barn_light $O/Barn_cvplanar_fix/mesh/scene_light.ply $B Barn
