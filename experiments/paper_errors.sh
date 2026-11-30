#!/bin/bash
# 2026-11-27, for the paper: by eye PGSR's meshes look more complete and smoother than ours (paper_renders.sh), yet ours
# score higher; shaded renders cannot show surface in the wrong place. Rescore ours and PGSR (our cameras; the meshes and
# trajectories of Table III) with Gomez et al.'s scorer saving its aligned point clouds, check the scores match the
# table, and render precision (where each surface is off the laser scan) and recall (what each misses) from one benchmark
# camera (paper/scripts/error_render.py). Waits for the other paper jobs so no two jobs overlap.
cd "$(dirname "$0")/.."
while systemctl --user is-active --quiet me566-paper-progress || systemctl --user is-active --quiet me566-paper-rc \
   || systemctl --user is-active --quiet me566-paper-gs; do sleep 60; done
ROOT=${TNT_ROOT:-/media/megrad/Data_Storage1/datasets/tanks_and_temples}; U=$PWD/runs/tnt_diag/gomez_uniform; P=$PWD/runs/tnt_diag
OUT=$PWD/paper/figures/errors; mkdir -p $OUT
ev() {  # ev <scene> <name> <mesh> <trajectory log>: rescore with point clouds into $U/<name>_pc
  if [ ! -f $U/$2_pc/$1.precision.ply ]; then
    (cd third_party/TNTUniScanEvals && python3 uniform_sampling_eval.py --dataset-dir $ROOT/eval/$1 --traj-path $4 \
      --ply-path $3 --out-dir $U/$2_pc --save_point_clouds) > $U/$2_pc.log 2>&1 || echo "$2 rescore FAILED"
  fi
  echo "$2 $(grep -E '^(precision|recall|f-score)' $U/$2_pc.log | awk '{printf "%s %.2f ", substr($1,1,1), 100*$3}')"
}
ev Caterpillar Caterpillar_ours_err $P/fix/Caterpillar_fssim_anc_freea0.5/mesh/scene_light2.ply $U/Caterpillar_fssim_anc_g_traj.log
ev Caterpillar Caterpillar_pgsr_err $P/PGSR_TEST/Caterpillar/model/mesh/tsdf_fusion_post.ply $U/Caterpillar_PGSR_traj.log
ev Meetingroom Meetingroom_ours_err $PWD/runs/tnt_final/Meetingroom/mesh/scene_light2.ply $U/Meetingroom_final_g_traj.log
ev Meetingroom Meetingroom_pgsr_err $P/PGSR_CAMP/Meetingroom/model/mesh/tsdf_fusion_post.ply $U/Meetingroom_PGSR_CAMP_traj.log
ev Truck Truck_ours_err $P/fix/Truck_fssim_anc_freea0.5/mesh/scene_light2.ply $U/Truck_fssim_anc_g_traj.log
ev Truck Truck_pgsr_err $P/PGSR_LSF/Truck/model/mesh/tsdf_fusion_post.ply $U/Truck_PGSR_traj.log
ev Barn Barn_ours_err $P/fix/Barn_fssim_anc_freea0.5/mesh/scene_light2.ply $U/Barn_fssim_anc_g_traj.log
ev Barn Barn_pgsr_err $P/PGSR_TEST/Barn/model/mesh/tsdf_fusion_post.ply $U/Barn_PGSR_traj.log
for e in "Caterpillar 50" "Meetingroom 60" "Truck 30" "Barn 60"; do
  set -- $e
  python3 paper/scripts/error_render.py $ROOT/eval/$1 $1 $2 $OUT/$1 ours=$U/$1_ours_err_pc pgsr=$U/$1_pgsr_err_pc
done
echo paper_errors done
