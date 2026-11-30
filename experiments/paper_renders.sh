#!/bin/bash
# 2026-11-27, for the paper (the user: "so many more images and numbers to make into ... comparisons"): ours against PGSR's
# code run here, the same photos and our estimated cameras, rendered from real photo viewpoints (tnt_eye.py, magenta = no
# surface). Ours = the scored light copies of the final recipe (anchored, as Table III); PGSR = its own TSDF mesh. Waits
# for the test campaign so no two jobs overlap; run under systemd-run.
cd "$(dirname "$0")/.."
while systemctl --user is-active --quiet me566-campaign; do sleep 120; done
export PYTHONPATH=$PWD
E=runs/tnt_diag/eye; F=runs/tnt_diag/fix; P=runs/tnt_diag
eye() {  # eye RUN NAME FRAMES ZOOM OURS PGSR
  MISS=150,60,200 ZOOM=$4 python3 experiments/tnt_eye.py $1 $E/paper_vs_pgsr_$2.png $3 ours=$5 PGSR=$6 2>&1 | tail -1
}
eye runs/tnt_diag/LSF/Truck truck 30,210 .5,.5 $F/Truck_fssim_anc_freea0.5/mesh/scene_light2.ply $P/PGSR_LSF/Truck/model/mesh/tsdf_fusion_post.ply
eye runs/tnt_diag/LSF/Ignatius ignatius 40,130 .5,.4 $F/Ignatius_fssim_anc_freea0.5/mesh/scene_light2.ply $P/PGSR_LSF/Ignatius/model/mesh/tsdf_fusion_post.ply
eye runs/tnt_test/Caterpillar caterpillar 50,190 .5,.5 $F/Caterpillar_fssim_anc_freea0.5/mesh/scene_light2.ply $P/PGSR_TEST/Caterpillar/model/mesh/tsdf_fusion_post.ply
eye runs/tnt_test/Barn barn 60,200 .5,.5 $F/Barn_fssim_anc_freea0.5/mesh/scene_light2.ply $P/PGSR_TEST/Barn/model/mesh/tsdf_fusion_post.ply
eye runs/tnt_final/Meetingroom meetingroom 60,185 .5,.5 runs/tnt_final/Meetingroom/mesh/scene_light2.ply $P/PGSR_CAMP/Meetingroom/model/mesh/tsdf_fusion_post.ply
echo paper_renders done
