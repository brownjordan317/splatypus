#!/bin/bash
# 2026-11-25: PGSR's run-to-run spread on Barn (user: yes). PGSR was trained once per protocol (reference cameras 66.03,
# our cameras 53.26, Gomez uniform), while our anchored recipe spreads ~1.3 F over six draws (median 60.19). Two more
# trainings per protocol with PGSR's own T&T recipe, unchanged (as pgsr_tnt.sh: same workspace - photos, cameras, SfM
# points, aabb - hard-linked from the first run), each meshed by its render_tnt.py and scored with Gomez uniform. Report-only
# baseline. Waits for the end-to-end timing run (one job at a time).
cd "$(dirname "$0")/.."
while systemctl --user is-active --quiet me566-e2e; do sleep 60; done
export PYTHONUNBUFFERED=1
ROOT=${TNT_ROOT:-/media/megrad/Data_Storage1/datasets/tanks_and_temples}; PY=$HOME/.venvs/me566-2dgs/bin/python; U=$PWD/runs/tnt_diag/gomez_uniform
for spec in "REF runs/tnt_ref/Barn ref_PGSR" "TEST runs/tnt_test/Barn PGSR"; do
  set -- $spec; arm=$1 run=$2 label=$3
  for k in 2 3; do
    S=$PWD/runs/tnt_diag/PGSR_$arm/Barn; O=$PWD/runs/tnt_diag/PGSR_${arm}_r$k/Barn; M=$O/model; L=runs/tnt_diag/PGSR_${arm}_r${k}_Barn.log; n=Barn_${label}_r$k
    mkdir -p $O; [ -d $O/ws ] || cp -al $S/ws $O/ws
    started=$(date +%s)
    [ -f $M/point_cloud/iteration_30000/point_cloud.ply ] || (cd third_party/PGSR && flock /tmp/me566_gpu.lock $PY train.py -s $O/ws -m $M --quiet -r2 \
      --ncc_scale 0.5 --data_device cuda --densify_abs_grad_threshold 0.00015 --opacity_cull_threshold 0.05 --exposure_compensation) > $L 2>&1 \
      || { echo "$n train FAILED"; continue; }
    trained=$(date +%s)
    [ -f $M/mesh/tsdf_fusion_post.ply ] || (cd third_party/PGSR && flock /tmp/me566_gpu.lock $PY scripts/render_tnt.py -m $M --data_device cuda \
      --num_cluster 1 --use_depth_filter) >> $L 2>&1 || { echo "$n mesh FAILED"; continue; }
    echo "$n train $(( trained - started )) s, mesh $(( $(date +%s) - trained )) s"
    grep -q f-score $U/$n.log 2>/dev/null || {
      python3 experiments/trajectory_to_log.py $run/poses/export/trajectory.csv $U/${n}_traj.log
      (cd third_party/TNTUniScanEvals && python3 uniform_sampling_eval.py --dataset-dir $ROOT/eval/Barn --traj-path $U/${n}_traj.log \
        --ply-path $M/mesh/tsdf_fusion_post.ply --out-dir $U/$n) > $U/$n.log 2>&1; }
  done
done
{ echo "PGSR on Barn, three trainings per protocol (pgsr_barn_repeat.sh), $(date). Gomez uniform"
  for n in Barn_ref_PGSR Barn_ref_PGSR_r2 Barn_ref_PGSR_r3 Barn_PGSR Barn_PGSR_r2 Barn_PGSR_r3; do
    printf '  %-20s %s\n' $n "$(grep -E '^(precision|recall|f-score)' $U/$n.log 2>/dev/null | awk '{printf "%s %.2f ", substr($1,1,1), 100*$3}')"; done
} | tee runs/tnt_diag/speed/pgsr_barn_repeat.txt
