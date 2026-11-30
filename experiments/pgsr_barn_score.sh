#!/bin/bash
# 2026-11-25: Gomez uniform scores of the PGSR Barn repeats (pgsr_barn_repeat.sh's own scoring lacked PYTHONPATH). Runs last
# in the queue, after final_dev.sh, so nothing overlaps.
cd "$(dirname "$0")/.."
while systemctl --user is-active --quiet me566-pgsr-barn || systemctl --user is-active --quiet me566-e2e-resume \
   || systemctl --user is-active --quiet me566-final-dev; do sleep 60; done
export PYTHONPATH=$PWD
ROOT=${TNT_ROOT:-/media/megrad/Data_Storage1/datasets/tanks_and_temples}; U=$PWD/runs/tnt_diag/gomez_uniform
for spec in "REF runs/tnt_ref/Barn ref_PGSR" "TEST runs/tnt_test/Barn PGSR"; do
  set -- $spec; arm=$1 run=$2 label=$3
  for k in 2 3; do
    M=$PWD/runs/tnt_diag/PGSR_${arm}_r$k/Barn/model; n=Barn_${label}_r$k
    [ -f $M/mesh/tsdf_fusion_post.ply ] || { echo "$n no mesh"; continue; }
    grep -q f-score $U/$n.log 2>/dev/null && continue
    python3 experiments/trajectory_to_log.py $run/poses/export/trajectory.csv $U/${n}_traj.log
    (cd third_party/TNTUniScanEvals && python3 uniform_sampling_eval.py --dataset-dir $ROOT/eval/Barn --traj-path $U/${n}_traj.log \
      --ply-path $M/mesh/tsdf_fusion_post.ply --out-dir $U/$n) > $U/$n.log 2>&1
  done
done
{ echo "PGSR on Barn, three trainings per protocol (pgsr_barn_repeat.sh, pgsr_barn_score.sh), $(date). Gomez uniform"
  for n in Barn_ref_PGSR Barn_ref_PGSR_r2 Barn_ref_PGSR_r3 Barn_PGSR Barn_PGSR_r2 Barn_PGSR_r3; do
    printf '  %-20s %s\n' $n "$(grep -E '^(precision|recall|f-score)' $U/$n.log 2>/dev/null | awk '{printf "%s %.2f ", substr($1,1,1), 100*$3}')"; done
} | tee runs/tnt_diag/speed/pgsr_barn_repeat.txt
