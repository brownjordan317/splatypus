#!/bin/bash
# 2026-11-25: the final recipe (fused SSIM + evidence anchor on whole-scene captures, the user's option a) on every Tanks and
# Temples dev run, for the eye test and the dev table. The fssim depth is the final pass; Barn's anchored copies exist already.
# Anchor (no retraining), leak-free meshing, Gomez uniform. DTU keeps the unanchored fssim meshes (masked objects).
cd "$(dirname "$0")/.."
while systemctl --user is-active --quiet me566-pgsr-barn || systemctl --user is-active --quiet me566-e2e-resume; do sleep 60; done
eval "$(sed -n '/^eval/,/^}$/p' experiments/cvseed_dev.sh | sed '/^tnt()/,$d')"
eval "$(sed -n '/^free_mesh()/,/^}$/p' experiments/leakfree_mesh.sh)"
eval "$(sed -n '/^uni()/,/^}$/p' experiments/graze_dev.sh)"
eval "$(sed -n '/^local_depth()/,/^}$/p' experiments/peer_ablate.sh)"
export PYTHONPATH=$PWD; unset SIMPLIFY_WORKERS
U=$PWD/runs/tnt_diag/gomez_uniform
for e in "runs/tnt_ref/Truck Truck sp_fused" "runs/tnt_diag/LSF/Truck Truck fssim" "runs/tnt_ref/Ignatius Ignatius ref_fssim" \
         "runs/tnt_diag/LSF/Ignatius Ignatius fssim" "runs/tnt_ref/Caterpillar Caterpillar ref_fssim" "runs/tnt_test/Caterpillar Caterpillar fssim"; do
  set -- $e; D=$PWD/$1/depth; local_depth $D ${3}_anc
  [ -f $D/${3}_anc/hybrid_depth.json ] || flock /tmp/me566_gpu.lock python3 -m recon.depth.anchor --model $1/poses/sparse_txt \
    --trajectory $1/poses/export/trajectory.csv --depth-dir $D/$3 --evidence-dir $D/j_seed_cv --output-dir $D/${3}_anc > $L/final_dev_anchor_$2_$3.log 2>&1
  [ -f $O/${2}_${3}_anc_freea0.5/mesh/scene_light2.ply ] || free_mesh $1 $2 ${3}_anc $D/${3}_anc 0.5 > /dev/null
  uni $1 $2 ${3}_anc
done
{ echo "Final recipe on the Tanks and Temples dev runs (final_dev.sh), $(date). Gomez uniform, fused SSIM depth -> + evidence anchor"
  r() { grep -E '^(f-score|precision|recall)' $U/$1_g.log 2>/dev/null | awk '{printf "%s %.2f ", substr($1,1,1), 100*$3}'; }
  for p in "Truck sp_fused" "Truck fssim" "Ignatius ref_fssim" "Ignatius fssim" "Caterpillar ref_fssim" "Caterpillar fssim" "Barn ref_fssim" "Barn fssim"; do
    set -- $p; printf '  %-12s %-10s %s | anchored %s\n' $1 $2 "$(r ${1}_$2)" "$(r ${1}_${2}_anc)"; done
} | tee runs/tnt_diag/speed/final_dev.txt
