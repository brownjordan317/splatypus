#!/bin/bash
# 2026-11-27, the "any model" target (the user: the pipeline should take any depth model and work the same). Definition
# of done: the final recipe plus every helper depth we have as extra judged candidates scores no worse than the final
# recipe, beyond noise, on every dev scene and protocol (later: a better model scores higher). This measures the gap
# on the current judge: final recipe + `--prior pi3 / moge / da3 / vggt` (grounded depths already in each run), else
# unchanged; anchored like the final recipe on Tanks and Temples, unanchored on DTU; against the final recipe's own runs
# (fssim_anc / ref_fssim_anc / sp_fused_anc; DTU fssim). One training each: ties are within each scene's measured noise
# (Truck 2.4, Ignatius 0.7, Caterpillar 2.0, Barn anchored 1.3). Earlier (2026-11-11/12, older recipe, Truck): all six
# helpers cost about 3 F. Replaces judge_agnostic.sh (MoGe alone), stopped before it started. Waits for the campaign.
cd "$(dirname "$0")/.."
while systemctl --user is-active --quiet me566-campaign; do sleep 120; done
eval "$(sed -n '/^eval/,/^}$/p' experiments/cvseed_dev.sh | sed '/^tnt()/,$d')"
eval "$(sed -n '/^free_mesh()/,/^}$/p' experiments/leakfree_mesh.sh)"
eval "$(sed -n '/^uni()/,/^}$/p' experiments/graze_dev.sh)"
eval "$(sed -n '/^local_depth()/,/^}$/p' experiments/peer_ablate.sh)"
export PYTHONPATH=$PWD LENS=radial; unset SIMPLIFY_WORKERS PER_FRAME_FOCAL
U=$PWD/runs/tnt_diag/gomez_uniform; LD=$PWD/runs/tnt_diag/local_dtu
helpers() { echo "--fused-ssim --prior pi3 $1/pi3 --prior moge $1/moge_scene --prior da3 $1/da3 --prior vggt $1/vggt"; }
arm() {  # arm <run> <scene> <name>: final pass + MoGe pull, anchor, mesh, score
  local D=$PWD/$1/depth; local n=${3}_anc; local_depth $D $3; local_depth $D $n
  pass $1 $D/j_seed_cv $D/$3 "$(args $D) $(helpers $D)" || { log "$2 $3 pass FAILED"; return 1; }
  [ -f $D/$n/hybrid_depth.json ] || flock /tmp/me566_gpu.lock $GS -m recon.depth.anchor --model $1/poses/sparse_txt \
    --trajectory $1/poses/export/trajectory.csv --depth-dir $D/$3 --evidence-dir $D/j_seed_cv --output-dir $D/$n \
    > $L/agall_anchor_$2_$3.log 2>&1 || { log "$2 $n anchor FAILED"; return 1; }
  [ -f $O/${2}_${n}_freea0.5/mesh/scene_light2.ply ] || free_mesh $1 $2 $n $D/$n 0.5 > /dev/null || return 1
  uni $1 $2 $n; rm -f "$O/${2}_${n}_freea0.5/mesh/scene.ply"; log "$2 $3 scored"
}
for e in "runs/tnt_diag/LSF/Truck Truck ag_all" "runs/tnt_ref/Truck Truck ref_ag_all" \
         "runs/tnt_diag/LSF/Ignatius Ignatius ag_all" "runs/tnt_ref/Ignatius Ignatius ref_ag_all" \
         "runs/tnt_test/Caterpillar Caterpillar ag_all" "runs/tnt_ref/Caterpillar Caterpillar ref_ag_all" \
         "runs/tnt_test/Barn Barn ag_all" "runs/tnt_ref/Barn Barn ref_ag_all"; do
  set -- $e; arm $1 $2 $3
done
unset LENS
for s in scan24 scan37 scan63; do for proto in dtu_given dtu_dev; do
  R=runs/real/$proto/$s/run Q=runs/real/dtu_benchmark/$s; D=$PWD/$R/depth; W=$LD/$proto/$s; J=$W/ag_all; g=$L/agall_${proto}_${s}
  mkdir -p $W/depth
  [ -f $W/depth/ag_all/hybrid_depth.json ] || flock /tmp/me566_gpu.lock $GS -m recon.depth.gaussian_refine $Q --model $R/poses/sparse_txt \
    --init-points $R/points/object.ply $R/points/scene.ply --init-opacity 0.3 --init-depth $D/j_seed_cv $(args $D) $(helpers $D) \
    --output-dir $W/depth/ag_all > $g.log 2>&1 || { log "$proto $s FAILED"; continue; }
  if ! ls $J/metrics/*_dtu.json > /dev/null 2>&1; then
    mkdir -p $J/depth; [ -e $J/poses ] || ln -s $PWD/$R/poses $J/poses
    for d in $(ls $D); do [ $d = consistent ] || [ -e $J/depth/$d ] || ln -s $D/$d $J/depth/$d; done
    make evaluate-dtu SCENE=$s RUN=$J DATA=runs/real/dtu_dataset SEQ_ROOT=runs/real/dtu_benchmark PER_FRAME_FOCAL= KEEP_INTERMEDIATE=1 TEXTURE= \
      OBJECT_DEPTH_INPUT=$W/depth/ag_all > ${g}_mesh.log 2>&1 || { log "$proto $s mesh FAILED"; continue; }
    rm -rf "${J:?}/work"
  fi
  log "$proto $s ag_all done"
done; done
{ echo "The any-model target: final recipe vs + every helper as judged candidates (judge_all_final.sh), $(date). Gomez uniform; DTU chamfer / shape mm"
  r() { grep -E '^(f-score|precision|recall)' $U/$1_g.log 2>/dev/null | awk '{printf "%s %.2f ", substr($1,1,1), 100*$3}'; }
  for p in "Truck fssim_anc ag_all_anc" "Truck sp_fused_anc ref_ag_all_anc" "Ignatius fssim_anc ag_all_anc" "Ignatius ref_fssim_anc ref_ag_all_anc" \
           "Caterpillar fssim_anc ag_all_anc" "Caterpillar ref_fssim_anc ref_ag_all_anc" "Barn fssim_anc ag_all_anc" "Barn ref_fssim_anc ref_ag_all_anc"; do
    set -- $p; printf '  %-12s %-16s %s | %-16s %s\n' $1 $2 "$(r ${1}_$2)" $3 "$(r ${1}_$3)"; done
  for proto in dtu_given dtu_dev; do for s in scan24 scan37 scan63; do for f in $LD/$proto/$s/fssim $LD/$proto/$s/ag_all; do
    j=$(ls $f/metrics/*_dtu.json 2>/dev/null | head -1)
    [ -n "$j" ] && python3 -c "import json;d=json.load(open('$j'));print('  %-7s %-9s %-8s chamfer %.3f shape %.3f'%('$s','$proto','$(basename $f)',d['chamfer_mm'],d['shape_chamfer_mm']))"; done; done; done
} | tee runs/tnt_diag/speed/judge_all_final.txt
