#!/bin/bash
# 2026-11-20 (user: "those are all ablations worth trying"): the newest peers' training ideas (docs/RELATED_WORK.md section 4),
# one at a time on top of the default pass (planar, covisible, cvseed + priors, 10,000 steps), each through our leak-free meshing
# on every development scene under both protocols, against the already scored default depth (cvplanar / ref_cvplanar, so
# baselines are not retrained). Truck twice per protocol (run-to-run noise up to 2.4 F). TnT: light copy + Gomez uniform;
# DTU: official Chamfer through make evaluate-dtu. Arms run in the order given, best expected first:
#   grow   growth until step 5000 (PGSR's share: half the run) instead of 1500
#   mip    Mip-Splatting's 3D filter on the in-plane axes (--mip-filter)
#   da3    Depth Anything 3 (our cameras, grounded) as a third candidate pull (AmbiSuR)
#   app    decoupled appearance CNN (VastGaussian / GOF / GGGS)
#   ray    AmbiSuR's ray-colour variance at its weight 1e-5
#   trunc  AmbiSuR's 2-sigma truncation (gsplat copy in ~/.venvs/me566-gsplat-trunc, its own JIT cache)
#   pca    PCAsplat's local-PCA regulariser (weight 1 -> 10)
#   growabs  growth to 5000 plus the absolute gradient (AbsGS / GOF / PGSR, 0.0008)
# One sequential job: run the whole script in one systemd-run scope.  Usage: peer_ablate.sh [arm ...]
cd "$(dirname "$0")/.."
eval "$(sed -n '/^eval/,/^}$/p' experiments/cvseed_dev.sh | sed '/^tnt()/,$d')"
eval "$(sed -n '/^free_mesh()/,/^}$/p' experiments/leakfree_mesh.sh)"
eval "$(sed -n '/^uni()/,/^}$/p' experiments/graze_dev.sh)"
export PYTHONPATH=$PWD SIMPLIFY_WORKERS=4
U=$PWD/runs/tnt_diag/gomez_uniform
BASE_GS=$HOME/.venvs/me566-pgsr/bin/python
TRUNC=$HOME/.venvs/me566-gsplat-trunc
arm_args() {  # arm_args <arm> <depth dir>
  case $1 in
    grow) echo "--densify-until 5000";;
    growabs) echo "--densify-until 5000 --abs-grad-threshold 0.0008";;
    mip) echo "--mip-filter";;
    da3) echo "--prior da3 $2/da3";;
    app) echo "--appearance cnn";;
    ray) echo "--ray-colour 1e-5";;
    trunc) echo "";;
    pca) echo "--pca-weight 1";;
    *) echo "unknown arm $1" >&2; return 1;;
  esac
}
local_depth() {  # local_depth <depth dir> <name>: on the nearly full data drive, put a new depth folder on the local drive
  case $(realpath $1) in /media/*) [ -e $1/$2 ] || { mkdir -p $PWD/runs/tnt_diag/local_depth/$(basename $(dirname $(realpath $1)))_$2
    ln -s $PWD/runs/tnt_diag/local_depth/$(basename $(dirname $(realpath $1)))_$2 $1/$2; };; esac
}
tnt() {  # tnt <run> <scene> <name> <baseline name> <arm>
  local A=$1 D=$PWD/$1/depth
  local_depth $D $3
  pass $A $D/j_seed_cv $D/$3 "$(args $D) $(arm_args $5 $D)" && log "$2 $3 trained" || { log "$2 $3 FAILED"; return 1; }
  free_mesh $A $2 $3 $D/$3 0.5 > /dev/null || return 1
  uni $A $2 $3; uni $A $2 $4
  rm -f "$O/$2_$3_freea0.5/mesh/scene.ply"            # the light copy (scene_light2.ply) is what is scored and viewed
}
for arm in ${@:-grow mip da3 app ray trunc pca growabs}; do
  if [ $arm = trunc ]; then
    GS="env PYTHONPATH=$TRUNC:$PWD TORCH_EXTENSIONS_DIR=$TRUNC/ext $BASE_GS"
    $GS -c "import gsplat, sys; from gsplat.cuda._backend import _C; assert gsplat.__file__.startswith('$TRUNC'), gsplat.__file__" \
      > $L/peer_trunc_build.log 2>&1 || { log "trunc gsplat build FAILED"; tail -3 $L/peer_trunc_build.log; continue; }
  else
    GS=$BASE_GS
  fi
  n=pa_$arm
  log "arm $arm start"
  for s in Truck Ignatius Caterpillar Barn; do tnt runs/tnt_ref/$s $s ref_$n ref_cvplanar $arm; done
  tnt runs/tnt_diag/LSF/Truck Truck $n cvplanar_r2 $arm
  tnt runs/tnt_diag/LSF/Ignatius Ignatius $n cvplanar $arm
  tnt runs/tnt_test/Caterpillar Caterpillar $n cvplanar $arm
  tnt runs/tnt_test/Barn Barn $n cvplanar $arm
  unset LENS
  for s in scan24 scan37 scan63; do for proto in dtu_given dtu_dev; do
    B=runs/real/$proto/$s Q=runs/real/dtu_benchmark/$s R=runs/real/$proto/$s/run; D=$PWD/$R/depth; G=$D/$n; J=$B/$n; g=$L/${n}_${proto}_${s}
    [ -f $G/hybrid_depth.json ] || flock /tmp/me566_gpu.lock $GS -m recon.depth.gaussian_refine $Q --model $R/poses/sparse_txt \
      --init-points $R/points/object.ply $R/points/scene.ply --init-opacity 0.3 --init-depth $D/j_seed_cv $(args $D) $(arm_args $arm $D) \
      --output-dir $G > $g.log 2>&1 || { log "$proto $s $n FAILED"; tail -2 $g.log; continue; }
    if ! ls $J/metrics/*_dtu.json > /dev/null 2>&1; then
      mkdir -p $J/depth; [ -e $J/poses ] || ln -s $PWD/$R/poses $J/poses
      for d in $(ls $D); do [ $d = consistent ] || [ -e $J/depth/$d ] || ln -s $D/$d $J/depth/$d; done
      make evaluate-dtu SCENE=$s RUN=$J DATA=runs/real/dtu_dataset SEQ_ROOT=runs/real/dtu_benchmark PER_FRAME_FOCAL= KEEP_INTERMEDIATE=1 TEXTURE= \
        OBJECT_DEPTH_INPUT=$G > ${g}_mesh.log 2>&1 || { log "$proto $s $n mesh FAILED"; continue; }
      rm -rf "${J:?}/work"
    fi
    log "$proto $s $n done"
  done; done
  tnt runs/tnt_ref/Truck Truck ref_${n}_r2 ref_cvplanar $arm
  tnt runs/tnt_diag/LSF/Truck Truck ${n}_r2 cvplanar_r2 $arm
  export LENS=radial
  { echo "peer ablation arm $arm: $(arm_args $arm DEPTH) (peer_ablate.sh), $(date). TnT Gomez uniform F (P / R); DTU chamfer / shape mm"
    for s in Truck Ignatius Caterpillar Barn; do for b in cvplanar cvplanar_r2 $n ${n}_r2 ref_cvplanar ref_$n ref_${n}_r2; do
      f=$U/${s}_${b}_g.log; [ -f $f ] && grep -q f-score $f || continue
      printf '  %-12s %-22s %s\n' $s $b "$(grep -E '^(f-score|precision|recall)' $f | awk '{printf "%s %.2f  ", $1, 100*$3}')"; done; done
    for proto in dtu_given dtu_dev; do for s in scan24 scan37 scan63; do for b in cvplanar $n; do f=$(ls runs/real/$proto/$s/$b/metrics/*_dtu.json 2>/dev/null | head -1)
      [ -n "$f" ] && python3 -c "import json;d=json.load(open('$f'));print('  %-7s %-9s %-15s chamfer %.3f shape %.3f'%('$s','$proto','$b',d['chamfer_mm'],d['shape_chamfer_mm']))"; done; done; done
  } | tee runs/tnt_diag/peer_ablate_$arm.txt
  log "arm $arm done"
done
log "peer_ablate done"
