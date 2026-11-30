#!/bin/bash
cd "$(dirname "$0")/.."   # run from the repository root wherever it is called from
# 2026-11-15: covisible neighbours fixed the Gaussian pass (covis_dev.txt). The plane search it starts from and pulls toward
# (j_seed, recon.depth.multiview.propagate) still picks its source views by angle alone (Barn: right on 6.8% of flat surface).
# Here the plane search is rebuilt with --neighbour-select covisible (j_seed_cv, same seeds), then the adopted pass (jphotolong +
# covisible) starts from and pulls toward it: cvseed. Every development scene, both protocols; Truck and Barn twice (noise
# 2.4 / about 7 F). Compare with covis (same pass, old plane search).
eval "$(sed '/^for s in/,$d' experiments/judge_ref.sh)"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
log() { echo "$(date '+%H:%M:%S') $*"; }
args() { echo "$FINAL --prior search $1/j_seed_cv --prior fused $1/consensus --prior-segments $1/sobj --iterations 10000 --neighbour-select covisible"; }
seed() {  # seed <run> <sequence> <images> <depth dir> <log>
  local seeds="$4/consensus"; [ -f $4/pi3/candidate.json ] && seeds="$4/pi3 $4/consensus"
  [ -f $4/j_seed_cv/candidate.json ] || flock /tmp/me566_gpu.lock $GS -m recon.depth.multiview.propagate $2 --model $1/poses/sparse_txt --images $3 \
    --step 3 --tolerance .005 --carry-iterations 0 --neighbour-select covisible --seeds $seeds --output-dir $4/j_seed_cv > $5 2>&1
}
tnt() {  # tnt <run> <scene> <name>
  local A=$1 D=$PWD/$1/depth
  seed $A $A/lens $A/lens/image $D $L/cvseed_$(basename $(dirname $A))_$2_seed.log || { log "$2 seed FAILED"; return 1; }
  pass $A $D/j_seed_cv $D/$3 "$(args $D)" || { log "$2 $3 FAILED"; return 1; }
  log "$2 $3 trained"; mesh $A $2 $3 $D/$3
}
tnt runs/tnt_test/Barn Barn cvseed
tnt runs/tnt_test/Caterpillar Caterpillar cvseed
tnt runs/tnt_diag/LSF/Truck Truck cvseed
tnt runs/tnt_diag/LSF/Ignatius Ignatius cvseed
for s in Barn Caterpillar Truck Ignatius; do tnt runs/tnt_ref/$s $s ref_cvseed; done
tnt runs/tnt_test/Barn Barn cvseed_r2
tnt runs/tnt_diag/LSF/Truck Truck cvseed_r2
unset LENS   # DTU has no lens/ sequence
for s in scan24 scan37 scan63; do for proto in dtu_given dtu_dev; do
  B=runs/real/$proto/$s Q=runs/real/dtu_benchmark/$s R=runs/real/$proto/$s/run; D=$PWD/$R/depth; G=$D/cvseed; J=$B/cvseed; g=$L/cvseed_${proto}_${s}
  seed $R $Q $PWD/runs/real/dtu_dataset/$s/image $D ${g}_seed.log || { log "$proto $s seed FAILED"; continue; }
  [ -f $G/hybrid_depth.json ] || flock /tmp/me566_gpu.lock $GS -m recon.depth.gaussian_refine $Q --model $R/poses/sparse_txt \
    --init-points $R/points/object.ply $R/points/scene.ply --init-opacity 0.3 --init-depth $D/j_seed_cv $(args $D) --output-dir $G > $g.log 2>&1 \
    || { log "$proto $s FAILED"; tail -2 $g.log; continue; }
  if ! ls $J/metrics/*_dtu.json > /dev/null 2>&1; then
    mkdir -p $J/depth; [ -e $J/poses ] || ln -s $PWD/$R/poses $J/poses
    for d in $(ls $D); do [ $d = consistent ] || [ -e $J/depth/$d ] || ln -s $D/$d $J/depth/$d; done
    make evaluate-dtu SCENE=$s RUN=$J DATA=runs/real/dtu_dataset SEQ_ROOT=runs/real/dtu_benchmark PER_FRAME_FOCAL= KEEP_INTERMEDIATE=1 TEXTURE= \
      OBJECT_DEPTH_INPUT=$G > ${g}_mesh.log 2>&1 || { log "$proto $s mesh FAILED"; continue; }
    rm -rf "${J:?}/work"
  fi
  log "$proto $s cvseed done"
done; done
{ echo "Covisible plane search under the covisible pass (cvseed_dev.sh), $(date). F (precision / recall); DTU chamfer / shape mm"
  for s in Truck Ignatius Barn Caterpillar; do for n in jphotolong covis covis_r2 ob_covis cvseed cvseed_r2 ref_jphotolong ref_covis ref_cvseed; do f=$O/${s}_$n/metrics/tnt.json
    [ -f $f ] && python3 -c "import json;d=json.load(open('$f'));print('  %-12s %-14s F %6.2f (%5.2f / %5.2f)'%('$s','$n',d['fscore'],d['precision'],d['recall']))"; done; done
  for proto in dtu_given dtu_dev; do for s in scan24 scan37 scan63; do for n in jphotolong covis cvseed fit_prior3; do f=$(ls runs/real/$proto/$s/$n/metrics/*_dtu.json 2>/dev/null | head -1)
    [ -n "$f" ] && python3 -c "import json;d=json.load(open('$f'));print('  %-7s %-9s %-11s chamfer %.3f shape %.3f'%('$s','$proto','$n',d['chamfer_mm'],d['shape_chamfer_mm']))"; done; done; done
} | tee runs/tnt_diag/cvseed_dev.txt
