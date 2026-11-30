#!/bin/bash
# 2026-11-11: the whole-scene judge under both protocols (the user: "lets do a ref cam run"). Truck and Ignatius.
#   reference: the dataset's <scene>_COLMAP_SfM.log poses with our lens (as tnt_final.sh), every candidate rebuilt on those cameras
#              (base reconstruction with MoGe and DA3, whole-scene check, π³X in three orders, plane search, the expected-export
#              pass, SeeGroup, SAM 3 outlines), then the judge pass; runs/tnt_ref/<scene>, meshes runs/tnt_diag/fix/<scene>_ref_jbest.
#   estimated: the same final recipe on our own cameras (runs/tnt_diag/LSF), meshes runs/tnt_diag/fix/<scene>_jbest.
# Final recipe: expected export, every candidate a gated pull (weight 1), SAM 3 outlines, per-point trust every 500 steps with
# the enclosed membrane, no trust fade. Resumes: finished steps are skipped.
cd "$(dirname "$0")/.."
export PATH=$(echo $PATH | tr ':' '\n' | grep -v me566-vggtdiff | paste -sd:) VIRTUAL_ENV=${VIRTUAL_ENV:-} NO_PROGRESS=1 HF_HUB_OFFLINE=1 LENS=radial PER_FRAME_FOCAL= PYTHONPATH=$PWD
GS=$HOME/.venvs/me566-pgsr/bin/python; ROOT=${TNT_ROOT:-/media/megrad/Data_Storage1/datasets/tanks_and_temples}; O=runs/tnt_diag/fix; L=runs/tnt_diag/recipe_logs
LIB=$HOME/.local/colmap-3.9.1/usr/lib/x86_64-linux-gnu; C=$HOME/.local/colmap-3.9.1/usr/bin/colmap
vars() { echo "SCENE=prepared SEQ_ROOT=$1 RUN=$1 DATA=$1 MASKS=$1/prepared/masks NORMALIZE_DEPTH=6.5 OBJECT_TSDF=scene KEEP_INTERMEDIATE=1 TEXTURE="; }
FINAL="--export expected --prior-weight 1 --point-trust 500 --trust-fade 0"

pass() {  # pass <run> <seed> <output> <extra args>
  local R=$1
  [ -f $3/hybrid_depth.json ] || flock /tmp/me566_gpu.lock $GS -m recon.depth.gaussian_refine $R/lens --model $R/poses/sparse_txt --init-points $R/points/object.ply $R/points/scene.ply \
    --init-depth $2 --init-opacity 0.3 --output-dir $3 $4 > $L/ref_$(basename $R)_$(basename $(dirname $R))_pass_$(basename $3).log 2>&1 \
    || { echo "$R $(basename $3) pass FAILED"; tail -2 $L/ref_$(basename $R)_$(basename $(dirname $R))_pass_$(basename $3).log; return 1; }
}
gpu_wait() {  # gpu_wait <MiB>: wait up to 30 min for that much free GPU memory
  local k
  for k in $(seq 60); do [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -ge $1 ] && return 0; sleep 30; done
  echo "GPU memory still short after 30 min; trying anyway"
}
mesh() {  # mesh <run> <scene> <name> <depth dir>: scene mesh at tau/2 in the crop volume, scored with that run's cameras
  local R=$1 s=$2 S=$O/$2_$3 G=$(realpath $4) A=$(realpath $1) E=$ROOT/eval/$2
  if [ ! -f $S/mesh/scene.ply ]; then
    local B=$(python3 -m recon.evaluation.metrics.tnt --print-bounds --trajectory $R/poses/export/trajectory.csv --scene-dir $E --scene $s 2>/dev/null | tail -1)
    local v=$(python3 -m recon.evaluation.metrics.tnt --print-scale --trajectory $R/poses/export/trajectory.csv --scene-dir $E --scene $s 2>/dev/null | tail -1 | awk '{printf "%.5f", ($2 / 2) / $1}')
    [ -n "$B" ] && [ -n "$v" ] || { echo "$s $3 bounds failed"; return 1; }
    mkdir -p $S/depth $S/metrics
    for e in prepared poses points lens; do [ -e $S/$e ] || ln -s $A/$e $S/$e; done
    for d in $A/depth/*; do n=$(basename $d); [ $n = consistent ] || [ -e $S/depth/$n ] || ln -s $d $S/depth/$n; done
    # the tiled TSDF needs about 19 GB of free GPU memory (2026-11-12: two meshes failed with 16 GB free while something else
    # held the GPU): wait for it (up to 30 min) and retry once
    local try
    for try in 1 2; do
      gpu_wait 19000
      # MESH_MAKE (extra make variables) and TSDF_EXTRA (extra TSDF arguments) vary the meshing for sweeps (2026-11-12)
      make --no-print-directory $(vars $S) $MESH_MAKE TSDF_ARGS="--voxel $v --bounds $B --tiles ${TILES:-0} $TSDF_EXTRA" OBJECT_DEPTH_INPUT=$G $S/mesh/scene.ply > $L/ref_${s}_$3_mesh.log 2>&1 && break
      grep -q "free GPU memory" $L/ref_${s}_$3_mesh.log && [ $try = 1 ] && { echo "$s $3 mesh: GPU memory short, waiting to retry"; rm -rf "${S:?}/work"; continue; }
      echo "$s $3 mesh FAILED"; tail -3 $L/ref_${s}_$3_mesh.log; return 1
    done
    [ -n "$KEEP_WORK" ] || rm -rf "${S:?}/work"     # KEEP_WORK=1 keeps the raw fused mesh (work/scene.ply) for comparison
  fi
  # scoring is CPU-only (about 2 min on Truck, mostly the official ICP passes): with SCORE_BG=1 it runs in the background
  # while the next pass trains on the GPU (2026-11-12); a script using it must `wait` before reading the scores
  if [ -n "$SCORE_BG" ]; then ( score $R $s $3 $S $E ) & else score $R $s $3 $S $E; fi
}
score() {  # score <run> <scene> <name> <side run> <eval dir>
  local R=$1 s=$2 S=$4 E=$5
  [ -f $S/metrics/tnt.json ] || python3 -m recon.evaluation.metrics.tnt $S/mesh/scene.ply --trajectory $R/poses/export/trajectory.csv --scene-dir $E --scene $s \
    --output $S/metrics/tnt.json >> $L/ref_${s}_$3_mesh.log 2>&1 || { echo "$s $3 score FAILED"; tail -3 $L/ref_${s}_$3_mesh.log; return 1; }
  python3 -c "import json;d=json.load(open('$S/metrics/tnt.json'));print('%-9s %-14s F %5.2f precision %5.2f recall %5.2f'%('$s','$3',d['fscore'],d['precision'],d['recall']))"
}
candidates() {  # every judge input on one run's cameras
  local R=$1 s=$2 D=$PWD/$1/depth g=$L/jb_$(basename $(dirname $1))_$2
  local Pt="$GS -m recon.depth.multiview.propagate $R/lens --model $R/poses/sparse_txt --images $R/lens/image --step 3 --tolerance .005 --carry-iterations 0"
  [ -f $D/consensus/consistency.json ] || flock /tmp/me566_gpu.lock python3 -m recon.depth.consensus --model $R/poses/sparse_txt --trajectory $R/poses/export/trajectory.csv \
    --depth-dir $D/fused_refined --output-dir $D/consensus > ${g}_consensus.log 2>&1 || { echo "$s consensus FAILED"; tail -3 ${g}_consensus.log; return 1; }
  for order in interleaved consecutive reversed; do
    local P=$D/pi3; [ $order = interleaved ] || P=$D/pi3_$order
    [ -f $P/candidate.json ] || flock /tmp/me566_gpu.lock python3 -m recon.depth.multiview.pi3 $R/lens/image --trajectory $R/poses/export/trajectory.csv --frames $R/lens/frames \
      --order $order --output-dir $P > ${g}_pi3_$order.log 2>&1 || { echo "$s pi3 $order FAILED"; tail -3 ${g}_pi3_$order.log; return 1; }
  done
  [ -f $D/j_seed/candidate.json ] || flock /tmp/me566_gpu.lock $Pt --seeds $D/pi3 $D/consensus --output-dir $D/j_seed > ${g}_seed.log 2>&1 \
    || { echo "$s seed FAILED"; tail -3 ${g}_seed.log; return 1; }
  pass $R $D/j_seed $D/j_full "--export expected" || return 1
  [ -f $D/seegroup/candidate.json ] || flock /tmp/me566_gpu.lock $HOME/.venvs/me566-seegroup/bin/python experiments/seegroup_depth.py $R/lens/image $R/lens/frames $D/j_full $D/seegroup \
    > ${g}_seegroup.log 2>&1 || { echo "$s seegroup FAILED"; tail -3 ${g}_seegroup.log; return 1; }
  [ -f $D/sobj/objects.json ] || bash experiments/spec_chain.sh $R $R/lens/image $R/lens/frames $D/j_full $D/moge_scene > ${g}_spec.log 2>&1 \
    || { echo "$s outlines FAILED"; tail -3 ${g}_spec.log; return 1; }
}
priors() {  # the candidate list for one run (π³X's other orders only where they exist)
  local D=$PWD/$1/depth p="--prior search $D/j_seed --prior fused $D/consensus --prior pi3 $D/pi3"
  [ -d $D/pi3_consecutive ] && p="$p --prior pi3c $D/pi3_consecutive"
  [ -d $D/pi3_reversed ] && p="$p --prior pi3r $D/pi3_reversed"
  echo "$p --prior moge $D/moge_scene --prior da3 $D/da3 --prior seegroup $D/seegroup/near --prior-segments $D/sobj"
}

for s in ${SCENES:-Ignatius Truck}; do
  A=runs/tnt_diag/LSF/$s; R=runs/tnt_ref/$s
  # reference cameras: the same frames and lens, the dataset's poses, depth rebuilt on them (as tnt_final.sh)
  if [ ! -f $R/depth/fused_refined/hybrid_depth.json ]; then
    mkdir -p $R/poses
    for e in prepared lens; do [ -e $R/$e ] || ln -s $PWD/$A/$e $R/$e; done
    { python3 experiments/tnt_log_poses.py $ROOT/eval/$s/${s}_COLMAP_SfM.log $R/reference_poses &&
      LD_LIBRARY_PATH=$LIB:$LD_LIBRARY_PATH python3 -m recon.cameras.reference --estimated $A/poses --pose-dir $R/reference_poses --frames $A/prepared/image \
        --sequence $A/lens --output $R/poses/reference --colmap $C &&
      rm -rf "${R:?}/poses/sparse_txt" && cp -r $R/poses/reference/sparse_txt $R/poses/sparse_txt && cp $R/poses/reference/summary.json $R/poses/summary.json &&
      make --no-print-directory $(vars $R) TSDF_ARGS='--voxel .05' reconstruct; } > $L/ref_${s}_build.log 2>&1 \
      || { echo "reference $s build FAILED"; tail -3 $L/ref_${s}_build.log; continue; }
  fi
  echo "$(date) $s reference base built"
  candidates $R $s || continue
  candidates $A $s || continue      # the estimated run gains any input it lacks (Ignatius: π³X's other orders)
  echo "$(date) $s reference candidates built"
  for proto in est ref; do
    [ $proto = est ] && { Z=$A; N=jbest; } || { Z=$R; N=ref_jbest; }
    pass $Z $PWD/$Z/depth/j_seed $PWD/$Z/depth/jbest "$FINAL $(priors $Z)" && mesh $Z $s $N $Z/depth/jbest
  done
done
python3 -m recon.evaluation.scores
echo "$(date) judge both protocols done"
