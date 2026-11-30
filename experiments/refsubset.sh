#!/bin/bash
# Generalised 2026-11-30 from courthouse908.sh: refsubset.sh SCENE TAG "A-B C-D ..." reruns the reference-camera arm
# (ours and PGSR) without the frames whose official reference pose is misregistered, and waits for WAIT_UNITS.
# Original note (the user chose: rerun without them). Courthouse's official reference trajectory misregisters frames 291-401
# and 794-880 (198 of 1106 photos; LOG.md 2026-11-30), so both reference-camera arms fused those photos from wrong
# viewpoints. Reruns ours (final recipe) and PGSR with reference cameras on the 908 correctly registered photos - the other
# 198 left unregistered (recon.cameras.reference --skip-missing), the same photos for both - and scores them against the
# reference trajectory restricted to those frames (eval_courthouse908/Courthouse; the scorer pairs frames by index and
# needs the scene's own name). Waits for the Church campaign and the pose-free scoring: one job at a time.
cd "$(dirname "$0")/.."
s=$1; TAG=$2; BAD=$3
busy() { for u in ${WAIT_UNITS:-me566-resume-campaign me566-posefree-score}; do systemctl --user is-active --quiet $u && return 0; done; return 1; }
while busy; do sleep 300; done
export PYTHONPATH=$PWD NO_PROGRESS=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LIB=$HOME/.local/colmap-3.9.1/usr/lib/x86_64-linux-gnu; C=$HOME/.local/colmap-3.9.1/usr/bin/colmap
export LD_LIBRARY_PATH=$LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
ROOT=${TNT_ROOT:-/media/megrad/Data_Storage1/datasets/tanks_and_temples}; L=runs/tnt_diag/recipe_logs; U=$PWD/runs/tnt_diag/gomez_uniform
log() { echo "$(date '+%H:%M:%S') $*"; }
A=runs/tnt_final/$s; R=runs/tnt_final_ref$TAG/$s; E=$ROOT/eval_ref$TAG/$s
# restricted reference: pose files (frame ids) and the scorer's log (renumbered in frame order)
mkdir -p $R/poses $E
python3 experiments/tnt_log_poses.py $ROOT/eval/$s/${s}_COLMAP_SfM.log $R/reference_poses > /dev/null
for r in $BAD; do for i in $(seq ${r%-*} ${r#*-}); do rm -f $R/reference_poses/$(printf %06d $i).txt; done; done
for f in $ROOT/eval/$s/*; do b=$(basename $f); [ $b = ${s}_COLMAP_SfM.log ] || ln -sf $f $E/$b; done
python3 - $ROOT/eval/$s/${s}_COLMAP_SfM.log $E/${s}_COLMAP_SfM.log "$BAD" <<'P'
import sys
lines = open(sys.argv[1]).read().split('\n'); poses = [lines[i:i + 5] for i in range(0, len(lines) - 4, 5)]
bad = [tuple(map(int, r.split('-'))) for r in sys.argv[3].split()]
keep = [p for k, p in enumerate(poses) if not any(a <= k <= b for a, b in bad)]
open(sys.argv[2], 'w').write(''.join(f'{k} {k} 0\n' + '\n'.join(p[1:]) + '\n' for k, p in enumerate(keep)))
print(len(keep), 'reference poses kept')
P
echo "Reference trajectory without frames $BAD, whose official reference poses are misregistered (me566, 2026-11-30)" > $E/README.txt
for e in prepared lens; do [ -e $R/$e ] || ln -s $PWD/$A/$e $R/$e; done
vars() { echo "SCENE=prepared SEQ_ROOT=$1 RUN=$1 DATA=$1 MASKS=$1/prepared/masks NORMALIZE_DEPTH=6.5 OBJECT_TSDF=scene KEEP_INTERMEDIATE=1 TEXTURE="; }
if [ ! -f $R/recipe.json ]; then
  { [ -f $R/poses/summary.json ] || { python3 -m recon.cameras.reference --estimated $A/poses --pose-dir $R/reference_poses \
        --frames $A/prepared/image --sequence $A/lens --output $R/poses/reference --colmap $C --skip-missing &&
      rm -rf $R/poses/sparse_txt && cp -r $R/poses/reference/sparse_txt $R/poses/sparse_txt && cp $R/poses/reference/summary.json $R/poses/summary.json; } &&
    LENS=radial PER_FRAME_FOCAL= make --no-print-directory $(vars $PWD/$R) TSDF_ARGS="--adaptive-voxel --bounds-cameras 1.1 --tiles 0" recipe; } \
    > $L/final_${s}_ref$TAG.log 2>&1 || { log "ours FAILED"; tail -3 $L/final_${s}_ref$TAG.log; }
  log "ours done; frames in the model: $(grep -c '^[0-9].*png$' $R/poses/sparse_txt/images.txt)"
fi
score() {  # score <mesh> <trajectory.csv> <name>
  grep -q f-score $U/$3.log 2>/dev/null && return 0
  python3 experiments/trajectory_to_log.py $2 $U/${3}_traj.log
  (cd third_party/TNTUniScanEvals && python3 uniform_sampling_eval.py --dataset-dir $E --traj-path $U/${3}_traj.log \
    --ply-path $1 --out-dir $U/$3) > $U/$3.log 2>&1
}
[ -f $R/mesh/scene_light2.ply ] || python3 -m recon.surface.simplify $R/mesh/scene.ply --model $R/poses/sparse_txt \
  --trajectory $R/poses/export/trajectory.csv --output $R/mesh/scene_light2.ply > /dev/null
score $(realpath $R/mesh/scene_light2.ply) $PWD/$R/poses/export/trajectory.csv ${s}_ref${TAG}_final_g && log "ours scored: $(grep -E '^(precision|recall|f-score)' $U/${s}_ref${TAG}_final_g.log | tr '\n' ' ')"
mkdir -p runs/tnt_diag/CAMP_REF$TAG; [ -e runs/tnt_diag/CAMP_REF$TAG/$s ] || ln -s $PWD/$R runs/tnt_diag/CAMP_REF$TAG/$s
ARM=CAMP_REF$TAG SCENES=$s bash experiments/pgsr_tnt.sh > $L/final_pgsr_CAMP_REF${TAG}_$s.log 2>&1 || log "PGSR FAILED"
M=$PWD/runs/tnt_diag/PGSR_CAMP_REF$TAG/$s/model/mesh/tsdf_fusion_post.ply
[ -f $M ] && score $M $PWD/$R/poses/export/trajectory.csv ${s}_PGSR_CAMP_REF$TAG && log "PGSR scored: $(grep -E '^(precision|recall|f-score)' $U/${s}_PGSR_CAMP_REF$TAG.log | tr '\n' ' ')"
log "refsubset $s done"
