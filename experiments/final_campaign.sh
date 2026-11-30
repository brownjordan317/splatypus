#!/bin/bash
# 2026-11-26: final test campaign (user 2026-11-25: "if it works then do the move on"). The final recipe through the
# pipeline's own targets (`make construct` / `make recipe`, fused SSIM, evidence anchor on whole-scene captures, centroid
# tile seams), once, on the test scenes nothing was tuned on, both protocols, with timing:
#   DTU scan40 55 65 69 83 97 105 106 110 114 118 122: estimated cameras (runs/real/dtu_dev/<scan>/run) and the dataset's
#     calibrated cameras (runs/real/dtu_given/<scan>/run), the existing base builds (as the dev scans 24/37/63 used), then
#     `make recipe` + `make evaluate-dtu` on the final depth. A dry run must show no camera solve (the calibrated poses stay).
#   Tanks and Temples Meetingroom, Courthouse: estimated cameras by a fresh `make construct` (runs/tnt_final/<scene>, timed
#     end to end) and reference cameras (runs/tnt_final_ref/<scene>: the same photos and lens, the dataset's poses, then
#     `make recipe`), scene meshes leak-free (--bounds-cameras 1.1) as on dev, Gomez uniform on the light copy.
#   PGSR (report-only baseline, its own T&T recipe) on both Tanks and Temples scenes, both protocols.
# Resumes: finished steps are skipped by make and by the checks below. One job at a time (run under systemd-run).
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD NO_PROGRESS=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LIB=$HOME/.local/colmap-3.9.1/usr/lib/x86_64-linux-gnu; C=$HOME/.local/colmap-3.9.1/usr/bin/colmap
export LD_LIBRARY_PATH=$LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
ROOT=${TNT_ROOT:-/media/megrad/Data_Storage1/datasets/tanks_and_temples}; L=runs/tnt_diag/recipe_logs; U=$PWD/runs/tnt_diag/gomez_uniform
OUT=runs/tnt_diag/speed/final_campaign.txt
log() { echo "$(date '+%H:%M:%S') $*"; }
DTU_TEST="scan40 scan55 scan65 scan69 scan83 scan97 scan105 scan106 scan110 scan114 scan118 scan122"
TNT_TEST="Meetingroom Courthouse"
TSDF="--adaptive-voxel --bounds-cameras 1.1 --tiles 0"
vars() { echo "SCENE=prepared SEQ_ROOT=$1 RUN=$1 DATA=$1 MASKS=$1/prepared/masks NORMALIZE_DEPTH=6.5 OBJECT_TSDF=scene KEEP_INTERMEDIATE=1 TEXTURE="; }

gomez() {  # gomez <run> <scene> <name>: simplify (the scored light copy) and Gomez uniform
  local R=$1 s=$2 n=${3}_g
  grep -q f-score $U/$n.log 2>/dev/null && return 0
  [ -f $R/mesh/scene_light2.ply ] || python3 -m recon.surface.simplify $R/mesh/scene.ply --model $R/poses/sparse_txt \
    --trajectory $R/poses/export/trajectory.csv --output $R/mesh/scene_light2.ply > /dev/null || return 1
  local P; P=$(realpath $R/mesh/scene_light2.ply)   # absolute before the cd below (R may be relative)
  python3 experiments/trajectory_to_log.py $R/poses/export/trajectory.csv $U/${n}_traj.log
  (cd third_party/TNTUniScanEvals && python3 uniform_sampling_eval.py --dataset-dir $ROOT/eval/$s --traj-path $U/${n}_traj.log \
    --ply-path $P --out-dir $U/$n) > $U/$n.log 2>&1
}

# ---- Tanks and Temples (first: the largest jobs, and the timing)
unset PER_FRAME_FOCAL
for s in ${TNT_SCENES:-$TNT_TEST}; do
  A=runs/tnt_final/$s; R=runs/tnt_final_ref/$s
  if [ ! -f $A/recipe.json ]; then
    mkdir -p $A
    LENS=radial make construct SCAN=$ROOT/images/$s SCAN_SCENE=1 SCAN_OUTPUT=$PWD/$A KEEP_INTERMEDIATE=1 TEXTURE= PER_FRAME_FOCAL= \
      TSDF_ARGS="$TSDF" > $L/final_${s}_est.log 2>&1 || { log "$s estimated FAILED"; tail -3 $L/final_${s}_est.log; continue; }
    log "$s estimated done"
  fi
  gomez $A $s ${s}_final && log "$s estimated scored"
  if [ ! -f $R/recipe.json ]; then
    mkdir -p $R/poses
    for e in prepared lens; do [ -e $R/$e ] || ln -s $PWD/$A/$e $R/$e; done
    { [ -f $R/poses/summary.json ] || { python3 experiments/tnt_log_poses.py $ROOT/eval/$s/${s}_COLMAP_SfM.log $R/reference_poses &&
        python3 -m recon.cameras.reference --estimated $A/poses --pose-dir $R/reference_poses --frames $A/prepared/image \
          --sequence $A/lens --output $R/poses/reference --colmap $C &&
        rm -rf $R/poses/sparse_txt && cp -r $R/poses/reference/sparse_txt $R/poses/sparse_txt && cp $R/poses/reference/summary.json $R/poses/summary.json; } &&
      LENS=radial PER_FRAME_FOCAL= make --no-print-directory $(vars $PWD/$R) TSDF_ARGS="$TSDF" recipe; } > $L/final_${s}_ref.log 2>&1 \
      || { log "$s reference FAILED"; tail -3 $L/final_${s}_ref.log; continue; }
    log "$s reference done"
  fi
  gomez $R $s ${s}_ref_final && log "$s reference scored"
done

# ---- DTU
DM="DATA=runs/real/dtu_dataset SEQ_ROOT=runs/real/dtu_benchmark PER_FRAME_FOCAL= KEEP_INTERMEDIATE=1 TEXTURE="
unset LENS
for s in ${DTU_SCANS:-$DTU_TEST}; do
  for b in dtu_dev dtu_given; do
    R=$PWD/runs/real/$b/$s/run; g=$L/final_${b}_${s}
    ls $R/metrics/*_dtu.json > /dev/null 2>&1 && [ -f $R/recipe.json ] && [ $R/recipe.json -ot $(ls $R/metrics/*_dtu.json | head -1) ] && continue
    if make -n recipe SCENE=$s RUN=$R $DM 2>/dev/null | grep -q "recon.cameras.solve"; then
      log "$b $s: make would re-solve the cameras; skipped"; continue
    fi
    started=$(date +%s)
    make recipe SCENE=$s RUN=$R $DM > $g.log 2>&1 || { log "$b $s recipe FAILED"; tail -3 $g.log; continue; }
    make evaluate-dtu SCENE=$s RUN=$R $DM OBJECT_DEPTH_INPUT=$R/depth/final >> $g.log 2>&1 || { log "$b $s evaluate FAILED"; tail -3 $g.log; continue; }
    log "$b $s done in $(( $(date +%s) - started )) s"
  done
done

# ---- PGSR, report-only baseline, both Tanks and Temples protocols (its own recipe, as pgsr_tnt.sh)
for s in ${TNT_SCENES:-$TNT_TEST}; do
  for arm in CAMP CAMP_REF; do
    src=$PWD/runs/tnt_final$([ $arm = CAMP_REF ] && echo _ref)/$s
    mkdir -p runs/tnt_diag/$arm; [ -e runs/tnt_diag/$arm/$s ] || ln -s $src runs/tnt_diag/$arm/$s
    ARM=$arm SCENES=$s bash experiments/pgsr_tnt.sh > $L/final_pgsr_${arm}_$s.log 2>&1 || log "$s PGSR $arm FAILED"
    n=${s}_PGSR_$arm; M=$PWD/runs/tnt_diag/PGSR_$arm/$s/model
    if ! grep -q f-score $U/$n.log 2>/dev/null && [ -f $M/mesh/tsdf_fusion_post.ply ]; then
      python3 experiments/trajectory_to_log.py $src/poses/export/trajectory.csv $U/${n}_traj.log
      (cd third_party/TNTUniScanEvals && python3 uniform_sampling_eval.py --dataset-dir $ROOT/eval/$s --traj-path $U/${n}_traj.log \
        --ply-path $M/mesh/tsdf_fusion_post.ply --out-dir $U/$n) > $U/$n.log 2>&1
    fi
    log "$s PGSR $arm done"
  done
done

# ---- table
{ echo "Final test campaign (final_campaign.sh), $(date). DTU chamfer / shape mm, size error; Tanks and Temples Gomez uniform."
  r() { grep -E '^(f-score|precision|recall)' $U/$1.log 2>/dev/null | awk '{printf "%s %.2f ", substr($1,1,1), 100*$3}'; }
  for s in $TNT_TEST; do
    printf '  %-12s ours, our cameras        %s\n' $s "$(r ${s}_final_g)"
    printf '  %-12s ours, reference cameras  %s\n' $s "$(r ${s}_ref_final_g)"
    printf '  %-12s PGSR, our cameras        %s\n' $s "$(r ${s}_PGSR_CAMP)"
    printf '  %-12s PGSR, reference cameras  %s\n' $s "$(r ${s}_PGSR_CAMP_REF)"
  done
  for s in $DTU_TEST; do for b in dtu_dev dtu_given; do f=$(ls runs/real/$b/$s/run/metrics/*_dtu.json 2>/dev/null | head -1)
    [ -n "$f" ] && python3 -c "import json;d=json.load(open('$f'));print('  %-7s %-9s chamfer %.3f (acc %.3f comp %.3f) shape %.3f size %+.2f%%'%('$s','$b',d['chamfer_mm'],d['accuracy_mm'],d['completeness_mm'],d['shape_chamfer_mm'],d.get('size_error_pct',float('nan'))))"; done; done
  for s in $TNT_TEST; do [ -f runs/tnt_final/$s/timing.log ] && python3 - runs/tnt_final/$s/timing.log $s <<'P'
import sys
rows = [(float(t), n.strip()) for t, n in (l.split('\t', 1) for l in open(sys.argv[1]) if '\t' in l)]
print('  %s photos -> last stage start %.0f s (%d stages)' % (sys.argv[2], rows[-1][0] - rows[0][0], len(rows)))
P
  done
} | tee $OUT
