#!/bin/bash
# 2026-11-27, the judge's second claim: a better source is used (the user: no guarantee for every future model, but evidence
# towards it). After judge_trim.sh (waits for its "campaign resumed", pauses the Courthouse campaign again - its reference
# meshing restarts whole on resume, nothing lost - and resumes it at the end). Tanks and Temples dev runs, report only.
#  A  leave the best source out (the user: "remove the best model"): the final recipe without the plane search - not a
#     candidate, not the start depth, not the anchor's evidence (consensus stands in) - on all 8 runs, against the final
#     recipe. Outlines (sobj) as in the recipe.
#  B  dose-response with a synthetic future model: the laser scan rendered into every frame (laser_depth.py), degraded by a
#     smooth per-frame relative error of 0 / 0.3 / 1 / 3 %, added to the final recipe as one more candidate. Screened first
#     without training (--dump-targets, gap_trace.py: what each rule pulls towards and the fit it starts from), then full
#     runs at 0 and 1 % on the four scenes, our cameras. Laser depth never enters the recipe: diagnosis on dev scenes.
cd "$(dirname "$0")/.."
until grep -q "campaign resumed" runs/tnt_diag/speed/judge_priority.log || ! systemctl --user is-active --quiet me566-judge-trim; do sleep 30; done
sleep 30; paused=; systemctl --user is-active --quiet me566-campaign && { systemctl --user stop me566-campaign; paused=1; }
echo "$(date '+%H:%M:%S') campaign paused=${paused:-0}"; sleep 20
eval "$(sed -n '/^eval/,/^}$/p' experiments/cvseed_dev.sh | sed '/^tnt()/,$d')"
eval "$(sed -n '/^free_mesh()/,/^}$/p' experiments/leakfree_mesh.sh)"
eval "$(sed -n '/^uni()/,/^}$/p' experiments/graze_dev.sh)"
eval "$(sed -n '/^local_depth()/,/^}$/p' experiments/peer_ablate.sh)"
export PYTHONPATH=$PWD LENS=radial; unset SIMPLIFY_WORKERS PER_FRAME_FOCAL
U=$PWD/runs/tnt_diag/gomez_uniform; F=$PWD/runs/tnt_diag/fix; P=$PWD/runs/tnt_diag/speed/judge_better; mkdir -p $P
ROOT=${TNT_ROOT:-/media/megrad/Data_Storage1/datasets/tanks_and_temples}
noS() { echo "$FINAL --prior fused $1/consensus --prior-segments $1/sobj --iterations 10000 --neighbour-select covisible"; }
arm() {  # arm <run> <scene> <name> <start depth> <anchor evidence> <pass args>: final pass, anchor, mesh, score
  local D=$PWD/$1/depth; local n=${3}_anc; local_depth $D $3; local_depth $D $n
  pass $1 $4 $D/$3 "$6" || { log "$2 $3 pass FAILED"; return 1; }
  [ -f $D/$n/hybrid_depth.json ] || flock /tmp/me566_gpu.lock $GS -m recon.depth.anchor --model $1/poses/sparse_txt \
    --trajectory $1/poses/export/trajectory.csv --depth-dir $D/$3 --evidence-dir $5 --output-dir $D/$n \
    > $L/better_anchor_$2_$3.log 2>&1 || { log "$2 $n anchor FAILED"; return 1; }
  [ -f $O/${2}_${n}_freea0.5/mesh/scene_light2.ply ] || free_mesh $1 $2 $n $D/$n 0.5 > /dev/null || return 1
  uni $1 $2 $n; rm -f "$O/${2}_${n}_freea0.5/mesh/scene.ply"; log "$2 $3 scored"
}
RUNS="runs/tnt_diag/LSF/Truck,Truck,,fssim runs/tnt_ref/Truck,Truck,ref_,sp_fused runs/tnt_diag/LSF/Ignatius,Ignatius,,fssim
      runs/tnt_ref/Ignatius,Ignatius,ref_,ref_fssim runs/tnt_test/Caterpillar,Caterpillar,,fssim runs/tnt_ref/Caterpillar,Caterpillar,ref_,ref_fssim
      runs/tnt_test/Barn,Barn,,fssim runs/tnt_ref/Barn,Barn,ref_,ref_fssim"
# A: leave the plane search out
for e in $RUNS; do IFS=, read R s pre fit <<< "$e"; D=$PWD/$R/depth
  arm $R $s ${pre}noS $D/consensus $D/consensus "$(noS $D) --fused-ssim"
done
# B: the synthetic future model - render, screen, then full runs at 0 and 1 %
for e in $RUNS; do IFS=, read R s pre fit <<< "$e"; [ -z "$pre" ] || continue; D=$PWD/$R/depth
  M=$F/${s}_${fit}_anc_freea0.5/metrics/tnt.json; tr="fit=$D/$fit"
  for lv in 0 0.003 0.01 0.03; do C=$D/laser_$lv; T=$D/targets_laser_$lv; local_depth $D laser_$lv
    [ -f $C/candidate.json ] || nice -n 10 python3 experiments/laser_depth.py $R $M $ROOT/eval/$s $s $D/consensus $C --noise $lv --seed 1 \
      > $P/${s}_render_$lv.log 2>&1 || { log "$s laser $lv render FAILED"; continue; }
    [ -f $T/targets.json ] || flock /tmp/me566_gpu.lock $GS -m recon.depth.gaussian_refine $R/lens --model $R/poses/sparse_txt \
      --init-points $R/points/object.ply $R/points/scene.ply --init-depth $D/j_seed_cv --init-opacity 0.3 $(args $D) --fused-ssim \
      --prior laser $C --dump-targets $T --dump-fit $D/$fit --output-dir $T/pass > $P/${s}_dump_$lv.log 2>&1 || { log "$s laser $lv dump FAILED"; continue; }
    tr="$tr laser$lv=$C mean$lv=$T/mean best$lv=$T/best"
  done
  [ -s $P/${s}_screen.txt ] || python3 experiments/gap_trace.py $R $M $ROOT/eval/$s $s search=$D/j_seed_cv $tr > $P/${s}_screen.txt 2>&1 || log "$s screen FAILED"
  log "$s laser screened"
done
for lv in 0 0.01; do for e in $RUNS; do IFS=, read R s pre fit <<< "$e"; [ -z "$pre" ] || continue; D=$PWD/$R/depth
  arm $R $s orc_$lv $D/j_seed_cv $D/j_seed_cv "$(args $D) --fused-ssim --prior laser $D/laser_$lv"
done; done
{ echo "Better sources (judge_better.sh), $(date). Gomez uniform. final recipe | without the plane search | + laser 0% | + laser 1%"
  r() { grep -E '^(f-score|precision|recall)' $U/$1_g.log 2>/dev/null | awk '{printf "%s %.2f ", substr($1,1,1), 100*$3}'; }
  for e in $RUNS; do IFS=, read R s pre fit <<< "$e"
    printf '  %-12s %-4s %s| %s| %s| %s\n' $s "${pre:-est}" "$(r ${s}_${fit}_anc)" "$(r ${s}_${pre}noS_anc)" "$(r ${s}_${pre}orc_0_anc)" "$(r ${s}_${pre}orc_0.01_anc)"; done
} | tee runs/tnt_diag/speed/judge_better.txt
systemctl --user reset-failed me566-campaign 2>/dev/null
systemd-run --user --unit=me566-campaign -p MemoryMax=46G --working-directory=$PWD \
  bash -c "TNT_SCENES=Courthouse DTU_SCANS=' ' bash experiments/final_campaign.sh >> runs/tnt_diag/speed/final_campaign.log 2>&1"
echo "$(date '+%H:%M:%S') campaign resumed"
