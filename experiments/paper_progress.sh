#!/bin/bash
# 2026-11-27, for the paper (the user: "useful images and charts that show comps and progressions"), report only, dev scenes:
# (1) every stage's depth scored against the laser scan within the benchmark's tau (gap_trace.py: right / bridged / wrong /
#     empty per pixel class), Truck, Ignatius, Caterpillar, Barn, both protocols -> speed/paper_stage/<scene>_<proto>.txt;
# (2) what each stage is worth as a mesh: the first pass's depth (fused_refined, checked by make as usual) and the plane
#     search alone, meshed leak-free and scored by Gomez uniform like every dev mesh (the Gaussian fit and anchored meshes
#     exist already, final_dev.sh). Waits for the campaign and the other paper jobs so no two jobs overlap.
cd "$(dirname "$0")/.."
while systemctl --user is-active --quiet me566-campaign || systemctl --user is-active --quiet me566-paper-renders \
   || systemctl --user is-active --quiet me566-paper-journey; do sleep 120; done
eval "$(sed -n '/^eval/,/^}$/p' experiments/cvseed_dev.sh | sed '/^tnt()/,$d')"
eval "$(sed -n '/^free_mesh()/,/^}$/p' experiments/leakfree_mesh.sh)"
eval "$(sed -n '/^uni()/,/^}$/p' experiments/graze_dev.sh)"
export PYTHONPATH=$PWD; unset SIMPLIFY_WORKERS
U=$PWD/runs/tnt_diag/gomez_uniform; P=runs/tnt_diag/speed/paper_stage; mkdir -p $P
F=runs/tnt_diag/fix
for e in "runs/tnt_ref/Truck Truck ref sp_fused" "runs/tnt_diag/LSF/Truck Truck est fssim" \
         "runs/tnt_ref/Ignatius Ignatius ref ref_fssim" "runs/tnt_diag/LSF/Ignatius Ignatius est fssim" \
         "runs/tnt_ref/Caterpillar Caterpillar ref ref_fssim" "runs/tnt_test/Caterpillar Caterpillar est fssim" \
         "runs/tnt_ref/Barn Barn ref ref_fssim" "runs/tnt_test/Barn Barn est fssim"; do
  set -- $e; R=$1 s=$2 p=$3 fit=$4 D=$1/depth
  M=$F/${s}_${fit}_anc_freea0.5/metrics/tnt.json
  srcs=""
  for x in moge=moge_scene vggt=vggt da3=da3 fused=fused refined=fused_refined checked=consistent consensus=consensus \
           pi3=pi3 search=j_seed_cv fit=$fit anchored=${fit}_anc; do
    [ -d $D/${x#*=} ] && srcs="$srcs ${x%%=*}=$D/${x#*=}"
  done
  [ -s $P/${s}_$p.txt ] || python3 experiments/gap_trace.py $R $M $ROOT/eval/$s $s $srcs > $P/${s}_$p.txt 2>&1 \
    || echo "$s $p trace FAILED"
  for g in firstpass:fused_refined plane:j_seed_cv; do
    n=${fit}_${g%%:*}
    free_mesh $R $s $n $D/${g#*:} 0.5 > /dev/null && uni $R $s $n
  done
  log "$s $p done"
done
{ echo "Stage worth as a mesh (paper_progress.sh), $(date). Gomez uniform F: first pass | plane search | fit | fit + anchor"
  r() { grep -E '^f-score' $U/$1_g.log 2>/dev/null | awk '{printf "%.2f", 100*$3}'; }
  for e in "Truck sp_fused" "Truck fssim" "Ignatius ref_fssim" "Ignatius fssim" "Caterpillar ref_fssim" "Caterpillar fssim" "Barn ref_fssim" "Barn fssim"; do
    set -- $e; printf '  %-12s %-10s %6s %6s %6s %6s\n' $1 $2 "$(r $1_$2_firstpass)" "$(r $1_$2_plane)" "$(r $1_$2)" "$(r $1_$2_anc)"; done
} | tee runs/tnt_diag/speed/paper_progress.txt
echo paper_progress done
