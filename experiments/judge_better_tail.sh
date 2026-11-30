#!/bin/bash
# 2026-11-28, after judge_better.sh's perfect-source runs (laser 0%). Truck 65.06 and Ignatius 84.54 tie the final recipe
# (65.34 / 84.77) although the pull target with the laser is right on far more pixels than the trained fit (Truck flat 62
# vs 46%). If no scene gains beyond noise with a perfect source, the 1 % runs cannot show a rise: stop judge_better.sh
# there and trace where the gain is lost instead - the pull target, the trained depth, the anchored depth - against the
# laser (gap_trace.py), then write the summary and resume the Courthouse campaign. If a scene gains, do nothing.
cd "$(dirname "$0")/.."
until grep -qE "Barn orc_0 scored|FAILED" runs/tnt_diag/speed/judge_better.log || ! systemctl --user is-active --quiet me566-judge-better; do sleep 10; done
U=runs/tnt_diag/gomez_uniform; f() { grep -E '^f-score' $U/$1_g.log | awk '{print 100*$3}'; }
gain=0
for e in "Truck 2.4" "Ignatius 0.7" "Caterpillar 2.0" "Barn 1.3"; do set -- $e
  python3 -c "import sys; sys.exit(0 if $(f ${1}_orc_0_anc) - $(f ${1}_fssim_anc) > $2 else 1)" 2>/dev/null && gain=1; done
echo "$(date '+%H:%M:%S') perfect-source gain beyond noise somewhere: $gain"
[ $gain = 1 ] && exit 0
systemctl --user stop me566-judge-better; sleep 10
export PYTHONPATH=$PWD; ROOT=${TNT_ROOT:-/media/megrad/Data_Storage1/datasets/tanks_and_temples}; F=$PWD/runs/tnt_diag/fix; P=runs/tnt_diag/speed/judge_better
for e in "runs/tnt_diag/LSF/Truck Truck" "runs/tnt_diag/LSF/Ignatius Ignatius" "runs/tnt_test/Caterpillar Caterpillar" "runs/tnt_test/Barn Barn"; do
  set -- $e; D=$PWD/$1/depth
  [ -s $P/${2}_lost.txt ] || python3 experiments/gap_trace.py $1 $F/${2}_fssim_anc_freea0.5/metrics/tnt.json $ROOT/eval/$2 $2 \
    fit=$D/fssim fit_anc=$D/fssim_anc target=$D/targets_laser_0/mean laser=$D/laser_0 trained=$D/orc_0 anchored=$D/orc_0_anc > $P/${2}_lost.txt 2>&1
done
{ echo "Better sources (judge_better.sh, cut after laser 0% by judge_better_tail.sh), $(date). Gomez uniform. final recipe | without the plane search | + laser 0%"
  r() { grep -E '^(f-score|precision|recall)' $U/$1_g.log 2>/dev/null | awk '{printf "%s %.2f ", substr($1,1,1), 100*$3}'; }
  for e in "Truck  fssim" "Truck ref_ sp_fused" "Ignatius  fssim" "Ignatius ref_ ref_fssim" "Caterpillar  fssim" "Caterpillar ref_ ref_fssim" "Barn  fssim" "Barn ref_ ref_fssim"; do
    set -- $e; [ $# = 2 ] && set -- $1 "" $2
    printf '  %-12s %-4s %s| %s| %s\n' $1 "${2:-est}" "$(r ${1}_${3}_anc)" "$(r ${1}_${2}noS_anc)" "$(r ${1}_${2}orc_0_anc)"; done
} | tee runs/tnt_diag/speed/judge_better.txt
systemctl --user reset-failed me566-campaign 2>/dev/null
systemd-run --user --unit=me566-campaign -p MemoryMax=46G --working-directory=$PWD \
  bash -c "TNT_SCENES=Courthouse DTU_SCANS=' ' bash experiments/final_campaign.sh >> runs/tnt_diag/speed/final_campaign.log 2>&1"
echo "$(date '+%H:%M:%S') campaign resumed"
