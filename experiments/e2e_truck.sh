#!/bin/bash
# 2026-11-25: measured end-to-end time on Truck with today's recipe (user: "Yes" to timing a full run). Fresh `make construct`
# from the photos (our cameras), final recipe, leak-free benchmark meshing, no texture; per-stage times from timing.log.
# Then (not timed) the Gomez uniform score, to check the run is sound against the fssim run (64.46).
cd "$(dirname "$0")/.."
export NO_PROGRESS=1 HF_HUB_OFFLINE=1 LENS=radial PER_FRAME_FOCAL=
ROOT=${TNT_ROOT:-/media/megrad/Data_Storage1/datasets/tanks_and_temples}; A=$PWD/runs/tnt_diag/e2e/Truck; L=runs/tnt_diag/recipe_logs
mkdir -p $A
(while true; do echo "$(date +%s) $(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits) $(cut -d' ' -f1 /proc/loadavg)"; sleep 5; done) > runs/tnt_diag/speed/e2e_util.txt &
G=$!
t0=$(date +%s)
make construct SCAN=$ROOT/images/Truck SCAN_SCENE=1 SCAN_OUTPUT=$A KEEP_INTERMEDIATE=1 TEXTURE= \
  TSDF_ARGS="--adaptive-voxel --bounds-cameras 1.1 --tiles 0" > $L/e2e_truck_build.log 2>&1 || { kill $G; echo "build FAILED"; tail -5 $L/e2e_truck_build.log; exit 1; }
t1=$(date +%s); kill $G
echo "photos -> mesh: $((t1 - t0)) s"
python3 - <<P | tee runs/tnt_diag/speed/e2e_truck.txt
import glob
rows=[l.split('\t',1) for l in open(glob.glob('$A/**/timing.log',recursive=True)[0]) if '\t' in l]
rows=[(float(t),n.strip()) for t,n in rows]
print('Truck end to end (e2e_truck.sh), total %d s' % ($t1 - $t0))
for (t,n),(u,_) in zip(rows,rows[1:]+[( $t1 ,'end')]): print('  %-55s %7.1f' % (n, u-t))
P
S=$A; python3 -m recon.surface.simplify $(ls $A/mesh/scene.ply) --model $(ls -d $A/poses/sparse_txt) --trajectory $A/poses/export/trajectory.csv --output $A/mesh/scene_light2.ply > /dev/null
U=$PWD/runs/tnt_diag/gomez_uniform; n=Truck_e2e_g
python3 experiments/trajectory_to_log.py $A/poses/export/trajectory.csv $U/${n}_traj.log
(cd third_party/TNTUniScanEvals && python3 uniform_sampling_eval.py --dataset-dir $ROOT/eval/Truck --traj-path $U/${n}_traj.log --ply-path $A/mesh/scene_light2.ply --out-dir $U/$n) > $U/$n.log 2>&1
grep -E '^(precision|recall|f-score)' $U/$n.log | tee -a runs/tnt_diag/speed/e2e_truck.txt
