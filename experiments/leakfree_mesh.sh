#!/bin/bash
cd "$(dirname "$0")/.."   # run from the repository root wherever it is called from
# 2026-11-15: the Tanks and Temples mesh step (judge_ref.sh mesh) took its voxel (tau/2, via the scale of our cameras aligned to the
# reference trajectory) and its integration box (the benchmark crop volume) from the evaluation files: data a real capture
# lacks. Here the same depth (cvseed, every development scene, both protocols) is meshed with neither: a voxel from each scene's own
# best-view pixel footprint, per tile (recon.surface.tsdf --voxel-pixels C: C x the median over the tile's surface cells of the
# finest depth / focal any frame gives; 0.5 samples each best pixel twice, 1 is the speed arm; a single global median footprint
# was tried first: Truck 62.70, Ignatius 82.92, Barn 48.55, fix/*_freeg0.5) and a cube around the cameras (recon.surface.tsdf --bounds-cameras 1.1, 3DGS's
# scene radius). The evaluation itself still crops, as the official toolbox does. Compare with the leaky meshes.
eval "$(sed '/^for s in/,$d' experiments/judge_ref.sh)"
log() { echo "$(date '+%H:%M:%S') $*"; }
free_mesh() {  # free_mesh <run> <scene> <name> <depth dir> <voxel>
  local R=$1 s=$2 n=${3}_freea$5 S=$O/$2_${3}_freea$5 G=$(realpath $4) A=$(realpath $1) E=$ROOT/eval/$2
  if [ ! -f $S/mesh/scene.ply ]; then
    mkdir -p $S/depth $S/metrics
    for e in prepared poses points lens; do [ -e $S/$e ] || ln -s $A/$e $S/$e; done
    for d in $A/depth/*; do x=$(basename $d); [ $x = consistent ] || [ -e $S/depth/$x ] || ln -s $d $S/depth/$x; done
    local t0=$(date +%s)
    make --no-print-directory $(vars $S) TSDF_ARGS="--adaptive-voxel --bounds-cameras 1.1 --tiles 0" OBJECT_DEPTH_INPUT=$G $S/mesh/scene.ply \
      > $L/free_${s}_${n}_mesh.log 2>&1 || { log "$s $n mesh FAILED"; tail -3 $L/free_${s}_${n}_mesh.log; return 1; }
    echo "$(( $(date +%s) - t0 ))" > $S/metrics/mesh_seconds.txt
    cp $S/work/scene.json $S/metrics/tsdf.json 2>/dev/null; rm -rf "${S:?}/work"
  fi
  score $R $s $n $S $E
}
for v in 0.5; do   # 0.5: the sampling-theorem rule (--adaptive-voxel); the name keeps the earlier meshes made with it
  for x in "runs/tnt_diag/LSF/Truck Truck cvseed" "runs/tnt_diag/LSF/Ignatius Ignatius cvseed" "runs/tnt_test/Barn Barn cvseed" \
           "runs/tnt_test/Caterpillar Caterpillar cvseed"; do set -- $x; free_mesh $1 $2 $3 $1/depth/$3 $v; done
  for s in Truck Ignatius Barn Caterpillar; do free_mesh runs/tnt_ref/$s $s ref_cvseed runs/tnt_ref/$s/depth/ref_cvseed $v; done
done
{ echo "Leak-free meshing (leakfree_mesh.sh), $(date). F (precision / recall); mesh seconds"
  for s in Truck Ignatius Barn Caterpillar; do for n in cvseed cvseed_freea0.5 cvseed_freeg0.5 ref_cvseed ref_cvseed_freea0.5 ; do
    f=$O/${s}_$n/metrics/tnt.json; [ -f $f ] && python3 -c "import json,os;d=json.load(open('$f'));t='$O/${s}_$n/metrics/mesh_seconds.txt';print('%-12s %-22s F %6.2f (%5.2f / %5.2f) %s'%('$s','$n',d['fscore'],d['precision'],d['recall'],(open(t).read().strip()+' s' if os.path.exists(t) else '')+('  voxel %.5f' % json.load(open(t.replace('mesh_seconds.txt','tsdf.json')))['voxel_map_units'] if os.path.exists(t.replace('mesh_seconds.txt','tsdf.json')) else '')))"
  done; done; } | tee runs/tnt_diag/leakfree_mesh.txt
