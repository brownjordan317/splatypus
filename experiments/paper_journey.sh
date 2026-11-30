#!/bin/bash
# 2026-11-27, for the paper (the user: "showing the mesh coming together from rgb to depth to structure from motion to
# gaussian pass to tsdf"): every 3D stage of one DTU scan (scan110, test, estimated cameras) and of Truck (development,
# reference cameras) seen from one virtual camera (paper/scripts/journey.py). Our runs do not keep the trained Gaussians,
# so each final pass is retrained once with --export-gaussians into a separate folder (journey_export; the same command
# as the recipe, an illustrative retrain whose depth is not used anywhere) and rendered by paper/scripts/render_gaussians.py.
# Meshes are rendered shaded and in their own colours (journey.py writes <label>_colour.png).
# The Truck contact sheet lists person-free frames (others show passers-by). Waits for the test campaign and the ours-vs-PGSR renders so no two jobs overlap; run under systemd-run.
cd "$(dirname "$0")/.."
while systemctl --user is-active --quiet me566-campaign || systemctl --user is-active --quiet me566-paper-renders; do sleep 120; done
eval "$(sed -n '1,/^args()/p' experiments/cvseed_dev.sh | sed '1d')"
export PYTHONPATH=$PWD
OUT=paper/figures/journey; GV=$HOME/.venvs/me566-pgsr/bin/python

# DTU scan110, estimated cameras
R=$PWD/runs/real/dtu_dev/scan110/run; D=$R/depth; E=$D/journey_export
[ -f $E/gaussians.ply ] || flock /tmp/me566_gpu.lock $GV -m recon.depth.gaussian_refine runs/real/dtu_benchmark/scan110 \
  --model $R/poses/sparse_txt --init-points $R/points/object.ply $R/points/scene.ply --init-opacity 0.3 --fused-ssim \
  --init-depth $D/j_seed_cv $(args $D) --output-dir $E --export-gaussians $E/gaussians.ply > $L/journey_dtu_pass.log 2>&1 \
  || echo "DTU export pass FAILED"
python3 paper/scripts/journey.py $R 24 $OUT dtu --back 1.05 --photos runs/real/dtu_benchmark/scan110/frames --depth $D/final \
  --cloud cloud=$D/consistent --mesh tsdf=$R/work/object_fine.ply extracted=$R/work/object.ply final=$R/mesh/object.ply
[ -f $E/gaussians.ply ] && flock /tmp/me566_gpu.lock $GV paper/scripts/render_gaussians.py $E/gaussians.ply $OUT/dtu_camera.npz $OUT dtu

# Truck, reference cameras (the final recipe's sp_fused depth; meshes from its anchored copy)
R=$PWD/runs/tnt_ref/Truck; D=$R/depth; E=$PWD/runs/tnt_diag/local_depth/Truck_journey_export
[ -f $E/gaussians.ply ] || pass runs/tnt_ref/Truck $D/j_seed_cv $E "$(args $D) --fused-ssim --export-gaussians $E/gaussians.ply" \
  || echo "Truck export pass FAILED"
M=runs/tnt_diag/fix/Truck_sp_fused_anc_freea0.5/mesh
python3 paper/scripts/journey.py $R 210 $OUT truck --back 1.25 --sfm-back 2.3 --sfm-lift 1.5 --stride 4 --photos $R/lens/frames \
  --sheet 0,15,30,45,90,105,135,150,165,180,195,210 --depth $D/sp_fused \
  --cloud cloud=$D/consistent --mesh tsdf=$M/scene.ply final=$M/scene_light2.ply
[ -f $E/gaussians.ply ] && flock /tmp/me566_gpu.lock $GV paper/scripts/render_gaussians.py $E/gaussians.ply $OUT/truck_camera.npz $OUT truck
echo paper_journey done
