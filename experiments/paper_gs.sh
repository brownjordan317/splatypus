#!/bin/bash
# 2026-11-27: the journey's Gaussian panels for DTU scan110 and Truck (render_gaussians.py failed on gsplat 1.5's
# backgrounds argument; fixed to composite white itself). The retrained Gaussians exist; this only renders them.
cd "$(dirname "$0")/.."
while systemctl --user is-active --quiet me566-paper-progress || systemctl --user is-active --quiet me566-paper-rc; do sleep 60; done
GV=$HOME/.venvs/me566-pgsr/bin/python; OUT=paper/figures/journey
flock /tmp/me566_gpu.lock $GV paper/scripts/render_gaussians.py runs/real/dtu_dev/scan110/run/depth/journey_export/gaussians.ply $OUT/dtu_camera.npz $OUT dtu
flock /tmp/me566_gpu.lock $GV paper/scripts/render_gaussians.py runs/tnt_diag/local_depth/Truck_journey_export/gaussians.ply $OUT/truck_camera.npz $OUT truck
echo paper_gs done
