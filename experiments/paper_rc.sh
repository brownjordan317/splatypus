#!/bin/bash
# 2026-11-27, for the paper (the user: add "a hand recorded scan to emphasize the own cameras thing"): the user's phone
# video of an RC car body (runs/scans/rc_body_trim, 349 frames, per-frame focal, user-supplied masks, final recipe in
# rc_body_trim_final) as the third row of the journey figure (paper/scripts/journey.py). Its final pass is retrained once
# with --export-gaussians into a separate folder (journey_export; the same command as runs/scans/final_recipe.sh, an
# illustrative retrain whose depth is not used anywhere). Contact-sheet frames are from the first 133, which show only
# the car on the carpet (later frames show bystanders in the background); the back-projected cloud keeps masked pixels
# only. Waits for the other paper jobs so no two jobs overlap.
cd "$(dirname "$0")/.."
while systemctl --user is-active --quiet me566-campaign || systemctl --user is-active --quiet me566-paper-renders \
   || systemctl --user is-active --quiet me566-paper-journey || systemctl --user is-active --quiet me566-paper-progress; do sleep 120; done
export PYTHONPATH=$PWD NO_PROGRESS=1 PER_FRAME_FOCAL=
GS=$HOME/.venvs/me566-pgsr/bin/python; OUT=paper/figures/journey
R=runs/scans/rc_body_trim; Q=$R/prepared; D=$PWD/$R/depth; E=$D/journey_export; F=runs/scans/rc_body_trim_final
FINAL="--export expected --prior-weight 1 --point-trust 500 --trust-fade 0"
ARGS="$FINAL --prior search $D/j_seed_cv --prior fused $D/consensus --prior-segments $D/sobj --iterations 10000 --neighbour-select covisible"
[ -f $E/gaussians.ply ] || flock /tmp/me566_gpu.lock $GS -m recon.depth.gaussian_refine $Q --model $R/poses/sparse_txt \
  --init-points $R/points/object.ply $R/points/scene.ply --init-opacity 0.3 --init-depth $D/j_seed_cv $ARGS \
  --output-dir $E --export-gaussians $E/gaussians.ply > runs/tnt_diag/recipe_logs/journey_rc_pass.log 2>&1 || echo "rc export pass FAILED"
python3 paper/scripts/journey.py $R 60 $OUT rc --back 1.15 --landscape --sfm-back 3.5 --sfm-lift 2.0 --photos $Q/frames --depth $D/final \
  --sheet 0,12,24,36,48,60,72,84,96,108,120,132 --cloud-mask $Q/masks_supplied --cloud cloud=$D/consistent --mesh tsdf=$F/work/object_fine.ply final=$F/mesh/object.ply
[ -f $E/gaussians.ply ] && flock /tmp/me566_gpu.lock $GS paper/scripts/render_gaussians.py $E/gaussians.ply $OUT/rc_camera.npz $OUT rc --landscape
echo paper_rc done
