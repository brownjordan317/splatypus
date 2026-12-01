#!/bin/bash
# Paper Fig. 3 (fig:stages: what each stage contributes, Truck and DTU scan110) and the known failures (Meetingroom,
# DTU scan65 and scan69; Fig. 4 until 2026-12-01, now in the supplement, S2 and S3): every stage's depth for one photo, colour-mapped and shaded, whole frame and a zoom
# (paper/scripts/stage_panels.py). The commands as run on 2026-11-27, recovered from the session record on 2026-11-30.
# CPU only; needs the finished runs below, with their depth stages kept (KEEP_INTERMEDIATE=1).
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD
S=paper/figures/stages; P="nice -n 19 python3 paper/scripts/stage_panels.py"
stages() { echo "moge=$1/moge_scene vggt=$1/vggt da3=$1/da3 fused=$1/fused refined=$1/fused_refined checked=$1/consistent consensus=$1/consensus pi3=$1/pi3 search=$1/j_seed_cv"; }
# Fig. 3: Truck (development, reference cameras; its final pass was then named sp_fused / sp_fused_anc) and scan110 (test)
R=runs/tnt_ref/Truck/depth;           $P runs/tnt_ref/Truck 210 $S truck .35 .45 3 $(stages $R) fit=$R/sp_fused anchor=$R/sp_fused_anc
R=runs/real/dtu_dev/scan110/run/depth; $P runs/real/dtu_dev/scan110/run 24 $S dtu .5 .55 2.5 $(stages $R) fit=$R/final
# Known failures (supplement) (Meetingroom colour range from the fit; scan65 and scan69 against the previous recipe)
R=runs/tnt_final/Meetingroom/depth; RANGE_FROM=fit $P runs/tnt_final/Meetingroom 60 $S meetingroom .2 .5 3 $(stages $R) \
  outline=$R/j_full fit=$R/final anchor=$R/final_anc
R=runs/real/dtu_dev/scan65/run/depth; $P runs/real/dtu_dev/scan65/run 24 $S scan65 .5 .25 2.5 $(stages $R) outline=$R/j_full previous=$R/jphotolong fit=$R/final
R=runs/real/dtu_dev/scan69/run/depth; $P runs/real/dtu_dev/scan69/run 26 $S scan69 .5 .78 2.5 $(stages $R) outline=$R/j_full previous=$R/jphotolong fit=$R/final
