#!/bin/bash
cd "$(dirname "$0")/.."   # run from the repository root wherever it is called from
# 2026-11-11: the specular chain on one capture. spec_chain.sh RUN IMAGES FRAMES DEPTH MONO [DEPTH_ROOT]
#   detect (SAM 3, own env) -> link across views -> check filled-in masks against their photos (SAM 3) -> one shape per object, decide.
set -e
R=$1; I=$2; F=$3; D=$4; M=$5; O=${6:-$R/depth}
export PYTHONPATH=$PWD NO_PROGRESS=1
S=$HOME/.venvs/me566-sam3/bin/python
[ -f $O/sdet/detect.json ] || flock /tmp/me566_gpu.lock $S -m recon.depth.specular_detect $I --frames $F --output-dir $O/sdet 2>&1 | grep -a detections
rm -rf "${O:?}/sobj" "${O:?}/sshape"
python3 -m recon.depth.specular_objects --detect-dir $O/sdet --model $R/poses/sparse_txt --trajectory $R/poses/export/trajectory.csv --depth-dir $D --output-dir $O/sobj 2>&1 | grep -a candidates
flock /tmp/me566_gpu.lock $S -m recon.depth.specular_detect $I --frames $F --verify $O/sobj 2>&1 | grep -a "filled-in"
# (the shape-and-replace step, recon/depth/specular_shape.py, was removed 2026-11-11: detections give the judge context and never write depth)
