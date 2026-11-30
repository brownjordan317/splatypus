#!/bin/bash
# Paper figure: the hand-held phone capture (runs/scans, 60 s video of an RC car body), first pass against the final
# recipe from two of the video's own cameras (frames 120 and 300). Renders with journey.py (nothing here changes a
# result), then composes with handheld.py. CPU only.
cd "$(dirname "$0")/../.." && export PYTHONPATH=$PWD
R=runs/scans/rc_body_trim; F=runs/scans/rc_body_trim_final; O=paper/figures/handheld/raw
for f in 120 300; do
  python3 paper/scripts/journey.py $R $f $O/f$f rc --back 1.15 --landscape --photos $R/prepared/frames \
    --mesh base=$R/mesh/object.ply final=$F/mesh/object.ply > /dev/null
done
python3 paper/scripts/handheld.py $R/prepared 120,300 $O paper/figures/handheld/handheld.png
