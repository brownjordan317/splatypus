#!/usr/bin/env python3
"""Tanks and Temples' reference COLMAP trajectory as NNNNNN.txt camera-to-world files (recon.cameras.reference --pose-dir).
Frame i is image i of the scene's image set, as in the official scorer. tnt_log_poses.py LOG OUTPUT_DIR"""

import sys
from pathlib import Path

import numpy as np

from recon.evaluation.metrics.tnt import read_log

out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
for i, c2w in enumerate(read_log(Path(sys.argv[1]))):
    np.savetxt(out / f'{i:06d}.txt', c2w)
print(len(list(out.glob('*.txt'))), 'poses ->', out)
