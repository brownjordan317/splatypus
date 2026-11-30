"""Our trajectory.csv as a Redwood .log (camera-to-world 4x4 per frame, frame order), the input the Tanks and Temples
toolbox and Gomez et al.'s TNTUniScanEvals expect for a reconstruction's own cameras. python3 trajectory_to_log.py CSV OUT.log"""

import sys
from pathlib import Path
import numpy as np
from recon.common.trajectory import load_poses

poses = load_poses(Path(sys.argv[1]))
frames = sorted(poses)
with open(sys.argv[2], 'w') as f:
    for i, frame in enumerate(frames):
        R, c = poses[frame]
        m = np.eye(4)
        m[:3, :3] = R
        m[:3, 3] = c
        f.write(f'{i} {i} {len(frames)}\n' + ''.join(' '.join(f'{v:.10f}' for v in row) + '\n' for row in m))
