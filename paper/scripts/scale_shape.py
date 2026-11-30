#!/usr/bin/env python3
"""Paper figure: DTU test scans, official Chamfer and shape Chamfer (after scaled ICP), estimated vs calibrated cameras.
Input: the final test campaign's per-scan lines (dtu_final_campaign.txt, from runs/tnt_diag/speed/final_campaign.log)."""

import re
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

CH, SH, MUTED = '#2a78d6', '#eb6834', '#9a9a96'
d = {}
for l in open('paper/scripts/dtu_final_campaign.txt'):
    m = re.search(r'scan(\d+)\s+(\w+)\s+chamfer ([\d.]+) .*shape ([\d.]+) size', l)
    if m:
        d.setdefault(int(m[1]), {})[m[2]] = (float(m[3]), float(m[4]))
scans = sorted(d)
x = range(len(scans))
plt.rcParams.update(
    {
        'font.size': 7.5,
        'font.family': 'serif',
        'font.serif': ['Liberation Serif'],
        'mathtext.fontset': 'stix',
        'pdf.fonttype': 42,
    }
)  # Times metrics (TrueType, embeds cleanly), as the IEEE body text
fig, ax = plt.subplots(figsize=(3.45, 2.2))
for i, s in enumerate(scans):
    ax.plot([i - 0.13] * 2, [d[s]['dtu_given'][0], d[s]['dtu_dev'][0]], color=MUTED, lw=0.8, zorder=1)
    ax.plot([i + 0.13] * 2, [d[s]['dtu_given'][1], d[s]['dtu_dev'][1]], color=MUTED, lw=0.8, zorder=1)
k = dict(zorder=3, linewidth=1)
ax.scatter(
    [i - 0.13 for i in x],
    [d[s]['dtu_dev'][0] for s in scans],
    marker='o',
    s=16,
    color=CH,
    label='Chamfer, estimated',
    **k,
)
ax.scatter(
    [i - 0.13 for i in x],
    [d[s]['dtu_given'][0] for s in scans],
    marker='o',
    s=16,
    facecolor='white',
    edgecolor=CH,
    label='Chamfer, calibrated',
    **k,
)
ax.scatter(
    [i + 0.13 for i in x],
    [d[s]['dtu_dev'][1] for s in scans],
    marker='s',
    s=14,
    color=SH,
    label='Shape, estimated',
    **k,
)
ax.scatter(
    [i + 0.13 for i in x],
    [d[s]['dtu_given'][1] for s in scans],
    marker='s',
    s=14,
    facecolor='white',
    edgecolor=SH,
    label='Shape, calibrated',
    **k,
)
ax.set_xticks(list(x))
ax.set_xticklabels(scans, fontsize=6.5)
ax.set_xlabel('DTU test scan')
ax.set_ylabel('mm')
ax.set_ylim(0, 2.6)
ax.set_yticks([0, 0.5, 1, 1.5, 2])
ax.legend(fontsize=6, ncol=2, frameon=False, loc='upper center', bbox_to_anchor=(0.5, 1.02))
ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout(pad=0.3)
fig.savefig('paper/figures/scale_shape.pdf')
