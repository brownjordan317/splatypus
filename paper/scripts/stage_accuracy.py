#!/usr/bin/env python3
"""Paper figure: each stage's depth against the laser scan, on the Tanks and Temples development scenes. For every pixel
where the laser sees surface (51-82 sampled photos per scene), the stage's depth is right (within the benchmark's tau),
wrong, or absent. Input: runs/tnt_diag/speed/paper_stage/<scene>_<protocol>.txt (gap_trace.py; its three pixel classes are
pooled by their pixel counts)."""

import re
import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

STAGES = [
    ('moge', 'MoGe'),
    ('vggt', 'VGGT'),
    ('da3', 'DA3'),
    ('refined', 'Fused + refined'),
    ('checked', 'Checked'),
    ('search', 'Plane search'),
    ('fit', 'Gaussian fit'),
    ('anchored', '+ Anchor'),
]
RIGHT, WRONG, EMPTY = '#2a78d6', '#eb6834', '#dcdcd7'


def read(path):
    txt = open(path).read()
    tau = re.search(r'within tau ([\d.]+ mm)', txt).group(1)
    counts = [
        int(x.replace(',', ''))
        for x in re.search(r'behind-edge ([\d,]+), in-front ([\d,]+), flat ([\d,]+)', txt).groups()
    ]
    rows = {}
    for line in txt.splitlines():
        f = line.split()
        if len(f) == 13 and f[0] in dict(STAGES):
            v = np.array(f[1:], float).reshape(3, 4)  # class x (right, bridged, wrong, empty)
            w = np.array(counts, float)[:, None] / sum(counts)
            right, bridged, wrong, empty = (v * w).sum(0)
            rows[f[0]] = (right, wrong + bridged, empty)
    return tau, rows


scenes = ['Truck', 'Ignatius', 'Caterpillar', 'Barn']
plt.rcParams.update(
    {
        'font.size': 7.5,
        'font.family': 'serif',
        'font.serif': ['Liberation Serif'],
        'mathtext.fontset': 'stix',
        'pdf.fonttype': 42,
    }
)  # Times metrics (TrueType, embeds cleanly), as the IEEE body text
fig, axes = plt.subplots(1, 4, figsize=(7.1, 2.35), sharey=True)
for ax, s in zip(axes, scenes):
    tau, rows = read(f'runs/tnt_diag/speed/paper_stage/{s}_ref.txt')
    y = np.arange(len(STAGES))[::-1]
    for yi, (k, _) in zip(y, STAGES):
        if k not in rows:
            continue
        r, w, e = rows[k]
        ax.barh(yi, r, color=RIGHT, height=0.72, edgecolor='white', linewidth=0.8)
        ax.barh(yi, w, left=r, color=WRONG, height=0.72, edgecolor='white', linewidth=0.8)
        ax.barh(yi, e, left=r + w, color=EMPTY, height=0.72, edgecolor='white', linewidth=0.8)
        ax.text(r - 1.5, yi, f'{r:.0f}', ha='right', va='center', fontsize=6, color='white') if r > 9 else ax.text(
            r + 1, yi, f'{r:.0f}', ha='left', va='center', fontsize=6, color='#1b1b1b'
        )
    ax.set_title(f'{s} ($\\tau$ = {tau})', fontsize=7.5)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 50, 100])
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(axis='y', length=0)
axes[0].set_yticks(np.arange(len(STAGES))[::-1])
axes[0].set_yticklabels([n for _, n in STAGES])
fig.supxlabel('Share of laser-scanned pixels (%)', fontsize=7.5, y=0.02)
h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (RIGHT, WRONG, EMPTY)]
fig.legend(
    h,
    ['within $\\tau$ of the laser', 'off by more than $\\tau$', 'no depth'],
    loc='upper center',
    ncol=3,
    frameon=False,
    fontsize=7,
    bbox_to_anchor=(0.55, 1.01),
)
for ax in axes:
    ax.set_xticklabels(['0', '50', '100'])
fig.tight_layout(pad=0.3, w_pad=1.4, rect=(0, 0.03, 1, 0.93))
fig.savefig('paper/figures/stage_accuracy.pdf')
