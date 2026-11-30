#!/usr/bin/env python3
"""Paper figure: every technique tried on the final Gaussian pass, F-score change (Gomez uniform) against its control on
each Tanks and Temples development scene and protocol. Cells inside that scene's measured run-to-run noise are greyed.
Numbers: runs/tnt_diag/gomez_uniform/*_g.log (peer ablation arms against pa_ctl, mean over the trainings available),
speed/fssim.txt and docs/LOG.md 2026-11-25 (fused SSIM, selective Adam), speed/anchor2_dev.txt (anchors, same depth)."""

import os, re
import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

G = 'runs/tnt_diag/gomez_uniform'


def f(name):
    p = f'{G}/{name}_g.log'
    if not os.path.exists(p):
        return None
    m = re.search(r'f-score : ([\d.]+)', open(p).read())
    return 100 * float(m.group(1)) if m else None


def mean(names):
    v = [x for x in map(f, names) if x is not None]
    return np.mean(v) if v else np.nan


scenes = ['Truck', 'Ignatius', 'Caterpillar', 'Barn']
cols = [(s, p) for s in scenes for p in ('est', 'ref')]
pre = lambda p: '' if p == 'est' else 'ref_'
ctl = {(s, p): mean([f'{s}_{pre(p)}pa_ctl', f'{s}_{pre(p)}pa_ctl_r2']) for s, p in cols}
arm = lambda a: [mean([f'{s}_{pre(p)}pa_{a}', f'{s}_{pre(p)}pa_{a}_r2']) - ctl[s, p] for s, p in cols]
# fused SSIM (final pass, unanchored) and fused SSIM + selective Adam, against the same controls
fssim = {
    ('Truck', 'ref'): 65.10,
    ('Truck', 'est'): 64.46,
    ('Ignatius', 'ref'): 84.31,
    ('Ignatius', 'est'): 84.78,
    ('Caterpillar', 'ref'): 51.12,
    ('Caterpillar', 'est'): 53.10,
    ('Barn', 'ref'): 61.74,
    ('Barn', 'est'): 48.50,
}
fsel = {
    ('Truck', 'ref'): 65.33,
    ('Truck', 'est'): 63.51,
    ('Ignatius', 'ref'): 83.91,
    ('Ignatius', 'est'): 84.50,
    ('Caterpillar', 'ref'): 46.44,
    ('Caterpillar', 'est'): 47.64,
    ('Barn', 'ref'): 54.37,
    ('Barn', 'est'): 48.28,
}
# anchors: none | anc | anc2 on the same final-pass depth (Table V)
anc = {
    ('Truck', 'est'): (64.46, 65.34, 64.42),
    ('Truck', 'ref'): (65.10, 66.21, 65.36),
    ('Ignatius', 'est'): (84.78, 84.77, 84.76),
    ('Ignatius', 'ref'): (84.31, 84.28, 84.26),
    ('Caterpillar', 'est'): (53.10, 56.36, 53.96),
    ('Caterpillar', 'ref'): (51.12, 54.19, 52.46),
    ('Barn', 'est'): (48.50, 50.20, 49.49),
    ('Barn', 'ref'): (61.74, 60.92, 60.54),
}
rows = [
    ('Fused SSIM kernel', [fssim[c] - ctl[c] for c in cols], True),
    ('Evidence anchor', [anc[c][1] - anc[c][0] for c in cols], True),
    ('Anchor + consensus evidence', [anc[c][2] - anc[c][0] for c in cols], False),
    ('Selective Adam (+ fused SSIM)', [fsel[c] - ctl[c] for c in cols], False),
    ('Longer growth (PGSR)', arm('grow'), False),
    ('Longer growth + abs. gradient', arm('growabs'), False),
    ('Mip-Splatting 3D filter', arm('mip'), False),
    ('DA3 depth as a third pull', arm('da3'), False),
    ('Appearance CNN (VastGaussian)', arm('app'), False),
    ('Local-PCA regulariser (PCAsplat)', arm('pca'), False),
    ('Ray-colour variance (AmbiSuR)', arm('ray'), False),
    ('2-sigma truncation (AmbiSuR)', arm('trunc'), False),
]
noise = {
    'Truck': 2.4,
    'Ignatius': 0.7,
    'Caterpillar': 2.0,
    'Barn': 12.7,
}  # measured run-to-run spread (unanchored Barn)
noise_anchored = {'Truck': 2.4, 'Ignatius': 0.7, 'Caterpillar': 2.0, 'Barn': 1.3}
D = np.array([r[1] for r in rows])
cmap = LinearSegmentedColormap.from_list('div', ['#d03b3b', '#f0efec', '#2a78d6'])
plt.rcParams.update(
    {
        'font.size': 7.5,
        'font.family': 'serif',
        'font.serif': ['Liberation Serif'],
        'mathtext.fontset': 'stix',
        'pdf.fonttype': 42,
    }
)  # Times metrics (TrueType, embeds cleanly), as the IEEE body text
fig, ax = plt.subplots(figsize=(7.1, 3.3))
# Colour marks only changes beyond the scene's measured noise: cells within it fade toward neutral, so a large
# within-noise swing (Barn, unanchored spread 12.7 F) does not read as a result. Text colour follows the cell's lightness.
rgb = np.zeros(D.shape + (3,))
inside = np.zeros(D.shape, bool)
for i in range(D.shape[0]):
    for j, (s_, p_) in enumerate(cols):
        v = D[i, j]
        inside[i, j] = np.isnan(v) or abs(v) < (noise_anchored if i in (1, 2) else noise)[s_]
        c = np.array(cmap((np.clip(0 if np.isnan(v) else v, -6, 6) + 6) / 12)[:3])
        rgb[i, j] = 0.3 * c + 0.7 * np.array(cmap(0.5)[:3]) if inside[i, j] else c
ax.imshow(rgb, aspect='auto')
for i, (name, vals, adopted) in enumerate(rows):
    for j, (s, p) in enumerate(cols):
        v = vals[j]
        if np.isnan(v):
            ax.text(j, i, '–', ha='center', va='center', color='#6b6b67')
            continue
        dark = rgb[i, j] @ [0.299, 0.587, 0.114] < 0.55
        ax.text(
            j,
            i,
            f'{v:+.1f}',
            ha='center',
            va='center',
            fontsize=7,
            color='white' if dark else ('#55554f' if inside[i, j] else '#1b1b1b'),
            fontweight='normal' if inside[i, j] else 'bold',
        )
ax.set_xticks(range(len(cols)))
ax.set_xticklabels([f'{s}\n{"ours" if p == "est" else "ref."}' for s, p in cols], fontsize=6.8)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([r[0] + (' (adopted)' if r[2] else '') for r in rows], fontsize=7)
for t, r in zip(ax.get_yticklabels(), rows):
    t.set_fontweight('bold' if r[2] else 'normal')
ax.xaxis.tick_top()
ax.tick_params(length=0)
for x in (1.5, 3.5, 5.5):
    ax.axvline(x, color='white', lw=2)
ax.axhline(1.5, color='#1b1b1b', lw=0.8)
for sp in ax.spines.values():
    sp.set_visible(False)
fig.tight_layout(pad=0.3)
fig.savefig('paper/figures/ablation_heatmap.pdf')
print(np.round(D, 1))
