#!/usr/bin/env python3
"""
Supplementary figures:
  Sup.Fig.S1  Citizen Science Protocol  (A) venue  (B) child experimenting
  Sup.Fig.S2  3D Tracking Pipeline      (A) coral+grid  (B) CT  (C) registration
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import numpy as np
import warnings
warnings.filterwarnings('ignore')

OUT = '/Users/apple/coral_output'
BG  = '#FAFBFC'

# ══════════════════════════════════════════════════════════════════
# Sup.Fig.S1  —  Citizen Science Protocol
# ══════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(14, 7))
fig.patch.set_facecolor(BG)
fig.suptitle(
    'Supplementary Figure S1  |  Citizen Science Protocol at EXPO 2025 Osaka',
    fontsize=13, fontweight='bold', color='#1A237E', y=1.01
)

panels = [
    ('/tmp/IMG_6522.jpg',
     '(A)',
     'Event venue overview',
     'Participants (children and guardians) attending the briefing session\n'
     'inside the EXPO 2025 Osaka pavilion. The large curved screen displays\n'
     'the experimental protocol. Approximately 50 participants per session.',
     '#2E7D32'),
    ('/tmp/IMG_8754.jpg',
     '(B)',
     'Citizen-led data collection',
     'A participant films a Fungiidae coral specimen placed on a\n'
     'measurement grid inside a transparent container. Smartphone\n'
     'video recording was the primary data collection method.',
     '#1565C0'),
]

for ax, (path, label, title, caption, col) in zip(axes, panels):
    img = mpimg.imread(path)
    ax.imshow(img, aspect='auto')
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(col); sp.set_linewidth(3)

    # panel label top-left
    ax.text(0.02, 0.97, label, transform=ax.transAxes,
            fontsize=16, fontweight='bold', color='white', va='top',
            bbox=dict(fc=col, alpha=0.85, pad=4, ec='none',
                      boxstyle='round,pad=0.3'))

    # title below image
    ax.set_title(title, fontsize=11, fontweight='bold',
                 color=col, pad=8)

    # caption below title
    ax.text(0.5, -0.04, caption,
            transform=ax.transAxes, ha='center', va='top',
            fontsize=9, color='#444', linespacing=1.5,
            style='italic')

plt.subplots_adjust(wspace=0.06, bottom=0.22)

p_s1 = f'{OUT}/sup_fig_s1_citizen_science.png'
fig.savefig(p_s1, dpi=200, bbox_inches='tight', facecolor=BG)
plt.close()
print(f'S1 saved: {p_s1}')


# ══════════════════════════════════════════════════════════════════
# Sup.Fig.S2  —  3D Tracking Pipeline Detail
# ══════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(18, 7))
fig.patch.set_facecolor(BG)
fig.suptitle(
    'Supplementary Figure S2  |  3D Tracking Pipeline: from coral specimen to trajectory',
    fontsize=13, fontweight='bold', color='#1A237E', y=1.01
)

# 3 panels: widths roughly 1 : 1.1 : 1.6 (registration_check is wide)
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.1, 1.6],
                      wspace=0.06, left=0.02, right=0.98,
                      top=0.92, bottom=0.20)

panels_s2 = [
    ('/tmp/8_13②A群_5_写真.jpg',
     '(A)',
     'Scale calibration',
     'Top-down photograph of a Fungiidae coral specimen\n'
     'placed on a millimetre-grid sheet inside the experimental\n'
     'container. Used for pixel-to-mm scale calibration via\n'
     'circle fitting to the coral ellipse.',
     '#6A1B9A',
     False),
    ('/Users/apple/Downloads/9_ct_final.jpg',
     '(B)',
     'CT-derived 3D surface mesh',
     'Cross-sectional CT profile of the coral specimen with\n'
     'annotated surface slope measurements (L_Edge → R_Edge).\n'
     'The 3D mesh provides height (Z) and local slope (slope_deg)\n'
     'at each food-particle position.',
     '#00838F',
     True),    # rotate 180°
    ('/Users/apple/coral_output/8 10①A群_2_動画_registration_check.png',
     '(C)',
     'Video frame + 3D mesh registration',
     'Left: raw video frame with detected food-particle trajectory (pink/red dots),\n'
     'coral ellipse boundary (cyan), and septa anchor point (yellow star).\n'
     'Right: the same trajectory mapped onto the height-coloured 3D surface mesh\n'
     'after rotation–scale registration. This step yields speed_mm_s, slope_deg,\n'
     'and cumulative distance (cum_dist_mm) for each tracking point.',
     '#BF360C',
     False),
]

for i, (path, label, title, caption, col, rot180) in enumerate(panels_s2):
    ax = fig.add_subplot(gs[i])
    img = mpimg.imread(path)
    if rot180:
        img = np.rot90(img, 2)
    ax.imshow(img, aspect='auto')
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(col); sp.set_linewidth(3)

    ax.text(0.02, 0.97, label, transform=ax.transAxes,
            fontsize=16, fontweight='bold', color='white', va='top',
            bbox=dict(fc=col, alpha=0.85, pad=4, ec='none',
                      boxstyle='round,pad=0.3'))

    ax.set_title(title, fontsize=10.5, fontweight='bold', color=col, pad=8)

    ax.text(0.5, -0.04, caption,
            transform=ax.transAxes, ha='center', va='top',
            fontsize=8.5, color='#444', linespacing=1.5,
            style='italic')

p_s2 = f'{OUT}/sup_fig_s2_tracking_pipeline.png'
fig.savefig(p_s2, dpi=200, bbox_inches='tight', facecolor=BG)
plt.close()
print(f'S2 saved: {p_s2}')
