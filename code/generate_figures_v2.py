#!/usr/bin/env python3
"""
generate_figures_v2.py — Generate all figures and tables for Takeuchi et al. (submitted).

Output directory: coral_output/Fig_260719/  (PDF + PNG for each figure)

Figures produced:
  Fig. 1   Study setup: aquarium, coral, citizen science protocol
  Fig. 2   Food particle group properties (mass, area, stress distributions)
  Fig. 3   Tilt effect on transport speed (0° vs. 90°, per individual)
  Fig. 4   Food mass and footprint area fixed-effects models
  Fig. 5   Mechanical stress (left) and CT surface slope (right) analyses
  Fig. 6   Citizen science survey results (satisfaction, NPS, open themes)
  Fig. S1  Sensitivity analysis: robustness to temporal segment number (N)

Tables produced:
  Table 1  Food particle group properties (mean ± SD)
  Table 2  Individual-level mean transport speeds and orientation direction

Input:
  coral_output/summary_v3.csv
  coral_output/detail_points_v3_3d.csv
  annotations_v3/*.json
  Survey Excel file (see SURVEY_XLSX path constant)

Usage:
  python generate_figures_v2.py

Note: Update path constants at the top of this file to match your environment.
Paper reference: all figures in §3 (Results)
"""
import os, json, math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Ellipse, Rectangle, FancyArrowPatch
from matplotlib.lines import Line2D
from scipy import stats
import statsmodels.formula.api as smf
import openpyxl
import warnings; warnings.filterwarnings('ignore')

SUMMARY_CSV     = "/Users/apple/coral_output/summary_v3.csv"
DETAIL_CSV      = "/Users/apple/coral_output/detail_points_v3_3d.csv"
ANNOTATIONS_DIR = "/Users/apple/coral_output/annotations_v3"
SURVEY_XLSX     = ("/Users/apple/Downloads/"
    "シチズンサイエンスプログラム『サンゴの好きを探し出せ！ EXPO EDITION』アンケート（回答）.xlsx")
OUT_DIR         = "/Users/apple/coral_output/Fig_260719"
FRAME_INTERVAL  = 15

os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.size': 10,
    'axes.spines.top': False, 'axes.spines.right': False,
})

C0    = "#2171B5"
C90   = "#CB181D"
CGRAY = "#636363"

def save_fig(fig, name):
    for ext in ('pdf', 'png'):
        fig.savefig(f"{OUT_DIR}/{name}.{ext}", dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  ✓ {name}")

# ── Load data ─────────────────────────────────────────────────────────
df  = pd.read_csv(SUMMARY_CSV)
dfd = pd.read_csv(DETAIL_CSV)

pi  = df.groupby(['ind_no','tilt_deg'])['avg_speed_mm_s'].mean().reset_index()
t0s  = pi[pi.tilt_deg==0 ].set_index('ind_no')['avg_speed_mm_s']
t90s = pi[pi.tilt_deg==90].set_index('ind_no')['avg_speed_mm_s']
com  = sorted(set(t0s.index) & set(t90s.index))

colors_video = df['tilt_deg'].map({0.0: C0, 90.0: C90})

# ── Load survey ───────────────────────────────────────────────────────
wb = openpyxl.load_workbook(SURVEY_XLSX, read_only=True, data_only=True)
ws = wb.active
survey_rows = list(ws.iter_rows(values_only=True))[1:]  # skip header
sat_col = [r[2] for r in survey_rows]
nps_col = [float(r[8]) for r in survey_rows if r[8] is not None]

print("Generating all figures and tables...")

# ═══════════════════════════════════════════════════════════════════════
# Fig. 1  —  Study design schematic
# ═══════════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(13, 5.5))
gs  = fig.add_gridspec(2, 3, height_ratios=[4, 1.2],
                        hspace=0.35, wspace=0.3,
                        left=0.04, right=0.97, top=0.90, bottom=0.05)
ax0   = fig.add_subplot(gs[0, 0])
ax90  = fig.add_subplot(gs[0, 1])
axset = fig.add_subplot(gs[0, 2])
axTL  = fig.add_subplot(gs[1, :])

def draw_coral(ax, angle_deg):
    ax.set_xlim(-2.0, 2.0); ax.set_ylim(-1.6, 1.9)
    ax.set_aspect('equal'); ax.axis('off')

    # Coral body
    ax.add_patch(Ellipse((0,0), 3.4, 2.5,
                         fc='#ECD9A3', ec='#8B6914', lw=1.8, zorder=1))
    # Ridges
    for r in [0.35, 0.55, 0.75, 0.95]:
        ax.add_patch(Ellipse((0,0), 3.4*r, 2.5*r,
                             fc='none', ec='#C4A96A', lw=0.6, alpha=0.7, zorder=2))
    # Oral slit
    ax.plot([-1.1, 1.1], [0, 0], color='#2C1000', lw=3.5,
            solid_capstyle='round', zorder=4)

    col = C0 if angle_deg == 0 else C90
    fw, fh = 0.38, 0.38  # square food particle for both conditions

    if angle_deg == 0:
        # 0°: food placed along axial extension of slit, distal to right endpoint (x=1.1)
        fx, fy = 1.38, -fh / 2
        food = Rectangle((fx, fy), fw, fh,
                         fc=col, ec='white', lw=1.2, zorder=5, alpha=0.9)
        ax.add_patch(food)
        # Arrow: food → right endpoint of slit (horizontal, pointing left)
        ax.annotate('', xy=(1.13, 0), xytext=(fx - 0.03, 0),
                    arrowprops=dict(arrowstyle='->', color=col, lw=1.8))
        # Dashed extension line from slit endpoint outward
        ax.plot([1.1, 1.35], [0, 0], color=col, lw=1.0, ls='--', alpha=0.5, zorder=3)
        ax.text(1.58 + fw/2, 0, 'food', va='center', fontsize=8, color=col, fontweight='bold')
        ax.text(-0.05, 0.18, '0°', color=col, fontsize=9, fontweight='bold')
    else:
        # 90°: food placed perpendicular to slit, above slit midpoint
        fx, fy = -fw / 2, 0.42
        food = Rectangle((fx, fy), fw, fh,
                         fc=col, ec='white', lw=1.2, zorder=5, alpha=0.9)
        ax.add_patch(food)
        # Arrow: food → slit midpoint (vertical, pointing down)
        ax.annotate('', xy=(0, 0.06), xytext=(0, fy - 0.03),
                    arrowprops=dict(arrowstyle='->', color=col, lw=1.8))
        ax.text(0.22, fy + fh/2, 'food', va='center', fontsize=8, color=col, fontweight='bold')
        # Angle arc indicator
        arc_r = 0.68
        theta = np.linspace(np.pi/2, 0, 50)
        ax.plot(arc_r*np.cos(theta), arc_r*np.sin(theta), color=col, lw=1.5)
        ax.text(0.50, 0.38, '90°', color=col, fontsize=9, fontweight='bold')

    label = '(a)  0° placement\n(along axial extension of slit)' if angle_deg == 0 \
            else '(b)  90° placement\n(perpendicular to slit, above)'
    ax.set_title(label, fontsize=10.5, color=col, fontweight='bold', pad=6)
    ax.text(1.15, -0.25, 'oral slit', va='center', fontsize=8, color='#2C1000')

draw_coral(ax0, 0)
draw_coral(ax90, 90)

# Setup panel
axset.set_xlim(0, 3); axset.set_ylim(0, 3.2); axset.axis('off')
axset.set_title('(c)  Recording setup', fontsize=10.5, pad=6)
# Container walls
for xy, w, h in [((0.4, 0.15), 2.2, 0.08), ((0.4, 0.15), 0.08, 2.0),
                 ((2.52, 0.15), 0.08, 2.0), ((0.4, 2.15), 2.2, 0.08)]:
    axset.add_patch(Rectangle(xy, w, h, fc='#AACCE8', ec='#5599BB', lw=1))
# Grid paper
axset.add_patch(Rectangle((0.48, 0.15), 2.12, 0.2, fc='#FFFDE0', ec='#CCCC99', lw=0.8))
axset.text(1.5, 0.25, '5 mm grid', ha='center', fontsize=7, color='#888')
# Water fill
axset.add_patch(Rectangle((0.48, 0.35), 2.12, 1.78, fc='#D6EAF8', alpha=0.5, zorder=0))
# Coral in water
axset.add_patch(Ellipse((1.5, 1.0), 1.4, 0.7, fc='#ECD9A3', ec='#8B6914', lw=1.5))
axset.plot([0.9, 1.4], [1.0, 1.0], color='#2C1000', lw=2)
# Smartphone above
axset.add_patch(Rectangle((1.1, 2.5), 0.8, 0.5, fc='#333', ec='#000', lw=1))
axset.add_patch(Rectangle((1.2, 2.55), 0.6, 0.35, fc='#87CEEB', ec='none'))
axset.annotate('', xy=(1.5, 2.25), xytext=(1.5, 2.5),
               arrowprops=dict(arrowstyle='->', color='#555', lw=1.2))
axset.text(2.62, 1.3, 'seawater', fontsize=7.5, color='#2E86C1', rotation=90, va='center')
axset.text(2.62, 0.5, 'coral', fontsize=7.5, color='#8B6914', rotation=90, va='center')
axset.text(1.5, 3.12, 'smartphone\n(recording, overhead)', ha='center', fontsize=7.5)

# Timeline
axTL.set_xlim(0, 23); axTL.set_ylim(-0.5, 2.0); axTL.axis('off')
axTL.axhline(0.8, color='#888', lw=2, xmin=0.02, xmax=0.98)
for i in range(21):
    x = 1 + i
    axTL.plot(x, 0.8, 'o', color='#2171B5', ms=6, zorder=3)
    t = i * 15
    axTL.text(x, 0.3, f'{t//60}:{t%60:02d}', ha='center', fontsize=6.5, color='#555')
axTL.text(0.2, 0.8, 'Start', ha='right', va='center', fontsize=8, color='#333')
axTL.text(21.8, 0.8, '5:00\nEnd', ha='left', va='center', fontsize=8, color='#333')
axTL.text(11, 1.5,
    '21 annotated frames per video session  (15-second intervals)',
    ha='center', fontsize=9, color='#333')

fig.suptitle('Fig. 1   Experimental design', fontsize=12, fontweight='bold')
save_fig(fig, 'fig1_study_design')

# ═══════════════════════════════════════════════════════════════════════
# Fig. 2  —  Annotation & 3D registration pipeline (vertical layout)
# ═══════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(11, 6.5), gridspec_kw={'width_ratios':[1,1]})
fig.suptitle('Fig. 2   Video annotation and 3D registration pipeline',
             fontsize=11, fontweight='bold', y=1.01)

left_steps = [
    ("① Raw video\n(1080p, 30 fps, ~5 min)", '#D6EAF8', '#2E86C1'),
    ("② 8-point circle fit\n→ coral radius (px)", '#D5F5E3', '#1E8449'),
    ("③ Automated blob detection\n(21 frames, threshold 200, 160 px)", '#D5F5E3', '#1E8449'),
    ("④ First-author review\n& manual correction", '#D5F5E3', '#1E8449'),
    ("⑤ 3-point slit annotation\n(centre + 2 endpoints)", '#D5F5E3', '#1E8449'),
]
right_steps = [
    ("⑥ Per-video scale\n(mm_per_px from circle fit)", '#FAD7A0', '#D35400'),
    ("⑦ CumulPath speed\n(total path / elapsed time)", '#FAD7A0', '#D35400'),
    ("⑧ CT affine transform\nscale → rotate → translate", '#FADBD8', '#C0392B'),
    ("⑨ height_mm + slope_deg\nper annotated frame", '#FADBD8', '#C0392B'),
]

bw, bh, gap = 2.8, 0.75, 0.38

for ax, step_list, title in [
    (axes[0], left_steps,  'Annotation pipeline'),
    (axes[1], right_steps, 'Speed & 3D registration'),
]:
    ax.set_xlim(0, 4); ax.set_ylim(0, len(step_list)*(bh+gap)+0.3); ax.axis('off')
    ax.set_title(title, fontsize=10, fontweight='bold', pad=8)
    n = len(step_list)
    for i, (label, fc, ec) in enumerate(step_list):
        y = (n-1-i)*(bh+gap) + 0.2
        ax.add_patch(Rectangle((0.6, y), bw, bh, fc=fc, ec=ec, lw=1.5, zorder=2))
        ax.text(2.0, y+bh/2, label, ha='center', va='center',
                fontsize=8.5, zorder=3, multialignment='center')
        if i < n-1:
            ax.annotate('', xy=(2.0, y-gap+0.02), xytext=(2.0, y-0.02),
                        arrowprops=dict(arrowstyle='->', color='#555', lw=1.3))

# Exclusion note on left panel
excl_y = (len(left_steps)-1-3)*(bh+gap) + 0.2 + bh/2
axes[0].text(0.35, excl_y,
    '38 frames\nexcluded\n(1.7%)',
    ha='center', va='center', fontsize=7.5, color='#7D3C98',
    bbox=dict(boxstyle='round,pad=0.3', fc='#F9F0FF', ec='#7D3C98', lw=1))
axes[0].annotate('', xy=(0.6, excl_y), xytext=(0.42, excl_y),
                 arrowprops=dict(arrowstyle='->', color='#7D3C98', lw=1))

# Arrow linking the two panels
fig.text(0.505, 0.5, '→', ha='center', va='center', fontsize=18, color='#555')

legend_els = [
    mpatches.Patch(fc='#D6EAF8', ec='#2E86C1', label='Input'),
    mpatches.Patch(fc='#D5F5E3', ec='#1E8449', label='Annotation'),
    mpatches.Patch(fc='#FAD7A0', ec='#D35400', label='Speed'),
    mpatches.Patch(fc='#FADBD8', ec='#C0392B', label='3D output'),
]
fig.legend(handles=legend_els, loc='lower center', fontsize=8.5,
           ncol=4, bbox_to_anchor=(0.5, -0.03))
plt.tight_layout()
save_fig(fig, 'fig2_pipeline')

# ═══════════════════════════════════════════════════════════════════════
# Fig. 3  —  0° vs 90° orientation effect
# ═══════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(5.5, 5.2))
d0  = df[df.tilt_deg==0 ]['avg_speed_mm_s'].values
d90 = df[df.tilt_deg==90]['avg_speed_mm_s'].values

bp = ax.boxplot([d0, d90], positions=[0,1], widths=0.38, patch_artist=True,
                medianprops=dict(color='white', lw=2.5),
                whiskerprops=dict(lw=1.2), capprops=dict(lw=1.2),
                flierprops=dict(marker='o', ms=3, alpha=0.4))
bp['boxes'][0].set_facecolor(C0);  bp['boxes'][0].set_alpha(0.72)
bp['boxes'][1].set_facecolor(C90); bp['boxes'][1].set_alpha(0.72)

np.random.seed(42)
for xp, vals, col in [(0, d0, C0), (1, d90, C90)]:
    jit = np.random.uniform(-0.13, 0.13, len(vals))
    ax.scatter(xp+jit, vals, color=col, s=22, alpha=0.45, zorder=3, edgecolors='none')

for ind in com:
    ax.plot([0,1], [t0s[ind], t90s[ind]], color='gray', lw=0.9, alpha=0.65, zorder=2)
    for xp, val in [(0, t0s[ind]), (1, t90s[ind])]:
        ax.scatter(xp, val, color='black', s=45, zorder=5)

ax.set_xticks([0,1])
ax.set_xticklabels(['0°\n(along slit axis)', '90°\n(perpendicular)'], fontsize=11)
ax.set_ylabel('Average transport speed (mm s⁻¹)', fontsize=11)
ax.set_title('Fig. 3  Effect of food placement angle', fontsize=10, pad=8)
ax.text(0.97, 0.97,
    'Mann-Whitney p = 0.0010\nWilcoxon p = 0.0078\nCohen\'s d = 1.376\n8 / 9 individuals',
    transform=ax.transAxes, ha='right', va='top', fontsize=8.5,
    bbox=dict(boxstyle='round', fc='white', alpha=0.85))
ax.set_ylim(bottom=0)

legend_els = [Line2D([0],[0], color='gray', lw=0.9, label='Individual (paired mean)'),
              Line2D([0],[0], marker='o', color='black', ms=6, ls='none', label='Individual mean')]
ax.legend(handles=legend_els, fontsize=8, loc='upper left')
plt.tight_layout()
save_fig(fig, 'fig3_orientation_effect')

# ═══════════════════════════════════════════════════════════════════════
# Fig. 4  —  Food morphology vs speed
# ═══════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8))
for ax, xcol, xlabel, rho, pstr, fe_coef, fe_p in [
    (axes[0], 'weight_g',     'Food mass (g)',
     -0.394, '< 0.0001', -0.139, '< 0.0001'),
    (axes[1], 'food_area_mm2','Footprint contact area (mm²)',
     -0.317,  '0.0005',  -0.000477, '0.0019'),
]:
    ax.scatter(df[xcol], df['avg_speed_mm_s'],
               c=colors_video, s=28, alpha=0.65, edgecolors='none')
    m = np.polyfit(df[xcol], df['avg_speed_mm_s'], 1)
    xr = np.linspace(df[xcol].min(), df[xcol].max(), 120)
    ax.plot(xr, np.polyval(m, xr), 'k--', lw=1.3, alpha=0.75)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel('Average transport speed (mm s⁻¹)', fontsize=11)
    ax.set_ylim(bottom=0)
    ax.text(0.97, 0.97,
        f'Spearman ρ = {rho:.3f}   p {pstr}\nFE model coef   p {fe_p}',
        transform=ax.transAxes, ha='right', va='top', fontsize=8.5,
        bbox=dict(boxstyle='round', fc='white', alpha=0.85))

axes[0].set_title('(a)  Food mass', fontsize=10)
axes[1].set_title('(b)  Footprint contact area', fontsize=10)
legend_els = [mpatches.Patch(fc=C0, label='0° (along slit)'),
              mpatches.Patch(fc=C90, label='90° (perpendicular)')]
axes[1].legend(handles=legend_els, fontsize=9, loc='lower left')
fig.suptitle('Fig. 4  Food morphology effects on transport speed', fontsize=11, y=1.01)
plt.tight_layout()
save_fig(fig, 'fig4_morphology_effects')

# ═══════════════════════════════════════════════════════════════════════
# Fig. 5  —  Alternative hypotheses (stress + slope)
# ═══════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8))

# (a) Stress vs speed
ax = axes[0]
ax.scatter(df['stress_Pa'], df['avg_speed_mm_s'],
           c=colors_video, s=28, alpha=0.65, edgecolors='none')
m = np.polyfit(df['stress_Pa'], df['avg_speed_mm_s'], 1)
xr = np.linspace(df['stress_Pa'].min(), df['stress_Pa'].max(), 120)
ax.plot(xr, np.polyval(m, xr), 'k--', lw=1.3, alpha=0.75)
ax.set_xlabel('Mechanical stress (Pa)', fontsize=11)
ax.set_ylabel('Average transport speed (mm s⁻¹)', fontsize=11)
ax.set_ylim(bottom=0)
ax.set_title('(a)  Mechanical stress vs speed', fontsize=10)
ax.text(0.97, 0.97, 'Spearman ρ = -0.078\np = 0.40  (n.s.)',
    transform=ax.transAxes, ha='right', va='top', fontsize=9,
    bbox=dict(boxstyle='round', fc='white', alpha=0.85))

# (b) Per-video mean slope by tilt — use video-level means to match §3.4
slope_per_vid = dfd.groupby('name')['slope_deg'].mean().rename('mean_slope').reset_index()
slope_per_vid = slope_per_vid.merge(df[['name','tilt_deg']], on='name')
sl0  = slope_per_vid[slope_per_vid.tilt_deg==0 ]['mean_slope'].dropna()
sl90 = slope_per_vid[slope_per_vid.tilt_deg==90]['mean_slope'].dropna()

ax = axes[1]
bins = np.linspace(10, 55, 25)
ax.hist(sl0,  bins=bins, color=C0,  alpha=0.65, label='0°',  density=False)
ax.hist(sl90, bins=bins, color=C90, alpha=0.65, label='90°', density=False)
ax.axvline(sl0.mean(),  color=C0,  lw=2.0, ls='--')
ax.axvline(sl90.mean(), color=C90, lw=2.0, ls='--')
ax.set_xlabel('CT surface slope — per-video mean (°)', fontsize=11)
ax.set_ylabel('Number of videos', fontsize=11)
ax.set_title('(b)  CT surface slope by placement angle', fontsize=10)
ax.text(0.97, 0.97,
    f'0°:  {sl0.mean():.1f} ± {sl0.std(ddof=1):.1f}°  (n={len(sl0)})\n'
    f'90°: {sl90.mean():.1f} ± {sl90.std(ddof=1):.1f}°  (n={len(sl90)})\n'
    f'Mann-Whitney  p = 0.973',
    transform=ax.transAxes, ha='right', va='top', fontsize=8.5,
    bbox=dict(boxstyle='round', fc='white', alpha=0.85))
ax.legend(fontsize=9, loc='upper left')

legend_els = [mpatches.Patch(fc=C0, label='0° (along slit)'),
              mpatches.Patch(fc=C90, label='90° (perpendicular)')]
axes[0].legend(handles=legend_els, fontsize=9, loc='lower right')
fig.suptitle('Fig. 5  Alternative hypotheses ruled out', fontsize=11, y=1.01)
plt.tight_layout()
save_fig(fig, 'fig5_alternative_hypotheses')

# ═══════════════════════════════════════════════════════════════════════
# Fig. 6  —  Citizen science survey
# ═══════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))

# (a) Satisfaction
from collections import Counter
sat_order  = ['満足','やや満足','どちらともいえない','やや不満','不満']
sat_en     = ['Satisfied','Somewhat\nsatisfied','Neutral','Somewhat\ndissatisfied','Dissatisfied']
sat_cols   = ['#2166AC','#6BAED6','#BDBDBD','#FC8D59','#D73027']
sat_cnt    = Counter(sat_col)
counts     = [sat_cnt.get(k, 0) for k in sat_order]
pcts       = [100*c/sum(counts) for c in counts]

bars = axes[0].bar(sat_en, pcts, color=sat_cols, edgecolor='white', lw=0.6, width=0.6)
for bar, pct, cnt in zip(bars, pcts, counts):
    if pct > 1.5:
        axes[0].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
                    f'{cnt}\n({pct:.1f}%)', ha='center', va='bottom', fontsize=8.5)
axes[0].set_ylabel('Respondents (%)', fontsize=10)
axes[0].set_ylim(0, 100)
axes[0].set_title(f'(a)  Overall satisfaction  (n = {sum(counts)})', fontsize=10)
axes[0].tick_params(axis='x', labelsize=8.5)

# (b) NPS distribution
promoters  = sum(1 for n in nps_col if n >= 9)
passives   = sum(1 for n in nps_col if 7 <= n <= 8)
detractors = sum(1 for n in nps_col if n <= 6)
tot        = len(nps_col)
nps_score  = 100*promoters/tot - 100*detractors/tot

nps_bar_colors = ['#D73027' if n <= 6 else ('#BDBDBD' if n <= 8 else '#2166AC')
                  for n in range(11)]
for score_val, col in zip(range(11), nps_bar_colors):
    cnt = sum(1 for n in nps_col if n == score_val)
    axes[1].bar(score_val, cnt, color=col, edgecolor='white', lw=0.5, width=0.8)

axes[1].set_xlabel('NPS score (0–10)', fontsize=10)
axes[1].set_ylabel('Number of respondents', fontsize=10)
axes[1].set_title(f'(b)  Net Promoter Score = +{nps_score:.1f}  (n = {tot})', fontsize=10)
axes[1].set_xticks(range(0, 11))
legend_els = [mpatches.Patch(fc='#2166AC', label=f'Promoters 9–10  ({promoters}, {100*promoters/tot:.1f}%)'),
              mpatches.Patch(fc='#BDBDBD', label=f'Passives 7–8  ({passives}, {100*passives/tot:.1f}%)'),
              mpatches.Patch(fc='#D73027', label=f'Detractors 0–6  ({detractors}, {100*detractors/tot:.1f}%)')]
axes[1].legend(handles=legend_els, fontsize=8.5, loc='upper left')
axes[1].text(0.97, 0.97, '"Excellent" tier\n(NPS > 50)',
    transform=axes[1].transAxes, ha='right', va='top', fontsize=8.5,
    bbox=dict(boxstyle='round', fc='#EAF4FB', ec='#2166AC', lw=1))

fig.suptitle('Fig. 6  Citizen science programme evaluation', fontsize=11, y=1.01)
plt.tight_layout()
save_fig(fig, 'fig6_citizen_science')

# ═══════════════════════════════════════════════════════════════════════
# Fig. 7  —  Within-video temporal acceleration (NEW)
# ═══════════════════════════════════════════════════════════════════════
# Compute normalised frame position within each video
dfd_sp = dfd.dropna(subset=['speed_mm_s']).copy()

def add_norm_pos(grp):
    grp = grp.sort_values('t_sec').reset_index(drop=True)
    n = len(grp)
    grp['norm_pos'] = grp.index / (n - 1) if n > 1 else 0.5
    return grp

dfd_sp = dfd_sp.groupby('name', group_keys=False).apply(add_norm_pos)
dfd_sp['half'] = np.where(dfd_sp['norm_pos'] <= 0.5, 'First half', 'Second half')

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8))

# (a) Scatter: normalised position vs speed
ax = axes[0]
ax.scatter(dfd_sp['norm_pos'], dfd_sp['speed_mm_s'],
           color=CGRAY, s=6, alpha=0.20, edgecolors='none', zorder=1)

# Regression line + CI
x  = dfd_sp['norm_pos'].values
y  = dfd_sp['speed_mm_s'].values
m, b = np.polyfit(x, y, 1)
xr = np.linspace(0, 1, 200)

# Bootstrap CI
np.random.seed(0)
boot_lines = []
for _ in range(500):
    idx = np.random.choice(len(x), len(x))
    mb  = np.polyfit(x[idx], y[idx], 1)
    boot_lines.append(np.polyval(mb, xr))
lo = np.percentile(boot_lines, 2.5, axis=0)
hi = np.percentile(boot_lines, 97.5, axis=0)
ax.fill_between(xr, lo, hi, color='#E74C3C', alpha=0.25, zorder=2)
ax.plot(xr, np.polyval([m, b], xr), color='#E74C3C', lw=2.0, zorder=3,
        label='Regression ± 95% CI')

ax.set_xlabel('Normalised frame position\n(0 = first frame, 1 = last frame)', fontsize=10)
ax.set_ylabel('Per-interval transport speed (mm s⁻¹)', fontsize=10)
ax.set_title('(a)  Speed vs temporal position within session', fontsize=10)
ax.set_xlim(-0.02, 1.02); ax.set_ylim(bottom=0)
ax.text(0.02, 0.97,
    f'Spearman ρ = +0.221\np < 0.0001\nn = {len(dfd_sp):,} observations',
    transform=ax.transAxes, ha='left', va='top', fontsize=8.5,
    bbox=dict(boxstyle='round', fc='white', alpha=0.85))
ax.legend(fontsize=8.5, loc='lower right')

# (b) First vs second half boxplot
ax = axes[1]
h1 = dfd_sp[dfd_sp.half=='First half']['speed_mm_s'].values
h2 = dfd_sp[dfd_sp.half=='Second half']['speed_mm_s'].values

bp = ax.boxplot([h1, h2], positions=[0, 1], widths=0.38, patch_artist=True,
                medianprops=dict(color='white', lw=2.5),
                whiskerprops=dict(lw=1.2), capprops=dict(lw=1.2),
                flierprops=dict(marker='o', ms=2.5, alpha=0.3))
bp['boxes'][0].set_facecolor('#6BAED6'); bp['boxes'][0].set_alpha(0.8)
bp['boxes'][1].set_facecolor('#CB181D'); bp['boxes'][1].set_alpha(0.8)

np.random.seed(42)
for xp, vals, col in [(0, h1, '#6BAED6'), (1, h2, '#CB181D')]:
    jit = np.random.uniform(-0.14, 0.14, len(vals))
    ax.scatter(xp+jit, vals, color=col, s=5, alpha=0.15, edgecolors='none')

ax.set_xticks([0, 1])
ax.set_xticklabels(['First half\n(frames 1–10)', 'Second half\n(frames 11–20)'], fontsize=10)
ax.set_ylabel('Per-interval transport speed (mm s⁻¹)', fontsize=10)
ax.set_title('(b)  First vs second half of session', fontsize=10)
ax.set_ylim(bottom=0)
_, p_mw7 = stats.mannwhitneyu(h1, h2, alternative='two-sided')
ax.text(0.97, 0.97,
    f'First half:  {h1.mean():.3f} mm s⁻¹\nSecond half: {h2.mean():.3f} mm s⁻¹\n'
    f'Mann-Whitney  p < 0.0001\n78 / 113 videos accelerate',
    transform=ax.transAxes, ha='right', va='top', fontsize=8.5,
    bbox=dict(boxstyle='round', fc='white', alpha=0.85))

fig.suptitle('Fig. 7  Within-session speed acceleration', fontsize=11, y=1.01)
plt.tight_layout()
save_fig(fig, 'fig7_temporal_acceleration')

# ═══════════════════════════════════════════════════════════════════════
# Fig. S1  —  Sensitivity analysis
# ═══════════════════════════════════════════════════════════════════════
def compute_speed_N(frames_dict, mm_per_px, N):
    step = 20 // N
    segs = []
    for k in range(N):
        i0, i1 = k*step, (k+1)*step
        if i0 in frames_dict and i1 in frames_dict:
            dx = frames_dict[i1][0]-frames_dict[i0][0]
            dy = frames_dict[i1][1]-frames_dict[i0][1]
            segs.append(math.hypot(dx,dy)*mm_per_px)
    if len(segs) < N//2: return None
    return sum(segs)/(len(segs)*step*FRAME_INTERVAL)

speeds_N = {5:{}, 10:{}, 20:{}}
for fname in sorted(os.listdir(ANNOTATIONS_DIR)):
    if not fname.endswith('.json'): continue
    name = fname[:-5]
    with open(os.path.join(ANNOTATIONS_DIR, fname)) as f:
        ann = json.load(f)
    mpp = ann.get('mm_per_px'); fd = ann.get('frame_data',{})
    if not mpp or not fd: continue
    frames = {int(k):(v['vx'],v['vy']) for k,v in fd.items()
              if not v.get('excluded',False)}
    for N in [5,10,20]:
        s = compute_speed_N(frames, mpp, N)
        if s is not None: speeds_N[N][name] = s

Ns_list, p_wcs, p_mws, ds_list = [], [], [], []
for N in [5,10,20]:
    sp = pd.Series(speeds_N[N], name='speed').reset_index()
    sp.columns = ['name','speed']
    mg = df[['name','ind_no','tilt_deg']].merge(sp, on='name')
    pi2 = mg.groupby(['ind_no','tilt_deg'])['speed'].mean().reset_index()
    tv0 = pi2[pi2.tilt_deg==0].set_index('ind_no')['speed']
    tv9 = pi2[pi2.tilt_deg==90].set_index('ind_no')['speed']
    com2 = sorted(set(tv0.index)&set(tv9.index))
    dv = (tv9[com2]-tv0[com2]).values
    _, pw = stats.wilcoxon(dv)
    _, pm = stats.mannwhitneyu(mg[mg.tilt_deg==90]['speed'],
                               mg[mg.tilt_deg==0]['speed'], alternative='two-sided')
    Ns_list.append(N); p_wcs.append(pw); p_mws.append(pm)
    ds_list.append(dv.mean()/dv.std(ddof=1))

# Main analysis stats
dv_m = (t90s[com] - t0s[com]).values
_, p_wc_m = stats.wilcoxon(dv_m)
d_main = dv_m.mean()/dv_m.std(ddof=1)

fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
xlabels = ['N = 5\n(4-min intervals)', 'N = 10\n(2-min intervals)',
           'N = 20\n(30-s intervals)', 'Main analysis\n(CumulPath)']
xpos = [0, 1, 2, 3.4]

axes[0].bar(xpos[:3], p_wcs,  color='#9ECAE1', width=0.5, label='Sensitivity')
axes[0].bar(xpos[3],  p_wc_m, color=C0,        width=0.5, label='Main (CumulPath)')
axes[0].axhline(0.05, color='red', lw=1.4, ls='--', label='α = 0.05')
axes[0].set_xticks(xpos); axes[0].set_xticklabels(xlabels, fontsize=9)
axes[0].set_ylabel('Wilcoxon signed-rank  p-value', fontsize=10)
axes[0].set_title('(a)  Orientation effect  p-value', fontsize=10)
axes[0].legend(fontsize=8.5)
axes[0].set_ylim(0, 0.065)

axes[1].bar(xpos[:3], ds_list, color='#9ECAE1', width=0.5)
axes[1].bar(xpos[3],  d_main,  color=C0,        width=0.5)
axes[1].axhline(0.8, color='orange', lw=1.4, ls='--', label="Large effect (d = 0.8)")
axes[1].set_xticks(xpos); axes[1].set_xticklabels(xlabels, fontsize=9)
axes[1].set_ylabel("Paired Cohen's d", fontsize=10)
axes[1].set_title('(b)  Orientation effect size', fontsize=10)
axes[1].legend(fontsize=8.5)

fig.suptitle('Fig. S1  Sensitivity analysis: orientation effect across interval structures',
             fontsize=11, y=1.01)
plt.tight_layout()
save_fig(fig, 'figS1_sensitivity')

# ═══════════════════════════════════════════════════════════════════════
# Table 1  —  Food particle groups
# ═══════════════════════════════════════════════════════════════════════
grp_s = df.groupby('group').agg(
    mass_mean=('weight_g','mean'), mass_sd=('weight_g','std'),
    area_mean=('food_area_mm2','mean'), area_sd=('food_area_mm2','std'),
    stress_mean=('stress_Pa','mean')
).round(3)

col_labels = ['Group','Material','Nominal dimensions (mm)',
              'Wet mass, mean ± SD (g)','Footprint area, mean ± SD (mm²)','Mean stress (Pa)']
materials  = {'A':'Squid only','B':'Squid + TiO₂','C':'Squid only'}
dimensions = {'A':'10 × 10 × 5','B':'10 × 10 × 5','C':'10 × 7 × 7'}

table_data = []
for grp in ['A','B','C']:
    r = grp_s.loc[grp]
    table_data.append([
        grp, materials[grp], dimensions[grp],
        f"{r.mass_mean:.3f} ± {r.mass_sd:.3f}",
        f"{r.area_mean:.1f} ± {r.area_sd:.1f}",
        f"{r.stress_mean:.1f}",
    ])

fig, ax = plt.subplots(figsize=(13, 2.4))
ax.axis('off')
tbl = ax.table(cellText=table_data, colLabels=col_labels,
               cellLoc='center', loc='center', bbox=[0,0,1,1])
tbl.auto_set_font_size(False); tbl.set_fontsize(9)
for (r,c), cell in tbl.get_celld().items():
    cell.set_linewidth(0.5)
    if r == 0:
        cell.set_facecolor('#2171B5'); cell.set_text_props(color='white', fontweight='bold')
    elif r % 2 == 0:
        cell.set_facecolor('#EAF2FB')
tbl.auto_set_column_width(list(range(len(col_labels))))
fig.suptitle('Table 1  Food particle groups', fontsize=11, fontweight='bold', y=1.05)
save_fig(fig, 'table1_food_groups')

# ═══════════════════════════════════════════════════════════════════════
# Table 2  —  Individual-level mean speeds
# ═══════════════════════════════════════════════════════════════════════
t2_cols = ['Individual','Coral radius (mm)',
           'Mean speed 0° (mm s⁻¹)','Mean speed 90° (mm s⁻¹)','90° > 0°?']
t2_data = []
for ind in range(1,10):
    sub = df[df.ind_no==ind]
    r   = sub['coral_radius_mm'].iloc[0]
    s0  = sub[sub.tilt_deg==0]['avg_speed_mm_s'].mean()
    s90 = sub[sub.tilt_deg==90]['avg_speed_mm_s'].mean()
    t2_data.append([f'Ind. {ind}', f'{r:.2f}',
                    f'{s0:.4f}', f'{s90:.4f}',
                    'Yes' if s90>s0 else 'No'])

fig, ax = plt.subplots(figsize=(10, 3.5))
ax.axis('off')
tbl = ax.table(cellText=t2_data, colLabels=t2_cols,
               cellLoc='center', loc='center', bbox=[0,0,1,1])
tbl.auto_set_font_size(False); tbl.set_fontsize(9.5)
for (r,c), cell in tbl.get_celld().items():
    cell.set_linewidth(0.5)
    if r == 0:
        cell.set_facecolor('#2171B5'); cell.set_text_props(color='white', fontweight='bold')
    elif r % 2 == 0:
        cell.set_facecolor('#EAF2FB')
    # Highlight the exception (Ind.2)
    if r == 2 and c >= 2:
        cell.set_facecolor('#FEF9E7')
tbl.auto_set_column_width(list(range(len(t2_cols))))
ax.text(0.5, -0.05,
    '*Coral radii from 8-point circle fit in pre-experiment calibration photograph.',
    transform=ax.transAxes, ha='center', fontsize=7.5, color='gray')
fig.suptitle('Table 2  Individual-level mean average transport speeds and orientation effect',
             fontsize=10.5, fontweight='bold', y=1.02)
save_fig(fig, 'table2_individual_speeds')

# ═══════════════════════════════════════════════════════════════════════
# Table S1  —  Full individual summary
# ═══════════════════════════════════════════════════════════════════════
ts1_cols = ['Individual','Radius (mm)','Sessions 0°','Sessions 90°','Total',
            'Speed 0° mean ± SD (mm s⁻¹)','Speed 90° mean ± SD (mm s⁻¹)']
ts1_data = []
ts1_rows = []
for ind in range(1,10):
    sub  = df[df.ind_no==ind]
    s0   = sub[sub.tilt_deg==0]['avg_speed_mm_s']
    s90  = sub[sub.tilt_deg==90]['avg_speed_mm_s']
    r    = sub['coral_radius_mm'].iloc[0]
    row  = [f'Ind. {ind}', f'{r:.2f}', len(s0), len(s90), len(sub),
            f'{s0.mean():.4f} ± {s0.std(ddof=1):.4f}' if len(s0)>1 else '—',
            f'{s90.mean():.4f} ± {s90.std(ddof=1):.4f}' if len(s90)>1 else '—']
    ts1_data.append(row)
    ts1_rows.append({'Individual':f'Ind. {ind}', 'Radius_mm':r,
                     'N_0deg':len(s0), 'N_90deg':len(s90), 'N_total':len(sub),
                     'Speed_0deg_mean':round(s0.mean(),4), 'Speed_0deg_sd':round(s0.std(ddof=1),4),
                     'Speed_90deg_mean':round(s90.mean(),4), 'Speed_90deg_sd':round(s90.std(ddof=1),4)})

fig, ax = plt.subplots(figsize=(14, 3.8))
ax.axis('off')
tbl = ax.table(cellText=ts1_data, colLabels=ts1_cols,
               cellLoc='center', loc='center', bbox=[0,0,1,1])
tbl.auto_set_font_size(False); tbl.set_fontsize(9)
for (r,c), cell in tbl.get_celld().items():
    cell.set_linewidth(0.5)
    if r == 0:
        cell.set_facecolor('#2171B5'); cell.set_text_props(color='white', fontweight='bold')
    elif r % 2 == 0:
        cell.set_facecolor('#EAF2FB')
tbl.auto_set_column_width(list(range(len(ts1_cols))))
fig.suptitle('Table S1  Per-individual summary', fontsize=10.5, fontweight='bold', y=1.02)
save_fig(fig, 'tableS1_individual_summary')
pd.DataFrame(ts1_rows).to_csv(f"{OUT_DIR}/tableS1_individual_summary.csv", index=False)
print("  ✓ tableS1_individual_summary.csv")

print(f"\nAll outputs → {OUT_DIR}/")
print(f"Files: {len(os.listdir(OUT_DIR))}")
