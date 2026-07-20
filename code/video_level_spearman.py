#!/usr/bin/env python3
"""
video_level_spearman.py — Within-video temporal trend analysis (§3.5).

For each video, computes the Spearman correlation between normalised frame
position (0 → 1 within the session) and per-frame transport speed (mm s⁻¹),
yielding a per-video trend coefficient ρ. Tests whether the distribution of
per-video ρ values differs significantly from zero using a Wilcoxon signed-rank
test, avoiding pseudoreplication across frames.

Result reported in paper: 80 of 116 videos (69%) showed a positive
(accelerating) within-session trend; Wilcoxon p < 0.0001, mean ρ = +0.232 ± 0.424.
One video with only 2 annotated frames (1 speed interval) was excluded.

Input:
  coral_output/detail_points_v3_3d.csv — per-frame tracking data

Output:
  printed summary statistics and Wilcoxon test result
  figure: distribution of per-video Spearman ρ coefficients

Usage:
  python video_level_spearman.py

Paper reference: §3.5 (Speed acceleration over time)
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.patches import Patch
from scipy import stats
import json

rcParams['font.family'] = 'Hiragino Sans'
rcParams['axes.unicode_minus'] = False

OUT = '/Users/apple/coral_output'

df = pd.read_csv(f'{OUT}/detail_points.csv')
vid_to_ind = dict(zip(df['name'], df['ind_no']))

with open(f'{OUT}/video_anchors.json') as f:
    anc = json.load(f)
with open(f'{OUT}/mesh_anchors.json') as f:
    mesh_anc = json.load(f)
with open(f'{OUT}/scale_params.json') as f:
    scale_params = json.load(f)

ind_scale_list = {}
for vid, sp in scale_params.items():
    ind = sp.get('ind')
    if ind:
        ind_scale_list.setdefault(int(ind), []).append(sp['scale_mu_per_mm'])
ind_scale_med = {k: float(np.median(v)) for k, v in ind_scale_list.items()}

def get_scale(vid, ind):
    if vid in scale_params:
        return scale_params[vid]['scale_mu_per_mm']
    return ind_scale_med.get(int(ind), 12.0)

def estimate_mouth_z(ind, mouth_mx, mouth_my):
    z_vals = []
    for vid, info in anc.items():
        if vid_to_ind.get(vid) != ind:
            continue
        try:
            h = pd.read_csv(f'{OUT}/{vid}_heights.csv').dropna(subset=['mx','my','z'])
            h['d2'] = np.sqrt((h['mx']-mouth_mx)**2 + (h['my']-mouth_my)**2)
            z_vals.append(h.nsmallest(10,'d2')['z'].mean())
        except FileNotFoundError:
            continue
    return float(np.mean(z_vals)) if z_vals else None

mouth_mesh_per_ind = {}
for mesh_key, mesh_info in mesh_anc.items():
    ind = int(mesh_key.split('_')[0])
    mx, my = mesh_info['mouth_xy']
    z = estimate_mouth_z(ind, mx, my)
    if z is not None:
        mouth_mesh_per_ind[ind] = (mx, my, z)

def get_norm_traj(vid, ind, mouth_mesh):
    try:
        scale = get_scale(vid, ind)
        h = pd.read_csv(f'{OUT}/{vid}_heights.csv')
        sub = df[df['name'] == vid][['t_sec','speed_mm_s','cum_dist_mm']] \
                .rename(columns={'t_sec':'t'})
        h = h.merge(sub, on='t', how='inner').dropna(subset=['mx','my','z','cum_dist_mm'])
        if len(h) < 10:
            return None
        mx_m, my_m, z_m = mouth_mesh
        last = h.iloc[-1]
        d_rem_mesh = np.sqrt((last['mx']-mx_m)**2 +
                             (last['my']-my_m)**2 +
                             (last['z'] -z_m )**2)
        d_rem_mm  = d_rem_mesh / scale
        d_total   = last['cum_dist_mm'] + d_rem_mm
        if d_total <= 0:
            return None
        h = h.copy()
        h['norm_dist'] = h['cum_dist_mm'] / d_total * 100
        return h
    except Exception:
        return None

# ── 動画レベルρ計算 ──

results = []
for ind in range(1, 10):
    if ind not in mouth_mesh_per_ind:
        continue
    d_ind = df[df['ind_no'] == ind]
    mouth = mouth_mesh_per_ind[ind]

    for tilt in [0.0, 90.0]:
        videos = d_ind[d_ind['tilt_deg'] == tilt]['name'].unique()
        rhos, frame_ns = [], []

        for vid in sorted(videos):
            traj = get_norm_traj(vid, ind, mouth)
            if traj is None:
                continue
            sub = traj[['norm_dist','speed_mm_s']].dropna()
            if len(sub) < 10:
                continue
            rho, _ = stats.spearmanr(sub['norm_dist'], sub['speed_mm_s'])
            rhos.append(rho)
            frame_ns.append(len(sub))

        n_vid = len(rhos)
        if n_vid == 0:
            continue

        median_rho = float(np.median(rhos))
        mean_rho   = float(np.mean(rhos))
        pos_ratio  = sum(r > 0 for r in rhos) / n_vid

        # Wilcoxon signed-rank test (H0: median ρ = 0, 両側)
        p_wilcox = p_wilcox_1 = None
        if n_vid >= 2:
            try:
                _, p_wilcox   = stats.wilcoxon(rhos, alternative='two-sided')
                _, p_wilcox_1 = stats.wilcoxon(rhos, alternative='greater')
            except ValueError:
                p_wilcox = p_wilcox_1 = 1.0

        results.append({
            'ind': ind, 'tilt': int(tilt),
            'n_videos': n_vid,
            'median_rho': median_rho,
            'mean_rho': mean_rho,
            'rhos': rhos,
            'frame_ns': frame_ns,
            'p_wilcox': p_wilcox,
            'p_wilcox_1': p_wilcox_1,
            'pos_ratio': pos_ratio,
        })

# ── テキスト出力 ──

print("=" * 90)
print("動画レベルSpearman ρ × Wilcoxon signed-rank test（H0: 中央値ρ = 0）")
print("=" * 90)
print(f"{'個体':>3} {'傾き':>5} {'n動画':>5} {'中央値ρ':>8} {'平均ρ':>7} "
      f"{'正%':>5} {'p(両側)':>10} {'p(片側>0)':>11} {'判定':>5}")
print("-" * 90)

sig2_count = sig1_count = total_count = 0
for r in results:
    p2 = r['p_wilcox']
    p1 = r['p_wilcox_1']
    if p2 is not None:
        sig2 = '★' if p2 < 0.05 else 'n.s.'
        sig1 = '★' if p1 < 0.05 else 'n.s.'
        if p2 < 0.05: sig2_count += 1
        if p1 < 0.05: sig1_count += 1
        total_count += 1
        p2_str = f'{p2:.4f}'
        p1_str = f'{p1:.4f}'
    else:
        sig2 = sig1 = '—'
        p2_str = p1_str = '  —  '

    print(f"  {r['ind']:>2}  {r['tilt']:>4}°  {r['n_videos']:>4}   "
          f"{r['median_rho']:>+8.3f}  {r['mean_rho']:>+7.3f}  "
          f"{r['pos_ratio']:>4.0%}  {p2_str:>10}  {p1_str:>11}  {sig2:>5}")
    rho_str = ', '.join(f'{x:+.3f}' for x in r['rhos'])
    print(f"         ρ値: [{rho_str}]")

print("=" * 90)
print(f"有意（両側 p<0.05）: {sig2_count}/{total_count}  |  "
      f"有意（片側 p<0.05）: {sig1_count}/{total_count}")
print()

# フレームレベルとの比較サマリー
print("【参考】フレームレベルSpearman（元の分析）")
print("  有意: 13/18  ← 擬似反復あり")
print(f"【今回】動画レベルWilcoxon（両側）")
print(f"  有意: {sig2_count}/{total_count}  ← 擬似反復を解消した分析")
print(f"【今回】動画レベルWilcoxon（片側: ρ>0の方向検定）")
print(f"  有意: {sig1_count}/{total_count}")

# ── 可視化：ドットプロット ──

fig, axes = plt.subplots(2, 9, figsize=(18, 7), sharey=True)
fig.suptitle('動画レベル Spearman ρ の分布（各点=1動画）\n'
             'バー=中央値 / 色=Wilcoxon有意性（両側）', fontsize=12, y=1.01)

COLOR_SIG = '#43A047'   # 有意：緑
COLOR_NS  = '#E53935'   # 非有意：赤
COLOR_LOW = '#BBBBBB'   # n不足

for i, r in enumerate(results):
    row = 0 if r['tilt'] == 0 else 1
    col = r['ind'] - 1
    ax = axes[row][col]

    p2 = r['p_wilcox']
    if p2 is None:
        color = COLOR_LOW
    elif p2 < 0.05:
        color = COLOR_SIG
    else:
        color = COLOR_NS

    # 個別ρ値をjitterして表示
    xs = np.random.default_rng(42).uniform(-0.15, 0.15, len(r['rhos']))
    ax.scatter(xs, r['rhos'], color=color, s=45, alpha=0.8, zorder=3)

    # 中央値バー
    ax.hlines(r['median_rho'], -0.35, 0.35, colors='black', lw=2.5, zorder=4)

    # ゼロライン
    ax.axhline(0, color='gray', lw=0.8, ls='--', alpha=0.6)

    # p値テキスト
    if p2 is not None:
        p_str = f'p={p2:.3f}' if p2 >= 0.001 else f'p={p2:.2e}'
        ax.text(0, -0.52, p_str, ha='center', va='bottom', fontsize=6.5,
                color='black')

    ax.set_xlim(-0.5, 0.5)
    ax.set_ylim(-0.6, 0.6)
    ax.set_xticks([])
    ax.set_title(f'Ind {r["ind"]}\nn={r["n_videos"]}', fontsize=8)
    if col == 0:
        ax.set_ylabel(f'傾き {r["tilt"]}°\nSpearman ρ', fontsize=8)
    ax.grid(axis='y', alpha=0.2)

# 空パネルを非表示に
present_inds = {r['ind'] for r in results}
for tilt_row, tilt_val in enumerate([0, 90]):
    present_tilts = {r['ind'] for r in results if r['tilt'] == tilt_val}
    for col in range(9):
        ind = col + 1
        if ind not in present_tilts:
            axes[tilt_row][col].set_visible(False)

legend_items = [
    Patch(color=COLOR_SIG, label='Wilcoxon p<0.05（有意）'),
    Patch(color=COLOR_NS,  label='Wilcoxon p≥0.05（n.s.）'),
]
fig.legend(handles=legend_items, loc='lower center', ncol=2,
           fontsize=9, bbox_to_anchor=(0.5, -0.04))

plt.tight_layout()
out_path = f'{OUT}/video_level_rho_dotplot.png'
fig.savefig(out_path, dpi=150, bbox_inches='tight')
plt.close(fig)
print(f'\n図保存: {out_path}')
