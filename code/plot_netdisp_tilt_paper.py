#!/usr/bin/env python3
"""
論文用：0° vs 90° net displacement速度比較
左：全動画の箱ひげ図（生データ）
右：個体別平均のペアプロット（各個体を線で繋ぐ）
"""
import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

rcParams['font.family'] = 'Hiragino Sans'
rcParams['axes.unicode_minus'] = False

OUT        = '/Users/apple/coral_output'
MM_PER_PX  = 0.04865
N_INTERVALS = 11
MIN_FRAMES  = 5

# ── net displacement 計算 ──
df_all = pd.read_csv(f'{OUT}/detail_points.csv')
meta   = df_all.drop_duplicates('name')[
    ['name','ind_no','tilt_deg','group','weight_g']
].dropna(subset=['tilt_deg'])
meta   = meta[meta['tilt_deg'].isin([0.0, 90.0])].reset_index(drop=True)

results = []
for _, row in meta.iterrows():
    tpath = f'{OUT}/{row["name"]}_trajectory.csv'
    if not os.path.exists(tpath): continue
    traj = pd.read_csv(tpath).rename(columns={'time_sec':'t_sec'})
    traj = (traj[traj['detected']==True]
            .dropna(subset=['cx_px','cy_px'])
            .sort_values('t_sec').reset_index(drop=True))
    if len(traj) < 20: continue
    edges = np.linspace(traj['t_sec'].min(), traj['t_sec'].max(), N_INTERVALS+1)
    speeds = []
    for i in range(N_INTERVALS):
        seg = traj[(traj['t_sec']>=edges[i])&(traj['t_sec']<edges[i+1])]
        if len(seg) < MIN_FRAMES: continue
        net_px = np.hypot(seg['cx_px'].iloc[-1]-seg['cx_px'].iloc[0],
                          seg['cy_px'].iloc[-1]-seg['cy_px'].iloc[0])
        speeds.append(net_px * MM_PER_PX / (edges[i+1]-edges[i]))
    if len(speeds) < 3: continue
    results.append({**row, 'speed_net': np.mean(speeds)})

res = pd.DataFrame(results)

# 個体別平均
ind_mean = (res.groupby(['ind_no','tilt_deg'])['speed_net']
              .mean().reset_index()
              .rename(columns={'speed_net':'mean_speed'}))

# 統計検定
d0  = res[res['tilt_deg']==0.0]['speed_net']
d90 = res[res['tilt_deg']==90.0]['speed_net']
U_mw, p_mw = stats.mannwhitneyu(d90, d0, alternative='two-sided')
r_rb = abs(1 - 2*U_mw / (len(d90)*len(d0)))

# 個体別平均のWilcoxon符号順位検定
paired = ind_mean.pivot(index='ind_no', columns='tilt_deg', values='mean_speed').dropna()
_, p_wx = stats.wilcoxon(paired[90.0], paired[0.0])
diff = paired[90.0] - paired[0.0]
d_cohen = diff.mean() / diff.std()

# ── 描画 ──
COLORS = {0.0: '#1a7abf', 90.0: '#e05c5c'}
IND_COLORS = plt.cm.tab10(np.linspace(0, 0.9, 9))

fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))
fig.suptitle('置き位置（0° vs 90°）× net displacement速度', fontsize=13, y=1.01)

# ── 左：箱ひげ図（全動画） ──
ax = axes[0]
data = [d0.values, d90.values]
bp = ax.boxplot(data, positions=[1, 2], patch_artist=True,
                widths=0.45, medianprops=dict(color='black', lw=2.5))
for patch, color in zip(bp['boxes'], [COLORS[0.0], COLORS[90.0]]):
    patch.set_facecolor(color)
    patch.set_alpha(0.55)
for i, (d, pos, color) in enumerate(zip(data, [1,2], [COLORS[0.0], COLORS[90.0]])):
    ax.scatter(np.random.normal(pos, 0.07, len(d)), d,
               color=color, s=22, alpha=0.55, zorder=4)

ax.set_xticks([1, 2])
ax.set_xticklabels([f'0°配置\n(n={len(d0)}動画)', f'90°配置\n(n={len(d90)}動画)'], fontsize=10)
ax.set_ylabel('net displacement速度 (mm/s)', fontsize=10)
ax.set_title(f'全動画\nMann-Whitney p={p_mw:.4f} ★', fontsize=10)
ax.grid(alpha=0.2, axis='y')

# 効果量テキストボックス（左下）
ax.text(0.03, 0.97,
        f'効果量 r={abs(r_rb):.2f}（中程度）',
        transform=ax.transAxes, ha='left', va='top', fontsize=8.5,
        bbox=dict(fc='#fffbe6', alpha=0.92, ec='#ccaa00', lw=1))

# ── 右：個体別ペアプロット ──
ax = axes[1]
for idx, (ind, row) in enumerate(paired.iterrows()):
    color = IND_COLORS[idx]
    direction_up = row[90.0] > row[0.0]
    ax.plot([1, 2], [row[0.0], row[90.0]],
            'o-', color=color, lw=2, ms=9, alpha=0.85,
            zorder=3)
    ax.text(2.08, row[90.0], f'Ind{int(ind)}',
            va='center', fontsize=8, color=color)

# 平均値を太線で重ねる
mean_0  = paired[0.0].mean()
mean_90 = paired[90.0].mean()
ax.plot([1, 2], [mean_0, mean_90], 'k-', lw=3.5, alpha=0.5,
        zorder=5, label=f'9個体平均')
ax.plot([1, 2], [mean_0, mean_90], 'wo', ms=10, zorder=6)
ax.plot([1, 2], [mean_0, mean_90], 'ko', ms=10, zorder=7,
        fillstyle='none', lw=2)

ax.set_xticks([1, 2])
ax.set_xticklabels(['0°配置', '90°配置'], fontsize=11)
ax.set_ylabel('個体別平均 net displacement速度 (mm/s)', fontsize=10)
n_up = (paired[90.0] > paired[0.0]).sum()
ax.set_title(f'個体別平均（n=9個体）\nWilcoxon p={p_wx:.4f}  |  {n_up}/9個体で90°↑', fontsize=10)
ax.set_xlim(0.7, 2.5)
ax.grid(alpha=0.2, axis='y')
ax.legend(fontsize=9, loc='lower right')

# 効果量テキストボックス
ax.text(0.03, 0.97,
        f"Cohen's d={d_cohen:.2f}（大きい効果）",
        transform=ax.transAxes, ha='left', va='top', fontsize=8.5,
        bbox=dict(fc='#fffbe6', alpha=0.92, ec='#ccaa00', lw=1))

fig.tight_layout()
out_path = f'{OUT}/netdisp_tilt_paper.png'
fig.savefig(out_path, dpi=180, bbox_inches='tight')
print(f"保存: {out_path}")
print(f"\nMann-Whitney (全動画): p={p_mw:.4f}")
print(f"Wilcoxon (個体別平均, n=9): p={p_wx:.4f}")
print(f"90°>0°の個体数: {n_up}/9")
print(f"\n個体別平均:")
print(paired.round(4))
