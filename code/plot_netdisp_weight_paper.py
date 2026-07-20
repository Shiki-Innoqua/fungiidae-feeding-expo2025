#!/usr/bin/env python3
"""
論文用：重さ × net displacement速度
左：生データ（A/B/C群色分け、0°/90°を形で区別）
右：個体差除去後（デミーン）+ FEモデル回帰直線
"""
import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
from matplotlib import rcParams
from scipy import stats
import statsmodels.formula.api as smf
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
    ['name','ind_no','tilt_deg','group','weight_g','food_area_mm2']
].dropna(subset=['tilt_deg'])
meta   = meta[meta['tilt_deg'].isin([0.0, 90.0])].reset_index(drop=True)

vid_results = []
for _, row in meta.iterrows():
    tpath = f'{OUT}/{row["name"]}_trajectory.csv'
    if not os.path.exists(tpath):
        continue
    traj = pd.read_csv(tpath).rename(columns={'time_sec': 't_sec'})
    traj = (traj[traj['detected'] == True]
            .dropna(subset=['cx_px', 'cy_px'])
            .sort_values('t_sec')
            .reset_index(drop=True))
    if len(traj) < 20:
        continue
    edges = np.linspace(traj['t_sec'].min(), traj['t_sec'].max(), N_INTERVALS + 1)
    speeds = []
    for i in range(N_INTERVALS):
        seg = traj[(traj['t_sec'] >= edges[i]) & (traj['t_sec'] < edges[i+1])]
        if len(seg) < MIN_FRAMES:
            continue
        net_px = np.hypot(
            seg['cx_px'].iloc[-1] - seg['cx_px'].iloc[0],
            seg['cy_px'].iloc[-1] - seg['cy_px'].iloc[0]
        )
        speeds.append(net_px * MM_PER_PX / (edges[i+1] - edges[i]))
    if len(speeds) < 3:
        continue
    vid_results.append({**row, 'speed_net': np.mean(speeds)})

res = pd.DataFrame(vid_results)
res['ind_label']     = 'Ind' + res['ind_no'].astype(int).astype(str)
res['ind_mean']      = res.groupby('ind_label')['speed_net'].transform('mean')
res['speed_demeaned'] = res['speed_net'] - res['ind_mean']

# ── 統計値 ──
rho_raw, p_raw = stats.spearmanr(res['weight_g'], res['speed_net'])
fit_fe = smf.ols("speed_net ~ weight_g + C(ind_label)", res).fit()
coef_w = fit_fe.params['weight_g']
p_fe   = fit_fe.pvalues['weight_g']

rho_dem, p_dem = stats.spearmanr(res['weight_g'], res['speed_demeaned'])

# ── 色・形の設定 ──
COLORS  = {'A': '#e05c5c', 'B': '#e8a020', 'C': '#3a9e5f'}
MARKERS = {0.0: 'o', 90.0: '^'}
LABELS  = {'A': 'A群（イカのみ・標準）',
           'B': 'B群（チタン入り・重い）',
           'C': 'C群（イカのみ・細長）'}
TILT_LABELS = {0.0: '0°', 90.0: '90°'}

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
fig.suptitle('重さ × net displacement速度', fontsize=13, y=1.01)

for ax_i, (ax, use_demeaned, title_suffix) in enumerate(zip(
    axes,
    [False, True],
    ['生データ', '個体差除去後（個体固定効果）']
)):
    y_col = 'speed_demeaned' if use_demeaned else 'speed_net'

    for tilt in [0.0, 90.0]:
        for g in ['A', 'B', 'C']:
            sub = res[(res['tilt_deg'] == tilt) & (res['group'] == g)]
            ax.scatter(
                sub['weight_g'], sub[y_col],
                c=COLORS[g], marker=MARKERS[tilt],
                s=55, alpha=0.75, linewidths=0.4,
                edgecolors='white', zorder=3
            )

    # 回帰直線（FEモデルの重さ係数を使用）
    x_line = np.linspace(res['weight_g'].min() - 0.01,
                         res['weight_g'].max() + 0.01, 200)
    # 効果量計算
    U_ab, _ = stats.mannwhitneyu(
        res[res['group']=='A']['speed_net'],
        res[res['group']=='B']['speed_net'],
        alternative='two-sided'
    )
    r_ab = abs(1 - 2*U_ab / (len(res[res['group']=='A']) * len(res[res['group']=='B'])))
    sd_speed = res['speed_net'].std()
    sd_weight = res['weight_g'].std()
    beta_std = coef_w * sd_weight / sd_speed  # 標準化係数

    if use_demeaned:
        y_line = coef_w * (x_line - res['weight_g'].mean())
        label_line = f'FE回帰直線\ncoef={coef_w:+.4f} mm/s/g\np={p_fe:.4f} ★'
        effect_text = (f'標準化係数 β={beta_std:.3f}\n'
                       f'（中程度の効果）')
    else:
        slope, intercept, *_ = stats.linregress(res['weight_g'], res['speed_net'])
        y_line = intercept + slope * x_line
        label_line = f'単純回帰直線\nSpearman ρ={rho_raw:+.3f}\np={p_raw:.4f} ★'
        effect_text = (f'効果量 r={r_ab:.2f}（A vs B）\n'
                       f'標準化係数 β={beta_std:.3f}')

    ax.plot(x_line, y_line, color='#333333', lw=2, ls='--',
            label=label_line, zorder=4)
    ax.axhline(0, color='gray', lw=0.7, ls=':', alpha=0.5)

    # 効果量テキストボックス
    ax.text(0.97, 0.03, effect_text,
            transform=ax.transAxes, ha='right', va='bottom', fontsize=8.5,
            bbox=dict(fc='#fffbe6', alpha=0.92, ec='#ccaa00', lw=1))

    ax.set_xlabel('重さ (g)', fontsize=11)
    ax.set_ylabel(
        'net displacement速度 (mm/s)' if not use_demeaned
        else 'デミーン net displacement速度 (mm/s)',
        fontsize=10
    )
    ax.set_title(title_suffix, fontsize=11)
    ax.tick_params(labelsize=9)
    ax.grid(alpha=0.18)

    # 凡例：グループ（色）
    group_handles = [
        mpatches.Patch(color=COLORS[g], label=LABELS[g])
        for g in ['A', 'B', 'C']
    ]
    # 凡例：傾き（形）
    tilt_handles = [
        mlines.Line2D([], [], color='gray', marker=MARKERS[t],
                      linestyle='None', ms=7, label=f'{TILT_LABELS[t]}配置')
        for t in [0.0, 90.0]
    ]
    first_legend = ax.legend(handles=group_handles,
                             loc='upper right', fontsize=8, title='食物グループ')
    ax.add_artist(first_legend)
    ax.legend(handles=tilt_handles + [
        mlines.Line2D([], [], color='#333', lw=2, ls='--', label=label_line)
    ], loc='upper left', fontsize=8, title='傾き・回帰')

fig.tight_layout()
out_path = f'{OUT}/netdisp_weight_paper.png'
fig.savefig(out_path, dpi=180, bbox_inches='tight')
print(f"保存: {out_path}")

# ── 数値サマリー ──
print(f"\n生データ  : Spearman ρ={rho_raw:+.3f}, p={p_raw:.4f}")
print(f"個体FEモデル: coef={coef_w:+.4f}, p={p_fe:.4f}")
print(f"デミーン後  : Spearman ρ={rho_dem:+.3f}, p={p_dem:.4f}")
print(f"\nグループ別中央値:")
print(res.groupby('group')['speed_net'].median().round(4))
