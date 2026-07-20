#!/usr/bin/env python3
"""
群情報（has_titanium）を加えた重回帰分析
  モデル比較：
    M0 (ベース)    : stress_Pa + slope_deg + tilt_deg + cum_dist_mm
    M1 (群追加)    : stress_Pa + has_titanium + slope_deg + tilt_deg + cum_dist_mm
    M2 (全属性)    : weight_g + food_area_mm2 + has_titanium + slope_deg + tilt_deg + cum_dist_mm
  + VIF チェック
  + 個体別 has_titanium 係数プロット
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

OUT = '/Users/apple/coral_output'

df = pd.read_csv(f'{OUT}/detail_points.csv')
df = df[df['speed_mm_s'].notna() & (df['speed_mm_s'] > 0)].copy()

# has_titanium フラグ（B群=1）
df['has_titanium'] = (df['group'] == 'B').astype(int)

INDS = sorted(df['ind_no'].unique())

# ── モデル式 ─────────────────────────────────────────
M0 = 'speed_mm_s ~ stress_Pa + slope_deg + tilt_deg + cum_dist_mm'
M1 = 'speed_mm_s ~ stress_Pa + has_titanium + slope_deg + tilt_deg + cum_dist_mm'
M2 = 'speed_mm_s ~ weight_g + food_area_mm2 + has_titanium + slope_deg + tilt_deg + cum_dist_mm'

# ── 個体別解析 ────────────────────────────────────────
rows = []
for ind in INDS:
    sub = df[df['ind_no'] == ind].dropna(
        subset=['speed_mm_s','stress_Pa','weight_g','food_area_mm2',
                'slope_deg','tilt_deg','cum_dist_mm'])

    for label, formula in [('M0', M0), ('M1', M1), ('M2', M2)]:
        try:
            res = smf.ols(formula, data=sub).fit()
            row = {'ind': int(ind), 'model': label,
                   'r2': res.rsquared, 'r2_adj': res.rsquared_adj,
                   'n': int(res.nobs), 'aic': res.aic}
            # has_titanium 係数
            if 'has_titanium' in res.params.index:
                row['b_titanium'] = res.params['has_titanium']
                row['p_titanium'] = res.pvalues['has_titanium']
                row['ci_lo']      = res.conf_int().loc['has_titanium', 0]
                row['ci_hi']      = res.conf_int().loc['has_titanium', 1]
            rows.append(row)
        except Exception as e:
            print(f'  ind{ind} {label} error: {e}')

results = pd.DataFrame(rows)
results.to_csv(f'{OUT}/group_regression_results.csv', index=False)

# ── VIF チェック（全データ）────────────────────────────
print('=== VIF（M1、全データ） ===')
vif_cols = ['stress_Pa','has_titanium','slope_deg','tilt_deg','cum_dist_mm']
X_vif = df[vif_cols].dropna().assign(const=1.0)
for i, col in enumerate(vif_cols):
    vif = variance_inflation_factor(X_vif.values, i)
    print(f'  {col:<20}: VIF = {vif:.2f}')

print()
print('=== VIF（M2、全データ） ===')
vif_cols2 = ['weight_g','food_area_mm2','has_titanium','slope_deg','tilt_deg','cum_dist_mm']
X_vif2 = df[vif_cols2].dropna().assign(const=1.0)
for i, col in enumerate(vif_cols2):
    vif = variance_inflation_factor(X_vif2.values, i)
    print(f'  {col:<20}: VIF = {vif:.2f}')

# ── モデル比較サマリー ─────────────────────────────────
print()
print('=== 個体別 R² 比較（M0 vs M1 vs M2） ===')
pivot = results.pivot_table(index='ind', columns='model', values='r2').round(4)
print(pivot.to_string())
print()
pivot_aic = results.pivot_table(index='ind', columns='model', values='aic').round(1)
print('=== AIC比較 ===')
print(pivot_aic.to_string())

# ── 可視化 ────────────────────────────────────────────
m1 = results[results['model'] == 'M1'].dropna(subset=['b_titanium']).sort_values('ind')
m0 = results[results['model'] == 'M0'].set_index('ind')
m2 = results[results['model'] == 'M2'].dropna(subset=['b_titanium']).set_index('ind')

fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
fig.suptitle('Effect of Titanium Content (Group B) on Coral Transport Speed\n'
             'Multiple regression controlling for stress, slope, tilt, cumulative distance',
             fontsize=12, fontweight='bold')

# ── (A) has_titanium 係数（個体別）──────────────────────
ax = axes[0]
ax.set_title('(A) Titanium effect coefficient\n(M1: controlling stress_Pa)',
             fontsize=10, fontweight='bold')

y_pos = np.arange(len(m1))
colors = []
for _, row in m1.iterrows():
    p = row['p_titanium']
    colors.append('#d4edda' if p < 0.001 else
                  ('#cce5ff' if p < 0.01 else
                   ('#fff3cd' if p < 0.05 else '#f8f9fa')))

bars = ax.barh(y_pos, m1['b_titanium'].values,
               xerr=np.array([(m1['b_titanium'].values - m1['ci_lo'].values),
                               (m1['ci_hi'].values - m1['b_titanium'].values)]),
               color=colors, edgecolor='#555', linewidth=0.8,
               capsize=4, error_kw={'elinewidth':1.2, 'ecolor':'#555'})

ax.set_yticks(y_pos)
ax.set_yticklabels([f'Ind. {int(r.ind)}' for _, r in m1.iterrows()], fontsize=9)
ax.axvline(0, color='black', lw=1.2, ls='--', alpha=0.6)
ax.set_xlabel('Coefficient (mm/s per titanium unit)', fontsize=9)

# p値ラベル
for i, (_, row) in enumerate(m1.iterrows()):
    p = row['p_titanium']
    sig = '***' if p<0.001 else ('**' if p<0.01 else ('*' if p<0.05 else 'ns'))
    col = '#155724' if p<0.001 else ('#004085' if p<0.01 else ('#856404' if p<0.05 else '#6c757d'))
    x_ann = row['ci_hi'] + 0.001
    ax.text(x_ann, i, sig, va='center', fontsize=9, fontweight='bold', color=col)

ax.set_xlim(m1['ci_lo'].min() - 0.01, m1['ci_hi'].max() + 0.025)

# 凡例
legend_patches = [
    mpatches.Patch(color='#d4edda', ec='#555', label='*** p<0.001'),
    mpatches.Patch(color='#cce5ff', ec='#555', label='**  p<0.01'),
    mpatches.Patch(color='#fff3cd', ec='#555', label='*   p<0.05'),
    mpatches.Patch(color='#f8f9fa', ec='#555', label='ns'),
]
ax.legend(handles=legend_patches, fontsize=7.5, loc='lower right')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# ── (B) R² 改善 M0→M1 ───────────────────────────────
ax2 = axes[1]
ax2.set_title('(B) R² improvement: M0 → M1\n(adding has_titanium)', fontsize=10, fontweight='bold')

r2_m0 = [m0.loc[int(r.ind), 'r2'] for _, r in m1.iterrows()]
r2_m1 = m1['r2'].values
delta  = np.array(r2_m1) - np.array(r2_m0)
ind_labels = [f'Ind. {int(r.ind)}' for _, r in m1.iterrows()]

bar_colors = ['#1565C0' if d > 0 else '#E53935' for d in delta]
ax2.barh(y_pos, delta, color=bar_colors, edgecolor='white', linewidth=0.5)
ax2.set_yticks(y_pos)
ax2.set_yticklabels(ind_labels, fontsize=9)
ax2.axvline(0, color='black', lw=1.2, ls='--', alpha=0.6)
ax2.set_xlabel('ΔR² (M1 − M0)', fontsize=9)

for i, d in enumerate(delta):
    col = '#1565C0' if d >= 0 else '#E53935'
    ax2.text(d + (0.001 if d >= 0 else -0.001),
             i, f'{d:+.4f}',
             va='center', ha='left' if d >= 0 else 'right',
             fontsize=8, color=col, fontweight='bold')

ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)

# ── (C) 群別速度分布（全個体プール）──────────────────────
ax3 = axes[2]
ax3.set_title('(C) Speed distribution by group\n(all individuals pooled)',
              fontsize=10, fontweight='bold')

group_order = ['A', 'B', 'C']
group_colors = {'A': '#1565C0', 'B': '#E67E22', 'C': '#8E44AD'}
group_labels_long = {
    'A': 'A  Squid only\n   std. size',
    'B': 'B  Squid + Ti\n   std. size (heavier)',
    'C': 'C  Squid only\n   small size (higher stress)'
}

data_for_box = [df[df['group']==g]['speed_mm_s'].values for g in group_order]
bp = ax3.boxplot(data_for_box, vert=True, patch_artist=True,
                 showfliers=False, widths=0.5,
                 medianprops=dict(color='white', linewidth=2))

for patch, g in zip(bp['boxes'], group_order):
    patch.set_facecolor(group_colors[g])
    patch.set_alpha(0.75)

# 平均値マーク
for i, g in enumerate(group_order):
    mn = df[df['group']==g]['speed_mm_s'].mean()
    ax3.scatter(i+1, mn, marker='D', color='white', s=30, zorder=5,
                edgecolors=group_colors[g], linewidths=1.5)

ax3.set_xticks([1,2,3])
ax3.set_xticklabels(['A\n(Squid only\nstd. size)',
                     'B\n(Squid+Ti\nheavier)',
                     'C\n(Squid only\nsmall size)'], fontsize=8.5)
ax3.set_ylabel('Transport speed (mm/s)', fontsize=9)

# 群間 t 検定
pairs = [('A','B',1,2), ('B','C',2,3), ('A','C',1,3)]
y_max = df['speed_mm_s'].quantile(0.95)
offsets = [0.02, 0.02, 0.06]
for (g1,g2,x1,x2), off in zip(pairs, offsets):
    d1 = df[df['group']==g1]['speed_mm_s']
    d2 = df[df['group']==g2]['speed_mm_s']
    _, p = stats.ttest_ind(d1, d2, equal_var=False)
    sig = '***' if p<0.001 else ('**' if p<0.01 else ('*' if p<0.05 else 'ns'))
    y = y_max + off
    ax3.plot([x1, x1, x2, x2], [y-0.005, y, y, y-0.005], color='#333', lw=1)
    ax3.text((x1+x2)/2, y+0.001, sig, ha='center', fontsize=9, fontweight='bold')

ax3.set_ylim(bottom=0)
ax3.spines['top'].set_visible(False)
ax3.spines['right'].set_visible(False)

plt.tight_layout()
out_path = f'{OUT}/group_titanium_regression.png'
fig.savefig(out_path, dpi=150, bbox_inches='tight')
plt.close()
print(f'\n保存: {out_path}')
