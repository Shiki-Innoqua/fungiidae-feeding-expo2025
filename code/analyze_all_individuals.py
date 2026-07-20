#!/usr/bin/env python3
"""
全個体（ind_no 1-9）の4部構成統計分析
① ペアプロット  ② t検定（0°vs90°）  ③ 相関行列  ④ 重回帰
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
from scipy import stats
import statsmodels.formula.api as smf
import warnings
warnings.filterwarnings('ignore')

OUT = '/Users/apple/coral_output'
df = pd.read_csv(f'{OUT}/detail_points.csv')
df = df[df['speed_mm_s'].notna() & (df['speed_mm_s'] > 0)].copy()

CONT_VARS   = ['speed_mm_s', 'weight_g', 'stress_Pa', 'slope_deg', 'cum_dist_mm']
CORR_PAIRS  = [
    ('weight_g',    'speed_mm_s'),
    ('stress_Pa',   'speed_mm_s'),
    ('slope_deg',   'speed_mm_s'),
    ('cum_dist_mm', 'speed_mm_s'),
    ('weight_g',    'slope_deg'),
    ('stress_Pa',   'slope_deg'),
]
REG_FORMULA = 'speed_mm_s ~ weight_g + stress_Pa + slope_deg + tilt_deg + cum_dist_mm'

summary_rows = []

for ind in sorted(df['ind_no'].unique()):
    d = df[df['ind_no'] == ind].copy()
    n = len(d)
    print(f'\n{"="*60}')
    print(f'個体 {int(ind)}  (n={n}点)')
    print(f'{"="*60}')

    # ─────────────────────────────────────────
    # ① ペアプロット
    # ─────────────────────────────────────────
    dp = d[CONT_VARS + ['tilt_deg']].dropna(subset=CONT_VARS)
    if len(dp) >= 5:
        hue_col = 'tilt_deg' if dp['tilt_deg'].nunique() > 1 else None
        fig = sns.pairplot(dp, vars=CONT_VARS, hue=hue_col,
                           diag_kind='kde', plot_kws={'alpha': 0.3, 's': 10})
        fig.figure.suptitle(f'Individual {int(ind)}  (n={len(dp)})', y=1.02)
        path = f'{OUT}/ind{int(ind)}_pairplot.png'
        fig.savefig(path, dpi=110, bbox_inches='tight')
        plt.close('all')
        print(f'① pairplot → {path}')

    # ─────────────────────────────────────────
    # ② t検定: tilt_deg 0° vs 90°
    # ─────────────────────────────────────────
    g0  = d[d['tilt_deg'] == 0.0]['speed_mm_s'].dropna()
    g90 = d[d['tilt_deg'] == 90.0]['speed_mm_s'].dropna()
    print(f'\n② t検定 (速さ: 0° vs 90°):')
    t_sig = t_p = t_diff = None
    if len(g0) >= 2 and len(g90) >= 2:
        t, p = stats.ttest_ind(g0, g90)
        t_sig = '***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else 'ns'))
        t_p, t_diff = p, g90.mean() - g0.mean()
        print(f'   0°  n={len(g0):4d}  mean={g0.mean():.4f} mm/s  SD={g0.std():.4f}')
        print(f'   90° n={len(g90):4d}  mean={g90.mean():.4f} mm/s  SD={g90.std():.4f}')
        print(f'   差(90°-0°)={t_diff:+.4f}  t={t:.3f}, p={p:.2e}  {t_sig}')
    else:
        print(f'   データ不足 (0°: n={len(g0)}, 90°: n={len(g90)})')

    # ─────────────────────────────────────────
    # ③ 相関行列
    # ─────────────────────────────────────────
    print(f'\n③ Pearson相関:')
    corr_results = {}
    for x, y in CORR_PAIRS:
        sub = d[[x, y]].dropna()
        if len(sub) >= 5:
            r, p = stats.pearsonr(sub[x], sub[y])
            sig = '***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else 'ns'))
            print(f'   {x:<15} × {y:<15}: r={r:+.3f}, p={p:.3e}  {sig}  (n={len(sub)})')
            corr_results[f'{x}_x_{y}'] = (r, p, sig)
        else:
            print(f'   {x:<15} × {y:<15}: データ不足 (n={len(sub)})')

    # ─────────────────────────────────────────
    # ④ 重回帰
    # ─────────────────────────────────────────
    print(f'\n④ 重回帰: {REG_FORMULA}')
    reg_vars = ['speed_mm_s', 'weight_g', 'stress_Pa', 'slope_deg', 'tilt_deg', 'cum_dist_mm']
    dreg = d[reg_vars].dropna()
    r2 = None
    if len(dreg) >= 10 and dreg['tilt_deg'].nunique() > 1:
        try:
            model = smf.ols(REG_FORMULA, data=dreg).fit()
            r2 = model.rsquared
            print(f'   R² = {r2:.4f}   adj-R² = {model.rsquared_adj:.4f}   n={len(dreg)}')
            print(f'   {"変数":<15} {"係数":>10}  {"p値":>10}  {"有意"}')
            for var in ['Intercept', 'weight_g', 'stress_Pa', 'slope_deg', 'tilt_deg', 'cum_dist_mm']:
                if var not in model.params:
                    continue
                coef = model.params[var]
                p    = model.pvalues[var]
                sig  = '***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else 'ns'))
                print(f'   {var:<15} {coef:>10.5f}  {p:>10.3e}  {sig}')

            # 回帰プロット（説明変数ごとの偏回帰）
            plot_vars = ['weight_g', 'stress_Pa', 'slope_deg', 'tilt_deg', 'cum_dist_mm']
            fig, axes = plt.subplots(1, len(plot_vars), figsize=(4*len(plot_vars), 4))
            fig.suptitle(f'Individual {int(ind)} — Regression  R²={r2:.3f}', fontsize=12)
            for ax, xvar in zip(axes, plot_vars):
                ax.scatter(dreg[xvar], dreg['speed_mm_s'], alpha=0.25, s=8, color='steelblue')
                m, b = np.polyfit(dreg[xvar], dreg['speed_mm_s'], 1)
                xs = np.linspace(dreg[xvar].min(), dreg[xvar].max(), 100)
                ax.plot(xs, m*xs + b, color='tomato', lw=1.5)
                ax.set_xlabel(xvar, fontsize=9)
                ax.set_ylabel('speed_mm_s', fontsize=9)
                coef = model.params.get(xvar, 0)
                pv   = model.pvalues.get(xvar, 1)
                sig  = '***' if pv < 0.001 else ('**' if pv < 0.01 else ('*' if pv < 0.05 else 'ns'))
                ax.set_title(f'coef={coef:.4f} {sig}', fontsize=9)
            plt.tight_layout()
            rpath = f'{OUT}/ind{int(ind)}_regression.png'
            fig.savefig(rpath, dpi=110, bbox_inches='tight')
            plt.close('all')
            print(f'   → {rpath}')
        except Exception as e:
            print(f'   エラー: {e}')
    else:
        print(f'   データ不足 (n={len(dreg)}, tilt種類={dreg["tilt_deg"].nunique()})')

    summary_rows.append({
        'ind_no':              int(ind),
        'n_points':            n,
        'speed_mean':          d['speed_mm_s'].mean(),
        'speed_std':           d['speed_mm_s'].std(),
        'ttest_p':             t_p,
        'ttest_sig':           t_sig,
        'speed_diff_90m0':     t_diff,
        'r_weight_speed':      corr_results.get('weight_g_x_speed_mm_s',  (None,))[0],
        'r_stress_speed':      corr_results.get('stress_Pa_x_speed_mm_s', (None,))[0],
        'r_slope_speed':       corr_results.get('slope_deg_x_speed_mm_s', (None,))[0],
        'r_cumdist_speed':     corr_results.get('cum_dist_mm_x_speed_mm_s',(None,))[0],
        'regression_r2':       r2,
    })

# ─────────────────────────────────────────
# 全個体サマリー
# ─────────────────────────────────────────
print(f'\n{"="*60}')
print('全個体サマリー')
print(f'{"="*60}')
sdf = pd.DataFrame(summary_rows)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 120)
print(sdf.to_string(index=False))
sdf.to_csv(f'{OUT}/all_individuals_analysis.csv', index=False)
print(f'\n→ {OUT}/all_individuals_analysis.csv')
