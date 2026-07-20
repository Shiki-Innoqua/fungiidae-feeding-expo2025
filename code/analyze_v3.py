#!/usr/bin/env python3
"""
analyze_v3.py — Main statistical analysis for Takeuchi et al. (submitted).

Reproduces all statistical results reported in §3.1–3.5 of the paper.
Results are printed to stdout in section order.

Input:
  coral_output/summary_v3.csv          — per-video summary (built by build_dataset.py)
  coral_output/detail_points_v3_3d.csv — per-frame data with CT-derived slope
                                         (built by compute_3d.py)

Analyses:
  §3.1  Data overview: n videos, group/tilt/individual distributions
  §3.2  Tilt effect (0° vs. 90°): Wilcoxon signed-rank, Mann-Whitney U,
         paired Cohen's d, per-individual direction
  §3.3  Food mass & footprint area: single-predictor and joint OLS
         with individual + tilt fixed effects; Spearman correlations
  §3.4  Mechanical stress (mass ÷ area): Spearman + fixed-effects OLS
  §3.5  CT surface slope: Mann-Whitney U (0° vs. 90° positions)
         Within-video temporal trend: per-video Spearman ρ + Wilcoxon

Usage:
  python analyze_v3.py

Note: Update SUMMARY_CSV / DETAIL_CSV path constants to match your environment.
Paper reference: §2.5 (Statistical analysis) and §3 (Results)
"""
import os, json, math
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
import warnings
warnings.filterwarnings('ignore')

SUMMARY_CSV     = "/Users/apple/coral_output/summary_v3.csv"
DETAIL_CSV      = "/Users/apple/coral_output/detail_points_v3_3d.csv"
ANNOTATIONS_DIR = "/Users/apple/coral_output/annotations_v3"
FRAME_INTERVAL  = 15   # seconds per annotated frame

def sep(title):
    print(f"\n{'='*65}")
    print(f"  {title}")
    print('='*65)

df_sum = pd.read_csv(SUMMARY_CSV)
df_det = pd.read_csv(DETAIL_CSV)

# ── 3.1 Data overview ─────────────────────────────────────────────────
sep("3.1  Data overview")
print(f"Videos : {len(df_sum)}   Tracking rows : {len(df_det)}")
print(f"\nGroup distribution (videos):")
print(df_sum['group'].value_counts().sort_index().to_string())
print(f"\nTilt distribution (videos):")
print(df_sum['tilt_deg'].value_counts().sort_index().to_string())
print(f"\nTracked frames per video:")
print(df_sum['n_points'].describe().round(1).to_string())
print(f"\nGroup physical parameters:")
grp = df_sum.groupby('group')[['weight_g','food_area_mm2','stress_Pa']].first()
print(grp.to_string())
print(f"\nAvg speed (mm/s) overall:")
print(df_sum['avg_speed_mm_s'].describe().round(4).to_string())


# ── 3.2 Tilt effect ───────────────────────────────────────────────────
sep("3.2  Tilt effect  (0° vs 90°)")

# Per-individual mean speed at each tilt condition
per_ind_tilt = (df_sum
                .groupby(['ind_no', 'tilt_deg'])['avg_speed_mm_s']
                .mean()
                .reset_index())

t0_s  = per_ind_tilt[per_ind_tilt.tilt_deg == 0.0 ].set_index('ind_no')['avg_speed_mm_s']
t90_s = per_ind_tilt[per_ind_tilt.tilt_deg == 90.0].set_index('ind_no')['avg_speed_mm_s']
common = sorted(set(t0_s.index) & set(t90_s.index))
t0  = t0_s[common].values
t90 = t90_s[common].values
diff = t90 - t0       # positive = 90° faster

stat_wc, p_wc = stats.wilcoxon(diff)
stat_mw, p_mw = stats.mannwhitneyu(
    df_sum[df_sum.tilt_deg == 90]['avg_speed_mm_s'],
    df_sum[df_sum.tilt_deg ==  0]['avg_speed_mm_s'],
    alternative='two-sided')
d_paired = diff.mean() / diff.std(ddof=1)
n_faster = (diff > 0).sum()

print(f"0°  mean±SD : {t0.mean():.4f} ± {t0.std(ddof=1):.4f} mm/s")
print(f"90° mean±SD : {t90.mean():.4f} ± {t90.std(ddof=1):.4f} mm/s")
print(f"Wilcoxon  W={stat_wc:.0f}, p={p_wc:.4f}")
print(f"Mann-Whitney U={stat_mw:.0f}, p={p_mw:.4f}")
print(f"Paired Cohen's d = {d_paired:.3f}")
print(f"90° faster in {n_faster}/{len(common)} individuals")

print("\nPer-individual (mm/s):")
print(f"  {'Ind':>4}  {'0°':>8}  {'90°':>8}  {'Δ':>8}  dir")
for ind in common:
    d_ = t90_s[ind] - t0_s[ind]
    arrow = "↑" if d_ > 0 else "↓"
    print(f"  {ind:>4}  {t0_s[ind]:>8.4f}  {t90_s[ind]:>8.4f}  {d_:>+8.4f}  {arrow}")

# Fixed-effects model (individual + tilt)
m_tilt = smf.ols('avg_speed_mm_s ~ C(tilt_deg) + C(ind_no)', data=df_sum).fit()
coef_tilt = m_tilt.params['C(tilt_deg)[T.90.0]']
p_tilt    = m_tilt.pvalues['C(tilt_deg)[T.90.0]']
print(f"\nFE model (ind fixed): tilt coef={coef_tilt:+.4f} mm/s, p={p_tilt:.4f}, R²={m_tilt.rsquared:.3f}")


# ── 3.3 Weight and footprint area effects ─────────────────────────────
sep("3.3  Weight and footprint area effects")

# Spearman (unadjusted)
r_w, p_w = stats.spearmanr(df_sum['weight_g'],       df_sum['avg_speed_mm_s'])
r_a, p_a = stats.spearmanr(df_sum['food_area_mm2'],  df_sum['avg_speed_mm_s'])
print(f"Spearman  weight_g      ρ={r_w:+.3f}  p={p_w:.4f}")
print(f"Spearman  food_area_mm² ρ={r_a:+.3f}  p={p_a:.4f}")

# FE model: weight only (controlling for ind + tilt)
m_w = smf.ols('avg_speed_mm_s ~ weight_g + C(tilt_deg) + C(ind_no)', data=df_sum).fit()
print(f"\nFE model (weight):  coef={m_w.params['weight_g']:+.4f} mm/s/g"
      f"  p={m_w.pvalues['weight_g']:.4f}")

# FE model: area only
m_a = smf.ols('avg_speed_mm_s ~ food_area_mm2 + C(tilt_deg) + C(ind_no)', data=df_sum).fit()
print(f"FE model (area):    coef={m_a.params['food_area_mm2']:+.6f} mm/s/mm²"
      f"  p={m_a.pvalues['food_area_mm2']:.4f}")

# Joint model: weight + area
m_joint = smf.ols(
    'avg_speed_mm_s ~ weight_g + food_area_mm2 + C(tilt_deg) + C(ind_no)',
    data=df_sum).fit()
print(f"\nJoint FE model (weight + area + tilt + ind):")
print(f"  weight_g      coef={m_joint.params['weight_g']:+.4f}"
      f"  p={m_joint.pvalues['weight_g']:.4f}")
print(f"  food_area_mm² coef={m_joint.params['food_area_mm2']:+.6f}"
      f"  p={m_joint.pvalues['food_area_mm2']:.4f}")
print(f"  R²={m_joint.rsquared:.3f}")

# Standardised β for joint model
from sklearn.preprocessing import StandardScaler
sc = StandardScaler()
df_z = df_sum.copy()
df_z['speed_z']  = sc.fit_transform(df_sum[['avg_speed_mm_s']])
df_z['weight_z'] = sc.fit_transform(df_sum[['weight_g']])
df_z['area_z']   = sc.fit_transform(df_sum[['food_area_mm2']])
m_std = smf.ols('speed_z ~ weight_z + area_z + C(tilt_deg) + C(ind_no)', data=df_z).fit()
print(f"\n  Standardised β  weight: {m_std.params['weight_z']:+.3f}"
      f"   area: {m_std.params['area_z']:+.3f}")

# Collinearity check
from numpy.linalg import matrix_rank
X = df_sum[['weight_g', 'food_area_mm2']].values
r_wa, p_wa = stats.pearsonr(df_sum['weight_g'], df_sum['food_area_mm2'])
print(f"\n  Collinearity: r(weight, area)={r_wa:+.3f}  p={p_wa:.4f}")

# ── 3.4 Alternative hypotheses ────────────────────────────────────────
sep("3.4  Alternative hypotheses")

# Stress vs speed (Spearman)
r_s, p_s = stats.spearmanr(df_sum['stress_Pa'], df_sum['avg_speed_mm_s'])
print(f"Stress (Pa) vs speed: Spearman ρ={r_s:+.3f}  p={p_s:.4f}")

# FE model: stress
m_stress = smf.ols('avg_speed_mm_s ~ stress_Pa + C(tilt_deg) + C(ind_no)', data=df_sum).fit()
print(f"FE model stress:      coef={m_stress.params['stress_Pa']:+.6f}  p={m_stress.pvalues['stress_Pa']:.4f}")

# CT slope vs speed (per-video mean slope)
slope_mean = df_det.groupby('name')['slope_deg'].mean().rename('mean_slope_deg')
df_s2 = df_sum.merge(slope_mean, on='name', how='left')
valid = df_s2['mean_slope_deg'].notna()
r_sl, p_sl = stats.spearmanr(df_s2.loc[valid,'mean_slope_deg'],
                              df_s2.loc[valid,'avg_speed_mm_s'])
print(f"\nCT slope vs speed:    Spearman ρ={r_sl:+.3f}  p={p_sl:.4f}")

# CT slope by tilt group
sl0  = df_s2[df_s2.tilt_deg == 0.0]['mean_slope_deg'].dropna()
sl90 = df_s2[df_s2.tilt_deg ==90.0]['mean_slope_deg'].dropna()
stat_sl, p_sl2 = stats.mannwhitneyu(sl0, sl90, alternative='two-sided')
print(f"CT slope 0°:  {sl0.mean():.1f}±{sl0.std(ddof=1):.1f}°")
print(f"CT slope 90°: {sl90.mean():.1f}±{sl90.std(ddof=1):.1f}°  MannWhitney p={p_sl2:.3f}")

# Titanium (group B vs A+C): optional
df_sum['has_Ti'] = (df_sum['group'] == 'B').astype(int)
r_ti, p_ti = stats.spearmanr(df_sum['has_Ti'], df_sum['avg_speed_mm_s'])
print(f"\nHas-titanium vs speed: Spearman ρ={r_ti:+.3f}  p={p_ti:.4f}")


# ── 3.5 Sensitivity analysis  N = 5, 10, 20 ───────────────────────────
sep("3.5  Sensitivity analysis  (N = 5, 10, 20)")

def compute_speed_N(frames_dict, mm_per_px, N):
    """
    frames_dict: {fidx: (vx, vy)}  — valid (non-excluded) frames only
    Returns per-video average speed (mm/s) for N equal segments,
    or None if insufficient coverage.
    step = 20/N frames per segment; segment k uses frames[k*step] → frames[(k+1)*step]
    """
    step = 20 // N
    seg_disps = []
    for k in range(N):
        i0, i1 = k * step, (k + 1) * step
        if i0 in frames_dict and i1 in frames_dict:
            dx = frames_dict[i1][0] - frames_dict[i0][0]
            dy = frames_dict[i1][1] - frames_dict[i0][1]
            seg_disps.append(math.hypot(dx, dy) * mm_per_px)
    if len(seg_disps) < N // 2:   # require at least half the segments
        return None
    total_time = len(seg_disps) * step * FRAME_INTERVAL
    return sum(seg_disps) / total_time

# Load all annotation JSONs once
speeds_N = {5: {}, 10: {}, 20: {}}
for fname in sorted(os.listdir(ANNOTATIONS_DIR)):
    if not fname.endswith('.json'):
        continue
    name = fname[:-5]
    with open(os.path.join(ANNOTATIONS_DIR, fname)) as f:
        ann = json.load(f)
    mm_per_px  = ann.get('mm_per_px')
    frame_data = ann.get('frame_data', {})
    if not mm_per_px or not frame_data:
        continue
    frames = {int(k): (v['vx'], v['vy'])
              for k, v in frame_data.items()
              if not v.get('excluded', False)}
    for N in [5, 10, 20]:
        s = compute_speed_N(frames, mm_per_px, N)
        if s is not None:
            speeds_N[N][name] = s

print(f"{'N':>4}  {'videos':>7}  {'Wilcoxon p':>11}  {'MannWh p':>10}  "
      f"{'Cohen d':>9}  {'90°>0°':>8}")
for N in [5, 10, 20]:
    sp_ser = pd.Series(speeds_N[N], name='speed').reset_index()
    sp_ser.columns = ['name', 'speed']
    merged = df_sum[['name','ind_no','tilt_deg']].merge(sp_ser, on='name')

    pi = merged.groupby(['ind_no','tilt_deg'])['speed'].mean().reset_index()
    t0v  = pi[pi.tilt_deg ==  0].set_index('ind_no')['speed']
    t90v = pi[pi.tilt_deg == 90].set_index('ind_no')['speed']
    com  = sorted(set(t0v.index) & set(t90v.index))
    dv   = (t90v[com] - t0v[com]).values

    _, p_wc2 = stats.wilcoxon(dv)
    _, p_mw2 = stats.mannwhitneyu(
        merged[merged.tilt_deg == 90]['speed'],
        merged[merged.tilt_deg ==  0]['speed'],
        alternative='two-sided')
    d2 = dv.mean() / dv.std(ddof=1)
    n_f = (dv > 0).sum()
    print(f"{N:>4}  {len(speeds_N[N]):>7}  {p_wc2:>11.4f}  {p_mw2:>10.4f}  "
          f"{d2:>9.3f}  {n_f}/{len(com)}")

# Also run weight/area FE for each N
print(f"\n{'N':>4}  {'weight p':>10}  {'area p':>10}  {'stress p':>10}")
for N in [5, 10, 20]:
    sp_ser = pd.Series(speeds_N[N], name='speed').reset_index()
    sp_ser.columns = ['name', 'speed']
    merged = df_sum[['name','ind_no','tilt_deg','weight_g','food_area_mm2','stress_Pa']].merge(sp_ser, on='name')
    m_ = smf.ols('speed ~ weight_g + food_area_mm2 + C(tilt_deg) + C(ind_no)', data=merged).fit()
    ms = smf.ols('speed ~ stress_Pa + C(tilt_deg) + C(ind_no)', data=merged).fit()
    print(f"{N:>4}  {m_.pvalues['weight_g']:>10.4f}  "
          f"{m_.pvalues['food_area_mm2']:>10.4f}  "
          f"{ms.pvalues['stress_Pa']:>10.4f}")

print("\nDone.")
