#!/usr/bin/env python3
"""
Compare two speed metrics:
  (A) avg_speed_mm_s  = cumulative path length / elapsed time  [現在の手法]
  (B) net_disp_mm_s   = straight-line first→last / elapsed time [net displacement]

Runs identical statistical tests on both and prints side-by-side.
"""
import os, json, math
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
import warnings; warnings.filterwarnings('ignore')

ANNOTATIONS_DIR = "/Users/apple/coral_output/annotations_v3"
SUMMARY_CSV     = "/Users/apple/coral_output/summary_v3.csv"
FRAME_INTERVAL  = 15

# ── Load existing summary (for metadata) ──────────────────────────────
df_meta = pd.read_csv(SUMMARY_CSV)[
    ['name','ind_no','tilt_deg','weight_g','food_area_mm2','stress_Pa']
]

# ── Compute net displacement speed from annotation JSONs ──────────────
rows = []
for fname in sorted(os.listdir(ANNOTATIONS_DIR)):
    if not fname.endswith('.json'):
        continue
    name = fname[:-5]
    with open(os.path.join(ANNOTATIONS_DIR, fname)) as f:
        ann = json.load(f)

    mm_per_px  = ann.get('mm_per_px')
    frame_data = ann.get('frame_data', {})
    start_sec  = ann.get('start_sec', 0)
    if not mm_per_px or not frame_data:
        continue

    valid = sorted(
        [(int(k), v) for k, v in frame_data.items() if not v.get('excluded', False)],
        key=lambda x: x[0]
    )
    if len(valid) < 2:
        continue

    fidx0, fval0 = valid[0]
    fidx1, fval1 = valid[-1]
    t0 = start_sec + fidx0 * FRAME_INTERVAL
    t1 = start_sec + fidx1 * FRAME_INTERVAL
    duration = t1 - t0
    if duration <= 0:
        continue

    net_px  = math.hypot(fval1['vx'] - fval0['vx'], fval1['vy'] - fval0['vy'])
    net_mm  = net_px * mm_per_px
    net_speed = net_mm / duration

    rows.append({'name': name, 'net_disp_mm_s': net_speed})

df_net = pd.DataFrame(rows)

# ── Merge ─────────────────────────────────────────────────────────────
df = df_meta.merge(df_net, on='name')
df = df.merge(pd.read_csv(SUMMARY_CSV)[['name','avg_speed_mm_s']], on='name')

print(f"Videos: {len(df)}")
print(f"\n{'Metric':<20} {'mean':>8} {'SD':>8} {'min':>8} {'max':>8}")
for col, label in [('avg_speed_mm_s','Cumul. path'), ('net_disp_mm_s','Net displace.')]:
    s = df[col]
    print(f"{label:<20} {s.mean():>8.4f} {s.std():>8.4f} {s.min():>8.4f} {s.max():>8.4f}")

r, p = stats.pearsonr(df['avg_speed_mm_s'], df['net_disp_mm_s'])
print(f"\nPearson r between two metrics: {r:.3f}  p={p:.4f}")

# ── Run key tests on both metrics ─────────────────────────────────────
def run_tests(df, col, label):
    print(f"\n{'='*60}")
    print(f"  {label}  [{col}]")
    print('='*60)

    # 3.2 Tilt effect
    pi = df.groupby(['ind_no','tilt_deg'])[col].mean().reset_index()
    t0v  = pi[pi.tilt_deg==0 ].set_index('ind_no')[col]
    t90v = pi[pi.tilt_deg==90].set_index('ind_no')[col]
    com  = sorted(set(t0v.index) & set(t90v.index))
    dv   = (t90v[com] - t0v[com]).values
    _, p_wc = stats.wilcoxon(dv)
    _, p_mw = stats.mannwhitneyu(
        df[df.tilt_deg==90][col], df[df.tilt_deg==0][col], alternative='two-sided')
    d_paired = dv.mean() / dv.std(ddof=1)
    n_faster = (dv > 0).sum()
    print(f"[Tilt] Wilcoxon p={p_wc:.4f}  MW p={p_mw:.4f}  Cohen d={d_paired:.3f}  "
          f"90°>{len(com)}個体中{n_faster}個体")
    print(f"  0° {t0v[com].mean():.4f}±{t0v[com].std(ddof=1):.4f}  "
          f"90° {t90v[com].mean():.4f}±{t90v[com].std(ddof=1):.4f}")

    # 3.3 Weight / Area FE
    m_w = smf.ols(f'{col} ~ weight_g + C(tilt_deg) + C(ind_no)', data=df).fit()
    m_a = smf.ols(f'{col} ~ food_area_mm2 + C(tilt_deg) + C(ind_no)', data=df).fit()
    m_j = smf.ols(f'{col} ~ weight_g + food_area_mm2 + C(tilt_deg) + C(ind_no)', data=df).fit()
    print(f"[Weight single] coef={m_w.params['weight_g']:+.4f}  p={m_w.pvalues['weight_g']:.4f}")
    print(f"[Area   single] coef={m_a.params['food_area_mm2']:+.6f}  p={m_a.pvalues['food_area_mm2']:.4f}")
    print(f"[Joint] weight p={m_j.pvalues['weight_g']:.4f}  area p={m_j.pvalues['food_area_mm2']:.4f}  R²={m_j.rsquared:.3f}")

    # Spearman
    rw, pw = stats.spearmanr(df['weight_g'], df[col])
    ra, pa = stats.spearmanr(df['food_area_mm2'], df[col])
    print(f"[Spearman] weight ρ={rw:+.3f} p={pw:.4f}  area ρ={ra:+.3f} p={pa:.4f}")

    # 3.4 Stress
    rs, ps = stats.spearmanr(df['stress_Pa'], df[col])
    print(f"[Stress] Spearman ρ={rs:+.3f}  p={ps:.4f}")

run_tests(df, 'avg_speed_mm_s', 'Cumulative path / time')
run_tests(df, 'net_disp_mm_s',  'Net displacement / time')

# ── Per-individual comparison ─────────────────────────────────────────
print(f"\n{'='*60}")
print("  Per-individual tilt direction (↑=90°>0°)")
print('='*60)
print(f"{'Ind':>4}  {'Cum 0°':>8} {'Cum 90°':>8} {'':>3}  {'Net 0°':>8} {'Net 90°':>8} {'':>3}")
for col, pi in [
    ('avg_speed_mm_s', df.groupby(['ind_no','tilt_deg'])['avg_speed_mm_s'].mean().reset_index()),
    ('net_disp_mm_s',  df.groupby(['ind_no','tilt_deg'])['net_disp_mm_s'].mean().reset_index()),
]:
    pass

pi_c = df.groupby(['ind_no','tilt_deg'])['avg_speed_mm_s'].mean().reset_index()
pi_n = df.groupby(['ind_no','tilt_deg'])['net_disp_mm_s'].mean().reset_index()
t0c  = pi_c[pi_c.tilt_deg==0 ].set_index('ind_no')['avg_speed_mm_s']
t90c = pi_c[pi_c.tilt_deg==90].set_index('ind_no')['avg_speed_mm_s']
t0n  = pi_n[pi_n.tilt_deg==0 ].set_index('ind_no')['net_disp_mm_s']
t90n = pi_n[pi_n.tilt_deg==90].set_index('ind_no')['net_disp_mm_s']
com  = sorted(set(t0c.index) & set(t90c.index))
for ind in com:
    ac = '↑' if t90c[ind]>t0c[ind] else '↓'
    an = '↑' if t90n[ind]>t0n[ind] else '↓'
    print(f"{ind:>4}  {t0c[ind]:>8.4f} {t90c[ind]:>8.4f} {ac:>3}  {t0n[ind]:>8.4f} {t90n[ind]:>8.4f} {an:>3}")
