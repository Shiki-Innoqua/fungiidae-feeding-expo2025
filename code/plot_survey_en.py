#!/usr/bin/env python3
"""
Survey visualization (English, publication-ready)
  ① Satisfaction pie chart
  ② NPS waterfall
  ③ Thematic bar chart (for paper)
  ④ Word cloud in English (for outreach/poster)
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
from wordcloud import WordCloud
from janome.tokenizer import Tokenizer
import warnings
warnings.filterwarnings('ignore')

rcParams['font.family'] = 'Helvetica'
rcParams['axes.unicode_minus'] = False

OUT  = '/Users/apple/coral_output'
path = ('/Users/apple/Downloads/'
        'シチズンサイエンスプログラム『サンゴの好きを探し出せ！'
        ' EXPO EDITION』アンケート（回答）.xlsx')
df    = pd.read_excel(path)
total = len(df)


# ══════════════════════════════════════════════════
# ① Satisfaction pie chart (English)
# ══════════════════════════════════════════════════
label_map = {
    '満足':           'Satisfied',
    'やや満足':        'Somewhat satisfied',
    'どちらともいえない': 'Neutral',
    'やや不満':        'Somewhat dissatisfied',
    '不満':           'Dissatisfied',
}
sat_counts = df.iloc[:, 2].value_counts()
order  = ['満足', 'やや満足', 'どちらともいえない', 'やや不満', '不満']
labels = [label_map[o] for o in order if o in sat_counts.index]
sizes  = [sat_counts[o] for o in order if o in sat_counts.index]
colors = ['#1565C0', '#42A5F5', '#B0BEC5', '#FF8A65', '#F44336']
explode = [0.04] * len(labels)

fig, ax = plt.subplots(figsize=(7, 6))
wedges, _, autotexts = ax.pie(
    sizes, labels=None, colors=colors, explode=explode,
    autopct=lambda p: f'{p:.1f}%\n(n={int(round(p*total/100))})',
    startangle=90, pctdistance=0.72,
    textprops={'fontsize': 9}
)
legend_labels = [f'{l}  (n={n})' for l, n in zip(labels, sizes)]
ax.legend(wedges, legend_labels, loc='lower center',
          bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=9, framealpha=0.85)
pct_pos = (sat_counts.get('満足',0) + sat_counts.get('やや満足',0)) / total * 100
ax.set_title(f'Participant Satisfaction  (N = {total})',
             fontsize=13, fontweight='bold', pad=14)
ax.text(0.5, -0.04,
        f'Satisfied + Somewhat satisfied = {pct_pos:.1f}%',
        ha='center', transform=ax.transAxes,
        fontsize=11, color='#1565C0', fontweight='bold')
plt.tight_layout()
p1 = f'{OUT}/survey_satisfaction_en.png'
fig.savefig(p1, dpi=150, bbox_inches='tight')
plt.close()
print(f'① {p1}')


# ══════════════════════════════════════════════════
# ② NPS chart (English)
# ══════════════════════════════════════════════════
nps_raw    = pd.to_numeric(df.iloc[:, 8], errors='coerce').dropna()
n_nps      = len(nps_raw)
promoters  = (nps_raw >= 9).sum()
passives   = ((nps_raw >= 7) & (nps_raw <= 8)).sum()
detractors = (nps_raw <= 6).sum()
pct_p  = promoters  / n_nps * 100
pct_pa = passives   / n_nps * 100
pct_d  = detractors / n_nps * 100
nps    = pct_p - pct_d

fig, axes = plt.subplots(1, 2, figsize=(12, 5),
                          gridspec_kw={'width_ratios': [1.6, 1]})
fig.suptitle(f'Net Promoter Score (NPS) Analysis  (N = {n_nps})',
             fontsize=13, fontweight='bold')

# Left: stacked bar
ax = axes[0]
ax.barh(0, pct_d,  color='#EF5350', height=0.5,
        label=f'Detractors  (0–6)   {pct_d:.1f}%  (n={int(detractors)})')
ax.barh(0, pct_pa, color='#B0BEC5', height=0.5, left=pct_d,
        label=f'Passives    (7–8)   {pct_pa:.1f}%  (n={int(passives)})')
ax.barh(0, pct_p,  color='#1E88E5', height=0.5, left=pct_d+pct_pa,
        label=f'Promoters   (9–10)  {pct_p:.1f}%  (n={int(promoters)})')
for val, left, col in [(pct_d, 0,'white'),
                        (pct_pa, pct_d,'#333'),
                        (pct_p, pct_d+pct_pa,'white')]:
    if val > 5:
        ax.text(left+val/2, 0, f'{val:.1f}%', ha='center', va='center',
                fontsize=10, fontweight='bold', color=col)
ax.set_xlim(0, 100); ax.set_yticks([])
ax.set_xlabel('Percentage (%)', fontsize=10)
ax.legend(loc='upper center', bbox_to_anchor=(0.5,-0.12),
          ncol=1, fontsize=9, framealpha=0.85)
ax.set_title('Distribution of Scores', fontsize=11)

# Right: NPS gauge
ax2 = axes[1]
ax2.set_xlim(-100, 100); ax2.set_ylim(-0.5, 1.6)
for x0, x1, col, lbl in [(-100,-50,'#FFCDD2','Needs\nimprovement'),
                           (-50,  0, '#FFE082','Average'),
                           (  0, 50, '#C8E6C9','Good'),
                           ( 50,100,'#A5D6A7','Excellent')]:
    ax2.axvspan(x0, x1, ymin=0.1, ymax=0.9, color=col, alpha=0.6)
    ax2.text((x0+x1)/2, 1.35, lbl, ha='center', va='center',
             fontsize=7.5, color='#444')
for x in [-50, 0, 50]:
    ax2.axvline(x, color='gray', lw=0.8, ls='--', alpha=0.5)
    ax2.text(x, -0.35, str(x), ha='center', fontsize=8, color='gray')
ax2.annotate('', xy=(nps, 0.5), xytext=(-100, 0.5),
             arrowprops=dict(arrowstyle='->', color='#1565C0', lw=0))
ax2.scatter([nps], [0.5], s=200, color='#1565C0', zorder=5)
ax2.text(nps, 0.88, f'NPS = {nps:.1f}', ha='center', va='bottom',
         fontsize=14, fontweight='bold', color='#1565C0')
ax2.set_yticks([]); ax2.set_xticks([])
ax2.set_title('NPS Score', fontsize=11)
for sp in ax2.spines.values(): sp.set_visible(False)

plt.tight_layout()
p2 = f'{OUT}/survey_nps_en.png'
fig.savefig(p2, dpi=150, bbox_inches='tight')
plt.close()
print(f'② {p2}')


# ══════════════════════════════════════════════════
# ③ Thematic bar chart ← 論文用
# ══════════════════════════════════════════════════
comments = df.iloc[:, 10].fillna('')

themes = {
    'Enjoyment / Positive affect':
        ['楽し', '楽し', '面白', '嬉し', '素晴', '最高', '良かっ', 'よかっ'],
    'Interest in coral / marine biology':
        ['サンゴ', '珊瑚', '海', '生き物', '生物', '海洋'],
    'Scientific curiosity / learning':
        ['研究', '実験', '科学', '知識', '知る', '学', '発見', '探究'],
    'Awareness of environmental issues':
        ['環境', 'プラスチック', 'ゴミ', '地球', '海洋汚染'],
    'Children\'s engagement':
        ['子供', '子ども', '娘', '息子', '子'],
    'Contribution to research / paper':
        ['論文', 'データ', '結果', '研究者', '世界初'],
    'Desire to participate again':
        ['また', '継続', '続', '学校', '来て'],
    'Appreciation for event design':
        ['わかりやすく', '工夫', '丁寧', '素敵', '感動', 'サイエンスコミュニ'],
}

counts = {}
for theme, kws in themes.items():
    n = sum(comments.str.contains(kw, regex=False).any()
            for kw in kws
            if comments.str.contains(kw, regex=False).any())
    counts[theme] = comments.apply(
        lambda c: any(kw in str(c) for kw in kws)).sum()

theme_df = pd.Series(counts).sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.barh(theme_df.index, theme_df.values,
               color='#1E88E5', edgecolor='white', height=0.6)
for bar, val in zip(bars, theme_df.values):
    ax.text(val + 0.3, bar.get_y() + bar.get_height()/2,
            str(val), va='center', fontsize=10, fontweight='bold', color='#1565C0')
ax.set_xlabel('Number of comments', fontsize=11)
ax.set_title(
    f'Thematic Analysis of Open-ended Responses\n'
    f'(n = {len(comments[comments != ""])} responses, multiple themes per response possible)',
    fontsize=11, fontweight='bold'
)
ax.set_xlim(0, theme_df.max() * 1.18)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.tick_params(labelsize=9)
plt.tight_layout()
p3 = f'{OUT}/survey_themes_en.png'
fig.savefig(p3, dpi=150, bbox_inches='tight')
plt.close()
print(f'③ {p3}  ← 論文用')


# ══════════════════════════════════════════════════
# ④ English word cloud (poster / outreach)
# ══════════════════════════════════════════════════
# Japanese keyword → English translation mapping
ja_en = {
    'サンゴ': 'coral', '実験': 'experiment', '研究': 'research',
    '楽しい': 'enjoyable', '楽し': 'fun', '面白い': 'fascinating',
    '興味': 'interest', '海': 'ocean', '環境': 'environment',
    '子供': 'children', '子ども': 'children', '学ぶ': 'learning',
    '論文': 'paper', 'データ': 'data', '科学': 'science',
    '知る': 'knowledge', '体験': 'experience', '貴重': 'valuable',
    'プラスチック': 'plastic', '感動': 'inspiring', '参加': 'participation',
    '万博': 'EXPO', '発見': 'discovery', '観察': 'observation',
    '動物': 'animal', '食べる': 'feeding', '餌': 'food',
    '世界': 'world', '素敵': 'wonderful', '大切': 'important',
    '嬉しい': 'happy', '驚く': 'surprising', '探究': 'inquiry',
    '生き物': 'organism', '海洋': 'marine', '研究者': 'researcher',
    '結果': 'results', '継続': 'continuous', '学校': 'school',
    '知識': 'knowledge', '良い': 'good', '素晴らしい': 'excellent',
    '生物': 'biology', '移動': 'movement', '繊毛': 'cilia',
}

t = Tokenizer()
stop_ja = {'ます','です','した','ました','あり','思い','思う','ありがとう',
           'ございます','でし','てい','する','なり','なる','れる','いる',
           'これ','それ','こと','もの','ため','よう','また','とても',
           'さん','でき','おり','くれ','ください','いただき'}

text_all = ' '.join(str(c) for c in df.iloc[:, 10].dropna())
en_words = []
for token in t.tokenize(text_all):
    pos  = token.part_of_speech.split(',')[0]
    base = token.base_form
    if pos in ('名詞','動詞','形容詞') and len(base) > 1 and base not in stop_ja:
        en = ja_en.get(base, None)
        if en:
            en_words.append(en)

wc = WordCloud(
    width=1000, height=520,
    background_color='white',
    colormap='Blues',
    max_words=60,
    min_font_size=11,
    prefer_horizontal=0.75,
    collocations=False,
).generate(' '.join(en_words))

fig, ax = plt.subplots(figsize=(11, 6))
ax.imshow(wc, interpolation='bilinear')
ax.axis('off')
ax.set_title(
    'Word Cloud: Open-ended Participant Responses\n'
    '(for outreach / poster use — not for primary publication)',
    fontsize=12, fontweight='bold', pad=10, color='#444'
)
plt.tight_layout()
p4 = f'{OUT}/survey_wordcloud_en.png'
fig.savefig(p4, dpi=150, bbox_inches='tight')
plt.close()
print(f'④ {p4}  ← ポスター・広報用')
