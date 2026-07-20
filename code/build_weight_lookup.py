#!/usr/bin/env python3
"""
BOD実験方法.xlsx の「解析用」シートを読み込み、
各動画ファイルに餌の重さ(g)を紐づけた video_weights.json を生成する。

動画ファイル名の構造:
  "8 5① A群_1_動画"  →  8月5日 / 第1ターム / A群 / 個体1
  "8 15②C群_5_動画" →  8月15日 / 第2ターム / C群 / 個体5

Excelの構造:
  行: 個体番号 (1-9)
  列: Day×ターム (Day N = 8/(4+N)日, 各Day内に第1〜3ターム×2列)
  各セルペア: (応力種別, 重量g)
"""
import os, re, json
import openpyxl

XLSX    = '/Users/apple/Downloads/BOD実験方法 (2).xlsx'
BASE    = (
    '/Users/apple/Library/CloudStorage/GoogleDrive-s.takeuchi@innoqua.jp'
    '/.shortcut-targets-by-id/1tTdk6e5MEfCqQeQid1E3T4Feqh-FWA38'
    '/innoqua/15.大阪・関西万博/BOD/★ 実験データ'
)
OUT_JSON = '/Users/apple/coral_output/video_weights.json'

# ===== Step1: Excelからルックアップテーブルを構築 =====
wb = openpyxl.load_workbook(XLSX, data_only=True)
ws = wb['解析用']

# 個体番号 → Row, Day×ターム → Col を決定
# データ行ヘッダ: ('個体', 'Day 1（8/5）', None×5, 'Day 2（8/6）', ...)
# 各Day 6列 (ターム1-3 各2列); 開始列 = 1 + (day_idx)*6
# ターム k (1-3) の応力列 = day_start + (k-1)*2

rows = list(ws.iter_rows(values_only=True))

# 日付→Day番号マップをヘッダ行から自動抽出
day_header_row = None
for r in rows:
    if r[0] == '個体':
        day_header_row = r
        break

date_to_day = {}   # '8/5' → 1
day_col_start = {} # day_num → col_start (0-indexed)

for col_idx, val in enumerate(day_header_row):
    if val and 'Day' in str(val):
        m = re.search(r'Day\s*(\d+)', str(val))
        if m:
            day_num = int(m.group(1))
            day_col_start[day_num] = col_idx
            # 日付が明記されていればそれを使い、なければ Day N = 8/(4+N) で推定
            m2 = re.search(r'(\d+)/(\d+)', str(val))
            if m2:
                date_str = f'{int(m2.group(1))}/{int(m2.group(2))}'
            else:
                date_str = f'8/{4 + day_num}'
            date_to_day[date_str] = day_num

print(f'日付→Day: {date_to_day}')

# データ行（個体番号1-9）を抽出
ind_rows = {}
for r in rows:
    if r[0] and isinstance(r[0], (int, float)) and 1 <= r[0] <= 9:
        ind_rows[int(r[0])] = r

# ルックアップ: (ind, day_num, term) → (stress, weight)
lookup = {}  # key: (ind, day_num, term_num)
for ind, row in ind_rows.items():
    for day_num, col_start in day_col_start.items():
        for term in range(1, 4):
            stress_col = col_start + (term - 1) * 2
            weight_col = stress_col + 1
            stress = row[stress_col] if stress_col < len(row) else None
            weight = row[weight_col] if weight_col < len(row) else None
            if stress and weight and weight != 0:
                stress_str = str(stress)
                angle_m = re.search(r'(\d+)°', stress_str)
                lookup[(ind, day_num, term)] = {
                    'stress': stress_str,
                    'weight_g': float(weight),
                    'angle_deg': int(angle_m.group(1)) if angle_m else None
                }

print(f'ルックアップエントリ数: {len(lookup)}')

# ===== Step2: 動画ファイル名から (ind, date, term) を抽出して重量を紐づけ =====
TERM_MAP = {'①': 1, '②': 2, '③': 3}
FNAME_PATTERN = re.compile(r'8[　 ](\d+)[　 ]?([①②③])[　 ]?[A-Z]群_(\d+)_動画')

video_weights = {}
missing = []

for root, dirs, files in os.walk(BASE):
    for f in files:
        if not f.endswith('.MOV'):
            continue
        if re.search(r'\(\d+\)', f):
            continue
        name = os.path.splitext(f)[0]
        m = FNAME_PATTERN.search(name)
        if not m:
            print(f'[パターン不一致] {name}')
            continue

        aug_day  = int(m.group(1))
        term_sym = m.group(2)
        ind      = int(m.group(3))
        term     = TERM_MAP[term_sym]
        date_str = f'8/{aug_day}'
        day_num  = date_to_day.get(date_str)

        if day_num is None:
            print(f'[日付未登録] {date_str}  ({name})')
            missing.append(name)
            continue

        entry = lookup.get((ind, day_num, term))
        if entry is None:
            print(f'[重量未登録] 個体{ind} Day{day_num} ターム{term}  ({name})')
            missing.append(name)
            continue

        video_weights[name] = {
            'ind': ind,
            'date': date_str,
            'day': day_num,
            'term': term,
            'stress': entry['stress'],
            'weight_g': entry['weight_g'],
            'angle_deg': entry['angle_deg']
        }

# ===== 保存 =====
with open(OUT_JSON, 'w', encoding='utf-8') as f:
    json.dump(video_weights, f, indent=2, ensure_ascii=False)

print(f'\n完了: {len(video_weights)}本 紐づけ成功 / {len(missing)}本 未登録')
print(f'保存: {OUT_JSON}')

# サンプル表示
print('\n【サンプル（先頭5件）】')
for k, v in list(video_weights.items())[:5]:
    print(f'  {k}')
    print(f'    → {v["stress"]},  重量={v["weight_g"]}g')
