# fungiidae-feeding-expo2025

**Analysis code and data for:**

> Takeuchi S, Ueda M, Nakahara Y, Kaneda H, Masuda N, Matsuura K, Igarashi T, Shimano H, Kakehashi S, Inoue J (submitted). Children as citizen scientists at EXPO 2025 Osaka deliver the first quantitative study of mushroom coral feeding mechanics: food placement angle and mass govern ciliary-mucus transport in Fungiidae. *People and Nature*.

---

## Overview / 概要

This repository contains all analysis code and processed data used in the above study. We quantified how food placement angle (0° vs. 90° relative to the oral slit) and food particle morphology affect ciliary-mucus transport speed in fungiid corals (*Fungiidae* sp.), using data collected by citizen scientists at EXPO 2025 Osaka (BLUE OCEAN DOME pavilion, 4–17 August 2025).

本リポジトリは、上記論文で使用した解析コードおよび処理済みデータを収録しています。市民科学プログラム「サンゴの好きを探し出せ！ EXPO EDITION」（2025年8月4〜17日、大阪・万博会場 ブルーオーシャンドームパビリオン）で収集したデータを用い、キノコサンゴ（Fungiidae sp.）における食物の配置角度・形態が繊毛輸送速度に与える影響を定量化しました。

---

## Repository Structure / ディレクトリ構成

```
fungiidae-feeding-expo2025/
├── code/
│   ├── annotate_v3.py              # Manual annotation tool / 手動アノテーションツール
│   ├── build_dataset.py            # Build summary/detail CSVs from annotations
│   ├── analyze_v3.py               # Main statistical analysis / メイン統計解析
│   ├── analyze_all_individuals.py  # Individual fixed-effects models
│   ├── analyze_group_regression.py # Group-level regression
│   ├── video_level_spearman.py     # Within-video temporal trend analysis
│   ├── compare_metrics.py          # Sensitivity: net displacement vs. path speed
│   ├── compute_3d.py               # 3D coordinate & slope computation
│   ├── coral_3d_pipeline.py        # Full 3D pipeline
│   ├── generate_figures_v2.py      # Main paper figures
│   ├── plot_survey_en.py           # Citizen science survey figures
│   ├── plot_supplementary.py       # Supplementary figures
│   ├── plot_netdisp_*.py           # Net-displacement sensitivity figures
│   ├── measure_food.py             # Food particle area measurement
│   └── build_weight_lookup.py      # Per-video weight data builder
└── data/
    ├── summary_v3.csv              # Per-video summary (117 videos)
    ├── detail_points_v3_3d.csv     # Per-frame tracking data with 3D coordinates
    ├── radius_measured.json        # Individual coral radii (mm)
    ├── video_weights.json          # Per-video food particle wet mass (g)
    ├── food_area.json              # Per-video footprint area (mm²)
    ├── mesh_anchors.json           # 3D mesh reference points
    ├── video_anchors.json          # Video scale calibration anchors
    ├── scale_params.json           # Scale conversion parameters
    └── annotations_v3/            # Per-video annotation JSONs (117 files)
```

---

## Data Description / データの説明

### `data/summary_v3.csv`
One row per video session (117 rows). Key columns:

| Column | Description |
|---|---|
| `name` | Video identifier |
| `ind_no` | Individual coral ID (1–9) |
| `tilt_deg` | Food placement angle (0° or 90°) |
| `group` | Food morphology group (A / B / C) |
| `weight_g` | Food particle wet mass (g) |
| `food_area_mm2` | Food particle footprint area (mm²) |
| `stress_Pa` | Mechanical stress = weight × g / area (Pa) |
| `avg_speed_mm_s` | Mean transport speed (mm s⁻¹) |
| `total_dist_mm` | Total cumulative path length (mm) |
| `n_points` | Number of valid annotated frames |

### `data/detail_points_v3_3d.csv`
One row per annotated frame (2,245 rows). Includes per-frame speed, cumulative distance, and CT-derived 3D surface slope.

### `data/annotations_v3/*.json`
Raw annotation data for each video. Filenames contain Japanese characters (UTF-8 encoded). Windows users may need to ensure UTF-8 locale support (`Settings → Region → Administrative → Change system locale → Beta: Use Unicode UTF-8`).

---

## Requirements / 動作環境

```
Python >= 3.9
numpy, pandas, scipy, statsmodels, matplotlib, seaborn, opencv-python, pykakasi
```

```bash
pip install numpy pandas scipy statsmodels matplotlib seaborn opencv-python pykakasi
```

---

## Usage / 使い方

**Reproduce main statistical results:**
```bash
python code/analyze_v3.py
```

**Reproduce figures:**
```bash
python code/generate_figures_v2.py
```

**Re-run full pipeline from annotations:**
```bash
python code/build_dataset.py       # JSON → CSV
python code/compute_3d.py          # Add 3D slope data
python code/analyze_v3.py          # Statistical analysis
```

> **Note:** Scripts contain hardcoded paths (e.g., `/Users/apple/coral_output/`). Update the path constants at the top of each script to match your local environment.
>
> **注意：** スクリプト内のパス定数（例：`/Users/apple/coral_output/`）をご自身の環境に合わせて変更してください。

---

## Citation / 引用

> Takeuchi S, Ueda M, Nakahara Y, Kaneda H, Masuda N, Matsuura K, Igarashi T, Shimano H, Kakehashi S, Inoue J (submitted). Children as citizen scientists at EXPO 2025 Osaka deliver the first quantitative study of mushroom coral feeding mechanics: food placement angle and mass govern ciliary-mucus transport in Fungiidae. *People and Nature*.

---

## License / ライセンス

Code: MIT License (see `LICENSE`)  
Data: Collected at EXPO 2025 Osaka as part of a citizen science programme. Please cite the associated paper when using the data.

---

## Contact / 連絡先

Shiki Takeuchi — Innoqua Inc.  
Masato Ueda (Corresponding author) — m-ueda@kansai-u.ac.jp
