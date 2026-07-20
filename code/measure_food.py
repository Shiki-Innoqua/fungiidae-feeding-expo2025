#!/usr/bin/env python3
"""
餌の底面積測定スクリプト
1. 5mm四方の背景メッシュから正方形候補を多数検出
2. 番号付きでグリッド表示 → ユーザーが綺麗なものを選択
3. 選択した正方形から px/mm を較正
4. 餌（イカ片）の輪郭を検出して面積を算出
"""
import cv2, sys, os, json, re, subprocess, numpy as np

OUTPUT_DIR  = '/Users/apple/coral_output'
HEIC_DIR    = (
    '/Users/apple/Library/CloudStorage/GoogleDrive-s.takeuchi@innoqua.jp'
    '/.shortcut-targets-by-id/1tTdk6e5MEfCqQeQid1E3T4Feqh-FWA38'
    '/innoqua/15.大阪・関西万博/BOD/★ 実験データ/HEIC画像フォルダ'
)
FOOD_JSON   = os.path.join(OUTPUT_DIR, 'food_area.json')
GRID_MM     = 5.0  # 背景メッシュの1マス = 5mm

# ─── ユーティリティ ───────────────────────────────────────────

BASE_VIDEO = (
    '/Users/apple/Library/CloudStorage/GoogleDrive-s.takeuchi@innoqua.jp'
    '/.shortcut-targets-by-id/1tTdk6e5MEfCqQeQid1E3T4Feqh-FWA38'
    '/innoqua/15.大阪・関西万博/BOD/★ 実験データ'
)

def heic_to_bgr(heic_path):
    tmp = '/tmp/_food_photo.jpg'
    subprocess.run(['sips', '-s', 'format', 'jpeg', heic_path, '--out', tmp],
                   check=True, capture_output=True)
    img = cv2.imread(tmp)
    if img is not None and img.shape[1] > img.shape[0]:
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    return img

def find_video(name):
    clean = name.replace('MOV', '').strip()
    for root, dirs, files in os.walk(BASE_VIDEO):
        for f in files:
            stem = os.path.splitext(f)[0]
            if stem == clean or stem == name:
                return os.path.join(root, f)
    return None

def video_frame_to_bgr(name, t_sec=5.0):
    """動画からフレームを取得してBGR画像を返す"""
    video_path = find_video(name)
    if not video_path:
        return None
    tmp = '/tmp/_food_frame.jpg'
    subprocess.run([
        'ffmpeg', '-ss', str(t_sec), '-i', video_path,
        '-frames:v', '1', '-q:v', '2', tmp, '-y', '-loglevel', 'error'
    ], check=True)
    img = cv2.imread(tmp)
    if img is not None and img.shape[1] > img.shape[0]:
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    return img

def avg_px_per_mm():
    """保存済みfood_area.jsonから平均px_per_mmを返す"""
    if not os.path.exists(FOOD_JSON):
        return 21.0
    with open(FOOD_JSON) as f:
        data = json.load(f)
    vals = [v['px_per_mm'] for v in data.values() if v.get('px_per_mm')]
    return float(np.median(vals)) if vals else 21.0

def find_photo(name):
    """動画名から対応する写真ファイルを探す"""
    # 候補名: _動画→_写真 / _動画MOV→_写真 / そのまま(_動画) など
    candidates = [
        name.replace('_動画', '_写真').replace('MOV', ''),
        name.replace('_動画MOV', '_写真'),
        name.replace('MOV', ''),
        name,
    ]
    for photo_name in candidates:
        for ext in ('.HEIC', '.heic', '.JPG', '.jpg', '.jpeg'):
            p = os.path.join(HEIC_DIR, photo_name + ext)
            if os.path.exists(p):
                return p
    # スペースの揺れに対応して部分一致（正規化して比較）
    norm = lambda s: s.replace(' ', '').replace('MOV', '')
    for fname in os.listdir(HEIC_DIR):
        stem = os.path.splitext(fname)[0]
        for cand in candidates:
            if norm(stem) == norm(cand):
                return os.path.join(HEIC_DIR, fname)
    return None

# ─── Step 1: 正方形グリッド候補検出 ──────────────────────────

def detect_grid_squares(bgr, min_side=30, max_side=300, max_count=60):
    """
    背景の5mmメッシュから正方形候補を検出する。
    戻り値: list of (x, y, w, h, score)  降順ソート済み
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # adaptive threshold → グリッド線を強調
    th = cv2.adaptiveThreshold(gray, 255,
                                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY_INV, 31, 8)
    # 細い線を繋げる
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    closed = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel)

    cnts, hier = cv2.findContours(closed, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return []

    candidates = []
    for i, cnt in enumerate(cnts):
        # 子輪郭のみ（穴 = メッシュ内部の白マス）
        if hier[0][i][3] == -1:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        if not (min_side <= w <= max_side and min_side <= h <= max_side):
            continue
        ratio = w / h if h > 0 else 0
        if not (0.7 <= ratio <= 1.43):  # 正方形らしさ
            continue
        area = cv2.contourArea(cnt)
        box_area = w * h
        fill = area / box_area if box_area > 0 else 0
        if fill < 0.5:
            continue
        # 正方形スコア（1に近いほど良い）
        sq_score = 1.0 - abs(1.0 - ratio)
        # ポリゴン近似で4角形らしさ
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
        poly_score = 1.0 if len(approx) == 4 else max(0.0, 1.0 - (len(approx) - 4) * 0.15)
        score = sq_score * poly_score * fill
        candidates.append((x, y, w, h, score))

    # スコア降順、重複除去
    candidates.sort(key=lambda c: -c[4])
    filtered = []
    for c in candidates:
        cx, cy = c[0] + c[2]//2, c[1] + c[3]//2
        overlap = any(abs(cx - (f[0]+f[2]//2)) < c[2]*0.5 and
                      abs(cy - (f[1]+f[3]//2)) < c[3]*0.5
                      for f in filtered)
        if not overlap:
            filtered.append(c)
        if len(filtered) >= max_count:
            break
    return filtered

# ─── Step 2: グリッド表示・選択UI ────────────────────────────

def show_square_selector(bgr, squares):
    """
    候補正方形を番号付きでサムネイルグリッド表示。
    クリックで選択/解除、Enterで確定。
    戻り値: list of selected indices
    """
    THUMB = 120
    PAD   = 8
    COLS  = 8

    rows = (len(squares) + COLS - 1) // COLS
    panel_w = COLS * (THUMB + PAD) + PAD
    panel_h = rows * (THUMB + PAD) + PAD + 50

    selected = set()

    def make_panel():
        panel = np.zeros((panel_h, panel_w, 3), dtype=np.uint8)
        panel[:] = (30, 30, 30)
        cv2.putText(panel, 'クリックで選択（綺麗な正方形）  Enter: 確定  q: スキップ',
                    (PAD, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1)
        for i, (x, y, w, h, score) in enumerate(squares):
            col = i % COLS
            row = i // COLS
            px = PAD + col * (THUMB + PAD)
            py = 40 + PAD + row * (THUMB + PAD)
            # サムネイル切り出し（少し余白付き）
            margin = max(4, w // 6)
            x1, y1 = max(0, x - margin), max(0, y - margin)
            x2, y2 = min(bgr.shape[1], x + w + margin), min(bgr.shape[0], y + h + margin)
            crop = bgr[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            thumb = cv2.resize(crop, (THUMB, THUMB))
            panel[py:py+THUMB, px:px+THUMB] = thumb
            # 枠
            color = (0, 220, 80) if i in selected else (120, 120, 120)
            cv2.rectangle(panel, (px, py), (px+THUMB, py+THUMB), color, 2)
            # 番号
            cv2.putText(panel, str(i+1), (px+4, py+18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
            # スコア
            cv2.putText(panel, f'{score:.2f}', (px+4, py+THUMB-6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 180), 1)
        # 選択数表示
        cv2.putText(panel, f'選択: {len(selected)}個',
                    (panel_w - 160, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 80), 2)
        return panel

    click_state = [None]

    def on_click(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if y < 40:
            return
        col = (x - PAD) // (THUMB + PAD)
        row = (y - 40 - PAD) // (THUMB + PAD)
        idx = row * COLS + col
        if 0 <= idx < len(squares):
            if idx in selected:
                selected.discard(idx)
            else:
                selected.add(idx)
            click_state[0] = idx

    win = 'Grid Square Selector'
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, min(panel_w, 1200), min(panel_h, 800))
    cv2.setMouseCallback(win, on_click)

    while True:
        cv2.imshow(win, make_panel())
        key = cv2.waitKey(30) & 0xFF
        if key == 13 or key == ord('\r'):  # Enter
            break
        elif key == ord('q'):
            selected.clear()
            break
    cv2.destroyWindow(win)
    return list(selected)

# ─── Step 3: 選択マスからpx/mm較正 ──────────────────────────

def calibrate_from_squares(squares, selected_indices):
    """選択した正方形の平均サイズから px/mm を計算"""
    sizes = []
    for i in selected_indices:
        x, y, w, h = squares[i][:4]
        sizes.append((w + h) / 2.0)
    if not sizes:
        return None
    avg_px = np.mean(sizes)
    px_per_mm = avg_px / GRID_MM
    return px_per_mm, avg_px

# ─── Step 4: 8点アノテーション → 面積計算 ───────────────────

def annotate_squid_area(bgr, px_per_mm, name):
    """
    餌の輪郭を8点クリックで指定し、ポリゴン面積(mm²)を返す。
    Step1: 全体表示 → 餌の中心をクリックしてズーム領域を指定
    Step2: ズーム表示 → 8点アノテーション
    クリック: 点を追加  z: 直前の点を削除  r: 全部やり直し  Enter: 確定  q: スキップ
    """
    N_POINTS = 8
    h, w = bgr.shape[:2]
    win = f'Squid Annotation — {name}'
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    # ── Step1: 全体表示 → 餌の中心クリックでズーム範囲決定 ──
    overview_scale = min(900 / h, 700 / w, 1.0)
    overview = cv2.resize(bgr, (int(w * overview_scale), int(h * overview_scale)))
    center_click = [None]

    def on_center(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            center_click[0] = (x, y)

    cv2.setMouseCallback(win, on_center)
    cv2.resizeWindow(win, overview.shape[1], overview.shape[0])

    while center_click[0] is None:
        tmp = overview.copy()
        cv2.putText(tmp, '餌の中心をクリック → ズームして8点アノテーションへ  q:スキップ',
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
        cv2.imshow(win, tmp)
        key = cv2.waitKey(30) & 0xFF
        if key == ord('q'):
            cv2.destroyWindow(win)
            return None

    cx_o = int(center_click[0][0] / overview_scale)
    cy_o = int(center_click[0][1] / overview_scale)

    # ズーム範囲: 餌周辺 ±200px（元解像度）
    ZOOM_R = 200
    x1 = max(0, cx_o - ZOOM_R); x2 = min(w, cx_o + ZOOM_R)
    y1 = max(0, cy_o - ZOOM_R); y2 = min(h, cy_o + ZOOM_R)
    crop = bgr[y1:y2, x1:x2]

    zoom_scale = min(800 / crop.shape[0], 800 / crop.shape[1], 1.0)
    # ズームが足りなければ拡大
    zoom_scale = max(zoom_scale, 2.0) if (x2-x1) < 600 else zoom_scale
    base_zoom = cv2.resize(crop, (int(crop.shape[1]*zoom_scale), int(crop.shape[0]*zoom_scale)))

    # ── Step2: ズーム表示で8点アノテーション ──
    pts_disp = []   # ズーム表示座標
    pts_orig = []   # 元画像座標

    def redraw():
        img = base_zoom.copy()
        n = len(pts_disp)
        if n >= 3:
            poly = np.array(pts_disp, dtype=np.int32)
            cv2.polylines(img, [poly], isClosed=True, color=(0, 220, 80), thickness=2)
            area_px2 = 0.5 * abs(sum(
                pts_orig[i][0] * pts_orig[(i+1)%n][1] - pts_orig[(i+1)%n][0] * pts_orig[i][1]
                for i in range(n)
            ))
            area_mm2 = area_px2 / (px_per_mm ** 2)
            cv2.putText(img, f'面積: {area_mm2:.1f} mm2', (10, img.shape[0] - 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 80), 2)
        for i, (px, py) in enumerate(pts_disp):
            cv2.circle(img, (px, py), 8, (0, 200, 255), -1)
            cv2.putText(img, str(i+1), (px+10, py-6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
        status = f'{n}/{N_POINTS}点'
        cv2.putText(img, f'{status}  z:1点戻る  r:やり直し  Enter:確定  q:スキップ',
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 200, 200), 1)
        return img

    def on_click(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        # ズーム座標 → 元画像座標
        xo = x1 + x / zoom_scale
        yo = y1 + y / zoom_scale
        pts_disp.append((x, y))
        pts_orig.append((xo, yo))

    cv2.setMouseCallback(win, on_click)
    cv2.resizeWindow(win, base_zoom.shape[1], base_zoom.shape[0])

    while True:
        cv2.imshow(win, redraw())
        key = cv2.waitKey(30) & 0xFF
        if key == ord('z') and pts_disp:
            pts_disp.pop(); pts_orig.pop()
        elif key == ord('r'):
            pts_disp.clear(); pts_orig.clear()
        elif key in (13, 10):
            if len(pts_orig) >= 3:
                break
        elif key == ord('q'):
            cv2.destroyWindow(win)
            return None

    cv2.destroyWindow(win)

    # Shoelace formula で面積計算
    n = len(pts_orig)
    area_px2 = 0.5 * abs(sum(
        pts_orig[i][0] * pts_orig[(i+1)%n][1] - pts_orig[(i+1)%n][0] * pts_orig[i][1]
        for i in range(n)
    ))
    area_mm2 = area_px2 / (px_per_mm ** 2)
    print(f'  面積: {area_mm2:.2f} mm²  ({n}点)')
    return area_mm2, pts_orig

# ─── メイン処理 ──────────────────────────────────────────────

def process_one(name, show_debug=True):
    photo_path = find_photo(name)
    use_video_frame = False

    print(f'\n{"="*55}')
    print(f'対象: {name}')

    if not photo_path:
        print(f'  写真なし → 動画フレームを使用')
        bgr = video_frame_to_bgr(name, t_sec=5.0)
        use_video_frame = True
    else:
        print(f'写真: {os.path.basename(photo_path)}')
        bgr = heic_to_bgr(photo_path)

    if bgr is None:
        print('[ERROR] 画像読み込み失敗')
        return None

    print(f'  解像度: {bgr.shape[1]}×{bgr.shape[0]}')

    redo_area = '--redo-area' in sys.argv

    # 較正済みpx_per_mmを再利用するか
    saved_ppm = None
    if redo_area and os.path.exists(FOOD_JSON):
        with open(FOOD_JSON, encoding='utf-8') as f:
            saved = json.load(f)
        if name in saved and saved[name].get('px_per_mm'):
            saved_ppm = saved[name]['px_per_mm']
            print(f'  較正済み px_per_mm={saved_ppm:.2f} を再利用')

    if saved_ppm:
        px_per_mm = saved_ppm
        avg_px = px_per_mm * GRID_MM
        selected = []
    else:
        # 正方形候補検出
        print('  グリッド正方形を検出中...')
        squares = detect_grid_squares(bgr)
        print(f'  候補: {len(squares)}個')

        if not squares:
            fallback_ppm = avg_px_per_mm()
            print(f'  正方形未検出 → 既存の中央値 px_per_mm={fallback_ppm:.2f} を使用')
            px_per_mm = fallback_ppm
            avg_px = px_per_mm * GRID_MM
            selected = []
        else:
            # オリジナル画像に候補を重ねてプレビュー保存
            if show_debug:
                dbg = bgr.copy()
                for i, (x, y, w, h, score) in enumerate(squares):
                    cv2.rectangle(dbg, (x, y), (x+w, y+h), (0, 200, 255), 3)
                    cv2.putText(dbg, str(i+1), (x+4, y+30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 255), 2)
                scale = min(900 / bgr.shape[0], 700 / bgr.shape[1], 1.0)
                preview = cv2.resize(dbg, (int(bgr.shape[1]*scale), int(bgr.shape[0]*scale)))
                prev_path = os.path.join(OUTPUT_DIR, f'{name}_grid_debug.jpg')
                cv2.imwrite(prev_path, preview)
                print(f'  デバッグ画像: {prev_path}')

            # ユーザー選択UI
            selected = show_square_selector(bgr, squares)
            if not selected:
                print('  スキップ')
                return None

            px_per_mm, avg_px = calibrate_from_squares(squares, selected)
            print(f'  較正: {len(selected)}個選択  平均{avg_px:.1f}px = 5mm  → {px_per_mm:.2f} px/mm')

    # 餌面積測定（8点アノテーション）
    print('  餌の輪郭を8点でアノテーションしてください...')
    squid_result = annotate_squid_area(bgr, px_per_mm, name)
    area_mm2  = squid_result[0] if squid_result else None
    area_pts  = squid_result[1] if squid_result else None

    result = {
        'px_per_mm':    round(px_per_mm, 3),
        'grid_px_avg':  round(avg_px, 1),
        'grid_count':   len(selected),
        'area_mm2':     round(area_mm2, 2) if area_mm2 else None,
        'area_pts_px':  [[round(x, 1), round(y, 1)] for x, y in area_pts] if area_pts else None,
    }

    # food_area.json に保存
    data = {}
    if os.path.exists(FOOD_JSON):
        with open(FOOD_JSON, encoding='utf-8') as f:
            data = json.load(f)
    data[name] = result
    with open(FOOD_JSON, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f'  保存: {FOOD_JSON}')
    return result


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('使い方: python3 measure_food.py "動画名"')
        print('        python3 measure_food.py --all   # 全動画を順番に処理')
        sys.exit(1)

    if sys.argv[1] == '--all':
        import glob
        jpgs = sorted(glob.glob(os.path.join(OUTPUT_DIR, '*_trajectory.jpg')))
        names = [os.path.basename(j).replace('_trajectory.jpg', '') for j in jpgs]
        # 未処理のみ
        done = {}
        if os.path.exists(FOOD_JSON):
            with open(FOOD_JSON) as f:
                done = json.load(f)
        targets = [n for n in names if n not in done]
        print(f'未処理: {len(targets)}本')
        for name in targets:
            process_one(name)
    else:
        process_one(sys.argv[1])
