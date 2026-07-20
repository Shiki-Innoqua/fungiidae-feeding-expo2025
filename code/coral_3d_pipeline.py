#!/usr/bin/env python3
"""
coral_3d_pipeline.py — 3D trajectory visualisation pipeline (exploratory).

Projects 2D food-particle tracking trajectories onto the CT-derived 3D coral
surface mesh and generates visualisation figures used during analysis.

Goals:
  1. 2D trajectory → 3D mesh overlay (centre-of-mass path + contact band)
  2. Time × height profile plot
  3. Septal ridge detection and crossing analysis

Note: This script was used for exploratory 3D visualisation during data analysis.
The production 3D slope computation used in the final statistical analysis
is compute_3d.py.

Input:
  coral_output/*_trajectory.csv        — per-video 2D tracking trajectory
  EXPO Papar/3D_Output_final/*.obj     — CT-derived 3D mesh files
  coral_output/mesh_anchors.json
  coral_output/video_anchors.json

Output:
  coral_output/*_3d_trajectory.png
  coral_output/*_height_profile.png

Paper reference: §2.3 (3D morphological characterisation)
"""

import os, sys, csv, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import cv2
import trimesh
from scipy import ndimage
from scipy.ndimage import uniform_filter1d

# ===== 設定 =====
CSV_PATH    = "/Users/apple/coral_output/8 5① A群_1_動画_trajectory.csv"
MESH_PATH   = "/Users/apple/EXPO Papar/3D_Output_final/1_3D_mesh.obj"
VIDEO_FRAME = "/Users/apple/coral_output/frame_30s.jpg"   # スケール確認用フレーム
OUTPUT_DIR  = "/Users/apple/coral_output"

PX_PER_MM   = 10.5   # ルーラーから取得（自動検出が失敗した場合のフォールバック）
GRID_MM     = 5.0

# ===== 手動回転オフセット（3点アンカー設定済みなら 0.0 推奨）=====
# registration_check.png で向きがずれる場合だけ微調整に使用
MANUAL_ROT_OFFSET_DEG = 0.0

# ===== アンカーファイル =====
MESH_ANCHORS_JSON  = '/Users/apple/coral_output/mesh_anchors.json'
VIDEO_ANCHORS_JSON = '/Users/apple/coral_output/video_anchors.json'


# ========== Step 1: CSVから軌跡読み込み ==========

def load_trajectory(csv_path):
    """検出済みフレームの (time_sec, cx_px, cy_px, area_px) を返す"""
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["detected"] == "True" and r["cx_px"]:
                rows.append({
                    "t":    float(r["time_sec"]),
                    "cx":   float(r["cx_px"]),
                    "cy":   float(r["cy_px"]),
                    "area": float(r["area_px"]),
                })
    return rows


# ========== Step 2: スケール較正（ルーラー） ==========

def calibrate_scale_from_ruler(bgr, px_col_max=80):
    """
    左端ルーラーの1mmティック間隔からpx/mmを計算する。
    """
    strip = bgr[:, :px_col_max]
    gray  = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 30, 80)
    proj  = edges.sum(axis=1).astype(float)
    smooth = uniform_filter1d(proj, size=5)
    thresh = smooth.mean() * 1.5
    peaks = [i for i in range(2, len(smooth)-2)
             if smooth[i] == smooth[i-2:i+3].max() and smooth[i] > thresh]
    if len(peaks) < 5:
        return None
    gaps = np.diff(peaks)
    med = np.median(gaps)
    valid = gaps[(gaps > med*0.5) & (gaps < med*2.0)]
    return float(np.median(valid)) if len(valid) >= 3 else None


# ========== Step 3: 2D サンゴ口軸検出 ==========

def detect_mouth_axis_2d(bgr):
    """
    動画フレームからサンゴ口（縦長の暗い中央構造）の長軸方向を返す。
    戻り値: (center_x, center_y, angle_deg)  口の長軸角度（0-180°）
    """
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    # サンゴ領域を検出（暗赤色）
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask1 = cv2.inRange(hsv, np.array([0, 60, 20]),  np.array([20, 255, 160]))
    mask2 = cv2.inRange(hsv, np.array([160, 60, 20]), np.array([180, 255, 160]))
    coral = cv2.morphologyEx(cv2.bitwise_or(mask1, mask2),
                              cv2.MORPH_CLOSE, np.ones((15,15),np.uint8))
    cnts, _ = cv2.findContours(coral, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    largest = max(cnts, key=cv2.contourArea)
    coral_mask = np.zeros((h,w), dtype=np.uint8)
    cv2.drawContours(coral_mask, [largest], -1, 255, -1)

    # サンゴ中心付近（内側30%）を切り出す
    M = cv2.moments(largest)
    if M["m00"] == 0:
        return None
    cx = int(M["m10"]/M["m00"])
    cy = int(M["m01"]/M["m00"])

    # 内側マスク（中心から半径の30%以内）
    area = cv2.contourArea(largest)
    r_inner = int(np.sqrt(area/np.pi) * 0.35)
    inner_mask = np.zeros((h,w), dtype=np.uint8)
    cv2.circle(inner_mask, (cx,cy), r_inner, 255, -1)
    inner_mask = cv2.bitwise_and(inner_mask, coral_mask)

    # 内側を暗さ（低輝度）でマスク → 口の谷
    v = hsv[:,:,2]
    dark_thresh = int(np.percentile(v[inner_mask>0], 35))
    mouth_area  = (v < dark_thresh) & (inner_mask > 0)

    if mouth_area.sum() < 100:
        return None

    ys, xs = np.where(mouth_area)
    # PCAで長軸方向を求める
    pts = np.column_stack([xs, ys]).astype(float)
    mean = pts.mean(axis=0)
    cov  = np.cov(pts.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    major_vec = eigvecs[:, np.argmax(eigvals)]
    angle_deg = np.degrees(np.arctan2(major_vec[1], major_vec[0])) % 180
    return (float(mean[0]), float(mean[1]), float(angle_deg))


# ========== Step 4: 3D メッシュ口軸検出 ==========

def detect_mouth_axis_3d(mesh):
    """
    メッシュ上面（Z最大側）中心付近の谷（低Z）から口の長軸を返す。
    戻り値: (cx, cy, angle_deg)  メッシュXY空間での口長軸角度
    """
    verts = mesh.vertices  # (N, 3)

    # 上面を想定: Zが高い頂点が表面
    z_max = verts[:,2].max()
    z_min = verts[:,2].min()

    # XY中心付近（全体の40%以内）に絞る
    cx3d = verts[:,0].mean()
    cy3d = verts[:,1].mean()
    r_xy = min(np.ptp(verts[:,0]), np.ptp(verts[:,1])) * 0.3
    in_center = (
        ((verts[:,0] - cx3d)**2 + (verts[:,1] - cy3d)**2) < r_xy**2
    )

    center_verts = verts[in_center]
    if len(center_verts) < 50:
        return None

    # Z値が低い（谷）頂点 = 口部分
    z_thresh = np.percentile(center_verts[:,2], 30)
    mouth_verts = center_verts[center_verts[:,2] < z_thresh]

    if len(mouth_verts) < 20:
        return None

    pts  = mouth_verts[:, :2].astype(float)
    mean = pts.mean(axis=0)
    cov  = np.cov(pts.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    major_vec = eigvecs[:, np.argmax(eigvals)]
    angle_deg = np.degrees(np.arctan2(major_vec[1], major_vec[0])) % 180
    return (float(mean[0]), float(mean[1]), float(angle_deg))


# ========== Step 5: 2D→3D 座標変換 ==========

def detect_coral_ellipse_2d(bgr):
    """動画フレームのサンゴ輪郭楕円を返す (中心px, 長径px, 傾き度)"""
    h, w = bgr.shape[:2]

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(hsv, np.array([0, 60, 20]),   np.array([20, 255, 160]))
    m2 = cv2.inRange(hsv, np.array([160, 60, 20]), np.array([180, 255, 160]))
    coral_raw = cv2.morphologyEx(cv2.bitwise_or(m1, m2),
                                  cv2.MORPH_CLOSE, np.ones((15,15), np.uint8))

    # Step1: 全体の重心を取得（粗い推定）
    mom = cv2.moments(coral_raw)
    if mom['m00'] < 5000:
        return None
    rough_cx = mom['m10'] / mom['m00']
    rough_cy = mom['m01'] / mom['m00']

    # Step2: 重心から中央領域のみを残す（半径40%の円形ROI）
    # サンゴが画像の40%程度を占めると仮定
    roi_r = int(min(h, w) * 0.40)
    ys, xs = np.ogrid[:h, :w]
    roi_mask = ((xs - rough_cx)**2 + (ys - rough_cy)**2) <= roi_r**2
    coral = (coral_raw > 0) & roi_mask
    coral = coral.astype(np.uint8) * 255

    # Step3: ROI内の最大輪郭で楕円フィット
    cnts, _ = cv2.findContours(coral, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    cnt = max(cnts, key=cv2.contourArea)
    if len(cnt) < 5:
        return None

    ell = cv2.fitEllipse(cnt)
    cx, cy = ell[0]
    MA_px, ma_px = max(ell[1]), min(ell[1])

    # アスペクト比チェック（MA/ma < 1.8）
    if MA_px / max(ma_px, 1) > 1.8:
        return None

    return {
        "cx": float(cx), "cy": float(cy),
        "MA_px": float(MA_px), "ma_px": float(ma_px),
        "angle": float(ell[2]),
    }


def detect_coral_ellipse_3d(mesh):
    """メッシュXY投影の輪郭楕円を返す (中心mu, 長径mu, 傾き度)"""
    from scipy.spatial import ConvexHull
    vxy = mesh.vertices[:, :2].astype(np.float32)
    step = max(1, len(vxy) // 10000)
    hull = ConvexHull(vxy[::step])
    pts  = vxy[::step][hull.vertices].reshape(-1, 1, 2)
    if len(pts) < 5:
        return None
    ell = cv2.fitEllipse(pts)
    return {
        "cx": float(ell[0][0]), "cy": float(ell[0][1]),
        "MA_mu": float(max(ell[1])), "ma_mu": float(min(ell[1])),
        "angle": float(ell[2]),
    }


def detect_mouth_2d(bgr):
    """
    動画フレームのひだ（放射状のエッジ）がHough直線として集まる収束点 = 口の中心。
    食物（白い正方形）と水平ライン（ルーラー）を除外して検出。
    戻り値: (cx_px, cy_px, dominant_septa_angle_deg) または None
    """
    from scipy.ndimage import gaussian_filter as gf
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    s_ch, v_ch = hsv[:, :, 1], hsv[:, :, 2]

    # サンゴマスク（彩度 > 120）
    coral_mask = cv2.morphologyEx((s_ch > 120).astype(np.uint8),
                                   cv2.MORPH_CLOSE, np.ones((30, 30), np.uint8))
    coral_mask = cv2.morphologyEx(coral_mask, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
    cnts, _ = cv2.findContours(coral_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    coral_clean = np.zeros((h, w), np.uint8)
    cv2.drawContours(coral_clean, [max(cnts, key=cv2.contourArea)], -1, 255, -1)

    # 食物除外（高輝度+低彩度）
    food_mask = cv2.dilate(((v_ch > 180) & (s_ch < 60)).astype(np.uint8),
                           np.ones((40, 40), np.uint8))

    # エッジ検出
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray[food_mask > 0] = 127
    gray[coral_clean == 0] = 127
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 30, 90)
    edges[coral_clean == 0] = 0
    edges[food_mask > 0] = 0

    # Houghライン（水平±20°を除外 → ひだ方向のみ残す）
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=40,
                             minLineLength=60, maxLineGap=20)
    if lines is None or len(lines) < 5:
        return None

    filtered = []
    septa_angles = []
    for l in lines:
        x1l, y1l, x2l, y2l = l[0]
        dx, dy = x2l - x1l, y2l - y1l
        angle = abs(np.degrees(np.arctan2(dy, dx))) % 180
        if 20 < angle < 160:
            filtered.append((x1l, y1l, x2l, y2l))
            septa_angles.append(angle)

    if len(filtered) < 5:
        return None

    # Hough収束投票（サンゴ内部のみ）
    vote_map = np.zeros((h, w), dtype=np.float32)
    ys_c, xs_c = np.where(coral_clean > 0)
    r_coral = int(min(ys_c.max() - ys_c.min(), xs_c.max() - xs_c.min()) / 2)
    for x1l, y1l, x2l, y2l in filtered[:120]:
        dx, dy = x2l - x1l, y2l - y1l
        length = np.hypot(dx, dy)
        if length < 1:
            continue
        for t in np.linspace(-r_coral * 1.5, r_coral * 1.5, 3000):
            px = int(x1l + dx / length * t)
            py = int(y1l + dy / length * t)
            if 0 <= px < w and 0 <= py < h and coral_clean[py, px] > 0:
                vote_map[py, px] += 1

    vote_smooth = gf(vote_map, sigma=15)
    vote_in = vote_smooth.copy()
    vote_in[coral_clean == 0] = 0
    peak_y, peak_x = np.unravel_index(np.argmax(vote_in), vote_in.shape)

    # 主ひだ方向（最頻角度）
    if septa_angles:
        hist, bins = np.histogram(septa_angles, bins=18, range=(0, 180))
        dom_angle = float(bins[np.argmax(hist)] + (bins[1] - bins[0]) / 2)
    else:
        dom_angle = 90.0

    return (float(peak_x), float(peak_y), dom_angle)


def _load_anchor_for_mesh(mesh_path):
    """mesh_anchors.json から対応するアンカーデータを返す（なければ None）"""
    if not os.path.exists(MESH_ANCHORS_JSON):
        return None
    try:
        with open(MESH_ANCHORS_JSON) as f:
            data = json.load(f)
        return data.get(os.path.basename(mesh_path))
    except Exception:
        return None


def _load_anchor_for_video(csv_path):
    """video_anchors.json から対応するアンカーデータを返す（なければ None）
    1. 動画名で完全一致検索
    2. 見つからない場合、同じ個体番号のA群アンカーにフォールバック
       （B群・C群はA群と同じ撮影設定のため）
    """
    if not os.path.exists(VIDEO_ANCHORS_JSON):
        return None
    try:
        with open(VIDEO_ANCHORS_JSON) as f:
            data = json.load(f)
        key = os.path.splitext(os.path.basename(csv_path))[0].replace('_trajectory', '')
        if key in data:
            return data[key]
        # フォールバック: 個体番号が同じA群アンカーを使用
        import re
        m = re.search(r'[A-Z]群_(\d+)_動画', key)
        if m:
            ind = m.group(1)
            for k, v in data.items():
                if re.search(rf'A群_{ind}_動画', k):
                    return v
        return None
    except Exception:
        return None


def detect_mouth_3d(mesh, grid_res=250, anchor=None):
    """
    3Dメッシュからサンゴ口（セプタ収束点）を検出。
    anchor が set_mesh_anchors.py の3点データを持つ場合はそれを優先使用。
    戻り値: (cx_mu, cy_mu, angle_deg, zi, xi_1d, yi_1d)
    """
    from scipy.interpolate import griddata
    from scipy.ndimage import gaussian_filter as gf

    verts = mesh.vertices
    x_min, x_max = verts[:,0].min(), verts[:,0].max()
    y_min, y_max = verts[:,1].min(), verts[:,1].max()
    step = max(1, len(verts) // 40000)
    sv = verts[::step]
    xi_1d = np.linspace(x_min, x_max, grid_res)
    yi_1d = np.linspace(y_min, y_max, grid_res)
    xi_2d, yi_2d = np.meshgrid(xi_1d, yi_1d)

    zi_lin = griddata(sv[:,:2], sv[:,2], (xi_2d, yi_2d), method="linear")
    zi_n   = griddata(sv[:,:2], sv[:,2], (xi_2d, yi_2d), method="nearest")
    zi     = np.where(np.isnan(zi_lin), zi_n, zi_lin)
    zi     = gf(zi, sigma=2)

    coral_mask = (~np.isnan(zi_lin)).astype(np.uint8) * 255
    coral_mask = cv2.morphologyEx(coral_mask, cv2.MORPH_CLOSE, np.ones((15,15), np.uint8))

    # === アンカーデータから口中心を取得 ===
    anchor_pts = anchor.get('points') if anchor else None
    if anchor_pts and len(anchor_pts) == 3:
        # 3点アンカー: center=points[1], 長軸=points[0]→points[2]
        cx_mu, cy_mu = float(anchor_pts[1][0]), float(anchor_pts[1][1])
        mouth_x = int(np.clip((cx_mu - xi_1d[0]) / (xi_1d[-1] - xi_1d[0]) * (grid_res - 1), 0, grid_res - 1))
        mouth_y = int(np.clip((cy_mu - yi_1d[0]) / (yi_1d[-1] - yi_1d[0]) * (grid_res - 1), 0, grid_res - 1))
        dx_a = anchor_pts[2][0] - anchor_pts[0][0]
        dy_a = anchor_pts[2][1] - anchor_pts[0][1]
        angle_deg = float(np.degrees(np.arctan2(dy_a, dx_a)) % 180)
        print(f"  3D口（3点アンカー）: mesh({cx_mu:.1f},{cy_mu:.1f}), 長軸:{angle_deg:.1f}°")

        zi_u8 = ((zi - zi.min()) / max(zi.max() - zi.min(), 1e-8) * 255).astype(np.uint8)
        dbg   = cv2.cvtColor(zi_u8, cv2.COLOR_GRAY2BGR)
        cv2.circle(dbg, (mouth_x, mouth_y), int(grid_res * 0.15), (0, 255, 255), 2)
        cv2.drawMarker(dbg, (mouth_x, mouth_y), (0, 255, 255), cv2.MARKER_CROSS, 20, 2)
        endA_gx = int(np.clip((anchor_pts[0][0] - xi_1d[0]) / (xi_1d[-1] - xi_1d[0]) * (grid_res-1), 0, grid_res-1))
        endA_gy = int(np.clip((anchor_pts[0][1] - yi_1d[0]) / (yi_1d[-1] - yi_1d[0]) * (grid_res-1), 0, grid_res-1))
        endB_gx = int(np.clip((anchor_pts[2][0] - xi_1d[0]) / (xi_1d[-1] - xi_1d[0]) * (grid_res-1), 0, grid_res-1))
        endB_gy = int(np.clip((anchor_pts[2][1] - yi_1d[0]) / (yi_1d[-1] - yi_1d[0]) * (grid_res-1), 0, grid_res-1))
        cv2.drawMarker(dbg, (endA_gx, endA_gy), (255, 200, 0), cv2.MARKER_DIAMOND, 14, 2)
        cv2.drawMarker(dbg, (endB_gx, endB_gy), (255, 200, 0), cv2.MARKER_DIAMOND, 14, 2)
        cv2.imwrite(os.path.join(OUTPUT_DIR, "dbg_3d_mouth.jpg"), cv2.flip(dbg, 0))
        return (cx_mu, cy_mu, angle_deg, zi, xi_1d, yi_1d)

    elif anchor and anchor.get('mouth_xy'):
        # 旧フォーマット（mouth_xyのみ）→ 中心はアンカー、角度はPCA
        cx_mu, cy_mu = float(anchor['mouth_xy'][0]), float(anchor['mouth_xy'][1])
        mouth_x = int(np.clip((cx_mu - xi_1d[0]) / (xi_1d[-1] - xi_1d[0]) * (grid_res - 1), 0, grid_res - 1))
        mouth_y = int(np.clip((cy_mu - yi_1d[0]) / (yi_1d[-1] - yi_1d[0]) * (grid_res - 1), 0, grid_res - 1))
        print(f"  3D口（mouth_xyアンカー）: mesh({cx_mu:.1f},{cy_mu:.1f})")
    else:
        # === Hough セプタリッジ収束（detect_mouth_2d と同じ原理） ===
        # Step 1: セプタリッジ強調 = 高さマップ - 重平滑化（低周波ドーム除去）
        zi_dome  = gf(zi, sigma=20)
        zi_ridge = zi - zi_dome          # セプタが正のリッジとして浮き上がる
        zi_ridge[coral_mask == 0] = 0.0

        # Step 2: リッジ画像を 8bit 変換してエッジ検出
        rmin, rmax = zi_ridge[coral_mask > 0].min(), zi_ridge[coral_mask > 0].max()
        ridge_u8 = np.clip((zi_ridge - rmin) / max(rmax - rmin, 1e-8) * 255, 0, 255).astype(np.uint8)
        ridge_u8[coral_mask == 0] = 0
        edges = cv2.Canny(cv2.GaussianBlur(ridge_u8, (3, 3), 0), 20, 60)
        edges[coral_mask == 0] = 0

        # Step 3: Hough 直線（水平 ±20° 除外 → セプタ方向のみ残す）
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=12,
                                 minLineLength=8, maxLineGap=5)
        filtered = []
        if lines is not None:
            for l in lines:
                x1l, y1l, x2l, y2l = l[0]
                dx_, dy_ = x2l - x1l, y2l - y1l
                angle = abs(np.degrees(np.arctan2(dy_, dx_))) % 180
                if 20 < angle < 160:
                    filtered.append((x1l, y1l, x2l, y2l))

        if len(filtered) >= 5:
            # Step 4: 収束投票（サンゴ内部のみ）
            vote_map = np.zeros((grid_res, grid_res), dtype=np.float32)
            r_ext = int(grid_res * 0.7)
            for x1l, y1l, x2l, y2l in filtered[:150]:
                dx_, dy_ = x2l - x1l, y2l - y1l
                length = np.hypot(dx_, dy_)
                if length < 1:
                    continue
                for t in np.linspace(-r_ext, r_ext, 3000):
                    px = int(x1l + dx_ / length * t)
                    py = int(y1l + dy_ / length * t)
                    if 0 <= px < grid_res and 0 <= py < grid_res and coral_mask[py, px] > 0:
                        vote_map[py, px] += 1
            vote_smooth = gf(vote_map, sigma=10)
            vote_smooth[coral_mask == 0] = 0
            mouth_y, mouth_x = np.unravel_index(np.argmax(vote_smooth), vote_smooth.shape)
            print(f"  Hough収束ライン数: {len(filtered)}, vote_peak={vote_smooth.max():.1f}")
        else:
            # フォールバック: サンゴ中心
            ys_c, xs_c = np.where(coral_mask > 0)
            mouth_x, mouth_y = int(xs_c.mean()), int(ys_c.mean())
            print(f"  WARNING: Houghライン不足({len(filtered)}) → 重心フォールバック")

        cx_mu = float(xi_1d[mouth_x])
        cy_mu = float(yi_1d[mouth_y])
        print(f"  3D口（Hough収束）: grid({mouth_x},{mouth_y}) → mesh({cx_mu:.1f},{cy_mu:.1f})")

    # === 口周辺 15%ROI 内の局所谷で長軸方向 ===
    r_roi = int(grid_res * 0.15)
    ys_g, xs_g = np.ogrid[:grid_res, :grid_res]
    roi_mask = ((xs_g - mouth_x)**2 + (ys_g - mouth_y)**2) <= r_roi**2
    roi_mask = roi_mask & (coral_mask > 0)

    zi_bg  = gf(zi, sigma=25)
    zi_rel = zi - zi_bg
    if roi_mask.sum() > 0:
        rel_thresh = np.percentile(zi_rel[roi_mask], 20)
        valley_mask = roi_mask & (zi_rel <= rel_thresh)
    else:
        valley_mask = roi_mask

    ys_v, xs_v = np.where(valley_mask)
    if len(ys_v) >= 10:
        pts       = np.column_stack([xs_v, ys_v]).astype(float)
        cov       = np.cov(pts.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        major     = eigvecs[:, np.argmax(eigvals)]
        angle_deg = float(np.degrees(np.arctan2(major[1], major[0])) % 180)
        print(f"  3D口の長軸方向: {angle_deg:.1f}°")
    else:
        angle_deg = 90.0

    # === デバッグ画像 ===
    zi_u8 = ((zi - zi.min()) / max(zi.max() - zi.min(), 1e-8) * 255).astype(np.uint8)
    dbg   = cv2.cvtColor(zi_u8, cv2.COLOR_GRAY2BGR)
    dbg[valley_mask, 2] = 200
    cv2.circle(dbg, (mouth_x, mouth_y), r_roi, (0, 255, 255), 2)
    cv2.drawMarker(dbg, (mouth_x, mouth_y), (0, 255, 255), cv2.MARKER_CROSS, 20, 2)
    cv2.imwrite(os.path.join(OUTPUT_DIR, "dbg_3d_mouth.jpg"), cv2.flip(dbg, 0))

    return (cx_mu, cy_mu, angle_deg, zi, xi_1d, yi_1d)


def refine_rotation_by_septa(bgr, mesh, vc, mc, video_r_px, mesh_r_mu, n_bins=720):
    """
    サンゴ口周辺のひだパターン（動画エッジ強度 vs メッシュZ値）を
    円形相互相関して回転ズレを返す（度）。
    """
    h, w = bgr.shape[:2]
    gray  = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.uint8)
    edges = cv2.Canny(gray, 20, 60).astype(float)

    angles = np.linspace(0, 2*np.pi, n_bins, endpoint=False)

    # 動画側: 指定半径リング上のエッジ強度
    vid_prof = np.zeros(n_bins)
    for i, a in enumerate(angles):
        x = int(round(vc[0] + video_r_px * np.cos(a)))
        y = int(round(vc[1] + video_r_px * np.sin(a)))
        if 0 <= x < w and 0 <= y < h:
            vid_prof[i] = edges[y, x]

    # 3D側: 指定半径リング上のZ値（近傍10頂点の最大値）
    verts = mesh.vertices
    mesh_prof = np.zeros(n_bins)
    for i, a in enumerate(angles):
        mx = mc[0] + mesh_r_mu * np.cos(a)
        my = mc[1] + mesh_r_mu * np.sin(a)
        dists = (verts[:, 0]-mx)**2 + (verts[:, 1]-my)**2
        k = min(10, len(dists)-1)
        top_idx = np.argpartition(dists, k)[:k]
        mesh_prof[i] = verts[top_idx, 2].max()

    # Y軸反転補正: 動画Y下向き正 ↔ メッシュY上向き正
    # 角度αの動画方向はメッシュでは-αに対応 → meshプロファイルを反転
    mesh_prof_flip = np.concatenate([[mesh_prof[0]], mesh_prof[1:][::-1]])

    # 円形相互相関（FFT）
    V = np.fft.rfft(vid_prof       - vid_prof.mean())
    M = np.fft.rfft(mesh_prof_flip - mesh_prof_flip.mean())
    corr = np.fft.irfft(V * np.conj(M), n=n_bins)
    best = int(np.argmax(corr))
    if best > n_bins // 2:
        best -= n_bins
    return best / n_bins * 360  # 度


def _build_height_grid(mesh, grid_res=200):
    """メッシュから補間済み高さグリッドを返す"""
    from scipy.interpolate import griddata
    from scipy.ndimage import gaussian_filter
    verts = mesh.vertices
    x_min, x_max = verts[:,0].min(), verts[:,0].max()
    y_min, y_max = verts[:,1].min(), verts[:,1].max()
    step = max(1, len(verts) // 40000)
    sv = verts[::step]
    xi_1d = np.linspace(x_min, x_max, grid_res)
    yi_1d = np.linspace(y_min, y_max, grid_res)
    xi_2d, yi_2d = np.meshgrid(xi_1d, yi_1d)
    zi = griddata(sv[:,:2], sv[:,2], (xi_2d, yi_2d), method="linear")
    zi_n = griddata(sv[:,:2], sv[:,2], (xi_2d, yi_2d), method="nearest")
    zi = np.where(np.isnan(zi), zi_n, zi)
    zi = gaussian_filter(zi, sigma=2)
    return zi, xi_1d, yi_1d, x_min, x_max, y_min, y_max


def scan_rotation_for_best_z(traj, video_cx, video_cy, mesh_cx, mesh_cy,
                               scale, px_per_mm, zi, xi_1d, yi_1d,
                               x_min, x_max, y_min, y_max, coarse_step=5):
    """
    回転角を粗→細でスキャンし、軌跡Z値の平均が最大になる角度を返す。
    採点: Z_mean - 0.5 × Z_std  (高くて安定している = 給餌面上)
    """
    grid_res = len(xi_1d)

    def eval_rot(rot_deg):
        ang = np.radians(rot_deg)
        cos_a, sin_a = np.cos(ang), np.sin(ang)
        zs = []
        for r in traj:
            dx_mm = (r["cx"] - video_cx) / px_per_mm
            dy_mm = -(r["cy"] - video_cy) / px_per_mm
            rx = dx_mm * cos_a - dy_mm * sin_a
            ry = dx_mm * sin_a + dy_mm * cos_a
            mx = mesh_cx + rx * scale
            my = mesh_cy + ry * scale
            ix = int(np.clip((mx - x_min) / (x_max - x_min) * (grid_res-1), 0, grid_res-1))
            iy = int(np.clip((my - y_min) / (y_max - y_min) * (grid_res-1), 0, grid_res-1))
            zs.append(zi[iy, ix])
        zs = np.array(zs)
        return zs.mean() - 0.5 * zs.std()

    # 粗スキャン（coarse_step度刻み）
    coarse_scores = [(rot, eval_rot(rot)) for rot in range(-180, 181, coarse_step)]
    best_coarse = max(coarse_scores, key=lambda x: x[1])[0]

    # 精密スキャン（±coarse_step内を1度刻み）
    fine_scores = [(rot, eval_rot(rot))
                   for rot in np.arange(best_coarse - coarse_step,
                                        best_coarse + coarse_step + 1, 1)]
    best_rot = max(fine_scores, key=lambda x: x[1])[0]
    best_score = max(fine_scores, key=lambda x: x[1])[1]
    print(f"  Z最大化スキャン: 粗={best_coarse}° → 精={best_rot}°  (score={best_score:.1f})")
    return float(best_rot)


def _cross2d(u, v):
    return u[0]*v[1] - u[1]*v[0]


def _lp(lx, ly, lh):
    """landscape(LX, LY) → portrait-equivalent (PX, PY). lh = landscape_height."""
    return (lh - ly, lx)


def _pl(xp, yp, lh):
    """portrait coords → landscape coords.  lh = landscape height (bgr.shape[0])."""
    return (yp, lh - xp)


def _apply_portrait_to_landscape(v_anchor, lh):
    """アンカー全座標を portrait → landscape 変換して新しい dict を返す。"""
    def pl(p):
        return list(_pl(p[0], p[1], lh))

    v = dict(v_anchor)
    if v.get('mouth_xy'):
        v['mouth_xy'] = pl(v['mouth_xy'])
    if v.get('points'):
        v['points'] = [pl(p) for p in v['points']]
    if v.get('coral_edge_4pts'):
        e4 = {k: pl(p) for k, p in v['coral_edge_4pts'].items()}
        v['coral_edge_4pts'] = e4
        lp2, rp2 = e4['left'], e4['right']
        tp2, bp2 = e4['top'],  e4['bottom']
        h_d = float(np.hypot(rp2[0]-lp2[0], rp2[1]-lp2[1]))
        v_d = float(np.hypot(bp2[0]-tp2[0], bp2[1]-tp2[1]))
        v['coral_diam_px'] = (h_d + v_d) / 2
        v['coral_center_px'] = [
            (lp2[0]+rp2[0]+tp2[0]+bp2[0])/4,
            (lp2[1]+rp2[1]+tp2[1]+bp2[1])/4,
        ]
    elif v.get('coral_center_px'):
        v['coral_center_px'] = pl(v['coral_center_px'])
    return v


def _anchor_needs_portrait_to_landscape(v_anchor, bgr):
    """bgr が landscape かつアンカー座標が portrait 空間にある場合 True を返す。"""
    if v_anchor is None or bgr is None:
        return False
    h_bgr, w_bgr = bgr.shape[:2]
    if w_bgr <= h_bgr:  # bgr が portrait → 変換不要
        return False
    # bgr が landscape のとき、portrait y 値は最大 w_bgr (≈1920) まで取りうる
    # h_bgr (≈1080) を超える y があれば portrait 座標と判断
    threshold = h_bgr * 1.1
    ys = []
    if v_anchor.get('mouth_xy'):
        ys.append(v_anchor['mouth_xy'][1])
    for p in v_anchor.get('points', []):
        ys.append(p[1])
    for p in v_anchor.get('coral_edge_4pts', {}).values():
        ys.append(p[1])
    return any(y > threshold for y in ys)


def build_transform(traj, mesh, px_per_mm, bgr):
    """
    動画座標 → メッシュXY座標への変換パラメータを計算。
    【3点アンカー登録】
    ・3点: 口中心 + 口スリット左端 + 口スリット右端
    ・サンゴ中心（水色十字）との位置関係で End_A/B の 180° 曖昧性を解消
    ・Z-scan 不要、MANUAL_ROT_OFFSET_DEG は微調整用に残す
    """
    # ---- Step A: 動画口中心（アンカー優先 → Hough自動検出）----
    v_anchor = _load_anchor_for_video(CSV_PATH)
    v_anchor_pts = v_anchor.get('points') if v_anchor else None

    # portrait座標でアノテーションされた landscape 動画の自動変換
    # （reannotate_video.py が landscape を 90°回転して portrait 表示した場合）
    if _anchor_needs_portrait_to_landscape(v_anchor, bgr):
        lh_land = bgr.shape[0]  # landscape height (e.g. 1080)
        print(f"  [portrait→landscape変換] bgr={bgr.shape[1]}x{bgr.shape[0]}, lh={lh_land}")
        v_anchor = _apply_portrait_to_landscape(v_anchor, lh_land)
        v_anchor_pts = v_anchor.get('points')

    # landscape動画（アンカーが landscape 座標で保存されている場合の portrait 変換）
    is_landscape = bool(v_anchor.get('landscape')) if v_anchor else False
    lh = int(v_anchor.get('landscape_height', 1080)) if v_anchor else 1080
    if is_landscape:
        print(f"  [landscape動画] landscape_height={lh}  → portrait変換を適用")
        if v_anchor_pts and len(v_anchor_pts) == 3:
            v_anchor_pts = [list(_lp(p[0], p[1], lh)) for p in v_anchor_pts]
        if v_anchor and v_anchor.get('coral_center_px'):
            cc = v_anchor['coral_center_px']
            v_anchor = dict(v_anchor)
            v_anchor['coral_center_px'] = list(_lp(cc[0], cc[1], lh))
        if v_anchor and v_anchor.get('coral_edge_4pts'):
            e4 = v_anchor['coral_edge_4pts']
            v_anchor['coral_edge_4pts'] = {
                k: list(_lp(p[0], p[1], lh)) for k, p in e4.items()
            }
            # 4点変換後の平均径を再計算
            e4t = v_anchor['coral_edge_4pts']
            lp, rp = e4t['left'], e4t['right']
            tp, bp = e4t['top'],  e4t['bottom']
            h_diam_t = float(np.hypot(rp[0]-lp[0], rp[1]-lp[1]))
            v_diam_t = float(np.hypot(bp[0]-tp[0], bp[1]-tp[1]))
            v_anchor['coral_diam_px'] = (h_diam_t + v_diam_t) / 2
            # coral_center_px は4点平均で再計算
            v_anchor['coral_center_px'] = [
                (lp[0]+rp[0]+tp[0]+bp[0])/4,
                (lp[1]+rp[1]+tp[1]+bp[1])/4,
            ]

    if v_anchor_pts and len(v_anchor_pts) == 3:
        video_cx, video_cy = float(v_anchor_pts[1][0]), float(v_anchor_pts[1][1])
        dx_v = v_anchor_pts[2][0] - v_anchor_pts[0][0]
        dy_v = v_anchor_pts[2][1] - v_anchor_pts[0][1]
        video_septa_angle = float(np.degrees(np.arctan2(dy_v, dx_v)) % 180)
        print(f"  動画口（3点アンカー）: ({video_cx:.0f},{video_cy:.0f}), スリット角度:{video_septa_angle:.1f}°")
    elif v_anchor and v_anchor.get('mouth_xy'):
        mxy = v_anchor['mouth_xy']
        if is_landscape:
            mxy = list(_lp(mxy[0], mxy[1], lh))
        video_cx, video_cy = float(mxy[0]), float(mxy[1])
        video_septa_angle = float(v_anchor.get('slit_angle_deg', 90.0))
        print(f"  動画口（mouth_xyアンカー）: ({video_cx:.0f},{video_cy:.0f}), 角度:{video_septa_angle:.1f}°")
    else:
        mouth_2d = detect_mouth_2d(bgr)
        if mouth_2d:
            video_cx, video_cy, video_septa_angle = mouth_2d
            print(f"  動画口収束点（Hough自動）: ({video_cx:.0f}, {video_cy:.0f}), ひだ角度: {video_septa_angle:.1f}°")
        else:
            video_cx = float(np.mean([r["cx"] for r in traj]))
            video_cy = float(np.mean([r["cy"] for r in traj]))
            video_septa_angle = 90.0
            print("  WARNING: 動画口収束点検出失敗 → 軌跡平均を使用")

    # ---- Step B: 3D口検出（アンカー優先）----
    anchor = _load_anchor_for_mesh(MESH_PATH)
    mesh_cx, mesh_cy, mesh_mouth_angle, zi, xi_1d, yi_1d = detect_mouth_3d(mesh, anchor=anchor)

    # ---- Step C: スケール（円フィットアンカー最優先 → 縁アンカー → 楕円 → フォールバック） ----
    e3d = detect_coral_ellipse_3d(mesh)
    coral_cx_m = e3d["cx"] if e3d else mesh_cx
    coral_cy_m = e3d["cy"] if e3d else mesh_cy
    coral_MA_mu = e3d["MA_mu"] if e3d else 500.0

    if v_anchor and v_anchor.get('circle_radius') and v_anchor.get('circle_center'):
        # 円フィットアンカー（最も精度が高い）
        circle_r_px = float(v_anchor['circle_radius'])
        cc = v_anchor['circle_center']
        coral_cx_v, coral_cy_v = float(cc[0]), float(cc[1])
        coral_diam_px = circle_r_px * 2
        fit_err = v_anchor.get('circle_fit_error_px', 0.0)
        px_to_mu_anchor = coral_MA_mu / coral_diam_px
        scale           = px_to_mu_anchor * px_per_mm
        coral_r_px      = circle_r_px
        coral_r_mu      = coral_MA_mu / 2
        print(f"  円フィットアンカー: center=({coral_cx_v:.0f},{coral_cy_v:.0f}) r={circle_r_px:.0f}px "
              f"フィット誤差={fit_err:.1f}px")
        print(f"  スケール（円フィット）: {px_to_mu_anchor:.4f} mu/px  "
              f"({coral_diam_px:.0f}px → {coral_MA_mu:.1f}mu)")
    elif v_anchor and v_anchor.get('coral_diam_px') and v_anchor.get('coral_center_px'):
        # 縁アンカーからスケールを直接計算（px_per_mm不要）
        coral_diam_px   = float(v_anchor['coral_diam_px'])
        coral_cx_v, coral_cy_v = float(v_anchor['coral_center_px'][0]), float(v_anchor['coral_center_px'][1])
        # 4点縁アンカーがあれば水平・垂直径の詳細を表示
        edge4 = v_anchor.get('coral_edge_4pts')
        if edge4:
            l, r = edge4['left'], edge4['right']
            t, b = edge4['top'],  edge4['bottom']
            h_diam = float(np.hypot(r[0]-l[0], r[1]-l[1]))
            v_diam = float(np.hypot(b[0]-t[0], b[1]-t[1]))
            print(f"  縁4点アンカー: 水平径={h_diam:.0f}px 垂直径={v_diam:.0f}px 平均={coral_diam_px:.0f}px")
        # px_to_mu: pixel → mesh_unit 直接変換（px_per_mm誤検出の影響ゼロ）
        px_to_mu_anchor = coral_MA_mu / coral_diam_px
        scale           = px_to_mu_anchor * px_per_mm
        coral_r_px      = coral_diam_px / 2
        coral_r_mu      = coral_MA_mu / 2
        print(f"  スケール（縁アンカー直接）: {px_to_mu_anchor:.4f} mu/px  ({coral_diam_px:.0f}px → {coral_MA_mu:.1f}mu)")
        print(f"  サンゴ中心: 動画({coral_cx_v:.0f},{coral_cy_v:.0f})  メッシュ({coral_cx_m:.1f},{coral_cy_m:.1f})")
    else:
        e2d = detect_coral_ellipse_2d(bgr)
        if e2d and e3d:
            coral_MA_mm     = e2d["MA_px"] / px_per_mm
            scale           = coral_MA_mu / coral_MA_mm
            coral_r_px      = e2d["MA_px"] / 2
            coral_r_mu      = coral_MA_mu / 2
            coral_cx_v, coral_cy_v = e2d["cx"], e2d["cy"]
            print(f"  楕円スケール: {scale:.3f} mu/mm  ({coral_MA_mm:.1f}mm → {coral_MA_mu:.1f}mu)")
            print(f"  サンゴ中心: 動画({coral_cx_v:.0f},{coral_cy_v:.0f})  メッシュ({coral_cx_m:.1f},{coral_cy_m:.1f})")
        else:
            scale           = 6.5
            coral_r_px      = 400.0
            coral_r_mu      = coral_MA_mu / 2
            coral_cx_v, coral_cy_v = video_cx, video_cy - 200.0
            print("  WARNING: 楕円検出失敗 → デフォルトスケール使用")

    # ---- Step D: 3点アンカーから回転角を計算 ----
    # スリット端点の距離（方向判定用、絶対値はスケールに影響しない）
    R_v = coral_r_px * 0.25   # 動画ピクセル単位
    R_m = R_v / px_per_mm * scale  # メッシュ単位

    # 動画: End_A（アンカーがあれば直接使用、なければセプタ角から推定）
    if v_anchor_pts and len(v_anchor_pts) == 3:
        end_A_v = (float(v_anchor_pts[0][0]), float(v_anchor_pts[0][1]))
        print(f"    動画 End_A（アンカー直接使用）: ({end_A_v[0]:.0f},{end_A_v[1]:.0f})")
    else:
        cos_v = np.cos(np.radians(video_septa_angle))
        sin_v = np.sin(np.radians(video_septa_angle))
        end1_v = (video_cx + R_v*cos_v, video_cy + R_v*sin_v)
        end2_v = (video_cx - R_v*cos_v, video_cy - R_v*sin_v)
        vcm_v = (video_cx - coral_cx_v, video_cy - coral_cy_v)
        if _cross2d(vcm_v, (end1_v[0]-coral_cx_v, end1_v[1]-coral_cy_v)) > 0:
            end_A_v = end1_v
        else:
            end_A_v = end2_v

    # 動画End_A を mm座標（Y反転）に変換
    end_A_v_mm = (
        (end_A_v[0] - video_cx) / px_per_mm,
        -(end_A_v[1] - video_cy) / px_per_mm,
    )

    # メッシュ: 端点A（3点アンカーがあれば直接使用、なければセプタ角から推定）
    anchor_pts = anchor.get('points') if anchor else None
    if anchor_pts and len(anchor_pts) == 3:
        end_A_m = (float(anchor_pts[0][0]), float(anchor_pts[0][1]))
        print(f"    メッシュ End_A（アンカー直接使用）: ({end_A_m[0]:.1f},{end_A_m[1]:.1f})")
    else:
        cos_m = np.cos(np.radians(mesh_mouth_angle))
        sin_m = np.sin(np.radians(mesh_mouth_angle))
        end1_m = (mesh_cx + R_m*cos_m, mesh_cy + R_m*sin_m)
        end2_m = (mesh_cx - R_m*cos_m, mesh_cy - R_m*sin_m)
        vcm_m = (mesh_cx - coral_cx_m, mesh_cy - coral_cy_m)
        if _cross2d(vcm_m, (end1_m[0]-coral_cx_m, end1_m[1]-coral_cy_m)) > 0:
            end_A_m = end1_m
        else:
            end_A_m = end2_m

    end_A_m_off = (end_A_m[0] - mesh_cx, end_A_m[1] - mesh_cy)

    # 回転角: End_A_v_mm → End_A_m_off の角度差
    angle_v = float(np.degrees(np.arctan2(end_A_v_mm[1], end_A_v_mm[0])))
    angle_m = float(np.degrees(np.arctan2(end_A_m_off[1], end_A_m_off[0])))
    rot_3pt = float(((angle_m - angle_v + 180) % 360) - 180)

    # 個体別オフセット（mesh_anchors.json の rot_offset_deg）+ グローバル微調整
    per_ind_offset = float(anchor.get('rot_offset_deg', 0.0)) if anchor else 0.0
    rot_deg = rot_3pt + per_ind_offset + MANUAL_ROT_OFFSET_DEG
    rot_deg = float(((rot_deg + 180) % 360) - 180)

    print(f"  3点アンカー登録:")
    print(f"    動画 End_A=({end_A_v[0]:.0f},{end_A_v[1]:.0f}) → mm方向:{angle_v:.1f}°")
    print(f"    メッシュ End_A=({end_A_m[0]:.1f},{end_A_m[1]:.1f}) → 方向:{angle_m:.1f}°")
    print(f"    3点回転={rot_3pt:.1f}°  個体オフセット:{per_ind_offset:+.1f}°  最終:{rot_deg:.1f}°")

    return {
        "rot_deg":      rot_deg,
        "scale":        scale,
        "video_cx":     video_cx,
        "video_cy":     video_cy,
        "mesh_cx":      mesh_cx,
        "mesh_cy":      mesh_cy,
        "px_per_mm":    px_per_mm,
        "px_to_mu":     scale / px_per_mm,
        "coral_r_px":   coral_r_px,
        "coral_r_mu":   coral_r_mu,
        "is_landscape": is_landscape,
        "landscape_h":  lh,
    }


def video_to_mesh_xy(cx_px, cy_px, tf):
    """動画ピクセル座標 → メッシュXY座標（px_to_mu で直接変換）"""
    # landscape動画の場合、まずportrait等価座標に変換
    if tf.get("is_landscape"):
        cx_px, cy_px = _lp(cx_px, cy_px, tf["landscape_h"])
    # 動画Y軸は下向き正、メッシュY軸は上向き正 → dyを反転
    dx_px =  (cx_px - tf["video_cx"])
    dy_px = -(cy_px - tf["video_cy"])
    # 回転
    ang = np.radians(tf["rot_deg"])
    rx = dx_px * np.cos(ang) - dy_px * np.sin(ang)
    ry = dx_px * np.sin(ang) + dy_px * np.cos(ang)
    # pixel → mesh_unit 直接変換（px_per_mm を介さないため横向き動画でも正確）
    px_to_mu = tf["px_to_mu"]
    mx = tf["mesh_cx"] + rx * px_to_mu
    my = tf["mesh_cy"] + ry * px_to_mu
    return mx, my


# ========== Step 6: レイキャストで高さ取得 ==========

def raycast_heights(traj, mesh, tf, squid_radius_mm=10.0):
    """
    各軌跡点(cx_px, cy_px) → メッシュ表面のZ値（高さ）を返す。
    squid_radius_mm 半径の円内を17点サンプリングして中央値を使用。
    口の裂け目や隔壁の隙間に「落ちない」よう、イカ片の立体サイズを考慮。
    戻り値: [(t, cx_px, cy_px, z_surface), ...]
    """
    from scipy.spatial import cKDTree

    ray_mesh = trimesh.ray.ray_triangle.RayMeshIntersector(mesh)
    FALLBACK_DIST_MU = 50.0
    v = mesh.vertices
    z60 = np.percentile(v[:, 2], 60)
    top_mask = v[:, 2] >= z60
    top_verts = v[top_mask]
    top_xy = top_verts[:, :2]
    top_z  = top_verts[:, 2]
    kd = cKDTree(top_xy)

    # イカ片サイズに対応したサンプル円（中心1点 + 半径r/2リング8点 + 半径rリング8点）
    scale = tf.get("scale", 1.0)   # mesh_unit / mm
    r_mu = squid_radius_mm * scale
    offsets = [(0.0, 0.0)]
    for ring_r in (r_mu / 2, r_mu):
        for ang in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            offsets.append((ring_r * np.cos(ang), ring_r * np.sin(ang)))

    results = []
    z_top = mesh.vertices[:, 2].max() + 10
    hit_direct = 0
    hit_fallback = 0

    for r in traj:
        mx, my = video_to_mesh_xy(r["cx"], r["cy"], tf)

        # 17点サンプリング → ヒット座標を収集
        hit_pts = []   # (sx, sy, z_hit)
        for dx, dy in offsets:
            sx, sy = mx + dx, my + dy
            origins    = np.array([[sx, sy, z_top]])
            directions = np.array([[0,  0, -1]])
            locs, _, _ = ray_mesh.intersects_location(origins, directions)
            if len(locs) > 0:
                hit_pts.append((sx, sy, float(locs[:, 2].max())))

        if len(hit_pts) > 0:
            z = float(np.median([p[2] for p in hit_pts]))
            hit_direct += 1

            # 平面フィット → 傾き算出（3点以上必要）
            if len(hit_pts) >= 3:
                A = np.array([[p[0], p[1], 1.0] for p in hit_pts])
                b_vec = np.array([p[2] for p in hit_pts])
                coef, _, _, _ = np.linalg.lstsq(A, b_vec, rcond=None)
                a, b_c = coef[0], coef[1]
                slope_deg = float(np.degrees(np.arctan(np.hypot(a, b_c))))
            else:
                slope_deg = float("nan")
        else:
            xy_dist, idx = kd.query([mx, my])
            if xy_dist <= FALLBACK_DIST_MU:
                z = float(top_z[idx])
                hit_fallback += 1
            else:
                z = float("nan")
            slope_deg = float("nan")

        results.append({
            "t":       r["t"],
            "cx":      r["cx"],
            "cy":      r["cy"],
            "area":    r["area"],
            "mx":      mx,
            "my":      my,
            "z":       z,
            "slope_deg": slope_deg,
        })

    total_hit = hit_direct + hit_fallback
    print(f"  直接ヒット:{hit_direct}  近傍フォールバック:{hit_fallback}  合計:{total_hit}/{len(traj)}")
    return results


# ========== Goal ①: 3Dメッシュ上に軌跡 + 帯を描画 ==========

def render_trajectory_on_mesh(mesh, results, tf, out_path):
    """
    メッシュを上から見下ろした投影図に軌跡（重心曲線）と帯を描画。
    論文用静止画として保存。
    """
    verts = mesh.vertices
    faces = mesh.faces

    # メッシュを上から投影（XY平面）
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))

    for ax_idx, (ax, view_name, elev, azim) in enumerate(zip(
        axes,
        ["Top view (feeding surface)", "Side view"],
        [90, 15],
        [0,  -60]
    )):
        ax.set_aspect("equal")

        if view_name.startswith("Top"):
            # 上面投影: ZでソートしてXY散布
            # パフォーマンスのため頂点を間引き
            step = max(1, len(verts)//50000)
            v = verts[::step]
            sc = ax.scatter(v[:,0], v[:,1], c=v[:,2],
                            cmap="terrain", s=0.1, alpha=0.3,
                            vmin=verts[:,2].min(), vmax=verts[:,2].max())
            plt.colorbar(sc, ax=ax, label="Z height (mesh units)")

            # 帯 + 軌跡の透過オーバーレイ
            valid = [r for r in results if not np.isnan(r["z"])]
            if valid:
                blob_r = [np.sqrt(r["area"] / np.pi) * tf["px_to_mu"]
                          for r in valid]
                n = len(valid)

                # ① 透過帯: 各フレームのブロブ円（薄め）
                for i, (r, br) in enumerate(zip(valid, blob_r)):
                    t_norm = i / max(n-1, 1)
                    color  = cm.plasma(t_norm)
                    circle = plt.Circle((r["mx"], r["my"]), br,
                                        color=color, alpha=0.12, linewidth=0)
                    ax.add_patch(circle)

                xs = [r["mx"] for r in valid]
                ys = [r["my"] for r in valid]
                ts = np.linspace(0, 1, n)

                # ② 経路線: 途中経路を細め・透過で描画
                for i in range(n - 1):
                    ax.plot([xs[i], xs[i+1]], [ys[i], ys[i+1]],
                            color=cm.plasma(ts[i]), linewidth=1.5, alpha=0.45,
                            solid_capstyle="round")

                # ③ スタート: 半透明の大きい円マーカー
                ax.scatter(xs[0], ys[0], s=200, color="limegreen",
                           alpha=0.75, zorder=6, edgecolors="white",
                           linewidths=1.5, label="Start")
                # ④ エンド: 半透明の大きい星マーカー
                ax.scatter(xs[-1], ys[-1], s=250, color="tomato",
                           alpha=0.75, zorder=6, marker="*",
                           edgecolors="white", linewidths=1.0, label="End")

            ax.set_xlabel("X (mesh units)")
            ax.set_ylabel("Y (mesh units)")
            ax.set_title(f"① Trajectory on 3D surface\n{view_name}")
            ax.legend(fontsize=8)

        else:
            # 側面図: X-Z
            step = max(1, len(verts)//50000)
            v = verts[::step]
            ax.scatter(v[:,0], v[:,2], c=v[:,1],
                       cmap="viridis", s=0.1, alpha=0.2)
            valid = [r for r in results if not np.isnan(r["z"])]
            if valid:
                xs = [r["mx"] for r in valid]
                zs = [r["z"]  for r in valid]
                ts = np.linspace(0, 1, len(valid))
                for i in range(len(valid)-1):
                    ax.plot([xs[i], xs[i+1]], [zs[i], zs[i+1]],
                            color=cm.plasma(ts[i]), linewidth=1.5, alpha=0.45,
                            solid_capstyle="round")
                ax.scatter(xs[0],  zs[0],  s=200, color="limegreen", alpha=0.75,
                           zorder=6, edgecolors="white", linewidths=1.5, label="Start")
                ax.scatter(xs[-1], zs[-1], s=250, color="tomato", alpha=0.75,
                           zorder=6, marker="*", edgecolors="white", linewidths=1.0, label="End")
                ax.legend(fontsize=8)
            ax.set_xlabel("X (mesh units)")
            ax.set_ylabel("Z height (mesh units)")
            ax.set_title(f"Side view")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Goal ①  : {out_path}")


# ========== Goal ②: 時刻 × 高さ グラフ ==========

def plot_height_profile(results, px_per_mm, mesh, tf, out_path):
    """横軸=時刻(秒)、縦軸=高さ(mm)のグラフを保存"""
    valid = [(r["t"], r["z"]) for r in results if not np.isnan(r["z"])]
    if not valid:
        print("Goal ②: 高さデータなし（レイキャスト未ヒット）")
        return

    ts, zs = zip(*valid)

    # Z の最小値を0基準、スケールでmm換算
    z_base = mesh.vertices[:,2].min()
    scale = tf["scale"]  # mu/mm
    zs_mm = [(z - z_base) / scale for z in zs]

    fig, ax = plt.subplots(figsize=(10, 4))
    sc = ax.scatter(ts, zs_mm, c=ts, cmap="plasma", s=20, zorder=3)
    ax.plot(ts, zs_mm, color="gray", linewidth=0.8, alpha=0.5)
    plt.colorbar(sc, ax=ax, label="Time (s)")

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Surface height above base (mm)")
    ax.set_title("② Food position height over time")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Goal ②  : {out_path}")


# ========== Goal ②-b: XZ平面プロファイル（水平距離 × 高さ）==========

def plot_xz_profile(results, mesh, tf, out_path):
    """
    横軸=累積水平移動距離(mm)、縦軸=高さ(mm)、時間カラーマップのグラフを保存。
    イカ片がサンゴ表面を這い上がる経路をXZ断面で可視化する。
    """
    valid = [r for r in results if not np.isnan(r["z"])]
    if not valid:
        print("Goal ②-b: 高さデータなし")
        return

    scale   = tf["scale"]          # mesh_unit / mm
    z_base  = mesh.vertices[:,2].min()

    # 累積水平距離（mm）を計算
    xs_mm = [0.0]
    for i in range(1, len(valid)):
        dmx = valid[i]["mx"] - valid[i-1]["mx"]
        dmy = valid[i]["my"] - valid[i-1]["my"]
        dist_mm = np.hypot(dmx, dmy) / scale
        xs_mm.append(xs_mm[-1] + dist_mm)

    zs_mm = [(r["z"] - z_base) / scale for r in valid]
    ts    = [r["t"] for r in valid]

    fig, ax = plt.subplots(figsize=(10, 4))
    sc = ax.scatter(xs_mm, zs_mm, c=ts, cmap="plasma", s=20, zorder=3)
    ax.plot(xs_mm, zs_mm, color="gray", linewidth=0.8, alpha=0.5)
    plt.colorbar(sc, ax=ax, label="Time (s)")

    ax.set_xlabel("Cumulative horizontal distance (mm)")
    ax.set_ylabel("Surface height above base (mm)")
    ax.set_title("② Food trajectory: XZ profile")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Goal ②-b: {out_path}")


# ========== Goal ④: 傾き（slope）プロファイル ==========

def plot_slope_profile(results, out_path):
    """横軸=時刻(s)、縦軸=傾き(度)のグラフを保存"""
    valid = [(r["t"], r["slope_deg"]) for r in results
             if not np.isnan(r.get("slope_deg", float("nan")))]
    if not valid:
        print("Goal ④: 傾きデータなし")
        return

    ts, slopes = zip(*valid)

    fig, ax = plt.subplots(figsize=(10, 4))
    sc = ax.scatter(ts, slopes, c=ts, cmap="plasma", s=20, zorder=3)
    ax.plot(ts, slopes, color="gray", linewidth=0.8, alpha=0.5)
    plt.colorbar(sc, ax=ax, label="Time (s)")

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Surface slope (degrees)")
    ax.set_title("④ Surface slope at food position over time")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Goal ④  : {out_path}")


# ========== Goal ③: ひだ（中隔）検出 + 帯との交差 ==========

def analyze_septa(mesh, results, tf, out_path):
    """
    メッシュ表面の尾根線（ひだ）を検出し、軌跡帯との交差を分析。
    手法: 上面投影グリッドでZ値の局所最大値（尾根）を検出。
    """
    verts = mesh.vertices
    valid = [r for r in results if not np.isnan(r["z"])]
    if not valid:
        print("Goal ③: 有効軌跡なし")
        return {}

    # --- 高さグリッドを生成（scipy.interpolate.griddata で滑らか補間） ---
    from scipy.interpolate import griddata
    from scipy.ndimage import gaussian_filter

    grid_res = 300
    x_min, x_max = verts[:,0].min(), verts[:,0].max()
    y_min, y_max = verts[:,1].min(), verts[:,1].max()

    # 頂点を間引いてグリッド補間（~80000点が速度と精度のバランス良）
    step = max(1, len(verts) // 80000)
    sv   = verts[::step]
    xi_1d = np.linspace(x_min, x_max, grid_res)
    yi_1d = np.linspace(y_min, y_max, grid_res)
    xi_2d, yi_2d = np.meshgrid(xi_1d, yi_1d)

    zi = griddata(sv[:, :2], sv[:, 2], (xi_2d, yi_2d), method="linear")
    # 欠損を最近傍で補完
    zi_near = griddata(sv[:, :2], sv[:, 2], (xi_2d, yi_2d), method="nearest")
    zi = np.where(np.isnan(zi), zi_near, zi)

    # Gaussianスムージングでノイズ除去（sigma=2: ~2グリッドセル幅）
    zi = gaussian_filter(zi, sigma=2)

    # --- 尾根（ひだ）検出 ---
    # 戦略: サンゴのひだは放射状の隆起 → 局所最大かつ高さがQ75以上
    from scipy.ndimage import maximum_filter, label

    # サイズ9の局所最大（ひだ幅に対応; ~3% of grid_res）
    local_max = (zi == maximum_filter(zi, size=9))

    # 高さ閾値: 上位25%（サンゴ表面の突起部分）
    z_thresh = np.percentile(zi[zi > zi.min() + 1], 75)
    ridge_mask = local_max & (zi >= z_thresh)

    labeled_ridges, n_ridges = label(ridge_mask)

    print(f"  検出ひだ数 (尾根): {n_ridges}")

    # --- 軌跡帯のグリッドマスク ---
    band_mask = np.zeros((grid_res, grid_res), dtype=bool)
    for r in valid:
        ix = int(np.clip((r["mx"] - x_min) / (x_max - x_min) * (grid_res-1), 0, grid_res-1))
        iy = int(np.clip((r["my"] - y_min) / (y_max - y_min) * (grid_res-1), 0, grid_res-1))
        # ブロブ半径をグリッド単位に変換
        blob_r_gu  = np.sqrt(r["area"] / np.pi) * tf["px_to_mu"] / (x_max-x_min) * grid_res
        blob_r_gu  = max(1, int(blob_r_gu))
        # 円を塗る
        rr, cc = np.ogrid[-blob_r_gu:blob_r_gu+1, -blob_r_gu:blob_r_gu+1]
        circle = rr**2 + cc**2 <= blob_r_gu**2
        y0, y1 = max(0, iy-blob_r_gu), min(grid_res, iy+blob_r_gu+1)
        x0, x1 = max(0, ix-blob_r_gu), min(grid_res, ix+blob_r_gu+1)
        cy0, cy1 = y0-(iy-blob_r_gu), y1-(iy-blob_r_gu)
        cx0, cx1 = x0-(ix-blob_r_gu), x1-(ix-blob_r_gu)
        if y1 > y0 and x1 > x0 and cy1 > cy0 and cx1 > cx0:
            band_mask[y0:y1, x0:x1] |= circle[cy0:cy1, cx0:cx1]

    # --- 交差するひだを特定 ---
    crossed = set()
    for i in range(1, n_ridges+1):
        if np.any(band_mask & (labeled_ridges == i)):
            crossed.add(i)

    print(f"  帯が通過したひだ数: {len(crossed)} / {n_ridges}")

    # --- 可視化 ---
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    ax = axes[0]
    im = ax.imshow(zi, origin="lower", cmap="terrain",
                   extent=[x_min,x_max,y_min,y_max])
    plt.colorbar(im, ax=ax, label="Z height")
    ax.set_title("Surface height map")
    ax.set_xlabel("X"); ax.set_ylabel("Y")

    ax = axes[1]
    ax.imshow(zi, origin="lower", cmap="gray",
              extent=[x_min,x_max,y_min,y_max], alpha=0.7)
    ridge_vis = ridge_mask.astype(float)
    ridge_vis[~ridge_mask] = np.nan
    ax.imshow(ridge_vis, origin="lower", cmap="Reds",
              extent=[x_min,x_max,y_min,y_max], alpha=0.8)
    # 軌跡帯
    band_vis = band_mask.astype(float)
    band_vis[~band_mask] = np.nan
    ax.imshow(band_vis, origin="lower", cmap="Blues",
              extent=[x_min,x_max,y_min,y_max], alpha=0.5)
    ax.set_title(f"③ Ridges (red) + Trajectory band (blue)\nCrossed: {len(crossed)}/{n_ridges}")
    ax.set_xlabel("X"); ax.set_ylabel("Y")

    ax = axes[2]
    # 通過したひだのみ強調
    crossed_mask = np.isin(labeled_ridges, list(crossed))
    ax.imshow(zi, origin="lower", cmap="gray",
              extent=[x_min,x_max,y_min,y_max], alpha=0.7)
    cv_vis = crossed_mask.astype(float)
    cv_vis[~crossed_mask] = np.nan
    ax.imshow(cv_vis, origin="lower", cmap="autumn",
              extent=[x_min,x_max,y_min,y_max], alpha=0.9)
    # 重心曲線を重ねる
    xs = [r["mx"] for r in valid]
    ys = [r["my"] for r in valid]
    ax.plot(xs, ys, "b-", linewidth=1.5, alpha=0.8)
    ax.set_title(f"Crossed ridges (orange/yellow)\nTrajectory (blue)")
    ax.set_xlabel("X"); ax.set_ylabel("Y")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Goal ③  : {out_path}")

    return {
        "total_ridges": n_ridges,
        "crossed_ridges": len(crossed),
        "crossing_ratio": len(crossed)/n_ridges if n_ridges else 0,
    }


# ========== メイン ==========

def main(csv_path=None, mesh_path=None, video_frame=None):
    global CSV_PATH, MESH_PATH, VIDEO_FRAME
    if csv_path:    CSV_PATH    = csv_path
    if mesh_path:   MESH_PATH   = mesh_path
    if video_frame: VIDEO_FRAME = video_frame

    name = os.path.splitext(os.path.basename(CSV_PATH))[0].replace("_trajectory", "")
    print(f"\n{'='*60}")
    print(f"サンプル: {name}")
    print(f"{'='*60}")

    # 軌跡読み込み
    traj = load_trajectory(CSV_PATH)
    print(f"軌跡点数: {len(traj)}")

    # スケール
    bgr = cv2.imread(VIDEO_FRAME)
    px_per_mm_auto = calibrate_scale_from_ruler(bgr)
    px_per_mm = px_per_mm_auto if px_per_mm_auto else PX_PER_MM
    print(f"スケール: {px_per_mm:.2f} px/mm")

    # 3Dメッシュ読み込み
    print("\n3Dメッシュ読み込み中...")
    mesh = trimesh.load(MESH_PATH, process=False)
    print(f"頂点: {len(mesh.vertices):,}  面: {len(mesh.faces):,}")

    # クサビライシはドーム状で給餌面（ひだ面）が上
    # CTスキャンのメッシュはZ値が高い方が底面なので上下反転する
    z_min_m = mesh.vertices[:, 2].min()
    z_max_m = mesh.vertices[:, 2].max()
    mesh.vertices[:, 2] = z_max_m + z_min_m - mesh.vertices[:, 2]
    print(f"Z反転後: Z {mesh.vertices[:,2].min():.1f} - {mesh.vertices[:,2].max():.1f} (高い方が給餌面)")

    # 変換パラメータ（楕円 + ひだ相互相関）
    print("\n位置合わせ中...")
    tf = build_transform(traj, mesh, px_per_mm, bgr)
    print(f"\n変換パラメータ:")
    print(f"  回転角  : {tf['rot_deg']:.1f}°")
    print(f"  スケール: {tf['scale']:.3f} mesh_unit/mm")

    # スケールパラメータを保存（summary.csv生成に使用）
    import json as _json
    _sp_path = os.path.join(OUTPUT_DIR, "scale_params.json")
    _sp = {}
    if os.path.exists(_sp_path):
        with open(_sp_path) as _f: _sp = _json.load(_f)
    _sp[name] = {"scale_mu_per_mm": tf["scale"], "z_base": float(mesh.vertices[:,2].min()),
                 "rot_deg": tf["rot_deg"], "px_per_mm": px_per_mm}
    with open(_sp_path, "w") as _f: _json.dump(_sp, _f, indent=2)

    # 高さマッピング（レイキャスト）
    print("\nレイキャスト中（時間がかかります）...")
    results = raycast_heights(traj, mesh, tf)
    hit = sum(1 for r in results if not np.isnan(r["z"]))
    print(f"ヒット率: {hit}/{len(results)}")

    # 高さCSV保存
    out_csv = os.path.join(OUTPUT_DIR, f"{name}_heights.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        fields = ["t","cx","cy","area","mx","my","z","slope_deg"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(results)
    print(f"高さCSV: {out_csv}")

    # Goal ① 3D可視化
    render_trajectory_on_mesh(
        mesh, results, tf,
        os.path.join(OUTPUT_DIR, f"{name}_3d_trajectory.png")
    )

    # Goal ② 高さプロファイル
    plot_height_profile(
        results, px_per_mm, mesh, tf,
        os.path.join(OUTPUT_DIR, f"{name}_height_profile.png")
    )

    # Goal ②-b XZプロファイル
    plot_xz_profile(
        results, mesh, tf,
        os.path.join(OUTPUT_DIR, f"{name}_xz_profile.png")
    )

    # Goal ④ 傾きプロファイル
    plot_slope_profile(
        results,
        os.path.join(OUTPUT_DIR, f"{name}_slope_profile.png")
    )

    # Goal ③ ひだ分析
    septa_stats = analyze_septa(
        mesh, results, tf,
        os.path.join(OUTPUT_DIR, f"{name}_septa_analysis.png")
    )
    if septa_stats:
        print(f"\nひだ交差統計:")
        for k,v in septa_stats.items():
            print(f"  {k}: {v}")

    # 登録確認: 動画フレームと3D高さマップを並べた比較画像
    save_registration_check(bgr, traj, mesh, tf, results,
        os.path.join(OUTPUT_DIR, f"{name}_registration_check.png"))

    print(f"\n全出力 → {OUTPUT_DIR}/")


def save_registration_check(bgr, traj, mesh, tf, results, out_path):
    """
    動画フレーム（軌跡オーバーレイ）と3D高さマップを並べて
    登録の精度を目視確認するための画像を保存する。
    """
    from scipy.interpolate import griddata
    from scipy.ndimage import gaussian_filter

    # ---- 3D高さマップ（上面投影） ----
    verts = mesh.vertices
    grid_res = 400
    x_min, x_max = verts[:,0].min(), verts[:,0].max()
    y_min, y_max = verts[:,1].min(), verts[:,1].max()
    step = max(1, len(verts)//80000)
    sv = verts[::step]
    xi_1d = np.linspace(x_min, x_max, grid_res)
    yi_1d = np.linspace(y_min, y_max, grid_res)
    xi_2d, yi_2d = np.meshgrid(xi_1d, yi_1d)
    zi = griddata(sv[:,:2], sv[:,2], (xi_2d,yi_2d), method="linear")
    zi_n = griddata(sv[:,:2], sv[:,2], (xi_2d,yi_2d), method="nearest")
    zi = np.where(np.isnan(zi), zi_n, zi)
    zi = gaussian_filter(zi, sigma=2)

    fig, axes = plt.subplots(1, 2, figsize=(14, 8))

    # 左: 動画フレーム + 軌跡
    ax = axes[0]
    h_bgr, w_bgr = bgr.shape[:2]
    ax.imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    pts = [(r["cx"], r["cy"]) for r in traj]
    if pts:
        xs_v, ys_v = zip(*pts)
        ts = np.linspace(0, 1, len(pts))
        for i in range(len(pts)-1):
            ax.plot([xs_v[i], xs_v[i+1]], [ys_v[i], ys_v[i+1]],
                    color=plt.cm.plasma(ts[i]), linewidth=2)
        ax.plot(xs_v[0],  ys_v[0],  "go", ms=8, label="Start")
        ax.plot(xs_v[-1], ys_v[-1], "r*", ms=10, label="End")
    # サンゴ楕円
    from matplotlib.patches import Ellipse
    e2d = detect_coral_ellipse_2d(bgr)
    if e2d:
        ell_patch = Ellipse(
            (e2d["cx"], e2d["cy"]), e2d["MA_px"], e2d["ma_px"],
            angle=e2d["angle"]-90, fill=False, edgecolor="cyan", linewidth=2
        )
        ax.add_patch(ell_patch)
        ax.plot(e2d["cx"], e2d["cy"], "c+", ms=12, mew=2)
    # 移動方向の矢印（開始→終了）
    if pts and len(pts) >= 2:
        ax.annotate("", xy=(xs_v[-1], ys_v[-1]), xytext=(xs_v[0], ys_v[0]),
                    arrowprops=dict(arrowstyle="->", color="white", lw=2))
    # 登録アンカー（ひだ収束点 = 口）
    ax.plot(tf["video_cx"], tf["video_cy"], "y*", ms=14, label="Mouth anchor (Hough septa)", zorder=6)
    ax.set_title("Video frame + detected trajectory\n(cyan=coral ellipse, yellow★=mouth/septa anchor)")
    ax.legend(fontsize=8)
    ax.axis("off")

    # 右: 3D高さマップ + 軌跡
    ax = axes[1]
    im = ax.imshow(zi, origin="lower", cmap="terrain",
                   extent=[x_min,x_max,y_min,y_max])
    plt.colorbar(im, ax=ax, label="Z height (mesh units)")
    valid = [r for r in results if not np.isnan(r["z"])]
    if valid:
        xs_m = [r["mx"] for r in valid]
        ys_m = [r["my"] for r in valid]
        ts = np.linspace(0, 1, len(valid))
        for i in range(len(valid)-1):
            ax.plot([xs_m[i], xs_m[i+1]], [ys_m[i], ys_m[i+1]],
                    color=plt.cm.plasma(ts[i]), linewidth=2)
        ax.plot(xs_m[0],  ys_m[0],  "go", ms=8, label="Start")
        ax.plot(xs_m[-1], ys_m[-1], "r*", ms=10, label="End")
    # メッシュ楕円
    e3d = detect_coral_ellipse_3d(mesh)
    if e3d:
        ell3 = Ellipse(
            (e3d["cx"], e3d["cy"]), e3d["MA_mu"], e3d["ma_mu"],
            angle=e3d["angle"]-90, fill=False, edgecolor="cyan", linewidth=2
        )
        ax.add_patch(ell3)
        ax.plot(e3d["cx"], e3d["cy"], "c+", ms=12, mew=2)
    # 移動方向の矢印
    if valid and len(valid) >= 2:
        ax.annotate("", xy=(xs_m[-1], ys_m[-1]), xytext=(xs_m[0], ys_m[0]),
                    arrowprops=dict(arrowstyle="->", color="white", lw=2))
    ax.plot(tf["mesh_cx"], tf["mesh_cy"], "y*", ms=14, label="Mouth anchor (Hough septa)", zorder=6)
    ax.set_title(f"3D mesh top view + mapped trajectory\n"
                 f"rot={tf['rot_deg']:.1f}°, scale={tf['scale']:.2f} mu/mm\n"
                 f"MANUAL_ROT_OFFSET={MANUAL_ROT_OFFSET_DEG:+.1f}°")
    ax.legend(fontsize=8)
    ax.set_xlabel("X (mesh units)"); ax.set_ylabel("Y (mesh units)")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"登録確認: {out_path}")


if __name__ == "__main__":
    main()
