#!/usr/bin/env python3
"""
compute_3d.py — Add CT-derived height_mm and slope_deg to per-frame tracking data.

Registers 2D video pixel coordinates onto the CT-derived 3D coral surface mesh
using a slit-anchored alignment pipeline, then samples surface height and local
slope from a 600×600 interpolated heightmap.

Transform pipeline (per video):
  video px (vx, vy)
    → offset from coral circle centre
    → scale by mm_per_px (from known coral radius vs. annotated circle fit)
    → rotate to align video oral-slit axis → mesh oral-slit axis
    → translate to mesh centroid
    → interpolate height_mm + slope_deg from CT heightmap (600×600 grid)

Input:
  coral_output/detail_points_v3.csv    — per-frame 2D data (built by build_dataset.py)
  coral_output/annotations_v3/*.json   — mm_per_px and slit orientation per video
  coral_output/mesh_anchors.json       — 3D mesh slit + centroid coordinates
  coral_output/radius_measured.json    — individual coral radii (mm)
  EXPO Papar/3D_Output_final/*.obj     — CT-derived 3D mesh files (one per individual)

Output:
  coral_output/detail_points_v3_3d.csv — input CSV with height_mm and slope_deg added

Usage:
  python compute_3d.py

Note: Update MESH_DIR path constant to the location of your .obj mesh files.
Paper reference: §2.3 (3D morphological characterisation), §3.6 (Surface slope)
"""
import os, json, math, re
import numpy as np
import trimesh
import pandas as pd
from scipy.interpolate import RegularGridInterpolator, NearestNDInterpolator

# ── Paths ─────────────────────────────────────────────────────────────
ANNOTATIONS_DIR = "/Users/apple/coral_output/annotations_v3"
DETAIL_CSV      = "/Users/apple/coral_output/detail_points_v3.csv"
OUTPUT_CSV      = "/Users/apple/coral_output/detail_points_v3_3d.csv"
MESH_DIR        = "/Users/apple/EXPO Papar/3D_Output_final"
MESH_ANCHORS    = "/Users/apple/coral_output/mesh_anchors.json"
RADIUS_JSON     = "/Users/apple/coral_output/radius_measured.json"
GRID_RES        = 600
SLOPE_DELTA     = 15.0   # mesh units for finite-difference slope (≈2 mm)
FRAME_INTERVAL  = 15     # seconds


# ── Build heightmap (same algorithm as rebuild_heights_v2.py) ─────────
def build_heightmap(mesh):
    v = mesh.vertices
    x_min, x_max = float(v[:, 0].min()), float(v[:, 0].max())
    y_min, y_max = float(v[:, 1].min()), float(v[:, 1].max())

    ix = ((v[:, 0] - x_min) / (x_max - x_min) * (GRID_RES - 1)).astype(int).clip(0, GRID_RES - 1)
    iy = ((v[:, 1] - y_min) / (y_max - y_min) * (GRID_RES - 1)).astype(int).clip(0, GRID_RES - 1)

    z_grid = np.full((GRID_RES, GRID_RES), -np.inf)
    np.maximum.at(z_grid, (iy, ix), v[:, 2])
    z_grid[z_grid == -np.inf] = np.nan

    valid = ~np.isnan(z_grid)
    if not valid.all():
        gy, gx = np.mgrid[0:GRID_RES, 0:GRID_RES]
        nn = NearestNDInterpolator(
            np.column_stack([gx[valid].ravel(), gy[valid].ravel()]),
            z_grid[valid].ravel()
        )
        nan_idx = ~valid
        z_grid[nan_idx] = nn(gx[nan_idx], gy[nan_idx])

    xi = np.linspace(x_min, x_max, GRID_RES)
    yi = np.linspace(y_min, y_max, GRID_RES)
    interp = RegularGridInterpolator(
        (yi, xi), z_grid, method='linear', bounds_error=False, fill_value=np.nan
    )
    return interp, float(v[:, 2].min()), x_min, x_max, y_min, y_max


def mesh_top_center(mesh):
    """Top-vertex centroid and 90th-pct radius in mesh units."""
    v = mesh.vertices
    z80 = np.percentile(v[:, 2], 80)
    top = v[v[:, 2] >= z80]
    cx, cy = float(top[:, 0].mean()), float(top[:, 1].mean())
    dists = np.sqrt((top[:, 0] - cx) ** 2 + (top[:, 1] - cy) ** 2)
    r_mu = float(np.percentile(dists, 90))
    return cx, cy, r_mu


# ── Load resources ────────────────────────────────────────────────────
print("Loading mesh anchors and radii…")
with open(MESH_ANCHORS) as f:
    mesh_anchors = json.load(f)
with open(RADIUS_JSON) as f:
    radius_data = json.load(f)

# Per-individual CT data
print("Building heightmaps (9 meshes)…")
ind_data = {}
for ind in range(1, 10):
    mesh_path = f"{MESH_DIR}/{ind}_3D_mesh.obj"
    mesh = trimesh.load(mesh_path, process=False)
    interp, z_base, x_min, x_max, y_min, y_max = build_heightmap(mesh)
    cx_mu, cy_mu, r_mu = mesh_top_center(mesh)
    r_mm = float(radius_data[str(ind)]['radius_mm'])
    scale_mu_per_mm = r_mu / r_mm   # mesh units per mm

    # Mesh slit direction from mesh_anchors (pts[0] → pts[2])
    key = f"{ind}_3D_mesh.obj"
    pts_m = mesh_anchors[key]['points']   # [[x,y], center[x,y], [x,y]]
    dx_m = pts_m[2][0] - pts_m[0][0]
    dy_m = pts_m[2][1] - pts_m[0][1]
    mesh_slit_angle = math.atan2(dy_m, dx_m)   # radians

    ind_data[ind] = dict(
        interp=interp, z_base=z_base,
        x_min=x_min, x_max=x_max, y_min=y_min, y_max=y_max,
        cx_mu=cx_mu, cy_mu=cy_mu,
        r_mu=r_mu, r_mm=r_mm, scale_mu_per_mm=scale_mu_per_mm,
        mesh_slit_angle=mesh_slit_angle,
        total_h_mm=(float(mesh.vertices[:, 2].max()) - z_base) / scale_mu_per_mm,
    )
    print(f"  Ind{ind}: center=({cx_mu:.1f},{cy_mu:.1f})  scale={scale_mu_per_mm:.4f} mu/mm  "
          f"slit={math.degrees(mesh_slit_angle):.1f}°")


# ── Per-video transform ───────────────────────────────────────────────
def lookup_height_slope(mx_arr, my_arr, d):
    """
    Given arrays of mesh-unit coordinates, return (height_mm, slope_deg).
    Slope uses central finite differences on the heightmap.
    """
    pts = np.column_stack([my_arr, mx_arr])   # (y, x) for RegularGridInterpolator
    z   = d['interp'](pts)

    # Finite-difference slope (4-point cross)
    delta = SLOPE_DELTA
    dpts_px = np.column_stack([my_arr, mx_arr + delta])
    dpts_mx = np.column_stack([my_arr, mx_arr - delta])
    dpts_py = np.column_stack([my_arr + delta, mx_arr])
    dpts_my = np.column_stack([my_arr - delta, mx_arr])
    dzx = (d['interp'](dpts_px) - d['interp'](dpts_mx)) / (2 * delta)  # dimensionless
    dzy = (d['interp'](dpts_py) - d['interp'](dpts_my)) / (2 * delta)
    slope_rad = np.arctan(np.sqrt(dzx**2 + dzy**2))

    # Height in mm
    h_mm = (z - d['z_base']) / d['scale_mu_per_mm']
    h_lo, h_hi = -2.0, d['total_h_mm'] * 1.1 + 2.0
    h_mm = np.where((h_mm >= h_lo) & (h_mm <= h_hi), h_mm, np.nan)

    return h_mm, np.degrees(slope_rad)


# ── Process each annotation JSON ──────────────────────────────────────
print("\nProcessing annotation JSONs…")

# Map (video_name, t_sec) → (height_mm, slope_deg)
point_3d = {}

for fname in sorted(os.listdir(ANNOTATIONS_DIR)):
    if not fname.endswith('.json'):
        continue
    name = fname[:-5]

    with open(os.path.join(ANNOTATIONS_DIR, fname)) as f:
        ann = json.load(f)

    ind_no    = ann.get('ind_no')
    mm_per_px = ann.get('mm_per_px')
    circle    = ann.get('circle')
    slit_pts  = ann.get('slit_pts')
    frame_data = ann.get('frame_data', {})

    if not all([ind_no, mm_per_px, circle, slit_pts, frame_data]):
        print(f"  SKIP (incomplete): {name}")
        continue

    d = ind_data[ind_no]

    # ── Scale: pixel → mesh units ─────────────────────────────────
    mu_per_px = mm_per_px * d['scale_mu_per_mm']

    # ── Rotation: video slit angle → mesh slit angle ──────────────
    sp = slit_pts   # [center, left_end, right_end] in video px
    v_dx = sp[2][0] - sp[1][0]
    v_dy = sp[2][1] - sp[1][1]
    v_angle = math.atan2(v_dy, v_dx)
    rot = d['mesh_slit_angle'] - v_angle
    cos_r, sin_r = math.cos(rot), math.sin(rot)

    # ── Video coral center (from circle fit) ──────────────────────
    cx_v = circle['cx']
    cy_v = circle['cy']

    # ── Collect valid frame coords ─────────────────────────────────
    start_sec = ann.get('start_sec', 0)
    vxs, vys, t_secs = [], [], []
    for fidx_str, fval in sorted(frame_data.items(), key=lambda x: int(x[0])):
        if not fval.get('excluded', False):
            fidx = int(fidx_str)
            t_sec = start_sec + fidx * FRAME_INTERVAL
            vxs.append(fval['vx'])
            vys.append(fval['vy'])
            t_secs.append(t_sec)

    if not vxs:
        continue

    vxs = np.array(vxs)
    vys = np.array(vys)

    # ── Apply transform: video px → mesh units ────────────────────
    dx = (vxs - cx_v) * mu_per_px
    dy = (vys - cy_v) * mu_per_px
    mxs = d['cx_mu'] + cos_r * dx - sin_r * dy
    mys = d['cy_mu'] + sin_r * dx + cos_r * dy

    # ── Height + slope ────────────────────────────────────────────
    h_mm, slope_deg = lookup_height_slope(mxs, mys, d)

    for t_sec, h, sl in zip(t_secs, h_mm, slope_deg):
        point_3d[(name, t_sec)] = (
            round(float(h), 4) if not np.isnan(h) else None,
            round(float(sl), 4) if not np.isnan(sl) else None,
        )

    valid_h = h_mm[~np.isnan(h_mm)]
    print(f"  {name}: {len(valid_h)}/{len(vxs)} pts  "
          f"height={valid_h.mean():.1f}±{valid_h.std():.1f} mm  "
          f"rot={math.degrees(rot):.1f}°"
          if len(valid_h) else f"  {name}: 0 valid height pts")


# ── Merge into detail_points_v3.csv ──────────────────────────────────
print("\nMerging 3D data into CSV…")
df = pd.read_csv(DETAIL_CSV)

heights   = []
slopes    = []
for _, row in df.iterrows():
    key = (row['name'], row['t_sec'])
    h, sl = point_3d.get(key, (None, None))
    heights.append(h)
    slopes.append(sl)

df['height_mm'] = heights
df['slope_deg'] = slopes

df.to_csv(OUTPUT_CSV, index=False)

n_h = df['height_mm'].notna().sum()
n_sl = df['slope_deg'].notna().sum()
print(f"\nOutput: {OUTPUT_CSV}")
print(f"  Rows with height_mm : {n_h} / {len(df)}")
print(f"  Rows with slope_deg : {n_sl} / {len(df)}")
print(f"\nheight_mm stats:\n{df['height_mm'].describe().round(3)}")
print(f"\nslope_deg stats:\n{df['slope_deg'].describe().round(3)}")
