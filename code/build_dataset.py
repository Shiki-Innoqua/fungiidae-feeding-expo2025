#!/usr/bin/env python3
"""
build_dataset.py — Build per-frame and per-video analysis datasets.

Reads all annotation JSONs from annotations_v3/, computes transport speed
between consecutive valid (non-excluded) frames (FRAME_INTERVAL = 15 s),
and joins with per-video weight, food area, and coral size measurements.

Input:
  annotations_v3/*.json    — per-video manual annotations (vx, vy per frame)
  radius_measured.json     — individual coral radii (mm)
  video_weights.json       — per-video food particle wet mass (g)
  food_area.json           — per-video food particle footprint area (mm²)

Output:
  detail_points_v3.csv     — one row per annotated frame
                             (speed_mm_s, cum_dist_mm, tilt_deg, weight_g, …)
  summary_v3.csv           — one row per video
                             (avg_speed_mm_s, total_dist_mm, n_points, stress_Pa, …)

Note: stress_Pa = weight_g × 9807 / food_area_mm2  [Pa]
      Per-video measured values (not group-level targets) are used throughout.

Usage:
  python build_dataset.py

Paper reference: §2.5 (Data processing and statistical analysis)
"""
import os, json, math, re
import pandas as pd

ANNOTATIONS_DIR  = "/Users/apple/coral_output/annotations_v3"
OUTPUT_DIR       = "/Users/apple/coral_output"
RADIUS_JSON      = "/Users/apple/coral_output/radius_measured.json"
VIDEO_WEIGHTS    = "/Users/apple/coral_output/video_weights.json"
FOOD_AREA        = "/Users/apple/coral_output/food_area.json"
FRAME_INTERVAL   = 15   # seconds between annotated frames

# ── Tilt by experiment day number (from filename "8 N") ───────────────────
TILT_BY_DAY = {
     5: 0.0,  6: 0.0,  7: 0.0,
     8: 90.0, 9: 90.0, 10: 90.0,
    11: 0.0, 12: 0.0, 13: 0.0,
    14: 90.0, 15: 90.0, 16: 90.0,
    17: 0.0,
}

# ── Known filename errors: video file is in C-group folder but named B-group ─
GROUP_OVERRIDE = {
    "8 9②B群_5_動画": "C",
    "8 9③B群_8_動画": "C",
}

TERM_CHARS = {"①": 1, "②": 2, "③": 3}


def parse_filename(name):
    """Return (day:int, term:int, group:str) from video stem."""
    m = re.search(r"8\s+(\d+)", name)
    day = int(m.group(1)) if m else None

    term = next((v for ch, v in TERM_CHARS.items() if ch in name), None)

    gm = re.search(r"([ABC])群", name)
    group = gm.group(1) if gm else None

    # Apply known filename corrections
    if name in GROUP_OVERRIDE:
        group = GROUP_OVERRIDE[name]

    return day, term, group


def main():
    with open(RADIUS_JSON)   as f: radius_data   = json.load(f)
    with open(VIDEO_WEIGHTS) as f: video_weights = json.load(f)
    with open(FOOD_AREA)     as f: food_area     = json.load(f)

    detail_rows  = []
    summary_rows = []
    warnings     = []

    for fname in sorted(os.listdir(ANNOTATIONS_DIR)):
        if not fname.endswith(".json"):
            continue
        name = fname[:-5]   # strip .json

        with open(os.path.join(ANNOTATIONS_DIR, fname)) as f:
            d = json.load(f)

        ind_no    = d.get("ind_no")
        mm_per_px = d.get("mm_per_px")

        if ind_no is None:
            warnings.append(f"SKIP (no ind_no): {name}")
            continue
        if not mm_per_px:
            warnings.append(f"SKIP (no mm_per_px): {name}")
            continue

        day, term, group = parse_filename(name)
        if None in (day, term, group):
            warnings.append(f"SKIP (parse error day={day} term={term} group={group}): {name}")
            continue

        tilt_deg        = TILT_BY_DAY.get(day, float("nan"))
        coral_radius_mm = radius_data[str(ind_no)]["radius_mm"]
        date_str        = f"8/{day}"

        # ── Per-video actual measurements ─────────────────────────────
        if name not in video_weights:
            warnings.append(f"SKIP (no weight data): {name}")
            continue
        if name not in food_area:
            warnings.append(f"SKIP (no area data): {name}")
            continue
        weight_g      = video_weights[name]["weight_g"]
        food_area_mm2 = food_area[name]["area_mm2"]
        stress_Pa     = weight_g * 9807 / food_area_mm2
        start_sec       = d.get("start_sec", 0)
        frame_data      = d.get("frame_data", {})

        # ── Collect valid (non-excluded) frames sorted by index ──────────
        valid_frames = []
        for fidx_str, fval in sorted(frame_data.items(), key=lambda x: int(x[0])):
            if not fval.get("excluded", False):
                fidx  = int(fidx_str)
                t_sec = start_sec + fidx * FRAME_INTERVAL
                valid_frames.append((fidx, t_sec, fval["vx"], fval["vy"]))

        if len(valid_frames) == 0:
            warnings.append(f"WARN (0 valid frames): {name}")

        # ── Per-frame rows ────────────────────────────────────────────────
        cum_dist_mm            = 0.0
        prev_vx = prev_vy = prev_t = None

        for fidx, t_sec, vx, vy in valid_frames:
            if prev_vx is not None:
                dist_mm   = math.hypot(vx - prev_vx, vy - prev_vy) * mm_per_px
                dt        = t_sec - prev_t
                speed_mms = dist_mm / dt if dt > 0 else None
                cum_dist_mm += dist_mm
            else:
                dist_mm   = 0.0
                speed_mms = None

            detail_rows.append({
                "name":           name,
                "date":           date_str,
                "exp_no":         day,
                "term":           term,
                "group":          group,
                "ind_no":         ind_no,
                "weight_g":       weight_g,
                "tilt_deg":       tilt_deg,
                "food_area_mm2":  food_area_mm2,
                "t_sec":          t_sec,
                "height_mm":      "",
                "slope_deg":      "",
                "speed_mm_s":     round(speed_mms, 6) if speed_mms is not None else "",
                "coral_radius_mm": coral_radius_mm,
                "stress_Pa":      stress_Pa,
                "cum_dist_mm":    round(cum_dist_mm, 6),
            })

            prev_vx, prev_vy, prev_t = vx, vy, t_sec

        # ── Summary row ───────────────────────────────────────────────────
        n_points       = len(valid_frames)
        total_dist_mm  = cum_dist_mm
        if n_points > 1:
            duration_sec = valid_frames[-1][1] - valid_frames[0][1]
            avg_speed    = total_dist_mm / duration_sec if duration_sec > 0 else 0.0
        else:
            duration_sec = 0.0
            avg_speed    = 0.0

        summary_rows.append({
            "name":           name,
            "date":           date_str,
            "exp_no":         day,
            "term":           term,
            "group":          group,
            "ind_no":         ind_no,
            "weight_g":       weight_g,
            "tilt_deg":       tilt_deg,
            "food_area_mm2":  food_area_mm2,
            "n_points":       n_points,
            "total_dist_mm":  round(total_dist_mm, 6),
            "duration_sec":   duration_sec,
            "avg_speed_mm_s": round(avg_speed, 6),
            "coral_radius_mm": coral_radius_mm,
            "stress_Pa":      stress_Pa,
            "mm_per_px":      mm_per_px,
        })

    # ── Write output ──────────────────────────────────────────────────────
    detail_df  = pd.DataFrame(detail_rows)
    summary_df = pd.DataFrame(summary_rows)

    detail_out  = os.path.join(OUTPUT_DIR, "detail_points_v3.csv")
    summary_out = os.path.join(OUTPUT_DIR, "summary_v3.csv")
    detail_df.to_csv(detail_out,  index=False)
    summary_df.to_csv(summary_out, index=False)

    # ── Report ────────────────────────────────────────────────────────────
    print(f"detail_points_v3.csv : {len(detail_df):>6} rows")
    print(f"summary_v3.csv       : {len(summary_df):>6} rows  ({summary_df.shape[0]} videos)")

    print("\n--- Group distribution ---")
    print(summary_df["group"].value_counts().sort_index().to_string())

    print("\n--- Tilt distribution ---")
    print(summary_df["tilt_deg"].value_counts().sort_index().to_string())

    print("\n--- Ind distribution ---")
    print(summary_df["ind_no"].value_counts().sort_index().to_string())

    print("\n--- Videos with few tracked points (possible issue) ---")
    few = summary_df[summary_df["n_points"] < 10]
    if few.empty:
        print("  (none)")
    else:
        print(few[["name", "group", "ind_no", "tilt_deg", "n_points"]].to_string(index=False))

    print("\n--- Per-video weight/area/stress (mean±SD by group) ---")
    for grp in ["A", "B", "C"]:
        sub = summary_df[summary_df["group"] == grp]
        print(f"  Group {grp}:"
              f"  weight={sub.weight_g.mean():.4f}±{sub.weight_g.std():.4f}g"
              f"  area={sub.food_area_mm2.mean():.2f}±{sub.food_area_mm2.std():.2f}mm²"
              f"  stress={sub.stress_Pa.mean():.2f}±{sub.stress_Pa.std():.2f}Pa")

    print("\n--- Group-corrected files ---")
    for k, v in GROUP_OVERRIDE.items():
        print(f"  {k}  →  group={v}")

    if warnings:
        print("\n--- Warnings ---")
        for w in warnings:
            print(f"  {w}")

    print(f"\nDone.  Output → {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
