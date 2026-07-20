#!/usr/bin/env python3
"""
Coral Feeding Annotation GUI v3
Annotates: coral edge (8 pts) / oral slit (3 pts) / food init (1 pt) / interval frames
All steps on one screen.  Saves per-video JSON for downstream analysis.

Keyboard shortcuts:
  Enter      confirm start time → advance to next mode
  +5s button nudge start time forward
  Space      accept auto-detection for current frame
  D          mark current frame as excluded
  E          mark video end at current frame
  ← →        navigate interval frames
  Ctrl-Z     undo last action
"""
import os, sys, json, re, math
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import tkinter as tk
from tkinter import ttk, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk

# ── Paths ─────────────────────────────────────────────────────────
BASE = (
    "/Users/apple/Library/CloudStorage/GoogleDrive-s.takeuchi@innoqua.jp"
    "/.shortcut-targets-by-id/1tTdk6e5MEfCqQeQid1E3T4Feqh-FWA38"
    "/innoqua/15.大阪・関西万博/BOD/★ 実験データ"
)
RADIUS_JSON    = "/Users/apple/coral_output/radius_measured.json"
OUTPUT_DIR     = "/Users/apple/coral_output/annotations_v3"
CACHE_DIR      = "/Users/apple/coral_output/frame_cache"
FRAME_INTERVAL = 15          # seconds between annotated frames
MAX_FRAMES     = 21          # 300 s / 15 s + 1
# Cache covers every 5 s so any start-time offset (0,5,10,15 s) is pre-extracted
CACHE_STEP     = 5           # seconds between cached frames
CACHE_MAX_SEC  = 310         # cache up to this many seconds into the video
THUMB_W, THUMB_H = 64, 80
CANVAS_W, CANVAS_H = 840, 660
RIGHT_W        = 240
IND_PATTERN    = re.compile(r"[A-Z]群_(\d+)_動画")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CACHE_DIR,  exist_ok=True)

FILTER_NAMES = []   # overwritten by --filter arg at startup

# ── Geometry helpers ───────────────────────────────────────────────
def fit_circle(pts):
    """Least-squares circle fit. Returns (cx, cy, r)."""
    A = np.array([[2*x, 2*y, 1] for x, y in pts], float)
    b = np.array([x**2 + y**2 for x, y in pts], float)
    c, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    r = math.sqrt(max(0, c[2] + c[0]**2 + c[1]**2))
    return c[0], c[1], r

def is_portrait(frame):
    h, w = frame.shape[:2]
    return h > w

def to_display(frame):
    """Rotate portrait frames for display; landscape unchanged."""
    return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE) if is_portrait(frame) else frame

def canvas_to_video(cx, cy, disp_frame, orig_shape, canvas_wh, portrait):
    """Canvas click → original video pixel coords."""
    dh, dw = disp_frame.shape[:2]
    cw, ch = canvas_wh
    s = min(cw / dw, ch / dh)
    ox, oy = (cw - dw*s)/2, (ch - dh*s)/2
    rx, ry = (cx - ox) / s, (cy - oy) / s        # display-image coords
    if portrait:
        oh = orig_shape[0]
        return ry, oh - 1 - rx                    # undo 90°CW
    return rx, ry

def video_to_canvas(vx, vy, disp_frame, orig_shape, canvas_wh, portrait):
    """Original video coords → canvas pixel coords."""
    if portrait:
        oh = orig_shape[0]
        rx, ry = oh - 1 - vy, vx                  # apply 90°CW
    else:
        rx, ry = vx, vy
    dh, dw = disp_frame.shape[:2]
    cw, ch = canvas_wh
    s = min(cw / dw, ch / dh)
    ox, oy = (cw - dw*s)/2, (ch - dh*s)/2
    return rx*s + ox, ry*s + oy

# ── Blob detection ─────────────────────────────────────────────────
def detect_blob(frame_bgr, seed_x, seed_y, radius=160):
    """
    Detect the largest white blob near (seed_x, seed_y) in display coords.
    Returns (cx, cy, area, confidence) or (None, None, None, 'none').
    """
    h, w = frame_bgr.shape[:2]
    x1, y1 = max(0, int(seed_x-radius)), max(0, int(seed_y-radius))
    x2, y2 = min(w, int(seed_x+radius)), min(h, int(seed_y+radius))
    roi = frame_bgr[y1:y2, x1:x2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    _, thr = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
    k = np.ones((5, 5), np.uint8)
    thr = cv2.morphologyEx(cv2.morphologyEx(thr, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
    cnts, _ = cv2.findContours(thr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid = [c for c in (cnts or []) if 150 < cv2.contourArea(c) < 60000]
    if not valid:
        return None, None, None, "none"
    confidence = "high" if len(valid) == 1 else "low"
    best = max(valid, key=cv2.contourArea)
    M = cv2.moments(best)
    if M["m00"] == 0:
        return None, None, None, "none"
    return M["m10"]/M["m00"]+x1, M["m01"]/M["m00"]+y1, cv2.contourArea(best), confidence

# ── Disk frame cache ───────────────────────────────────────────────
def _cache_path(video_name, t_sec):
    """JPEG path for a single cached frame."""
    return os.path.join(CACHE_DIR, f"{video_name}_t{t_sec:04d}.jpg")

def _cache_exists(video_name, t_sec):
    return os.path.exists(_cache_path(video_name, t_sec))

def _cache_read(video_name, t_sec):
    """Return BGR ndarray from disk cache, or None (also None for sentinel/empty files)."""
    p = _cache_path(video_name, t_sec)
    if not os.path.exists(p) or os.path.getsize(p) == 0:
        return None
    return cv2.imread(p)

def _cache_write(video_name, t_sec, frame):
    """Save BGR frame as JPEG (half-res for storage efficiency)."""
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    cv2.imwrite(_cache_path(video_name, t_sec), small,
                [cv2.IMWRITE_JPEG_QUALITY, 88])

def _meta_path(video_name):
    return os.path.join(CACHE_DIR, f"{video_name}_meta.json")

def _read_meta(video_name):
    p = _meta_path(video_name)
    try:
        return json.load(open(p)) if os.path.exists(p) else None
    except Exception:
        return None

def _write_meta(video_name, fps, n_frames, frame):
    """Write per-video sidecar JSON with fps/duration/resolution."""
    p = _meta_path(video_name)
    if os.path.exists(p):
        return
    meta = {
        "fps": fps, "n_frames": n_frames,
        "duration_sec": n_frames / fps,
        "orig_h": frame.shape[0], "orig_w": frame.shape[1],
        "portrait": bool(frame.shape[0] > frame.shape[1]),
    }
    json.dump(meta, open(p, "w"))

def build_all_cache(video_paths, progress_cb=None):
    """
    Pre-extract frames for every video at CACHE_STEP-second intervals.
    Called once at startup; skips frames that already exist on disk.
    progress_cb(done, total, label) is called after each frame.
    """
    pat = re.compile(r"[A-Z]群_(\d+)_動画")

    # Build work list (skip already-cached frames)
    work = []
    for path in video_paths:
        name = os.path.splitext(os.path.basename(path))[0]
        for t in range(0, CACHE_MAX_SEC + 1, CACHE_STEP):
            if not _cache_exists(name, t):
                work.append((path, name, t))

    total = len(work)
    if total == 0:
        return

    cap, cur_path, fps = None, None, 30.0
    for i, (path, name, t) in enumerate(work):
        if path != cur_path:
            if cap:
                cap.release()
            cap = cv2.VideoCapture(path)
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cur_path = path
        max_sec = n_frames / fps
        if t > max_sec - 0.5:
            # Write empty sentinel so this frame is skipped on next launch
            open(_cache_path(name, t), 'wb').close()
            if progress_cb:
                progress_cb(i + 1, total, f"{name}  t={t}s (beyond end)")
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ret, frame = cap.read()
        if ret:
            if t == 0:
                _write_meta(name, fps, n_frames, frame)
            _cache_write(name, t, frame)
        if progress_cb:
            progress_cb(i + 1, total, f"{name}  t={t}s")
    if cap:
        cap.release()

# ── Annotation state + undo ────────────────────────────────────────
class State:
    def __init__(self):
        self.reset()

    def reset(self):
        self.start_sec  = 0
        self.end_frame  = None          # None = use all available frames
        self.edge       = []            # ≤8 (vx, vy)
        self.slit       = []            # ≤3 (vx, vy)
        self.food_init  = None          # (vx, vy)
        self.frames     = {}            # {fidx: {vx,vy,area,source,confidence,excluded}}
        self._stack     = []
        self.mode       = "start"

    def _push(self, tag, **kw):
        self._stack.append({"tag": tag, **kw})
        if len(self._stack) > 300:
            self._stack.pop(0)

    def add_edge(self, pt):
        self.edge.append(pt);  self._push("edge", pt=pt)
    def add_slit(self, pt):
        self.slit.append(pt);  self._push("slit", pt=pt)
    def set_food_init(self, pt):
        self._push("food_init", prev=self.food_init);  self.food_init = pt
    def set_start(self, s):
        self._push("start", prev=self.start_sec);  self.start_sec = s
    def set_end_frame(self, f):
        self._push("end_frame", prev=self.end_frame);  self.end_frame = f
    def set_frame(self, fidx, data):
        self._push("frame", fidx=fidx, prev=self.frames.get(fidx));  self.frames[fidx] = data
    def set_auto(self, new_frames):
        self._push("auto", prev=dict(self.frames));  self.frames = new_frames

    def undo(self):
        if not self._stack:
            return None
        act = self._stack.pop()
        t = act["tag"]
        if   t == "edge":       self.edge.pop() if self.edge else None
        elif t == "slit":       self.slit.pop() if self.slit else None
        elif t == "food_init":  self.food_init = act["prev"]
        elif t == "start":      self.start_sec = act["prev"]
        elif t == "end_frame":  self.end_frame = act["prev"]
        elif t == "frame":
            if act["prev"] is None: self.frames.pop(act["fidx"], None)
            else:                   self.frames[act["fidx"]] = act["prev"]
        elif t == "auto":       self.frames = act["prev"]
        return t

    def circle(self):
        return fit_circle(self.edge) if len(self.edge) >= 3 else None

    def frame_times(self, duration):
        """List of (fidx, t_sec) to annotate."""
        result = []
        for i in range(MAX_FRAMES):
            t = self.start_sec + i * FRAME_INTERVAL
            if t > duration - 0.5:
                break
            if self.end_frame is not None and i > self.end_frame:
                break
            result.append((i, t))
        return result

    def to_dict(self, name, ind, duration, mm_per_px):
        c = self.circle()
        return {
            "video": name, "ind_no": ind, "duration_sec": duration,
            "start_sec": self.start_sec, "end_frame": self.end_frame,
            "edge_pts": self.edge,
            "circle": {"cx": c[0], "cy": c[1], "r": c[2]} if c else None,
            "coral_diam_px": c[2]*2 if c else None,
            "mm_per_px": mm_per_px,
            "slit_pts": self.slit,
            "food_init": list(self.food_init) if self.food_init else None,
            "frame_data": {str(k): v for k, v in self.frames.items()},
        }

# ── Main application ───────────────────────────────────────────────
class App:
    MODES = ["start", "edge", "slit", "food_init", "review"]
    MODE_INSTR = {
        "start":     "Confirm start frame (use +5 s if food not yet placed), then press Enter",
        "edge":      "Click 8 points along the coral perimeter",
        "slit":      "Click 3 points: oral-groove centre, then both endpoints",
        "food_init": "Click the food particle centre on this frame",
        "review":    "Fix wrong detections, then Enter = save & next video  |  Space = accept  |  D = exclude  |  E = mark end",
    }

    def __init__(self, root):
        self.root = root
        self.root.title("Coral Feeding Annotation v3")
        self.root.resizable(False, False)

        self.radius_data  = json.load(open(RADIUS_JSON))
        self.videos       = self._find_videos()
        self.vid_idx      = 0
        self.st           = State()
        self.cap          = None
        self.duration     = 0.0
        self.fps          = 30.0
        self.frame_cache  = {}   # {fidx: bgr ndarray (display-oriented)}
        self.orig_shape   = (1080, 1920, 3)
        self.portrait     = False
        self.cur_disp     = None  # current bgr for main view
        self.review_idx   = 0
        self.thumb_tks    = {}
        self._loading     = False  # True while _load_video is running

        self._build_ui()
        self._build_cache_startup()
        self._load_video(0)

        root.bind("<Control-z>", lambda e: self._undo())
        root.bind("<space>",     lambda e: self._space())
        root.bind("<d>",         lambda e: self._exclude())
        root.bind("<D>",         lambda e: self._exclude())
        root.bind("<e>",         lambda e: self._mark_end())
        root.bind("<E>",         lambda e: self._mark_end())
        root.bind("<Left>",      lambda e: self._nav(-1))
        root.bind("<Right>",     lambda e: self._nav(+1))
        root.bind("<Return>",    lambda e: self._enter_key())

    # ── UI ──────────────────────────────────────────────────────
    def _build_ui(self):
        BG = "#f0f0f0"
        self.root.configure(bg=BG)

        # ── top bar
        top = tk.Frame(self.root, bg="#dde3ea", pady=4)
        top.pack(fill="x")
        self.lbl_title = tk.Label(top, text="", bg="#dde3ea",
                                  font=("Helvetica", 12, "bold"), anchor="w")
        self.lbl_title.pack(side="left", padx=10)
        for txt, cmd in [("◀ Prev", lambda: self._load_video(self.vid_idx-1)),
                         ("Next ▶", lambda: self._load_video(self.vid_idx+1)),
                         ("💾 Save",  self._save)]:
            tk.Button(top, text=txt, command=cmd, padx=8).pack(side="right", padx=3, pady=2)

        # ── middle row
        mid = tk.Frame(self.root, bg=BG)
        mid.pack(fill="both")

        self.canvas = tk.Canvas(mid, width=CANVAS_W, height=CANVAS_H,
                                bg="white", cursor="crosshair", highlightthickness=1,
                                highlightbackground="#aaaaaa")
        self.canvas.pack(side="left", padx=6, pady=6)
        self.canvas.bind("<Button-1>", self._click)

        rp = tk.Frame(mid, bg=BG, width=RIGHT_W, padx=8, pady=8)
        rp.pack(side="left", fill="y")
        rp.pack_propagate(False)
        self._build_right(rp, BG)

        # ── thumbnail strip
        bot = tk.Frame(self.root, bg="#e0e0e0", height=THUMB_H+24)
        bot.pack(fill="x")
        bot.pack_propagate(False)
        self.tcanvas = tk.Canvas(bot, bg="#e0e0e0", height=THUMB_H+24,
                                 highlightthickness=0)
        sb = tk.Scrollbar(bot, orient="horizontal", command=self.tcanvas.xview)
        sb.pack(side="bottom", fill="x")
        self.tcanvas.configure(xscrollcommand=sb.set)
        self.tcanvas.pack(fill="both", expand=True)
        self.tcanvas.bind("<Button-1>", self._thumb_click)

        # ── status bar
        self.lbl_status = tk.Label(self.root, text="", anchor="w",
                                   bg="#dde3ea", font=("Helvetica", 10), padx=8)
        self.lbl_status.pack(fill="x")

    def _build_right(self, parent, BG):
        def row(text, bold=False):
            f = ("Helvetica", 10, "bold") if bold else ("Helvetica", 10)
            lbl = tk.Label(parent, text=text, bg=BG, font=f, anchor="w", justify="left")
            lbl.pack(fill="x", pady=1)
            return lbl

        row("Mode", bold=True)
        self.lbl_mode = tk.Label(parent, text="", bg=BG, fg="#1a5276",
                                 font=("Helvetica", 10, "bold"), anchor="w",
                                 wraplength=RIGHT_W-16, justify="left")
        self.lbl_mode.pack(fill="x", pady=(0,6))

        ttk.Separator(parent).pack(fill="x", pady=4)
        row("Start time", bold=True)
        sf = tk.Frame(parent, bg=BG)
        sf.pack(fill="x")
        self.lbl_start = tk.Label(sf, text="0 s", bg=BG,
                                  font=("Helvetica", 12, "bold"), fg="#1a5276")
        self.lbl_start.pack(side="left")
        tk.Button(sf, text="+5 s", command=lambda: self._shift_start(5),
                  padx=6).pack(side="right")

        ttk.Separator(parent).pack(fill="x", pady=6)
        row("Progress", bold=True)
        self.lbl_edge   = row("○ Coral edge:    0 / 8")
        self.lbl_slit   = row("○ Oral slit:     0 / 3")
        self.lbl_finit  = row("○ Food init:     –")
        self.lbl_fframes= row("○ Interval frames: 0 / 0")

        ttk.Separator(parent).pack(fill="x", pady=6)
        self.btn_detect = tk.Button(parent, text="▶ Run auto-detection",
                                    command=self._auto_detect, state="disabled", padx=6, pady=4)
        self.btn_detect.pack(fill="x", pady=2)
        tk.Button(parent, text="⏹ Mark video end here",
                  command=self._mark_end, padx=6, pady=4).pack(fill="x", pady=2)
        ttk.Separator(parent).pack(fill="x", pady=6)
        for line in ["Enter  confirm / save+next", "Space  accept detection",
                     "D      exclude frame", "E      mark end",
                     "← →   navigate", "Ctrl-Z undo"]:
            tk.Label(parent, text=line, bg=BG, font=("Courier", 9),
                     fg="#555555", anchor="w").pack(fill="x")

    # ── Startup cache builder ───────────────────────────────────
    def _build_cache_startup(self):
        """Pre-extract frames for every video at startup (skips already-cached)."""
        need = [
            (path, os.path.splitext(os.path.basename(path))[0], t)
            for path in self.videos
            for t in range(0, CACHE_MAX_SEC + 1, CACHE_STEP)
            if not _cache_exists(os.path.splitext(os.path.basename(path))[0], t)
        ]

        if need:
            win = tk.Toplevel(self.root)
            win.title("Pre-caching frames")
            win.resizable(False, False)
            win.grab_set()
            tk.Label(win,
                     text=f"Pre-extracting frames for all {len(self.videos)} videos.\n"
                          "This runs once; subsequent launches are instant.",
                     padx=20, pady=10, font=("Helvetica", 11)).pack()
            bar = ttk.Progressbar(win, length=420, mode="determinate",
                                  maximum=len(need), value=0)
            bar.pack(padx=20, pady=(0, 6))
            lbl = tk.Label(win, text="", padx=20, font=("Helvetica", 9))
            lbl.pack(pady=(0, 12))
            win.update()

            def cb(done, total, label):
                bar["maximum"] = total
                bar["value"]   = done
                lbl.config(text=f"{done} / {total}   {label}")
                win.update()

            build_all_cache(self.videos, cb)
            win.destroy()

        # Always build sidecar metadata after frame caching
        self._build_all_meta()

    def _build_all_meta(self):
        """Write per-video sidecar JSONs for videos that lack them.

        Derives orig_shape from the cached t=0 JPEG (×2 for half-res),
        and fps/duration from VideoCapture — but only for missing sidecars.
        Uses ThreadPoolExecutor so 117 videos finish in ~5 s.
        """
        missing = [p for p in self.videos
                   if not os.path.exists(_meta_path(
                       os.path.splitext(os.path.basename(p))[0]))]
        if not missing:
            return

        self.status(f"Writing metadata for {len(missing)} videos…")
        self.root.update()

        def _make_meta(path):
            name = os.path.splitext(os.path.basename(path))[0]
            try:
                # Try to get resolution from cached t=0 JPEG (fast — no video open)
                cached = _cache_read(name, 0)
                if cached is not None:
                    ch, cw = cached.shape[:2]
                    orig_h, orig_w = ch * 2, cw * 2   # cached at half-res
                    portrait = orig_h > orig_w
                else:
                    orig_h = orig_w = portrait = None

                cap = cv2.VideoCapture(path)
                fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                nf  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if orig_h is None:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, f0 = cap.read()
                    if ret:
                        orig_h, orig_w = f0.shape[:2]
                        portrait = orig_h > orig_w
                cap.release()

                if orig_h is not None:
                    meta = {
                        "fps": fps, "n_frames": nf,
                        "duration_sec": nf / fps,
                        "orig_h": orig_h, "orig_w": orig_w,
                        "portrait": bool(portrait),
                    }
                    json.dump(meta, open(_meta_path(name), "w"))
            except Exception:
                pass

        with ThreadPoolExecutor(max_workers=6) as ex:
            list(ex.map(_make_meta, missing))

        self.status("Ready.")

    # ── Video loading & frame cache ─────────────────────────────
    def _find_videos(self):
        pat = re.compile(r"[A-Z]群_\d+_動画")
        out = []
        for root, _, files in os.walk(BASE):
            for f in sorted(files):
                if f.endswith(".MOV") and pat.search(f) and "(" not in f:
                    out.append(os.path.join(root, f))
        videos = sorted(out)
        # --filter keyword: keep only videos whose stem contains all keywords
        if FILTER_NAMES:
            videos = [p for p in videos
                      if any(k in os.path.splitext(os.path.basename(p))[0]
                             for k in FILTER_NAMES)]
        return videos

    def _vname(self, idx=None):
        p = self.videos[idx if idx is not None else self.vid_idx]
        return os.path.splitext(os.path.basename(p))[0]

    def _ind(self, idx=None):
        m = IND_PATTERN.search(self._vname(idx))
        return int(m.group(1)) if m else None

    def _load_video(self, idx):
        if not (0 <= idx < len(self.videos)):
            return
        if self.cap:
            self.cap.release()
            self.cap = None
        self._loading = True
        self.vid_idx  = idx
        path = self.videos[idx]
        self.st.reset()
        save_path = os.path.join(OUTPUT_DIR, f"{self._vname()}.json")
        if os.path.exists(save_path):
            self._restore(save_path)

        meta = _read_meta(self._vname())
        if meta:
            # Fast path: sidecar exists — no VideoCapture open needed
            self.fps        = meta["fps"]
            self.duration   = meta["duration_sec"]
            self.orig_shape = (meta["orig_h"], meta["orig_w"], 3)
            self.portrait   = meta["portrait"]
        else:
            # Slow path (first time): open cap, write sidecar, set orig_shape
            self.cap      = cv2.VideoCapture(path)
            self.fps      = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
            nf            = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.duration = nf / self.fps
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, f0 = self.cap.read()
            if ret:
                _write_meta(self._vname(), self.fps, nf, f0)
                self.portrait   = is_portrait(f0)
                self.orig_shape = f0.shape

        self.lbl_title.config(text=f"{self._vname()}  ({idx+1}/{len(self.videos)})")
        self.status("Loading frames…")
        self.root.update()
        self._preload_frames()
        self._set_mode(self.st.mode)
        self._show_main_frame(self.st.start_sec)
        self._rebuild_thumbs()
        self._refresh_right()
        self._loading = False
        self.status(f"Loaded: {self._vname()} ({self.duration:.0f} s)  —  "
                    f"{len(self.frame_cache)} frames cached")

    def _preload_frames(self):
        """Load all interval frames in parallel from disk cache."""
        self.frame_cache.clear()
        self.thumb_tks.clear()
        name     = self._vname()
        times    = self.st.frame_times(self.duration)
        times_d  = dict(times)   # {fidx: sec}

        # orig_shape already set by _load_video (from sidecar or first-load probe)
        orig_h, orig_w = self.orig_shape[:2]

        # ── Step 1: parallel JPEG reads from disk cache ──────────
        def load_cached(fidx_sec):
            fidx, sec = fidx_sec
            fr = _cache_read(name, int(round(sec)))
            if fr is None:
                return fidx, None
            fh, fw = fr.shape[:2]
            if (fh, fw) != (orig_h, orig_w):
                fr = cv2.resize(fr, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
            return fidx, fr

        with ThreadPoolExecutor(max_workers=6) as ex:
            cached_results = list(ex.map(load_cached, times))

        # Sequential fallback for frames not yet in cache
        needs_video = []
        for fidx, frame in cached_results:
            if frame is not None:
                self.frame_cache[fidx] = to_display(frame)
            else:
                needs_video.append(fidx)
        for fidx in needs_video:
            sec = times_d.get(fidx)
            if sec is not None:
                frame = self._read_sec(sec)
                if frame is not None:
                    self.frame_cache[fidx] = to_display(frame)

        # Reference frame for start/edge/slit/food_init modes
        if 0 not in self.frame_cache and -1 not in self.frame_cache:
            t_sec = int(round(self.st.start_sec))
            f = _cache_read(name, t_sec)
            if f is not None:
                fh, fw = f.shape[:2]
                if (fh, fw) != (orig_h, orig_w):
                    f = cv2.resize(f, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
            else:
                f = self._read_sec(self.st.start_sec)
            if f is not None:
                self.frame_cache[-1] = to_display(f)

        # ── Step 2: parallel thumbnail prep (cv2+PIL, no PhotoImage) ─
        def make_thumb(fidx_fr):
            fidx, fr = fidx_fr
            if fidx < 0 or fr is None:
                return fidx, None
            rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(rgb).resize((THUMB_W, THUMB_H), Image.BILINEAR)
            return fidx, pil

        with ThreadPoolExecutor(max_workers=6) as ex:
            thumb_results = list(ex.map(make_thumb, self.frame_cache.items()))

        # PhotoImage must be created in main thread
        for fidx, pil in thumb_results:
            if pil is not None:
                self.thumb_tks[fidx] = ImageTk.PhotoImage(pil)

    def _read_sec(self, sec):
        if not self.cap:
            # Lazy-open VideoCapture (only needed for uncached frames)
            path = self.videos[self.vid_idx]
            self.cap = cv2.VideoCapture(path)
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(sec * self.fps))
        ret, frame = self.cap.read()
        return frame if ret else None

    def _restore(self, path):
        try:
            d = json.load(open(path))
            self.st.start_sec = d.get("start_sec", 0)
            self.st.end_frame = d.get("end_frame")
            self.st.edge  = [tuple(p) for p in d.get("edge_pts", [])]
            self.st.slit  = [tuple(p) for p in d.get("slit_pts", [])]
            fi = d.get("food_init")
            self.st.food_init = tuple(fi) if fi else None
            self.st.frames = {int(k): v for k, v in d.get("frame_data", {}).items()}
            # restore mode from progress
            if   self.st.frames:              self.st.mode = "review"
            elif self.st.food_init:           self.st.mode = "review"
            elif len(self.st.slit) == 3:      self.st.mode = "food_init"
            elif len(self.st.edge) == 8:      self.st.mode = "slit"
            elif self.st.edge:                self.st.mode = "edge"
        except Exception:
            pass

    # ── Frame display ───────────────────────────────────────────
    def _show_main_frame(self, sec=None, fidx=None):
        if fidx is not None:
            frame = self.frame_cache.get(fidx)
        else:
            t_sec = int(round(sec if sec is not None else self.st.start_sec))
            name  = self._vname()
            orig_h, orig_w = self.orig_shape[:2]
            frame = _cache_read(name, t_sec)
            if frame is not None:
                fh, fw = frame.shape[:2]
                if (fh, fw) != (orig_h, orig_w):
                    frame = cv2.resize(frame, (orig_w, orig_h),
                                       interpolation=cv2.INTER_LINEAR)
            else:
                frame = self._read_sec(t_sec)
            if frame is not None:
                self.portrait   = is_portrait(frame)
                self.orig_shape = frame.shape
                frame = to_display(frame)
        if frame is None:
            return
        self.cur_disp = frame
        self._prepare_bg()   # encode image once; cache PhotoImage
        self._render_full()

    def _prepare_bg(self):
        """Scale frame and create PhotoImage once per frame change."""
        bgr = self.cur_disp
        bh, bw = bgr.shape[:2]
        self._bg_scale = min(CANVAS_W / bw, CANVAS_H / bh)
        nw = int(bw * self._bg_scale)
        nh = int(bh * self._bg_scale)
        self._bg_ox = (CANVAS_W - nw) // 2
        self._bg_oy = (CANVAS_H - nh) // 2
        rgb = cv2.cvtColor(cv2.resize(bgr, (nw, nh)), cv2.COLOR_BGR2RGB)
        self._bg_tk = ImageTk.PhotoImage(Image.fromarray(rgb))

    def _render_full(self):
        """Full render: place cached background then draw annotations."""
        if not hasattr(self, "_bg_tk"):
            return
        self.canvas.delete("all")
        self.canvas.create_image(self._bg_ox, self._bg_oy,
                                 anchor="nw", image=self._bg_tk, tags="bg")
        self._draw_annotations()

    def _redraw_ann(self):
        """Fast path: keep background, only refresh annotation items."""
        self.canvas.delete("ann")
        self._draw_annotations()

    def _draw_annotations(self):
        T = "ann"   # tag for all annotation items → allows fast selective delete
        s = getattr(self, "_bg_scale", 1.0)

        def v2c(vx, vy):
            return video_to_canvas(vx, vy, self.cur_disp, self.orig_shape,
                                   (CANVAS_W, CANVAS_H), self.portrait)
        def dot(cx, cy, r, fill, outline="white"):
            self.canvas.create_oval(cx-r, cy-r, cx+r, cy+r,
                                    fill=fill, outline=outline, width=1, tags=T)

        # coral edge points + circle fit
        for vx, vy in self.st.edge:
            dot(*v2c(vx, vy), 5, "#e74c3c")
        c = self.st.circle()
        if c:
            ccx, ccy = v2c(c[0], c[1])
            cr = c[2] * s
            self.canvas.create_oval(ccx-cr, ccy-cr, ccx+cr, ccy+cr,
                                    outline="#e74c3c", width=2, dash=(8, 4), tags=T)

        # oral slit points + axis line
        for i, (vx, vy) in enumerate(self.st.slit):
            cx, cy = v2c(vx, vy)
            dot(cx, cy, 5, "#2980b9")
            self.canvas.create_text(cx+9, cy-9, text=str(i+1), tags=T,
                                    fill="#2980b9", font=("Helvetica", 9, "bold"))
        if len(self.st.slit) == 3:
            self.canvas.create_line(*v2c(*self.st.slit[1]), *v2c(*self.st.slit[2]),
                                    fill="#2980b9", width=2, dash=(4, 3), tags=T)

        # food init
        if self.st.food_init:
            dot(*v2c(*self.st.food_init), 7, "#27ae60")

        # current review-frame food position
        if self.st.mode == "review":
            fd = self.st.frames.get(self.review_idx)
            if fd and not fd.get("excluded") and fd.get("vx") is not None:
                cx, cy = v2c(fd["vx"], fd["vy"])
                col = "#27ae60" if fd["source"] == "manual" else "#e67e22"
                dot(cx, cy, 7, col)
                t = self.st.start_sec + self.review_idx * FRAME_INTERVAL
                self.canvas.create_text(cx, cy-16, text=f"t={t:.0f} s",
                                        fill=col, font=("Helvetica", 9, "bold"), tags=T)

    # ── Click handling ──────────────────────────────────────────
    def _click(self, ev):
        if self._loading or self.cur_disp is None:
            return
        vx, vy = canvas_to_video(ev.x, ev.y, self.cur_disp, self.orig_shape,
                                  (CANVAS_W, CANVAS_H), self.portrait)
        mode = self.st.mode

        if mode == "edge" and len(self.st.edge) < 8:
            self.st.add_edge((vx, vy))
            if len(self.st.edge) == 8:
                self._set_mode("slit")
                self.status("8 edge points done → click 3 oral-groove points")

        elif mode == "slit" and len(self.st.slit) < 3:
            self.st.add_slit((vx, vy))
            if len(self.st.slit) == 3:
                self._set_mode("food_init")
                self.status("Slit done → click food particle centre")

        elif mode == "food_init":
            self.st.set_food_init((vx, vy))
            self._set_mode("review")
            self.btn_detect.config(state="normal")
            self.status("Food init set → press [Run auto-detection]")

        elif mode == "review":
            self.st.set_frame(self.review_idx,
                              {"vx": vx, "vy": vy, "source": "manual",
                               "confidence": None, "excluded": False})
            self._update_thumb(self.review_idx)
            self._nav(+1)

        self._redraw_ann()   # fast: only annotation layer, background stays cached
        self._refresh_right()

    # ── Thumbnail strip ─────────────────────────────────────────
    def _rebuild_thumbs(self):
        self.tcanvas.delete("all")
        # thumb_tks intentionally NOT cleared — reuse pre-generated PhotoImages
        times = self.st.frame_times(self.duration)
        total_w = len(times) * (THUMB_W + 8) + 8
        self.tcanvas.configure(scrollregion=(0, 0, total_w, THUMB_H + 24))
        for fidx, sec in times:
            self._draw_thumb(fidx)

    def _thumb_color(self, fidx):
        fd = self.st.frames.get(fidx)
        if fd is None:          return "#aaaaaa"
        if fd.get("excluded"):  return "#888888"
        if fd.get("vx") is None: return "#e74c3c"
        if fd["source"] == "manual": return "#27ae60"
        return "#e67e22" if fd.get("confidence") != "high" else "#2ecc71"

    def _draw_thumb(self, fidx):
        x = fidx * (THUMB_W + 8) + 8
        y = 8
        imgtk = self.thumb_tks.get(fidx)
        if imgtk is None:
            frame = self.frame_cache.get(fidx)
            if frame is not None:
                rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil   = Image.fromarray(rgb).resize((THUMB_W, THUMB_H), Image.BILINEAR)
                imgtk = ImageTk.PhotoImage(pil)
                self.thumb_tks[fidx] = imgtk
        if imgtk is not None:
            self.tcanvas.create_image(x, y, anchor="nw", image=imgtk, tags=f"T{fidx}")

        col = self._thumb_color(fidx)
        self.tcanvas.create_rectangle(x-1, y-1, x+THUMB_W+1, y+THUMB_H+1,
                                      outline=col, width=3, tags=f"B{fidx}")
        t = self.st.start_sec + fidx * FRAME_INTERVAL
        self.tcanvas.create_text(x+THUMB_W//2, y+THUMB_H+8, text=f"{t:.0f}s",
                                 fill="#333333", font=("Helvetica", 8), tags=f"L{fidx}")

    def _update_thumb(self, fidx):
        for tag in (f"T{fidx}", f"B{fidx}", f"L{fidx}"):
            self.tcanvas.delete(tag)
        self._draw_thumb(fidx)

    def _thumb_click(self, ev):
        x = self.tcanvas.canvasx(ev.x)
        fidx = int((x - 8) // (THUMB_W + 8))
        if fidx in self.frame_cache:
            self.review_idx = fidx
            self._show_main_frame(fidx=fidx)   # already calls _render_full internally
            self._refresh_right()

    # ── Auto-detection ──────────────────────────────────────────
    def _auto_detect(self):
        if not self.st.food_init:
            messagebox.showwarning("Warning", "Set food init position first.")
            return
        times  = self.st.frame_times(self.duration)
        new_fd = {}
        prev   = self.st.food_init   # (vx, vy) in video coords

        for fidx, _ in times:
            frame = self.frame_cache.get(fidx)
            if frame is None:
                continue
            # convert seed to display coords
            if self.portrait:
                oh = self.orig_shape[0]
                sx, sy = oh - 1 - prev[1], prev[0]
            else:
                sx, sy = prev

            dcx, dcy, area, conf = detect_blob(frame, sx, sy)

            if dcx is not None:
                # back to video coords
                if self.portrait:
                    oh = self.orig_shape[0]
                    vx, vy = dcy, oh - 1 - dcx
                else:
                    vx, vy = dcx, dcy
                new_fd[fidx] = {"vx": vx, "vy": vy, "area": area,
                                "source": "auto", "confidence": conf,
                                "excluded": False}
                prev = (vx, vy)
            else:
                new_fd[fidx] = {"vx": None, "vy": None, "area": None,
                                "source": "auto", "confidence": "none",
                                "excluded": False}

        self.st.set_auto(new_fd)
        self._rebuild_thumbs()
        self.review_idx = times[0][0] if times else 0
        self._show_main_frame(fidx=self.review_idx)   # calls _render_full internally
        self._refresh_right()
        n_ok = sum(1 for v in new_fd.values() if v.get("vx") is not None)
        self.status(f"Auto-detection complete: {n_ok}/{len(new_fd)} frames detected")

    # ── Mode & right panel ──────────────────────────────────────
    def _set_mode(self, mode):
        self.st.mode = mode
        self.lbl_mode.config(text=self.MODE_INSTR.get(mode, mode))

    def _enter_key(self):
        if self.st.mode == "review":
            self._save()
            self._load_video(self.vid_idx + 1)
        else:
            self._confirm_start()

    def _confirm_start(self):
        if self.st.mode == "start":
            self._set_mode("edge")
            self.status("Start time confirmed → click 8 coral edge points")

    def _refresh_right(self):
        ne = len(self.st.edge)
        ns = len(self.st.slit)
        fi = "✓" if self.st.food_init else "–"
        times = self.st.frame_times(self.duration)
        nf    = len(times)
        nok   = sum(1 for fi2, _ in times
                    if self.st.frames.get(fi2, {}).get("vx") is not None
                    and not self.st.frames.get(fi2, {}).get("excluded"))

        def upd(lbl, text, done):
            lbl.config(text=text, fg="#1a7a4a" if done else "#333333")

        upd(self.lbl_edge,    f"{'✓' if ne==8 else '○'} Coral edge:    {ne} / 8",    ne==8)
        upd(self.lbl_slit,    f"{'✓' if ns==3 else '○'} Oral slit:     {ns} / 3",    ns==3)
        upd(self.lbl_finit,   f"{'✓' if self.st.food_init else '○'} Food init:     {fi}",
            bool(self.st.food_init))
        upd(self.lbl_fframes, f"{'✓' if nok==nf and nf>0 else '○'} Interval frames: {nok} / {nf}",
            nok == nf and nf > 0)
        self.lbl_start.config(text=f"{self.st.start_sec} s")
        if self.st.food_init:
            self.btn_detect.config(state="normal")

    # ── Keyboard actions ────────────────────────────────────────
    def _shift_start(self, d):
        prev = self.st.start_sec
        new  = max(0, min(prev + d, int(self.duration) - 5))
        self.st.set_start(new)
        self._show_main_frame(sec=new)   # handles cache lookup, _prepare_bg, _render_full
        self._refresh_right()
        self.status(f"Start time: {new} s")

    def _mark_end(self):
        if self.st.mode != "review":
            return
        self.st.set_end_frame(self.review_idx)
        self._rebuild_thumbs()
        self._refresh_right()
        t = self.st.start_sec + self.review_idx * FRAME_INTERVAL
        self.status(f"Video end marked at frame {self.review_idx} (t={t:.0f} s)")

    def _exclude(self):
        if self.st.mode != "review":
            return
        prev = self.st.frames.get(self.review_idx)
        self.st.set_frame(self.review_idx, {**(prev or {}),
                                            "excluded": True, "source": "manual"})
        self._update_thumb(self.review_idx)
        self._nav(+1)
        self.status(f"Frame {self.review_idx} excluded")

    def _space(self):
        if self.st.mode != "review":
            return
        fd = self.st.frames.get(self.review_idx)
        if fd and fd.get("vx") is not None:
            self._nav(+1)
        self._refresh_right()

    def _nav(self, delta):
        times = self.st.frame_times(self.duration)
        idxs  = [fi for fi, _ in times]
        if not idxs:
            return
        pos = idxs.index(self.review_idx) if self.review_idx in idxs else 0
        pos = max(0, min(pos + delta, len(idxs)-1))
        self.review_idx = idxs[pos]
        self._show_main_frame(fidx=self.review_idx)   # calls _render_full internally
        self._refresh_right()

    def _undo(self):
        tag = self.st.undo()
        if tag is None:
            self.status("Nothing to undo"); return
        # recompute mode
        if   len(self.st.edge) < 8:       self._set_mode("edge")
        elif len(self.st.slit) < 3:        self._set_mode("slit")
        elif not self.st.food_init:        self._set_mode("food_init")
        if self.st.mode in ("start","edge","slit","food_init"):
            self._show_main_frame(self.st.start_sec)   # calls _render_full internally
        else:
            self._redraw_ann()
        self._rebuild_thumbs()
        self._refresh_right()
        self.status(f"Undo: {tag}")

    # ── Save ────────────────────────────────────────────────────
    def _save(self):
        ind  = self._ind()
        mm   = None
        if ind:
            r_mm = float(self.radius_data[str(ind)]["radius_mm"])
            c = self.st.circle()
            if c and c[2] > 0:
                mm = round(r_mm * 2 / (c[2] * 2), 6)
        data = self.st.to_dict(self._vname(), ind, self.duration, mm)
        out  = os.path.join(OUTPUT_DIR, f"{self._vname()}.json")
        json.dump(data, open(out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        msg = f"Saved → {out}"
        if mm:
            msg += f"  |  mm/px = {mm:.5f}"
        self.status(msg)

    def status(self, msg):
        self.lbl_status.config(text=f"  {msg}")


# ── Entry point ────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--filter", nargs="*", default=[],
                    help="Show only videos whose stem contains any of these keywords")
    args, _ = ap.parse_known_args()
    FILTER_NAMES = args.filter   # module-level so _find_videos can read it

    root = tk.Tk()
    App(root)
    root.mainloop()
