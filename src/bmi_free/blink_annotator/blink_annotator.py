"""
Blink annotator - for multi-camera time synchronization.
Usage: python blink_annotator.py

Dependencies: pip install opencv-python pillow pandas openpyxl tables h5py
"""

import os
import queue
import shutil
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageTk

from bmi_free.io import import_camera_info, path, path_proj

# Windows high-DPI support (after imports, before window creation)
import ctypes
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)  # Windows 8.1+
except Exception:
    try:
        ctypes.windll.user32.SetProcessDPIAware()   # Windows Vista+
    except Exception:
        pass

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                          ★ User settings ★                                 ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
BLOCK = "B00"   # block ID; matches the subfolder holding the DLC h5

# Paths are resolved via bmi_free.io (see PROJ_DATA_DIR in .env)
CAMERA_INFO_PATH = path["config"] / "camera_info.csv"
COOR_2D_ROOT = path["movement"] / "recon" / "2d_coor" / BLOCK   # directory holding the h5 files


# ---- other settings (usually no need to change) --------------------------------
WORK_DIR = path_proj / "blink_workspace" / BLOCK
BLINK_FRAMES_FILE = WORK_DIR / "blink_frames.xlsx"

FRAME_CONTEXT = 2      # number of frames on each side of the center frame
CROP_SIZE = 300        # crop square side length (pixels)
SR_SCALE = 2           # Real-ESRGAN upscale factor (2 or 4 recommended)
NOSE_LIKELIHOOD_THRESH = 0.7    # Nose likelihood threshold; below this the nose is treated as missing

# DLC downsampled resolution -> original video resolution
DLC_W, DLC_H = 720, 404
ORIG_W, ORIG_H = 1280, 720

CAMERA_INFO: dict = {}   # {sn: {"rotate": int, "loc": str}}


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                          Utility functions                                 ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

def load_camera_info() -> dict:
    try:
        df = import_camera_info()
        return {
            str(r["sn"]): {"rotate": int(r["rotate"]), "loc": str(r["location"])}
            for _, r in df.iterrows()
        }
    except Exception as e:
        print(f"[WARN] cannot read camera_info.csv ({CAMERA_INFO_PATH}): {e}")
        return {}


def find_dlc_h5(sn: str) -> Path | None:
    """Find an h5 file in COOR_2D_ROOT whose name contains sn."""
    if not COOR_2D_ROOT.exists():
        print(f"[WARN] DLC directory does not exist: {COOR_2D_ROOT}")
        return None
    candidates = [
        p for p in COOR_2D_ROOT.iterdir()
        if sn in p.name and p.suffix in (".h5", ".hdf5")
    ]
    return candidates[0] if candidates else None


def load_dlc_h5(h5_path: Path | str) -> pd.DataFrame:
    return pd.read_hdf(str(h5_path), key="df_with_missing")


def get_nose_xy(dlc_df: pd.DataFrame, frame_id: int):
    """Return (x, y) in DLC space (720x404), or None."""
    if dlc_df is None or frame_id >= len(dlc_df):
        return None
    try:
        row = dlc_df.iloc[frame_id]
        scorer = dlc_df.columns.get_level_values(0)[0]
        x = float(row[(scorer, "Nose", "x")])
        y = float(row[(scorer, "Nose", "y")])
        like = float(row[(scorer, "Nose", "likelihood")])
        return (x, y) if like >= NOSE_LIKELIHOOD_THRESH else None
    except Exception:
        return None


def dlc_to_orig(x_dlc, y_dlc):
    return x_dlc * (ORIG_W / DLC_W), y_dlc * (ORIG_H / DLC_H)


def orig_to_rotated(x, y, rotate_deg):
    """Map original coordinates (1280x720) to the rotated frame; return (x', y', new_w, new_h)."""
    deg = int(rotate_deg) % 360
    if deg == 0:
        return x, y, ORIG_W, ORIG_H
    elif deg == 90:
        return ORIG_H - y, x, ORIG_H, ORIG_W
    elif deg == 180:
        return ORIG_W - x, ORIG_H - y, ORIG_W, ORIG_H
    elif deg == 270:
        return y, ORIG_W - x, ORIG_H, ORIG_W
    return x, y, ORIG_W, ORIG_H


def crop_around(img: Image.Image, cx: float, cy: float, size: int = CROP_SIZE) -> Image.Image:
    """Crop a size×size square centered at (cx, cy); pad black when out of bounds."""
    half = size // 2
    x0, y0 = int(round(cx)) - half, int(round(cy)) - half
    canvas = Image.new("RGB", (size, size), (0, 0, 0))
    sx0, sy0 = max(x0, 0), max(y0, 0)
    sx1, sy1 = min(x0 + size, img.width), min(y0 + size, img.height)
    if sx0 < sx1 and sy0 < sy1:
        canvas.paste(img.crop((sx0, sy0, sx1, sy1)), (sx0 - x0, sy0 - y0))
    return canvas


def get_group_crop_center(group: list, dlc_df, rotate_deg: int):
    """
    Compute the average nose position of a frame group (5 frames) in the rotated image coordinates.
    - Only frames with a detected nose contribute; if none, return None.
    Return (cx, cy) or None.
    """
    xs, ys = [], []
    for fid in group:
        nose = get_nose_xy(dlc_df, fid)
        if nose is None:
            continue
        x_dlc, y_dlc = nose
        xo, yo = dlc_to_orig(x_dlc, y_dlc)
        xr, yr, _, _ = orig_to_rotated(xo, yo, rotate_deg)
        xs.append(xr)
        ys.append(yr)
    if not xs:
        return None
    return float(np.mean(xs)), float(np.mean(ys))


def get_rotation_loc(degrees):
    return {90: cv2.ROTATE_90_CLOCKWISE,
            180: cv2.ROTATE_180,
            270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(int(degrees) % 360, None)


# ---- frame extraction ---------------------------------------------------------

def extract_raw_frames(video_path: str, frame_ids: list, rotate_deg: int,
                       raw_dir: str, existing: set) -> dict:
    """Extract raw frames (rotated, uncropped) into raw_dir/frame_XXXXXXXX.jpg."""
    needed = [f for f in frame_ids if f not in existing]
    saved = {
        fid: os.path.join(raw_dir, f"frame_{fid:08d}.jpg")
        for fid in frame_ids
        if os.path.exists(os.path.join(raw_dir, f"frame_{fid:08d}.jpg"))
    }
    if not needed:
        return saved

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video_path}")
    rot_loc = get_rotation_loc(rotate_deg)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    for fid in sorted(needed):
        if fid < 0 or fid >= total:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
        ret, frame = cap.read()
        if not ret:
            continue
        if rot_loc is not None:
            frame = cv2.rotate(frame, rot_loc)
        out = os.path.join(raw_dir, f"frame_{fid:08d}.jpg")
        cv2.imwrite(out, frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        saved[fid] = out

    cap.release()
    return saved


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                          Main application                                  ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

class BlinkAnnotator(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Blink annotator")
        self.resizable(True, True)

        global CAMERA_INFO
        CAMERA_INFO = load_camera_info()
        WORK_DIR.mkdir(exist_ok=True)

        # ---- runtime state ----
        self.blink_df = None
        self.camera_sn = ""
        self.camera_loc = ""
        self.video_dir = ""
        self.rotate_deg = 0
        self.raw_map = {}          # {fid: raw_jpg_path}
        self.crop_map = {}         # {fid: crop_jpg_path}  300x300
        self.no_nose_set = set()
        self.blink_groups = []     # filtered [[fid,...],...]
        self.blink_orig_idx = []
        self.blink_idx = 0
        self.img_idx = 0
        self.annotations = {}      # {blink_idx: fid or None}
        self._thumb_photos = []
        self._dlc_df = None
        self._group_centers = {}   # {blink_idx: (cx, cy) or None} cached group-mean crop centers
        self._bg_queue = queue.Queue()   # background crop task notifications

        self._build_ui()
        self._bind_keys()
        self.after(100, self._startup_check)
        self.after(500, self._poll_bg_queue)

    # ---- startup check ----
    def _startup_check(self):
        if BLINK_FRAMES_FILE.exists():
            try:
                self.blink_df = pd.read_excel(BLINK_FRAMES_FILE)
                self.status_var.set(
                    f"Loaded blink table from the workspace ({len(self.blink_df)} rows)"
                    f"  BLOCK={BLOCK}  select a video"
                )
            except Exception as e:
                messagebox.showerror("Error", f"failed to read blink table:\n{e}")
                self._ask_load_blink()
        else:
            self._ask_load_blink()

    def _ask_load_blink(self):
        messagebox.showinfo("Info", "No blink table in the workspace; please select blink_frames.xlsx")
        self.load_blink_xlsx()

    # ---- build UI ----
    def _build_ui(self):
        # toolbar
        tb = tk.Frame(self, pady=4, relief=tk.RIDGE, bd=1)
        tb.pack(side=tk.TOP, fill=tk.X)
        b = dict(width=11, pady=2, font=("Arial", 9))
        tk.Button(tb, text="📂 Open video",   command=self.open_video,      **b).pack(side=tk.LEFT, padx=2)
        tk.Button(tb, text="📋 Load blink table", command=self.load_blink_xlsx, **b).pack(side=tk.LEFT, padx=2)
        tk.Button(tb, text="💾 Save results",   command=self.save_results,    **b).pack(side=tk.LEFT, padx=2)
        tk.Button(tb, text="📤 Save as",     command=self.save_as,         **b).pack(side=tk.LEFT, padx=2)
        tk.Button(tb, text="🔗 Merge results", command=self.merge_results,   **b).pack(side=tk.LEFT, padx=2)
        tk.Button(tb, text="🗑 Clear workspace", command=self.clear_workspace, fg="red", **b).pack(side=tk.LEFT, padx=2)

        self.sn_var = tk.StringVar(value="Camera: —")
        tk.Label(tb, textvariable=self.sn_var, fg="#555", font=("Arial", 9)).pack(side=tk.RIGHT, padx=8)

        # path info bar
        path_bar = tk.Frame(self, bg="#1a1a2e", pady=2)
        path_bar.pack(side=tk.TOP, fill=tk.X)
        self.path_var = tk.StringVar(value=f"DLC dir: {COOR_2D_ROOT}   camera_info: {CAMERA_INFO_PATH}")
        tk.Label(path_bar, textvariable=self.path_var, bg="#1a1a2e", fg="#88aaff",
                 font=("Arial", 8), anchor="w").pack(fill=tk.X, padx=8)

        # DLC / crop status bar
        dlc_bar = tk.Frame(self, bg="#1e2a1e", pady=2)
        dlc_bar.pack(side=tk.TOP, fill=tk.X)
        self.dlc_var = tk.StringVar(value=f"Crop: 300×300  Nose threshold: {NOSE_LIKELIHOOD_THRESH}")
        tk.Label(dlc_bar, textvariable=self.dlc_var, bg="#1e2a1e", fg="#88dd88",
                 font=("Arial", 9), anchor="w").pack(fill=tk.X, padx=8)

        # status bar
        info_bar = tk.Frame(self, bg="#f0f0f0", pady=3)
        info_bar.pack(side=tk.TOP, fill=tk.X)
        self.status_var = tk.StringVar(value="Select a video file first")
        tk.Label(info_bar, textvariable=self.status_var,
                 bg="#f0f0f0", font=("Arial", 10, "bold")).pack(side=tk.LEFT, padx=8)
        self.frame_info_var = tk.StringVar(value="")
        tk.Label(info_bar, textvariable=self.frame_info_var,
                 bg="#f0f0f0", fg="#444", font=("Arial", 10)).pack(side=tk.LEFT, padx=12)
        self.label_var = tk.StringVar(value="")
        self.label_lbl = tk.Label(info_bar, textvariable=self.label_var,
                                  bg="#f0f0f0", font=("Arial", 11, "bold"))
        self.label_lbl.pack(side=tk.RIGHT, padx=10)

        # progress bar (shown during background cropping)
        self.progress_var = tk.DoubleVar(value=0)
        self.progress_bar = ttk.Progressbar(self, variable=self.progress_var,
                                            maximum=100, mode="determinate")
        self.progress_bar.pack(side=tk.TOP, fill=tk.X, padx=4)

        # thumbnail row
        self.thumb_frame = tk.Frame(self, bg="#1a1a1a", height=300)
        self.thumb_frame.pack(side=tk.TOP, fill=tk.X, padx=2, pady=(0, 2))
        self.thumb_frame.pack_propagate(False)

        # main image area
        self.canvas = tk.Label(self, bg="black")
        self.canvas.pack(side=tk.TOP, expand=True, fill=tk.BOTH, padx=2, pady=2)

        # shortcut hint
        tk.Label(self, text="← → switch frame    Space mark/unmark current frame    ↑↓ switch blink    Ctrl+S save",
                 fg="#888", font=("Arial", 9)).pack(side=tk.BOTTOM, pady=1)

        # blink list
        nav = tk.Frame(self)
        nav.pack(side=tk.BOTTOM, fill=tk.X)
        tk.Label(nav, text="Blink list:", font=("Arial", 9)).pack(side=tk.LEFT, padx=4)
        sb = ttk.Scrollbar(nav, orient=tk.VERTICAL)
        self.nav_list = tk.Listbox(nav, height=4, selectmode=tk.SINGLE,
                                   exportselection=False, yscrollcommand=sb.set,
                                   font=("Courier", 9))
        sb.config(command=self.nav_list.yview)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        self.nav_list.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4)
        self.nav_list.bind("<<ListboxSelect>>", self._on_nav_select)

    def _bind_keys(self):
        self.bind("<Left>",      lambda e: self.move_img(-1))
        self.bind("<Right>",     lambda e: self.move_img(1))
        self.bind("<Up>",        lambda e: self.move_blink(-1))
        self.bind("<Down>",      lambda e: self.move_blink(1))
        self.bind("<space>",     lambda e: self.toggle_annotation())
        self.bind("<Control-s>", lambda e: self.save_results())

    # ---- load blink table ----
    def load_blink_xlsx(self):
        path = filedialog.askopenfilename(
            title="Select blink-frame Excel table",
            filetypes=[("Excel file", "*.xlsx *.xls"), ("All files", "*.*")]
        )
        if not path:
            return
        try:
            df = pd.read_excel(path)
            self.blink_df = df
            WORK_DIR.mkdir(exist_ok=True)
            shutil.copy2(path, BLINK_FRAMES_FILE)
            self.status_var.set(f"Loaded blink table ({len(df)} rows); a copy was saved to the workspace")
        except Exception as e:
            messagebox.showerror("Error", f"cannot read file:\n{e}")

    # ---- open video ----
    def open_video(self):
        if self.blink_df is None:
            messagebox.showwarning("Info", "Please load the blink table first")
            return

        path = filedialog.askopenfilename(
            title="Select video file",
            filetypes=[("Video file", "*.mp4 *.avi *.mov *.mkv *.MP4 *.AVI"),
                       ("All files", "*.*")]
        )
        if not path:
            return

        filename = Path(path).stem
        sn, info = self._detect_sn(filename)
        rotate_deg = info["rotate"]
        loc = info["loc"]

        self.camera_sn = sn
        self.camera_loc = loc
        self.video_dir = str(Path(path).parent)
        self.rotate_deg = rotate_deg
        self.sn_var.set(f"SN: {sn}  loc: {loc}  rotate: {rotate_deg}°")

        # ---- directory structure ----
        raw_dir = str(WORK_DIR / loc / "raw")
        crop_dir = str(WORK_DIR / loc / "crop")
        for d in (raw_dir, crop_dir):
            os.makedirs(d, exist_ok=True)

        # ---- compute the needed frames ----
        all_groups = []
        frame_ids_needed = set()
        for _, row in self.blink_df.iterrows():
            fid = int(row["frame_id"])
            window = list(range(fid - FRAME_CONTEXT, fid + FRAME_CONTEXT + 1))
            all_groups.append(window)
            frame_ids_needed.update(window)

        # ---- Step 1: extract raw frames (incremental) ----
        existing_raw = {
            int(p.stem.replace("frame_", ""))
            for p in Path(raw_dir).glob("frame_????????.jpg")
        }
        missing_raw = frame_ids_needed - existing_raw
        if missing_raw:
            self.status_var.set(f"Extracting {len(missing_raw)} raw frames…")
            self.update_idletasks()
            try:
                self.raw_map = extract_raw_frames(
                    path, list(frame_ids_needed), rotate_deg, raw_dir, existing_raw
                )
            except Exception as e:
                messagebox.showerror("Error", f"frame extraction failed:\n{e}")
                return
        else:
            self.raw_map = {
                fid: os.path.join(raw_dir, f"frame_{fid:08d}.jpg")
                for fid in frame_ids_needed
            }

        # ---- Step 2: auto-load DLC ----
        h5_path = find_dlc_h5(sn)
        if h5_path:
            self.status_var.set(f"Reading DLC coordinate file: {h5_path.name}…")
            self.update_idletasks()
            try:
                dlc_df = load_dlc_h5(h5_path)
                self.dlc_var.set(
                    f"DLC: {h5_path.name} ({len(dlc_df)} frames)  "
                    f"Crop: {CROP_SIZE}×{CROP_SIZE}  Nose threshold: {NOSE_LIKELIHOOD_THRESH}"
                )
            except Exception as e:
                messagebox.showwarning("Warning", f"DLC file read failed:\n{e}\nShowing raw frames instead")
                dlc_df = None
        else:
            dlc_df = None
            self.dlc_var.set(f"⚠ No DLC h5 found for SN={sn}; showing raw frames")

        # ---- Step 3: crop (incremental; new frames handled in a background thread) ----
        if dlc_df is not None:
            existing_crop = {
                int(p.stem.replace("crop_", ""))
                for p in Path(crop_dir).glob("crop_????????.jpg")
            }

            # Precompute each group's mean crop center (keyed by orig_i)
            group_centers = {}
            for orig_i, group in enumerate(all_groups):
                group_centers[orig_i] = get_group_crop_center(group, dlc_df, rotate_deg)

            # Frames whose whole group has no nose go into no_nose_set; with a mean, all frames can be cropped
            self.no_nose_set = set()
            for orig_i, group in enumerate(all_groups):
                if group_centers[orig_i] is None:
                    self.no_nose_set.update(group)

            # Map already-done crops directly (existence check, no get_nose_xy)
            self.crop_map = {
                fid: os.path.join(crop_dir, f"crop_{fid:08d}.jpg")
                for fid in frame_ids_needed
                if fid not in self.no_nose_set
                and os.path.exists(os.path.join(crop_dir, f"crop_{fid:08d}.jpg"))
            }

            need_crop = [
                fid for fid in sorted(frame_ids_needed)
                if fid not in self.no_nose_set and fid not in self.crop_map
            ]
            if need_crop:
                self.status_var.set(f"Cropping {len(need_crop)} frames in the background…")
                threading.Thread(
                    target=self._bg_crop,
                    args=(need_crop, all_groups, group_centers,
                          crop_dir, self.crop_map, self.no_nose_set),
                    daemon=True
                ).start()
        else:
            group_centers = {}
            self.crop_map = {}
            self.no_nose_set = set()
            dlc_df = None

        # ---- Step 4: filter valid blink groups ----
        self._all_groups = all_groups
        self._dlc_df = dlc_df
        self._group_centers = {}   # rebuilt below with the new indices

        valid_groups, valid_orig, skipped = [], [], 0
        for orig_i, group in enumerate(all_groups):
            if dlc_df is None:
                valid_groups.append(group)
                valid_orig.append(orig_i)
            else:
                if group_centers.get(orig_i) is not None:
                    valid_groups.append(group)
                    valid_orig.append(orig_i)
                else:
                    skipped += 1

        self.blink_groups = valid_groups
        self.blink_orig_idx = valid_orig

        # Rebuild the group-mean center cache keyed by the new blink_idx
        for new_i, orig_i in enumerate(valid_orig):
            self._group_centers[new_i] = group_centers.get(orig_i)
        self.blink_idx = 0
        self.img_idx = 0
        self.annotations = {}

        self._auto_load_results()
        self._refresh_nav_list()
        self._show_current()

        dlc_note = f"DLC loaded, skipped {skipped} nose-less groups" if dlc_df else "raw-frame mode"
        self.status_var.set(
            f"loc={loc}  {len(valid_groups)} valid blinks  ({dlc_note})"
        )

    def _bg_crop(self, fid_list, all_groups, group_centers,
                 crop_dir, crop_map, no_nose_set):
        """Background thread: crop each frame by the group mean center, then notify the main thread to refresh."""
        # Build fid -> (cx, cy) mapping: frames in the same group share the group mean
        fid_to_center = {}
        for orig_i, group in enumerate(all_groups):
            center = group_centers.get(orig_i)
            if center is not None:
                for fid in group:
                    fid_to_center[fid] = center

        total = len(fid_list)
        for i, fid in enumerate(fid_list):
            raw_path = self.raw_map.get(fid)
            if not raw_path or not os.path.exists(raw_path):
                continue
            center = fid_to_center.get(fid)
            if center is None:
                no_nose_set.add(fid)
                continue
            crop_path = os.path.join(crop_dir, f"crop_{fid:08d}.jpg")
            try:
                if not os.path.exists(crop_path):
                    cx, cy = center
                    crop_img = crop_around(Image.open(raw_path), cx, cy, CROP_SIZE)
                    crop_img.save(crop_path, quality=95)
                crop_map[fid] = crop_path

                if i % 10 == 0 or i == total - 1:
                    self._bg_queue.put(("progress", i + 1, total, fid))
            except Exception as e:
                print(f"[WARN] crop failed for frame {fid}: {e}")

        self._bg_queue.put(("done", total))

    def _poll_bg_queue(self):
        """Periodically poll the background crop queue and refresh the UI."""
        try:
            while True:
                msg = self._bg_queue.get_nowait()
                if msg[0] == "progress":
                    _, done, total, fid = msg
                    self.progress_var.set(done / total * 100)
                    self.dlc_var.set(
                        f"Cropping in background {done}/{total}  latest frame:{fid}  "
                        f"Crop: {CROP_SIZE}×{CROP_SIZE}  Nose threshold: {NOSE_LIKELIHOOD_THRESH}"
                    )
                    if self.blink_groups:
                        cur_fid = self.blink_groups[self.blink_idx][self.img_idx]
                        if abs(fid - cur_fid) <= FRAME_CONTEXT:
                            self._show_current()
                elif msg[0] == "done":
                    self.progress_var.set(100)
                    self.dlc_var.set(
                        f"✅ Cropping done  Crop: {CROP_SIZE}×{CROP_SIZE}  Nose threshold: {NOSE_LIKELIHOOD_THRESH}"
                    )
                    self._show_current()
        except queue.Empty:
            pass
        self.after(400, self._poll_bg_queue)

    def _detect_sn(self, filename: str):
        for sn, info in CAMERA_INFO.items():
            if sn in filename:
                return sn, info
        return filename, {"rotate": 0, "loc": filename}

    # ---- get display image ----
    def _get_display_img(self, fid: int, blink_idx: int = None) -> Image.Image | None:
        """
        With DLC -> crop by the group mean center (300×300); without DLC -> raw frame; whole group nose-less -> None.
        blink_idx locates the current group's mean center; callers may omit it (legacy).
        """
        if fid in self.no_nose_set:
            return None

        # cached crop image
        crop_path = self.crop_map.get(fid)
        if crop_path and os.path.exists(crop_path):
            return Image.open(crop_path)

        raw_path = self.raw_map.get(fid)
        if not raw_path or not os.path.exists(raw_path):
            return None

        # no DLC -> raw frame
        if self._dlc_df is None:
            return Image.open(raw_path)

        # DLC present but crop not done yet -> crop live by group mean (not written to disk)
        center = self._group_centers.get(blink_idx) if blink_idx is not None else None
        if center is None:
            # fall back to single-frame coordinates when the group index is missing
            nose = get_nose_xy(self._dlc_df, fid)
            if nose is None:
                self.no_nose_set.add(fid)
                return None
            x_dlc, y_dlc = nose
            xo, yo = dlc_to_orig(x_dlc, y_dlc)
            center = orig_to_rotated(xo, yo, self.rotate_deg)[:2]
        cx, cy = center
        return crop_around(Image.open(raw_path), cx, cy, CROP_SIZE)

    # ---- save/load results ----
    def _result_path(self):
        # return os.path.join(self.video_dir, f"blink_frame_{self.camera_loc}.xlsx")
        return os.path.join(WORK_DIR, self.camera_loc, f"blink_frame_{self.camera_loc}.xlsx")

    def _auto_load_results(self):
        p = self._result_path()
        if not os.path.exists(p):
            return
        try:
            df = pd.read_excel(p)
            orig_to_new = {orig: new for new, orig in enumerate(self.blink_orig_idx)}
            for _, row in df.iterrows():
                bid = int(row["blink_id"])
                fid = int(row["blink_frame_id"])
                ni = orig_to_new.get(bid)
                if ni is not None:
                    self.annotations[ni] = fid
        except Exception as e:
            print(f"[WARN] auto-load of results failed: {e}")

    def save_results(self, path=None):
        if not self.blink_groups:
            messagebox.showwarning("Info", "No video loaded")
            return
        if path is None:
            path = self._result_path()
        records = [
            {"blink_id": self.blink_orig_idx[i], "blink_frame_id": fid}
            for i, fid in self.annotations.items()
            if fid is not None and i < len(self.blink_orig_idx)
        ]
        pd.DataFrame(records, columns=["blink_id", "blink_frame_id"]).to_excel(path, index=False)
        self.status_var.set(f"Saved {len(records)} rows -> {Path(path).name}")

    def save_as(self):
        if not self.blink_groups:
            messagebox.showwarning("Info", "No video loaded")
            return
        p = filedialog.asksaveasfilename(
            defaultextension=".xlsx",
            filetypes=[("Excel file", "*.xlsx")],
            initialfile=f"blink_frame_{self.camera_loc}.xlsx"
        )
        if p:
            self.save_results(p)

    # ---- merge results ----
    def merge_results(self):
        files = list({f.resolve() for f in WORK_DIR.rglob("blink_frame_*.xlsx")})
        if not files:
            messagebox.showinfo("Info", "No blink_frame_*.xlsx result files found")
            return
        merged = {}
        for f in sorted(files):
            loc = f.stem.replace("blink_frame_", "")
            try:
                df = pd.read_excel(f)
                merged[loc] = df.set_index("blink_id")["blink_frame_id"]
            except Exception as e:
                print(f"[WARN] skipped {f}: {e}")
        if not merged:
            messagebox.showinfo("Info", "No valid files to merge")
            return
        result_df = pd.DataFrame(merged).reset_index().rename(columns={"index": "blink_id"})
        save_path = filedialog.asksaveasfilename(
            defaultextension=".xlsx",
            filetypes=[("Excel file", "*.xlsx")],
            initialfile="blink_merged.xlsx",
            initialdir=str(WORK_DIR)
        )
        if save_path:
            result_df.to_excel(save_path, index=False)
            messagebox.showinfo("Done", f"Merged {len(merged)} cameras\n-> {save_path}")

    # ---- clear workspace ----
    def clear_workspace(self):
        if not messagebox.askyesno(
            "Confirm clear",
            f"Delete the workspace folder:\n{WORK_DIR}\n\nThis cannot be undone. Continue?"
        ):
            return
        shutil.rmtree(WORK_DIR, ignore_errors=True)
        WORK_DIR.mkdir(exist_ok=True)
        self.blink_df = None
        self.raw_map = {}
        self.crop_map = {}
        self.no_nose_set = set()
        self.blink_groups = []
        self.annotations = {}
        self.nav_list.delete(0, tk.END)
        for w in self.thumb_frame.winfo_children():
            w.destroy()
        self.canvas.config(image="", text="Workspace cleared", fg="white", font=("Arial", 14))
        self.canvas.image = None
        self.status_var.set("Workspace cleared")

    # ---- navigation ----
    def move_img(self, delta):
        if not self.blink_groups:
            return
        group = self.blink_groups[self.blink_idx]
        self.img_idx = max(0, min(len(group) - 1, self.img_idx + delta))
        self._show_current()

    def move_blink(self, delta):
        if not self.blink_groups:
            return
        self.blink_idx = max(0, min(len(self.blink_groups) - 1, self.blink_idx + delta))
        self.img_idx = 0
        self._show_current()
        self._sync_nav()

    def _on_nav_select(self, event):
        sel = self.nav_list.curselection()
        if sel:
            self.blink_idx = sel[0]
            self.img_idx = 0
            self._show_current()

    def _sync_nav(self):
        self.nav_list.selection_clear(0, tk.END)
        self.nav_list.selection_set(self.blink_idx)
        self.nav_list.see(self.blink_idx)

    def _refresh_nav_list(self):
        self.nav_list.delete(0, tk.END)
        for i, group in enumerate(self.blink_groups):
            orig_i = self.blink_orig_idx[i] if i < len(self.blink_orig_idx) else i
            center_fid = group[min(FRAME_CONTEXT, len(group) - 1)]
            row = self.blink_df.iloc[orig_i]
            ann_fid = self.annotations.get(i)
            mark = f"✅ f{ann_fid:<6d}" if ann_fid is not None else "   ----     "
            try:
                eog_str = f"{float(row.get('eog_time', 0)):.3f}s"
            except Exception:
                eog_str = "?"
            self.nav_list.insert(
                tk.END,
                f"{mark}  #{i+1:3d}(orig#{orig_i+1:3d})  c={center_fid:6d}  EOG={eog_str}"
            )

    # ---- annotation ----
    def toggle_annotation(self):
        if not self.blink_groups:
            return
        group = self.blink_groups[self.blink_idx]
        cur_fid = group[self.img_idx]
        current = self.annotations.get(self.blink_idx)
        self.annotations[self.blink_idx] = None if current == cur_fid else cur_fid
        self._show_current()

    # ---- display ----
    def _show_current(self):
        if not self.blink_groups:
            return

        group = self.blink_groups[self.blink_idx]
        fid = group[self.img_idx]
        orig_i = self.blink_orig_idx[self.blink_idx] if self.blink_idx < len(self.blink_orig_idx) else self.blink_idx
        ann_fid = self.annotations.get(self.blink_idx)
        row = self.blink_df.iloc[orig_i]

        center_fid = group[min(FRAME_CONTEXT, len(group) - 1)]
        try:
            eog_str = f"{float(row.get('eog_time', 0)):.3f}s"
        except Exception:
            eog_str = "?"

        mode_tag = "✂️crop" if self._dlc_df is not None else "raw"

        self.status_var.set(
            f"Blink {self.blink_idx+1}/{len(self.blink_groups)}    "
            f"center frame:{center_fid}    EOG:{eog_str}"
        )
        self.frame_info_var.set(f"frame:{fid} [{self.img_idx+1}/{len(group)}]  {mode_tag}")

        if ann_fid is not None:
            self.label_var.set(f"✅ marked frame {ann_fid}")
            self.label_lbl.config(fg="green")
        else:
            self.label_var.set("— unmarked")
            self.label_lbl.config(fg="gray")

        self._refresh_nav_list()
        self._sync_nav()
        self._update_thumbs(group, ann_fid)

        # main image
        img = self._get_display_img(fid, self.blink_idx)
        if img is not None:
            self.update_idletasks()
            w = max(self.winfo_width() - 16, 400) * 2 // 3
            h = max(self.winfo_height() - 320, 220) * 2 // 3
            if self._dlc_df is not None:
                sz = min(w, h, CROP_SIZE * 3)
                img = img.resize((sz, sz), Image.LANCZOS)
            else:
                img = img.copy()
                img.thumbnail((w, h), Image.LANCZOS)

            if ann_fid == fid:
                draw = ImageDraw.Draw(img)
                for t in range(4):
                    draw.rectangle([t, t, img.width-1-t, img.height-1-t], outline="lime")

            photo = ImageTk.PhotoImage(img)
            self.canvas.config(image=photo, text="", bg="black")
            self.canvas.image = photo
        else:
            msg = (f"frame {fid}: nose not detected (likelihood < {NOSE_LIKELIHOOD_THRESH})"
                   if self._dlc_df is not None else f"frame {fid} out of range")
            self.canvas.config(image="", text=msg, fg="#ffaa00",
                               font=("Arial", 13), bg="#1a1a1a")
            self.canvas.image = None

    def _update_thumbs(self, group, ann_fid):
        for w in self.thumb_frame.winfo_children():
            w.destroy()
        self._thumb_photos = []

        # center the outer container
        inner = tk.Frame(self.thumb_frame, bg="#1a1a1a")
        inner.place(relx=0.5, rely=0.5, anchor="center")

        for idx, fid in enumerate(group):
            is_cur = (idx == self.img_idx)
            is_ann = (fid == ann_fid)
            bc = "lime" if is_ann else ("#44aaff" if is_cur else "#333")
            cell = tk.Frame(inner, bg=bc, padx=1, pady=1)
            cell.pack(side=tk.LEFT, padx=3, pady=3)

            img = self._get_display_img(fid, self.blink_idx)
            if img is not None:
                try:
                    tw = max(img.width * 2 // 3, 20)
                    th = max(img.height * 2 // 3, 15)
                    t = img.copy()
                    t.thumbnail((tw, th), Image.LANCZOS)
                    photo = ImageTk.PhotoImage(t)
                    self._thumb_photos.append(photo)
                    lbl = tk.Label(cell, image=photo, bg=bc, cursor="hand2")
                    lbl.pack()
                    lbl.bind("<Button-1>", lambda e, i=idx: self._thumb_click(i))
                except Exception:
                    lbl = tk.Label(cell, text=str(fid), fg="white",
                                   bg=bc, font=("Arial", 10), width=7)
                    lbl.pack()
                    lbl.bind("<Button-1>", lambda e, i=idx: self._thumb_click(i))
            else:
                lbl = tk.Label(cell, text="N/A", fg="#888", bg=bc,
                               font=("Arial", 10), width=5)
                lbl.pack()
                lbl.bind("<Button-1>", lambda e, i=idx: self._thumb_click(i))

            tk.Label(cell, text=str(fid),
                     fg="black" if is_ann else "#ccc",
                     bg=bc, font=("Arial", 10)).pack()

    def _thumb_click(self, idx):
        self.img_idx = idx
        self._show_current()


# ---- entry point ----
if __name__ == "__main__":
    app = BlinkAnnotator()
    app.geometry("1600x1200")
    app.mainloop()