"""Global configuration. Tune parameters only in this file."""
import json
from pathlib import Path

import numpy as np

from bmi_free.io import get_path, path_proj, get_raw_bdf_path

# ---- Data locations ----
# The data root and its subdirectories are resolved by bmi_free.io
# (see PROJ_DATA_DIR in .env).
BLOCKS = ["A00", "B00", "B01"]


def eeg_path(block):
    return get_path("ecog") / "prep" / f"ecog_{block}_prep.bdf"


def raw_eeg_path(block):
    """First raw acquisition BDF file of a block (fallback when no preprocessed EEG exists)."""
    return get_raw_bdf_path(block)


def kinematics_path(block):
    return get_path("movement") / "recon" / f"cartesian_vel_norm_{block}.csv"


TARGET_FS = 500                    # EEG display sampling rate (Hz)
CACHE_DIR = path_proj / "cache"    # downsampling cache

# ---- Timing ----
WINDOW_SEC = 10.0                  # window length (s); the playhead stays centered
SAMPLE_START_KEY = "sample_start"  # BDF annotation marking the motion-data time zero
VIDEO_START_KEY = "video_start"    # BDF annotation marking the video time zero
EEG_OFFSET = 5.0                   # default offset (s) when the sample_start annotation is missing
SAMPLE_DURATION = 30 * 60          # sample window length (s) = 30 minutes
FPS = 30
PLAYBACK_RATES = [0.25, 0.5, 1, 2, 4, 8, 16, 32]

# ---- Layout ----
STRETCH_KINEMATICS = 10
STRETCH_EEG = 32
STRETCH_ICA = 16
STRETCH_INV = 1
STRETCH_TFR = 10
AXIS_WIDTH = 70                    # left channel-name gutter width, shared across panels for alignment
START_MAXIMIZED = True             # start maximized

# ---- Involvement ----
def involvement_path(block):
    # return get_path("movement") / "video" / f"involvement_{block}_sorted2.csv"
    return get_path("movement") / "video" / f"involvement_{block}_edited.csv"

INVOLVEMENT_ORDER = ["Resting", "Partial-body", "Whole-body"]   # legend order
INVOLVEMENT_DEFAULT_COLOR = (200, 200, 200)                     # color for unknown categories

# ---- EEG display ----
UV_PER_SPACING = 20.0              # initial sensitivity: µV per channel spacing
GAIN_STEP = 1.25                   # sensitivity multiplier per ↑/↓ press
REMOVE_WINDOW_MEAN = False         # subtract the in-window mean to avoid baseline drift pushing curves off screen
RAW_HIGHPASS = 0.5                 # high-pass cutoff (Hz) applied when falling back to the raw acquisition BDF

# ---- ICA ----
def ica_path(block):
    return get_path("ecog") / "ica" / f"ecog_{block}_cropped_filtered_rereferred_annotated_+ic.bdf"

def ica_img_dir(block):
    return get_path("ecog") / "ica" / block

ICA_TOPOMAP_NAME = "topomap.png"

def ica_fif_path(block):
    return get_path("ecog") / "ica" / f"ica_{block}.fif"

def ica_annotation_path(block):
    return get_path("ecog") / "ica" / f"ecog_{block}_cropped_filtered_rereferred_+ic_annotations.csv"

ICA_PREFIX = "ICA"                 # keep only channels whose name starts with this prefix (case-insensitive)
ICA_UV_PER_SPACING = 60.0          # ICA panel initial sensitivity; tune to the actual amplitude

# ---- ICA workflow (manual blink-component selection) ----
def ica_dir(block):
    """Directory holding ICA results for a block (fif, sources bdf, plots, blink csv)."""
    return get_path("ecog") / "ica" / block

def ica_sources_path(block):
    return ica_dir(block) / f"ica_{block}_sources.bdf"

def ica_fif_in_dir_path(block):
    return ica_dir(block) / f"ica_{block}.fif"

def ica_blink_path(block):
    """Detected blink times (s, relative to sample_start), written as CSV by the 处理 menu."""
    return ica_dir(block) / f"ica_{block}_blink.csv"

def ica_blink_ic_path(block):
    """Name of the blink component chosen for the block (single-line text)."""
    return ica_dir(block) / f"ica_{block}_blink_ic.txt"

ICA_SOURCES_GAIN = 20.0            # gain applied to ICA sources before BDF export
ICA_SEGMENT_LABELS = ["低肌肉活动段", "干净段", "采样段", "全段"]
ICA_DEFAULT_SEED = 42
ICA_DEFAULT_N_COMPONENTS = 30
ICA_FIRST_N_COMPONENTS = 10
ICA_DEFAULT_SEGMENT = "干净段"
ICA_FIRST_SEGMENT = "低肌肉活动段"
ICA_MUSCLE_FREQ = (110.0, 140.0)
ICA_MUSCLE_THRESHOLD = 4.0
ICA_SAMPLE_DURATION = 1800.0
ICA_MAX_EPOCHS = 300
ICA_FIT_SFREQ = 200.0
ICA_TOPOMAP_NAME = "ica_topomaps.png"

BLINK_DOT_SIZE = 6                 # blink marker dot size (px)

# ---- Blink markers ----
def blink_path(block):
    return ica_dir(block) / f"blink_frames_{block}.xlsx"

def blink_times_path(block):
    """Legacy auto-detected blink times (s, relative to sample_start)."""
    return ica_dir(block) / f"blink_times_{block}.csv"

BLINK_COLOR = (70, 70, 70)         # dark gray
BLINK_TICK_HEIGHT = 0.35           # short tick height (in channel spacings)

# ---- Automatic blink detection (find_blink_time) ----
BLINK_ICA_COMPONENTS = 10          # number of ICA components to fit
BLINK_MAX_CLEAN = 300.0            # max duration (s) of clean data used to fit the ICA
BLINK_MUSCLE_FREQ = (110.0, 140.0) # muscle-artifact band-pass (Hz)
BLINK_BETA_FREQ = (12.0, 30.0)     # beta band used to rank clean segments (Hz)
BLINK_MUSCLE_THRESHOLD = 4.0       # z-score threshold for the muscle-artifact detector

# ---- Video ----
def video_path(block):
    return get_path("movement") / "video" / f"kinetics_video_grid_layout_{block}.mp4"

def sync_model_path(block):
    return ica_dir(block) / f"model_sync_{block}_video2ecog.pkl"

USE_VIDEO_SYNC = True              # use the sync model intercept to correct the video timeline

VIDEO_OFFSET = 0.0                 # video time-zero offset (s) relative to the motion time zero; 0 when aligned
VIDEO_MAX_SKIP = 40                # sequential read when advancing no more than this many frames, else seek
VIDEO_MIN_FRAC = 0.22              # minimum video column fraction of the window width
VIDEO_MAX_FRAC = 0.45              # maximum video column fraction of the window width
WINDOW_SCREEN_FRAC = (0.95, 0.92)  # window size as a (width, height) fraction of the available screen

# ---- Kinematics display ----
KINEMATICS_YPAD_TOP = 2.0
KINEMATICS_PER_SPACING = 10        # initial sensitivity: this percentile of all values per channel spacing

def kinematics_alt_path(block):
    return get_path("movement") / "recon" / f"segment_angvel_{block}.csv"

def kinematics_bad_path(block):
    return get_path("movement") / "recon" / f"annots_{block}_bad_miss.xlsx"

def peak_path(block, frame):
    return get_path("movement") / "recon" / "peak_times" / f"peak_times_whole_vel_{frame}_{block}.csv"

PEAK_DOT_SIZE = 6

KINEMATICS_ALT_PER_SPACING = 100
KINEMATICS_ALT_LABEL = "Local velocity (deg/s)"

# ---- TFR ----
TFR_FREQS = np.arange(2, 150, 2)   # frequencies (Hz)
TFR_N_CYCLES_RANGE = (3, 15)       # n_cycles = freqs/2, clamped to this range
TFR_FS = 50                        # TFR time resolution (Hz); must divide TARGET_FS
TFR_DB_RANGE = (-120, -80)         # color scale range (dB, relative to 1 V²)
DEFAULT_TFR_CHANNEL = "L12"

# ---- Colors ----
LINE_COLOR = (30, 30, 30)          # default line color when no color is found
_ROOT = Path(__file__).resolve().parent
CHANNEL_ORDER_PATH = _ROOT / "channel_order.txt"
PALETTE_PATH = get_path("config") / "palette.json"   # shared color palette (data/config/palette.json)


def _palette_colors(section):
    """Return {name: (R, G, B)} (0~255) for one section of the shared palette."""
    try:
        with open(PALETTE_PATH, encoding="utf-8") as f:
            palette = json.load(f)
    except (OSError, ValueError):
        return {}
    out = {}
    for name, c in palette.get(section, {}).items():
        out[name] = tuple(int(round(255 * min(max(float(v), 0.0), 1.0))) for v in c[:3])
    return out


CHANNEL_COLORS = _palette_colors("channel")         # EEG channel color table
JOINT_COLORS = _palette_colors("joint")             # joint color table
INVOLVEMENT_COLORS = _palette_colors("involvement")  # involvement category color table

USE_OPENGL = False                 # try True if curve rendering is sluggish