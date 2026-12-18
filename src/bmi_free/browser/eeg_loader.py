"""Read BDF/EDF, downsample to TARGET_FS, and return float32 (µV). Results are cached in CACHE_DIR."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import mne
from scipy.signal import butter, resample_poly, sosfiltfilt

from . import config


@dataclass
class EEGData:
    data: np.ndarray      # (n_ch, n_samples) float32, µV
    names: list           # channel names
    fs: float             # sampling rate after downsampling
    sample_start: float = None      # sample_start time in the BDF annotations (s); None if absent
    video_start: float = None       # video_start time in the BDF annotations (s)
    annotations: list = None        # list of (onset, description) tuples, for diagnostics

    @property
    def duration(self):
        return self.data.shape[1] / self.fs


def _open_raw(path):
    ext = Path(path).suffix.lower()
    if ext == ".bdf":
        return mne.io.read_raw_bdf(path, preload=False, verbose="ERROR")
    if ext == ".edf":
        return mne.io.read_raw_edf(path, preload=False, verbose="ERROR")
    raise ValueError(f"Unsupported file type: {ext}")


def find_sample_start(raw):
    """Look up sample_start in the annotations; return (onset or None, full annotation list)."""
    ann = [(float(o), str(d)) for o, d in zip(raw.annotations.onset, raw.annotations.description)]
    key = config.SAMPLE_START_KEY.lower()
    hits = [o for o, d in ann if key in d.lower()]
    return (min(hits) if hits else None), ann

def find_onset(ann, key):
    hits = [o for o, d in ann if key.lower() in d.lower()]
    return min(hits) if hits else None

def _decimate_chunked(raw, picks, factor, progress):
    """Chunked read + integer-ratio anti-aliased downsampling. A margin is kept on
    both sides of each chunk to avoid filter transients at the chunk boundaries."""
    n_in = raw.n_times
    n_out = -(-n_in // factor)
    out = np.empty((len(picks), n_out), dtype=np.float32)
    chunk_out = 60_000       # output samples per chunk (120 s at 500 Hz)
    margin_out = 1_000       # margin on both sides (2 s at 500 Hz)
    n_chunks = -(-n_out // chunk_out)
    dc = None                # per-channel DC offset (median of the first chunk), removed before the float32 cast for precision
    for k, s_out in enumerate(range(0, n_out, chunk_out)):
        e_out = min(s_out + chunk_out, n_out)
        rs = max(0, (s_out - margin_out) * factor)
        re = min(n_in, (e_out + margin_out) * factor)
        x = raw.get_data(picks=picks, start=rs, stop=re)          # volts, float64
        y = resample_poly(x, 1, factor, axis=1, padtype="mean")
        off = s_out - rs // factor
        y = y[:, off:off + (e_out - s_out)] * 1e6                 # µV, float64
        if dc is None:
            dc = np.median(y, axis=1, keepdims=True)
        out[:, s_out:e_out] = (y - dc).astype(np.float32)
        if progress:
            progress(0.05 + 0.85 * (k + 1) / n_chunks, f"Reading and downsampling {k + 1}/{n_chunks}")
    return out


def _highpass(data, fs, l_freq):
    """Zero-phase high-pass filter (4th-order Butterworth) along the time axis."""
    sos = butter(4, l_freq, btype="highpass", fs=fs, output="sos")
    padlen = max(int(3 * fs / l_freq), 256)     # cover the filter transient (samples)
    padlen = min(padlen, data.shape[1] - 1)
    return sosfiltfilt(sos, data, axis=1, padlen=padlen).astype(np.float32)


def load_eeg(path, target_fs=config.TARGET_FS, progress=None, use_cache=True, ch_prefix=None, highpass=None):
    path = Path(path)
    st = path.stat()
    tag = f"_{ch_prefix}" if ch_prefix else ""
    hp_tag = f"_hp{highpass}" if highpass else ""
    cache_file = config.CACHE_DIR / f"{path.stem}{tag}{hp_tag}_{st.st_size}_{int(st.st_mtime)}_{int(target_fs)}.npz"

    if progress:
        progress(0.02, "Opening file...")
    raw = _open_raw(str(path))
    fs = raw.info["sfreq"]
    sample_start, ann = find_sample_start(raw)
    video_start = find_onset(ann, config.VIDEO_START_KEY)

    if use_cache and cache_file.exists():
        if progress:
            progress(0.5, "Reading cache...")
        z = np.load(cache_file)
        return EEGData(z["data"], [str(s) for s in z["names"]], float(z["fs"]), sample_start, video_start, ann)

    types = raw.get_channel_types()
    picks = [i for i, t in enumerate(types) if t != "stim"]
    if ch_prefix:
        pre = ch_prefix.upper()
        picks = [i for i in picks if raw.ch_names[i].strip().upper().startswith(pre)]
        if not picks:
            raise ValueError(f"No channels starting with {ch_prefix} in {path.name}")
    names = [raw.ch_names[i] for i in picks]

    ratio = fs / target_fs
    if ratio >= 1 and abs(ratio - round(ratio)) < 1e-6:
        data = _decimate_chunked(raw, picks, int(round(ratio)), progress)
    else:
        # Non-integer ratio: fall back to a full-array MNE resample (uses more memory)
        if progress:
            progress(0.1, "Non-integer ratio, loading the full array for resampling (slow)...")
        raw.load_data()
        raw.pick(picks)
        raw.resample(target_fs, verbose="ERROR")
        data = (raw.get_data() * 1e6).astype(np.float32)
        names = list(raw.ch_names)

    data -= np.median(data, axis=1, keepdims=True).astype(np.float32)   # remove per-channel DC offset
    if highpass is not None:
        data = _highpass(data, float(target_fs), highpass)
    eeg = EEGData(data, names, float(target_fs), sample_start, video_start, ann)

    if use_cache:
        config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        if progress:
            progress(0.95, "Writing cache...")
        np.savez(cache_file, data=data, names=np.array(names), fs=float(target_fs))
    if progress:
        progress(1.0, "Done")
    return eeg

def apply_channel_order(eeg, path):
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            nums = [s.strip() for s in f if s.strip()]
    except OSError:
        return eeg
    want = [f"L{n}" for n in reversed(nums)] + [f"R{n}" for n in nums]
    pos = {n.strip().upper(): i for i, n in enumerate(eeg.names)}
    idx = [pos[w] for w in want if w in pos]
    used = set(idx)
    idx += [i for i in range(len(eeg.names)) if i not in used]
    eeg.data = eeg.data[idx]
    eeg.names = [eeg.names[i] for i in idx]
    return eeg