"""Read kinematics CSVs: the first column is time (s), the remaining columns are joints."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class KinematicsData:
    data: np.ndarray      # (n_joints, n_samples) float32
    names: list           # joint names
    fs: float             # sampling rate (Hz)
    t_start: float        # time of the first sample (CSV time column, seconds)

    @property
    def duration(self):
        return self.data.shape[1] / self.fs


def load_kinematics_csv(path):
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [str(c).strip() for c in df.columns]
    tcol = "time" if "time" in df.columns else df.columns[0]
    t = df[tcol].to_numpy(dtype=float)
    names = [c for c in df.columns if c != tcol]
    vals = df[names].to_numpy(dtype=float).T                    # (n_joints, n)

    dt = float(np.median(np.diff(t)))
    if not np.allclose(np.diff(t), dt, rtol=1e-3, atol=1e-6):
        # Non-uniform time axis: interpolate onto a uniform grid (missing values stay NaN).
        grid = np.arange(t[0], t[-1] + dt / 2, dt)
        vals = np.vstack([np.interp(grid, t, v) for v in vals])
        t = grid
    return KinematicsData(vals.astype(np.float32), names, 1.0 / dt, float(t[0]))


def load_blink_times(path):
    """Read the eog_time column of the blink table (s, relative to video_start). Return empty on failure."""
    try:
        df = pd.read_excel(path)
    except Exception as ex:
        print(f"[blink] failed to read: {ex}")
        return np.array([], dtype=float)
    df.columns = [str(c).strip() for c in df.columns]
    if "eog_time" not in df.columns:
        print(f"[blink] missing eog_time column; columns: {list(df.columns)}")
        return np.array([], dtype=float)
    t = pd.to_numeric(df["eog_time"], errors="coerce").dropna().to_numpy(dtype=float)
    return np.sort(t)


def load_blink_times_csv(path):
    """Read auto-detected blink times (s, relative to sample_start). Return empty on failure."""
    try:
        df = pd.read_csv(path, encoding="utf-8-sig")
    except Exception as ex:
        print(f"[blink] failed to read {path}: {ex}")
        return np.array([], dtype=float)
    df.columns = [str(c).strip() for c in df.columns]
    if "sample_time" not in df.columns:
        print(f"[blink] missing sample_time column; columns: {list(df.columns)}")
        return np.array([], dtype=float)
    t = pd.to_numeric(df["sample_time"], errors="coerce").dropna().to_numpy(dtype=float)
    return np.sort(t)


def load_peak_times(path):
    empty = np.array([], dtype=float), []
    try:
        df = pd.read_csv(path, encoding="utf-8-sig")
    except Exception as ex:
        print(f"[peak] failed to read: {ex}")
        return empty
    df.columns = [str(c).strip() for c in df.columns]
    if not {"peak_time", "joint"}.issubset(df.columns):
        print(f"[peak] missing columns; columns: {list(df.columns)}")
        return empty
    t = pd.to_numeric(df["peak_time"], errors="coerce")
    ok = t.notna() & df["joint"].notna()
    return t[ok].to_numpy(dtype=float), df.loc[ok, "joint"].astype(str).str.strip().tolist()


def load_video_sync(path):
    try:
        import joblib
        model = joblib.load(path)
        return float(model.coef_[0]), float(model.intercept_)
    except Exception as ex:
        print(f"[sync] failed to read; using slope=1, intercept=0: {ex}")
        return 1.0, 0.0


def load_involvement(path):
    """Read the involvement table. Return (starts, ends, labels, ss_onset):
    all times are on the CSV's own time axis (s); ss_onset is the Onset of the sample_start row.
    Return empty on failure."""
    try:
        df = pd.read_csv(path, encoding="utf-8-sig")
    except Exception as ex:
        print(f"[involvement] failed to read: {ex}")
        return np.array([]), np.array([]), [], 0.0
    df.columns = [str(c).strip() for c in df.columns]
    need = {"Onset", "Duration", "Annotation", "Involvement"}
    if not need.issubset(df.columns):
        print(f"[involvement] missing columns {need - set(df.columns)}; columns: {list(df.columns)}")
        return np.array([]), np.array([]), [], 0.0

    ann = df["Annotation"].astype(str).str.strip().str.lower()
    is_ss = ann == "sample_start"
    ss_onset = float(df.loc[is_ss, "Onset"].iloc[0]) if is_ss.any() else 0.0
    if not is_ss.any():
        print("[involvement] no sample_start row; treating as 0")

    d = df[~is_ss & df["Involvement"].notna()]
    starts = pd.to_numeric(d["Onset"], errors="coerce").to_numpy(dtype=float)
    durs = pd.to_numeric(d["Duration"], errors="coerce").to_numpy(dtype=float)
    labels = [str(s).strip() for s in d["Involvement"]]
    ok = np.isfinite(starts) & np.isfinite(durs)
    keep = [i for i in range(len(labels)) if ok[i]]
    return starts[ok], (starts + durs)[ok], [labels[i] for i in keep], ss_onset


def load_involvement_table(path):
    """Read the raw involvement table (all columns preserved). Return None on failure."""
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except Exception as ex:
        print(f"[involvement] failed to read: {ex}")
        return None


def load_bad_spans(path):
    try:
        df = pd.read_csv(path, encoding="utf-8-sig")
    except Exception as ex:
        print(f"[bad span] failed to read: {ex}")
        return []
    df.columns = [str(c).strip() for c in df.columns]
    if not {"Onset", "Duration", "Annotation"}.issubset(df.columns):
        print(f"[bad span] missing columns; columns: {list(df.columns)}")
        return []
    ann = df["Annotation"].astype(str).str.strip().str.lower()
    onset = pd.to_numeric(df["Onset"], errors="coerce")
    dur = pd.to_numeric(df["Duration"], errors="coerce")
    is_ss = ann == "sample_start"
    ss = float(onset[is_ss].iloc[0]) if is_ss.any() else 0.0
    if not is_ss.any():
        print("[bad span] no sample_start row; treating as 0")
    is_bad = ann.str.startswith("bad") & onset.notna() & dur.notna()
    return [(float(o - ss), float(o + d - ss)) for o, d in zip(onset[is_bad], dur[is_bad])]


def read_kinematics_bad_spans(path):
    if Path(path).suffix.lower() == ".csv":
        df = pd.read_csv(path, encoding="utf-8-sig")
    else:
        df = pd.read_excel(path)
    df.columns = [str(c).strip() for c in df.columns]
    low = {c.lower(): c for c in df.columns}

    def pick(*keys):
        for k in keys:
            for lc, c in low.items():
                if k in lc:
                    return c
        return None

    c_on = pick("onset", "start", "begin")
    c_du = pick("duration")
    c_en = pick("end", "stop", "offset")
    if c_on is None or (c_du is None and c_en is None):
        raise ValueError(f"cannot find start/end columns; columns: {list(df.columns)}")
    s = pd.to_numeric(df[c_on], errors="coerce")
    e = s + pd.to_numeric(df[c_du], errors="coerce") if c_du else pd.to_numeric(df[c_en], errors="coerce")
    if "annotation" in low:
        is_ss = df[low["annotation"]].astype(str).str.strip().str.lower() == "sample_start"
        if is_ss.any():
            ss = float(s[is_ss].iloc[0])
            s, e = s[~is_ss] - ss, e[~is_ss] - ss
    ok = s.notna() & e.notna() & (e > s)
    spans = sorted(zip(s[ok].astype(float), e[ok].astype(float)))
    merged = []
    for a, b in spans:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def load_kinematics_bad_spans(path):
    try:
        return read_kinematics_bad_spans(path)
    except Exception as ex:
        print(f"[kinematics bad span] failed to read: {ex}")
        return []