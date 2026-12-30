"""Decoding helpers for the 05_decoding notebooks.

TFR features are computed on a 500 Hz copy of each block's preprocessed ECoG,
sliced into 15 frequency bins x 10 time bins, normalized with a Static baseline
pooled over the whole session, and evaluated with per-keypoint PLS. The outer
evaluation keeps the original 70/30 temporal split; hyperparameter selection
uses contiguous inner cross-validation on the training segment only.
"""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import mne
from scipy.stats import pearsonr
from sklearn.cross_decomposition import PLSRegression
from threadpoolctl import threadpool_limits

from bmi_free.annot import (ANNOT_KIND_INVOL, get_annots_path,
                            get_video_recording)
from bmi_free.features import select_coors, select_features, slice_features
from bmi_free.io import (import_annots, import_data_info, path as data_path)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DECODING_BLOCKS = ('A00', 'B01')
N_FREQ_BINS = 15
N_TIME_BINS = 10
TIME_RANGE = (-1.0, 0.0)
ECOG_SFREQ = 500.0
TFR_SFREQ = 100.0
FMIN = 0.0
FMAX = 150.0
GEOM_FMIN = 1.0
N_COMP = 10
TRAIN_FRAC = 0.7
INVOL_CONDITIONS = ('All', 'Whole-body')


# ---------------------------------------------------------------------------
# Frequency grids
# ---------------------------------------------------------------------------
def make_freq_grid(space: str, n_bins: int = N_FREQ_BINS, fmin: float = FMIN,
                   fmax: float = FMAX, geom_fmin: float = GEOM_FMIN):
    """Return (centers, edges) of ``n_bins`` frequency bins covering (fmin, fmax].

    The linear grid partitions (fmin, fmax] into equal-width bins. The
    geometric grid partitions (geom_fmin, fmax] into equal-ratio bins because
    log spacing cannot start at 0 Hz.
    """
    if space == 'linspace':
        edges = np.linspace(fmin, fmax, n_bins + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
    elif space == 'geomspace':
        edges = np.geomspace(geom_fmin, fmax, n_bins + 1)
        centers = np.sqrt(edges[:-1] * edges[1:])
    else:
        raise ValueError(f"Unknown frequency spacing: {space!r}")
    return centers.astype(float), edges.astype(float)


def frequency_grid_table(params: dict) -> pd.DataFrame:
    """Tabulate centers, edges, spacing and nominal half-bandwidth of a grid."""
    centers = np.asarray(params['freqs'], dtype=float)
    edges = np.asarray(params['freq_edges'], dtype=float)
    n_cycles = np.asarray(params['n_cycles'], dtype=float)
    t_win = n_cycles / centers
    if params['method'] == 'multitaper':
        half_bw = (params['time_bandwidth'] / 2.0) / t_win
    else:
        half_bw = centers / n_cycles
    spacing = np.r_[np.nan, np.diff(centers)]
    table = pd.DataFrame({
        'bin': np.arange(1, len(centers) + 1),
        'lower_hz': edges[:-1],
        'upper_hz': edges[1:],
        'center_hz': centers,
        'width_hz': edges[1:] - edges[:-1],
        'ratio_to_prev': np.r_[np.nan, centers[1:] / centers[:-1]],
        'spacing_to_prev_hz': spacing,
        't_window_s': t_win,
        'half_bw_hz': half_bw,
        'spacing_lt_half_bw': np.abs(spacing) < half_bw,
    })
    return table


def check_freq_grid(params: dict) -> pd.DataFrame:
    """Validate the frequency grid and return its check table."""
    centers = np.asarray(params['freqs'], dtype=float)
    edges = np.asarray(params['freq_edges'], dtype=float)
    if len(centers) != int(params['n_freq_bins']):
        raise AssertionError(
            f"expected {params['n_freq_bins']} bins, got {len(centers)}")
    if not np.all(np.diff(centers) > 0):
        raise AssertionError('frequency centers are not strictly increasing')
    if not np.all(np.diff(edges) > 0):
        raise AssertionError('frequency edges are not strictly increasing')
    if centers[0] <= params['fmin'] - 1e-9 or centers[-1] > params['fmax'] + 1e-9:
        raise AssertionError('frequency centers fall outside (fmin, fmax]')
    if len(np.unique(np.round(centers, 6))) != len(centers):
        raise AssertionError('duplicate frequency centers')
    return frequency_grid_table(params)


# ---------------------------------------------------------------------------
# TFR parameter dicts
# ---------------------------------------------------------------------------
def make_tfr_params(*, method: str = 'multitaper', freq_space: str = 'linspace',
                    t_window: float | None = 0.1, n_cycles=None,
                    time_bandwidth: float = 4.0,
                    n_freq_bins: int = N_FREQ_BINS, fmin: float = FMIN,
                    fmax: float = FMAX, geom_fmin: float = GEOM_FMIN,
                    tfr_sfreq: float = TFR_SFREQ) -> dict:
    """Build a JSON-serializable TFR parameter dictionary.

    When ``n_cycles`` is None the cycle count follows ``freqs * t_window``
    (fixed time window); otherwise a fixed cycle count is used.
    """
    centers, edges = make_freq_grid(freq_space, n_freq_bins, fmin, fmax,
                                    geom_fmin)
    if n_cycles is None:
        n_cycles_arr = centers * float(t_window)
        mode = 't_window'
        t_window_value = float(t_window)
    else:
        n_cycles_arr = np.broadcast_to(
            np.asarray(n_cycles, dtype=float), centers.shape).astype(float).copy()
        mode = 'fixed'
        t_window_value = None
    params = {
        'method': method,
        'freq_space': freq_space,
        'freqs': centers.tolist(),
        'freq_edges': edges.tolist(),
        'n_freq_bins': int(n_freq_bins),
        'fmin': float(fmin),
        'fmax': float(fmax),
        'geom_fmin': float(geom_fmin),
        'n_cycles_mode': mode,
        'n_cycles': n_cycles_arr.tolist(),
        't_window': t_window_value,
        'time_bandwidth': (float(time_bandwidth)
                           if method == 'multitaper' else None),
        'tfr_sfreq': float(tfr_sfreq),
        'ecog_sfreq': float(ECOG_SFREQ),
    }
    return params


def tfr_params_key(params: dict) -> str:
    """Short stable hash of the parameters that change the TFR data."""
    keys = ('method', 'freqs', 'n_cycles', 'time_bandwidth', 'tfr_sfreq',
            'ecog_sfreq')
    payload = json.dumps({k: params[k] for k in keys if k in params},
                         sort_keys=True)
    return hashlib.sha1(payload.encode('utf-8')).hexdigest()[:12]


def tfr_params_label(params: dict) -> str:
    """Human-readable label of a TFR configuration."""
    parts = [str(params['method']), str(params['freq_space'])]
    if params['n_cycles_mode'] == 't_window':
        parts.append(f"tw{params['t_window']:g}")
    else:
        parts.append(f"nc{np.mean(params['n_cycles']):g}")
    if params['method'] == 'multitaper':
        parts.append(f"tb{params['time_bandwidth']:g}")
    parts.append(f"fs{params['tfr_sfreq']:g}")
    return '_'.join(parts).replace('.', 'p')


def _tfr_window_support(params: dict) -> float:
    """Maximum temporal support (s) of the TFR smoothing kernels."""
    freqs = np.asarray(params['freqs'], dtype=float)
    n_cycles = np.asarray(params['n_cycles'], dtype=float)
    return float(np.max(n_cycles / freqs))


# ---------------------------------------------------------------------------
# TFR computation
# ---------------------------------------------------------------------------
def _prep_bdf_path(block: str) -> Path:
    return data_path['ecog'] / 'prep' / f'ecog_{block}_prep.bdf'


def _read_prep_raw(block: str, tmin=None, tmax=None, reader=None):
    """Read a time range of the preprocessed BDF with pyedflib.

    ``first_samp`` keeps the absolute ECoG timeline, while ``raw.times`` starts
    at zero as usual for MNE Raw objects. Reading only the requested range
    avoids MNE's full-file annotation scan, which is slow on these BDFs.
    """
    from pyedflib import EdfReader

    if reader is None:
        reader = EdfReader(str(_prep_bdf_path(block)))
        close = True
    else:
        close = False
    try:
        ch_names = list(reader.getSignalLabels())
        sfreq = float(reader.getSampleFrequency(0))
        n_total = int(reader.getNSamples()[0])
        i0 = 0 if tmin is None else max(0, int(round(tmin * sfreq)))
        i1 = n_total if tmax is None else min(n_total, int(round(tmax * sfreq)))
        n = max(0, i1 - i0)
        data = np.empty((len(ch_names), n), dtype=np.float64)
        for ch in range(len(ch_names)):
            data[ch] = reader.readSignal(ch, start=i0, n=n)
    finally:
        if close:
            reader.close()
    info = mne.create_info(ch_names, sfreq=sfreq,
                           ch_types=['eeg'] * len(ch_names))
    info['description'] = block
    return mne.io.RawArray(data, info, first_samp=i0, verbose='ERROR')


def _compute_power_chunk(data: np.ndarray, sfreq: float, params: dict) -> np.ndarray:
    """Compute power TFR of one contiguous chunk, shape (ch, freq, n_t_out)."""
    from mne.time_frequency import tfr_array_morlet, tfr_array_multitaper

    freqs = np.asarray(params['freqs'], dtype=float)
    n_cycles = np.asarray(params['n_cycles'], dtype=float)
    decim = int(round(sfreq / params['tfr_sfreq']))
    seg = np.asarray(data, dtype=float)[None, :, :]
    if params['method'] == 'multitaper':
        power = tfr_array_multitaper(
            seg, sfreq=sfreq, freqs=freqs, n_cycles=n_cycles,
            time_bandwidth=params['time_bandwidth'], output='power',
            decim=decim, n_jobs=1)
    elif params['method'] == 'morlet':
        power = tfr_array_morlet(
            seg, sfreq=sfreq, freqs=freqs, n_cycles=n_cycles,
            output='power', decim=decim, n_jobs=1)
    else:
        raise ValueError(f"Unknown TFR method: {params['method']!r}")
    return power[0]


def compute_tfr(block: str, params: dict, cache_dir=None,
                chunk_s: float = 200.0,
                n_jobs: int = 6) -> 'mne.time_frequency.RawTFRArray':
    """Compute or load the block TFR on the ECoG timeline.

    The preprocessed BDF is resampled to 500 Hz and the TFR is computed in
    time chunks with a wavelet margin so the output is identical to a single
    full-length call while keeping memory bounded.
    """
    cache_dir = Path(cache_dir) if cache_dir is not None else None
    key = tfr_params_key(params)
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        f_data = cache_dir / f'tfr_{block}_{key}.npy'
        f_meta = cache_dir / f'tfr_{block}_{key}.json'
        if f_data.exists() and f_meta.exists():
            meta = json.loads(f_meta.read_text(encoding='utf-8'))
            if (np.allclose(meta['freqs'], params['freqs'])
                    and meta['method'] == params['method']
                    and np.isclose(meta['tfr_sfreq'], params['tfr_sfreq'])):
                data = np.load(f_data)
                info = mne.create_info(meta['ch_names'],
                                       sfreq=params['tfr_sfreq'],
                                       ch_types=['eeg'] * len(meta['ch_names']))
                info['description'] = block
                times = meta['t0_abs'] + np.arange(data.shape[-1]) / params['tfr_sfreq']
                return mne.time_frequency.RawTFRArray(
                    info=info, data=data, times=times,
                    freqs=np.asarray(params['freqs'], dtype=float),
                    method=params['method'])

    t_start, video_duration = get_video_recording(block)
    t_end = t_start + video_duration
    raw = _read_prep_raw(block, tmin=max(0.0, t_start - 5.0), tmax=t_end + 5.0)
    raw.resample(ECOG_SFREQ, verbose='ERROR')
    sfreq = float(raw.info['sfreq'])
    t0_abs = float(raw.first_time)
    ch_names = list(raw.ch_names)
    data = raw.get_data()
    del raw
    n_ch, n_samples = data.shape
    decim = int(round(sfreq / params['tfr_sfreq']))
    n_out = len(np.arange(0, n_samples, decim))
    out = np.empty((n_ch, len(params['freqs']), n_out), dtype=np.float32)

    margin_s = 1.5 * _tfr_window_support(params) + 1.0
    chunk_n = int(chunk_s * sfreq)
    margin_n = int(np.ceil(margin_s * sfreq / decim)) * decim
    chunks = []
    for i0 in range(0, n_samples, chunk_n):
        i1 = min(n_samples, i0 + chunk_n)
        j0 = max(0, i0 - margin_n)
        j1 = min(n_samples, i1 + margin_n)
        chunks.append((i0, i1, j0, j1))

    def run_chunk(bounds):
        i0, i1, j0, j1 = bounds
        power = _compute_power_chunk(data[:, j0:j1], sfreq, params)
        seg_times = (j0 + np.arange(power.shape[-1]) * decim) / sfreq
        mask = ((seg_times >= i0 / sfreq - 1e-9)
                & (seg_times < i1 / sfreq - 1e-9))
        global_idx = np.round(seg_times[mask] * params['tfr_sfreq']).astype(int)
        return global_idx, power[:, :, mask].astype(np.float32)

    if n_jobs is None or n_jobs <= 1:
        chunk_results = [run_chunk(c) for c in chunks]
    else:
        with threadpool_limits(limits=1):
            with ThreadPoolExecutor(max_workers=int(n_jobs)) as ex:
                chunk_results = list(ex.map(run_chunk, chunks))
    for global_idx, block_out in chunk_results:
        out[:, :, global_idx] = block_out
    del data

    times = t0_abs + np.arange(n_out) / params['tfr_sfreq']
    if cache_dir is not None:
        np.save(f_data, out)
        f_meta.write_text(json.dumps({
            'block': block, 'ch_names': ch_names,
            'freqs': list(params['freqs']), 'method': params['method'],
            'tfr_sfreq': params['tfr_sfreq'], 'key': key,
            't0_abs': t0_abs,
        }), encoding='utf-8')

    info = mne.create_info(ch_names, sfreq=params['tfr_sfreq'],
                           ch_types=['eeg'] * n_ch)
    info['description'] = block
    return mne.time_frequency.RawTFRArray(
        info=info, data=out, times=times,
        freqs=np.asarray(params['freqs'], dtype=float),
        method=params['method'])


# ---------------------------------------------------------------------------
# Session Static baseline
# ---------------------------------------------------------------------------
def session_blocks(block: str) -> list:
    """Blocks of the same session that have prep ECoG and involvement tables."""
    prefix = block[:2]
    df_info = import_data_info(if_select=False)
    out = []
    for b in df_info.index:
        b = str(b)
        if not b.startswith(prefix):
            continue
        prep = data_path['ecog'] / 'prep' / f'ecog_{b}_prep.bdf'
        invol = Path(get_annots_path(b, ANNOT_KIND_INVOL))
        if prep.exists() and invol.exists():
            out.append(b)
    return out


def static_spans(block: str) -> pd.DataFrame:
    """All Static spans of the session containing ``block`` (ECoG timeline)."""
    rows = []
    for b in session_blocks(block):
        path_invol = Path(get_annots_path(b, ANNOT_KIND_INVOL))
        if not path_invol.exists():
            continue
        df = import_annots(path_invol, type='involvement', subset=['Static'])
        for _, row in df.iterrows():
            onset = float(row['onset'])
            rows.append((b, onset, onset + float(row['duration'])))
    return pd.DataFrame(rows, columns=['block', 'onset', 'end'])


def static_baseline(block: str, params: dict, cache_dir=None, tfr=None) -> dict:
    """Per-(channel, frequency) mean/std of dB power over session Static spans.

    When ``tfr`` is given, Static spans belonging to ``block`` itself are read
    from it instead of reloading the BDF.
    """
    cache_dir = Path(cache_dir) if cache_dir is not None else None
    session = block[:2]
    key = f'{session}_{tfr_params_key(params)}'
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        f_cache = cache_dir / f'baseline_{key}.npz'
        if f_cache.exists():
            z = np.load(f_cache)
            return {'mean': z['mean'], 'std': z['std'],
                    'n_samples': int(z['n_samples']),
                    'ch_names': [str(c) for c in z['ch_names']]}

    spans = static_spans(block)
    if spans.empty:
        raise ValueError(f'No Static segments found in session {session}')

    margin_s = 1.5 * _tfr_window_support(params) + 1.0
    decim = int(round(ECOG_SFREQ / params['tfr_sfreq']))

    ch_names = None
    total = 0
    sum_p = sumsq_p = None
    for b, sub in spans.groupby('block'):
        if tfr is not None and b == block:
            t_tfr = tfr.times
            for _, row in sub.iterrows():
                onset, end = float(row['onset']), float(row['end'])
                mask = (t_tfr >= onset) & (t_tfr <= end)
                if not mask.any():
                    continue
                db = 10.0 * np.log10(np.maximum(tfr.data[:, :, mask], 1e-30))
                if sum_p is None:
                    ch_names = list(tfr.ch_names)
                    sum_p = np.zeros(db.shape[:2], dtype=np.float64)
                    sumsq_p = np.zeros(db.shape[:2], dtype=np.float64)
                elif ch_names != list(tfr.ch_names):
                    raise ValueError('channel order differs across session blocks')
                sum_p += db.sum(axis=-1)
                sumsq_p += (db ** 2).sum(axis=-1)
                total += db.shape[-1]
            continue
        from pyedflib import EdfReader

        reader = EdfReader(str(_prep_bdf_path(b)))
        try:
            n_total = int(reader.getNSamples()[0])
            sfreq_raw = float(reader.getSampleFrequency(0))
            t_end_raw = n_total / sfreq_raw
            for _, row in sub.iterrows():
                onset, end = float(row['onset']), float(row['end'])
                tmin = max(0.0, onset - margin_s)
                tmax = min(t_end_raw, end + margin_s)
                if tmax - tmin < 0.2:
                    continue
                seg = _read_prep_raw(b, tmin=tmin, tmax=tmax, reader=reader)
                seg.resample(ECOG_SFREQ, verbose='ERROR')
                sfreq = float(seg.info['sfreq'])
                power = _compute_power_chunk(seg.get_data(), sfreq, params)
                seg_times = seg.first_time + np.arange(power.shape[-1]) * decim / sfreq
                mask = (seg_times >= onset) & (seg_times <= end)
                if not mask.any():
                    continue
                db = 10.0 * np.log10(np.maximum(power[:, :, mask], 1e-30))
                if sum_p is None:
                    ch_names = list(seg.ch_names)
                    sum_p = np.zeros(db.shape[:2], dtype=np.float64)
                    sumsq_p = np.zeros(db.shape[:2], dtype=np.float64)
                elif ch_names != list(seg.ch_names):
                    raise ValueError('channel order differs across session blocks')
                sum_p += db.sum(axis=-1)
                sumsq_p += (db ** 2).sum(axis=-1)
                total += db.shape[-1]
        finally:
            reader.close()

    if total == 0:
        raise ValueError(f'No Static TFR samples found in session {session}')
    mean = sum_p / total
    var = sumsq_p / total - mean ** 2
    std = np.sqrt(np.maximum(var, 1e-12))
    if cache_dir is not None:
        np.savez(f_cache, mean=mean, std=std, n_samples=total,
                 ch_names=np.asarray(ch_names))
    return {'mean': mean, 'std': std, 'n_samples': total,
            'ch_names': list(ch_names)}


# ---------------------------------------------------------------------------
# Feature slicing and targets
# ---------------------------------------------------------------------------
def build_features(tfr, block: str, params: dict,
                   time_range: tuple = TIME_RANGE,
                   n_time_bins: int = N_TIME_BINS,
                   baseline: dict | None = None):
    """Slice a TFR into (frames, channels, freqs, time bins) and normalize.

    Returns the MNE features object and its float32 data array. The Static
    baseline is applied per (channel, frequency) after the dB conversion done
    inside ``slice_features``.
    """
    t0, t1 = time_range
    time_step = (t1 - t0) / n_time_bins
    features = slice_features(tfr, time_range=(t0, t1), time_step=time_step)
    X = features.data
    if X.dtype != np.float32:
        X = X.astype(np.float32, copy=False)
    if baseline is not None:
        mean = np.asarray(baseline['mean'], dtype=np.float32)
        std = np.asarray(baseline['std'], dtype=np.float32)
        X -= mean[None, :, :, None]
        X /= std[None, :, :, None]
    return features, X


def load_kinematics(block: str, kind: str = 'global') -> pd.DataFrame:
    """Load a kinematics table with a (keypoint, quantity) column index."""
    fname = data_path['movement'] / 'kinematics' / f'kinematics_{kind}_{block}.csv'
    df = pd.read_csv(fname, header=[0, 1], index_col=0)
    df.index = df.index.to_numpy(dtype=float)
    df.index.name = 'time'
    return df


def make_targets(df_kin: pd.DataFrame, quantity: str) -> pd.DataFrame:
    """Select one quantity per keypoint, index = ECoG time in seconds."""
    out = df_kin.xs(quantity, axis=1, level=1).copy()
    out.index = out.index.to_numpy(dtype=float)
    out.index.name = 'time'
    return out


def align_targets(features, block: str, targets: pd.DataFrame):
    """Interpolate targets at the feature frame times on the ECoG timeline."""
    frame_times = features.metadata['frame_times'].to_numpy(dtype=float)
    t_start, _ = get_video_recording(block)
    abs_times = frame_times + t_start
    kin_time = targets.index.to_numpy(dtype=float)
    aligned = {}
    for keypoint in targets.columns:
        y = targets[keypoint].to_numpy(dtype=float)
        ok = np.isfinite(y)
        aligned[keypoint] = np.interp(abs_times, kin_time[ok], y[ok],
                                      left=np.nan, right=np.nan)
    df_aligned = pd.DataFrame(aligned, index=pd.Index(frame_times, name='frame_time'))
    pos = np.clip(np.searchsorted(kin_time, abs_times), 1, len(kin_time) - 1)
    dist = np.minimum(np.abs(abs_times - kin_time[pos - 1]),
                      np.abs(abs_times - kin_time[pos]))
    info = {
        'n_frames': len(abs_times),
        'n_target_rows': len(kin_time),
        'max_nearest_dist_s': float(np.max(dist)),
        'median_nearest_dist_s': float(np.median(dist)),
    }
    return df_aligned, info


def involvement_labels(block: str, times_abs: np.ndarray) -> np.ndarray:
    """Label each absolute time with its involvement description (or 'None')."""
    labels = np.full(len(times_abs), 'None', dtype=object)
    path_invol = Path(get_annots_path(block, ANNOT_KIND_INVOL))
    if not path_invol.exists():
        return labels
    df = import_annots(path_invol, type='involvement')
    for _, row in df.iterrows():
        onset = float(row['onset'])
        end = onset + float(row['duration'])
        mask = (times_abs >= onset) & (times_abs <= end)
        labels[mask] = str(row['description'])
    return labels


# ---------------------------------------------------------------------------
# Metrics and PLS evaluation
# ---------------------------------------------------------------------------
def metrics(y_true, y_pred) -> dict:
    """Regression metrics for one prediction vector."""
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[ok], y_pred[ok]
    n = int(len(y_true))
    out = {'n': n, 'r': np.nan, 'rmse': np.nan, 'nrmse': np.nan,
           'r2': np.nan, 'bias': np.nan, 'slope': np.nan}
    if n < 3:
        return out
    sd_true = float(np.std(y_true))
    sd_pred = float(np.std(y_pred))
    if sd_true > 0 and sd_pred > 0:
        out['r'] = float(pearsonr(y_true, y_pred)[0])
    out['rmse'] = float(np.sqrt(np.mean((y_pred - y_true) ** 2)))
    out['nrmse'] = float(out['rmse'] / sd_true) if sd_true > 0 else np.nan
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    out['r2'] = (float(1.0 - np.sum((y_pred - y_true) ** 2) / ss_tot)
                 if ss_tot > 0 else np.nan)
    out['bias'] = float(np.mean(y_pred - y_true))
    if sd_true > 0:
        out['slope'] = float(np.polyfit(y_true, y_pred, 1)[0])
    return out


def gather_features(X: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Copy selected frames into a float64 2-D matrix without a large temp copy."""
    idx = np.asarray(idx)
    n = len(idx)
    p = int(np.prod(X.shape[1:]))
    out = np.empty((n, p), dtype=np.float64)
    chunk = 2000
    for i in range(0, n, chunk):
        j = min(n, i + chunk)
        out[i:j] = X[idx[i:j]].reshape(j - i, p)
    return out


def fit_pls_predict(X_train: np.ndarray, y_train: np.ndarray,
                    X_pred: np.ndarray, n_components: int = N_COMP) -> np.ndarray:
    """Fit PLS on a disposable float64 matrix and return predictions."""
    pls = PLSRegression(n_components=n_components, scale=False,
                        max_iter=500, copy=False)
    pls.fit(np.asarray(X_train, dtype=np.float64),
            np.asarray(y_train, dtype=np.float64).reshape(-1, 1))
    return pls.predict(np.asarray(X_pred, dtype=np.float64)).ravel()


def contiguous_time_folds(times: np.ndarray, n_folds: int, purge_s: float):
    """Contiguous folds over time-sorted samples with a purge gap."""
    n = len(times)
    bounds = np.linspace(0, n, n_folds + 1).astype(int)
    folds = []
    for k in range(n_folds):
        val = np.arange(bounds[k], bounds[k + 1])
        if len(val) == 0:
            continue
        t0, t1 = times[val[0]], times[val[-1]]
        train = np.flatnonzero((times < t0 - purge_s) | (times > t1 + purge_s))
        folds.append((train, val))
    return folds


def evaluate_keypoint(X: np.ndarray, y: np.ndarray, frame_times: np.ndarray,
                      sel_mask: np.ndarray, *, n_components: int = N_COMP,
                      train_frac: float = TRAIN_FRAC, n_inner_folds: int = 3,
                      purge_s: float = 1.0, states: np.ndarray | None = None,
                      frame_stride: int = 1, min_frames: int = 200,
                      base: dict | None = None):
    """Evaluate one keypoint with the 70/30 split and inner CV on train."""
    base = {} if base is None else dict(base)
    rows = []
    sel = np.flatnonzero(sel_mask & np.isfinite(y))
    if frame_stride > 1:
        sel = sel[::frame_stride]
    if len(sel) < min_frames:
        return rows
    n_train = int(len(sel) * train_frac)
    if n_train < 20 or len(sel) - n_train < 20:
        return rows
    train_sel = sel[:n_train]
    test_sel = sel[n_train:]

    # Purge training frames whose centered TFR kernels can reach the test period.
    test_start_time = frame_times[test_sel[0]]
    train_sel = train_sel[frame_times[train_sel] <= test_start_time - purge_s]
    if len(train_sel) < 20:
        return rows

    # Inner CV on the training segment only.
    inner_pred = np.full(len(train_sel), np.nan)
    folds = contiguous_time_folds(frame_times[train_sel], n_inner_folds, purge_s)
    for tr_local, va_local in folds:
        if len(tr_local) < 20 or len(va_local) < 5:
            continue
        X_tr = gather_features(X, train_sel[tr_local])
        X_va = gather_features(X, train_sel[va_local])
        inner_pred[va_local] = fit_pls_predict(
            X_tr, y[train_sel[tr_local]], X_va, n_components)
        del X_tr, X_va
    m_inner = metrics(y[train_sel], inner_pred)

    # Final fit on the whole training segment, evaluated on the held-out test.
    X_tr = gather_features(X, train_sel)
    X_te = gather_features(X, test_sel)
    y_pred_test = fit_pls_predict(X_tr, y[train_sel], X_te, n_components)
    del X_tr, X_te
    m_test = metrics(y[test_sel], y_pred_test)

    row = dict(base)
    row.update({
        'n_train': int(len(train_sel)), 'n_test': int(len(test_sel)),
        'n_inner': int(np.isfinite(inner_pred).sum()),
        'state': 'all',
        'r_inner': m_inner['r'], 'rmse_inner': m_inner['rmse'],
        'nrmse_inner': m_inner['nrmse'], 'r2_inner': m_inner['r2'],
        'r_test': m_test['r'], 'rmse_test': m_test['rmse'],
        'nrmse_test': m_test['nrmse'], 'r2_test': m_test['r2'],
        'bias_test': m_test['bias'], 'slope_test': m_test['slope'],
        'y_std_test': float(np.std(y[test_sel])),
    })
    rows.append(row)

    # Per-involvement breakdown on the test segment (no extra fits).
    if states is not None:
        st = states[test_sel]
        for label in pd.unique(st):
            mask = st == label
            if int(mask.sum()) < 20:
                continue
            ms = metrics(y[test_sel][mask], y_pred_test[mask])
            sub = dict(base)
            sub.update({
                'n_train': int(len(train_sel)),
                'n_test': int(mask.sum()),
                'n_inner': int(np.isfinite(inner_pred).sum()),
                'state': str(label),
                'r_inner': np.nan, 'rmse_inner': np.nan,
                'nrmse_inner': np.nan, 'r2_inner': np.nan,
                'r_test': ms['r'], 'rmse_test': ms['rmse'],
                'nrmse_test': ms['nrmse'], 'r2_test': ms['r2'],
                'bias_test': ms['bias'], 'slope_test': ms['slope'],
                'y_std_test': float(np.std(y[test_sel][mask])),
            })
            rows.append(sub)
    return rows


def evaluate_config(blocks, params: dict, *, time_range: tuple = TIME_RANGE,
                    n_time_bins: int = N_TIME_BINS,
                    conditions=INVOL_CONDITIONS, n_components: int = N_COMP,
                    train_frac: float = TRAIN_FRAC, n_inner_folds: int = 3,
                    purge_s: float | None = None, cache_dir=None,
                    target_kind: str = 'global', quantity: str = 'vel_norm',
                    frame_stride: int = 1, n_jobs: int = 6,
                    progress=None) -> pd.DataFrame:
    """Run the full PLS evaluation for one feature configuration."""
    if purge_s is None:
        purge_s = _tfr_window_support(params) + 0.05
    config_cols = {
        'tfr_label': tfr_params_label(params),
        'method': params['method'],
        'freq_space': params['freq_space'],
        'n_cycles_mode': params['n_cycles_mode'],
        'n_cycles_fixed': (float(params['n_cycles'][0])
                           if params['n_cycles_mode'] == 'fixed' else np.nan),
        't_window': params['t_window'],
        'time_bandwidth': params['time_bandwidth'],
        'time_range': f'[{time_range[0]:.2f},{time_range[1]:.2f})',
        'time_start': float(time_range[0]),
        'time_end': float(time_range[1]),
        'window_width': float(time_range[1] - time_range[0]),
        'n_time_bins': int(n_time_bins),
        'time_step': float((time_range[1] - time_range[0]) / n_time_bins),
    }
    rows = []
    for block in blocks:
        if progress is not None:
            progress(f'{block}: compute/load TFR {tfr_params_label(params)}')
        tfr = compute_tfr(block, params, cache_dir=cache_dir)
        baseline = static_baseline(block, params, cache_dir=cache_dir, tfr=tfr)
        if list(baseline['ch_names']) != list(tfr.ch_names):
            raise ValueError(
                f"baseline channels of session {block[:2]} differ from {block}")
        features, X = build_features(tfr, block, params, time_range=time_range,
                                     n_time_bins=n_time_bins,
                                     baseline=baseline)
        del tfr
        frame_times = features.metadata['frame_times'].to_numpy(dtype=float)
        finite_x = np.empty(len(X), dtype=bool)
        for i in range(0, len(X), 4000):
            finite_x[i:i + 4000] = np.isfinite(X[i:i + 4000]).all(axis=(1, 2, 3))
        bad_idx = select_features(features)
        not_bad = np.zeros(len(features), dtype=bool)
        not_bad[bad_idx] = True

        targets = make_targets(load_kinematics(block, target_kind), quantity)
        aligned, align_info = align_targets(features, block, targets)
        t_start, _ = get_video_recording(block)
        states = involvement_labels(block, frame_times + t_start)
        if progress is not None:
            progress(f'{block}: alignment {align_info}')

        for condition in conditions:
            def run_keypoint(keypoint, condition=condition):
                y = aligned[keypoint].to_numpy(dtype=float)
                coor_idx = select_coors(
                    block, keypoint, frame_times,
                    involvement=None if condition == 'All' else condition)
                coor_mask = np.zeros(len(features), dtype=bool)
                coor_mask[coor_idx] = True
                sel = finite_x & not_bad & coor_mask & np.isfinite(y)
                base = {'block': block, 'monkey': block[:1],
                        'keypoint': keypoint, 'condition': condition}
                base.update(config_cols)
                out_rows = evaluate_keypoint(
                    X, y, frame_times, sel, n_components=n_components,
                    train_frac=train_frac, n_inner_folds=n_inner_folds,
                    purge_s=purge_s, states=states,
                    frame_stride=frame_stride, base=base)
                if progress is not None:
                    progress(f'{block} {condition} {keypoint}: done')
                return out_rows

            keypoints = list(aligned.columns)
            if n_jobs is None or n_jobs <= 1:
                for keypoint in keypoints:
                    rows.extend(run_keypoint(keypoint))
            else:
                # PLS fits are memory-bandwidth bound; running keypoints in
                # threads scales well once BLAS internal threads are capped.
                with threadpool_limits(limits=1):
                    with ThreadPoolExecutor(max_workers=int(n_jobs)) as ex:
                        futures = [ex.submit(run_keypoint, keypoint)
                                   for keypoint in keypoints]
                        for future in futures:
                            rows.extend(future.result())
        del X, features
    return pd.DataFrame(rows)


def summarize_results(df: pd.DataFrame) -> pd.DataFrame:
    """Mean/std across keypoints for each configuration and condition."""
    metric_cols = [c for c in (
        'r_inner', 'rmse_inner', 'nrmse_inner', 'r2_inner',
        'r_test', 'rmse_test', 'nrmse_test', 'r2_test',
        'bias_test', 'slope_test') if c in df.columns]
    exclude = {'block', 'monkey', 'keypoint', 'n_train', 'n_test',
               'n_inner', 'y_std_test', 'state', *metric_cols}
    group_cols = [c for c in df.columns if c not in exclude]
    overall = df[df['state'] == 'all'].copy()
    agg = overall.groupby(group_cols, dropna=False)[metric_cols].agg(
        ['mean', 'std'])
    return agg
