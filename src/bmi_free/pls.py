"""pls.py
--------
PLS decoding evaluation: fixed time-percentage split, purge gap, contiguous
time-based inner CV, metrics, and optional weight storage/loading.

The public entry point is ``evaluate_config(block, params, ...)``. The
``block`` argument accepts:

- a single block id, e.g. ``'A00'``;
- a session id, e.g. ``'A0'``, expanded to the session's selected blocks
  (``selected == 1`` in ``data_info.csv``);
- an iterable of block ids and/or session ids. Blocks are grouped by their
  two-character session prefix, and all blocks in one group are merged into
  one PLS model. Thus ``['A00', 'A01']`` merges the two A0 blocks while
  ``['A00', 'B01']`` evaluates the two blocks separately.
"""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, ttest_rel
from sklearn.cross_decomposition import PLSRegression
from threadpoolctl import threadpool_limits

from bmi_free.annot import (ANNOT_KIND_BEHAV, ANNOT_KIND_LOCO,
                            get_annots_path, get_video_recording)
from bmi_free.features import (N_TIME_BINS, TIME_RANGE, align_targets,
                               build_features, compute_block_tfr,
                               load_kinematics, load_saved_tfr,
                               make_targets, miss_outlier_mask, select_coors,
                               select_features, static_baseline,
                               tfr_params_label, _tfr_window_support)
from bmi_free.io import import_annots, import_data_info, path as data_path

N_COMP = 10
TRAIN_FRAC = 0.7
LOCO_CONDITIONS = ('Locomotor', 'Walking')
SESSION_CONDITIONS = ('Locomotor', 'Walking')
LOCO_LABELS = ('Static', 'Non-locomotor', 'Locomotor')


# ---------------------------------------------------------------------------
# Metrics and model fitting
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


def _fit_pls_model(X_train: np.ndarray, y_train: np.ndarray,
                   n_components: int = N_COMP) -> PLSRegression:
    """Fit and return one PLS model on float64 arrays."""
    pls = PLSRegression(n_components=n_components, scale=False,
                        max_iter=500, copy=False)
    pls.fit(np.asarray(X_train, dtype=np.float64),
            np.asarray(y_train, dtype=np.float64).reshape(-1, 1))
    return pls


def fit_pls_predict(X_train: np.ndarray, y_train: np.ndarray,
                    X_pred: np.ndarray, n_components: int = N_COMP) -> np.ndarray:
    """Fit PLS on a disposable float64 matrix and return predictions."""
    pls = _fit_pls_model(X_train, y_train, n_components)
    return pls.predict(np.asarray(X_pred, dtype=np.float64)).ravel()


def contiguous_time_folds(times: np.ndarray, n_folds: int, purge_s: float,
                          t_lo: float | None = None,
                          t_hi: float | None = None):
    """Contiguous folds over time with a purge gap.

    When ``t_lo`` and ``t_hi`` are given the fold boundaries are fixed time
    percentages of that interval, independent of which samples are present.
    """
    times = np.asarray(times, dtype=float)
    if t_lo is None or t_hi is None:
        n = len(times)
        bounds = np.linspace(0, n, n_folds + 1).astype(int)
        folds = []
        for k in range(n_folds):
            val = np.arange(bounds[k], bounds[k + 1])
            if len(val) == 0:
                continue
            t0, t1 = times[val[0]], times[val[-1]]
            train = np.flatnonzero((times < t0 - purge_s)
                                   | (times > t1 + purge_s))
            folds.append((train, val))
        return folds

    edges = np.linspace(float(t_lo), float(t_hi), n_folds + 1)
    folds = []
    for k in range(n_folds):
        v0, v1 = float(edges[k]), float(edges[k + 1])
        if k == n_folds - 1:
            val = np.flatnonzero((times >= v0) & (times <= v1))
        else:
            val = np.flatnonzero((times >= v0) & (times < v1))
        if len(val) == 0:
            continue
        train = np.flatnonzero((times < v0 - purge_s) | (times > v1 + purge_s))
        folds.append((train, val))
    return folds


# ---------------------------------------------------------------------------
# Analysis frame grid
# ---------------------------------------------------------------------------
def _analysis_grid_mask(frame_times, analysis_fps: float | None = 10.0):
    """Boolean mask selecting frames on a uniform ``analysis_fps`` time grid.

    The native video frame rate is not necessarily an integer, so the grid is
    built in seconds and each grid time picks the nearest available frame.
    ``analysis_fps=None`` keeps every native frame.
    """
    frame_times = np.asarray(frame_times, dtype=float)
    if analysis_fps is None or float(analysis_fps) <= 0:
        return np.ones(len(frame_times), dtype=bool)
    mask = np.zeros(len(frame_times), dtype=bool)
    if len(frame_times) == 0:
        return mask
    fps = float(analysis_fps)
    t0 = float(frame_times[0])
    grid_times = np.arange(t0, float(frame_times[-1]) + 1e-9, 1.0 / fps)
    if len(grid_times) == 0:
        grid_times = np.array([t0])
    pos = np.searchsorted(frame_times, grid_times, side='left')
    left = np.clip(pos - 1, 0, len(frame_times) - 1)
    right = np.clip(pos, 0, len(frame_times) - 1)
    choose = np.where(
        np.abs(frame_times[left] - grid_times)
        <= np.abs(frame_times[right] - grid_times),
        left, right)
    mask[choose] = True
    return mask


# ---------------------------------------------------------------------------
# Single-block single-keypoint evaluation kernel
# ---------------------------------------------------------------------------
def evaluate_keypoint(X: np.ndarray, y: np.ndarray, frame_times: np.ndarray,
                      sel_mask: np.ndarray, *, n_components: int = N_COMP,
                      train_frac: float = TRAIN_FRAC, n_inner_folds: int = 3,
                      purge_s: float = 1.15, states: np.ndarray | None = None,
                      analysis_fps: float | None = 10.0,
                      min_frames: int = 200, base: dict | None = None,
                      split_time: float | None = None):
    """Evaluate one keypoint with a fixed time split, purge and inner CV.

    The train/test boundary is fixed on the analysis time axis (independent of
    keypoint masks) so all keypoints share the same test period. Masks only
    remove samples inside each period. Frames are sampled on a uniform
    ``analysis_fps`` grid (default 10 Hz; ``None`` keeps all native frames).
    """
    base = {} if base is None else dict(base)
    rows = []
    frame_times = np.asarray(frame_times, dtype=float)
    sel_mask = np.asarray(sel_mask, dtype=bool)
    grid = _analysis_grid_mask(frame_times, analysis_fps)
    sel = np.flatnonzero(sel_mask & grid & np.isfinite(y))
    if len(sel) < min_frames:
        return rows

    if split_time is None:
        t0, t1 = float(frame_times[sel[0]]), float(frame_times[sel[-1]])
        split_time = t0 + train_frac * (t1 - t0)
    split_time = float(split_time)
    train_sel = sel[frame_times[sel] < split_time]
    test_sel = sel[frame_times[sel] >= split_time]
    train_sel = train_sel[frame_times[train_sel] <= split_time - purge_s]
    if len(train_sel) < 20 or len(test_sel) < 20:
        return rows

    inner_pred = np.full(len(train_sel), np.nan)
    folds = contiguous_time_folds(
        frame_times[train_sel], n_inner_folds, purge_s,
        t_lo=float(frame_times.min()), t_hi=split_time - purge_s)
    for tr_local, va_local in folds:
        if len(tr_local) < 20 or len(va_local) < 5:
            continue
        X_tr = gather_features(X, train_sel[tr_local])
        X_va = gather_features(X, train_sel[va_local])
        inner_pred[va_local] = fit_pls_predict(
            X_tr, y[train_sel[tr_local]], X_va, n_components)
        del X_tr, X_va
    m_inner = metrics(y[train_sel], inner_pred)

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


# ---------------------------------------------------------------------------
# Block/session resolution and merged evaluation
# ---------------------------------------------------------------------------
def _prep_bdf_path(block: str) -> Path:
    return data_path['ecog'] / 'prep' / f'ecog_{block}_prep.bdf'


def _selected_blocks_for_session(session: str, df_info: pd.DataFrame) -> list:
    prefix = session[:2]
    out = []
    for b, row in df_info.iterrows():
        b = str(b)
        if not b.startswith(prefix):
            continue
        if 'selected' in df_info.columns and int(row['selected']) != 1:
            continue
        if _prep_bdf_path(b).exists():
            out.append(b)
    return out


def _normalize_eval_units(block) -> list:
    """Normalize ``block`` into a list of block groups to evaluate.

    A string block id becomes one single-block group; a string session id is
    expanded to its selected blocks; an iterable is expanded item by item and
    grouped by session prefix.
    """
    df_info = import_data_info(if_select=False)
    all_blocks = [str(b) for b in df_info.index]
    sessions = {b[:2] for b in all_blocks}

    def expand(item):
        if not isinstance(item, str):
            raise TypeError(
                f'block entries must be block or session id strings, got {type(item)!r}')
        item = item.strip()
        if item in all_blocks:
            return [item]
        if item in sessions:
            selected = _selected_blocks_for_session(item, df_info)
            if not selected:
                raise ValueError(
                    f'No selected prep block found for session {item!r}')
            return selected
        raise ValueError(f'Unknown block or session id: {item!r}')

    if isinstance(block, str):
        return [expand(block)]
    if isinstance(block, (list, tuple, set, np.ndarray)):
        items = list(block)
        if not items:
            raise ValueError('block must not be empty')
        expanded = []
        for item in items:
            expanded.extend(expand(item))
        groups = OrderedDict()
        for b in expanded:
            groups.setdefault(b[:2], [])
            if b not in groups[b[:2]]:
                groups[b[:2]].append(b)
        return list(groups.values())
    raise TypeError(
        'block must be a block id, a session id, or an iterable of them')


def _condition_time_mask(block: str, times_abs: np.ndarray,
                         condition: str) -> np.ndarray:
    """Boolean mask of frames covered by one locomotion or behavior condition."""
    times_abs = np.asarray(times_abs, dtype=float)
    if condition == 'All':
        return np.ones(len(times_abs), dtype=bool)
    if condition in LOCO_LABELS:
        path = Path(get_annots_path(block, ANNOT_KIND_LOCO))
        kind = 'locomotion'
    else:
        path = Path(get_annots_path(block, ANNOT_KIND_BEHAV))
        kind = 'behavior'
    mask = np.zeros(len(times_abs), dtype=bool)
    if not path.exists():
        return mask
    df = import_annots(path, type=kind, subset=[condition])
    for _, row in df.iterrows():
        onset = float(row['onset'])
        end = onset + float(row['duration'])
        mask |= (times_abs >= onset) & (times_abs <= end)
    return mask


def _build_compact_features(blocks, params: dict, *, time_range: tuple,
                            n_time_bins: int, conditions, cache_dir,
                            analysis_fps: float | None, target_kind: str,
                            quantity: str, kinematics_fps,
                            use_saved_tfr: bool = True, progress=None):
    """Build per-block compact feature arrays restricted to condition frames.

    By default the normalized TFR already saved in ``data/ecog/tfr/tfr_<block>.h5``
    is read; no TFR is recomputed. Set ``use_saved_tfr=False`` only for
    parameter sweeps that require recomputation from the prep BDF.
    """
    per_block = []
    for block in blocks:
        if use_saved_tfr:
            if progress is not None:
                progress(f'{block}: load saved TFR {tfr_params_label(params)}')
            tfr = load_saved_tfr(block)
            if isinstance(tfr, (list, tuple)):
                tfr = tfr[0]
            expected_freqs = np.asarray(params['freqs'], dtype=float)
            if (not np.allclose(np.asarray(tfr.freqs, dtype=float),
                                expected_freqs, atol=1e-6)
                    or not np.isclose(float(tfr.info['sfreq']),
                                      float(params['tfr_sfreq']))):
                raise ValueError(
                    f'Saved TFR for {block} does not match the requested TFR '
                    'parameters; set use_saved_tfr=False to recompute.')
            tfr.info['description'] = block
            features, X = build_features(tfr, block, params,
                                         time_range=time_range,
                                         n_time_bins=n_time_bins,
                                         baseline=None, normalized=True)
        else:
            if progress is not None:
                progress(f'{block}: compute TFR {tfr_params_label(params)}')
            tfr = compute_block_tfr(block, params, cache_dir=cache_dir)
            baseline = static_baseline(block, params, cache_dir=cache_dir,
                                       tfr=tfr)
            if list(baseline['ch_names']) != list(tfr.ch_names):
                raise ValueError(
                    f"baseline channels of session {block[:2]} differ from {block}")
            features, X = build_features(tfr, block, params,
                                         time_range=time_range,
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

        targets = make_targets(
            load_kinematics(block, target_kind, fps=kinematics_fps), quantity)
        aligned, align_info = align_targets(features, block, targets)
        t_start, video_duration = get_video_recording(block)
        if progress is not None:
            progress(f'{block}: alignment {align_info}')

        times_abs = frame_times + t_start
        union_mask = np.zeros(len(features), dtype=bool)
        for condition in conditions:
            union_mask |= _condition_time_mask(block, times_abs, condition)
        grid = _analysis_grid_mask(frame_times, analysis_fps)
        idx = np.flatnonzero(union_mask & grid)
        per_block.append({
            'block': block,
            'X': X[idx].copy(),
            'frame_times': frame_times[idx].copy(),
            'finite_x': finite_x[idx].copy(),
            'not_bad': not_bad[idx].copy(),
            'aligned': aligned.iloc[idx].reset_index(drop=True),
            't_start': float(t_start),
            'video_duration': float(video_duration) if video_duration else None,
            'time_start': float(frame_times.min()),
            'ch_names': list(features.ch_names),
            'freqs': np.asarray(features.freqs, dtype=float).copy(),
            'feature_times': np.asarray(features.times, dtype=float).copy(),
        })
        del features, X, aligned
    return per_block


def _evaluate_merged_keypoint(per_block, keypoint: str, condition: str, *,
                              n_components: int, train_frac: float,
                              n_inner_folds: int, purge_s: float,
                              min_frames: int = 200,
                              return_weights: bool = False):
    """Evaluate one keypoint with all blocks in one group merged."""
    block_data = []
    for entry in per_block:
        block = entry['block']
        times = entry['frame_times']
        y = entry['aligned'][keypoint].to_numpy(dtype=float)
        if condition == 'All':
            coor_idx = select_coors(block, keypoint, times)
        elif condition in LOCO_LABELS:
            coor_idx = select_coors(block, keypoint, times,
                                    locomotion=condition)
        else:
            coor_idx = select_coors(block, keypoint, times,
                                    behavior=condition)
        coor_mask = np.zeros(len(times), dtype=bool)
        coor_mask[coor_idx] = True
        miss_drop = miss_outlier_mask(block, keypoint, times, y)
        sel = (entry['finite_x'] & entry['not_bad'] & coor_mask
               & np.isfinite(y) & ~miss_drop)
        if entry['video_duration'] and entry['video_duration'] > 0:
            split_time = float(train_frac) * float(entry['video_duration'])
        else:
            split_time = None
        block_data.append({'block': block, 'X': entry['X'], 'times': times,
                           'y': y, 'sel': sel, 'split_time': split_time,
                           'time_start': entry['time_start']})

    total_sel = sum(int(b['sel'].sum()) for b in block_data)
    if total_sel < min_frames:
        return ([], None) if return_weights else []

    train_pairs = []
    test_pairs = []
    for bi, b in enumerate(block_data):
        sel_idx = np.flatnonzero(b['sel'])
        if len(sel_idx) == 0:
            continue
        times = b['times']
        st = b['split_time']
        if st is None:
            t0, t1 = float(times[sel_idx[0]]), float(times[sel_idx[-1]])
            st = t0 + train_frac * (t1 - t0)
        b['split_time'] = st
        tr = sel_idx[times[sel_idx] < st]
        tr = tr[times[tr] <= st - purge_s]
        te = sel_idx[times[sel_idx] >= st]
        if len(tr):
            train_pairs.append((bi, tr))
        if len(te):
            test_pairs.append((bi, te))

    n_train = sum(len(idx) for _, idx in train_pairs)
    n_test = sum(len(idx) for _, idx in test_pairs)
    if n_train < 20 or n_test < 20:
        return ([], None) if return_weights else []

    def _gather(pairs):
        parts = [gather_features(block_data[bi]['X'], idx)
                 for bi, idx in pairs if len(idx)]
        return np.concatenate(parts, axis=0) if parts else None

    def _gather_y(pairs):
        parts = [block_data[bi]['y'][idx]
                 for bi, idx in pairs if len(idx)]
        return np.concatenate(parts) if parts else np.array([])

    train_entries = []
    offset = 0
    for bi, idx in train_pairs:
        train_entries.append((bi, idx, offset))
        offset += len(idx)
    inner_pred = np.full(n_train, np.nan)
    for k in range(n_inner_folds):
        val_pairs = []
        tr_pairs_k = []
        for bi, idx, _ in train_entries:
            b = block_data[bi]
            times = b['times'][idx]
            t_lo = float(b['time_start'])
            t_hi = float(b['split_time']) - purge_s
            if t_hi <= t_lo:
                continue
            edges = np.linspace(t_lo, t_hi, n_inner_folds + 1)
            v0, v1 = float(edges[k]), float(edges[k + 1])
            if k == n_inner_folds - 1:
                val_mask = (times >= v0) & (times <= v1)
            else:
                val_mask = (times >= v0) & (times < v1)
            val_local = idx[val_mask]
            tr_local = idx[(times < v0 - purge_s) | (times > v1 + purge_s)]
            if len(val_local):
                val_pairs.append((bi, val_local))
            if len(tr_local):
                tr_pairs_k.append((bi, tr_local))
        if not val_pairs or sum(len(idx) for _, idx in tr_pairs_k) < 20:
            continue
        X_tr = _gather(tr_pairs_k)
        y_tr = _gather_y(tr_pairs_k)
        X_va = _gather(val_pairs)
        if X_tr is None or X_va is None:
            continue
        pred = fit_pls_predict(X_tr, y_tr, X_va, n_components)
        del X_tr, X_va
        lookup = {bi: (idx, off) for bi, idx, off in train_entries}
        pos = 0
        for bi, val_idx in val_pairs:
            p = pred[pos:pos + len(val_idx)]
            pos += len(val_idx)
            idx, off = lookup[bi]
            loc = np.searchsorted(idx, val_idx)
            inner_pred[off + loc] = p

    y_train_all = _gather_y(train_pairs)
    m_inner = metrics(y_train_all, inner_pred)
    X_tr = _gather(train_pairs)
    X_te = _gather(test_pairs)
    y_tr = _gather_y(train_pairs)
    y_te = _gather_y(test_pairs)
    pls = _fit_pls_model(X_tr, y_tr, n_components)
    y_pred = pls.predict(np.asarray(X_te, dtype=np.float64)).ravel()
    del X_tr, X_te
    m_test = metrics(y_te, y_pred)
    row = {
        'n_train': int(n_train), 'n_test': int(n_test),
        'n_inner': int(np.isfinite(inner_pred).sum()),
        'state': condition,
        'r_inner': m_inner['r'], 'rmse_inner': m_inner['rmse'],
        'nrmse_inner': m_inner['nrmse'], 'r2_inner': m_inner['r2'],
        'r_test': m_test['r'], 'rmse_test': m_test['rmse'],
        'nrmse_test': m_test['nrmse'], 'r2_test': m_test['r2'],
        'bias_test': m_test['bias'], 'slope_test': m_test['slope'],
        'y_std_test': float(np.std(y_te)),
    }
    if not return_weights:
        return [row]
    feature_shape = block_data[0]['X'].shape[1:]
    coef = (np.asarray(pls.coef_).ravel()
            .reshape(feature_shape).astype(np.float32))
    intercept = float(np.ravel(pls.intercept_)[0])
    return [row], {'coef': coef, 'intercept': intercept}


def evaluate_config(block, params: dict, *,
                    time_range: tuple = TIME_RANGE,
                    n_time_bins: int = N_TIME_BINS,
                    conditions=SESSION_CONDITIONS,
                    n_components: int = N_COMP,
                    train_frac: float = TRAIN_FRAC,
                    n_inner_folds: int = 3,
                    purge_s: float | None = None, cache_dir=None,
                    target_kind: str = 'global',
                    quantity: str = 'vel_norm',
                    analysis_fps: float | None = 10.0, n_jobs: int = 6,
                    kinematics_fps: float | None = 10.0,
                    use_saved_tfr: bool = True,
                    save_weights: bool = False, weights_dir=None,
                    progress=None) -> pd.DataFrame:
    """Evaluate PLS for one or more blocks or sessions.

    ``block`` accepts a single block id, a session id (expanded to its
    ``selected == 1`` blocks), or an iterable of block/session ids. Blocks in
    the same session group are merged into one model per keypoint and state.
    Only ``Locomotor`` and ``Walking`` states are produced. Features are
    evaluated on a uniform 10 Hz analysis grid by default (``analysis_fps=10.0``;
    set ``None`` to keep every native video frame).

    By default the normalized TFR already saved in ``data/ecog/tfr/tfr_<block>.h5``
    is read and no TFR is recomputed; pass ``use_saved_tfr=False`` only for
    parameter sweeps that require recomputation.

    When ``save_weights`` is True, one ``.npz`` file per evaluation group and
    quantity is written to ``weights_dir`` with the final PLS coefficients,
    intercepts and full axis/config metadata.
    """
    if save_weights and weights_dir is None:
        raise ValueError('weights_dir is required when save_weights=True')
    if purge_s is None:
        purge_s = (abs(float(time_range[1]) - float(time_range[0]))
                   + _tfr_window_support(params) + 0.05)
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
    condition_list = list(conditions)
    units = _normalize_eval_units(block)
    for selected in units:
        representative = selected[0]
        if progress is not None:
            progress(f"{representative}: merged blocks {', '.join(selected)}")
        per_block = _build_compact_features(
            selected, params, time_range=time_range,
            n_time_bins=n_time_bins, conditions=condition_list,
            cache_dir=cache_dir, analysis_fps=analysis_fps,
            target_kind=target_kind, quantity=quantity,
            kinematics_fps=kinematics_fps,
            use_saved_tfr=use_saved_tfr, progress=progress)
        keypoints = (list(per_block[0]['aligned'].columns)
                     if per_block else [])
        if per_block:
            feature_shape = per_block[0]['X'].shape[1:]
            ch_names = list(per_block[0]['ch_names'])
            freqs = np.asarray(per_block[0]['freqs'], dtype=float)
            feature_times = np.asarray(
                per_block[0]['feature_times'], dtype=float)
            for entry in per_block[1:]:
                if entry['X'].shape[1:] != feature_shape:
                    raise ValueError(
                        f"feature shape differs across blocks of {representative}")
                if list(entry['ch_names']) != ch_names:
                    raise ValueError(
                        f"channel order differs across blocks of {representative}")
        else:
            feature_shape = None
            ch_names, freqs, feature_times = [], np.array([]), np.array([])

        keypoint_index = {keypoint: i for i, keypoint in enumerate(keypoints)}
        condition_index = {condition: i
                           for i, condition in enumerate(condition_list)}
        if save_weights:
            weights_arr = np.full(
                (len(keypoints), len(condition_list), *feature_shape),
                np.nan, dtype=np.float32)
            intercept_arr = np.full(
                (len(keypoints), len(condition_list)),
                np.nan, dtype=np.float64)

        for condition in condition_list:
            def run_keypoint(keypoint, condition=condition):
                if save_weights:
                    out, winfo = _evaluate_merged_keypoint(
                        per_block, keypoint, condition,
                        n_components=n_components, train_frac=train_frac,
                        n_inner_folds=n_inner_folds, purge_s=purge_s,
                        return_weights=True)
                else:
                    out = _evaluate_merged_keypoint(
                        per_block, keypoint, condition,
                        n_components=n_components, train_frac=train_frac,
                        n_inner_folds=n_inner_folds, purge_s=purge_s)
                    winfo = None
                base = {'block': representative,
                        'blocks': '+'.join(selected),
                        'monkey': representative[:1],
                        'keypoint': keypoint,
                        'condition': condition,
                        'reference_frame': target_kind,
                        'quantity': quantity}
                base.update(config_cols)
                for row in out:
                    row.update(base)
                return out, winfo, keypoint, condition

            if n_jobs is None or n_jobs <= 1:
                condition_results = [run_keypoint(keypoint)
                                     for keypoint in keypoints]
            else:
                with threadpool_limits(limits=1):
                    with ThreadPoolExecutor(max_workers=int(n_jobs)) as ex:
                        futures = [ex.submit(run_keypoint, keypoint)
                                   for keypoint in keypoints]
                        condition_results = [future.result()
                                             for future in futures]
            for out, winfo, keypoint, cond in condition_results:
                rows.extend(out)
                if save_weights and winfo is not None:
                    ki = keypoint_index[keypoint]
                    ci = condition_index[cond]
                    weights_arr[ki, ci] = winfo['coef']
                    intercept_arr[ki, ci] = winfo['intercept']

        if save_weights:
            def _clean(value):
                if isinstance(value, dict):
                    return {str(k): _clean(v) for k, v in value.items()}
                if isinstance(value, (list, tuple)):
                    return [_clean(v) for v in value]
                if isinstance(value, np.generic):
                    value = value.item()
                if isinstance(value, float) and not np.isfinite(value):
                    return None
                return value

            tfr_info = {k: (v.tolist() if hasattr(v, 'tolist') else v)
                        for k, v in params.items()}
            meta = _clean({
                'format_version': 1,
                'session': representative[:2],
                'block': representative,
                'blocks': selected,
                'monkey': representative[:1],
                'target_kind': target_kind,
                'quantity': quantity,
                'states': condition_list,
                'keypoints': keypoints,
                'ch_names': ch_names,
                'freqs': freqs.tolist(),
                'feature_times': feature_times.tolist(),
                'feature_shape': list(feature_shape) if feature_shape else [],
                'n_components': int(n_components),
                'train_frac': float(train_frac),
                'purge_s': float(purge_s),
                'n_inner_folds': int(n_inner_folds),
                'analysis_fps': (None if analysis_fps is None
                                 else float(analysis_fps)),
                'kinematics_fps': (None if kinematics_fps is None
                                   else float(kinematics_fps)),
                'time_range': [float(time_range[0]), float(time_range[1])],
                'n_time_bins': int(n_time_bins),
                'tfr_params': tfr_info,
                'tfr_source': 'saved' if use_saved_tfr else 'computed',
                'config_cols': config_cols,
                'weight_axes': ['keypoint', 'state', 'channel',
                                'frequency', 'time'],
                'weight_dtype': 'float32',
                'note': ('PLS coefficients fitted on all merged training '
                         'samples; intercept is stored separately; NaN marks '
                         'states or keypoints skipped by min_frames or '
                         'missing annotations.'),
            })
            hash_src = json.dumps(meta, sort_keys=True, ensure_ascii=False,
                                  default=str).encode('utf-8')
            config_hash = hashlib.sha1(hash_src).hexdigest()[:8]
            meta['config_hash'] = config_hash
            out_dir = Path(weights_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            fname = (out_dir
                     / f'weights_{representative}_{quantity}_{config_hash}.npz')
            np.savez(
                fname,
                weights=weights_arr,
                intercept=intercept_arr,
                keypoints=np.asarray(keypoints, dtype=str),
                states=np.asarray(condition_list, dtype=str),
                ch_names=np.asarray(ch_names, dtype=str),
                freqs=freqs,
                feature_times=feature_times,
                metadata=np.asarray(json.dumps(meta, ensure_ascii=False,
                                               default=str)))
            if progress is not None:
                progress(f'{representative}: saved weights {fname}')
            del weights_arr, intercept_arr
        del per_block
    return pd.DataFrame(rows)


def summarize_results(df: pd.DataFrame) -> pd.DataFrame:
    """Mean/std across keypoints for each configuration and state."""
    metric_cols = [c for c in (
        'r_inner', 'rmse_inner', 'nrmse_inner', 'r2_inner',
        'r_test', 'rmse_test', 'nrmse_test', 'r2_test',
        'bias_test', 'slope_test') if c in df.columns]
    exclude = {'keypoint', 'n_train', 'n_test', 'n_inner',
               'y_std_test', *metric_cols}
    group_cols = [c for c in df.columns if c not in exclude]
    agg = df.groupby(group_cols, dropna=False)[metric_cols].agg(
        ['mean', 'std'])
    return agg


def load_weights(path):
    """Load a PLS weight ``.npz`` file saved by :func:`evaluate_config`.

    Returns a dictionary with ``weights``, ``intercept``, axis arrays and the
    parsed ``metadata`` dictionary.
    """
    path = Path(path)
    with np.load(path, allow_pickle=False) as z:
        out = {k: z[k] for k in z.files if k != 'metadata'}
        out['metadata'] = json.loads(str(z['metadata']))
    return out


def stat_r(data, x: str | None = None, y: str = 'r_test',
           ctrl_group=None) -> pd.DataFrame:
    """Summarize r metrics across keypoints for a result DataFrame or CSV.

    Groups by monkey and ``x`` (default: first available grouping column among
    ``condition``, ``state``, ``blocks``, ``block``), and optionally runs
    paired t-tests against ``ctrl_group``.
    """
    df = pd.read_csv(data) if isinstance(data, (str, Path)) else data.copy()
    if 'monkey' in df.columns:
        from bmi_free.plot import monkey_label
        df['monkey'] = df['monkey'].map(monkey_label)
    if x is None:
        for candidate in ('condition', 'state', 'blocks', 'block'):
            if candidate in df.columns:
                x = candidate
                break
        if x is None:
            x = 'state'
    group_cols = [c for c in ('monkey', x) if c in df.columns]
    out = df.groupby(group_cols, dropna=False)[y].agg(['mean', 'std']).round(3)
    if ctrl_group is not None and x in df.columns:
        for monkey in df['monkey'].unique():
            sub = df[df['monkey'] == monkey]
            ctrl = sub[sub[x] == ctrl_group]
            if ctrl.empty:
                continue
            for group in sub[x].unique():
                if group == ctrl_group:
                    continue
                other = sub[sub[x] == group]
                if len(other) < 2 or len(ctrl) < 2:
                    continue
                t, p = ttest_rel(other[y].to_numpy(), ctrl[y].to_numpy())
                out.loc[(monkey, group), 't'] = round(float(t), 3)
                out.loc[(monkey, group), 'p'] = f'{p:.3e}'
    return out
