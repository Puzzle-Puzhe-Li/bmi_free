from pathlib import Path
import numpy as np
import pandas as pd
import datetime

from scipy.stats import zscore, ttest_rel, pearsonr

from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr
import numpy as np
from joblib import Parallel, delayed, dump, load as jl_load

from bmi_free.annot import ANNOT_KIND_ECOG, get_annots_path, get_video_recording
from bmi_free.io import (
    import_annots, import_blocks, import_data_info, import_keypoints, import_fps,
    path as data_path, get_bdf_start_time, import_ecog_prep, import_miss_annots
)
from bmi_free.features import (
    select_coors, select_features, select_features_and_coors,
    shuffle_X
)
from bmi_free.plot import palette, monkey_label
from bmi_free.utils import Tag, p2aster
import matplotlib.pyplot as plt, seaborn as sns
from datetime import timezone

import mne
import inflection

def simp_pls_python(
    X: np.ndarray,
    y: np.ndarray,
    ncomp: int = 50,
    train_frac: float = 0.7,
    scale_X: bool = True,   # keep True unless simp_pls.m is confirmed not to standardize
    scale_y: bool = False,
) -> tuple:
    """
    Pure-Python reproduction of simp_pls (no MATLAB required).

    Parameters
    ----------
    X : numpy.ndarray, shape (T, n_channels, ...)
        Input feature matrix.
    y : numpy.ndarray, shape (T, 1) or (T,)
        Target variable.
    ncomp : int
        Number of PLS components, default 50.
    train_frac : float
        Training-set fraction (the leading portion), default 0.7.
    scale_X : bool
        Whether to z-score standardize X (using training-set statistics),
        default True.
    scale_y : bool
        Whether to z-score standardize y, default False.

    Returns
    -------
    b : numpy.ndarray
        Regression coefficients, with the same shape as X[0].
    r : float
        Test-set Pearson correlation coefficient.
    """
    orig_shape = X.shape[1:]
    T_total = X.shape[0]
    X_2d = X.reshape(T_total, -1).astype('float64')
    y    = y.reshape(-1, 1).astype('float64')
    
    # Train/test split (temporal order)
    n_train = int(T_total * train_frac)
    X_tr, X_te = X_2d[:n_train], X_2d[n_train:]
    y_tr, y_te = y[:n_train],    y[n_train:]
    
    # Optional: standardize X
    sx = None
    if scale_X:
        sx = StandardScaler()
        X_tr = sx.fit_transform(X_tr)
        X_te = sx.transform(X_te)
    
    # Optional: standardize y
    sy = None
    if scale_y:
        sy = StandardScaler()
        y_tr = sy.fit_transform(y_tr)
    
    # PLS fit
    pls = PLSRegression(n_components=ncomp, scale=False, max_iter=500)
    pls.fit(X_tr, y_tr)
    
    # Predict
    y_pred = pls.predict(X_te)
    if scale_y:
        y_pred = sy.inverse_transform(y_pred)
    
    r, _ = pearsonr(y_te.flatten(), y_pred.flatten())
    b = pls.coef_.flatten().reshape(orig_shape)
    
    return b, float(r)    

def zscore_feature(X):
    """
    Z-score standardize the feature matrix along the time axis.

    For each (channel, freq) combination, z-score all (frame, time) samples,
    ignoring NaN.

    Parameters
    ----------
    X : numpy.ndarray, shape (n_frame, n_channel, n_time, n_freq)
        Input feature matrix.

    Returns
    -------
    numpy.ndarray
        Standardized feature matrix, with the same shape as the input.
    """
    # Assume X_freq_time shape: (frame, channel, time, freq)
    n_frame, n_channel, n_time, n_freq = X.shape

    # Reshape to (channel, freq, frame * time), concatenating all time points per channel/frequency
    X = X.transpose(1, 3, 0, 2).reshape(n_channel, n_freq, -1)

    # zscore along the time axis, ignoring NaN
    X = zscore(X, axis=-1, nan_policy='omit')

    # Restore the original shape (frame, channel, time, frequency)
    X = X.reshape(n_channel, n_freq, n_frame, n_time).transpose(2, 0, 3, 1)
    return X

def build_full_time_axis(
    n_frames_total: int,
    alive_indices: np.ndarray,
    n_train: int,
    y_train_pred: np.ndarray,
    y_test_pred: np.ndarray,
    y_valid: np.ndarray,
    y_all: np.ndarray,
) -> dict:
    """
    Build y_pred and valid_mask over the full time axis.

    Parameters
    ----------
    n_frames_total : int
        Total number of original frames (before selection).
    alive_indices : numpy.ndarray
        Frame indices kept after selection (in original frame coordinates).
    n_train : int
        Number of training frames (in alive_indices coordinates).
    y_train_pred : numpy.ndarray, shape (n_train,)
        Training-set predictions.
    y_test_pred : numpy.ndarray, shape (len(alive_indices) - n_train,)
        Test-set predictions.
    y_valid : numpy.ndarray, shape (len(alive_indices),)
        True values of all alive frames (training + test, in alive_indices
        order).
    y_all : numpy.ndarray, shape (n_frames_total,)
        All original values.

    Returns
    -------
    dict
        Contains the following keys:
        - 'y_pred_full' : numpy.ndarray, shape (n_frames_total,)
          Alive frames hold predictions; missing frames are NaN.
        - 'valid_mask' : numpy.ndarray, shape (n_frames_total,), dtype bool
          True indicates the frame is alive.
    """
    # y_true_full = np.full(n_frames_total, np.nan, dtype=np.float64)
    y_pred_full = np.full(n_frames_total, np.nan, dtype=np.float64)
    
    # Concatenate train/test predictions (in alive_indices order)
    y_pred_all = np.concatenate([y_train_pred.flatten(), y_test_pred.flatten()])
    
    # y_true_full[alive_indices] = y_valid.flatten()
    y_pred_full[alive_indices] = y_pred_all
    
    valid_mask = np.zeros(n_frames_total, dtype=bool)
    valid_mask[alive_indices] = True
    
    return {
        # 'y_true_full': y_true_full,
        'y_true_full': y_all,
        'y_pred_full': y_pred_full,
        'valid_mask': valid_mask,
    }


def sliding_r_with_valid_mask(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    valid_mask: np.ndarray,
    window: int,
    step: int,
) -> np.ndarray:
    """
    Compute Pearson r only when every frame in the window is valid,
    otherwise output NaN.

    Parameters
    ----------
    y_true : numpy.ndarray, shape (n_frames,)
        True values over the full time axis.
    y_pred : numpy.ndarray, shape (n_frames,)
        Predictions over the full time axis.
    valid_mask : numpy.ndarray, shape (n_frames,)
        True indicates the frame is valid.
    window : int
        Sliding-window size (number of frames).
    step : int
        Sliding step (number of frames). Note: the current implementation
        does not use this parameter; the step is fixed to 1.

    Returns
    -------
    numpy.ndarray, shape (n_frames,)
        Sliding-window r at each time point; invalid windows are filled
        with NaN.
    """
    n = len(y_true)
    
    # Return all NaN if the window is larger than the total length
    if window > n:
        return np.full(n, np.nan)
    
    # starts = np.arange(0, n - window + 1, step)
    starts = np.arange(0, n - window + 1)
    centers = starts + window // 2
    r_values = np.full(len(starts), np.nan)
    
    for i, start in enumerate(starts):
        idx = slice(start, start + window)
        
        # Check that all frames in the window are valid and contain no NaN
        if valid_mask[idx].all() and not np.isnan(y_true[idx]).any() and not np.isnan(y_pred[idx]).any():
            r_values[i] = pearsonr(y_true[idx], y_pred[idx])[0]
    
    # Interpolate back to each time point, padding edges with NaN
    if len(starts) == 1:
        return np.full(n, r_values[0])
    
    r_ts = np.full(n, np.nan)
    r_ts[centers] = r_values
    
    return r_ts


def get_annotations_for_edf(
    valid_mask: np.ndarray,
    n_train: int,
    sample_start: float,
    sfreq: float,
    raw_annotations: mne.Annotations = None,
    alive_indices: np.ndarray = None,
) -> mne.Annotations:
    """
    Generate the MNE Annotations object required to export EDF.

    Includes the train/test-split annotation, missing-frame annotations, and
    the BAD annotations inherited from the raw ECoG.

    Parameters
    ----------
    valid_mask : numpy.ndarray, shape (n_frames_total,)
        True indicates the frame is valid (alive), False indicates missing.
    n_train : int
        Number of training frames (in alive_indices coordinates).
    sample_start : float
        Onset of the video-recording window on the raw BDF timeline (s); frame
        times are shifted by it.
    sfreq : float
        Frame rate (Hz).
    raw_annotations : mne.Annotations, optional
        Annotations of the raw ECoG, used to inherit BAD segments.
    alive_indices : numpy.ndarray, optional
        Original indices of alive frames, used to convert frame indices to
        time.

    Returns
    -------
    mne.Annotations
        An Annotations object containing all annotations.
    """
    onset_list = []
    duration_list = []
    description_list = []
    
    # 1. Inherit the original BAD annotations
    if raw_annotations is not None:
        for onset, duration, desc in zip(
            raw_annotations.onset,
            raw_annotations.duration,
            raw_annotations.description
        ):
            if desc.lower().startswith('bad'):
                # bad segments are already on the raw BDF timeline
                onset_list.append(onset)
                duration_list.append(duration)
                description_list.append(desc)
    
    # 2. Mark the train/test split point
    if alive_indices is not None and n_train < len(alive_indices):
        split_frame_idx = alive_indices[n_train]  # original index of the first test frame
        split_time = split_frame_idx / sfreq + sample_start   # frame index -> raw BDF timeline
        onset_list.append(split_time)
        duration_list.append(0.0)
        description_list.append('TRAIN_TEST_SPLIT')
    
    # 3. Mark contiguous segments missing from selection (contiguous False runs in valid_mask)
    if alive_indices is not None:
        # Convert alive_indices to a set for fast lookup
        alive_set = set(alive_indices)
        n_total = len(valid_mask)
        
        # Find all contiguous intervals of missing frames
        in_gap = False
        gap_start = 0
        
        for i in range(n_total + 1):  # +1 to handle a trailing gap
            if i < n_total and i not in alive_set:
                if not in_gap:
                    in_gap = True
                    gap_start = i
            else:
                if in_gap:
                    # End a gap
                    gap_end = i  # half-open interval [gap_start, gap_end)
                    onset_time = gap_start / sfreq + sample_start
                    duration = (gap_end - gap_start) / sfreq
                    if duration > 0:
                        onset_list.append(onset_time)
                        duration_list.append(duration)
                        description_list.append('BAD_SELECTION')
                    in_gap = False
    
    # 4. Add a placeholder annotation if none exist (mne requires non-empty)
    if len(onset_list) == 0:
        onset_list.append(0.0)
        duration_list.append(0.0)
        description_list.append('NO_ANNOTATIONS')
    
    return mne.Annotations(
        onset=np.array(onset_list),
        duration=np.array(duration_list),
        description=np.array(description_list),
        orig_time=0.0,  # onsets are on the raw BDF timeline
    )


def export_pred(
    edf_data: dict,
    path_edf: Path,
    sfreq: float,
    n_frames_total: int,
    start_time: datetime.datetime = None,
    annots: mne.Annotations = None,
    window_s: float = 10.0,
    overlap: float = 0.2,
    keypoint_order: list = None,
) -> None:
    """
    Export the full-time-axis prediction results as EDF.

    Parameters
    ----------
    edf_data : dict
        Each keypoint contains keys such as y_pred_full, valid_mask, generated
        by build_full_time_axis and sliding_r_with_valid_mask.
    path_edf : Path
        Output file path.
    sfreq : float
        Sampling rate (Hz).
    n_frames_total : int
        Total number of frames.
    start_time : datetime.datetime, optional
        Real start time of the EDF.
    annots : mne.Annotations, optional
        Pre-generated annotations object (produced by get_annotations_for_edf).
    window_s : float
        Sliding-window length (seconds), default 10.0.
    overlap : float
        Window overlap ratio [0, 1), default 0.2.
    keypoint_order : list, optional
        Export order of the keypoints.
    """
    window = int(window_s * sfreq)
    step = max(1, int(window * (1 - overlap)))
    keypoints = edf_data.keys()
    
    ch_names, ch_types, data_rows = [], [], []
    
    for keypoint in keypoints:
        d = edf_data[keypoint]
        y_true = d['y_true_full']
        y_pred = d['y_pred_full']
        r_ts = d['r_ts']
        valid_mask = d['valid_mask']
        
        # Convert NaN to an EDF-safe value (0 represents NaN)
        y_true_export = np.nan_to_num(y_true, nan=0)
        y_pred_export = np.nan_to_num(y_pred, nan=0)
        r_export = np.nan_to_num(r_ts, nan=0)

        ch_names.extend([f'{keypoint}', f'{keypoint}_pred', f'{keypoint}_r'])
        ch_types.extend(['misc', 'misc', 'misc'])
        data_rows.extend([y_true_export*1.5, y_pred_export*1.5 + 150, r_export * 150])
    
    # Add train/test marker channels

    
    data_array = np.array(data_rows, dtype=np.float64)
    
    # Create info
    info = mne.create_info(
        ch_names=ch_names,
        sfreq=sfreq,
        ch_types=ch_types,
        verbose='CRITICAL'
    )
    
    if start_time is not None:
        if start_time.tzinfo is None:
            start_time = start_time.replace(tzinfo=timezone.utc)
        info.set_meas_date(start_time)
    
    raw = mne.io.RawArray(data_array, info, verbose='CRITICAL')
    raw.set_annotations(annots, verbose='CRITICAL')
    
    # Export
    raw.export(path_edf, overwrite=True, verbose='CRITICAL')
    print(f'✅ Exported to {path_edf}')


def pls_keypoint(
    features,
    df,
    keypoint,
    path_out,
    tag="",
    ncomp=10,
    train_frac=0.7,
    scale_X=False,
    scale_y=False,
    save_items=['r_test'],
    feature_selection=None,
    if_export=False,
    shuffle_dims=None,
    locomotion=None
):
    """
    Core workflow of single-keypoint PLS regression.

    Parameters
    ----------
    features : mne.time_frequency.EpochsTFRArray
        Full feature matrix.
    df : pandas.DataFrame
        Velocity data of all keypoints.
    keypoint : str
        Name of the keypoint to train.
    path_out : Path
        Output directory for model/weight files.
    tag : str
        Filename tag suffix.
    ncomp : int
        Number of PLS components.
    train_frac : float
        Training-set fraction.
    scale_X : bool
        Whether to z-score standardize X.
    scale_y : bool
        Whether to z-score standardize y.
    save_items : list of str
        Items to save into the model file.
    feature_selection : numpy.ndarray, optional
        Indices of valid feature frames.
    if_export : bool
        Whether to export predictions.
    shuffle_dims : tuple, optional
        Feature dimensions to shuffle.
    locomotion : str, optional
        Locomotion selection criterion.

    Returns
    -------
    dict
        Result dictionary containing keys such as keypoint, r_train, r_test,
        r_all, y_train_pred, y_test_pred, y_train, y_test, pls, sy, loaded,
        alive_indices, n_train, t_test.
    """

    block = features.info['description']
    fname_model = path_out / f'model_{block}_{keypoint}{tag}.joblib'
    fname_weights = path_out / f'weights_{block}_{keypoint}{tag}.h5'    

    if fname_model.exists():
        if if_export:   # only need to return results when exporting
            saved = jl_load(fname_model)
            pls = saved.get('pls')
            sy = saved.get('sy', None)

            if pls is not None:
                y_pred_train = pls.predict(X_tr)
                y_pred_test = pls.predict(X_te)
                if sy is not None:
                    y_pred_train = sy.inverse_transform(y_pred_train)
                    y_pred_test = sy.inverse_transform(y_pred_test)

                r_train, _ = pearsonr(y_train.flatten(), y_pred_train.flatten())
                r_test, _ = pearsonr(y_test.flatten(), y_pred_test.flatten())
                r_all, _ = pearsonr(
                    np.concatenate([y_train, y_test]),
                    np.concatenate([y_pred_train.flatten(), y_pred_test.flatten()]),
                )

                return {
                    'keypoint': keypoint,
                    'r_train': float(r_train),
                    'r_test': float(r_test),
                    'r_all': float(r_all),
                    'y_train_pred': y_pred_train.flatten(),
                    'y_test_pred': y_pred_test.flatten(),
                    'y_train': y_train,
                    'y_test': y_test,
                    'pls': pls,
                    'sy': sy,
                    'loaded': True,
                    'alive_indices': features_keypoint.selection,
                    'n_train': n_train,
                    't_test': t_test
                }
        else: pass

    else:

        frame_times = features.metadata['frame_times']
        coor_selection = select_coors(block, keypoint, frame_times, locomotion=locomotion)
        features_keypoint, df_vel_keypoint = select_features_and_coors(
            features,
            df,
            feature_selection=feature_selection,
            coor_selection=coor_selection
        )
        X = features_keypoint.get_data(picks='all')
        T = X.shape[0]
        orig_shape = X.shape[1:]

        if shuffle_dims is not None:
            X = shuffle_X(X, shuffle_dims=shuffle_dims, seed=98, 
                          save_as=path_out / f'shuffle_{block}_{keypoint}{tag}.pkl' )

        X = X.reshape(T, -1)

        n_train = int(T * train_frac)
        X_tr = X[:n_train]
        X_te = X[n_train:]

        if scale_X:
            sx = StandardScaler()
            X_tr = sx.fit_transform(X_tr)
            X_te = sx.transform(X_te)

        y = df_vel_keypoint[keypoint].values.astype('float64')
        y_train = y[:n_train]
        y_test = y[n_train:]
        t_test = df_vel_keypoint.index[n_train]

        y_tr = y_train.reshape(-1, 1)
        sy = None
        if scale_y:
            sy = StandardScaler()
            y_tr = sy.fit_transform(y_tr)

        pls = PLSRegression(n_components=ncomp, scale=False, max_iter=500)
        pls.fit(X_tr, y_tr)

        y_pred_train = pls.predict(X_tr)
        y_pred_test = pls.predict(X_te)

        if sy is not None:
            y_pred_train = sy.inverse_transform(y_pred_train)
            y_pred_test = sy.inverse_transform(y_pred_test)

        r_train, _ = pearsonr(y_train.flatten(), y_pred_train.flatten())
        r_test, _ = pearsonr(y_test.flatten(), y_pred_test.flatten())
        r_all, _ = pearsonr(
            np.concatenate([y_train, y_test]),
            np.concatenate([y_pred_train.flatten(), y_pred_test.flatten()]),
        )

        if 'weights' in save_items:
            save_items.remove('weights')
            W = pls.coef_.flatten().reshape(orig_shape).astype('float64')
            if W.ndim == 2:
                W = W[:, :, np.newaxis]
                w_times = np.array([0.0])
            else:
                w_times = features_keypoint.times

            weights = mne.time_frequency.RawTFRArray(
                info=features_keypoint.info,
                data=W,
                times=w_times,
                freqs=features_keypoint.freqs,
                method='PLS_weight',
            )
            weights.save(fname_weights, overwrite=True)

        model_payload = {item: eval(item) for item in save_items}
        model_payload.update({'r_test': float(r_test)})

        if if_export:
            model_payload.update({
                'pls': pls,
                'sy': sy,
                'r_train': float(r_train),
                'r_all': float(r_all),
            })
        dump(model_payload, fname_model)

        return {
            'keypoint': keypoint,
            'r_train': float(r_train),
            'r_test': float(r_test),
            'r_all': float(r_all),
            'y_train_pred': y_pred_train.flatten(),
            'y_test_pred': y_pred_test.flatten(),
            'y_train': y_train,
            'y_test': y_test,
            'pls': pls,
            'sy': sy,
            'loaded': False,
            'alive_indices': features_keypoint.selection,
            'n_train': n_train,
            't_test': t_test
        }


def pls_keypoints(
    features,
    df,
    path_out,
    tag="",
    n_jobs=3,
    verbose=0,
    ncomp=10,
    train_frac=0.7,
    scale_X=False,
    scale_y=False,
    shuffle_dims=None,
    locomotion=None,
    if_export=False,
    if_log_r=False,
    save_items=['r_test'],
    vel_thr=None,
    window_s=2.0,
    overlap=0.2,
):
    """
    Run PLS regression for all keypoints, optionally exporting the prediction
    results as EDF.

    Parameters
    ----------
    features : mne.time_frequency.EpochsTFRArray
        Feature data matrix.
    df : pandas.DataFrame
        Velocity data, with keypoints as columns.
    path_out : Path
        Output directory.
    tag : str
        Filename tag suffix.
    n_jobs : int
        Number of parallel jobs; 0 means serial.
    verbose : int
        Parallel verbosity.
    ncomp : int
        Number of PLS components.
    train_frac : float
        Training-set fraction.
    scale_X : bool
        Whether to z-score standardize X.
    scale_y : bool
        Whether to z-score standardize y.
    shuffle_dims : tuple, optional
        Feature dimensions to shuffle.
    locomotion : str, optional
        Locomotion selection criterion.
    if_export : bool
        Whether to export the prediction results as EDF.
    if_log_r : bool
        Whether to print the r value of each keypoint.
    save_items : list of str
        Items to save into the model file.
    vel_thr : float, optional
        Velocity threshold (unused).
    window_s : float
        Sliding-window length (seconds), default 2.0.
    overlap : float
        Window overlap ratio [0, 1), default 0.2.

    Returns
    -------
    list of dict
        PLS result dictionary for each keypoint.
    """

    block = features.info['description']
    sfreq = features.info['sfreq']
    keypoints = df.columns.tolist()

    n_frames_total = len(features)

    feature_selection = select_features(features)


    if n_jobs > 0:
        results = Parallel(n_jobs=n_jobs, verbose=verbose)(
            delayed(pls_keypoint)(
                features=features,
                df=df,
                keypoint=keypoint,
                path_out=path_out,
                tag=tag,
                ncomp=ncomp,
                train_frac=train_frac,
                scale_X=scale_X,
                scale_y=scale_y,
                save_items=save_items,
                feature_selection=feature_selection,
                if_export=if_export,
                shuffle_dims=shuffle_dims,
                locomotion=locomotion
            ) for keypoint in keypoints
        )
    else:
        results = [
            pls_keypoint(
                features=features,
                df=df,
                keypoint=keypoint,
                path_out=path_out,
                tag=tag,
                ncomp=ncomp,
                train_frac=train_frac,
                scale_X=scale_X,
                scale_y=scale_y,
                save_items=save_items,
                feature_selection=feature_selection,
                if_export=if_export,
                shuffle_dims=shuffle_dims,
                locomotion=locomotion
            ) for keypoint in keypoints
        ]

    # Export EDF
    if if_export:
        fname_edf = path_out / f'pred_{block}{tag}.edf'
        if not fname_edf.exists():
            # Aggregate results and build edf_data
            all_edf_data = {}
            all_y_train = []
            all_y_train_pred = []
            all_y_test = []
            all_y_test_pred = []
            all_t_test = []
            
            for res in results:
                keypoint = res['keypoint']
                
                if if_log_r:
                    print(f'  {keypoint}: train_r={res["r_train"]:.4f}, test_r={res["r_test"]:.4f}, all_r={res["r_all"]:.4f}')
                
                # Build the full time axis
                y_valid = np.concatenate([res['y_train'], res['y_test']])
                y_pred_all = np.concatenate([res['y_train_pred'], res['y_test_pred']])
                
                full_data = build_full_time_axis(
                    n_frames_total=n_frames_total,
                    alive_indices=res['alive_indices'],
                    n_train=res['n_train'],
                    y_train_pred=res['y_train_pred'],
                    y_test_pred=res['y_test_pred'],
                    y_valid=y_valid,
                    y_all=df[keypoint].values
                )
                
                # Compute sliding-window r
                window = int(window_s * sfreq)
                step = max(1, int(window * (1 - overlap)))
                r_ts = sliding_r_with_valid_mask(
                    y_true=full_data['y_true_full'],
                    y_pred=full_data['y_pred_full'],
                    valid_mask=full_data['valid_mask'],
                    window=window,
                    step=step,
                )
                
                full_data['r_ts'] = r_ts
                all_edf_data[keypoint] = full_data
                
                # Collect y for statistics
                all_y_train.append(res['y_train'])
                all_y_train_pred.append(res['y_train_pred'])
                all_y_test.append(res['y_test'])
                all_y_test_pred.append(res['y_test_pred'])
                all_t_test.append(res['t_test'])
    
            try:
                fname_bdf = data_path['ecog'] / 'prep' / f'ecog_{block}_prep.bdf'
                start_time = get_bdf_start_time(fname_bdf)
                start_time = start_time.replace(tzinfo=datetime.timezone.utc)
            except Exception as e:
                print(f'cannot obtain the true start time: {e}')
                start_time = None
            # frame times are counted from the video-recording onset
            sample_start, _ = get_video_recording(block)

            # Bad ECoG segments of the block, already on the raw BDF timeline
            df_bad = import_annots(get_annots_path(block, ANNOT_KIND_ECOG),
                                   type='ecog', subset=['bad*'])
            raw_annotations = mne.Annotations(
                onset=df_bad['onset'].to_numpy(dtype=float),
                duration=df_bad['duration'].to_numpy(dtype=float),
                description=df_bad['description'].to_numpy(dtype=str),
                orig_time=start_time,
            )
            miss_annots = import_miss_annots(block=block, orig_time=start_time)

            if 'Wrist(L)' not in keypoints:
                jsl_map = {
                    'Nose':['Neck'],
                    'Head':['Neck', 'Back'],
                    'Neck':['Neck', 'Back'],
                    'Shoulder(L)':['Back', 'Shoulder(L)', 'Elbow(L)'],
                    'Shoulder(R)':['Back', 'Shoulder(R)', 'Elbow(R)'],
                    'Elbow(L)':['Shoulder(L)', 'Elbow(L)'],
                    'Elbow(R)':['Shoulder(R)', 'Elbow(R)'],
                    'Wrist(L)':['Shoulder(L)', 'Elbow(L)'],
                    'Wrist(R)':['Shoulder(R)', 'Elbow(R)'],
                    'Back':['Neck', 'Back', 'Shoulder(L)', 'Shoulder(R)'],
                    'Sacrum':['Back', 'Sacrum', 'Hip(L)', 'Hip(R)'],
                    'Hip(L)':['Sacrum', 'Hip(L)', 'Knee(L)'],
                    'Hip(R)':['Sacrum', 'Hip(R)', 'Knee(R)'],
                    'Knee(L)':['Hip(L)', 'Knee(L)'],
                    'Knee(R)':['Hip(R)', 'Knee(R)'],
                    'Ankle(L)':['Hip(L)','Knee(L)'],
                    'Ankle(R)':['Hip(R)','Knee(R)'],
                }
                miss_annots = mne.Annotations(
                    onset=miss_annots.onset,
                    duration=miss_annots.duration,
                    description=miss_annots.description, 
                    ch_names=[jsl_map[j[0]] for j in miss_annots.ch_names],
                    orig_time=start_time)          
            
            test_annots = mne.Annotations(
                onset=np.array(all_t_test),
                duration=0,
                description='test_set',
                ch_names=[[j] for j in keypoints],
                orig_time=start_time,
            )
            
            annots = raw_annotations + miss_annots + test_annots
            
            export_pred(
                edf_data=all_edf_data,
                path_edf=fname_edf,
                sfreq=sfreq,
                n_frames_total=n_frames_total,
                start_time=start_time,
                annots=annots,
                window_s=window_s,
                overlap=overlap,
                keypoint_order=keypoints,
            )
    

def load_weights(path_out, tag="", keypoints=None, absolute=False, baseline=(None, None), mode='zscore', block=None):
    """
    Load PLS weights (TFR format), with optional baseline correction.

    Parameters
    ----------
    path_out : Path
        Directory containing the weight files.
    tag : str
        Filename tag suffix.
    keypoints : list of str, optional
        List of keypoints to load; None means all.
    absolute : bool
        If True, take the absolute value of the weights.
    baseline : tuple of (float or None, float or None)
        Baseline-correction time window; no correction by default.
    mode : str
        Baseline-correction mode, default 'zscore'.
    block : str, optional
        If provided, load only that block and return a single TFR; otherwise
        return a dictionary over all blocks.

    Returns
    -------
    mne.time_frequency.EpochsTFRArray or dict
        If block is not None, return a single TFR; otherwise return a
        {block: TFR} dictionary.
    """

    if keypoints is None:
        keypoints = import_keypoints()
        
    weights_dict = {}
    blocks_loaded = [block] if block is not None else import_blocks()
    for block in blocks_loaded:        
        W = []
        keypoints_include = []
        for keypoint in keypoints:
            fname = path_out / f'weights_{block}_{keypoint}{tag}.h5'
            if fname.exists():
                keypoints_include.append(keypoint)
                weights = mne.time_frequency.read_tfrs(fname)
                W.append(weights.get_data())
               

        W = np.stack(W) 
        
        if absolute:
            W = np.abs(W)                     
        
        weights = mne.time_frequency.EpochsTFRArray(
            info=weights.info,
            data=W,                     # (n_epochs, n_channels, n_freqs, n_times)
            times=weights.times,
            freqs=weights.freqs,
            metadata=pd.DataFrame({'keypoint': keypoints_include}),
        )  
        
        if baseline is not None:
            weights.apply_baseline(baseline, mode=mode)
        
        weights_dict[block] = weights

    if block is not None:
        return weights_dict[block]
    return weights_dict

def load_r(path_out, keypoints=None, sort_index=True):
    """
    Load the PLS test-set r values for all blocks and keypoints.

    Parameters
    ----------
    path_out : Path
        Directory containing the model files.
    keypoints : list of str, optional
        List of keypoints to load; None means all.
    sort_index : bool
        If True, sort the index by (monkey, keypoint).

    Returns
    -------
    pandas.DataFrame
        Table of r values, containing monkey, keypoint, r columns and tag info.
    """
    from joblib import load as jl_load
    import re

    if keypoints is None:
        keypoints = import_keypoints()

    records = []

    for block in import_blocks():
        monkey = block[:1]
        for keypoint in keypoints:
            for fname_model in sorted(path_out.glob(f'model_{block}_{keypoint}*.joblib')):
                tag = Tag.from_str(fname_model.stem.replace(f'model_{block}_{keypoint}', ''))
                records.append({
                    'monkey': monkey, 'keypoint': keypoint, 
                    'r': jl_load(fname_model)['r_test']
                    } | tag)        


    df_r = pd.DataFrame(records)
    df_r['keypoint'] = pd.Categorical(df_r['keypoint'], categories=[j for j in keypoints if j in df_r['keypoint'].unique()])
    
    if sort_index:
        df_r = df_r.set_index(['monkey', 'keypoint'])
        df_r = df_r.sort_index()

    return df_r

def _infer_x(data):
    """
    Automatically infer the x-axis variable name.

    If data has no columns other than r, monkey, keypoint, return 'keypoint'; if
    there is exactly one such column, return its name; otherwise return the
    first column.

    Parameters
    ----------
    data : pandas.DataFrame
        Table of r values.

    Returns
    -------
    str
        Inferred x-axis variable name.
    """
    keys = [i for i in data.columns if i not in ['r', 'monkey', 'keypoint']]
    if len(keys) == 0:
        return 'keypoint'
    elif len(keys) == 1:
        return keys[0]
    else:
        return keys[0]
    
def plot_r(data, plot_fun=sns.barplot, rot_x=False, ax=None, ylim=(0, .8),
           legend=True, legend_title='Monkey', **kwargs):
    """
    Plot PLS r values as a bar plot or other statistical plot.

    The monkey colors are fixed by ``palette['monkey']`` and the legend shows
    the display labels from ``monkey_label`` (e.g. ``'Mk. A'``).

    Parameters
    ----------
    data : str, Path, or pandas.DataFrame
        If a path, load with load_r; otherwise use directly.
    plot_fun : callable
        Plotting function, default sns.barplot.
    rot_x : bool
        If True, rotate the x-axis tick labels.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; if None, use the current axes and size the figure.
    ylim : tuple of float, optional
        Y-axis limits, default (0, 0.8).
    legend : bool
        If True, draw the monkey legend.
    legend_title : str
        Title of the legend.
    **kwargs
        Extra arguments forwarded to plot_fun. Supports the special
        arguments:
        - x : str, x-axis variable name (auto-inferred by default)
        - y : str, y-axis variable name (default 'r')
    """

    df_r = load_r(data) if isinstance(data, (str, Path)) else data

    if 'keypoint' in df_r.index.names:
        df_r = df_r.reset_index(['keypoint']).reset_index()
    df_r = df_r.copy()
    if 'monkey' in df_r.columns:
        df_r['monkey'] = df_r['monkey'].map(monkey_label)
    x = kwargs.pop('x', _infer_x(df_r))
    y = kwargs.pop('y', 'r')
    n_x = df_r[x].unique().size if x is not None else 1
    monkey_palette = {monkey_label(k): v for k, v in palette['monkey'].items()}
    palette_arg = kwargs.pop('palette', monkey_palette)

    standalone = ax is None
    if standalone:
        ax = plt.gca()
    else:
        plt.sca(ax)
    plot_fun(
        data=df_r,
        x=x,
        y=y,
        hue='monkey',
        palette=palette_arg,
        legend=legend,
        ax=ax,
        **kwargs
    )
    if legend:
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(handles, labels, title=legend_title, ncol=2)

    ax.set_yticks(np.arange(0, 1, 0.05), minor=True)
    ax.set_ylim(*ylim)
    
    if standalone and plt.gcf().axes.index(ax) == 0:
        plt.gcf().set_size_inches(n_x * 0.5, 3)
    if x == 'keypoint' or rot_x:
        ax.tick_params(axis='x', labelrotation=30)
        plt.setp(ax.get_xticklabels(), ha='right')


def stat_r(data, ctrl_group=None):
    """
    Compute per-group r-value statistics (mean, std), with optional paired
    t-tests.

    Parameters
    ----------
    data : str, Path, or pandas.DataFrame
        r-value data.
    ctrl_group : str, optional
        Name of the control group. If provided, run a paired t-test between
        each non-control group and ctrl_group.

    Returns
    -------
    pandas.DataFrame
        Statistics table, containing mean, std and optional t, p columns,
        split by monkey.
    """

    df_r = load_r(data) if isinstance(data, (str, Path)) else data

    x = _infer_x(df_r)
    
    df_r.reset_index('keypoint', inplace=True)
    df_r.set_index(x, append=True, inplace=True)
    df_r_stat = df_r.groupby(['monkey', x])['r'].agg(['mean', 'std']).round(3)
    groups = df_r.index.get_level_values(x).unique().to_list()

    if ctrl_group is not None:

        for block in import_blocks():
            monkey = block[:1]

            # Compute paired t-tests of Low and High vs the All group
            for group in groups:
                if group == ctrl_group:
                    continue

                t, p = ttest_rel(
                    df_r.loc[(monkey, group), 'r'],
                    df_r.loc[(monkey, ctrl_group), 'r'],
                )

                df_r_stat.loc[(monkey, group), 't'] = t.round(3)
                df_r_stat.loc[(monkey, group), 'p'] = f'{p:.3e}({p2aster(p)})'
    
    df_r_stat.columns = pd.CategoricalIndex(df_r_stat.columns, categories=df_r_stat.columns)
    df_r_stat = df_r_stat.unstack(level=0).swaplevel(axis=1).sort_index(axis=1)
    return df_r_stat