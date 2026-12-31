"""
features.py
-----------
Time-frequency representation (TFR) utilities, feature slicing, session TFR
extraction/normalization and PLS evaluation helpers.

Public functions
----------------
compute_tfr(raw, freqs, method, **kwargs)  →  mne.time_frequency.RawTFRArray
slice_features(tfr, annots, ...)           →  Features
extract_session_tfr(block, params)         →  saves normalized block TFRs
evaluate_config(blocks, params, ...)       →  PLS evaluation table
"""

from __future__ import annotations

import hashlib
import json
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import pickle

from scipy.stats import pearsonr
from sklearn.cross_decomposition import PLSRegression
from threadpoolctl import threadpool_limits

from bmi_free.annot import (ANNOT_KIND_BEHAV, ANNOT_KIND_ECOG,
                            ANNOT_KIND_LOCO, ANNOT_KIND_JITTER,
                            ANNOT_KIND_MISS, get_annots_path,
                            get_video_recording)
from bmi_free.io import (import_annots, import_data_info, import_ecog_prep,
                         import_fps, path as data_path)
from bmi_free.utils import select_epoch, shuffle

import mne

MISS_OUTLIER_Z = 5.0


_THIS_DIR   = Path(__file__).parent.resolve()
_MATLAB_DIR = _THIS_DIR / "matlab"



def compute_tfr(
    raw: np.ndarray,
    freqs: np.ndarray = np.arange(10, 150, 10),
    method: Literal["cwt_matlab", "multitaper", "morlet"] = "multitaper",
    **kwargs,
) -> "mne.time_frequency.RawTFR":
    """Compute a time-frequency representation of multichannel ECoG data.

    Parameters
    ----------
    raw : mne.io.Raw
        Raw ECoG data, already time-delay corrected.
    freqs : ndarray, shape (n_freq_bins,)
        Centre frequencies of the desired frequency bins (Hz).
        Bin edges are inferred as midpoints between consecutive centres, with
        symmetric half-steps at both ends.
    method : str
        ``'cwt_matlab'`` – Morse CWT via MATLAB engine.
        ``'morlet'`` / ``'multitaper'`` – MNE built-in TFR methods.
    **kwargs
        Forwarded to the selected backend.

        Required for ``'cwt_matlab'``:
          info      (mne.Info) : channel metadata; ``info['sfreq']`` must match
                                 the effective sampling rate of ``time_out``
          fs        (int)      : sampling rate of *raw* in Hz
          time_in   (ndarray)  : time axis of *raw*, shape (n_samples,)
          time_out  (ndarray)  : target time axis for output, shape (n_out,)
        Optional:
          voices        (int)     : voices-per-octave (default 32)
          freq_bin_edge (ndarray) : override auto-computed bin edges

        For ``'morlet'`` / ``'multitaper'``:
          n_cycles : (float or ndarray) – number of cycles (default freqs * 0.1)
          fs_tfr   : (int) – output time resolution in Hz (default 300)

    Returns
    -------
    mne.time_frequency.RawTFRArray
        ``data`` shape: ``(n_channels, n_freqs, n_times_out)``
    """
    fs_tfr = kwargs.get('fs_tfr', 300)
    def _infer_decim(fs0, fs):
        decim = int(fs0 / fs)
        fs1 = fs * decim
        return decim, fs1

    if method == "cwt_matlab":
        tfr = _compute_tfr_cwt_matlab_isolated(raw, freqs, **kwargs)
    elif method == 'morlet' or method == 'multitaper':
        decim, fs1 = _infer_decim(raw.info['sfreq'], fs_tfr)
        t_window = 0.1
        n_cycles = kwargs.pop('n_cycles', freqs * t_window)
        tfr = raw.resample(fs1).compute_tfr(method, freqs, decim=decim, reject_by_annotation=False, n_cycles=n_cycles, **kwargs)
    else:
        raise ValueError(f"Unknown TFR method: {method!r}. Available: 'cwt_matlab', 'morlet', 'multitaper'.")
    tfr._data = tfr._data.astype(np.float32)
    tfr.info['description'] = raw.info['description']
    return tfr

def _cwt_matlab_worker(raw, freqs, kwargs):
    """
    Subprocess entry point (loky): run the MATLAB CWT computation in an
    isolated process.

    Parameters
    ----------
    raw : mne.io.Raw
        Raw ECoG data.
    freqs : numpy.ndarray
        Array of centre frequencies.
    kwargs : dict
        Extra arguments forwarded to _compute_tfr_cwt_matlab.

    Returns
    -------
    dict
        Result dictionary containing data, times, freqs, ch_names, sfreq.
    """
    result = _compute_tfr_cwt_matlab(raw, freqs, **kwargs)
    return {
        "data":     result.data,
        "times":    result.times,
        "freqs":    result.freqs,
        "ch_names": result.ch_names,
        "sfreq":    result.info["sfreq"],
    }


def _compute_tfr_cwt_matlab_isolated(raw, freqs, **kwargs):
    """
    Run MATLAB CWT in an isolated subprocess so that matlab.engine does not
    pollute the main-process namespace.

    Uses loky instead of multiprocessing.Process for Jupyter Notebook
    compatibility. The returned RawTFRArray inherits raw.annotations.

    Parameters
    ----------
    raw : mne.io.Raw
        Raw ECoG data.
    freqs : numpy.ndarray
        Array of centre frequencies.
    **kwargs
        Extra arguments forwarded to _compute_tfr_cwt_matlab.

    Returns
    -------
    mne.time_frequency.RawTFRArray
        The resulting CWT time-frequency representation.
    """
    from loky import get_reusable_executor
    executor = get_reusable_executor(max_workers=1)
    future = executor.submit(_cwt_matlab_worker, raw, freqs, kwargs)
    result = future.result()  # child process exceptions are re-raised here

    info = mne.create_info(
        ch_names=result["ch_names"],
        sfreq=result["sfreq"],
        ch_types=["eeg"] * len(result["ch_names"]),
    )
    times = result["times"] - result["times"][0]    # to match mne.time_frequency.RawTFR
    tfr = mne.time_frequency.RawTFRArray(
        info=info,
        data=result["data"],
        times=times,
        freqs=result["freqs"],
        method="cwt_matlab",
    )

    return tfr


def _compute_tfr_cwt_matlab(
    raw: np.ndarray,
    freqs: np.ndarray,
    *,
    fs_tfr: int = 300,
    voices: int = 32,
    freq_bin_edge: np.ndarray | None = None,
) -> "mne.time_frequency.RawTFRArray":
    """
    Compute a time-frequency representation via Morse CWT through the MATLAB
    Engine.

    Parameters
    ----------
    raw : mne.io.Raw
        Raw ECoG data.
    freqs : numpy.ndarray
        Array of centre frequencies (Hz).
    fs_tfr : int
        Output time resolution (Hz), default 300.
    voices : int
        Voices per octave, default 32.
    freq_bin_edge : numpy.ndarray, optional
        Frequency bin edges; if None, they are inferred from the centre
        frequencies.

    Returns
    -------
    mne.time_frequency.RawTFRArray
        CWT time-frequency representation, data shape:
        (n_channels, n_freqs, n_times).
    """
    import matlab.engine

    time_in   = raw.times      

    duration  = time_in[-1] - time_in[0]
    n_out     = int(np.floor(fs_tfr * duration + 1))
    time_out  = np.linspace(time_in[0], (n_out - 1) / fs_tfr + time_in[0], n_out)    

    if freq_bin_edge is None:
        freqs = np.asarray(freqs, dtype=float)
        if len(freqs) < 2:
            raise ValueError("Need at least 2 centre frequencies to infer bin edges.")
        midpoints  = (freqs[:-1] + freqs[1:]) / 2.0
        half_left  = freqs[0]  - (midpoints[0]  - freqs[0])
        half_right = freqs[-1] + (freqs[-1] - midpoints[-1])
        freq_bin_edge = np.concatenate([[half_left], midpoints, [half_right]])

    freq_bin_edge = np.asarray(freq_bin_edge, dtype=float)

    data_mat = matlab.double(raw.get_data().T.tolist())
    edge_mat = matlab.double(freq_bin_edge.reshape(1, -1).tolist())
    tin_mat  = matlab.double(time_in.reshape(-1, 1).tolist())
    tout_mat = matlab.double(time_out.reshape(-1, 1).tolist())
    fs_mat = matlab.double(raw.info['sfreq'])

    eng     = _get_matlab_engine()
    tfr_mat = eng.compute_tfr_cwt(
        data_mat, fs_mat, edge_mat, tin_mat, tout_mat, float(voices), nargout=1
    )
    close_matlab_engine()
    del eng  

    # MATLAB: (n_out, n_channels, n_freqs) → MNE: (n_channels, n_freqs, n_times)
    tfr_np = np.array(tfr_mat).transpose(1, 2, 0).astype(np.float32)

    info = mne.create_info(
        ch_names=raw.ch_names,
        sfreq=fs_tfr,
        ch_types=["eeg"] * len(raw.ch_names)
        )

    return mne.time_frequency.RawTFRArray(
        info=info, data=tfr_np, times=time_out, freqs=freqs, method="cwt_matlab"
    )


# ============================================================================
# MATLAB engine singleton
# ============================================================================

_matlab_engine = None


def _get_matlab_engine():
    """
    Lazily start and return the global singleton MATLAB engine instance.

    Returns
    -------
    matlab.engine.MatlabEngine
        The MATLAB engine instance.
    """
    global _matlab_engine
    import matlab.engine

    if _matlab_engine is None:
        _matlab_engine = matlab.engine.start_matlab()
        _matlab_engine.addpath(str(_MATLAB_DIR), nargout=0)
    return _matlab_engine


def close_matlab_engine() -> None:
    """
    Shut down and release the cached MATLAB engine instance.
    """
    global _matlab_engine
    if _matlab_engine is not None:
        _matlab_engine.quit()
        _matlab_engine = None


def slice_features(
    tfr,
    time_range: tuple[float, float] = (-1.0, 0.0),
    time_step: float = 0.1,
    amp_feature=False,
    if_show: bool = False,
    apply_baseline: bool = False,
) -> "mne.timefrequency.EpochTFRArray":
    """Slice a TFR object frame by frame and organize a
    (frame, channel, freq, time) feature matrix.

    Parameters
    ----------
    tfr : mne.time_frequency.RawTFR
        Precomputed TFR, whose ``tfr.info['sfreq']`` is its internal time
        resolution (e.g. 300 Hz).
    time_range : tuple of (float, float)
        Time window [t0, t1) captured for each frame, in seconds (relative to
        the frame's "time zero").
    time_step : float or None
        **Feature time step** (seconds). If not None and inconsistent with
        the TFR sampling rate, consecutive ``bin_size = tfr_sfreq * time_step``
        TFR points within the time window are averaged (compressed) into one
        feature point, yielding time features at time_step resolution.
        Default 0.1. None means no compression, using the raw TFR time
        resolution directly.

        Example: tfr_sfreq=300, time_step=0.1, time_range=(-1.5, 1.5)
            -> each frame's 900-point time window is compressed to 30 feature
            points.
    amp_feature : bool
        If True, sample one amplitude value from the raw signal at each
        frame's "time zero" and prepend it to the frequency axis of the TFR
        features (freq index 0), in the same units as Raw. False means no
        amplitude feature is included.
    if_show : bool
        If True, call ``show_features(X)`` to visualize.
    apply_baseline : bool
        If True, apply baseline correction to the TFR data.

    Returns
    -------
    features : mne.time_frequency.EpochsTFRArray
        ``features.data`` shape:
        ``(n_frames, n_channels, n_freqs_out, n_times_out)``.
    """
    # ------------------------------------------------------------------ #
    # 1. Parse the video-recording window from the sync annotation table
    # ------------------------------------------------------------------ #
    block = tfr.info['description']
    t_start, video_duration = get_video_recording(block)
    t_end = t_start + video_duration
    fps = import_fps(block=block, stage='update')

    # ------------------------------------------------------------------ #
    # 2. TFR time axis and basic parameters
    # ------------------------------------------------------------------ #
    tfr_times  = tfr.times                         # (n_tfr_times,)
    tfr_sfreq  = tfr.info["sfreq"]                 # e.g. 300.0
    n_tfr_times = len(tfr_times)

    # ------------------------------------------------------------------ #
    # 4. Frame "time 0" index (fps determines the step, independent of tfr_sfreq)
    # ------------------------------------------------------------------ #
    idx_start = int(np.argmin(np.abs(tfr_times - t_start)))
    idx_end   = int(np.argmin(np.abs(tfr_times - t_end)))

    # Frame step: sample one frame every tfr_sfreq/fps points on the TFR time axis
    frame_step_tfr = tfr_sfreq / fps              # may be non-integer
    frame_zero_indices = np.round(
        np.arange(idx_start, idx_end + 1, frame_step_tfr)
    ).astype(int)                                  # shape: (n_frames,)
    # Strictly limit to [idx_start, idx_end] (float arange may produce one extra point)
    frame_zero_indices = frame_zero_indices[frame_zero_indices <= idx_end]

    n_frames = len(frame_zero_indices)

    # ------------------------------------------------------------------ #
    # 5. Offsets within the time window: integer-point offsets at the raw TFR resolution
    # ------------------------------------------------------------------ #
    t0, t1 = time_range

    # ---- 5a. Determine compression parameters ----
    if time_step is None or np.isclose(1 / time_step, tfr_sfreq):
        # No compression: use the TFR resolution directly
        bin_size = 1
        n_bins   = int(round((t1 - t0) * tfr_sfreq))  # TFR points within the time window
    else:
        # Compression: bin_size TFR points -> 1 feature point
        bin_size = tfr_sfreq * time_step
        if not np.isclose(bin_size, round(bin_size)):
            raise ValueError(
                f"tfr_sfreq ({tfr_sfreq}) must be an integer multiple of "
                f"feature_sfreq ({1 /time_step}). Got ratio {bin_size:.4f}."
            )
        bin_size = int(round(bin_size))
        n_bins   = int(round((t1 - t0) / time_step))  # feature points after compression
        n_tfr_window = n_bins * bin_size                   # TFR points within the time window

    # Time window start offset (in TFR points, relative to the frame "time 0")
    off_start_tfr = int(round(t0 * tfr_sfreq))   # negative = offset into the past

    # Offsets of all TFR points within the time window, shape: (n_tfr_window,)
    if bin_size == 1:
        offsets_tfr = np.arange(off_start_tfr, off_start_tfr + n_bins)
    else:
        offsets_tfr = np.arange(off_start_tfr, off_start_tfr + n_tfr_window)

    # ------------------------------------------------------------------ #
    # 6. Extract TFR data, select frequencies, convert to power_dB
    #    tfr_data shape: (n_channels, n_freqs_sel, n_tfr_times)
    # ------------------------------------------------------------------ #
    power_db = 10.0 * np.log10(np.maximum(tfr.data, 1e-30))

    if apply_baseline:
        tfr._data = power_db
        df_loco = import_annots(get_annots_path(block, ANNOT_KIND_LOCO),
                                type='locomotion', subset=['Static'])
        tfr_rest = []
        for _, row in df_loco.iterrows():
            tfr_r = tfr.copy().crop(tmin=row['onset'], tmax=row['onset'] + row['duration'])
            tfr_rest.append(tfr_r)

        # 1. Concatenate all rest segments along the time axis to obtain data for baseline statistics
        #    tfr_r.data shape is usually (n_channels, n_freqs, n_times) (AverageTFR)
        #    or (n_epochs, n_channels, n_freqs, n_times) (EpochsTFR); the time axis is always last
        rest_data = np.concatenate([tfr_r.data for tfr_r in tfr_rest], axis=-1)

        # 2. For each channel × freq, compute mean and std along the time axis (keepdims for broadcasting)
        rest_mean = rest_data.mean(axis=-1, keepdims=True)
        rest_std = rest_data.std(axis=-1, keepdims=True)

        # 3. z-score the full tfr (equivalent to apply_baseline with mode='zscore')
        power_db = (power_db - rest_mean) / rest_std    

    n_channels, n_freqs_sel, _ = power_db.shape

    # ------------------------------------------------------------------ #
    # 7. Compress bins first, then index by frame (saves memory)
    #
    # Core idea:
    #   Frame step frame_step_tfr = tfr_sfreq / fps; within the time window,
    #   the phase of each bin start relative to the TFR time axis (modulo bin_size) varies by frame.
    #   Different frames may come from different phase groups; n_phases =
    #       bin_size / gcd(frame_step_tfr, bin_size)  (when step is an integer)
    #
    #   For bin_size == 1 (no compression), this degenerates to direct broadcast indexing.
    #
    #   For bin_size > 1:
    #     a) Enumerate all phases p that occur (all values of bin start mod bin_size)
    #     b) For each phase p, slice power_db along the time axis starting at p,
    #        step 1, with length a multiple of bin_size; reshape then average
    #        along the bin_size axis to obtain the compressed TFR for that phase,
    #        shape (n_ch, n_f, n_compressed_p)
    #     c) For each frame, look up its n_bins points on the compressed TFR by phase
    #
    #   Peak memory drops from O(n_ch × n_f × n_frames × n_tfr_window)
    #   to           O(n_ch × n_f × n_tfr_times)  +  O(n_frames × n_bins)
    # ------------------------------------------------------------------ #
    if bin_size == 1:
        # ---- No compression: direct broadcast indexing ----
        time_indices = frame_zero_indices[:, None] + offsets_tfr[None, :]
        # Out-of-bounds detection
        out_of_bounds = (time_indices < 0) | (time_indices >= n_tfr_times)
        n_oob = int(out_of_bounds.sum())
        if n_oob > 0:
            n_frames_oob = int(out_of_bounds.any(axis=1).sum())
            warnings.warn(
                f"Time index out of bounds: {n_oob} samples (across {n_frames_oob} frames) "
                f"exceed the TFR range [0, {n_tfr_times}); the affected positions "
                f"will be filled with NaN.\n"
                f"  - start out of bounds: {int((time_indices < 0).sum())} points"
                f" (less than {-t0:.2f} s before sample_start)\n"
                f"  - end out of bounds: {int((time_indices >= n_tfr_times).sum())} points"
                f" (less than {t1:.2f} s after sample_end)",
                stacklevel=2,
            )
        safe_indices = np.clip(time_indices, 0, n_tfr_times - 1)
        # -> (n_ch, n_f, n_frames, n_bins)
        X = power_db[:, :, safe_indices]
        if n_oob > 0:
            X = np.where(out_of_bounds[None, None, :, :], np.nan, X)

    else:
        # ---- Compress bins first, then select frames ----

        # 7a. Compute the phase (mod bin_size) of each frame's first bin start
        #     bin_0_start[i] = frame_zero_indices[i] + off_start_tfr
        bin_0_starts = frame_zero_indices + off_start_tfr   # (n_frames,), may contain negatives
        phases_per_frame = bin_0_starts % bin_size           # (n_frames,) in [0, bin_size)
        unique_phases = np.unique(phases_per_frame)          # usually much smaller than bin_size

        # 7b. Precompute the compressed TFR for each unique phase
        #     phase_to_compressed[p] = ndarray (n_ch, n_f, n_compressed_p)
        phase_to_compressed: dict[int, np.ndarray] = {}
        for p in unique_phases:
            p = int(p)
            # Slice starting at offset p, ensuring length is an integer multiple of bin_size
            raw_slice = power_db[:, :, p:]                  # (n_ch, n_f, L_p)
            L_p = raw_slice.shape[2]
            n_complete = L_p // bin_size
            if n_complete == 0:
                # Edge case: phase too close to the end, store an empty array
                phase_to_compressed[p] = raw_slice[:, :, :0]
                continue
            trimmed = raw_slice[:, :, : n_complete * bin_size]  # (n_ch, n_f, n_complete*bin_size)
            # reshape -> mean: (n_ch, n_f, n_complete, bin_size) -> (n_ch, n_f, n_complete)
            compressed = trimmed.reshape(
                n_channels, n_freqs_sel, n_complete, bin_size
            ).mean(axis=-1)
            phase_to_compressed[p] = compressed              # (n_ch, n_f, n_complete_p)

        # 7c. Select values per frame and assemble X
        #
        # For each frame i:
        #   phase p = phases_per_frame[i]
        #   In the compressed TFR, the index of the j-th bin is:
        #     bin_start_tfr = bin_0_starts[i] + j * bin_size
        #     index of that bin in phase p's compressed sequence = (bin_start_tfr - p) / bin_size
        #                                                        = (bin_0_starts[i] - p) / bin_size + j
        #     Let base_idx[i] = (bin_0_starts[i] - p) / bin_size, then
        #     the compressed index of the j-th bin = base_idx[i] + j
        #
        # Each frame needs n_bins consecutive compressed points, starting at base_idx[i].

        X_list = []
        oob_list = []

        for p in unique_phases:
            p = int(p)
            comp = phase_to_compressed[p]                   # (n_ch, n_f, n_complete_p)
            n_comp = comp.shape[2]

            frame_mask = phases_per_frame == p
            frames_p   = np.where(frame_mask)[0]            # frame indices belonging to this phase
            b0 = bin_0_starts[frames_p]                     # (n_frames_p,)

            # Start index within the compressed sequence
            base_idx = (b0 - p) // bin_size                 # (n_frames_p,), may contain negatives

            # Expand into an index matrix of shape (n_frames_p, n_bins)
            comp_indices = base_idx[:, None] + np.arange(n_bins)[None, :]

            # Out-of-bounds detection (in compressed TFR coordinates)
            oob = (comp_indices < 0) | (comp_indices >= n_comp)
            safe = np.clip(comp_indices, 0, n_comp - 1)

            # Select values: (n_ch, n_f, n_frames_p, n_bins)
            X_p = comp[:, :, safe]
            if oob.any():
                X_p = np.where(oob[None, None, :, :], np.nan, X_p)

            X_list.append((frames_p, X_p))
            oob_list.append(oob)

        # Assemble: scatter back into the full array by frame index
        X = np.empty((n_channels, n_freqs_sel, n_frames, n_bins), dtype=power_db.dtype)
        for frames_p, X_p in X_list:
            X[:, :, frames_p, :] = X_p

        # Out-of-bounds warning (reported in aggregate)
        n_oob = sum(int(oob.sum()) for oob in oob_list)
        if n_oob > 0:
            n_frames_oob = sum(int(oob.any(axis=1).sum()) for oob in oob_list)
            # Rebuild the out-of-bounds info in raw TFR coordinates for reporting
            _all_b0  = bin_0_starts
            _all_end = _all_b0 + n_tfr_window
            n_start_oob = int((_all_b0 < 0).sum() * n_bins)
            n_end_oob   = int((_all_end > n_tfr_times).sum() * n_bins)
            warnings.warn(
                f"Time index out of bounds: {n_oob} compressed bins (across {n_frames_oob} frames) "
                f"exceed the TFR range [0, {n_tfr_times}); the affected positions "
                f"have been filled with NaN.\n"
                f"  - start out of bounds: about {n_start_oob} points"
                f" (less than {-t0:.2f} s before sample_start)\n"
                f"  - end out of bounds: about {n_end_oob} points"
                f" (less than {t1:.2f} s after sample_end)",
                stacklevel=2,
            )

    # ------------------------------------------------------------------ #
    # 8. Reorder dimensions to (n_frames, n_channels, n_freqs_sel, n_bins)
    # ------------------------------------------------------------------ #
    X = X.transpose(2, 0, 1, 3).copy()
    # (n_channels, n_freqs_sel, n_frames, n_bins) -> (n_frames, n_channels, n_freqs_sel, n_bins)

    # ------------------------------------------------------------------ #
    # 9. Amplitude feature (amp): sample the Raw signal at the frame "time 0"
    #     Concatenate it at the front of the frequency axis, shape (n_frames, n_channels, 1, n_bins)
    #     The n_bins axis is filled with the same amplitude (keeping dimensions consistent;
    #     after flattening it is equivalent to the original scalar feature)
    # ------------------------------------------------------------------ #
    if amp_feature:
        amp_raw = import_ecog_prep(block=block)
        raw_times  = amp_raw.times
        raw_sfreq  = amp_raw.info["sfreq"]
        raw_data   = amp_raw.get_data()          # (n_channels, n_raw_times)

        # Absolute time of each frame "time 0" on the raw signal
        frame_abs_times = tfr_times[frame_zero_indices]

        # Nearest sample index (floor, equivalent to MATLAB's find(time < t, 1, 'last'))
        amp_indices = np.searchsorted(raw_times, frame_abs_times, side="right") - 1
        amp_indices = np.clip(amp_indices, 0, raw_data.shape[1] - 1)

        # amp: (n_channels, n_frames) -> (n_frames, n_channels)
        amp = raw_data[:, amp_indices].T          # (n_frames, n_channels)

        # Expand to (n_frames, n_channels, 1, n_bins): broadcast-copy along the n_bins axis
        amp_feat = np.broadcast_to(
            amp[:, :, None, None],
            (n_frames, n_channels, 1, n_bins if bin_size > 1 else len(offsets_tfr)),
        ).copy()
        # Concatenate at the front of the frequency axis
        X = np.concatenate([amp_feat, X], axis=2)
        # -> (n_frames, n_channels, 1 + n_freqs_sel, n_time_out)
    
    # ------------------------------------------------------------------ #
    # 10. Frame timestamps (relative to sample_start)
    # ------------------------------------------------------------------ #
    frame_times = tfr_times[frame_zero_indices] - t_start
    metadata = pd.DataFrame({"frame_times": frame_times})
    # events = np.zeros((n_frames, 3))
    # events[:, 0] = tfr_times[frame_zero_indices] / time_step

    if if_show:
        show_features(X)

    # ------------------------------------------------------------------ #
    # 11. Build Features (EpochsTFRArray subclass)
    # ------------------------------------------------------------------ #
    # times axis: relative time within the feature window (origin at the frame "time 0")
    X = X.astype(np.float32)
    n_times_out = X.shape[3]
    feat_sfreq  = tfr_sfreq if bin_size == 1 else 1 / time_step
    feat_times  = t0 + np.arange(n_times_out) / feat_sfreq

    # freqs axis: selected frequencies (with a 0 Hz placeholder prepended when amp is present)
    feat_freqs = tfr.freqs
    if amp_feature:
        feat_freqs = np.concatenate([[0.0], feat_freqs])

    # info: reuse the tfr info (already contains the correct ch_names / sfreq)
    feat_info = mne.create_info(
        ch_names=tfr.ch_names,
        sfreq=feat_sfreq,
        ch_types=['eeg'] * len(tfr.ch_names),
    )
    feat_info["description"] = tfr.info["description"]

    return mne.time_frequency.EpochsTFRArray(
        info=feat_info,
        data=X,
        times=feat_times,
        freqs=feat_freqs,
        method=getattr(tfr, "method", None),
        metadata=metadata,
    )

def show_features(X):
    """
    Visualize the mean time series of the feature matrix (for checking
    artifacts).

    Parameters
    ----------
    X : numpy.ndarray
        Feature matrix, shape (n_frames, n_channels, n_freqs, ...).
    """
    # Check the feature matrix for artifacts
    plt.figure(figsize=(10, 3))
    plt.plot(X.mean(axis=(1, 2)))
    plt.axis('off')
    plt.show()


def select_features(features):
    """
    Select valid feature frames based on bad-segment annotations.

    Parameters
    ----------
    features : mne.time_frequency.EpochsTFRArray
        Feature data, where info['description'] is the block identifier.

    Returns
    -------
    numpy.ndarray
        Index array of valid frames.
    """

    block = features.info["description"]
    fps = features.info['sfreq']
    tmin, tmax = features.times[[0, -1]]
    tmax += 1 / fps
    frame_times = features.metadata['frame_times']
    # frame_times are counted from the video onset; annotation onsets are on the raw BDF timeline
    t_start, _ = get_video_recording(block)

    df_bad = import_annots(get_annots_path(block, ANNOT_KIND_ECOG),
                           type='ecog', subset=['bad*'])
    selection = select_epoch(frame_times + tmin + t_start, frame_times + tmax + t_start,
                             df_bad['onset'], df_bad['onset'] + df_bad['duration'])
    
    return selection

def select_coors(block, keypoint, times, query=None, locomotion=None,
                 behavior=None, exclude_jitter=True):
    """Select valid coordinate frames for a keypoint.

    Tracking jitter is excluded here. Tracking gaps (``bad_miss``) are not
    excluded automatically: a miss frame is only dropped later when the
    keypoint value is a clear outlier (see ``miss_outlier_mask``). ECoG bad
    segments are handled separately by ``select_features``.

    Parameters
    ----------
    block : str
        Block identifier.
    keypoint : str
        Keypoint name.
    times : numpy.ndarray
        Array of frame timestamps relative to the video onset.
    query : str, optional
        Kept for backward compatibility; unused.
    locomotion : str, optional
        If provided, keep only frames covered by that locomotion annotation.
    behavior : str, optional
        If provided, keep only frames covered by that behavior annotation.
    exclude_jitter : bool
        Exclude manually marked tracking-jitter spans, default True.

    Returns
    -------
    numpy.ndarray
        Index array of valid frames.
    """
    times = np.asarray(times, dtype=float)
    # times are counted from the video onset; annotation onsets are on the raw BDF timeline
    t_start, _ = get_video_recording(block)
    times_abs = times + t_start
    selection = np.arange(len(times), dtype=int)

    if exclude_jitter:
        path_jitter = Path(get_annots_path(block, ANNOT_KIND_JITTER))
        if path_jitter.exists():
            df_jitter = import_annots(path_jitter, type='tracking')
            if len(df_jitter):
                onset = df_jitter['onset'].to_numpy(dtype=float)
                end = onset + df_jitter['duration'].to_numpy(dtype=float)
                keep = select_epoch(times_abs, times_abs, onset, end)[0]
                selection = np.intersect1d(selection, keep)

    if locomotion is not None:
        path_loco = Path(get_annots_path(block, ANNOT_KIND_LOCO))
        if not path_loco.exists():
            return np.array([], dtype=int)
        df_loco = import_annots(path_loco, type='locomotion',
                                subset=[locomotion])
        onset = df_loco['onset'].to_numpy(dtype=float)
        end = onset + df_loco['duration'].to_numpy(dtype=float)
        keep = select_epoch(times_abs, times_abs, onset, end,
                            remove_annot=False)[0]
        selection = np.intersect1d(selection, keep)
    if behavior is not None:
        path_behav = get_annots_path(block, ANNOT_KIND_BEHAV)
        if not Path(path_behav).exists():
            return np.array([], dtype=int)
        df_behav = import_annots(path_behav, type='behavior', subset=[behavior])
        onset = df_behav['onset'].to_numpy(dtype=float)
        end = onset + df_behav['duration'].to_numpy(dtype=float)
        keep = select_epoch(times_abs, times_abs, onset, end,
                            remove_annot=False)[0]
        selection = np.intersect1d(selection, keep)
    return selection


def miss_outlier_mask(block, keypoint, times, values,
                      z_threshold: float = MISS_OUTLIER_Z):
    """Frames inside a keypoint's miss spans whose value is a clear outlier.

    Miss spans themselves are kept. Only frames that lie in a ``bad_miss``
    span of this keypoint and whose value deviates from the robust center
    (median) by more than ``z_threshold`` robust standard deviations
    (1.4826 * MAD) are marked for removal.
    """
    times = np.asarray(times, dtype=float)
    values = np.asarray(values, dtype=float)
    drop = np.zeros(len(times), dtype=bool)
    path_miss = Path(get_annots_path(block, ANNOT_KIND_MISS))
    if not path_miss.exists():
        return drop
    df_miss = import_annots(path_miss, subset=['bad_miss'])
    df_miss = df_miss[df_miss['channel'].astype(str).str.strip() == keypoint]
    if df_miss.empty:
        return drop

    t_start, _ = get_video_recording(block)
    times_abs = times + t_start
    onset = df_miss['onset'].to_numpy(dtype=float)
    end = onset + df_miss['duration'].to_numpy(dtype=float)
    in_miss = np.zeros(len(times), dtype=bool)
    in_miss[select_epoch(times_abs, times_abs, onset, end,
                         remove_annot=False)[0]] = True

    finite = np.isfinite(values)
    ref = values[finite & ~in_miss]
    if ref.size < 20:
        ref = values[finite]
    if ref.size < 3:
        return drop
    med = float(np.median(ref))
    mad = 1.4826 * float(np.median(np.abs(ref - med)))
    if not np.isfinite(mad) or mad <= 1e-12:
        mad = float(np.std(ref))
    if not np.isfinite(mad) or mad <= 1e-12:
        return drop
    z = np.abs(values - med) / mad
    drop = in_miss & finite & (z > float(z_threshold))
    return drop


def select_features_and_coors(features, df_vel0, feature_selection=None, coor_selection=None, frame_range=(None, None)):
    """
    Select the intersection of feature and coordinate data.

    Parameters
    ----------
    features : mne.time_frequency.EpochsTFRArray
        Feature data.
    df_vel0 : pandas.DataFrame
        Velocity data.
    feature_selection : numpy.ndarray, optional
        Indices of valid feature frames; None means keep all.
    coor_selection : numpy.ndarray, optional
        Indices of valid coordinate frames; None means keep all.
    frame_range : tuple of (int or None, int or None)
        Frame range [start, end] selection.

    Returns
    -------
    features_sel : mne.time_frequency.EpochsTFRArray
        Selected feature data.
    df_vel_sel : pandas.DataFrame
        Selected velocity data.
    """
    if feature_selection is None:
        feature_selection = np.arange(len(features))
    if coor_selection is None:
        coor_selection = np.arange(df_vel0.shape[0])

    selection = np.intersect1d(feature_selection, coor_selection)
    if frame_range[0] is not None and frame_range[1] is not None:
        selection = selection[(selection >= frame_range[0]) & (selection <= frame_range[1])]

    features_sel = features.copy()[selection]
    df_vel_sel = df_vel0.copy().iloc[selection]
    return features_sel, df_vel_sel


def shuffle_X(X, shuffle_dims=(0, 1, 2, 3), seed=None, save_as=None):
    """
    Shuffle the given dimensions of the feature matrix (for permutation
    testing).

    Parameters
    ----------
    X : numpy.ndarray, shape (n_frame, n_channel, n_freq, n_time)
        Feature matrix, where dim 0 is the sample dimension.
    shuffle_dims : tuple of int
        Dimensions to shuffle:
        - 0: shuffle the frame order (global permutation)
        - 1/2/3: shuffle the corresponding feature dimension independently
          within each sample
    seed : int, optional
        Random seed.
    save_as : str or Path, optional
        If provided, save the index dictionary required for reproduction as
        a pickle file.

    Returns
    -------
    numpy.ndarray
        Shuffled array.
    """
    rng = np.random.default_rng(seed)
    X = X.copy()
    index_dict = {}

    # dim 0: shuffle the whole frame order
    if 0 in shuffle_dims:
        N = X.shape[0]
        perm0 = rng.permutation(N)
        X = X[perm0]
        index_dict[0] = perm0

    # dim 1,2,3: shuffle the internal order of that dim independently for each frame
    for d in range(1, X.ndim):
        if d in shuffle_dims:
            X, perm_idx = shuffle(X, d, rng)
            index_dict[d] = perm_idx

    if save_as is not None:
        with open(save_as, "wb") as f:
            pickle.dump(index_dict, f)

    return X


def apply_shuffle(X, path):
    """
    Reproduce the shuffled X using a saved index dictionary.

    Parameters
    ----------
    X : numpy.ndarray
        Original feature array, shape (n_frames, n_channels, n_freqs,
        n_times).
    path : str or Path
        Path to the pickle file containing the index_dict saved by shuffle_X.

    Returns
    -------
    numpy.ndarray
        Array rearranged according to the saved indices.

    Notes
    -----
    The dim0 permutation must be applied first (matching the order in
    shuffle_X); afterwards each feature dimension is rearranged by the
    per-sample indices saved in index_dict.
    """

    with open(path, "rb") as f:
        index_dict = pickle.load(f)
    
    X = X.copy()

    if 0 in index_dict:
        X = X[index_dict[0]]

    for d, perm_idx in index_dict.items():
        if d == 0:
            continue
        X = np.moveaxis(X, d, 1)
        N, size_d = X.shape[0], X.shape[1]
        reshaped = perm_idx.reshape(N, size_d, *([1] * (X.ndim - 2)))
        X = np.take_along_axis(X, reshaped, axis=1)
        X = np.moveaxis(X, 1, d)

    return X


# ===========================================================================
# Decoding / PLS evaluation helpers
# ===========================================================================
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
LOCO_CONDITIONS = ('Locomotor', 'Walking')
LOCO_LABELS = ('Static', 'Non-locomotor', 'Locomotor')
SESSION_CONDITIONS = ('Locomotor', 'Walking')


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


def compute_block_tfr(block: str, params: dict, cache_dir=None,
                chunk_s: float = 200.0,
                n_jobs: int = 6,
                full_recording: bool = False,
                progress=None) -> 'mne.time_frequency.RawTFRArray':
    """Compute or load the block TFR on the ECoG timeline.

    The preprocessed BDF is resampled to 500 Hz and the TFR is computed in
    time chunks with a wavelet margin so the output is identical to a single
    full-length call while keeping memory bounded.

    When ``full_recording`` is False the TFR covers the video-recording window
    plus a 5 s margin (the notebook/cache layout). When True it covers the whole
    prep BDF from its first sample.
    """
    cache_dir = Path(cache_dir) if cache_dir is not None else None
    key = tfr_params_key(params)
    use_cache = cache_dir is not None and not full_recording
    if use_cache:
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

    if full_recording:
        if progress is not None:
            progress(f'{block}: 读取 prep BDF…')
        raw = _read_prep_raw(block)
    else:
        t_start, video_duration = get_video_recording(block)
        t_end = t_start + video_duration
        raw = _read_prep_raw(block, tmin=max(0.0, t_start - 5.0),
                             tmax=t_end + 5.0)
    if progress is not None:
        progress(f'{block}: 重采样到 {ECOG_SFREQ:g} Hz…')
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

    if progress is not None:
        progress(f'{block}: 计算 TFR（{len(chunks)} 块）…')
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
    if use_cache:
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
    """Blocks of the same session that have prep ECoG and locomotion tables."""
    prefix = block[:2]
    df_info = import_data_info(if_select=False)
    out = []
    for b in df_info.index:
        b = str(b)
        if not b.startswith(prefix):
            continue
        prep = data_path['ecog'] / 'prep' / f'ecog_{b}_prep.bdf'
        loco = Path(get_annots_path(b, ANNOT_KIND_LOCO))
        if prep.exists() and loco.exists():
            out.append(b)
    return out


def static_spans(block: str) -> pd.DataFrame:
    """All Static spans of the session containing ``block`` (ECoG timeline)."""
    rows = []
    for b in session_blocks(block):
        path_loco = Path(get_annots_path(b, ANNOT_KIND_LOCO))
        if not path_loco.exists():
            continue
        df = import_annots(path_loco, type='locomotion', subset=['Static'])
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
# Session TFR extraction, Static normalization and saving
# ---------------------------------------------------------------------------
def session_prep_blocks(block: str) -> list:
    """Blocks of the same session that have a preprocessed ECoG BDF."""
    prefix = block[:2]
    df_info = import_data_info(if_select=False)
    blocks = []
    for b in df_info.index:
        b = str(b)
        if b.startswith(prefix) and _prep_bdf_path(b).exists():
            blocks.append(b)
    if block not in blocks and _prep_bdf_path(block).exists():
        blocks.append(block)
    return sorted(dict.fromkeys(blocks))


def static_spans_for_blocks(blocks) -> pd.DataFrame:
    """All Static spans of the given blocks (ECoG timeline)."""
    rows = []
    for b in blocks:
        path_loco = Path(get_annots_path(b, ANNOT_KIND_LOCO))
        if not path_loco.exists():
            continue
        df = import_annots(path_loco, type='locomotion', subset=['Static'])
        for _, row in df.iterrows():
            onset = float(row['onset'])
            rows.append((b, onset, onset + float(row['duration'])))
    return pd.DataFrame(rows, columns=['block', 'onset', 'end'])


def session_static_baseline(blocks, params: dict, tfr_by_block=None) -> dict:
    """Per-(channel, frequency) mean/std of dB power over Static spans.

    Static spans from all given session blocks are pooled. When a block's TFR
    is supplied in ``tfr_by_block`` it is used directly instead of reloading
    the BDF segments.
    """
    blocks = list(blocks)
    tfr_by_block = {} if tfr_by_block is None else dict(tfr_by_block)
    spans = static_spans_for_blocks(blocks)
    if spans.empty:
        raise ValueError(f'No Static segments found in session blocks {blocks}')

    margin_s = 1.5 * _tfr_window_support(params) + 1.0
    decim = int(round(ECOG_SFREQ / params['tfr_sfreq']))

    ch_names = None
    total = 0
    sum_p = sumsq_p = None
    source_blocks = []
    n_segments = 0
    for b, sub in spans.groupby('block', sort=False):
        source_blocks.append(b)
        tfr = tfr_by_block.get(b)
        if tfr is not None:
            t_tfr = np.asarray(tfr.times, dtype=float)
            for _, row in sub.iterrows():
                onset, end = float(row['onset']), float(row['end'])
                mask = (t_tfr >= onset) & (t_tfr <= end)
                if not mask.any():
                    continue
                db = 10.0 * np.log10(np.maximum(tfr.data[:, :, mask], 1e-30))
                names = list(tfr.ch_names)
                if ch_names is None:
                    ch_names = names
                    sum_p = np.zeros(db.shape[:2], dtype=np.float64)
                    sumsq_p = np.zeros(db.shape[:2], dtype=np.float64)
                elif ch_names != names:
                    raise ValueError('channel order differs across session blocks')
                sum_p += db.sum(axis=-1)
                sumsq_p += (db ** 2).sum(axis=-1)
                total += db.shape[-1]
                n_segments += 1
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
                names = list(seg.ch_names)
                if ch_names is None:
                    ch_names = names
                    sum_p = np.zeros(db.shape[:2], dtype=np.float64)
                    sumsq_p = np.zeros(db.shape[:2], dtype=np.float64)
                elif ch_names != names:
                    raise ValueError('channel order differs across session blocks')
                sum_p += db.sum(axis=-1)
                sumsq_p += (db ** 2).sum(axis=-1)
                total += db.shape[-1]
                n_segments += 1
        finally:
            reader.close()

    if total == 0:
        raise ValueError(f'No Static TFR samples found in session blocks {blocks}')
    mean = sum_p / total
    var = sumsq_p / total - mean ** 2
    std = np.sqrt(np.maximum(var, 1e-12))
    return {'mean': mean, 'std': std, 'n_samples': total,
            'ch_names': list(ch_names), 'source_blocks': source_blocks,
            'n_segments': n_segments}


def normalize_tfr(tfr, baseline: dict,
                  method: str = 'multitaper_static_zscore'):
    """Return a RawTFRArray with dB power z-scored by the Static baseline.

    The input TFR data are converted in place to dB and then z-scored per
    (channel, frequency), so no extra full-size copy is allocated.
    """
    if list(baseline['ch_names']) != list(tfr.ch_names):
        raise ValueError('baseline channels differ from TFR channels')
    mean = np.asarray(baseline['mean'], dtype=np.float32)
    std = np.asarray(baseline['std'], dtype=np.float32)
    data = tfr._data
    np.maximum(data, 1e-30, out=data)
    np.log10(data, out=data)
    data *= 10.0
    data -= mean[:, :, None]
    data /= std[:, :, None]
    return mne.time_frequency.RawTFRArray(
        info=tfr.info.copy(), data=data, times=np.asarray(tfr.times).copy(),
        freqs=np.asarray(tfr.freqs, dtype=float), method=method)


def tfr_output_dir() -> Path:
    """Directory holding the normalized session TFR files."""
    return Path(data_path['ecog']) / 'tfr'


def tfr_output_path(block: str) -> Path:
    """Normalized TFR file of one block."""
    return tfr_output_dir() / f'tfr_{block}.h5'


def extract_session_tfr(block: str, params: dict | None = None, *,
                        overwrite: bool = False, chunk_s: float = 200.0,
                        n_jobs: int = 6, progress=None) -> dict:
    """Compute, normalize and save the TFR of every block in one session.

    Each block's full prep BDF is transformed with the multitaper TFR
    parameters; all Static spans of the session are pooled for the per
    (channel, frequency) dB z-score; each block's normalized TFR is saved as
    ``data/ecog/tfr/tfr_<block>.h5`` using MNE's ``RawTFRArray.save``.
    """
    if params is None:
        params = make_tfr_params()
    blocks = session_prep_blocks(block)
    if not blocks:
        raise ValueError(f'No preprocessed ECoG found for session of {block}')

    out_dir = tfr_output_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {b: tfr_output_path(b) for b in blocks}
    if not overwrite:
        existing = [str(p) for p in paths.values() if p.exists()]
        if existing:
            raise FileExistsError(
                'TFR file(s) already exist: ' + ', '.join(existing))

    tfr_by_block = {}
    for b in blocks:
        tfr_by_block[b] = compute_block_tfr(
            b, params, cache_dir=None, chunk_s=chunk_s, n_jobs=n_jobs,
            full_recording=True, progress=progress)

    baseline = session_static_baseline(blocks, params,
                                       tfr_by_block=tfr_by_block)

    saved = {}
    for b in blocks:
        if progress is not None:
            progress(f'{b}: 归一化并保存…')
        tfr = tfr_by_block.pop(b)
        norm = normalize_tfr(tfr, baseline)
        out_path = paths[b]
        norm.save(out_path, overwrite=True)
        saved[b] = {
            'path': str(out_path),
            'shape': [int(x) for x in norm.data.shape],
            'times': [float(norm.times[0]), float(norm.times[-1])],
        }
        del norm, tfr

    return {
        'session': block[:2],
        'blocks': blocks,
        'paths': {b: str(paths[b]) for b in blocks},
        'n_channels': int(baseline['mean'].shape[0]),
        'n_freqs': int(baseline['mean'].shape[1]),
        'freqs': [float(f) for f in params['freqs']],
        'tfr_sfreq': float(params['tfr_sfreq']),
        'params': params,
        'baseline': {
            'source_blocks': baseline['source_blocks'],
            'n_segments': int(baseline['n_segments']),
            'n_samples': int(baseline['n_samples']),
            'ch_names': baseline['ch_names'],
        },
        'saved': saved,
    }


def load_saved_tfr(block: str):
    """Read a normalized TFR saved by ``extract_session_tfr``."""
    return mne.time_frequency.read_tfrs(tfr_output_path(block))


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


def load_kinematics(block: str, kind: str = 'global',
                    fps: float | None = 10.0) -> pd.DataFrame:
    """Load a kinematics table with a (keypoint, quantity) column index.

    ``fps=None`` reads the native table (no suffix); a numeric ``fps`` reads
    the resampled table saved by the browser (``_resampled_<fps>hz``).
    """
    suffix = '' if fps is None else f'_resampled_{float(fps):g}hz'
    fname = (data_path['movement'] / 'kinematics'
             / f'kinematics_{kind}_{block}{suffix}.csv')
    if not fname.exists():
        raise FileNotFoundError(f'kinematics table not found: {fname}')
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


def locomotion_labels(block: str, times_abs: np.ndarray) -> np.ndarray:
    """Label each absolute time with its locomotion description (or 'None')."""
    labels = np.full(len(times_abs), 'None', dtype=object)
    path_loco = Path(get_annots_path(block, ANNOT_KIND_LOCO))
    if not path_loco.exists():
        return labels
    df = import_annots(path_loco, type='locomotion')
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


def evaluate_keypoint(X: np.ndarray, y: np.ndarray, frame_times: np.ndarray,
                      sel_mask: np.ndarray, *, n_components: int = N_COMP,
                      train_frac: float = TRAIN_FRAC, n_inner_folds: int = 3,
                      purge_s: float = 1.15, states: np.ndarray | None = None,
                      frame_stride: int = 1, min_frames: int = 200,
                      base: dict | None = None,
                      split_time: float | None = None):
    """Evaluate one keypoint with a time-percentage 70/30 split and inner CV.

    The train/test boundary is fixed on the analysis time axis (independent of
    keypoint masks) so all keypoints share the same test period. Masks only
    remove samples inside each period.
    """
    base = {} if base is None else dict(base)
    rows = []
    frame_times = np.asarray(frame_times, dtype=float)
    sel_mask = np.asarray(sel_mask, dtype=bool)
    grid = np.ones(len(frame_times), dtype=bool)
    if frame_stride > 1:
        grid = np.zeros(len(frame_times), dtype=bool)
        grid[::frame_stride] = True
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

    # Inner CV on the training segment only, with fixed time-based folds.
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

    # Per-locomotion breakdown on the test segment (no extra fits).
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
                    conditions=LOCO_CONDITIONS, n_components: int = N_COMP,
                    train_frac: float = TRAIN_FRAC, n_inner_folds: int = 3,
                    purge_s: float | None = None, cache_dir=None,
                    target_kind: str = 'global', quantity: str = 'vel_norm',
                    frame_stride: int = 1, n_jobs: int = 6,
                    kinematics_fps: float | None = 10.0,
                    progress=None) -> pd.DataFrame:
    """Run the full PLS evaluation for one feature configuration."""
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
    for block in blocks:
        if progress is not None:
            progress(f'{block}: compute/load TFR {tfr_params_label(params)}')
        tfr = compute_block_tfr(block, params, cache_dir=cache_dir)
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

        targets = make_targets(
            load_kinematics(block, target_kind, fps=kinematics_fps), quantity)
        aligned, align_info = align_targets(features, block, targets)
        t_start, video_duration = get_video_recording(block)
        split_time = (float(train_frac) * float(video_duration)
                      if video_duration and video_duration > 0 else None)
        states = locomotion_labels(block, frame_times + t_start)
        if progress is not None:
            progress(f'{block}: alignment {align_info}')

        for condition in conditions:
            def run_keypoint(keypoint, condition=condition):
                y = aligned[keypoint].to_numpy(dtype=float)
                if condition == 'All':
                    coor_idx = select_coors(block, keypoint, frame_times)
                elif condition in LOCO_LABELS:
                    coor_idx = select_coors(block, keypoint, frame_times,
                                            locomotion=condition)
                else:
                    coor_idx = select_coors(block, keypoint, frame_times,
                                            behavior=condition)
                coor_mask = np.zeros(len(features), dtype=bool)
                coor_mask[coor_idx] = True
                miss_drop = miss_outlier_mask(block, keypoint, frame_times, y)
                sel = (finite_x & not_bad & coor_mask & np.isfinite(y)
                       & ~miss_drop)
                base = {'block': block, 'monkey': block[:1],
                        'keypoint': keypoint, 'condition': condition,
                        'reference_frame': target_kind}
                base.update(config_cols)
                out_rows = evaluate_keypoint(
                    X, y, frame_times, sel, n_components=n_components,
                    train_frac=train_frac, n_inner_folds=n_inner_folds,
                    purge_s=purge_s, states=states,
                    frame_stride=frame_stride, base=base,
                    split_time=split_time)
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


def selected_session_blocks(block: str) -> list:
    """Selected blocks of the session containing ``block``.

    Blocks are chosen from ``data_info.csv`` with ``selected == 1`` and the
    same two-character session prefix; only blocks with a prep BDF are kept.
    """
    prefix = block[:2]
    df_info = import_data_info(if_select=False)
    out = []
    for b, row in df_info.iterrows():
        b = str(b)
        if not b.startswith(prefix):
            continue
        if 'selected' in df_info.columns and int(row['selected']) != 1:
            continue
        prep = data_path['ecog'] / 'prep' / f'ecog_{b}_prep.bdf'
        if prep.exists():
            out.append(b)
    if not out:
        raise ValueError(f'No selected prep block found for session of {block}')
    return out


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


def _build_session_compact(blocks, params: dict, *, time_range: tuple,
                           n_time_bins: int, conditions, cache_dir,
                           frame_stride: int, target_kind: str,
                           quantity: str, kinematics_fps, progress=None):
    """Build per-block compact feature arrays restricted to condition frames."""
    per_block = []
    for block in blocks:
        if progress is not None:
            progress(f'{block}: compute/load TFR {tfr_params_label(params)}')
        tfr = compute_block_tfr(block, params, cache_dir=cache_dir)
        baseline = static_baseline(block, params, cache_dir=cache_dir, tfr=tfr)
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
        grid = np.ones(len(features), dtype=bool)
        if frame_stride > 1:
            grid = np.zeros(len(features), dtype=bool)
            grid[::frame_stride] = True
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
        })
        del features, X, aligned
    return per_block


def _evaluate_merged_keypoint(per_block, keypoint: str, condition: str, *,
                              n_components: int, train_frac: float,
                              n_inner_folds: int, purge_s: float,
                              min_frames: int = 200):
    """Evaluate one keypoint with all selected session blocks merged."""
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
        return []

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
        return []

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
    y_pred = fit_pls_predict(X_tr, y_tr, X_te, n_components)
    del X_tr, X_te
    m_test = metrics(y_te, y_pred)
    return [{
        'n_train': int(n_train), 'n_test': int(n_test),
        'n_inner': int(np.isfinite(inner_pred).sum()),
        'state': condition,
        'r_inner': m_inner['r'], 'rmse_inner': m_inner['rmse'],
        'nrmse_inner': m_inner['nrmse'], 'r2_inner': m_inner['r2'],
        'r_test': m_test['r'], 'rmse_test': m_test['rmse'],
        'nrmse_test': m_test['nrmse'], 'r2_test': m_test['r2'],
        'bias_test': m_test['bias'], 'slope_test': m_test['slope'],
        'y_std_test': float(np.std(y_te)),
    }]


def evaluate_session_config(blocks, params: dict, *,
                            time_range: tuple = TIME_RANGE,
                            n_time_bins: int = N_TIME_BINS,
                            conditions=SESSION_CONDITIONS,
                            n_components: int = N_COMP,
                            train_frac: float = TRAIN_FRAC,
                            n_inner_folds: int = 3,
                            purge_s: float | None = None, cache_dir=None,
                            target_kind: str = 'global',
                            quantity: str = 'vel_norm',
                            frame_stride: int = 1, n_jobs: int = 6,
                            kinematics_fps: float | None = 10.0,
                            progress=None) -> pd.DataFrame:
    """Evaluate PLS after merging all selected blocks of each session.

    Each element of ``blocks`` is a representative block of one session; the
    actual blocks are resolved from ``data_info.csv`` (``selected == 1``) and
    merged into one model per keypoint and state. Only ``Locomotor`` and
    ``Walking`` states are produced.
    """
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
    for representative in blocks:
        selected = selected_session_blocks(representative)
        if progress is not None:
            progress(f"{representative}: merged blocks {', '.join(selected)}")
        per_block = _build_session_compact(
            selected, params, time_range=time_range,
            n_time_bins=n_time_bins, conditions=conditions,
            cache_dir=cache_dir, frame_stride=frame_stride,
            target_kind=target_kind, quantity=quantity,
            kinematics_fps=kinematics_fps, progress=progress)
        keypoints = (list(per_block[0]['aligned'].columns)
                     if per_block else [])
        for condition in conditions:
            def run_keypoint(keypoint, condition=condition):
                out = _evaluate_merged_keypoint(
                    per_block, keypoint, condition,
                    n_components=n_components, train_frac=train_frac,
                    n_inner_folds=n_inner_folds, purge_s=purge_s)
                base = {'block': representative,
                        'blocks': '+'.join(selected),
                        'monkey': representative[:1],
                        'keypoint': keypoint,
                        'condition': condition,
                        'reference_frame': target_kind}
                base.update(config_cols)
                for row in out:
                    row.update(base)
                return out

            if n_jobs is None or n_jobs <= 1:
                for keypoint in keypoints:
                    rows.extend(run_keypoint(keypoint))
            else:
                with threadpool_limits(limits=1):
                    with ThreadPoolExecutor(max_workers=int(n_jobs)) as ex:
                        futures = [ex.submit(run_keypoint, keypoint)
                                   for keypoint in keypoints]
                        for future in futures:
                            rows.extend(future.result())
        del per_block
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
