"""
features.py
-----------
Time-frequency representation (TFR) utilities, feature slicing, session TFR
extraction/normalization and feature-selection helpers.

PLS evaluation lives in :mod:`bmi_free.pls`.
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

from threadpoolctl import threadpool_limits

from bmi_free.annot import (ANNOT_KIND_BEHAV, ANNOT_KIND_ECOG,
                            ANNOT_KIND_LOCO, ANNOT_KIND_JITTER,
                            ANNOT_KIND_MISS, get_annots_path,
                            get_video_recording)
from bmi_free.io import (import_annots, import_data_info, import_ecog_prep,
                         import_fps, path as data_path)
from bmi_free.utils import select_epoch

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
    normalized: bool = False,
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
    normalized : bool
        If True, ``tfr`` already stores normalized dB z-scores (as saved in
        ``data/ecog/tfr/tfr_<block>.h5``), so no dB conversion is applied.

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
    if normalized:
        power_db = np.asarray(tfr.data, dtype=np.float32)
    else:
        power_db = 10.0 * np.log10(np.maximum(tfr.data, 1e-30))

    if apply_baseline and not normalized:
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

    ``bad_motion``, ``bad_unknown`` and any other ``bad*`` label except
    ``bad_thresh`` exclude the overlapping feature frames. ``bad_thresh`` is
    per-channel threshold output used only for Static baseline normalization
    and is ignored here.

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
    df_bad = df_bad[df_bad['description'].astype(str).str.lower() != 'bad_thresh']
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


# ===========================================================================
# TFR constants
# ===========================================================================
# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
N_FREQ_BINS = 15
N_TIME_BINS = 10
TIME_RANGE = (-1.0, 0.0)
ECOG_SFREQ = 500.0
TFR_SFREQ = 100.0
FMIN = 0.0
FMAX = 150.0
GEOM_FMIN = 1.0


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


def _merge_intervals(intervals) -> list:
    """Merge overlapping or touching (start, end) intervals."""
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _interval_mask(times, intervals) -> np.ndarray:
    """Boolean mask of time points covered by the merged intervals."""
    times = np.asarray(times, dtype=float)
    mask = np.zeros(len(times), dtype=bool)
    if not intervals or len(times) == 0:
        return mask
    starts = np.asarray([iv[0] for iv in intervals], dtype=float)
    ends = np.asarray([iv[1] for iv in intervals], dtype=float)
    idx = np.searchsorted(starts, times, side='right') - 1
    ok = idx >= 0
    if ok.any():
        mask[ok] = times[ok] <= ends[idx[ok]]
    return mask


def _bad_thresh_intervals(block: str) -> dict:
    """Per-channel ``bad_thresh`` intervals (s, ECoG timeline) of one block.

    Reads ``annots_ecog_<block>.csv`` and merges the spans of each channel.
    Rows without a channel name are ignored.
    """
    path = Path(get_annots_path(block, ANNOT_KIND_ECOG))
    if not path.exists():
        return {}
    df = import_annots(path, type='ecog', subset=['bad_thresh'])
    raw = {}
    for _, row in df.iterrows():
        channel = row['channel']
        if pd.isna(channel) or not str(channel).strip():
            continue
        onset = float(row['onset'])
        end = onset + float(row['duration'])
        raw.setdefault(str(channel).strip(), []).append((onset, end))
    return {ch: _merge_intervals(iv) for ch, iv in raw.items()}


def session_static_baseline(blocks, params: dict, tfr_by_block=None,
                            exclude_bad_thresh: bool = True) -> dict:
    """Per-(channel, frequency) mean/std of dB power over Static spans.

    Static spans from all given session blocks are pooled. When a block's TFR
    is supplied in ``tfr_by_block`` it is used directly instead of reloading
    the BDF segments. With ``exclude_bad_thresh`` each channel's samples inside
    its own ``bad_thresh`` annotations are removed from its baseline statistics;
    the other channels and the remaining samples are kept.
    """
    blocks = list(blocks)
    tfr_by_block = {} if tfr_by_block is None else dict(tfr_by_block)
    spans = static_spans_for_blocks(blocks)
    if spans.empty:
        raise ValueError(f'No Static segments found in session blocks {blocks}')

    margin_s = 1.5 * _tfr_window_support(params) + 1.0
    decim = int(round(ECOG_SFREQ / params['tfr_sfreq']))
    bad_by_block = ({b: _bad_thresh_intervals(b) for b in blocks}
                    if exclude_bad_thresh else {})

    ch_names = None
    total = 0
    sum_p = sumsq_p = count_p = None
    source_blocks = []
    n_segments = 0
    n_bad_thresh_spans = 0
    n_excluded_samples = 0

    def accumulate(power, times, names, bad):
        nonlocal ch_names, total, sum_p, sumsq_p, count_p
        nonlocal n_segments, n_excluded_samples
        names = list(names)
        if ch_names is None:
            ch_names = names
            sum_p = np.zeros((len(names), power.shape[1]), dtype=np.float64)
            sumsq_p = np.zeros_like(sum_p)
            count_p = np.zeros(len(names), dtype=np.int64)
        elif ch_names != names:
            raise ValueError('channel order differs across session blocks')
        n_t = len(times)
        if n_t == 0:
            return
        excluded = {}
        for ci, ch in enumerate(names):
            iv = bad.get(ch)
            if iv:
                mask = _interval_mask(times, iv)
                if mask.any():
                    excluded[ci] = mask
        for ci in range(len(names)):
            vals = power[ci]
            if ci in excluded:
                keep = ~excluded[ci]
                n_keep = int(keep.sum())
                n_excluded_samples += n_t - n_keep
                if n_keep == 0:
                    continue
                vals = vals[:, keep]
            else:
                n_keep = n_t
            db = 10.0 * np.log10(np.maximum(vals, 1e-30))
            sum_p[ci] += db.sum(axis=-1)
            sumsq_p[ci] += np.square(db).sum(axis=-1)
            count_p[ci] += n_keep
        total += n_t
        n_segments += 1

    for b, sub in spans.groupby('block', sort=False):
        source_blocks.append(b)
        bad = bad_by_block.get(b, {})
        n_bad_thresh_spans += sum(len(iv) for iv in bad.values())
        tfr = tfr_by_block.get(b)
        if tfr is not None:
            t_tfr = np.asarray(tfr.times, dtype=float)
            names = list(tfr.ch_names)
            for _, row in sub.iterrows():
                onset, end = float(row['onset']), float(row['end'])
                idx = np.flatnonzero((t_tfr >= onset) & (t_tfr <= end))
                if len(idx) == 0:
                    continue
                accumulate(tfr.data[:, :, idx], t_tfr[idx], names, bad)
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
                idx = np.flatnonzero((seg_times >= onset) & (seg_times <= end))
                if len(idx) == 0:
                    continue
                accumulate(power[:, :, idx], seg_times[idx], seg.ch_names, bad)
        finally:
            reader.close()

    if total == 0:
        raise ValueError(f'No Static TFR samples found in session blocks {blocks}')
    empty = [ch_names[i] for i in np.flatnonzero(count_p == 0)]
    if empty:
        raise ValueError(
            'No valid Static TFR samples left for channel(s): ' + ', '.join(empty))
    mean = sum_p / count_p[:, None]
    var = sumsq_p / count_p[:, None] - mean ** 2
    std = np.sqrt(np.maximum(var, 1e-12))
    return {'mean': mean, 'std': std, 'n_samples': total,
            'ch_names': list(ch_names), 'source_blocks': source_blocks,
            'n_segments': n_segments,
            'exclude_bad_thresh': bool(exclude_bad_thresh),
            'n_bad_thresh_spans': int(n_bad_thresh_spans),
            'n_excluded_samples': int(n_excluded_samples)}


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
    (channel, frequency) dB z-score, excluding each channel's ``bad_thresh``
    spans from its baseline samples; each block's normalized TFR is saved as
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
            'exclude_bad_thresh': bool(baseline['exclude_bad_thresh']),
            'n_bad_thresh_spans': int(baseline['n_bad_thresh_spans']),
            'n_excluded_samples': int(baseline['n_excluded_samples']),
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
                   baseline: dict | None = None,
                   normalized: bool = False):
    """Slice a TFR into (frames, channels, freqs, time bins) and normalize.

    Returns the MNE features object and its float32 data array. When
    ``normalized`` is False the Static baseline is applied per (channel,
    frequency) after the dB conversion done inside ``slice_features``. When
    ``normalized`` is True the TFR is already a saved dB z-score map.
    """
    t0, t1 = time_range
    time_step = (t1 - t0) / n_time_bins
    features = slice_features(tfr, time_range=(t0, t1), time_step=time_step,
                              normalized=normalized)
    X = features.data
    if X.dtype != np.float32:
        X = X.astype(np.float32, copy=False)
    if baseline is not None:
        if normalized:
            raise ValueError('baseline must be None when normalized=True')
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
