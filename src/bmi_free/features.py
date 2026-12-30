"""
features.py
-----------
Time-frequency representation (TFR) utilities + feature slicing.

Public functions
----------------
compute_tfr(raw, freqs, method, **kwargs)  →  mne.time_frequency.RawTFRArray
slice_features(tfr, annots, ...)           →  Features
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Literal

import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
import pickle

from bmi_free.annot import (ANNOT_KIND_ECOG, ANNOT_KIND_INVOL,
                            ANNOT_KIND_MISS, get_annots_path,
                            get_video_recording)
from bmi_free.io import import_ecog_prep, import_fps, import_annots
from bmi_free.utils import select_epoch, shuffle

import mne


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
        df_inv = import_annots(get_annots_path(block, ANNOT_KIND_INVOL),
                               type='involvement', subset=['Static'])
        tfr_rest = []
        for _, row in df_inv.iterrows():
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

def select_coors(block, keypoint, times, query=None, involvement=None):
    """
    Select valid coordinate frames based on missing annotations and
    involvement annotations.

    Parameters
    ----------
    block : str
        Block identifier.
    keypoint : str
        Keypoint name.
    times : numpy.ndarray
        Array of frame timestamps.
    query : str, optional
        Filter query expression for the missing-annotation table.
    involvement : str, optional
        If provided, keep only frames covered by that involvement annotation.

    Returns
    -------
    numpy.ndarray
        Index array of valid frames.
    """
    
    df_miss = import_annots(get_annots_path(block, ANNOT_KIND_MISS),
                            subset=['bad_miss'])
    df_miss = df_miss[df_miss['channel'] == keypoint]
    # times are counted from the video onset; annotation onsets are on the raw BDF timeline
    t_start, _ = get_video_recording(block)
    times = times + t_start

    annot_onset = df_miss['onset'].to_numpy(dtype=float)
    annot_end = annot_onset + df_miss['duration'].to_numpy(dtype=float)
    selection = select_epoch(times, times, annot_onset, annot_end)

    if involvement is not None:
        df_invol = import_annots(get_annots_path(block, ANNOT_KIND_INVOL),
                                 type='involvement', subset=[involvement])
        annot_onset = df_invol['onset'].to_numpy(dtype=float)
        annot_end = annot_onset + df_invol['duration'].to_numpy(dtype=float) 
        selection2 = select_epoch(times, times, annot_onset, annot_end, remove_annot=False) 
        selection = np.intersect1d(selection, selection2)      
    return selection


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