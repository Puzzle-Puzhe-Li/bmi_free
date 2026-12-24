"""Preprocessing helpers shared across the pipeline."""
import numpy as np
import mne

from bmi_free.io import import_elec_loc


def bilateral_reref(raw):
    """
    Bilateral average re-referencing: average-reference the left-hemisphere
    (channels containing 'L') and right-hemisphere (channels containing 'R')
    channels separately.

    Parameters
    ----------
    raw : mne.io.Raw
        Raw ECoG data, whose channel names must contain 'L' or 'R' to
        distinguish the two hemispheres.

    Returns
    -------
    mne.io.Raw
        Re-referenced data, with the left and right hemispheres each
        referenced to their own average. The channel order of the input is
        preserved.
    """
    raw1 = raw.copy().pick([ch for ch in raw.ch_names if 'L' in ch])
    raw1.set_eeg_reference('average', verbose=False)
    raw2 = raw.copy().pick([ch for ch in raw.ch_names if 'R' in ch])
    raw2.set_eeg_reference('average', verbose=False)

    return raw1.add_channels([raw2]).reorder_channels(raw.ch_names)


def laplace_reref(raw):
    """
    Neighbor (Laplacian) re-referencing: subtract the mean of each channel's
    neighbor list from the shared elec_loc table.

    Parameters
    ----------
    raw : mne.io.Raw
        Raw ECoG data whose channel names match the elec_loc labels.

    Returns
    -------
    mne.io.Raw
        Re-referenced data. Channels without a neighbor entry are unchanged.
    """
    df = import_elec_loc()
    labels = {str(label).strip().upper(): label for label in df.index}
    picks = {str(ch).strip().upper(): i for i, ch in enumerate(raw.ch_names)}

    source = raw.get_data()
    data = source.copy()
    for name, i in picks.items():
        label = labels.get(name)
        if label is None:
            continue
        references = df.at[label, 'reference']
        if not isinstance(references, str):
            continue
        idx = [picks[r] for r in (r.strip().upper() for r in references.split())
               if r in picks]
        if idx:
            data[i] = source[i] - source[idx].mean(axis=0)

    return mne.io.RawArray(data, raw.info, copy=None, verbose=False)


def rereference(raw, mode):
    """
    Re-reference Raw ECoG data.

    Parameters
    ----------
    raw : mne.io.Raw
        Raw ECoG data.
    mode : {'global', 'bilateral', 'neighbor'}
        'global'    common average reference over all channels.
        'bilateral' each hemisphere referenced to its own average.
        'neighbor'  each channel referenced to its neighbor mean.

    Returns
    -------
    mne.io.Raw
        Re-referenced data, in the channel order of the input.
    """
    if mode == 'global':
        return raw.copy().set_eeg_reference('average', verbose=False)
    if mode == 'bilateral':
        return bilateral_reref(raw)
    if mode == 'neighbor':
        return laplace_reref(raw)
    raise ValueError(f"unknown reference mode: {mode}")


def rereference_array(data, names, sfreq, mode):
    """
    Apply a Raw-based re-reference to a (n_channels, n_samples) µV array.

    The array is wrapped into an in-memory EEG Raw, re-referenced with
    `rereference`, and converted back to a float32 µV array in the original
    channel order.

    Parameters
    ----------
    data : numpy.ndarray
        ECoG signal in µV, shape (n_channels, n_samples).
    names : list of str
        Channel names aligned with the rows of data.
    sfreq : float
        Sampling rate (Hz).
    mode : {'global', 'bilateral', 'neighbor'}
        Reference mode, see `rereference`.

    Returns
    -------
    numpy.ndarray
        Re-referenced signal (float32, µV), same shape as data.
    """
    ch_names = [str(name).strip() for name in names]
    info = mne.create_info(ch_names, float(sfreq), ch_types='eeg', verbose=False)

    values = np.array(data, dtype=np.float64)
    values *= 1e-6                                   # µV -> V for the Raw object
    raw = mne.io.RawArray(values, info, copy=None, verbose=False)

    raw = rereference(raw, mode)
    if raw.ch_names != ch_names:
        raw.reorder_channels(ch_names)
    out = raw.get_data()
    out *= 1e6                                       # V -> µV
    return out.astype(np.float32)


def _data_picks(raw):
    """Indices of the data channels (everything except stim channels)."""
    picks = [i for i, t in enumerate(raw.get_channel_types()) if t != 'stim']
    if not picks:
        picks = list(range(len(raw.ch_names)))
    return picks


def _blink_bandpass(sig, sfreq):
    """1-10 Hz band-pass used to score blinks (the filter of ``find_eog_events``)."""
    return mne.filter.filter_data(
        sig, sfreq, 1.0, 10.0, filter_length='10s',
        l_trans_bandwidth=0.5, h_trans_bandwidth=0.5,
        phase='zero-double', fir_window='hann', fir_design='firwin2',
        verbose=False)


def _mad_thresh(filt, n_std=3.0):
    """Robust blink-detection threshold from a band-passed blink signal.

    ``find_eog_events`` defaults its threshold to ``(max - min) / 4`` of the
    filtered signal, which a single large artifact can inflate.  Instead, use a
    median-absolute-deviation estimate so the threshold tracks the baseline
    noise rather than the outliers.
    """
    med = float(np.median(filt))
    mad = float(np.median(np.abs(filt - med)))
    return max(n_std * 1.4826 * mad, 1e-12)


def prepare_for_ica(raw, progress=None):
    """
    Apply the preprocessing the ICA is fitted on, in place: 1 Hz high-pass
    filter and common-average re-reference.

    The same preprocessing must be applied before projecting an ICA onto a
    recording, so both the fit (`preprocess_ica_raw`) and the component removal
    (`preprocess_ecog`) call this function.

    Parameters
    ----------
    raw : mne.io.Raw
        Raw data. Data channels are every channel except stim channels.
        Filtered and re-referenced in place.
    progress : callable | None
        Optional callback ``progress(message: str)`` invoked at each stage.

    Returns
    -------
    mne.io.Raw
        The preprocessed raw (same object as the input).
    """
    picks = _data_picks(raw)

    if progress is not None:
        progress("高通滤波…")
    raw.filter(l_freq=1.0, h_freq=None, picks=picks, verbose='ERROR')

    if progress is not None:
        progress("全局平均参考…")
    raw.set_eeg_reference('average', verbose='ERROR')
    return raw


def preprocess_ica_raw(raw, progress=None):
    """
    Preprocess one raw recording for ICA: high-pass filter and common-average
    re-reference (see `prepare_for_ica`).

    Parameters
    ----------
    raw : mne.io.Raw
        Raw data. Data channels are every channel except stim channels.
    progress : callable | None
        Optional callback ``progress(message: str)`` invoked at each long stage.

    Returns
    -------
    mne.io.Raw
        The preprocessed copy, at the sampling rate of the input.
    """
    return prepare_for_ica(raw.copy().load_data(verbose='ERROR'), progress)


def preprocess_ecog(raw, l_freq=1.0, h_freq=None, notch=None, ica=None,
                    exclude=None, reref=None, progress=None):
    """
    Run the full ECoG preprocessing chain on a raw recording.

    The chain is filter → ICA component removal → re-reference, applied in
    this order on a copy that keeps every sample of the input, so the result
    stays on the same timeline as the raw acquisition (no cropping, no
    resampling).

    The ICA is fitted on `prepare_for_ica` output (1 Hz high-pass plus a
    common-average reference), so step 2 re-applies that preprocessing before
    projecting the data; the extra average reference does not bias the final
    re-reference, because every re-reference subtracts a channel-wise mean and
    a common offset cancels out.

    Parameters
    ----------
    raw : mne.io.Raw
        Raw ECoG recording. Data channels are every channel except stim
        channels; other channel types are left untouched.
    l_freq : float | None
        High-pass cutoff (Hz). ``None`` or 0 disables the high-pass.
    h_freq : float | None
        Low-pass cutoff (Hz). ``None`` or 0 disables the low-pass.
    notch : float | list of float | None
        Line-noise frequencies (Hz) removed with a notch filter; ``None``
        disables it.
    ica : mne.preprocessing.ICA | None
        ICA fitted on this recording, used to remove artefacts.
    exclude : list of int | None
        Components to remove. Step 2 is skipped when it is empty or when
        ``ica`` is ``None``.
    reref : {'global', 'bilateral', 'neighbor'} | None
        Re-reference mode (see `rereference`); ``None`` keeps the reference.
    progress : callable | None
        Optional callback ``progress(message: str)`` invoked at each stage.

    Returns
    -------
    mne.io.Raw
        The preprocessed recording, in the channel order of the input.
    """
    raw = raw.copy().load_data(verbose='ERROR')
    picks = _data_picks(raw)
    l_freq = float(l_freq) if l_freq else None
    h_freq = float(h_freq) if h_freq else None

    if l_freq is not None or h_freq is not None:
        if progress is not None:
            progress('滤波…')
        raw.filter(l_freq=l_freq, h_freq=h_freq, picks=picks, verbose='ERROR')

    if notch:
        if progress is not None:
            progress('工频陷波…')
        raw.notch_filter(np.atleast_1d(notch), picks=picks, verbose='ERROR')

    if ica is not None and exclude:
        if progress is not None:
            progress('去除 IC 成分…')
        raw = prepare_for_ica(raw)
        ica = ica.copy()
        ica.exclude = sorted({int(i) for i in exclude})
        raw = ica.apply(raw, verbose='ERROR')

    if reref:
        if progress is not None:
            progress('重参考…')
        raw = rereference(raw, reref)
    return raw


def annotate_ica_segments(raw, segment='muscle', window_start=None,
                          window_duration=1800.0, muscle_threshold=4.0,
                          muscle_freq=(110.0, 140.0), window_start_fallback=0.0,
                          progress=None, bad_spans=None):
    """
    Annotate the samples of a preprocessed raw that must be excluded from an
    ICA fit.

    All segments first restrict the fit to the analysis window
    ``[window_start, window_start + window_duration]`` (everything outside is
    annotated as bad). Within that window, the segment choice adds further
    rejection:

    - ``'muscle'`` : additionally annotate muscle artifacts (``BAD_muscle``)
      with MNE's ``annotate_muscle_zscore`` and fit only the no-bad samples.
    - ``'clean'``  : fit the window samples that carry no 'bad' annotation
      already present on the raw object or in ``bad_spans``.
    - ``'sample'`` : fit the whole analysis window (no additional rejection).

    Parameters
    ----------
    raw : mne.io.Raw
        Preprocessed raw data, see `preprocess_ica_raw`. Annotations are added
        in place.
    segment : {'muscle', 'clean', 'sample'}
        Which portion of the analysis window to fit on (see above).
    window_start : float | None
        Start of the analysis window (seconds, relative to the raw's first
        sample). If ``None``, ``window_start_fallback`` is used.
    window_duration : float
        Length of the analysis window (seconds).
    muscle_threshold : float
        Z-score threshold for the muscle-artifact detector.
    muscle_freq : tuple
        (low, high) band-pass frequencies (Hz) for muscle-artifact scoring.
    window_start_fallback : float
        Window start (seconds) used when ``window_start`` is ``None``.
    progress : callable | None
        Optional callback ``progress(message: str)`` invoked at each long stage.
    bad_spans : list of (float, float) | None
        Bad segments of the block (seconds, relative to the raw's first
        sample), typically read from the block's ECoG annotation table. They
        are annotated as ``bad_ecog`` so ``'clean'`` leaves them out.

    Returns
    -------
    mne.io.Raw
        The annotated raw (same object as the input).
    """
    ws = window_start_fallback if window_start is None else window_start
    ws = float(ws)
    sfreq = raw.info['sfreq']
    dur = raw.n_times / sfreq
    spans = []
    if ws > 0:
        spans.append((0.0, ws))
    end = ws + window_duration
    if end < dur:
        spans.append((end, dur - end))
    bad = []
    for a, b in (bad_spans or []):
        a, b = max(float(a), 0.0), min(float(b), dur)
        if b > a:
            bad.append((a, b))
    rows = ([(s, d, 'bad_segment') for s, d in spans]
            + [(s, e - s, 'bad_ecog') for s, e in bad])
    if bad and progress is not None:
        progress(f"标记 {len(bad)} 个 bad 段（共 {sum(e - s for s, e in bad):.1f} s）")
    if rows:
        annot = mne.Annotations(
            onset=[r[0] for r in rows], duration=[r[1] for r in rows],
            description=[r[2] for r in rows],
            orig_time=raw.info.get('meas_date', None))
        raw.set_annotations(raw.annotations + annot)

    # Within the analysis window, apply the segment-specific additional rejection.
    if segment == 'muscle':
        ch_types = raw.get_channel_types()
        ch_type = 'eeg' if 'eeg' in ch_types else None
        if progress is not None:
            progress("标注肌肉伪迹…")
        annot_muscle, _ = mne.preprocessing.annotate_muscle_zscore(
            raw, threshold=muscle_threshold, ch_type=ch_type,
            min_length_good=0.1, filter_freq=muscle_freq)
        raw.set_annotations(raw.annotations + annot_muscle)
    # 'clean': rely on the bad annotations already present (plus the sample-window ones).
    # 'sample': no additional rejection beyond the sample window.
    return raw


def _bad_sample_mask(raw):
    """Boolean mask of the samples covered by a 'bad' annotation."""
    sfreq = raw.info['sfreq']
    bad = np.zeros(raw.n_times, dtype=bool)
    for onset, duration, description in zip(
            raw.annotations.onset, raw.annotations.duration,
            raw.annotations.description):
        if 'bad' not in str(description).lower():
            continue
        start = max(int(round(float(onset) * sfreq)), 0)
        stop = min(int(round((float(onset) + float(duration)) * sfreq)),
                   raw.n_times)
        if stop > start:
            bad[start:stop] = True
    return bad


def _ica_fit_samples(raw, fit_sfreq=None):
    """Good samples of the data channels of an annotated raw, at the fit rate.

    Returns
    -------
    data : numpy.ndarray
        (n_channels, n_samples) array of the samples no 'bad' annotation
        covers, at ``fit_sfreq`` (the input rate when no downsampling applies).
        Only data channels (every channel except stim channels) are kept.
    sfreq : float
        Sampling rate of ``data``.
    ch_types : list of str
        Channel types, aligned with the rows of ``data``.
    """
    if fit_sfreq is not None and raw.info['sfreq'] > fit_sfreq:
        raw = raw.copy().resample(fit_sfreq, verbose='ERROR')
    picks = _data_picks(raw)
    good = ~_bad_sample_mask(raw)
    types = raw.get_channel_types()
    return raw.get_data(picks=picks)[:, good], float(raw.info['sfreq']), \
        [types[i] for i in picks]


def prepare_ica(raw, n_components=10, seed=0, segment='muscle',
                window_start=None, window_duration=1800.0,
                muscle_threshold=4.0, muscle_freq=(110.0, 140.0),
                progress=None, fit_sfreq=None, bad_spans=None):
    """
    Fit an ICA on the raw data restricted to ``segment``.

    See `annotate_ica_segments` for how ``segment`` restricts the fit, and
    `prepare_ica_session` to fit one ICA shared by several blocks of a
    session.

    Parameters
    ----------
    raw : mne.io.Raw
        Raw data. Data channels are every channel except stim channels.
    n_components : int
        Number of ICA components to fit.
    seed : int
        Random seed for the ICA.
    segment : {'muscle', 'clean', 'sample'}
        Which portion of the analysis window to fit on.
    window_start : float | None
        Start of the analysis window (seconds, relative to the raw's first
        sample). If ``None``, 0.
    window_duration : float
        Length of the analysis window (seconds).
    muscle_threshold : float
        Z-score threshold for the muscle-artifact detector.
    muscle_freq : tuple
        (low, high) band-pass frequencies (Hz) for muscle-artifact scoring.
    progress : callable | None
        Optional callback ``progress(message: str)`` invoked at each long stage.
    fit_sfreq : float | None
        If set and above the raw sampling rate, downsample a copy for the ICA
        fit only (the returned ``raw`` keeps its original rate). Speeds up the
        fit at negligible cost for low-frequency artifact components.
    bad_spans : list of (float, float) | None
        The block's bad segments (seconds, relative to the raw's first sample),
        left out of a ``'clean'`` fit.

    Returns
    -------
    ica : mne.preprocessing.ICA
        The fitted ICA.
    raw : mne.io.Raw
        The (possibly annotated) raw copy the ICA was fitted on.
    """
    raw = preprocess_ica_raw(raw, progress=progress)
    raw = annotate_ica_segments(
        raw, segment=segment, window_start=window_start,
        window_duration=window_duration, muscle_threshold=muscle_threshold,
        muscle_freq=muscle_freq, progress=progress, bad_spans=bad_spans)
    picks = _data_picks(raw)

    fit_raw = raw
    if fit_sfreq is not None and raw.info['sfreq'] > fit_sfreq:
        if progress is not None:
            progress("降采样以加速拟合…")
        fit_raw = raw.copy().resample(fit_sfreq, verbose='ERROR')
    if progress is not None:
        progress("ICA 拟合中…")
    ica = mne.preprocessing.ICA(n_components=n_components, random_state=seed)
    ica.fit(fit_raw, picks=picks, reject_by_annotation=True)
    return ica, raw


def prepare_ica_session(raw_paths, window_starts=None, n_components=10, seed=0,
                        segment='muscle', window_duration=1800.0,
                        muscle_threshold=4.0, muscle_freq=(110.0, 140.0),
                        fit_sfreq=None, window_start_fallback=0.0,
                        window_durations=None, progress=None, bad_spans=None):
    """
    Fit one ICA shared by all blocks of a session.

    The blocks are read one at a time: each recording is preprocessed and
    reduced to its good samples at the fit sampling rate before the next one
    is opened, so only a single recording is held in memory. The parts of all
    blocks are then concatenated into one virtual recording for a single fit.

    Parameters
    ----------
    raw_paths : dict
        Block id -> raw BDF path, in the order the blocks are fitted.
    window_starts : dict | None
        Block id -> analysis window start (seconds, relative to the block's
        first sample). A missing or ``None`` entry falls back to
        ``window_start_fallback``.
    n_components : int
        Number of ICA components to fit.
    seed : int
        Random seed for the ICA.
    segment, window_duration, muscle_threshold, muscle_freq
        See `annotate_ica_segments`. ``window_duration`` is used for every
        block that has no entry in ``window_durations``.
    fit_sfreq : float | None
        If set and above the blocks' sampling rate, each block is downsampled
        for the fit only.
    window_start_fallback : float
        Window start (seconds) used when no other source provides one.
    window_durations : dict | None
        Block id -> analysis window length (seconds), overriding
        ``window_duration`` for that block.
    bad_spans : dict | None
        Block id -> bad segments (seconds, relative to that block's first
        sample), left out of a ``'clean'`` fit.
    progress : callable | None
        Optional callback ``progress(message: str)`` invoked at each long stage.

    Returns
    -------
    ica : mne.preprocessing.ICA
        The fitted ICA, shared by every block of the session.
    """
    blocks = list(raw_paths)
    if not blocks:
        raise ValueError('prepare_ica_session: no block to fit')
    window_starts = window_starts or {}
    window_durations = window_durations or {}

    parts, sfreq, ch_names, ch_types = [], None, None, None
    for block in blocks:
        if progress is not None:
            progress(f"读取 {block} 的原始 BDF…")
        raw = mne.io.read_raw_bdf(str(raw_paths[block]), preload=False,
                                  verbose='ERROR')
        raw = preprocess_ica_raw(raw, progress=progress)
        raw = annotate_ica_segments(
            raw, segment=segment, window_start=window_starts.get(block),
            window_duration=window_durations.get(block, window_duration),
            muscle_threshold=muscle_threshold,
            muscle_freq=muscle_freq,
            window_start_fallback=window_start_fallback, progress=progress,
            bad_spans=(bad_spans or {}).get(block))

        data_names = [raw.ch_names[i] for i in _data_picks(raw)]
        if ch_names is None:
            ch_names = data_names
        elif data_names != ch_names:
            raise ValueError(f'block {block} has different data channels than '
                             f'block {blocks[0]}')
        part, block_sfreq, block_types = _ica_fit_samples(raw, fit_sfreq)
        if sfreq is None:
            sfreq, ch_types = block_sfreq, block_types
        elif block_sfreq != sfreq:
            raise ValueError(f'block {block} has a different sampling rate '
                             f'({block_sfreq:g} vs {sfreq:g} Hz)')
        if part.shape[1] == 0:
            raise ValueError(f'block {block} has no sample left for the ICA fit')
        parts.append(part)
        del raw

    if progress is not None:
        progress("ICA 拟合中…")
    info = mne.create_info(ch_names, sfreq, ch_types=ch_types, verbose=False)
    fit_raw = mne.io.RawArray(np.concatenate(parts, axis=1), info,
                              copy=None, verbose=False)
    ica = mne.preprocessing.ICA(n_components=n_components, random_state=seed)
    ica.fit(fit_raw, picks=_data_picks(fit_raw))
    return ica


def find_blink_time_from_component(ica, raw, blink_ic, t_origin=0.0,
                                   thresh=None):
    """
    Detect blink times from a single ICA component's source.

    Applies the ICA to the whole recording, runs MNE's ``find_eog_events`` on
    the chosen component and returns the blink times on the ECoG timeline.

    Parameters
    ----------
    ica : mne.preprocessing.ICA
        Fitted ICA.
    raw : mne.io.Raw
        Raw data the ICA was fitted on (used to compute the sources).
    blink_ic : str
        Channel name of the blink component (e.g. ``'ICA009'``).
    t_origin : float
        Time origin (seconds, relative to the raw's first sample) subtracted
        from the returned blink times. Keep 0 to return times on the ECoG
        timeline (origin = first sample).
    thresh : float | None
        Detection threshold for ``peak_finder``. If ``None``, a robust
        MAD-based estimate of the 1-10 Hz filtered signal is used.

    Returns
    -------
    np.ndarray
        Sorted blink times in seconds, measured from ``t_origin``.
    """
    sources = ica.get_sources(raw)
    return find_blink_time_from_sources(sources, blink_ic, t_origin, thresh)


def find_blink_time_from_sources(sources, blink_ic, t_origin=0.0,
                                 thresh=None, polarity='auto'):
    """Detect blink times from an already-computed ICA sources object.

    Equivalent to ``find_blink_time_from_component`` but takes the ICA sources
    directly (for example read back from the exported sources BDF) instead of
    recomputing them from a fitted ICA and a raw recording.

    Bad segments already annotated on ``sources`` are left out of the
    detection: the signal is read with ``reject_by_annotation='omit'``, so
    neither the threshold, nor the polarity, nor the events are biased by them.

    ``find_eog_events`` fixes the blink polarity once, from the larger of
    |max| and |min| of the filtered trace, and then searches peaks of that
    polarity only. A single large artifact of the opposite sign can therefore
    flip the whole recording to the wrong polarity and hide the real blinks.
    This function decides the polarity itself and calls MNE's ``peak_finder``
    -- the peak search that ``find_eog_events`` uses internally -- with that
    ``extrema``, keeping the same 1-10 Hz filter and threshold.

    Parameters
    ----------
    sources : mne.io.Raw
        ICA sources, one channel per component.
    blink_ic : str
        Channel name of the blink component (e.g. ``'ICA009'``).
    t_origin : float
        Time origin (seconds, relative to the first sample) subtracted from the
        returned blink times. Keep 0 to return times on the ECoG timeline.
    thresh : float | None
        Detection threshold for ``peak_finder``. If ``None``, a robust
        MAD-based estimate of the 1-10 Hz filtered signal is used.
    polarity : {'auto', 'positive', 'negative'}
        Polarity of the blink peaks. ``'auto'`` takes the larger robust tail
        (0.5 and 99.5 percentiles) of the filtered blink signal, which ignores
        isolated artifacts.

    Returns
    -------
    np.ndarray
        Sorted blink times in seconds, measured from ``t_origin``.
    """
    sfreq = sources.info['sfreq']
    first_samp = sources.first_samp

    sig, times = sources.get_data(picks=blink_ic, reject_by_annotation='omit',
                                  return_times=True)
    filt = _blink_bandpass(sig[0], sfreq)
    th = _mad_thresh(filt) if thresh is None else float(thresh)

    lo, hi = np.percentile(filt, [0.5, 99.5])
    if polarity == 'positive':
        want = 1
    elif polarity == 'negative':
        want = -1
    elif polarity == 'auto':
        want = 1 if abs(hi) >= abs(lo) else -1
    else:
        raise ValueError(f"unknown blink polarity: {polarity}")

    peaks, _ = mne.preprocessing.peak_finder(filt, th, extrema=want,
                                             verbose='ERROR')
    samples = np.round(times[peaks] * sfreq + first_samp).astype(int)
    blink = (samples - first_samp) / sfreq
    return np.sort(blink - float(t_origin))