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


def _sample_start_from_annotations(raw):
    """Onset (s, relative to the first sample) of the 'sample_start' annotation, or None."""
    key = 'sample_start'
    hits = [float(o) for o, d in zip(raw.annotations.onset, raw.annotations.description)
            if key in str(d).lower()]
    return min(hits) if hits else None


def _blink_thresh(sig, sfreq, n_std=3.0):
    """Robust blink-detection threshold.

    ``find_eog_events`` defaults its threshold to ``(max - min) / 4`` of the
    filtered EOG signal, which a single large artifact can inflate.  Instead,
    use a median-absolute-deviation estimate of the 1-10 Hz filtered signal so
    the threshold tracks the baseline noise rather than the outliers.
    """
    filt = mne.filter.filter_data(
        sig, sfreq, 1.0, 10.0, filter_length='10s',
        l_trans_bandwidth=0.5, h_trans_bandwidth=0.5,
        phase='zero-double', fir_window='hann', fir_design='firwin2',
        verbose=False)
    med = float(np.median(filt))
    mad = float(np.median(np.abs(filt - med)))
    return max(n_std * 1.4826 * mad, 1e-12)


def prepare_ica(raw, n_components=10, seed=0, segment='muscle',
                sample_start=None, sample_duration=1800.0,
                muscle_threshold=4.0, muscle_freq=(110.0, 140.0),
                progress=None, fit_sfreq=None):
    """
    Fit an ICA on the raw data restricted to ``segment``.

    All segments first restrict the fit to the sample window
    ``[sample_start, sample_start + sample_duration]`` (everything outside is
    annotated as bad). Within that window, the segment choice adds further
    rejection:

    - ``'muscle'`` : additionally annotate muscle artifacts (``BAD_muscle``)
      with MNE's ``annotate_muscle_zscore`` and fit only the no-bad samples.
    - ``'clean'``  : fit the sample-window samples that carry no 'bad'
      annotation already present on the raw object.
    - ``'sample'`` : fit the whole sample window (no additional rejection).

    Parameters
    ----------
    raw : mne.io.Raw
        Raw data. Data channels are every channel except stim channels.
    n_components : int
        Number of ICA components to fit.
    seed : int
        Random seed for the ICA.
    segment : {'muscle', 'clean', 'sample'}
        Which portion of the sample window to fit on (see above).
    sample_start : float | None
        Reference time (seconds, relative to the raw's first sample) of the
        sample window. If ``None``, it is looked up from the raw's
        ``sample_start`` annotation; if absent, 0.
    sample_duration : float
        Length of the sample window (seconds).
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

    Returns
    -------
    ica : mne.preprocessing.ICA
        The fitted ICA.
    raw : mne.io.Raw
        The (possibly annotated) raw copy the ICA was fitted on.
    """
    raw = raw.copy().load_data(verbose='ERROR')
    picks = _data_picks(raw)

    if progress is not None:
        progress("高通滤波…")
    raw.filter(l_freq=1.0, h_freq=None, picks=picks, verbose='ERROR')

    if progress is not None:
        progress("全局平均参考…")
    raw.set_eeg_reference('average', verbose='ERROR')

    # All segments first restrict the fit to the sample window: everything
    # outside [sample_start, sample_start + sample_duration] is bad.
    ss = sample_start
    if ss is None:
        ss = _sample_start_from_annotations(raw)
    ss = 0.0 if ss is None else float(ss)
    sfreq = raw.info['sfreq']
    dur = raw.n_times / sfreq
    spans = []
    if ss > 0:
        spans.append((0.0, ss))
    end = ss + sample_duration
    if end < dur:
        spans.append((end, dur - end))
    if spans:
        annot = mne.Annotations(
            onset=[s for s, _ in spans], duration=[d for _, d in spans],
            description=['bad_segment'] * len(spans),
            orig_time=raw.info.get('meas_date', None))
        raw.set_annotations(raw.annotations + annot)

    # Within the sample window, apply the segment-specific additional rejection.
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


def find_blink_time_from_component(ica, raw, blink_ic, sample_start=None,
                                   thresh=None):
    """
    Detect blink times from a single ICA component's source.

    Applies the ICA to the whole recording, runs MNE's ``find_eog_events`` on
    the chosen component and returns the blink times relative to
    ``sample_start``.

    Parameters
    ----------
    ica : mne.preprocessing.ICA
        Fitted ICA.
    raw : mne.io.Raw
        Raw data the ICA was fitted on (used to compute the sources).
    blink_ic : str
        Channel name of the blink component (e.g. ``'ICA009'``).
    sample_start : float | None
        Reference time (seconds, relative to the raw's first sample) from
        which the returned blink times are measured. If ``None``, it is looked
        up from the raw's ``sample_start`` annotation; if absent, 0.
    thresh : float | None
        Detection threshold for ``find_eog_events``. If ``None``, a robust
        MAD-based estimate of the 1-10 Hz filtered signal is used.

    Returns
    -------
    np.ndarray
        Sorted blink times in seconds, relative to ``sample_start``.
    """
    sources = ica.get_sources(raw)
    return find_blink_time_from_sources(sources, blink_ic, sample_start, thresh)


def find_blink_time_from_sources(sources, blink_ic, sample_start=None,
                                 thresh=None):
    """Detect blink times from an already-computed ICA sources object.

    Equivalent to ``find_blink_time_from_component`` but takes the ICA sources
    directly (for example read back from the exported sources BDF) instead of
    recomputing them from a fitted ICA and a raw recording.

    Parameters
    ----------
    sources : mne.io.Raw
        ICA sources, one channel per component.
    blink_ic : str
        Channel name of the blink component (e.g. ``'ICA009'``).
    sample_start : float | None
        Reference time (seconds, relative to the first sample) from which the
        returned blink times are measured. If ``None``, it is looked up from
        the ``sample_start`` annotation; if absent, 0.
    thresh : float | None
        Detection threshold for ``find_eog_events``. If ``None``, a robust
        MAD-based estimate of the 1-10 Hz filtered signal is used.

    Returns
    -------
    np.ndarray
        Sorted blink times in seconds, relative to ``sample_start``.
    """
    sfreq = sources.info['sfreq']
    first_samp = sources.first_samp

    sig = sources.get_data(picks=blink_ic)[0]
    th = _blink_thresh(sig, sfreq) if thresh is None else float(thresh)
    ev = mne.preprocessing.find_eog_events(
        sources, ch_name=blink_ic, reject_by_annotation=True,
        thresh=th, verbose='ERROR')
    times = (ev[:, 0].astype(float) - first_samp) / sfreq

    ss = sample_start
    if ss is None:
        ss = _sample_start_from_annotations(sources)
    ss = 0.0 if ss is None else float(ss)
    return np.sort(times - ss)