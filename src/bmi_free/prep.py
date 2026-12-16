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
        referenced to their own average.
    """
    raw1 = raw.copy().pick_channels([ch for ch in raw.ch_names if 'L' in ch])
    raw1.set_eeg_reference('average')
    raw2 = raw.copy().pick_channels([ch for ch in raw.ch_names if 'R' in ch])
    raw2.set_eeg_reference('average')

    raw = raw1.add_channels([raw2])
    return raw