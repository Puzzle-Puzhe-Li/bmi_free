"""Per-block annotation tables shared across the analysis pipeline.

Every row stores a time span on the block's raw acquisition (BDF) timeline:
``onset`` and ``duration`` are both in seconds measured from the first sample
of the raw BDF recording. This is the single workspace timeline; there is no
separate sample-window origin.

A block has one table per annotation family, all in ``<PROJ_DATA_DIR>/annots``
and all with the columns of `ANNOT_COLUMNS`:

``annots_<block>.csv``
    Curated annotations: ECoG bad segments, involvement, behavior.
``annots_sync_<block>.csv``
    Synchronization rows: the ``video_recording`` anchor and the blink events.
``annots_miss_<block>.csv``
    Per-keypoint tracking gaps (``bad_miss``), derived from the camera counts.
"""
import pandas as pd

from bmi_free.io import path_proj

ANNOT_COLUMNS = ['onset', 'duration', 'description', 'channel', 'type']

# Allowed values of the ``type`` column.
#
# ``config`` holds timeline anchors such as ``video_recording``. The remaining
# types group the data modality the annotation belongs to; an empty ``channel``
# means the row applies to every channel of its type.
ANNOT_TYPES = [
    'config',         # timeline anchors (description 'video_recording': onset/duration on the ECoG timeline)
    'ecog',           # ECoG bad segments / markers (description starts with 'bad')
    'ica',            # ICA blink markers (channel = component name, description = 'blink')
    'global_vel',     # global-velocity bad segments
    'local_vel',      # local-velocity bad segments
    'involvement',    # limb-involvement segments
    'behavior',       # behavior labels
]

# Table kinds of `get_annots_path`; ``None`` is the curated annotation table.
ANNOT_KIND_SYNC = 'sync'    # video_recording anchor + detected blink events
ANNOT_KIND_MISS = 'miss'    # per-keypoint tracking gaps

# Description used for the video-recording anchor row (type 'config').
VIDEO_RECORDING = 'video_recording'


def get_annots_path(block, kind=None):
    """
    Return the path of one annotation table of a block.

    The tables live in ``<PROJ_DATA_DIR>/annots``; the folder is created on
    demand.

    Parameters
    ----------
    block : str
        Block identifier, e.g. 'A00'.
    kind : str, optional
        Table kind: ``None`` for the curated table, `ANNOT_KIND_SYNC` or
        `ANNOT_KIND_MISS`.

    Returns
    -------
    pathlib.Path
        Path to the annotation table.
    """
    folder = path_proj / 'annots'
    folder.mkdir(parents=True, exist_ok=True)
    stem = f'annots_{kind}_{block}' if kind else f'annots_{block}'
    return folder / f'{stem}.csv'


def read_annots(block, kind=None):
    """
    Read one annotation table of a block.

    The table has the columns ``onset``, ``duration``, ``description``,
    ``channel`` and ``type``. ``onset`` and ``duration`` are in seconds on the
    block's raw acquisition (BDF) timeline, whose origin is the first sample of
    the recording. ``type`` is one of `ANNOT_TYPES`, and an empty ``channel``
    means that the row applies to every channel of its type.

    Parameters
    ----------
    block : str
        Block identifier, e.g. 'A00'.
    kind : str, optional
        Table kind, see `get_annots_path`.

    Returns
    -------
    pandas.DataFrame
        The annotation table, empty (but with the columns) when the file does
        not exist yet.
    """
    path = get_annots_path(block, kind)
    if not path.exists():
        return pd.DataFrame(columns=ANNOT_COLUMNS)
    df = pd.read_csv(path, encoding='utf-8-sig', keep_default_na=False, dtype=str)
    df = df.reindex(columns=ANNOT_COLUMNS).fillna('')
    df['onset'] = pd.to_numeric(df['onset'], errors='coerce')
    df['duration'] = pd.to_numeric(df['duration'], errors='coerce')
    return df.sort_values(['onset', 'type', 'description', 'channel'],
                          na_position='last').reset_index(drop=True)


def write_annots(block, df, kind=None):
    """
    Write one annotation table of a block, sorted by onset.

    Parameters
    ----------
    block : str
        Block identifier, e.g. 'A00'.
    df : pandas.DataFrame
        Table with the columns of `ANNOT_COLUMNS`.
    kind : str, optional
        Table kind, see `get_annots_path`.
    """
    out = df.reindex(columns=ANNOT_COLUMNS).copy()
    out = out.sort_values(['onset', 'type', 'description', 'channel'])
    out.to_csv(get_annots_path(block, kind), index=False, encoding='utf-8-sig')


def _upsert_row(block, type_, description, onset, duration=0.0, channel='',
                kind=None):
    """Replace the single ``(type, description)`` row and write the table back."""
    df = read_annots(block, kind)
    keep = ~((df['type'] == type_) & (df['description'] == description))
    row = pd.DataFrame([{'onset': float(onset), 'duration': float(duration),
                         'description': str(description), 'channel': str(channel),
                         'type': type_}])
    write_annots(block, pd.concat([df[keep], row], ignore_index=True), kind)


def _get_row(block, type_, description, kind=None):
    """Return (onset, duration) of the ``(type, description)`` row, or (None, None)."""
    df = read_annots(block, kind)
    rows = df[(df['type'] == type_) & (df['description'] == description)]
    if rows.empty:
        return None, None
    row = rows.iloc[0]
    onset = float(row['onset']) if pd.notna(row['onset']) else None
    duration = float(row['duration']) if pd.notna(row['duration']) else None
    return onset, duration


def get_video_recording(block):
    """
    Return (onset, duration) of the video recording on the ECoG timeline.

    ``onset`` is where video frame 0 falls on the block's raw acquisition (BDF)
    timeline; ``duration`` is the length of the video recording in seconds.
    Returns ``(None, None)`` when the block has no ``video_recording`` row.

    The anchor lives in the sync table (`ANNOT_KIND_SYNC`).
    """
    return _get_row(block, 'config', VIDEO_RECORDING, ANNOT_KIND_SYNC)


def set_video_recording(block, onset, duration):
    """
    Persist the video-recording anchor to the sync table.

    Parameters
    ----------
    block : str
        Block identifier.
    onset : float
        Video time zero on the raw acquisition (BDF) timeline (seconds).
    duration : float
        Length of the video recording (seconds).
    """
    _upsert_row(block, 'config', VIDEO_RECORDING, onset, duration=float(duration),
                kind=ANNOT_KIND_SYNC)


def get_bad_spans(block):
    """
    Bad ECoG segments of a block from the curated annotation table.

    Rows of type ``'ecog'`` whose description starts with ``'bad'``
    (``bad_motion``, ``bad_unknown``, ...) are used.

    Parameters
    ----------
    block : str
        Block identifier, e.g. 'A00'.

    Returns
    -------
    list of tuple
        Sorted (start, stop) spans in seconds on the block's raw acquisition
        (BDF) timeline.
    """
    df = read_annots(block)
    is_bad = (df['type'] == 'ecog') & df['description'].str.startswith('bad')
    bad = df[is_bad]
    spans = [(float(o), float(o + d))
             for o, d in zip(bad['onset'], bad['duration'])
             if pd.notna(o) and pd.notna(d)]
    return sorted(spans)


def get_blink_times(block):
    """
    Blink event onsets of a block from the sync table.

    Rows of type ``'ica'`` with description ``'blink'`` are used; their
    ``channel`` holds the blink component name.

    Parameters
    ----------
    block : str
        Block identifier, e.g. 'A00'.

    Returns
    -------
    numpy.ndarray
        Sorted blink onsets in seconds on the block's raw acquisition (BDF)
        timeline.
    """
    df = read_annots(block, ANNOT_KIND_SYNC)
    mask = (df['type'] == 'ica') & (df['description'] == 'blink')
    return df.loc[mask, 'onset'].dropna().sort_values().to_numpy(dtype=float)


def get_blink_ic(block):
    """
    Blink component name recorded in the sync table, or ``None``.

    Falls back to the ``channel`` of the ``'blink'`` rows when the component
    name is not available from the ICA fif.
    """
    df = read_annots(block, ANNOT_KIND_SYNC)
    mask = (df['type'] == 'ica') & (df['description'] == 'blink') & (df['channel'] != '')
    if mask.any():
        return str(df.loc[mask, 'channel'].iloc[0])
    return None


def set_blink_times(block, times, ic_name):
    """
    Replace the blink rows of a block in the sync table.

    Parameters
    ----------
    block : str
        Block identifier.
    times : array-like
        Blink onsets in seconds on the raw acquisition (BDF) timeline.
    ic_name : str
        Name of the blink component that produced these onsets.
    """
    df = read_annots(block, ANNOT_KIND_SYNC)
    keep = ~((df['type'] == 'ica') & (df['description'] == 'blink'))
    rows = pd.DataFrame([{'onset': float(t), 'duration': 0.0, 'description': 'blink',
                          'channel': str(ic_name), 'type': 'ica'} for t in times])
    write_annots(block, pd.concat([df[keep], rows], ignore_index=True),
                 ANNOT_KIND_SYNC)
