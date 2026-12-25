"""Per-block annotation tables shared across the analysis pipeline.

Every row stores a time span on the block's raw acquisition (BDF) timeline:
``onset`` and ``duration`` are both in seconds measured from the first sample
of the raw BDF recording. This is the single workspace timeline; there is no
separate sample-window origin.

A block has one table per annotation family, all in ``<PROJ_DATA_DIR>/annots``
and all with the columns of `ANNOT_COLUMNS`:

``annots_ecog_<block>.csv``
    ECoG bad segments (``type='ecog'``, description ``bad_motion``,
    ``bad_unknown`` or another ``bad*`` label).
``annots_invol_<block>.csv``
    Limb-involvement segments (``type='involvement'``, description holds the
    class: ``Static``, ``Partial-body`` or ``Whole-body``).
``annots_behav_<block>.csv``
    Behavior segments (``type='behavior'``, description holds the behavior
    class, e.g. ``Walking``).
``annots_jitter_<block>.csv``
    Manually marked tracking jitter (``type='tracking'``, description
    ``jitter``).
``annots_sync_<block>.csv``
    Synchronization rows: the ``video_recording`` anchor.
``annots_blink_<block>.csv``
    Detected blink events (``type='ica'``, description ``blink``, channel = the
    component that produced them). A local, rebuildable artifact: re-running the
    detection rewrites it whole, so it stays out of version control.
``annots_miss_<block>.csv``
    Per-keypoint tracking gaps (``bad_miss``), derived from the camera counts.
"""
import pandas as pd
from pathlib import Path

from bmi_free.io import path_proj

ANNOT_COLUMNS = ['onset', 'duration', 'description', 'channel', 'type']

# Allowed values of the ``type`` column.
#
# ``config`` holds timeline anchors such as ``video_recording``. The remaining
# types group the data modality the annotation belongs to; an empty ``channel``
# means the row applies to every channel of its type.
ANNOT_TYPES = [
    'config',         # timeline anchors (description 'video_recording': onset/duration on the ECoG timeline)
    'ecog',           # ECoG bad segments (description starts with 'bad')
    'ica',            # ICA blink markers (channel = component name, description = 'blink')
    'global_vel',     # global-velocity bad segments
    'local_vel',      # local-velocity bad segments
    'involvement',    # limb-involvement segments (description = class label)
    'tracking',       # manually marked tracking jitter
    'behavior',       # behavior labels
]

# Table kinds of `get_annots_path`, one per annotation family.
ANNOT_KIND_ECOG = 'ecog'      # ECoG bad segments
ANNOT_KIND_INVOL = 'invol'    # limb-involvement segments
ANNOT_KIND_BEHAV = 'behav'    # behavior segments
ANNOT_KIND_JITTER = 'jitter'  # manually marked tracking jitter
ANNOT_KIND_SYNC = 'sync'      # video_recording anchor
ANNOT_KIND_BLINK = 'blink'    # detected blink events (local, rebuildable)
ANNOT_KIND_MISS = 'miss'      # per-keypoint tracking gaps
ANNOT_KIND_KIN = 'kin'        # detected velocity peaks (type global_vel / local_vel)

ANNOT_KINDS = (ANNOT_KIND_ECOG, ANNOT_KIND_INVOL, ANNOT_KIND_BEHAV,
               ANNOT_KIND_JITTER, ANNOT_KIND_SYNC, ANNOT_KIND_BLINK,
               ANNOT_KIND_MISS, ANNOT_KIND_KIN)

# Description used for the video-recording anchor row (type 'config').
VIDEO_RECORDING = 'video_recording'


def get_annots_path(block, kind):
    """
    Return the path of one annotation table of a block.

    The tables live in ``<PROJ_DATA_DIR>/annots``; the folder is created on
    demand.

    Parameters
    ----------
    block : str
        Block identifier, e.g. 'A00'.
    kind : str
        Table kind, one of `ANNOT_KINDS`.

    Returns
    -------
    pathlib.Path
        Path to the annotation table.
    """
    if kind not in ANNOT_KINDS:
        raise ValueError(f'unknown annotation table kind: {kind!r}')
    folder = path_proj / 'annots'
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f'annots_{kind}_{block}.csv'


def read_table(path):
    """
    Read one annotation table file.

    Parameters
    ----------
    path : str or pathlib.Path
        Annotation table with the columns of `ANNOT_COLUMNS`.

    Returns
    -------
    pandas.DataFrame
        The table sorted by onset, empty (but with the columns) when the file
        does not exist.
    """
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=ANNOT_COLUMNS)
    df = pd.read_csv(path, encoding='utf-8-sig', keep_default_na=False, dtype=str)
    df = df.reindex(columns=ANNOT_COLUMNS).fillna('')
    df['onset'] = pd.to_numeric(df['onset'], errors='coerce')
    df['duration'] = pd.to_numeric(df['duration'], errors='coerce')
    return df.sort_values(['onset', 'type', 'description', 'channel'],
                          na_position='last').reset_index(drop=True)


def read_annots(block, kind):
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
    kind : str
        Table kind, see `get_annots_path`.

    Returns
    -------
    pandas.DataFrame
        The annotation table, empty (but with the columns) when the file does
        not exist yet.
    """
    return read_table(get_annots_path(block, kind))


def write_annots(block, df, kind):
    """
    Write one annotation table of a block, sorted by onset.

    Parameters
    ----------
    block : str
        Block identifier, e.g. 'A00'.
    df : pandas.DataFrame
        Table with the columns of `ANNOT_COLUMNS`.
    kind : str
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


def _get_row(block, type_, description, kind):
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
    Bad ECoG segments of a block from the ecog annotation table.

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
    df = read_annots(block, ANNOT_KIND_ECOG)
    is_bad = (df['type'] == 'ecog') & df['description'].str.startswith('bad')
    bad = df[is_bad]
    spans = [(float(o), float(o + d))
             for o, d in zip(bad['onset'], bad['duration'])
             if pd.notna(o) and pd.notna(d)]
    return sorted(spans)


def set_bad_spans(block, spans, description='bad_unknown'):
    """
    Replace the ECoG bad rows that carry ``description``.

    The browser writes its manual marks as ``bad_unknown``; rows produced by
    the pipeline (``bad_motion``) are kept untouched.

    Parameters
    ----------
    block : str
        Block identifier, e.g. 'A00'.
    spans : iterable of tuple
        (start, stop) pairs in seconds on the block's raw acquisition (BDF)
        timeline.
    description : str
        Description of the rows to replace and of the new rows.
    """
    df = read_annots(block, ANNOT_KIND_ECOG)
    keep = ~((df['type'] == 'ecog') & (df['description'] == description))
    rows = pd.DataFrame([{'onset': float(s), 'duration': float(e - s),
                          'description': str(description), 'channel': '',
                          'type': 'ecog'} for s, e in spans])
    write_annots(block, pd.concat([df[keep], rows], ignore_index=True),
                 ANNOT_KIND_ECOG)


def _get_category_segments(block, kind, type_):
    """Segments of one category family as an ``onset``/``duration``/``description`` table."""
    df = read_annots(block, kind)
    seg = df[df['type'] == type_]
    out = seg.loc[:, ['onset', 'duration', 'description']].copy()
    return out.sort_values('onset').reset_index(drop=True)


def _set_category_segments(block, segments, kind, type_):
    """Replace every row of one category family in its annotation table."""
    df = read_annots(block, kind)
    keep = df['type'] != type_
    rows = pd.DataFrame({
        'onset': segments['onset'].astype(float),
        'duration': segments['duration'].astype(float),
        'description': segments['description'].astype(str),
        'channel': '',
        'type': type_,
    })
    write_annots(block, pd.concat([df[keep], rows], ignore_index=True), kind)


def _get_bad_segments(block):
    """Rows of the ecog table whose description starts with ``bad``."""
    df = read_annots(block, ANNOT_KIND_ECOG)
    seg = df[(df['type'] == 'ecog') & df['description'].astype(str).str.startswith('bad')]
    out = seg.loc[:, ['onset', 'duration', 'description']].copy()
    return out.sort_values('onset').reset_index(drop=True)


def _set_bad_segments(block, segments):
    """Replace the ``bad*`` rows of the ecog table, keeping every other row."""
    df = read_annots(block, ANNOT_KIND_ECOG)
    bad = (df['type'] == 'ecog') & df['description'].astype(str).str.startswith('bad')
    rows = pd.DataFrame({
        'onset': segments['onset'].astype(float),
        'duration': segments['duration'].astype(float),
        'description': segments['description'].astype(str),
        'channel': '',
        'type': 'ecog',
    })
    write_annots(block, pd.concat([df[~bad], rows], ignore_index=True),
                 ANNOT_KIND_ECOG)


def get_bad_segments(block):
    """
    Bad ECoG segments of a block, with their labels.

    Parameters
    ----------
    block : str
        Block identifier, e.g. 'A00'.

    Returns
    -------
    pandas.DataFrame
        Columns ``onset``, ``duration`` and ``description`` (``bad_motion``,
        ``bad_unknown``, ...), sorted by onset.
    """
    return _get_bad_segments(block)


def set_bad_segments(block, segments):
    """
    Replace every labeled bad ECoG segment of a block.

    Parameters
    ----------
    block : str
        Block identifier, e.g. 'A00'.
    segments : pandas.DataFrame
        Columns ``onset``, ``duration`` and ``description`` (the bad label),
        in seconds on the block's raw acquisition (BDF) timeline.
    """
    _set_bad_segments(block, segments)


def get_jitter_segments(block):
    """
    Manually marked tracking jitter of a block, with its bad label.

    Every row of type ``'tracking'`` is reported as ``bad_jitter``, whatever
    description it was written with, so old ``jitter`` rows load unchanged.

    Parameters
    ----------
    block : str
        Block identifier, e.g. 'A00'.

    Returns
    -------
    pandas.DataFrame
        Columns ``onset``, ``duration`` and ``description`` (``bad_jitter``),
        sorted by onset.
    """
    seg = _get_category_segments(block, ANNOT_KIND_JITTER, 'tracking')
    seg['description'] = 'bad_jitter'
    return seg


def set_jitter_segments(block, segments):
    """
    Replace every tracking-jitter row of a block.

    Parameters
    ----------
    block : str
        Block identifier, e.g. 'A00'.
    segments : pandas.DataFrame
        Columns ``onset``, ``duration`` and ``description`` (``bad_jitter``),
        in seconds on the block's raw acquisition (BDF) timeline.
    """
    seg = segments.copy()
    seg['description'] = 'bad_jitter'
    _set_category_segments(block, seg, ANNOT_KIND_JITTER, 'tracking')


def get_involvement_segments(block):
    """
    Limb-involvement segments of a block from the involvement table.

    Parameters
    ----------
    block : str
        Block identifier, e.g. 'A00'.

    Returns
    -------
    pandas.DataFrame
        Columns ``onset``, ``duration`` and ``description`` (the class label:
        ``Static``, ``Partial-body`` or ``Whole-body``), sorted by onset.
    """
    return _get_category_segments(block, ANNOT_KIND_INVOL, 'involvement')


def set_involvement_segments(block, segments):
    """
    Replace every involvement row of a block.

    Parameters
    ----------
    block : str
        Block identifier, e.g. 'A00'.
    segments : pandas.DataFrame
        Columns ``onset``, ``duration`` and ``description`` (the class label),
        in seconds on the block's raw acquisition (BDF) timeline.
    """
    _set_category_segments(block, segments, ANNOT_KIND_INVOL, 'involvement')


def get_behavior_segments(block):
    """
    Behavior segments of a block from the behavior table.

    The table is created on the first save, so a block that has never been
    behavior-annotated returns an empty frame with the segment columns.

    Parameters
    ----------
    block : str
        Block identifier, e.g. 'A00'.

    Returns
    -------
    pandas.DataFrame
        Columns ``onset``, ``duration`` and ``description`` (the behavior
        label, e.g. ``Walking``), sorted by onset.
    """
    return _get_category_segments(block, ANNOT_KIND_BEHAV, 'behavior')


def set_behavior_segments(block, segments):
    """
    Replace every behavior row of a block, creating the table on first use.

    Parameters
    ----------
    block : str
        Block identifier, e.g. 'A00'.
    segments : pandas.DataFrame
        Columns ``onset``, ``duration`` and ``description`` (the behavior
        label), in seconds on the block's raw acquisition (BDF) timeline.
    """
    _set_category_segments(block, segments, ANNOT_KIND_BEHAV, 'behavior')


def get_blink_times(block):
    """
    Blink event onsets of a block from the blink table.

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
    df = read_annots(block, ANNOT_KIND_BLINK)
    mask = (df['type'] == 'ica') & (df['description'] == 'blink')
    return df.loc[mask, 'onset'].dropna().sort_values().to_numpy(dtype=float)


def get_blink_ic(block):
    """
    Blink component name recorded in the blink table, or ``None``.

    Falls back to the ``channel`` of the ``'blink'`` rows when the component
    name is not available from the ICA fif.
    """
    df = read_annots(block, ANNOT_KIND_BLINK)
    mask = (df['type'] == 'ica') & (df['description'] == 'blink') & (df['channel'] != '')
    if mask.any():
        return str(df.loc[mask, 'channel'].iloc[0])
    return None


def set_blink_times(block, times, ic_name):
    """
    Replace the blink table of a block.

    Only ``annots_blink_<block>.csv`` is rewritten, so re-running the detection
    never touches the sync table. An empty ``times`` writes an empty table.

    Parameters
    ----------
    block : str
        Block identifier.
    times : array-like
        Blink onsets in seconds on the raw acquisition (BDF) timeline.
    ic_name : str
        Name of the blink component that produced these onsets.
    """
    rows = pd.DataFrame([{'onset': float(t), 'duration': 0.0, 'description': 'blink',
                          'channel': str(ic_name), 'type': 'ica'} for t in times],
                        columns=ANNOT_COLUMNS)
    write_annots(block, rows, ANNOT_KIND_BLINK)
