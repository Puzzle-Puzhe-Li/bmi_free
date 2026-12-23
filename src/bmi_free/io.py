import numpy as np
import pandas as pd
from pathlib import Path
from decouple import config

# Build a dict mapping folder names to their paths.
path_proj = Path(config("PROJ_DATA_DIR"))
path = {}
for folder in path_proj.iterdir():
    if folder.is_dir():
        path[folder.name] = folder

# Raw data is stored separately; its path is set via RAW_DATA_DIR in .env.
path['raw'] = Path(config("RAW_DATA_DIR"))


def get_path(name):
    """
    Return the path for a named data folder.

    When the folder does not exist under the project data root, print a
    warning and return a non-existent path so callers can skip loading it,
    instead of raising a KeyError.

    Parameters
    ----------
    name : str
        Folder name under the project data directory.

    Returns
    -------
    pathlib.Path
        Path to the folder.
    """
    p = path.get(name)
    if p is None:
        p = path_proj / name
        print(f"[WARN] 数据目录不存在，跳过加载: {p}")
    return p


def sn2loc(sn):
    """
    Map a camera serial number (sn) to its corresponding recording location.

    Parameters
    ----------
    sn : str or list of str
        A single sn value, or a list/array of sn values.

    Returns
    -------
    str or list of str
        The corresponding location value(s).
    """
    df = import_camera_info()
    df = df.set_index('sn')
    return df.loc[sn, 'location']

def loc2sn(loc):
    """
    Map a recording location to its corresponding camera serial number (sn).

    Parameters
    ----------
    loc : str or list of str
        A single location value, or a list/array of location values.

    Returns
    -------
    str or list of str
        The corresponding sn value(s).
    """
    df = import_camera_info()
    df = df.set_index('location')
    return df.loc[loc, 'sn']

def check_tag(tag):
    """
    Ensure the tag string starts with an underscore.

    Parameters
    ----------
    tag : str
        The tag string.

    Returns
    -------
    str
        The tag with a leading '_' prepended if it is non-empty and does not
        already start with '_'; otherwise returned unchanged.
    """
    if tag != "" and tag[0] != "_":
        tag = "_" + tag

    return tag


def import_camera_info():
    """
    Import the camera information table.

    Returns
    -------
    pandas.DataFrame
        Camera information table, with the sn column as str type.
    """
    df = pd.read_csv(path['config'] / 'camera_info.csv', index_col=0, dtype={'sn': str}) 
    return df

def import_fps(block, monkey=None, stage='quan'):
    """
    Import the frame rate.

    Parameters
    ----------
    block : str
        Block identifier, e.g. 'A00', 'B01'.
    monkey : str, optional
        Animal identifier (kept for signature compatibility).
    stage : {'pos', 'quan', 'update', 'setting'}
        Stage from which the frame rate is computed:
        - 'pos' : computed from position data
        - 'quan' : computed from quantified coordinate data
        - 'update' : read from the block info
        - 'setting' : uses the fixed value 30

    Returns
    -------
    float
        Frame rate (Hz).
    """
    if stage == 'pos':
        df_pos = import_pos(block=block)
        fps = (df_pos.shape[0] - 1) / (df_pos.index[-1] - df_pos.index[0])
    elif stage == 'quan':
        df_quan, _, _ = import_cartesian_quan(block=block)
        fps = (df_quan.shape[0] - 1) / (df_quan.index[-1] - df_quan.index[0])       
    elif stage == 'update':
        fps = import_data_info(block, if_select=False)['fps']
    elif stage == 'setting':
        fps = 30
    else:
        assert "stage error"
        
    return fps


def import_aligned_frames(block, monkey=None):
    """
    Import the merged frame-number table.

    Parameters
    ----------
    block : str
        Block identifier.
    monkey : str, optional
        Animal identifier (kept for signature compatibility).

    Returns
    -------
    pandas.DataFrame
        Merged frame dataframe, with columns named by location.
    """
    fname_aligned = get_block_raw_path(block) / f'aligned_frames.csv'
    df_aligned = pd.read_csv(fname_aligned, index_col=0).rename(columns=sn2loc)
    return df_aligned

def import_aligned_timestamps(block, monkey=None):
    """
    Import the merged timestamp table.

    Converts frame numbers to absolute timestamps using each camera's
    frame-number-to-timestamp mapping, and re-zeroes the start time.

    Parameters
    ----------
    block : str
        Block identifier.
    monkey : str, optional
        Animal identifier (kept for signature compatibility).

    Returns
    -------
    pandas.DataFrame
        Merged timestamp dataframe, with columns named by location and time
        starting from 0.
    """
    df_frames = import_aligned_frames(block, monkey)
    df_timestamps = df_frames.copy().astype(float)
    for loc in df_frames.columns:
        sn = loc2sn(loc)
        df_tmp = pd.read_csv(get_block_raw_path(block) / f"{sn}.csv")
        df_tmp["frame_number"] = df_tmp["frame_number"] - df_tmp["frame_number"].min()
        mapping = df_tmp.set_index("frame_number")["timestamp"]
        df_timestamps[loc] = df_frames[loc].map(mapping)

    df_timestamps = df_timestamps - df_timestamps.min(axis=None)
    return df_timestamps

def import_data_info(block=None, if_select=True):
    """
    Import the data info table.

    The `monkey_id` column is read as an string and `start_time` as a string
    (empty cells are read as NaN).

    Parameters
    ----------
    block : str, optional
        If provided, return the row corresponding to this block; otherwise
        return the whole table.
    if_select : bool
        If True, keep only rows with selected == 1.

    Returns
    -------
    pandas.DataFrame or pandas.Series
        The data info table, or a single row.
    """
    df = pd.read_csv(
        path['config'] / 'data_info.csv',
        index_col=0,
        dtype={'monkey_id': str, 'start_time': str},
    )

    if if_select:
        df = df.query('selected == 1')

    if block is not None:
        df = df.loc[block]

    return df

def import_blocks():
    """
    Import the list of selected block IDs.

    Returns
    -------
    list of str
        Block IDs marked as selected in the data info table, in file order.
    """
    return import_data_info(if_select=True).index.tolist()

def get_block_raw_path(block):
    """
    Return the raw recording directory of a block.

    The directory name follows the format 'demo_{monkey_id:04d}_{date}_{block}',
    where the date and block index are parsed from the 'date_str' column of the
    data info table.

    Parameters
    ----------
    block : str
        Block identifier, e.g. 'C12'.

    Returns
    -------
    pathlib.Path
        Path to the block's raw recording directory.
    """
    df = import_data_info(block, if_select=False)
    date, block_idx = df['date_str'].split('-')
    folder = f"demo_{df['monkey_id']}_{date}_{block_idx}"
    path_block = path['raw'] / folder
    if not path_block.exists():
        folder = f"demo_{df['monkey_id']}_{date}_sess{block_idx}"
        path_block = path['raw'] / folder
    if not path_block.exists():
        raise FileNotFoundError(f"Block {block} not found in {path_block}")
    return path_block


def get_blink_workspace_path(block):
    """Return the blink-annotation workspace of a block."""
    return path_proj.parent / 'apps' / 'blink_annotator' / 'blink_workspace' / block


def import_montage():
    """
    Import the ECoG 64-channel electrode layout (MNE DigMontage).

    Returns
    -------
    mne.channels.DigMontage
        Electrode layout object.
    """
    from mne.channels import read_dig_fif
    montage = read_dig_fif(path['config'] / r'mne_layout_ecog64_20250606-dig.fif')
    return montage

def get_bdf_start_time(path_bdf):
    """
    Get the start time of a BDF file.

    Parameters
    ----------
    path_bdf : str or Path
        Path to the BDF file.

    Returns
    -------
    datetime.datetime
        Start time of the BDF file.
    """
    from pyedflib import EdfReader

    with EdfReader(str(path_bdf)) as f:
        # Get the start time as a datetime object.
        start_time = f.getStartdatetime()  # returns a datetime.datetime
        start_time = start_time.replace(microsecond=start_time.microsecond * 10)  # parsing rule differs, so multiply by 10
    return start_time

def get_raw_bdf_path(block):
    """
    Return the path of the first raw BDF file of a block.

    A raw recording folder may contain several ``*.bdf`` files when the
    acquisition split the recording into parts; only the first one is used.

    Parameters
    ----------
    block : str
        Block identifier, e.g. 'A00'.

    Returns
    -------
    pathlib.Path
        Path to the first raw BDF file.
    """
    path_block = get_block_raw_path(block)
    bdfs = sorted(path_block.glob('*.bdf'))
    if not bdfs:
        raise FileNotFoundError(f'No raw BDF found in {path_block}')
    return bdfs[0]

def import_raw_bdf(block, **kwargs):
    """
    Import the first raw BDF file of a block, correcting its measurement date.

    The acquisition BDF header stores the device clock, which is not the true
    recording time. The block's true start time (the ``start_time`` column of
    data_info.csv, i.e. the motion-data time zero) is used to correct
    ``raw.info['meas_date']``.

    Parameters
    ----------
    block : str
        Block identifier, e.g. 'A00'.
    **kwargs
        Extra arguments forwarded to mne.io.read_raw_bdf.

    Returns
    -------
    mne.io.Raw
        The raw BDF data with the corrected measurement date.
    """
    from datetime import timezone
    from mne.io import read_raw_bdf

    path_bdf = get_raw_bdf_path(block)
    raw = read_raw_bdf(path_bdf, verbose='CRITICAL', **kwargs)

    start_time = import_data_info(block, if_select=False)['start_time']
    if pd.notna(start_time):
        true_start = pd.to_datetime(start_time).to_pydatetime()
        if true_start.tzinfo is None:
            true_start = true_start.replace(tzinfo=timezone.utc)
        raw.set_meas_date(true_start)
    else:
        print(f'[WARN] block {block} has no start_time; meas_date left uncorrected')

    return raw

def import_ch_names():
    """
    Import the ECoG channel name list (excluding GND/REF channels that contain '11').

    Returns
    -------
    list of str
        List of channel names.
    """
    from mne.channels import read_dig_fif
    montage = read_dig_fif(path['config'] / 'mne_layout_ecog64_20250606-dig.fif')
    ch_names = montage.ch_names
    ch_names = [ch for ch in ch_names if '11' not in ch]

    return ch_names

def import_elec_loc(postfix='_64_20250606'):
    """
    Import the electrode location table.

    Parameters
    ----------
    postfix : str
        Filename suffix, default '_64_20250606'.

    Returns
    -------
    pandas.DataFrame
        Electrode location table.
    """
    df_elec_loc = pd.read_csv(path['config'] / f'elec_loc{postfix}.csv', index_col=0)

    return df_elec_loc

def import_config_skeleton_file():
    """
    Import the skeleton configuration file (YAML).

    Returns
    -------
    dict
        Skeleton configuration dict, containing keys such as 'keypoints' and 'skeleton'.
    """
    from yaml import safe_load
    path_yaml = path['config'] / "config_skeleton.yaml"
    with open(path_yaml, 'r', encoding='utf-8') as f:
        config = safe_load(f)    
        return config
    
def import_keypoints(categories=True, key='keypoints'):
    """
    Import the keypoint name list.

    Parameters
    ----------
    categories : bool
        If True, return a pd.Categorical (preserving definition order);
        otherwise return a plain list.
    key : str
        Key in the skeleton configuration file to extract.

    Returns
    -------
    pandas.Categorical or list
        List of keypoint names.
    """
    config = import_config_skeleton_file()
    keypoints = config[key]
    if categories:
        keypoints = pd.Categorical(keypoints, categories=keypoints, ordered=True)
    
    return keypoints

def import_skeleton_config():
    """
    Import the skeleton connections (edge table).

    Returns
    -------
    list of list
        Skeleton connections, each element being [keypoint_a, keypoint_b].
    """
    config = import_config_skeleton_file()
    edges = config['skeleton']
    return edges

def import_skeleton_faces():
    """
    Import the skeleton surface faces (ordered triangle table).

    Returns
    -------
    list of list
        Surface faces, each element being [keypoint_a, keypoint_b, keypoint_c] in the
        order they should be triangulated. Entries referencing a missing
        keypoint are dropped by the consumer.
    """
    config = import_config_skeleton_file()
    faces = config.get('faces', [])
    return faces

def import_annots(block=None, raw=None):
    """
    Import an MNE Annotations object.

    Parameters
    ----------
    block : str, optional
        Block identifier. If provided, annotations are read from the
        preprocessed ECoG data.
    raw : mne.io.Raw, optional
        If provided, annotations are taken directly from raw.annotations.

    Returns
    -------
    mne.Annotations
        Annotation object.

    Raises
    ------
    ValueError
        If neither block nor raw is provided.
    """
    if block is not None:
        raw = import_ecog_prep(block)
        annots = raw.annotations
    elif raw is not None:
        annots = raw.annotations
    elif annots is None:
        raise ValueError('Please specify either block or raw')
    
    return annots

def import_onsets(block=None, raw=None, annots=None):
    """
    Import the onset times of annotations as a series.

    Parameters
    ----------
    block : str, optional
        Block identifier.
    raw : mne.io.Raw, optional
        Raw data object.
    annots : mne.Annotations, optional
        Annotations object passed directly.

    Returns
    -------
    pandas.Series
        Series indexed by description with onset as values.

    Raises
    ------
    ValueError
        If block, raw and annots are all not provided.
    """
    if (block is not None) or (raw is not None):
        annots = import_annots(block=block, raw=raw)

    elif annots is None:
        raise ValueError('Please specify either block or raw')
    
    onsets = annots.to_data_frame(time_format=None).set_index('description')['onset']
    
    return onsets

def import_ecog_prep(block, monkey=None, postfix='_prep', **kwargs):
    """
    Import preprocessed ECoG data (BDF format).

    Automatically crops to before the BAD_ACQ_SKIP annotation and sets the
    electrode layout.

    Parameters
    ----------
    block : str
        Block identifier.
    monkey : str, optional
        Animal identifier (kept for signature compatibility).
    postfix : str
        Filename suffix, default '_prep'.
    **kwargs
        Extra arguments forwarded to mne.io.read_raw_bdf.

    Returns
    -------
    mne.io.Raw
        Preprocessed ECoG data, with info['description'] set to block.
    """
    
    from mne.io import read_raw_bdf

    def _get_tmax():
        tmax = raw.annotations.to_data_frame(time_format=None).set_index('description')['onset']['BAD_ACQ_SKIP'].min()
        return tmax
    
    fname = path['ecog'] / 'prep' / f'ecog_{block}{postfix}.bdf'
    raw = read_raw_bdf(fname, verbose='CRITICAL', **kwargs)
    raw.crop(tmax=_get_tmax(), include_tmax=False)
    raw.set_montage(import_montage(), verbose='CRITICAL')
    raw.info['description'] = block
    return raw

def import_bad(block):
    """
    Import the bad-segment annotation table (only rows whose Annotation contains 'bad').

    Times are re-zeroed relative to sample_start.

    Parameters
    ----------
    block : str
        Block identifier.

    Returns
    -------
    pandas.DataFrame
        Bad-segment annotation table with Onset, Duration and Annotation columns.
    """
    fname = path['ecog'] / 'ica' / f'ecog_{block}_cropped_filtered_rereferred_+ic_annotations.csv'
    df = pd.read_csv(fname)
    if df.query('Annotation == "sample_start"').empty:
        Warning('No time of sample start')
        df = pd.concat([df, pd.DataFrame([{'Onset': 1, 'Duration': 0, 'Annotation': 'sample_start'}])], axis=0)

    sample_start = df.loc[df['Annotation'] == 'sample_start']['Onset'].values
    df['Onset'] -= sample_start
    df = df[df['Annotation'].str.contains('bad', case=False, na=False, regex=False)]

    return df

def import_miss(block, monkey=None, query=None, pad=0, manual=True):
    """
    Import the missing-annotation table (bad_miss).

    Parameters
    ----------
    block : str
        Block identifier, e.g. 'A00' or 'B01'.
    monkey : str, optional
        Animal identifier (kept for signature compatibility).
    query : str, optional
        If provided, filter the DataFrame via df.query(query).
    pad : float
        Time (seconds) by which each missing interval is expanded on both
        sides; Onset is reduced by half and Duration is increased.
    manual : bool
        If True (default), read the manually annotated bad-segment table
        (annots_{block}_bad_miss_manual.csv), where each bad segment applies
        to all keypoints; if False, read the per-keypoint annotated xlsx table.

    Returns
    -------
    pandas.DataFrame
        Missing-annotation table with Onset, Duration and Joint columns.
    """
    if manual:
        df = pd.read_csv(path['movement'] / 'recon' / f'annots_{block}_bad_miss_manual.csv')
    else:
        df = pd.read_excel(path['movement'] / 'recon' / f'annots_{block}_bad_miss.xlsx')
        df['Joint'] = df['Joint'].astype(str)

    df['Onset'] = df['Onset'].astype(float) - pad / 2
    df['Duration'] = df['Duration'].astype(float) + pad

    if query is not None:
        df = df.query(query)

    return df


def import_miss_annots(block, keypoint=None, query=None, description='bad_miss', orig_time=None):
    """
    Convert the missing-annotation table into an MNE Annotations object.

    Parameters
    ----------
    block : str
        Block identifier.
    keypoint : str, optional
        If provided, load only the missing segments of this keypoint.
    query : str, optional
        Filter query expression.
    description : str
        Annotation description prefix, default 'bad_miss'.
    orig_time : float, optional
        orig_time of the annotations.

    Returns
    -------
    mne.Annotations
        Missing-annotation object, with ch_names as the keypoint names.
    """
    import mne

    df = import_miss(block, query=query)
    if keypoint is not None:
        if 'Joint' in df.columns:
            df = df[df['Joint'] == keypoint].copy()

    if df.empty:
        return mne.Annotations(onset=[], duration=[], description=[])

    descr = [description] * len(df)
    if 'Joint' in df.columns:
        return mne.Annotations(
            onset=df['Onset'].to_numpy(dtype=float),
            duration=df['Duration'].to_numpy(dtype=float),
            description=np.asarray(descr, dtype=str),
            ch_names=[ [j] for j in df['Joint'].tolist() ],
            orig_time=orig_time
        )
    else:
        return mne.Annotations(
            onset=df['Onset'].to_numpy(dtype=float),
            duration=df['Duration'].to_numpy(dtype=float),
            description=np.asarray(descr, dtype=str),
            orig_time=orig_time
        )

def import_involvement(block, query=None, pad=0, postfix="_sorted"):
    """
    Import the limb-involvement annotation table.

    Parameters
    ----------
    block : str
        Block identifier.
    query : str, optional
        If provided, filter the DataFrame via df.query(query).
    pad : float
        Time (seconds) by which each interval is expanded on both sides.
    postfix : str
        Filename suffix, default '_sorted'.

    Returns
    -------
    pandas.DataFrame
        Involvement annotation table with Onset, Duration and Annotation columns.
    """

    fname = path['movement'] / 'video' / f'involvement_{block}{postfix}.csv'
    df = pd.read_csv(fname)

    if not df.query('Annotation == "sample_start"').empty:
        sample_start = df.loc[df['Annotation'] == 'sample_start']['Onset'].values
        df['Onset'] -= sample_start
    else:
        assert('No time of sample start')    

    df['Onset'] = df['Onset'].astype(float) - pad / 2
    df['Duration'] = df['Duration'].astype(float) + pad
    df['Annotation'] = df['Annotation'].astype(str)
    if query is not None:
        df = df.query(query)
    return df

def import_ecog_features(block, monkey=None, fn_postfix='', num_packages=None):
    """
    Import ECoG feature data (MAT format, supports reading in packages).

    Parameters
    ----------
    block : str
        Block identifier.
    monkey : str, optional
        Animal identifier.
    fn_postfix : str
        Filename suffix; a '_' is prepended if it does not already start with '_'.
    num_packages : int, optional
        Maximum number of data packages to read; None means read all.

    Returns
    -------
    numpy.ndarray
        Concatenated feature array, with dtype float32.
    """
    from scipy.io import loadmat

    block_str = _block_str(block, monkey)

    # Prepend '_' if fn_postfix is non-empty and does not start with '_'.
    if fn_postfix and not fn_postfix.startswith('_'):
        fn_postfix = '_' + fn_postfix
    
    # Build the filename of the first package.
    base_filename = f"ecog_features_{block_str}"
    if fn_postfix:
        base_filename += fn_postfix
    
    # Read data packages.
    features = []
    i = 0
    while True:
        # Build the filename of the current package.
        if i == 0:
            filename = f"{base_filename}.mat"
        else:
            filename = f"{base_filename}_{i}.mat"
        
        # Assemble the file path.
        filepath = path['features'] / filename

        # Check whether the file exists.
        if not filepath.exists():
            print(f'File {filepath} does not exist.')
            break  # Stop reading if the file is missing.
        
        # Load the mat file and extract the data.
        mat_data = loadmat(filepath)
        features_pkg = mat_data['features_pkg']
        
        # Append the current package's data to features.
        features.append(features_pkg)
        
        i += 1
        
        # Stop if the requested number of packages has been read.
        if num_packages and i >= num_packages:
            break

    # Concatenate all packages into a single array.
    return np.concatenate(features, axis=0).astype('float32')

def import_pos(block, monkey=None, postfix=""):
    """
    Import keypoint position data, standardized and interpolated to a set FPS.

    Parameters
    ----------
    block : str
        Block identifier.
    monkey : str, optional
        Animal identifier.
    postfix : str
        Filename suffix.

    Returns
    -------
    pandas.DataFrame
        Position data with a two-level column index (keypoint, dim).
    """
    block_str = _block_str(block, monkey)
    pos_file = path['movement'] / 'recon' / f'pos_{block_str}{postfix}.csv'
    df_pos = pd.read_csv(pos_file, header=[0, 1], index_col=0)

    return df_pos

def import_coor(block, monkey=None, postfix="_standardized"):
    """
    Import reconstructed keypoint coordinate data.

    Parameters
    ----------
    block : str
        Block identifier.
    monkey : str, optional
        Animal identifier.
    postfix : str
        Filename suffix, default '_standardized'.

    Returns
    -------
    pandas.DataFrame
        Coordinate data with a two-level column index (keypoint, dim).
    """
    block_str = _block_str(block, monkey)
    coor_file = path['movement'] / 'recon' / f'coor_{block_str}{postfix}.csv'
    # The standardized file is written without an index column, so the first
    # column is the first coordinate (Nose, x), not the time axis.
    df_coor = pd.read_csv(coor_file, header=[0, 1])

    return df_coor

def import_cartesian_quan(block, monkey=None, quans=None):
    """
    Import Cartesian-coordinate quantified data.

    Parameters
    ----------
    block : str
        Block identifier.
    monkey : str, optional
        Animal identifier.
    quans : list of str, optional
        Quantified dimensions to keep; None means keep all.

    Returns
    -------
    df_quan : pandas.DataFrame
        Quantified data with a two-level column index (keypoint, quan).
    keypoints : list of str
        List of keypoint names.
    quans : list of str
        List of quantified dimensions.
    """
    block_str = _block_str(block, monkey)
    df_quan = pd.read_csv(path['movement'] / 'recon' / f'cartesian_quan_{block_str}.csv', index_col=0, header=[0, 1])
    keypoints = df_quan.columns.get_level_values(0).unique().to_list()
    if quans is None:
        quans = df_quan.columns.get_level_values(1).unique().to_list()
    else:
        df_quan = df_quan.xs(quans, axis=1, level=1)
    return df_quan, keypoints, quans

def import_euler_angle_quan(block, monkey=None, quans=None):
    """
    Import Euler-angle quantified data.

    Parameters
    ----------
    block : str
        Block identifier.
    monkey : str, optional
        Animal identifier.
    quans : list of str, optional
        Quantified dimensions to keep; None means keep all.

    Returns
    -------
    df_quan : pandas.DataFrame
        Quantified data with a two-level column index (keypoint, quan).
    keypoints : list of str
        List of keypoint names.
    quans : list of str
        List of quantified dimensions.
    """
    block_str = _block_str(block, monkey)
    df_quan = pd.read_csv(path['movement'] / 'recon' / f'euler_angle_quan_{block_str}.csv', index_col=0, header=[0, 1])
    keypoints = df_quan.columns.get_level_values(0).unique().to_list()
    if quans is None:
        quans = df_quan.columns.get_level_values(1).unique().to_list()
    else:
        df_quan = df_quan.xs(quans, axis=1, level=1)
    return df_quan, keypoints, quans

def import_cartesian_vel_norm(block, monkey=None, postfix="", return_keypoints=False):
    """
    Import Cartesian velocity-norm data.

    Parameters
    ----------
    block : str
        Block identifier.
    monkey : str, optional
        Animal identifier.
    postfix : str
        Filename suffix.
    return_keypoints : bool
        If True, also return the keypoint name list.

    Returns
    -------
    pandas.DataFrame or tuple
        Velocity-norm data; if return_keypoints=True, returns (df, keypoints).
    """
    block_str = _block_str(block, monkey)
    df_vel_norm = pd.read_csv(path['movement'] / 'recon' / f'cartesian_vel_norm_{block_str}{postfix}.csv', index_col=0)
    # keypoints = df_vel_norm.columns.get_level_values(0).unique().to_list()
    if return_keypoints:
        keypoints = import_keypoints()
        return df_vel_norm, keypoints
    else:
        return df_vel_norm

def import_angle_vel(block, monkey=None, prefix="angle_vel", postfix="_smoothed", return_keypoints=False):
    """
    Import angular-velocity data.

    Parameters
    ----------
    block : str
        Block identifier.
    monkey : str, optional
        Animal identifier.
    prefix : str
        Filename prefix, default 'angle_vel'.
    postfix : str
        Filename suffix, default '_smoothed'.
    return_keypoints : bool
        If True, also return the keypoint name list.

    Returns
    -------
    pandas.DataFrame or tuple
        Angular-velocity data; if return_keypoints=True, returns (df, keypoints).
    """
    block_str = _block_str(block, monkey)
    df_vel_norm = pd.read_csv(path['movement'] / 'recon' / f'{prefix}_{block_str}{postfix}.csv', index_col=0)
    # keypoints = df_vel_norm.columns.get_level_values(0).unique().to_list()
    if return_keypoints:
        keypoints = import_keypoints()
        return df_vel_norm, keypoints
    else:
        return df_vel_norm

def import_kin_quan(block, monkey=None, quan="cartesian_vel_norm", postfix="_smoothed", return_keypoints=False):
    """
    Generic interface for importing kinematic quantified data.

    Parameters
    ----------
    block : str
        Block identifier.
    monkey : str, optional
        Animal identifier.
    quan : str
        Quantified type name, used as the filename prefix; default
        'cartesian_vel_norm'.
    postfix : str
        Filename suffix, default '_smoothed'.
    return_keypoints : bool
        If True, also return the keypoint name list.

    Returns
    -------
    pandas.DataFrame or tuple
        Kinematic quantified data; if return_keypoints=True, returns (df, keypoints).
    """
    block_str = _block_str(block, monkey)
    df_vel_norm = pd.read_csv(path['movement'] / 'recon' / f'{quan}_{block_str}{postfix}.csv', index_col=0)
    # keypoints = df_vel_norm.columns.get_level_values(0).unique().to_list()
    if return_keypoints:
        keypoints = import_keypoints()
        return df_vel_norm, keypoints
    else:
        return df_vel_norm

def import_prep_ecog(block, monkey=None, **kwargs):
    """
    Import preprocessed ECoG data (FIF format).

    Parameters
    ----------
    block : str
        Block identifier.
    monkey : str, optional
        Animal identifier.
    **kwargs
        Extra arguments forwarded to mne.io.read_raw_fif.

    Returns
    -------
    mne.io.Raw
        Preprocessed ECoG data (not preloaded).
    """
    from mne.io import read_raw_fif
    block_str = _block_str(block, monkey)
    raw = read_raw_fif(path['ecog'] / 'prep' / f"ecog_{block_str}_prep.fif", preload=False, **kwargs)
    return raw

def import_coor_selection(block, monkey=None):
    """
    Import the coordinate selection mask.

    Parameters
    ----------
    block : str
        Block identifier.
    monkey : str, optional
        Animal identifier.

    Returns
    -------
    numpy.ndarray
        Boolean or integer index array.
    """
    block_str = _block_str(block, monkey)
    selection = np.load(path['movement'] / 'recon' / f'coor_selection_{block_str}.npy')
    return selection

def import_euler_angle(block, monkey=None):
    """
    Import Euler-angle data.

    Parameters
    ----------
    block : str
        Block identifier.
    monkey : str, optional
        Animal identifier.

    Returns
    -------
    pandas.DataFrame
        Euler-angle data with a two-level column index (keypoint, dim).
    """
    block_str = _block_str(block, monkey)
    df_euler = pd.read_csv(path['movement'] / 'recon' / f'euler_angle_{block_str}.csv', header=[0, 1], index_col=0)
    return df_euler

def import_ethogram(block, monkey=None):
    """
    Import ethogram data.

    Parameters
    ----------
    block : str
        Block identifier.
    monkey : str, optional
        Animal identifier.

    Returns
    -------
    pandas.DataFrame
        Ethogram data.
    """
    block_str = _block_str(block, monkey)
    df_ethogram = pd.read_csv(path['movement'] / 'video' / f'ethogram_{block_str}.csv')
    return df_ethogram

def import_pc(block, postfix='_cartesian_vel_norm'):
    """
    Import principal-component (PC) data.

    Parameters
    ----------
    block : str
        Block identifier.
    postfix : str
        Filename suffix, default '_cartesian_vel_norm'.

    Returns
    -------
    pandas.DataFrame
        Principal-component data.
    """
    return pd.read_csv(path['decomp'] / f'pc_{block}{postfix}.csv', index_col=[0])

def _block_str(block, monkey):
    """
    Construct the block string.

    Parameters
    ----------
    block : str
        Block identifier.
    monkey : str or None
        Animal identifier. If provided, the format is 'monkey{monkey}_block{block}';
        otherwise block is returned directly.

    Returns
    -------
    str
        Block string.
    """
    s = f'monkey{monkey}_block{block}' if monkey is not None else block
    return s