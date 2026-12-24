"""
kinematics.py
=============
Convert monkey 3D keypoint-tracking coordinates (17 keypoints) into motion
amplitude angles for the 10 primary keypoints.

Input
-----
df_pos : pd.DataFrame
    Position data with ECoG time (seconds) as the index and a two-level column
    index (keypoint, dim), as returned by `import_pos_ecog`.
    Keypoint names: Nose, Head, Neck,
               Shoulder(L/R), Elbow(L/R), Wrist(L/R),
               Back, Sacrum,
               Hip(L/R), Knee(L/R), Ankle(L/R)

Output columns (df_angle)
-------------------------
  Neck          neck rotation amplitude    [0°,180°]  incl. lowering/raising/head-shake
  Trunk         trunk rotation amplitude   [0°,180°]  incl. flexion/lateral bending/twist
  Shoulder(L/R) shoulder rotation amplitude [0°,180°]
  Elbow(L/R)    elbow flexion angle        [0°,180°]  0 = fully extended
  Hip(L/R)      hip rotation amplitude     [0°,180°]
  Knee(L/R)     knee flexion angle         [0°,180°]  0 = fully extended

Algorithm
---------
Neck/trunk/shoulder/hip — rotation-matrix method
    Build a local coordinate frame on each side of the keypoint (bone axis +
    cross-arm), compute the relative rotation matrix, and extract the Euler
    amplitude angle:
        θ = arccos((trace(R_rel) − 1) / 2)
    This includes both bending and axial rotation, holds for any posture, and
    does not depend on a global reference frame.

Elbow/knee — three-point angle method (no distal cross-arm; bending only)
    flexion angle = 180° − arccos(v₁·v₂)

Naming notes
------------
Sacrum and Back are both input keypoints and always remain in df_pos.
The output column 'Trunk' is the trunk rotation angle computed keypointly from
Sacrum and Back; it belongs to a different level and never conflicts with any
keypoint name.
"""

import numpy as np
import pandas as pd
from scipy.interpolate import Akima1DInterpolator

from bmi_free.annot import (ANNOT_COLUMNS, ANNOT_KIND_MISS, get_annots_path,
                            get_video_recording, read_annots, write_annots)
from bmi_free.io import import_coor, path
from bmi_free.sync import frame_time, load_sync_model


# ─────────────────────────────────────────────────────────────────────────────
# Math utilities
# ─────────────────────────────────────────────────────────────────────────────
AXES = ('x', 'y', 'z')

def cal_vector(
    out: dict,
    bp: str,
    prefix: str,
    data: np.ndarray,
    *,
    write_abs: bool = False,
    write_norm: bool = False,
):
    """
    Write (T, 3) vector data into the output dictionary.

    Parameters
    ----------
    out : dict
        Output dictionary, keyed by (bodypart, quantity) tuples.
    bp : str
        Body-part name.
    prefix : str
        Quantity-name prefix (e.g. 'pos', 'vel', 'acc').
    data : numpy.ndarray, shape (T, 3)
        Vector time-series data.
    write_abs : bool
        If True, also write the absolute value of each component.
    write_norm : bool
        If True, also write the norm of the vector.
    """

    for i, ax in enumerate(AXES):
        out[(bp, f'{prefix}_{ax}')] = data[:, i]

    if write_abs:
        for i, ax in enumerate(AXES):
            out[(bp, f'{prefix}_{ax}_abs')] = np.abs(data[:, i])

    if write_norm:
        out[(bp, f'{prefix}_norm')] = np.linalg.norm(data, axis=1)

def diff(arr: np.ndarray, dt: float) -> np.ndarray:
    """
    Forward difference along axis=0 (first row zero-filled).

    Parameters
    ----------
    arr : numpy.ndarray
        Input array, shape (T, ...).
    dt : float
        Time step.

    Returns
    -------
    numpy.ndarray
        Difference result, with the same shape as arr and the first row zero.
    """
    return np.vstack([
        np.zeros(arr.shape[1]),
        np.diff(arr, axis=0) / dt
    ])


def cal_kinematics(df_pos: pd.DataFrame, fps: int = 30) -> pd.DataFrame:
    """
    Compute position, velocity and acceleration for each body part.

    Parameters
    ----------
    df_pos : pandas.DataFrame
        Position data with a two-level column index (bodypart, dim), where
        dim is 'x'/'y'/'z'.
    fps : int
        Sampling frame rate, default 30.

    Returns
    -------
    pandas.DataFrame
        Kinematic data with a two-level column index (bodypart, quantity),
        containing pos/vel/acc components and their absolute values and norms.
    """
    dt = 1 / fps
    bodyparts = df_pos.columns.get_level_values(0).unique()
    out = {}

    for bp in bodyparts:
        # position
        pos = df_pos[bp][list(AXES)].values
        cal_vector(out, bp, 'pos', pos)

        # velocity
        vel = diff(pos, dt)
        cal_vector(out, bp, 'vel', vel, write_abs=True, write_norm=True)

        # acceleration
        acc = diff(vel, dt)
        cal_vector(out, bp, 'acc', acc, write_abs=True, write_norm=True)

    df_out = pd.DataFrame(out, index=df_pos.index)
    df_out.columns = pd.MultiIndex.from_tuples(
        df_out.columns,
        names=['bodypart', 'quantity']
    )

    return df_out

def normalize(v: np.ndarray) -> np.ndarray:
    """
    Normalize (N,3) vectors row by row.

    Parameters
    ----------
    v : numpy.ndarray, shape (N, 3)
        Input vector array.

    Returns
    -------
    numpy.ndarray, shape (N, 3)
        Normalized vectors; zero-vector rows return NaN.
    """
    n = np.linalg.norm(v, axis=1, keepdims=True)
    with np.errstate(invalid='ignore'):
        return np.where(n > 1e-10, v / n, np.nan)


def make_frame(primary: np.ndarray, secondary: np.ndarray) -> np.ndarray:
    """
    Build a right-handed local coordinate frame.

    Parameters
    ----------
    primary : numpy.ndarray, shape (N, 3)
        Bone primary-axis vector.
    secondary : numpy.ndarray, shape (N, 3)
        Cross-arm vector (need not be perpendicular to primary).

    Returns
    -------
    numpy.ndarray, shape (N, 3, 3)
        Rotation matrix with column vectors [e1, e2, e3].
    """
    e1 = normalize(primary)
    proj = np.einsum('ni,ni->n', secondary, e1)[:, None] * e1
    e2 = normalize(secondary - proj)
    e3 = np.cross(e1, e2)
    return np.stack([e1, e2, e3], axis=2)


def rot_angle(R_prox: np.ndarray, R_dist: np.ndarray) -> np.ndarray:
    """
    Relative rotation amplitude angle (degrees) between two coordinate frames.

    R_rel = R_dist @ R_prox^T
    θ = arccos((trace(R_rel) − 1) / 2)   ∈ [0°, 180°]

    Parameters
    ----------
    R_prox : numpy.ndarray, shape (N, 3, 3)
        Proximal rotation matrix.
    R_dist : numpy.ndarray, shape (N, 3, 3)
        Distal rotation matrix.

    Returns
    -------
    numpy.ndarray, shape (N,)
        Relative rotation angle (degrees).
    """
    R_rel = R_dist @ R_prox.transpose(0, 2, 1)
    cos_val = (np.trace(R_rel, axis1=1, axis2=2) - 1) / 2
    return np.degrees(np.arccos(np.clip(cos_val, -1.0, 1.0)))


def bend_angle(A: np.ndarray, B: np.ndarray, C: np.ndarray) -> np.ndarray:
    """
    Three-point flexion angle (degrees): B is the keypoint, A proximal, C distal.

    0° = fully extended; larger values mean more bent.

    Parameters
    ----------
    A : numpy.ndarray, shape (N, 3)
        Proximal-point coordinates.
    B : numpy.ndarray, shape (N, 3)
        Keypoint-point coordinates.
    C : numpy.ndarray, shape (N, 3)
        Distal-point coordinates.

    Returns
    -------
    numpy.ndarray, shape (N,)
        Flexion angle (degrees).
    """
    v1 = normalize(A - B)
    v2 = normalize(C - B)
    cos_val = np.clip(np.einsum('ni,ni->n', v1, v2), -1.0, 1.0)
    return 180.0 - np.degrees(np.arccos(cos_val))


# ─────────────────────────────────────────────────────────────────────────────
# Keypoint angle computation
# ─────────────────────────────────────────────────────────────────────────────

def compute_keypoint_angles(df_pos: pd.DataFrame) -> pd.DataFrame:
    """
    Take a position DataFrame and return a keypoint-angle DataFrame.

    Parameters
    ----------
    df_pos : pandas.DataFrame
        Position data with a two-level column index (bodypart, dim), where
        dim is 'x'/'y'/'z'.

    Returns
    -------
    pandas.DataFrame
        Keypoint-angle data, with keypoints as columns and angles (degrees) as
        values.

    Notes
    -----
    Local coordinate-frame definitions:

    Neck
        proximal: bone axis = Neck−Back,       cross-arm = Shoulder(R)−Shoulder(L)
        distal:   bone axis = Head−Neck,       cross-arm = Nose−Head
    Trunk
        proximal: bone axis = Back−Sacrum,     cross-arm = Hip(R)−Hip(L)
        distal:   bone axis = Neck−Back,       cross-arm = Shoulder(R)−Shoulder(L)
    Shoulder(L/R)
        proximal: same as the trunk distal frame
        distal:   bone axis = Elbow−Shoulder,  cross-arm = Wrist−Elbow
    Elbow(L/R)   three-point angle: Shoulder → Elbow → Wrist
    Hip(L/R)
        proximal: same as the trunk proximal frame
        distal:   bone axis = Knee−Hip,        cross-arm = Ankle−Knee
    Knee(L/R)    three-point angle: Hip → Knee → Ankle
    """
    p = df_pos  # shorthand

    # Reuse the common frames
    R_trunk_lower = make_frame(p['Back']   - p['Sacrum'],
                               p['Hip(R)'] - p['Hip(L)'])
    R_trunk_upper = make_frame(p['Neck']   - p['Back'],
                               p['Shoulder(R)'] - p['Shoulder(L)'])

    out = {}

    # Neck
    R_neck_prox = make_frame(p['Neck'] - p['Back'],
                              p['Shoulder(R)'] - p['Shoulder(L)'])
    R_neck_dist = make_frame(p['Head'] - p['Neck'],
                              p['Nose'] - p['Head'])
    out['Neck'] = rot_angle(R_neck_prox, R_neck_dist)

    # Shoulder
    for side in ['L', 'R']:
        R_arm = make_frame(p[f'Elbow({side})']   - p[f'Shoulder({side})'],
                           p[f'Wrist({side})']    - p[f'Elbow({side})'])
        out[f'Shoulder({side})'] = rot_angle(R_trunk_upper, R_arm)

    # Elbow
    for side in ['L', 'R']:
        out[f'Elbow({side})'] = bend_angle(
            p[f'Shoulder({side})'], p[f'Elbow({side})'], p[f'Wrist({side})'])
        
    # Back
    out['Back'] = rot_angle(R_trunk_lower, R_trunk_upper)

    # Sacrum
    hip_mid = (p['Hip(L)'] + p['Hip(R)']) / 2
    R_pelvis     = make_frame(p['Sacrum'] - hip_mid,
                            p['Hip(R)'] - p['Hip(L)'])
    R_lower_spine = make_frame(p['Back'] - p['Sacrum'],
                                p['Hip(R)'] - p['Hip(L)'])
    out['Sacrum'] = rot_angle(R_pelvis, R_lower_spine)

    # Hip
    for side in ['L', 'R']:
        R_leg = make_frame(p[f'Knee({side})']  - p[f'Hip({side})'],
                           p[f'Ankle({side})'] - p[f'Knee({side})'])
        out[f'Hip({side})'] = rot_angle(R_trunk_lower, R_leg)

    # Knee
    for side in ['L', 'R']:
        out[f'Knee({side})'] = bend_angle(
            p[f'Hip({side})'], p[f'Knee({side})'], p[f'Ankle({side})'])

    return pd.DataFrame(out, index=df_pos.index)

def quan_to_edf(df_angle: pd.DataFrame, output_path: str,
                  overwrite: bool = True):
    """
    Write a keypoint-angle DataFrame as an EDF file.

    Dependencies: mne >= 1.0, edfio (pip install mne edfio).

    Parameters
    ----------
    df_angle : pandas.DataFrame
        Return value of compute_keypoint_angles(), with time (seconds) as the
        index and each keypoint angle (degrees) as a column.
    output_path : str
        Output .edf path.
    overwrite : bool
        Whether to overwrite an existing file, default True.

    Returns
    -------
    mne.io.RawArray
        The RawArray object that has also been written to disk.

    Notes
    -----
    Two hard EDF-format constraints, handled automatically:
    1. The sampling rate must be an integer -> rounded from the median
       sampling interval.
    2. The total frame count must be divisible by the sampling rate (i.e. the
       total duration is an integer number of seconds) -> trailing frames are
       truncated (usually < 1 s).
    MNE always writes "uV" as the physical_dimension for misc channels; the
    function corrects it to "deg" with edfio after writing.
    """
    import mne
 
    # ── Sampling rate ─────────────────────────────────────────────
    t     = df_angle.index.to_numpy(dtype=float)
    diffs = np.diff(t)
    sfreq_raw = 1.0 / np.median(diffs)
 
    jitter = np.std(diffs) / np.median(diffs)
    if jitter > 0.01:
        print(f"[warning] uneven timestamps (jitter {jitter*100:.1f}%), "
              f"storing with the median sampling rate {sfreq_raw:.2f} Hz.")
 
    sfreq = round(sfreq_raw)   # EDF requires an integer sampling rate
 
    # ── Truncate data to whole seconds ────────────────────────────
    data = df_angle.to_numpy(dtype=np.float64).T          # (n_ch, n_times)
    n_complete = (data.shape[1] // sfreq) * sfreq
    if n_complete < data.shape[1]:
        print(f"[info] trailing {data.shape[1] - n_complete} frames truncated "
              f"(EDF requires a whole-second total duration).")
    data = data[:, :n_complete]
 
    # ── Build MNE RawArray ────────────────────────────────────────
    ch_names = list(df_angle.columns)
    info = mne.create_info(
        ch_names = ch_names,
        sfreq    = float(sfreq),
        ch_types = ['misc'] * len(ch_names),
        verbose  = False,
    )

    info.set_meas_date(None)
 
    raw = mne.io.RawArray(data, info, verbose=False)
 
    # ── Export EDF ───────────────────────────────────────────────
    mne.export.export_raw(
        output_path, raw, fmt='edf',
        overwrite=overwrite, verbose=False,
    )
 
    return raw
 


# ─────────────────────────────────────────────────────────────────────────────
# Local angular velocity
# ─────────────────────────────────────────────────────────────────────────────
LOCAL_ANGVEL_COLUMNS = [
    'Head',
    'Shoulder(L)', 'Elbow(L)', 'Shoulder(R)', 'Elbow(R)',
    'Thorax', 'Pelvis',
    'Hip(L)', 'Knee(L)', 'Hip(R)', 'Knee(R)',
]

_PELVIS_PTS = ['Sacrum', 'Back', 'Hip(L)', 'Hip(R)']
_THORAX_PTS = ['Back', 'Neck', 'Shoulder(L)', 'Shoulder(R)']

LOCAL_ANGVEL_POINTS = {
    'Pelvis': _PELVIS_PTS,
    'Thorax': _PELVIS_PTS + ['Neck', 'Shoulder(L)', 'Shoulder(R)'],
    'Head': ['Neck', 'Head', 'Nose', 'Back', 'Shoulder(L)', 'Shoulder(R)'],
}
for _s in ('L', 'R'):
    LOCAL_ANGVEL_POINTS[f'Shoulder({_s})'] = [
        'Neck', 'Back', 'Shoulder(L)', 'Shoulder(R)', f'Elbow({_s})', f'Wrist({_s})']
    LOCAL_ANGVEL_POINTS[f'Elbow({_s})'] = [
        f'Shoulder({_s})', f'Elbow({_s})', f'Wrist({_s})']
    LOCAL_ANGVEL_POINTS[f'Hip({_s})'] = [
        'Back', 'Sacrum', 'Hip(L)', 'Hip(R)', f'Knee({_s})', f'Ankle({_s})']
    LOCAL_ANGVEL_POINTS[f'Knee({_s})'] = [
        f'Hip({_s})', f'Knee({_s})', f'Ankle({_s})']


def _T(R: np.ndarray) -> np.ndarray:
    return np.swapaxes(R, -1, -2)


def rot_speed(R: np.ndarray, dt: float) -> np.ndarray:
    """
    Angular-speed magnitude of a rotation-matrix sequence (deg/s).

    The value at index t is the rotation between t-1 and t; the first frame
    is NaN.

    Parameters
    ----------
    R : numpy.ndarray, shape (N, 3, 3)
        Rotation-matrix sequence.
    dt : float
        Frame interval (seconds).

    Returns
    -------
    numpy.ndarray, shape (N,)
    """
    D = R[1:] @ _T(R[:-1])
    v = np.stack([D[:, 2, 1] - D[:, 1, 2],
                  D[:, 0, 2] - D[:, 2, 0],
                  D[:, 1, 0] - D[:, 0, 1]], axis=1)
    s = np.linalg.norm(v, axis=1) / 2
    c = (np.trace(D, axis1=1, axis2=2) - 1) / 2
    w = np.full(len(R), np.nan)
    w[1:] = np.degrees(np.arctan2(s, c)) / dt
    return w


def kabsch_frames(P: dict, names: list, primary: tuple, secondary: tuple) -> np.ndarray:
    """
    Multi-point rigid-body fit; return the rotation-matrix sequence from the
    reference frame to the world frame.

    The reference shape is the median of each point's local coordinates in a
    coarse frame (the two point pairs primary / secondary). Frames in which
    any point contains NaN return NaN.

    Parameters
    ----------
    P : dict of str -> numpy.ndarray, shape (N, 3)
        Keypoint positions.
    names : list of str
        Keypoints participating in the fit.
    primary : tuple of str
        Primary axis (start, end).
    secondary : tuple of str
        Cross axis (start, end).

    Returns
    -------
    numpy.ndarray, shape (N, 3, 3)
    """
    X = np.stack([P[n] for n in names], axis=1)
    Xc = X - X.mean(axis=1, keepdims=True)
    R0 = make_frame(P[primary[1]] - P[primary[0]], P[secondary[1]] - P[secondary[0]])
    ok = np.isfinite(X).all(axis=(1, 2)) & np.isfinite(R0).all(axis=(1, 2))

    local = np.einsum('nji,nkj->nki', R0[ok], Xc[ok])
    ref = np.median(local, axis=0)
    ref = ref - ref.mean(axis=0)

    H = np.einsum('ki,nkj->nij', ref, Xc[ok])
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(U @ Vt))
    D = np.tile(np.eye(3), (len(d), 1, 1))
    D[:, 2, 2] = d

    R = np.full((len(X), 3, 3), np.nan)
    R[ok] = _T(U @ D @ Vt)
    return R


def compute_local_angvel(df_pos: pd.DataFrame, fps: float = None) -> pd.DataFrame:
    """
    Compute the local angular-speed magnitude (deg/s) of each body part from
    keypoint positions, always ≥ 0.

    Parameters
    ----------
    df_pos : pandas.DataFrame
        Position data with a two-level column index (keypoint, x/y/z) and time
        (seconds) as the index. Hip keypoint names may be Hip(L/R).
    fps : float, optional
        Frame rate; if None, estimated from the median frame interval of the
        index.

    Returns
    -------
    pandas.DataFrame
        Columns are LOCAL_ANGVEL_COLUMNS, index matches df_pos. The value at
        index t is the rotation between t-1 and t; the first row is NaN.
        Missing frames are not filled; bad-point frames must be masked by the
        caller.

    Notes
    -----
    Pelvis   four-point rigid fit of Sacrum/Back/Hip(L/R), relative to world.
    Thorax   four-point rigid fit of Back/Neck/Shoulder(L/R), relative to Pelvis.
    Head     frame formed by Head−Neck and Nose−Head, relative to Thorax.
    Shoulder incremental angle of the upper-arm frame (Elbow−Shoulder,
             Wrist−Elbow) relative to the coarse Thorax frame, via
             R_trunk^T @ R_arm.
    Hip      likewise, hip frame relative to the coarse Pelvis frame.
    Elbow/Knee  |dθ/dt| of the three-point flexion angle.
    When the flexion angle approaches 0 (limb straight), the Shoulder/Hip
    frames become unstable and can produce spikes.
    """
    dt = 1.0 / fps if fps else float(np.median(np.diff(df_pos.index.to_numpy(dtype=float))))

    P = {}
    for name in df_pos.columns.get_level_values(0).unique():
        P[name] = df_pos[name][list(AXES)].to_numpy(dtype=float)

    R_pel = kabsch_frames(P, _PELVIS_PTS, ('Sacrum', 'Back'), ('Hip(L)', 'Hip(R)'))
    R_tho = kabsch_frames(P, _THORAX_PTS, ('Back', 'Neck'), ('Shoulder(L)', 'Shoulder(R)'))
    R_head = make_frame(P['Head'] - P['Neck'], P['Nose'] - P['Head'])

    R_up = make_frame(P['Neck'] - P['Back'], P['Shoulder(R)'] - P['Shoulder(L)'])
    R_low = make_frame(P['Back'] - P['Sacrum'], P['Hip(R)'] - P['Hip(L)'])

    out = {
        'Pelvis': rot_speed(R_pel, dt),
        'Thorax': rot_speed(_T(R_pel) @ R_tho, dt),
        'Head': rot_speed(_T(R_tho) @ R_head, dt),
    }
    limbs = (('Shoulder', 'Elbow', 'Wrist', R_up),
             ('Hip', 'Knee', 'Ankle', R_low))
    for prox, mid, dist, R_trunk in limbs:
        for s in ('L', 'R'):
            p, m, d = f'{prox}({s})', f'{mid}({s})', f'{dist}({s})'
            R_seg = make_frame(P[m] - P[p], P[d] - P[m])
            out[p] = rot_speed(_T(R_trunk) @ R_seg, dt)
            bend = bend_angle(P[p], P[m], P[d])
            w = np.full(len(bend), np.nan)
            w[1:] = np.abs(np.diff(bend)) / dt
            out[m] = w

    return pd.DataFrame(out, index=df_pos.index)[LOCAL_ANGVEL_COLUMNS]


# ─────────────────────────────────────────────────────────────────────────────
# Kinematics tables saved per block
# ─────────────────────────────────────────────────────────────────────────────
KINEMATICS_FPS = 10                # sampling rate of the saved kinematics tables (Hz)


def ecog_frame_time(block: str, fixed_fps: bool = True,
                    agg: str = "mean") -> np.ndarray:
    """
    Time (seconds, ECoG timeline) of every aligned frame row.

    The frame axis is mapped onto the ECoG timeline with the video-to-ECoG model
    saved by the browser; before synchronization the ``video_recording`` onset
    of the annotation table is used instead, so the axis stays usable on the
    acquisition clock.

    Parameters
    ----------
    block : str
        Block identifier, e.g. 'A00'.
    fixed_fps : bool
        Time axis of the frame index: linear in the frame index when True,
        built from the per-camera clocks otherwise.
    agg : {'mean', 'median'}
        Aggregation across cameras when ``fixed_fps`` is False.

    Returns
    -------
    numpy.ndarray
        Frame times in seconds on the ECoG timeline.
    """
    axis = np.asarray(frame_time(block, fixed_fps=fixed_fps, agg=agg), dtype=float)
    try:
        slope, intercept = load_sync_model(block)
    except FileNotFoundError:
        onset, _ = get_video_recording(block)
        slope, intercept = 1.0, float(onset or 0.0)
        print(f"[kinematics] no video sync model; using video_recording onset "
              f"{intercept:.3f} s")
    return slope * axis + intercept


def import_pos_ecog(block: str, fixed_fps: bool = True,
                    agg: str = "mean") -> pd.DataFrame:
    """
    Keypoint positions indexed by ECoG time (seconds, origin = first raw sample).

    Parameters
    ----------
    block : str
        Block identifier, e.g. 'A00'.
    fixed_fps : bool
        Time axis of the frame index, passed to `ecog_frame_time`.
    agg : {'mean', 'median'}
        Aggregation across cameras when ``fixed_fps`` is False.

    Returns
    -------
    pandas.DataFrame
        Position data with a two-level column index (keypoint, dim) and time
        (seconds) as the index, sampled at the native video frame rate.
    """
    df_coor = import_coor(block)
    time = ecog_frame_time(block, fixed_fps=fixed_fps, agg=agg)
    if len(time) != len(df_coor):
        raise ValueError("Frame time axis and coordinate table differ in length")

    df_pos = pd.DataFrame(df_coor.to_numpy(dtype=float), index=time,
                          columns=df_coor.columns)
    df_pos.index.name = 'time'
    return df_pos


def _native_dt(df_pos: pd.DataFrame, fps: float = None) -> tuple:
    """Frame interval of the input table and its sampling rate."""
    if fps:
        return 1.0 / fps, float(fps)
    dt = float(np.median(np.diff(df_pos.index.to_numpy(dtype=float))))
    return dt, 1.0 / dt


def compute_global_kinematics(df_pos: pd.DataFrame, fps: float = None) -> pd.DataFrame:
    """
    Velocity and acceleration of every keypoint in the world frame.

    Parameters
    ----------
    df_pos : pandas.DataFrame
        Position data with a two-level column index (keypoint, x/y/z) and time
        (seconds) as the index.
    fps : float, optional
        Frame rate of df_pos; estimated from the index when None.

    Returns
    -------
    pandas.DataFrame
        Columns are a two-level index (keypoint, quantity) with vel_x/y/z,
        vel_norm, acc_x/y/z and acc_norm. The first row of each quantity is
        zero, as produced by the forward difference.
    """
    dt, _ = _native_dt(df_pos, fps)
    out = {}

    for keypoint in df_pos.columns.get_level_values(0).unique():
        pos = df_pos[keypoint][list(AXES)].to_numpy(dtype=float)
        vel = diff(pos, dt)
        cal_vector(out, keypoint, 'vel', vel, write_norm=True)
        acc = diff(vel, dt)
        cal_vector(out, keypoint, 'acc', acc, write_norm=True)

    df_out = pd.DataFrame(out, index=df_pos.index)
    df_out.columns = pd.MultiIndex.from_tuples(
        df_out.columns, names=['keypoint', 'quantity'])
    return df_out


def compute_local_kinematics(df_pos: pd.DataFrame, fps: float = None) -> pd.DataFrame:
    """
    Local angular speed and angular acceleration of every body part.

    The angular speed is the local quantity defined by `compute_local_angvel`
    (each part relative to its parent frame). The angular acceleration is its
    first difference.

    Parameters
    ----------
    df_pos : pandas.DataFrame
        Position data with a two-level column index (keypoint, x/y/z) and time
        (seconds) as the index.
    fps : float, optional
        Frame rate of df_pos; estimated from the index when None.

    Returns
    -------
    pandas.DataFrame
        Columns are a two-level index (keypoint, quantity) with angvel (deg/s)
        and angacc (deg/s²).
    """
    dt, _ = _native_dt(df_pos, fps)
    angvel = compute_local_angvel(df_pos, fps=1.0 / dt)

    out = {}
    for name in angvel.columns:
        w = angvel[name].to_numpy(dtype=float)
        out[(name, 'angvel')] = w
        a = np.full(len(w), np.nan)
        a[1:] = np.diff(w) / dt
        out[(name, 'angacc')] = a

    df_out = pd.DataFrame(out, index=angvel.index)
    df_out.columns = pd.MultiIndex.from_tuples(
        df_out.columns, names=['keypoint', 'quantity'])
    return df_out


def resample_kinematics(df_kin: pd.DataFrame,
                        fps: float = KINEMATICS_FPS) -> pd.DataFrame:
    """
    Resample a kinematic table onto a uniform grid with Akima interpolation.

    The grid spans the time range of df_kin at `fps`. Columns containing NaN
    (e.g. the first frame of the angular quantities) are filled by linear
    interpolation over their finite samples before the Akima fit.

    Parameters
    ----------
    df_kin : pandas.DataFrame
        Kinematic table with time (seconds) as the index.
    fps : float
        Target sampling rate, default 10 Hz.

    Returns
    -------
    pandas.DataFrame
        Resampled table with the same columns and a time index named 'time'.
    """
    time = df_kin.index.to_numpy(dtype=float)
    n_frames = int(np.floor((time[-1] - time[0]) * fps + 1e-9)) + 1
    grid = time[0] + np.arange(n_frames) / fps

    data = df_kin.to_numpy(dtype=float).copy()
    for j in range(data.shape[1]):
        y = data[:, j]
        ok = np.isfinite(y)
        if ok.sum() < 5:
            continue
        if not ok.all():
            y = np.interp(np.arange(len(y)), np.flatnonzero(ok), y[ok])
            data[:, j] = y

    out = Akima1DInterpolator(time, data)(grid)
    df_out = pd.DataFrame(out, index=grid, columns=df_kin.columns)
    df_out.index.name = 'time'
    return df_out


def save_kinematics(block: str, fps: float = KINEMATICS_FPS,
                    overwrite: bool = True, progress=None) -> dict:
    """
    Compute and save the global and local kinematics tables of a block.

    Motion quantities are computed from the positions of the ECoG timeline
    (see `import_pos_ecog`) at the native video frame rate, and only then
    resampled onto a uniform `fps` grid. Differentiating after the resampling
    would smooth the motion, so the order matters. Two CSV files are written to
    the block's recon directory:

        kinematics_global_<block>.csv   velocity / acceleration vectors
        kinematics_local_<block>.csv    local angular speed / acceleration

    Parameters
    ----------
    block : str
        Block identifier, e.g. 'A00'.
    fps : float
        Sampling rate of the saved tables, default 10 Hz.
    overwrite : bool
        Whether to overwrite existing files, default True.
    progress : callable, optional
        Called with a stage label string while the computation proceeds.

    Returns
    -------
    dict
        Paths of the two files plus frame count and time range.
    """
    def emit(msg):
        if progress is not None:
            progress(msg)

    emit('读取位置数据…')
    df_pos = import_pos_ecog(block)

    emit('计算全局运动学…')
    df_global = compute_global_kinematics(df_pos)
    emit('计算局部运动学…')
    df_local = compute_local_kinematics(df_pos)

    emit(f'重采样到 {fps:g} Hz…')
    df_global = resample_kinematics(df_global, fps=fps)
    df_local = resample_kinematics(df_local, fps=fps)

    emit('保存…')
    out_dir = path['movement'] / 'kinematics'
    out_dir.mkdir(parents=True, exist_ok=True)
    path_global = out_dir / f'kinematics_global_{block}.csv'
    path_local = out_dir / f'kinematics_local_{block}.csv'
    for file, df in ((path_global, df_global), (path_local, df_local)):
        if overwrite or not file.exists():
            df.to_csv(file, encoding='utf-8-sig')

    return dict(block=block, fps=fps, n_frames=len(df_global),
                t_start=float(df_global.index[0]), t_end=float(df_global.index[-1]),
                global_path=path_global, local_path=path_local)


# ─────────────────────────────────────────────────────────────────────────────
# Per-keypoint tracking gaps (bad_miss)
# ─────────────────────────────────────────────────────────────────────────────
MISS_DESCRIPTION = 'bad_miss'      # description of a tracking gap
MISS_MIN_CAMERAS = 2               # fewer cameras than this counts as a miss
MISS_PAD_FRAMES = 5                # frames added on both sides of every gap


def miss_spans_path(block: str):
    """Path of the derived per-keypoint ``bad_miss`` table of a block."""
    return get_annots_path(block, ANNOT_KIND_MISS)


def _pad_mask(mask: np.ndarray, pad: int) -> np.ndarray:
    """Grow a boolean frame mask by ``pad`` frames on both sides."""
    out = mask.astype(bool)
    for _ in range(int(pad)):
        grown = out.copy()
        grown[1:] |= out[:-1]
        grown[:-1] |= out[1:]
        out = grown
    return out


def _run_spans(mask: np.ndarray, time: np.ndarray) -> tuple:
    """(onset, duration) of the True runs of ``mask`` on the frame timeline."""
    edges = np.diff(np.concatenate([[False], mask, [False]]).astype(int))
    starts = np.flatnonzero(edges == 1)
    stops = np.flatnonzero(edges == -1)          # exclusive
    step = float(np.median(np.diff(time)))
    onset = time[starts]
    return onset, time[stops - 1] + step - onset


def _span_rows(keypoint, mask, time, pad, type_):
    """Span rows of one keypoint's padded gaps."""
    onset, duration = _run_spans(_pad_mask(mask, pad), time)
    return [{'onset': float(o), 'duration': float(d), 'description': MISS_DESCRIPTION,
             'channel': keypoint, 'type': type_} for o, d in zip(onset, duration)]


def miss_spans(block: str, pad: int = MISS_PAD_FRAMES) -> pd.DataFrame:
    """
    Per-keypoint tracking gaps of a block.

    A frame is a miss for a keypoint when fewer than `MISS_MIN_CAMERAS` cameras
    saw it, or when one of its coordinates is missing. Each gap is padded by
    ``pad`` frames on both sides, so a marker is wide enough to see and covers
    the differentiation / angle window. Gaps that end up touching or overlapping
    are merged into one span.

    Global kinematics has one row set per tracked keypoint. A local quantity is
    built from several keypoints, so its rows use the union of their gaps (see
    `LOCAL_ANGVEL_POINTS`).

    Parameters
    ----------
    block : str
        Block identifier, e.g. 'A00'.
    pad : int
        Frames added on both sides of every gap.

    Returns
    -------
    pandas.DataFrame
        Rows with the columns of `ANNOT_COLUMNS`: onset and duration on the
        ECoG timeline, description 'bad_miss', channel = keypoint, type
        'global_vel' or 'local_vel'.
    """
    df_coor = import_coor(block)
    ncams = df_coor.loc[:, (slice(None), 'ncams')]
    ncams.columns = ncams.columns.droplevel(1)
    time = ecog_frame_time(block)
    if len(time) != len(ncams):
        raise ValueError("Frame time axis and coordinate table differ in length")

    missing = ncams.to_numpy(dtype=float) < MISS_MIN_CAMERAS
    # A keypoint is also unusable when one of its coordinates is missing, even
    # if enough cameras reported it: a derived keypoint (e.g. Back, the mean of
    # two backpack markers) inherits its camera count from its sources.
    position = np.stack([df_coor.loc[:, (keypoint, ['x', 'y', 'z'])].to_numpy(dtype=float)
                         for keypoint in ncams.columns], axis=1)
    missing |= ~np.isfinite(position).all(axis=2)
    rows = []
    for index, keypoint in enumerate(ncams.columns):
        rows += _span_rows(keypoint, missing[:, index], time, pad, 'global_vel')
    for keypoint in LOCAL_ANGVEL_COLUMNS:
        columns = [ncams.columns.get_loc(point)
                   for point in LOCAL_ANGVEL_POINTS[keypoint]
                   if point in ncams.columns]
        rows += _span_rows(keypoint, missing[:, columns].any(axis=1), time, pad,
                           'local_vel')
    return pd.DataFrame(rows, columns=ANNOT_COLUMNS)


def save_miss_spans(block: str, pad: int = MISS_PAD_FRAMES) -> dict:
    """
    Compute and store the per-keypoint ``bad_miss`` spans of a block.

    The spans are derived from the camera counts, so they get their own table
    (`ANNOT_KIND_MISS`) instead of the manual tracking-jitter table. An existing
    table is replaced.

    Parameters
    ----------
    block : str
        Block identifier, e.g. 'A00'.
    pad : int
        Frames added on both sides of every gap.

    Returns
    -------
    dict
        Row counts per type, keypoint count and the output path.
    """
    spans = miss_spans(block, pad=pad)
    write_annots(block, spans, ANNOT_KIND_MISS)
    return dict(block=block, pad=pad,
                n_global=int((spans['type'] == 'global_vel').sum()),
                n_local=int((spans['type'] == 'local_vel').sum()),
                n_keypoints=int(spans['channel'].nunique()),
                path=miss_spans_path(block))


def import_miss_spans(block: str) -> pd.DataFrame:
    """
    Per-keypoint ``bad_miss`` spans of a block, as written by `save_miss_spans`.

    Parameters
    ----------
    block : str
        Block identifier, e.g. 'A00'.

    Returns
    -------
    pandas.DataFrame
        Rows with the columns of `ANNOT_COLUMNS`; empty when the table has not
        been computed yet.
    """
    return read_annots(block, ANNOT_KIND_MISS)

