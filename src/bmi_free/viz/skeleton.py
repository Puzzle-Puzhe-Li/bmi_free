"""
skeleton.py
-----------
Skeleton visualization module. It calls plot_skeleton.m in the assets/skeleton/
subdirectory next to this file through the MATLAB Engine API for Python,
keeping the drawing style consistent with viz_kinetics.m.

There are only two public interfaces:
    - plot_skeleton_grid(coor, ...)      single-frame / multi-frame grid
                                         subplots (single frame is a special
                                         case)
    - plot_skeleton_animation(coor, ...) export multiple frames to video

Dependencies:
    1. MATLAB is installed on this machine.
    2. Install the MATLAB Engine API for Python, one of:
         a) pip install matlabengine   (must match the local MATLAB version)
         b) cd "<matlabroot>/extern/engines/python" && python setup.py install
    3. An assets/skeleton/ subdirectory must exist next to this file, containing
       the plot_skeleton.m provided with this file (the 'grid'/'animation' two
       functions are merged into this one file and dispatched by the first
       argument mode, because MATLAB can only call the first function of a
       function file directly from outside).

Input conventions:
    coor : pd.DataFrame
        - index : time (frame number or timestamp)
        - columns : pd.MultiIndex, level-0 = keypoint name, level-1 = dim
          ('x','y','z' or other names)
        - the first 3 dims are taken as spatial coordinates (the dims are not
          required to be named xyz)

The skeleton connectivity (bones) is read by import_skeleton_config(); the
surface faces (translucent body plates) are read by import_skeleton_faces()
as an explicit, ordered triangle table. Both degrade gracefully when a keypoint
is missing: an edge/bridge is dropped or re-wired and a face referencing a
missing keypoint is dropped.

The indices argument of plot_skeleton_grid determines the drawing form
(corresponding to "matrix dimensionality"):
    - a single int / label (not a list)   : single frame — one subplot (1x1 grid)
    - a flat list[int|label] or None      : multi-frame — arranged into a grid
                                            automatically or by shape
    - a nested list[list[int|label]]      : multi-frame — grid layout given
                                            directly by the nested structure
                                            (each sub-list is one row of the
                                            grid; rows must have equal
                                            length), shape is ignored

Cage components (show_floor / show_poles / show_walls):
    All default to False. When enabled, the floor grid / climbing poles /
    walls of the training cage are drawn; the coordinates come from the
    commented-out corresponding code block in viz_kinetics.m and are fixed
    experimental-apparatus dimensions.

View:
    None (default): MATLAB uses (150, 10) (the original script default view).
    (az, el)      : follows MATLAB view(az, el) definition
                    (az: azimuth around the Z axis; el: elevation relative to
                    the XY plane).
"""

import os
import math
import tempfile

import numpy as np
import pandas as pd

from bmi_free.io import import_skeleton_config, import_skeleton_faces


# =========================================================
# Internal helpers: coordinates / connections
# =========================================================

def _coor_row_to_V(row):
    """
    Convert a single row of coor into an [N_keypoint, 3] numpy array.

    Take the first 3 dims of each keypoint as spatial coordinates, regardless of
    dim names.

    Parameters
    ----------
    row : pandas.Series or pandas.DataFrame
        Single- or multi-row coordinate data, with MultiIndex columns
        (keypoint, dim).

    Returns
    -------
    numpy.ndarray, shape (N_keypoint, 3)
        Keypoint spatial-coordinate array.
    """
    if isinstance(row, pd.DataFrame):
        return row.values[:, :3].astype(float)    
    
    keypoints = row.index.get_level_values(0).unique()
    coords = []
    for keypoint in keypoints:
        vals = row[keypoint].values
        coords.append(vals[:3].astype(float))
    return np.stack(coords, axis=0)  # [N_keypoint, 3]

def _row_keypoints(row):
    """
    Extract the keypoint-name list from a coor row.

    Parameters
    ----------
    row : pd.Series or pd.DataFrame
        Single- or multi-row coordinate data.

    Returns
    -------
    list of str
        Keypoint-name list.
    """
    if isinstance(row, pd.DataFrame):
        return row.index.tolist()
    return row.index.get_level_values(0).unique().tolist()

def _names_to_indices(name_pairs, keypoints, bridge_missing=True, k=None, verbose=False):
    """
    Convert a keypoint-name tuple list into a 0-based integer index matrix.

    An entry is skipped if any of its keypoints is not in `keypoints`. When
    `bridge_missing` is True and the entries are 2-node edges, a missing keypoint
    of degree 2 (a pass-through in a chain, e.g. an elbow between shoulder and
    wrist) is "collapsed": its two surviving neighbours are bridged so the
    chain does not break into two disconnected stubs. When `Back` is missing,
    the torso chain is kept connected by linking `Neck` and `Sacrum` directly.

    Parameters
    ----------
    name_pairs : list of list of str
        Keypoint-name tuple list, e.g. [['Shoulder', 'Elbow'], ...] for edges or
        [['Nose', 'Head', 'Neck'], ...] for faces.
    keypoints : list of str
        The full keypoint-name list actually present in the data.
    bridge_missing : bool
        If True, bridge degree-2 missing keypoints (only for 2-node edges).
    k : int or None
        Expected tuple length (2 for edges, 3 for faces). Used to shape the
        empty result when `name_pairs` is empty; None infers it from the
        first tuple (defaulting to 2).
    verbose : bool
        If True, print skipped entries and added bridges.

    Returns
    -------
    numpy.ndarray, shape (M, k)
        Integer index matrix; M ≤ len(name_pairs).
    """
    keypoint_index = {name: i for i, name in enumerate(keypoints)}
    present = set(keypoints)
    result = []
    for pair in name_pairs:
        missing = [n for n in pair if n not in keypoint_index]
        if missing:
            if verbose:
                print(f"skipping {pair}, missing keypoint: {missing}")
        else:
            result.append([keypoint_index[n] for n in pair])

    # Bridge degree-2 missing keypoints in a chain (only meaningful for 2-node edges).
    if bridge_missing and name_pairs and len(name_pairs[0]) == 2:
        neighbors = {}
        for a, b in name_pairs:
            neighbors.setdefault(a, set()).add(b)
            neighbors.setdefault(b, set()).add(a)
        existing = {tuple(sorted((a, b))) for a, b in name_pairs
                    if a in present and b in present}
        for keypoint, nbrs in neighbors.items():
            if keypoint in present or len(nbrs) != 2:
                continue
            a, b = sorted(nbrs)
            if a in present and b in present and (a, b) not in existing:
                result.append([keypoint_index[a], keypoint_index[b]])
                existing.add((a, b))
                if verbose:
                    print(f"bridging {a}-{b} (missing keypoint: {keypoint})")

        # Back is often absent from reduced keypoint sets; keep the torso chain
        # connected by linking Neck and Sacrum directly.
        key = tuple(sorted(('Neck', 'Sacrum')))
        if ('Back' not in present and 'Neck' in present and 'Sacrum' in present
                and key not in existing):
            result.append([keypoint_index['Neck'], keypoint_index['Sacrum']])
            existing.add(key)
            if verbose:
                print("bridging Neck-Sacrum (missing keypoint: Back)")

    if not result:
        if k is None:
            k = len(name_pairs[0]) if name_pairs else 2
        return np.empty((0, k), dtype=int)
    return np.array(result, dtype=int)


# =========================================================
# Internal helpers: bounds computation
# =========================================================

def _pad_bounds(bounds, pad=0.2):
    """
    Expand bounds outward so point spheres and line widths do not overflow
    the viewport edges.

    Parameters
    ----------
    bounds : list of float, length 6
        [xmin, xmax, ymin, ymax, zmin, zmax].
    pad : float
        Expansion ratio relative to each axis span, default 0.2. If an axis
        span is 0 (degenerate), fall back to pad times the mean span of the
        other axes.

    Returns
    -------
    list of float, length 6
        The expanded bounds.
    """
    xmin, xmax, ymin, ymax, zmin, zmax = bounds
    spans = np.array([xmax - xmin, ymax - ymin, zmax - zmin], dtype=float)
    nonzero = spans[spans > 0]
    fallback = float(nonzero.mean()) * pad if len(nonzero) else 1.0
    dx, dy, dz = [s * pad if s > 0 else fallback for s in spans]
    return [xmin - dx, xmax + dx, ymin - dy, ymax + dy, zmin - dz, zmax + dz]


def _compute_bounds(Vs):
    """
    Given a list of vertex arrays, return per-frame bounds and global bounds.

    Parameters
    ----------
    Vs : list of numpy.ndarray
        Vertex array for each frame, each of shape (N_keypoint, 3).

    Returns
    -------
    per_bounds : list of list of float
        [xmin, xmax, ymin, ymax, zmin, zmax] for each frame.
    global_bounds : list of float
        Global [xmin, xmax, ymin, ymax, zmin, zmax].
    """
    per_bounds = []
    for V in Vs:
        mins = V.min(axis=0)
        maxs = V.max(axis=0)
        per_bounds.append([mins[0], maxs[0], mins[1], maxs[1], mins[2], maxs[2]])

    arr = np.array(per_bounds)  # [n, 6]
    global_bounds = [
        arr[:, 0].min(), arr[:, 1].max(),   # x
        arr[:, 2].min(), arr[:, 3].max(),   # y
        arr[:, 4].min(), arr[:, 5].max(),   # z
    ]
    return per_bounds, global_bounds


def _parse_bounds(bounds, Vs, bound_scale='*1.1', keypoints=None):
    """
    Parse the bounds argument and return the unified
    [xmin, xmax, ymin, ymax, zmin, zmax] format.

    Parameters
    ----------
    bounds : str | list
        - 'auto' : compute the range automatically from the data
        - 'cage' : use the fixed cage range [[0,70], [0,100], [0,100]]
        - '{keypoint}_center' : centered on the given keypoint (its mean position
                             across all frames), expanding each axis outward;
                             at scale=1.0 it exactly encloses all keypoints of
                             all frames, e.g. 'Sacrum_center'.
        - [[xmin,xmax], [ymin,ymax], [zmin,zmax]] : 3x2 matrix
        - [min, max] : 1x2 matrix, shared by all three axes
    Vs : list of [N_keypoint, 3]
        Vertex data for all frames.
    bound_scale : str
        Range-scaling expression, e.g. '+5', '-5', '*1.5'.
    keypoints : list[str] | None
        Keypoint-name list, one-to-one with the row order of each frame in Vs;
        required when using '{keypoint}_center' syntax.

    Returns
    -------
    bounds : [xmin, xmax, ymin, ymax, zmin, zmax]
    """
    if isinstance(bounds, str):
        if bounds == 'auto':
            all_V = np.vstack(Vs) if Vs else None
            if all_V is None or len(all_V) == 0:
                raise ValueError("no data available to compute auto bounds")
            mins = all_V.min(axis=0)
            maxs = all_V.max(axis=0)
            raw_bounds = [mins[0], maxs[0], mins[1], maxs[1], mins[2], maxs[2]]
        elif bounds == 'cage':
            raw_bounds = [0, 70, 0, 100, 0, 100]
        elif bounds.endswith('_center'):
            keypoint_name = bounds[:-len('_center')]
            if keypoints is None:
                raise ValueError(
                    f"a keypoints list is required when using the '{{keypoint}}_center' syntax like '{bounds}'"
                )
            if keypoint_name not in keypoints:
                raise ValueError(f"keypoint {keypoint_name!r} not found; available: {keypoints}")
            j_idx = keypoints.index(keypoint_name)

            all_V = np.vstack(Vs) if Vs else None
            if all_V is None or len(all_V) == 0:
                raise ValueError(f"no data available to compute '{bounds}'")

            # Use the keypoint's average position across all frames as the center
            # (for a single frame, this is simply its own position)
            center_pos = np.mean([V[j_idx] for V in Vs], axis=0)
            # The maximum absolute offset of every point (all frames, all keypoints)
            # from this center along each axis, so scale=1.0 exactly encloses
            # all points on all three axes
            half_range = np.max(np.abs(all_V - center_pos), axis=0)

            raw_bounds = [
                center_pos[0] - half_range[0], center_pos[0] + half_range[0],
                center_pos[1] - half_range[1], center_pos[1] + half_range[1],
                center_pos[2] - half_range[2], center_pos[2] + half_range[2],
            ]
        else:
            raise ValueError(f"unknown bounds mode: {bounds!r}")
    elif isinstance(bounds, (list, tuple, np.ndarray)):
        bounds_arr = np.array(bounds).flatten()
        if len(bounds_arr) == 2:
            raw_bounds = [bounds_arr[0], bounds_arr[1]] * 3
        elif len(bounds_arr) == 6:
            raw_bounds = bounds_arr.tolist()
        else:
            raise ValueError(f"bounds length must be 2 or 6, got {len(bounds_arr)}")
    else:
        raise ValueError(f"wrong bounds type: {type(bounds)}")

    center = [
        (raw_bounds[0] + raw_bounds[1]) / 2,
        (raw_bounds[2] + raw_bounds[3]) / 2,
        (raw_bounds[4] + raw_bounds[5]) / 2,
    ]
    half_ranges = [
        (raw_bounds[1] - raw_bounds[0]) / 2,
        (raw_bounds[3] - raw_bounds[2]) / 2,
        (raw_bounds[5] - raw_bounds[4]) / 2,
    ]

    scale_str = bound_scale.strip()
    if scale_str.startswith('+') or scale_str.startswith('-'):
        delta = float(scale_str)
        new_half_ranges = [h + delta for h in half_ranges]
    elif scale_str.startswith('*'):
        factor = float(scale_str[1:])
        new_half_ranges = [h * factor for h in half_ranges]
    else:
        raise ValueError(f"invalid bound_scale format: {bound_scale!r}, supported: '+5', '-5', '*1.5'")

    new_half_ranges = [max(0.1, h) for h in new_half_ranges]

    return [
        center[0] - new_half_ranges[0], center[0] + new_half_ranges[0],
        center[1] - new_half_ranges[1], center[1] + new_half_ranges[1],
        center[2] - new_half_ranges[2], center[2] + new_half_ranges[2],
    ]


# =========================================================
# Internal helpers: frame selection / grid layout
# =========================================================

def _select_frames(coor, indices):
    """
    Select rows from coor based on indices (a flat list of int positions or
    labels, or None). Return (rows, row_labels).
    """
    if indices is None:
        rows = [coor.iloc[i] for i in range(len(coor))]
        row_labels = list(coor.index)
    else:
        rows, row_labels = [], []
        for idx in indices:
            if isinstance(idx, (int, np.integer)):
                rows.append(coor.iloc[idx])
                row_labels.append(coor.index[idx])
            else:
                rows.append(coor.loc[idx])
                row_labels.append(idx)
    return rows, row_labels


def _grid_shape(n, shape):
    """Determine the grid (n_rows, n_cols); when None, auto-arrange into a near-square."""
    if shape is None:
        n_cols = math.ceil(math.sqrt(n))
        n_rows = math.ceil(n / n_cols)
    else:
        n_rows, n_cols = shape
        if n_rows * n_cols < n:
            raise ValueError(
                f"shape=({n_rows},{n_cols}) has {n_rows*n_cols} cells in total, "
                f"not enough for {n} frames; please enlarge shape."
            )
    return n_rows, n_cols


def _is_nested(indices):
    """Whether indices is a "nested list" (each element is itself a
    list/tuple/ndarray), meaning the caller directly specified the grid
    layout."""
    if indices is None:
        return False
    if isinstance(indices, np.ndarray):
        return indices.ndim == 2
    return (
        isinstance(indices, (list, tuple))
        and len(indices) > 0
        and isinstance(indices[0], (list, tuple, np.ndarray))
    )


def _normalize_frame_selection(coor, indices, shape):
    """
    Determine the drawing form automatically from the structure of indices
    and return (rows, labels, n_rows, n_cols, is_single).

    - indices is a single int/label (not list/tuple/ndarray):
        single frame, 1x1 grid ("2D matrix" semantics: one frame's V is
        N x 3).
    - indices is a flat list (or None, all rows):
        multi-frame, arranged into a grid by shape or automatically
        ("3D matrix" semantics: V_all is T x N x 3).
    - indices is a nested list[list[...]]:
        multi-frame, grid layout given directly by the nested structure,
        each sub-list is one row of the grid, all rows must have equal length
        ("4D matrix" semantics: the grid is n_rows x n_cols x N x 3), shape
        is ignored.
    """
    if indices is not None and not isinstance(indices, (list, tuple, np.ndarray)):
        rows, labels = _select_frames(coor, [indices])
        return rows, labels, 1, 1, True

    if _is_nested(indices):
        row_lens = {len(r) for r in indices}
        if len(row_lens) != 1:
            raise ValueError(f"nested indices rows must have equal length, got lengths: {row_lens}")
        n_rows = len(indices)
        n_cols = row_lens.pop()
        flat_indices = [idx for row in indices for idx in row]
        rows, labels = _select_frames(coor, flat_indices)
        return rows, labels, n_rows, n_cols, False

    rows, labels = _select_frames(coor, indices)
    n = len(rows)
    if n == 0:
        raise ValueError("no frames to draw; please check indices or coor.")
    if n == 1:
        return rows, labels, 1, 1, True
    n_rows, n_cols = _grid_shape(n, shape)
    return rows, labels, n_rows, n_cols, False


# =========================================================
# MATLAB engine management / export display
# =========================================================

# Directory containing plot_skeleton.m (asset directory, sibling of this file)
_MATLAB_SKELETON_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "assets", "skeleton"
)

# MATLAB engine singleton: lazily started and reused in-process, avoiding a slow MATLAB restart on every call
_MATLAB_ENGINE = None


def _get_matlab_engine():
    """Lazily start and return the single global MATLAB engine instance."""
    global _MATLAB_ENGINE
    if _MATLAB_ENGINE is None:
        try:
            import matlab.engine  # noqa: F401
        except ImportError as e:
            raise ImportError(
                "MATLAB Engine API for Python is required.\n"
                "Install it with one of:\n"
                "  1) pip install matlabengine   (must match your local MATLAB version)\n"
                "  2) cd \"<matlabroot>/extern/engines/python\" && python setup.py install"
            ) from e
        import matlab.engine
        print("starting MATLAB engine (the first call may take 10-20 seconds)...")
        _MATLAB_ENGINE = matlab.engine.start_matlab()
        _MATLAB_ENGINE.addpath(_MATLAB_SKELETON_DIR, nargout=0)
    return _MATLAB_ENGINE


def close_matlab_engine():
    """Manually close and release the current MATLAB engine session (call this
    when you need to fully terminate the MATLAB process)."""
    global _MATLAB_ENGINE
    if _MATLAB_ENGINE is not None:
        try:
            _MATLAB_ENGINE.quit()
        finally:
            _MATLAB_ENGINE = None


def _display_matlab_figure(eng, fig_handle, img_format="png", dpi=150):
    """
    Export a MATLAB figure window to a temporary image file, display it inline
    in the notebook, then delete the temporary file. This does not affect the
    .fig file specified by save_as (that is a separate, persistent file).
    """
    from IPython.display import display, Image, SVG

    suffix = ".png" if img_format == "png" else ".svg"
    tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    tmp_path = tmp.name
    tmp.close()  # close the handle first to avoid a file-locking conflict when MATLAB writes on Windows

    try:
        if img_format == "png":
            eng.exportgraphics(fig_handle, tmp_path, "Resolution", float(dpi), nargout=0)
            display(Image(filename=tmp_path))
        elif img_format == "svg":
            eng.exportgraphics(fig_handle, tmp_path, "ContentType", "vector", nargout=0)
            display(SVG(filename=tmp_path))
        else:
            raise ValueError(f"unknown img_format: {img_format!r}, choose 'png' or 'svg'")
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def _to_matlab_view(view):
    """
    Convert a Python view list into a MATLAB double array.

    Parameters
    ----------
    view : list or None
        The view-parameter list.

    Returns
    -------
    matlab.double
        A MATLAB-compatible double array.
    """
    import matlab
    return matlab.double(list(view)) if view is not None else matlab.double([])


def _to_matlab_idx(idx_arr):
    """
    Convert a 0-based numpy index matrix into a 1-based MATLAB double array.

    Parameters
    ----------
    idx_arr : numpy.ndarray
        The 0-based index matrix.

    Returns
    -------
    matlab.double
        A 1-based MATLAB index array; returns matlab.double([]) if empty.
    """
    import matlab
    return matlab.double((idx_arr + 1).tolist()) if len(idx_arr) else matlab.double([])


# =========================================================
# High-level interfaces
# =========================================================

def plot_skeleton_grid(
    coor,
    indices=None,
    shape=None,
    edges=None,
    faces=None,
    titles=None,
    bounds='auto',
    bound_scale='*1.1',
    save_as=None,
    show=True,
    img_format="png",
    dpi=150,
    subplot_size=(400, 400),
    **kwargs,
):
    """
    Draw a skeleton figure: a single frame or a multi-frame grid of subplots.
    A single frame is just the special case where the grid is exactly 1x1.

    Parameters
    ----------
    coor : pandas.DataFrame
        Skeleton coordinate table; index = frame (row),
        columns = MultiIndex(keypoint, dim).
    indices : int, label, list, list[list], or None
        Determines the drawing form:
        - single int / label            : single frame (one subplot)
        - flat list (or None = all rows): multi-frame, arranged into a grid
          by shape or automatically
        - nested list[list[...]]        : multi-frame, the grid layout is
          given directly by the nested structure (each sub-list is one row of
          the grid, all rows must have equal length); shape is ignored.
    shape : tuple of (int, int) or None
        Subplot grid (n_rows, n_cols) for the flat multi-frame case; None
        auto-arranges into a near-square. Ignored for nested indices (the
        grid shape is determined by the nested structure).
    edges : list or None
        Skeleton bone connections; None auto-calls
        import_skeleton_config(). A missing degree-2 keypoint is bridged
        (e.g. shoulder-wrist when the elbow is absent).
    faces : list or None
        Surface face table (ordered triangles, one per [keypoint_a, keypoint_b,
        keypoint_c]); None auto-calls import_skeleton_faces(). A face that
        references a missing keypoint is dropped.
    titles : list of str or None or False
        Title list for each subplot, length must match the number of frames;
        None uses frame index values as titles for multi-frame and no title
        for a single frame. False disables titles for all subplots.
    bounds : str or list, default 'auto'
        Axis range control:
        - 'auto' : compute automatically from the data range
        - 'cage' : use the fixed cage range [[0,70], [0,100], [0,100]]
        - [[xmin,xmax], [ymin,ymax], [zmin,zmax]] : 3x2 matrix per axis
        - [min, max] : 1x2 matrix, shared by all three axes
        All subplots share the same (padded) range.
    bound_scale : str, default '*1.1'
        Range-scaling expression relative to the current range center:
        '+5' / '-5' / '*1.5'.
    save_as : str or None
        If given, save the figure window as a .fig file (reopenable in MATLAB
        for continued interactive rotation/editing); default None, no save.
    show : bool
        Default True. Export the figure window to a temporary image, display
        it inline in the notebook, then delete the temporary image file
        immediately (does not affect the .fig retained by save_as).
    img_format : {'png', 'svg'}
        Image format for inline display when show=True, default 'png'.
    dpi : int
        Export resolution when img_format='png', default 150.
    subplot_size : tuple of (int, int)
        Pixel size (width, height) of each subplot in the multi-subplot case,
        used to set the figure size.
    **kwargs
        Extra arguments forwarded to the MATLAB plot_skeleton entry point.
        Common drawing options (valid in both grid and animation modes):
        color_limb (bool): color left/right limbs blue/red, default False;
        marker_keypoint (bool): use distinct markers for midline/left/right
        keypoints, default False; vert_color (Nx3 or single RGB): keypoint color;
        vert_size (float): keypoint marker size; line_width (float): edge line
        width; leg_ratio (float): multiplier applied to leg-edge width;
        face_color / face_alpha / edge_color: triangle-face appearance;
        show_floor / show_poles / show_walls / show_axis / visible / view.

    Returns
    -------
    matlab.engine.MatlabEngine figure handle
        MATLAB figure handle; can be passed on to eng.savefig, etc.

    Examples
    --------
    >>> plot_skeleton_grid(coor, indices=46910)                       # single frame
    >>> plot_skeleton_grid(coor, indices=[0, 10, 20, 30], shape=(2, 2))
    >>> plot_skeleton_grid(coor, indices=[[0, 1, 2], [3, 4, 5]])       # explicit 2x3 grid
    >>> plot_skeleton_grid(coor.iloc[::50], show_floor=True)
    """

    import matlab

    if edges is None:
        edges = import_skeleton_config()
    if faces is None:
        faces = import_skeleton_faces()

    if isinstance(coor, pd.DataFrame) and not isinstance(coor.columns, pd.MultiIndex):
        # coor is itself a single frame of keypoint coordinates (index=keypoint, columns=dim), e.g. df_pc[block]
        rows, labels, n_rows, n_cols, is_single = [coor], [None], 1, 1, True
    else:
        rows, labels, n_rows, n_cols, is_single = _normalize_frame_selection(coor, indices, shape)

    n = len(rows)

    if titles is None:
        titles = [] if is_single else [
            f"{t:.1f}" if isinstance(t, (int, float, np.floating)) else str(t)
            for t in labels
        ]
    elif not titles:
        titles = [''] * n
    elif len(titles) < n:
        raise ValueError(f"titles length ({len(titles)}) is less than the number of frames ({n}).")

    keypoints = _row_keypoints(rows[0])
    edge_idx = _names_to_indices(edges, keypoints)
    tri_idx = _names_to_indices(faces, keypoints, bridge_missing=False, k=3)

    Vs = [_coor_row_to_V(row) for row in rows]

    if isinstance(bounds, str) or isinstance(bounds, (list, tuple, np.ndarray)):
        global_bounds = _parse_bounds(bounds, Vs, bound_scale, keypoints=keypoints)
    else:
        _, global_bounds = _compute_bounds(Vs)
        global_bounds = _pad_bounds(global_bounds)
    bounds_list = [global_bounds for _ in Vs]

    eng = _get_matlab_engine()

    V_all = np.stack(Vs, axis=0)  # [T, N, 3]
    T, N, _ = V_all.shape
    # matlab.double requires size paired with a flattened sequence laid out in column-major (Fortran) order
    V_all_m = matlab.double(V_all.flatten(order="F").tolist(), size=(T, N, 3))
    edges_m = _to_matlab_idx(edge_idx)
    faces_m = _to_matlab_idx(tri_idx)
    bounds_all_m = matlab.double(np.array(bounds_list).tolist())

    fig_handle = eng.plot_skeleton(
        "grid", V_all_m, edges_m, faces_m, bounds_all_m, titles, keypoints,
        float(n_rows), float(n_cols),
        kwargs,
        nargout=1,
    )

    if not is_single:
        w, h = subplot_size
        eng.set(fig_handle, "position", np.array([0, 0, w * n_cols, h * n_rows]), nargout=0)

    if show:
        _display_matlab_figure(eng, fig_handle, img_format=img_format, dpi=dpi)

    if save_as:
        eng.print(fig_handle, save_as, '-dpdf', '-vector', nargout=0)

    return eng


def plot_skeleton_animation(
    coor,
    edges=None,
    faces=None,
    fps=30,
    filename="animation.mp4",
    bounds='auto',
    bound_scale='*1.1',
    visible=True,
    view=None,
    show_floor=False,
    show_poles=False,
    show_walls=False,
    show_axis=False,
    **kwargs,
):
    """
    Render a frame-by-frame animation and export it as a video.

    Pass all frames to MATLAB at once; MATLAB loops internally to update the
    graphics objects and write the video (consistent with the plotAnimation
    logic in the original viz_kinetics.m), so the whole animation needs only
    one MATLAB Engine call, which is efficient.

    Note: when the frame count is very large (tens of thousands of frames),
    the one-shot transfer plus video writing takes a long time; allow enough
    time, or first slice the needed segment with coor.iloc[a:b] before
    calling.

    Parameters
    ----------
    coor : pandas.DataFrame
        Frame sequence to render (recommended to pass a pre-sliced segment,
        e.g. coor.iloc[2400:2700]).
    edges : list or None
        Skeleton bone connections; None auto-calls
        import_skeleton_config(). A missing degree-2 keypoint is bridged.
    faces : list or None
        Surface face table (ordered triangles); None auto-calls
        import_skeleton_faces(). A face referencing a missing keypoint is
        dropped.
    fps : int
        Frame rate, default 30.
    filename : str
        Output mp4 file path.
    bounds : str or list, default 'auto'
        Axis range control, same meaning as plot_skeleton_grid; all frames
        share the same range during the animation (computed once from all
        frames to be rendered and kept fixed across frames).
    bound_scale : str, default '*1.1'
        Range-scaling expression, same meaning as plot_skeleton_grid.
    visible : bool
        Whether to pop up the MATLAB figure window, default True.
    view : tuple or None
        Camera angle (az, el); None uses the default.
    show_floor : bool
        Whether to draw the ground grid, default False.
    show_poles : bool
        Whether to draw the training-cage climbing poles, default False.
    show_walls : bool
        Whether to draw the wall grid and labels, default False.
    show_axis : bool
        Whether to draw axis ticks, default False.

    Examples
    --------
    >>> plot_skeleton_animation(coor.iloc[2400:2700], filename="demo.mp4")
    >>> plot_skeleton_animation(coor.iloc[2400:2700], show_floor=True, show_poles=True, view=(60, 15))
    """
    import matlab

    if edges is None:
        edges = import_skeleton_config()
    if faces is None:
        faces = import_skeleton_faces()

    keypoints = coor.iloc[0].index.get_level_values(0).unique().tolist()
    edge_idx = _names_to_indices(edges, keypoints)
    tri_idx = _names_to_indices(faces, keypoints, bridge_missing=False, k=3)

    Vs = [_coor_row_to_V(coor.iloc[i]) for i in range(len(coor))]

    if isinstance(bounds, str) or isinstance(bounds, (list, tuple, np.ndarray)):
        parsed_bounds = _parse_bounds(bounds, Vs, bound_scale, keypoints=keypoints)
    else:
        _, parsed_bounds = _compute_bounds(Vs)
        parsed_bounds = _pad_bounds(parsed_bounds)

    eng = _get_matlab_engine()

    V_all = np.stack(Vs, axis=0)  # [T, N, 3]
    T, N, _ = V_all.shape
    V_all_m = matlab.double(V_all.flatten(order="F").tolist(), size=(T, N, 3))
    edges_m = _to_matlab_idx(edge_idx)
    faces_m = _to_matlab_idx(tri_idx)
    bounds_m = matlab.double(list(parsed_bounds))
    view_m = _to_matlab_view(view if view is not None else (150, 10))
    extra = []
    for k, v in kwargs.items():
        if isinstance(v, np.ndarray):
            v = matlab.double(v.tolist())
        extra += [k, v]    

    eng.plot_skeleton(
        "animation", V_all_m, edges_m, faces_m, bounds_m, keypoints, float(fps), filename,
        "visible", bool(visible),
        "show_floor", bool(show_floor),
        "show_poles", bool(show_poles),
        "show_walls", bool(show_walls),
        "show_axis", bool(show_axis),
        "view", view_m,
        *extra,
        nargout=0,
    )
    print(f"video saved: {filename}")



def compute_rdm(df: pd.DataFrame) -> np.ndarray:
    """
    df: index is the 17 keypoint names (e.g. Nose, Head, Neck...), columns are
    coordinates (PC0, PC1, PC2... any dimension).
    Returns: condensed RDM vector (length = 17*16/2 = 136).
    """
    if len(df) != 17:
        raise ValueError(f"expected 17 keypoints, but got {len(df)}")
    return pdist(df.to_numpy(dtype=float), metric='euclidean')


def compute_rsa_similarity(df1: pd.DataFrame, df2: pd.DataFrame, method='spearman') -> dict:
    """
    Compute the RSA similarity between two skeletons (df1, df2).
    df1 and df2 must have the same index (keypoint-name) order, but the number
    of columns may differ (dimensions need not match).
    """
    # Align the keypoint order on both sides (reorder df2 to match df1's order)
    df2 = df2.loc[df1.index]

    rdm1 = compute_rdm(df1)
    rdm2 = compute_rdm(df2)

    corr_func = spearmanr if method == 'spearman' else pearsonr
    corr, pval = corr_func(rdm1, rdm2)

    return {'corr': corr, 'pval': pval, 'rdm1': rdm1, 'rdm2': rdm2}


def get_triangular_faces(edges):
    """
    Derive all triangular faces (3 keypoints pairwise connected) from skeleton
    edges. These triangles are treated as "faces" on the body, used to detect
    whether other edges pass through them.

    edges: edge table in [[a, b], [b, c], ...] form
    Returns: list of (keypoint_a, keypoint_b, keypoint_c) triples.
    """
    G = nx.Graph()
    G.add_edges_from(edges)

    faces = []
    nodes = list(G.nodes)
    for a, b, c in combinations(nodes, 3):
        if G.has_edge(a, b) and G.has_edge(b, c) and G.has_edge(a, c):
            faces.append((a, b, c))
    return faces


def segment_triangle_intersect(p0, p1, v0, v1, v2, epsilon=1e-8):
    """
    Möller–Trumbore algorithm: determine whether the segment p0->p1 passes
    through triangle v0, v1, v2.
    Returns (intersects, intersection point or None).
    """
    d = p1 - p0
    edge1 = v1 - v0
    edge2 = v2 - v0
    h = np.cross(d, edge2)
    a = np.dot(edge1, h)
    if abs(a) < epsilon:
        return False, None  # parallel to the triangle

    f = 1.0 / a
    s = p0 - v0
    u = f * np.dot(s, h)
    if u < 0.0 or u > 1.0:
        return False, None

    q = np.cross(s, edge1)
    v = f * np.dot(d, q)
    if v < 0.0 or u + v > 1.0:
        return False, None

    t = f * np.dot(edge2, q)
    # t must fall strictly inside (0,1), excluding coincident endpoints / shared vertices
    if epsilon < t < 1 - epsilon:
        point = p0 + t * d
        return True, point
    return False, None


def compute_crossings(df, edges=None, epsilon=1e-8, return_details=False):
    """
    Compute how many triangular faces (derived from the skeleton itself) each
    edge of the skeleton passes through, along with the specific triangles and
    intersection points.

    df: index is keypoint names (Nose, Head...), columns are coordinates
        (3 dimensions required)
    edges: edge table; default uses import_skeleton_config()

    Returns:
      summary: (int) crossing count
      details: {edge(tuple): [{'triangle': (three points), 'point': intersection}, ...]}
    """
    if edges is None:
        edges = import_skeleton_config()

    faces = get_triangular_faces(edges)

    summary = {}
    details = {}
    keypoints = df.index.to_list()

    for a_name, b_name in edges:
        # if a_name in df.index and b_name in df.index:
        if not {a_name, b_name} <= set(keypoints):
            continue
        
        p0 = df.loc[a_name].to_numpy(dtype=float)
        p1 = df.loc[b_name].to_numpy(dtype=float)
        edge_key = (a_name, b_name)
        details[edge_key] = []

        for face in faces:
            # skip when the edge shares a vertex with the face (they are inherently connected, not a "crossing")
            if a_name in face or b_name in face:
                continue
            if not set(face) <= set(keypoints):
                
                continue

            v0 = df.loc[face[0]].to_numpy(dtype=float)
            v1 = df.loc[face[1]].to_numpy(dtype=float)
            v2 = df.loc[face[2]].to_numpy(dtype=float)

            hit, point = segment_triangle_intersect(p0, p1, v0, v1, v2, epsilon)
            if hit:
                details[edge_key].append({'triangle': face, 'point': point})

        summary[edge_key] = len(details[edge_key])

    if return_details:
        return sum(summary.values()), details
    else:
        return sum(summary.values())

def compute_skeleton_prop(df_pc, rdm_r=True, df_pc_vel=None, **kwargs):
    """
    Compute skeleton property metrics (crossing count, mean distance, RDM
    correlation coefficient).

    Parameters
    ----------
    df_pc : pandas.DataFrame
        Skeleton principal-component coordinates; index is keypoint names,
        columns are PC dimensions.
    rdm_r : bool
        If True, compute the RDM correlation coefficient with velocity PCs.
    df_pc_vel : pandas.DataFrame, optional
        Velocity PC data; None auto-calls import_pc to load.
    **kwargs
        Extra arguments forwarded to import_pc.

    Returns
    -------
    pandas.Series
        A series containing metrics such as n_cross, d, and rdm_r (optional).
    """
    prop = {}
    n_cross = compute_crossings(df_pc)
    prop['n_cross'] = n_cross
    prop['d'] = np.mean(compute_rdm(df_pc))

    if rdm_r:
        if df_pc_vel is None:
            df_pc_vel = import_pc(**kwargs)
        res = compute_rsa_similarity(df_pc, df_pc_vel)
        prop['rdm_r'] = res['corr']

    return pd.Series(prop)