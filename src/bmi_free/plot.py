import json
import os
import re
import time
import inspect
from pathlib import Path

import numpy as np
import pandas as pd

from matplotlib import pyplot as plt
from matplotlib.colors import Colormap
import matplotlib.ticker as ticker
import matplotlib.gridspec as gridspec
import mne

from bmi_free.io import path


def _load_palette():
    """Load the color palette from ``palette.json`` in the config folder."""
    with open(path['config'] / 'palette.json', encoding='utf-8') as f:
        return json.load(f)


palette = _load_palette()
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.colors import Normalize
from itertools import product, combinations


KEYPOINT_ABBREVIATIONS = {'Shoulder': 'Shldr'}    # long keypoint names, shortened for narrow labels

MONKEY_LABELS = {'A': 'Mk. A', 'B': 'Mk. B', 'C': 'Mk. C'}


def monkey_label(name):
    """Display label of a monkey, e.g. ``'A'`` or ``'Monkey A'`` -> ``'Mk. A'``."""
    text = str(name).strip()
    if text in MONKEY_LABELS:
        return MONKEY_LABELS[text]
    if text.lower().startswith('monkey '):
        text = text.split(' ', 1)[1]
    if text in MONKEY_LABELS:
        return MONKEY_LABELS[text]
    return f'Mk. {text}' if len(text) == 1 else text


def keypoint_label(name):
    """Display label of a keypoint, e.g. ``'Shoulder(L)'`` becomes ``'Shldr. (L)'``.

    Abbreviated names end with a dot, and the side suffix is separated by a
    space. Call it wherever a keypoint name is shown to the user; data lookups
    keep the raw name.
    """
    text = str(name).strip()
    for full, short in KEYPOINT_ABBREVIATIONS.items():
        if text.lower().startswith(full.lower()):
            text = short + '.' + text[len(full):]
            break
    match = re.match(r'^(.*?)\s*\(([^)]*)\)$', text)
    if match:
        text = f'{match.group(1)} ({match.group(2)})'
    return text


def _infer_x(data):
    """Infer the x-axis column for PLS result plots."""
    keys = [i for i in data.columns if i not in ['r', 'monkey', 'keypoint']]
    return keys[0] if keys else 'keypoint'


def plot_r(data, plot_fun=None, rot_x=False, ax=None, ylim=(0, .8),
           legend=True, legend_title='Monkey', **kwargs):
    """Plot PLS r values as a bar plot or other statistical plot.

    The monkey colors are fixed by ``palette['monkey']`` and the legend shows
    the display labels from ``monkey_label`` (e.g. ``'Mk. A'``). ``data`` can
    be a result DataFrame or a CSV path.
    """
    import seaborn as sns

    if plot_fun is None:
        plot_fun = sns.barplot
    df_r = pd.read_csv(data) if isinstance(data, (str, Path)) else data.copy()
    if 'keypoint' in df_r.index.names:
        df_r = df_r.reset_index(['keypoint']).reset_index()
    if 'monkey' in df_r.columns:
        df_r['monkey'] = df_r['monkey'].map(monkey_label)
    x = kwargs.pop('x', _infer_x(df_r))
    y = kwargs.pop('y', 'r')
    n_x = df_r[x].unique().size if x is not None else 1
    monkey_palette = {monkey_label(k): v for k, v in palette['monkey'].items()}
    palette_arg = kwargs.pop('palette', monkey_palette)

    standalone = ax is None
    if standalone:
        ax = plt.gca()
    else:
        plt.sca(ax)
    plot_fun(
        data=df_r,
        x=x,
        y=y,
        hue='monkey',
        palette=palette_arg,
        legend=legend,
        ax=ax,
        **kwargs
    )
    if legend:
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(handles, labels, title=legend_title, ncol=2)

    ax.set_yticks(np.arange(0, 1, 0.05), minor=True)
    ax.set_ylim(*ylim)

    if standalone and plt.gcf().axes.index(ax) == 0:
        plt.gcf().set_size_inches(n_x * 0.5, 3)
    if x == 'keypoint' or rot_x:
        ax.tick_params(axis='x', labelrotation=30)
        plt.setp(ax.get_xticklabels(), ha='right')


def plot_cube_faces(data, cmap='viridis', vmin=None, vmax=None,
                     elev=25, azim=-45, figsize=(8, 8),
                     title=None, ax=None):
    """
    Take a 3D array data[nx, ny, nz] and draw pcolormesh-style plots on the
    three visible outer faces of a cube (top face z=nz-1, front face y=0,
    side face x=nx-1).

    Parameters
    ----------
    data : numpy.ndarray, shape (nx, ny, nz)
        3D data.
    cmap : str or matplotlib.colors.Colormap
        Colormap, default 'viridis'.
    vmin : float, optional
        Lower color bound, default is the global min of data.
    vmax : float, optional
        Upper color bound, default is the global max of data.
    elev : float
        3D view elevation, default 25.
    azim : float
        3D view azimuth, default -45.
        The default (25, -45) corresponds to the x=nx-1, y=0, z=nz-1 faces
        facing the camera. If you change the view, check that the exposed
        faces are still correct.
    figsize : tuple of (float, float)
        Figure size, default (8, 8).
    title : str, optional
        Figure title.
    ax : matplotlib.axes.Axes, optional
        Draw on an existing 3D axes if given, otherwise create a new figure.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure object.
    ax : matplotlib.axes.Axes
        3D axes.
    mappable : matplotlib.cm.ScalarMappable
        Can be used to add a colorbar.
    """
    data = np.asarray(data)
    if data.ndim != 3:
        raise ValueError(f"data must be a 3D array, current shape={data.shape}")
    nx, ny, nz = data.shape

    if vmin is None:
        vmin = np.nanmin(data)
    if vmax is None:
        vmax = np.nanmax(data)
    norm = Normalize(vmin=vmin, vmax=vmax)
    cmap = plt.get_cmap(cmap)

    if ax is None:
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection='3d')
    else:
        fig = ax.figure

    def draw(X, Y, Z, values):
        facecolors = cmap(norm(values))
        ax.plot_surface(X, Y, Z, facecolors=facecolors,
                         rstride=1, cstride=1, shade=False,
                         linewidth=0, antialiased=False)

    # Grid coordinates use integer-index boundaries (0..n) so each voxel maps to one color cell
    xg = np.arange(nx + 1)
    yg = np.arange(ny + 1)
    zg = np.arange(nz + 1)

    # ---- Top face z = nz (use data[:, :, -1]) ----
    X, Y = np.meshgrid(xg, yg, indexing='ij')
    Z = np.full_like(X, nz, dtype=float)
    draw(X, Y, Z, data[:, :, -1])

    # ---- Front face y = 0 (use data[:, 0, :]) ----
    X, Z = np.meshgrid(xg, zg, indexing='ij')
    Y = np.zeros_like(X, dtype=float)
    draw(X, Y, Z, data[:, 0, :])

    # ---- Side face x = nx (use data[-1, :, :]) ----
    Y, Z = np.meshgrid(yg, zg, indexing='ij')
    X = np.full_like(Y, nx, dtype=float)
    draw(X, Y, Z, data[-1, :, :])

    # Cube outline (optional, enhances depth perception)
    r_x, r_y, r_z = [0, nx], [0, ny], [0, nz]
    corners = np.array(list(product(r_x, r_y, r_z)))
    for s, e in combinations(corners, 2):
        diffs = np.abs(s - e)
        if np.sum(diffs > 0) == 1:  # only connect vertices on the same edge
            ax.plot3D(*zip(s, e), color="k", linewidth=0.8, alpha=0.4)

    ax.set_xlim(0, nx)
    ax.set_ylim(0, ny)
    ax.set_zlim(0, nz)
    ax.set_box_aspect([nx, ny, nz])
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()

    if title:
        ax.set_title(title)

    mappable = cm.ScalarMappable(norm=norm, cmap=cmap)
    mappable.set_array([])
    return fig, ax, mappable

class NMTECoGMapper:
    """
    Python wrapper class for calling the MATLAB function nmt_ecog_map,
    with support for batch visualization layouts by sample × group.
    """

    # ======================================================================
    # Initialization and basic configuration
    # ======================================================================

    def __init__(self, maptmp='ecog64_20250606', matlab_engine=None, **kwargs):
        """
        Initialize the mapper and start the MATLAB engine.

        Parameters
        ----------
        maptmp : str
            Electrode layout template name.
        matlab_engine : matlab.engine.MatlabEngine | None
            An existing MATLAB engine instance.
        """
        import matlab.engine

        if matlab_engine is None:
            self.eng = matlab.engine.start_matlab()
        else:
            self.eng = matlab_engine

        self.set_maptmp(maptmp)

        # Default ft_cfg
        self._ft_cfg = None
        self.set(**kwargs)

        # Start FieldTrip
        while not self.eng:
            time.sleep(0.5)
        self.eng.ft_defaults(nargout=0)

    def set_maptmp(self, maptmp):
        """Set the electrode layout template."""
        self.maptmp = maptmp

    # ======================================================================
    # ft_sourceplot parameter configuration
    # ======================================================================

    def set(self,
            method='surface', anaparameter=None, funparameter='powspctrm',
            maskparameter=None, maskstyle='opacity', downsample=1, atlas=None,
            visible='off', figure='yes', position=[1, 1, 3.6, 4.5], renderer='opengl',
            funcolormap='jet', funcolorlim=None, colorbar='yes',
            colorbartext='', latency=None, avgovertime='no', frequency=None,
            avgoverfreq='no', opacitymap='auto', opacitylim='auto', roi=None,
            location=None, locationcoordinates='head', crosshair='yes',
            axis='on', queryrange=1, clim=None, nslices=1, slicerange='auto',
            slicedim=3, title=None, figurename=None, surffile=None,
            surfinflated=None, surfdownsample=1, interpmethod='sphere_weighteddistance',
            projvec=None, projcomb='mean', projweight=None, projthresh=None,
            sphereradius=5, distmat=None, camlight='no', facecolor=None,
            vertexcolor='curv', edgecolor='none', cloudtype='cloud',
            radius=4, colorgrad='white', slice='none', ori='y',
            slicepos='auto', nslices_cloud=1, minspace=1, flip=None,
            interactive='yes', voxelratio='data', axisratio='data',
            inputfile=None
            ):
        """
        Set FieldTrip ft_sourceplot configuration parameters.

        Parameters
        ----------
        method : str
            Visualization method, e.g. 'surface', 'ortho', 'slice',
            'glassbrain'.
        anaparameter : str, optional
            Anatomical data field name.
        funparameter : str
            Functional-parameter field name, default 'powspctrm'.
        maskparameter : str, optional
            Opacity-mask field name.
        maskstyle : str
            Mask style, default 'opacity'.
        downsample : int
            Downsampling factor, default 1.
        atlas : str, optional
            Atlas filename.
        visible : str
            Whether the figure is visible, default 'off'.
        figure : str
            Whether to open a new figure, default 'yes'.
        position : list
            Figure position and size [left, bottom, width, height].
        renderer : str
            Renderer, default 'opengl'.
        funcolormap : str or matplotlib Colormap
            Functional-data colormap, default 'jet'.
        funcolorlim : list, optional
            Functional-data color range [min, max].
        colorbar : str
            Whether to show a colorbar, 'yes' or 'no'.
        colorbartext : str
            Text next to the colorbar.
        latency : float or str, optional
            Time range (seconds).
        avgovertime : str
            Whether to average over time, default 'no'.
        frequency : float or str, optional
            Frequency range (Hz).
        avgoverfreq : str
            Whether to average over frequency, default 'no'.
        opacitymap : str
            Opacity map, default 'auto'.
        opacitylim : str
            Opacity range, default 'auto'.
        roi : str or list of str, optional
            Region of interest.
        location : optional
            Slice position.
        locationcoordinates : str
            Position coordinate system, default 'head'.
        crosshair : str
            Whether to show the crosshair, default 'yes'.
        axis : str
            Whether to show axes, default 'on'.
        queryrange : int
            Atlas query range, default 1.
        clim : list, optional
            Anatomical MRI color range.
        nslices : int
            Number of slices, default 1.
        slicerange : str
            Slice range, default 'auto'.
        slicedim : int
            Slice dimension (1=x, 2=y, 3=z), default 3.
        title : str, optional
            Figure title.
        figurename : str, optional
            Figure window title.
        surffile : str, optional
            Surface file path.
        surfinflated : str, optional
            Inflated surface file path.
        surfdownsample : int
            Surface downsampling factor, default 1.
        interpmethod : str
            Projection interpolation method, default
            'sphere_weighteddistance'.
        projvec : optional
            Projection vector (mm).
        projcomb : str
            Projection combination method, default 'mean'.
        projweight : optional
            Projection weight vector.
        projthresh : optional
            Surface-level threshold.
        sphereradius : float
            Maximum sphere projection distance (mm), default 5.
        distmat : optional
            Precomputed distance matrix.
        camlight : str
            Whether to use camlight, default 'no'.
        facecolor : optional
            Face color.
        vertexcolor : str
            Vertex color, default 'curv'.
        edgecolor : str
            Edge color, default 'none'.
        cloudtype : str
            Cloud type, default 'cloud'.
        radius : float
            Maximum cloud radius, default 4.
        colorgrad : str
            Cloud color gradient, default 'white'.
        slice : str
            Slice mode, default 'none'.
        ori : str
            Slice direction, default 'y'.
        slicepos : str
            Slice position, default 'auto'.
        nslices_cloud : int
            Number of cloud slices, default 1.
        minspace : int
            Minimum slice spacing, default 1.
        flip : str, optional
            Whether to flip.
        interactive : str
            Whether to be interactive, default 'yes'.
        voxelratio : str
            Voxel display ratio, default 'data'.
        axisratio : str
            Axis ratio, default 'data'.
        inputfile : str, optional
            Input file path.
        """

        # check cmap
        funcolormap = self._check_cmap(funcolormap)

        # Handle the colorbar parameter, used only for plotting in plt
        colorbar = self._check_colorbar(colorbar)

        # Build the ft_cfg struct
        frame = inspect.currentframe()
        args_info = inspect.getargvalues(frame)

        ft_cfg = {arg: locals()[arg]
                  for arg in args_info.args if arg != 'self'}  # filter out None values

        # Handle parameters that need conversion to MATLAB arrays and reshaping
        params = ['funcolorlim', 'position']

        for param in params:
            # Check whether the parameter exists and is not None
            if param in ft_cfg.keys():
                if ft_cfg[param] is not None:
                    # Convert the parameter to a MATLAB array and reshape
                    ft_cfg.update({param: self._convert_to_matlab_array(
                        ft_cfg[param]).reshape(1, -1)})

        # Filter out None values
        ft_cfg = {k: v for k, v in ft_cfg.items() if v is not None}
        ft_cfg = {k: np.ascontiguousarray(v) if isinstance(v, np.ndarray) else v
                    for k, v in ft_cfg.items()}

        # Detect the first call and build the default ft_cfg struct
        if self._ft_cfg is None:
            self._ft_cfg = ft_cfg
            self.ft_cfg = ft_cfg
        else:
            # Check the parts that differ from the default struct
            ft_cfg = {k: v for k, v in ft_cfg.items(
            ) if k not in self._ft_cfg or v is not self._ft_cfg[k]}
            self.ft_cfg.update(ft_cfg)

        

    def _convert_to_matlab_array(self, array):
        """
        Convert the input array into a MATLAB-compatible double array.

        Parameters
        ----------
        array : array-like
            Input array.

        Returns
        -------
        numpy.ndarray
            Array with dtype double.
        """
        return np.array(array).astype('double')

    # ======================================================================
    # values / picks normalization (core input logic)
    # ======================================================================

    def _check_values(self, values, picks):
        """
        Normalize various types of values into a 3D numpy array of shape
        (channels, samples, groups).

        Parameters
        ----------
        values : numpy.ndarray, pandas.Series, pandas.DataFrame, or array-like
            Input data, 1–3 dimensions supported.
        picks : list of str or int, optional
            Channel names or index list.

        Returns
        -------
        arr : numpy.ndarray, shape (n_channels, n_samples, n_groups)
            The normalized 3D array.
        picks : list
            Channel-name list.
        """

        def _is_str_axis(obj):
            return all(isinstance(x, str) for x in obj)

        def _ensure_3d(arr):
            if arr.ndim == 1:
                return arr[:, None, None]
            elif arr.ndim == 2:
                return arr[:, :, None]
            elif arr.ndim == 3:
                return arr
            else:
                raise ValueError("values must be 1-3 dimensional")

        # Normalize picks
        if picks is not None:
            if isinstance(picks, (str, int)):
                picks = [picks]
            else:
                picks = list(picks)

        # ---------- numpy array ----------
        if isinstance(values, np.ndarray):
            arr = values

            if picks is None:
                ch_axis = 0
            else:
                axes = [i for i, s in enumerate(arr.shape) if s == len(picks)]
                ch_axis = axes[0] if axes else 0

            if ch_axis != 0:
                arr = np.moveaxis(arr, ch_axis, 0)

            return _ensure_3d(arr), picks or []

        # ---------- pandas Series ----------
        if isinstance(values, pd.Series):
            s = values

            if picks is None and _is_str_axis(s.index):
                picks = list(s.index)

            elif picks is not None and _is_str_axis(s.index):
                if not set(picks).issubset(s.index):
                    raise ValueError("picks is not a subset of the Series index")
                s = s.loc[picks]

            elif picks is not None and len(s) != len(picks):
                raise ValueError("Series length does not match picks")

            return _ensure_3d(s.to_numpy()), picks or []

        # ---------- pandas DataFrame ----------
        if isinstance(values, pd.DataFrame):
            df = values
            idx_str = _is_str_axis(df.index)
            col_str = _is_str_axis(df.columns)

            if picks is None:
                if idx_str ^ col_str:
                    ch_axis = 0 if idx_str else 1
                elif idx_str and col_str:
                    ch_axis = 0
                    picks = list(df.index)
                else:
                    ch_axis = 0
            else:
                if len(df.index) == len(picks):
                    ch_axis = 0
                elif len(df.columns) == len(picks):
                    ch_axis = 1
                elif idx_str and set(picks).issubset(df.index):
                    df = df.loc[picks]
                    ch_axis = 0
                elif col_str and set(picks).issubset(df.columns):
                    df = df[picks]
                    ch_axis = 1
                else:
                    raise ValueError("cannot determine the channel axis from picks")

            arr = df.to_numpy()
            if ch_axis == 1:
                arr = arr.T

            return _ensure_3d(arr), picks or []

        # ---------- others ----------
        arr = np.asarray(values)
        return _ensure_3d(arr), picks or []

    # ======================================================================
    # compute / render / layout three layers
    # ======================================================================

    def _compute_maps(self, values, picks, savepath):
        """
        Call MATLAB nmt_ecog_map once per sample × group, generating one
        temporary png each time.

        Parameters
        ----------
        values : numpy.ndarray, shape (n_channels, n_samples, n_groups)
            Input data.
        picks : list
            Channel-name list.
        savepath : str or Path, optional
            Image save path; if None, a temporary filename is generated
            automatically.

        Returns
        -------
        dict
            Keyed by (sample_idx, group_idx), values are the output dicts
            returned by MATLAB.
        """

        auto_save = True if savepath is None else False
        n_ch, n_samp, n_grp = values.shape
        outputs = {}

        for i in range(n_samp):
            for j in range(n_grp):
                if auto_save:
                    savepath = f"tmp_{i}_{j}.png"
                opts = ["picks", picks, "savepath", savepath]

                out = self.eng.nmt_ecog_map(
                    np.ascontiguousarray(values[:, i, j], dtype='double'),
                    self.maptmp,
                    self.ft_cfg,
                    *opts
                )
                self.ft_cfg["funcolorlim"] = out['clim']
                outputs[(i, j)] = out

        return outputs

    def _render_single(self, ax, png_path):
        """
        Render a single png onto a matplotlib Axes.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            The target axes.
        png_path : str
            The png file path.
        """
        ax.imshow(plt.imread(png_path))
        ax.axis("off")

    def _layout_maps(self, outputs, n_samples, n_groups, share_x, share_y, row_labels, col_labels):
        """
        Assemble all subplots and control colorbar display based on
        share_x / share_y.

        Parameters
        ----------
        outputs : dict
            Return value of _compute_maps.
        n_samples : int
            Number of samples (columns).
        n_groups : int
            Number of groups (rows).
        share_x : bool
            Whether to share the color range across columns.
        share_y : bool
            Whether to share the color range across rows.
        row_labels : list of str, optional
            Row labels.
        col_labels : list of str, optional
            Column labels.

        Returns
        -------
        matplotlib.figure.Figure
            The assembled figure.
        """
        margin = 0.75

        base_w, base_h = self.ft_cfg["position"][0][2:]
        fig = plt.figure(figsize=(base_w * n_samples * 1.2, base_h * n_groups * 1.1))

        for (i, j), out in outputs.items():
            x0 = i / n_samples + 0.1
            y0 = 1 - (j + 1) / n_groups - 0.1
            ax = fig.add_axes([x0, y0, margin/n_samples, margin/n_groups])
            
            self._render_single(ax, out["savepath"])
            if 'tmp' in out["savepath"]:
                os.remove(out["savepath"])

            if self.plot_colorbar:
                show_cb = (
                    (share_x and share_y and i == n_samples - 1 and j == n_groups - 1) or
                    (share_x and not share_y and j == n_groups - 1) or
                    (share_y and not share_x and i == n_samples - 1) or
                    (not share_x and not share_y)
                )
                if show_cb:
                    self.colorbar(fig, ax)

                # if (not share_x) and (not share_y):
                #     self.ft_cfg["funcolorlim"] = 'auto'
    
            if row_labels is not None and (i == 0 or not share_x):
                fig.text(x0-0.05, y0 + 0.5 * margin/n_groups, row_labels[j], rotation=90, va="center", fontsize='large')
            
            if col_labels is not None and (j == 0 or not share_y):
                fig.text(x0 + 0.5 * margin/n_samples, y0 + 0.05 + margin/n_groups, col_labels[i], ha="center", fontsize='large')



        return fig

    # ======================================================================
    # map main interface
    # ======================================================================

    def map(self, values, picks=None, plot=True, share_x=False, share_y=False, savepath=None, row_labels=None, col_labels=None, **kwargs):
        """
        High-level interface: normalize values → MATLAB computation → image
        layout.

        Parameters
        ----------
        values : numpy.ndarray, pandas.Series, pandas.DataFrame, or array-like
            Input data.
        picks : list, optional
            Channel-name list.
        plot : bool
            If True, return fig; otherwise return None.
        share_x : bool
            Share the color range across columns.
        share_y : bool
            Share the color range across rows.
        savepath : str or Path, optional
            Image save path.
        row_labels : list of str, optional
            Row labels.
        col_labels : list of str, optional
            Column labels.
        **kwargs
            Extra config parameters forwarded to set().

        Returns
        -------
        matplotlib.figure.Figure or None
            The figure if plot=True, otherwise None.
        """
        values, picks = self._check_values(values, picks)
        n_ch, n_samp, n_grp = values.shape

        self.set(**kwargs)

        # funcolorlim auto inference
        if self.ft_cfg.get("funcolorlim", None) is None:
            if share_x and share_y:
                lo, hi = np.percentile(values, [5, 95])
            elif share_x:
                lo, hi = np.percentile(values, [5, 95], axis=1)
                lo, hi = lo.min(), hi.max()
            elif share_y:
                lo, hi = np.percentile(values, [5, 95], axis=2)
                lo, hi = lo.min(), hi.max()
            else:
                self.ft_cfg["funcolorlim"] = 'auto'
                lo = hi = None

            if lo is not None:
                self.ft_cfg["funcolorlim"] = np.array([[lo, hi]])


        outputs = self._compute_maps(values, picks, savepath)
        fig = self._layout_maps(outputs, n_samp, n_grp, share_x, share_y, row_labels, col_labels)

        return fig if plot else None

    # ======================================================================
    # Utility functions
    # ======================================================================

    def _check_cmap(self, cmap):
        """
        Validate and convert a colormap into a MATLAB-compatible (256, 3) RGB
        array.

        Parameters
        ----------
        cmap : str or matplotlib.colors.Colormap
            Colormap name or object.

        Returns
        -------
        numpy.ndarray, shape (256, 3)
            RGB color table.
        """
        if isinstance(cmap, str):
            if cmap not in plt.colormaps():
                raise ValueError(f"{cmap} is not a built-in matplotlib colormap")
            self.cmap = cmap
            return plt.colormaps[cmap](np.linspace(0, 1, 256))[:, :3]
        elif isinstance(cmap, Colormap):
            self.cmap = cmap
            return cmap(np.linspace(0, 1, 256))[:, :3]
        return cmap

    def _check_colorbar(self, colorbar):
        """
        Validate the colorbar parameter and record whether a colorbar should
        be drawn.

        Parameters
        ----------
        colorbar : str
            'yes' or 'no'.

        Returns
        -------
        str
            Always returns 'no' (MATLAB does not draw the colorbar; Python
            controls it).
        """
        self.plot_colorbar = (colorbar == "yes")
        return "no"
    

    def colorbar(self, fig, ax):
        """
        Add a colorbar to the right of the given axes.

        Parameters
        ----------
        fig : matplotlib.figure.Figure
            Target figure.
        ax : matplotlib.axes.Axes
            Target axes.
        """
        norm = plt.Normalize(
            self.ft_cfg["funcolorlim"][0][0],
            self.ft_cfg["funcolorlim"][0][1]
        )
        fig.colorbar(
            plt.cm.ScalarMappable(norm=norm, cmap=self.cmap),
            # cax=ax.inset_axes([0.72, 0.2, 0.05, 0.6]),
            cax=ax.inset_axes([1.05, 0.2, 0.05, 0.6]),
            label=self.ft_cfg.get("colorbartext", "")
        )

    def close(self):
        """
        Close the MATLAB engine instance.
        """
        if hasattr(self, "eng"):
            self.eng.quit()

# def show_features(X):
#     # Check whether the features contain artifacts
#     plt.figure(figsize=(10, 3))
#     plt.plot(X.mean(axis=(1, 2)))
#     plt.axis('off')
#     plt.show()

def plot_ica_properties_grid(ica, inst, **kwargs):
    """
    Plot property panels (topo, ERP image, ERP, PSD, variance) for each ICA
    component in a grid layout.

    Parameters
    ----------
    ica : mne.preprocessing.ICA
        The fitted ICA object.
    inst : mne.io.Raw
        The raw data object.
    **kwargs
        Extra parameters forwarded to ica.plot_properties.
        Special parameters supported:
        - picks : range or list, selecting which IC indices to plot
        - psd_args : dict, parameters passed to the PSD plot
        - width_ratios : length-4 sequence, relative widths of the four
          columns (topo / image+ERP / PSD / variance), default (1, 2, 2, 5)

    Returns
    -------
    matplotlib.figure.Figure
        The plotted figure.
    """
    picks = kwargs.pop('picks', range(ica.n_components))
    psd_args = kwargs.pop('psd_args', {'fmin': 1, 'fmax': 150})
    width_ratios = kwargs.pop('width_ratios', (1, 2, 2, 20))
    var_hist_ratio = kwargs.pop('var_hist_ratio', width_ratios[3]*3)   

    fs, lw = 4, 0.2   # font size (pt) and line width (pt)
    tick_major, tick_minor = 1.2, 0.7
    rc = {
        'font.size': fs, 'axes.labelsize': fs, 'axes.titlesize': fs,
        'xtick.labelsize': fs, 'ytick.labelsize': fs, 'legend.fontsize': fs,
        'axes.linewidth': lw, 'lines.linewidth': lw, 'patch.linewidth': lw,
        'xtick.major.width': lw, 'xtick.minor.width': lw,
        'ytick.major.width': lw, 'ytick.minor.width': lw,
        'grid.linewidth': lw,
    }
    _rc_ctx = plt.rc_context(rc)
    _rc_ctx.__enter__()


    n_components = len(picks)

    from bmi_free.viz.cortex import plot_topomap, build_montage
    montage = build_montage()
    components = ica.get_components()          # (n_channels, n_components)
    ica_ch_names = list(ica.ch_names)    

    fig = plt.figure(figsize=(12, n_components * 0.5))

    outer = gridspec.GridSpec(
        n_components, 4,
        figure=fig,
        hspace=0.15,
        wspace=0.2,
        width_ratios=list(width_ratios), 
    )

    ref_x = {'topo': None, 'spectrum': None, 'variance': None}
    ref_y = {'erp': None, 'spectrum': None, 'variance': None}

    def add(spec, xkey=None, ykey=None):
        ax = fig.add_subplot(
            spec,
            sharex=ref_x.get(xkey),
            sharey=ref_y.get(ykey),
        )
        if xkey and ref_x.get(xkey) is None:
            ref_x[xkey] = ax
        if ykey and ref_y.get(ykey) is None:
            ref_y[ykey] = ax
        return ax
    
    known_axes = set()  
    hist_axes = []  

    for row, ic_idx in enumerate(picks):
        ax_topo     = fig.add_subplot(outer[row, 0])  
        ax_spectrum = add(outer[row, 2], xkey='spectrum', ykey='spectrum')
        ax_variance = add(outer[row, 3], xkey='variance')

        inner = gridspec.GridSpecFromSubplotSpec(
            2, 1, subplot_spec=outer[row, 1], hspace=0, height_ratios=[2, 1]
        )
        ax_image = fig.add_subplot(inner[0])
        ax_erp   = add(inner[1], ykey='erp')

        ica.plot_properties(
            mne.make_fixed_length_epochs(inst, duration=1.0, preload=True, verbose="Critical"),
            picks=ic_idx,
            axes=[ax_topo, ax_image, ax_erp, ax_spectrum, ax_variance],
            show=False,
            psd_args=psd_args,
            verbose="Critical",
            **kwargs
        )

        # ---- Replace MNE topomap with cortex.plot_topomap ----
        ax_topo.clear()
        plot_topomap(
            components[:, ic_idx],
            montage=montage,
            ch_names=ica_ch_names,
            ax=ax_topo,
            show_colorbar=False,
            interp_resolution=150,     # default 1000 is too slow, 150 is enough for small figures
            frame_lw=lw,
        )        

        # ---- PSD y-axis: major ticks 100, minor ticks 10, no tick labels ----
        ax_spectrum.yaxis.set_major_locator(ticker.MultipleLocator(100))
        ax_spectrum.yaxis.set_minor_locator(ticker.MultipleLocator(10))
        ax_spectrum.tick_params(axis='y', which='both', labelleft=False, labelright=False)

        # ---- PSD: log x-axis, minor ticks every 10 Hz ----
        ax_spectrum.set_xscale('log')
        ax_spectrum.set_xlim(psd_args.get('fmin', 1), psd_args.get('fmax', 150))
        ax_spectrum.xaxis.set_major_locator(ticker.FixedLocator([1, 10, 100]))
        ax_spectrum.xaxis.set_major_formatter(ticker.ScalarFormatter())
        ax_spectrum.xaxis.set_minor_locator(ticker.MultipleLocator(10))
        ax_spectrum.xaxis.set_minor_formatter(ticker.NullFormatter())

        # ---- Epochs plot (ax_image): major ticks 300, minor ticks 60, no tick labels ----
        ax_image.yaxis.set_major_locator(ticker.MultipleLocator(300))
        ax_image.yaxis.set_minor_locator(ticker.MultipleLocator(60))

        # ---- AU plot (ax_erp): major tick every 0.1, no tick labels ----
        ax_erp.yaxis.set_major_locator(ticker.MaxNLocator(3))

        # ---- Variance plot (ax_variance): major ticks 3, minor ticks 1, no tick labels ----
        ax_variance.yaxis.set_major_locator(ticker.MaxNLocator(4))
        ax_variance.yaxis.set_minor_locator(ticker.AutoMinorLocator(3))

        # Hide y-axis tick labels for all three plots (keep ticks and y-axis titles)
        for ax in (ax_image, ax_erp, ax_variance):
            ax.yaxis.labelpad = 1.5
            ax.tick_params(axis='y', which='both', labelleft=False, labelright=False)        

        ax_topo.text(-0.05, 0.5, f"IC {ic_idx:03d}", transform=ax_topo.transAxes,
                     rotation=90, ha='right', va='center', fontsize=fs*2)
        for ax in [ax_topo, ax_image, ax_spectrum, ax_variance]:
            ax.set_title("")
        ax_spectrum.set_ylabel("PSD (dB/Hz)")

        # Shrink the scatter points
        for collection in ax_variance.collections:
            collection.set_sizes([0.3])
            collection.set_linewidth(0)

        # Customize ticks for the variance axis
        ax_variance.set_xlim(0, 30 * 60)
        ax_variance.xaxis.set_major_locator(ticker.MultipleLocator(1 * 60))
        ax_variance.xaxis.set_minor_locator(ticker.MultipleLocator(10))
        ax_variance.xaxis.set_major_formatter(
            ticker.FuncFormatter(lambda x, _: f"{int(x/60)}")
        )        

        is_last = (row == n_components - 1)

        # x-axis: erp always kept, others hidden except the last row
        if not is_last:
            for ax in [ax_topo, ax_image, ax_spectrum, ax_variance, ax_erp]:
                plt.setp(ax.get_xticklabels(), visible=False)
                ax.set_xlabel("")
        else:
            ax_variance.set_xlabel("Time (min)")

        # erp always forces the x-axis to be shown (MNE may hide it)
        ax_erp.xaxis.set_tick_params(labelbottom=True)

        # Process ax_extra to ensure only the extra axes of the current row are handled
        extra_axes = [ax for ax in fig.get_axes() if ax not in known_axes]
        # the first 5 extra_axes belong to this row, the rest are auto-added by MNE
        extra_axes = [ax for ax in extra_axes 
                      if ax not in {ax_topo, ax_image, ax_erp, ax_spectrum, ax_variance}]
        
        for i, ax_extra in enumerate(extra_axes):
            if row == 0:
                ref_x['variance_twin'] = ax_extra
            else:
                # the correct sharing approach in newer matplotlib
                ax_extra.sharex(ref_x['variance_twin'])
            if not is_last:
                plt.setp(ax_extra.get_xticklabels(), visible=False)
                ax_extra.set_xlabel("")
            else:
                ax_extra.set_xticklabels([''] + ax_extra.get_xticklabels()[1:])

        hist_axes.append((ax_variance, list(extra_axes)))
        known_axes.update(fig.get_axes())  # record all known axes after this row ends            

    from matplotlib.text import Text
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.collections import Collection

    for ax in fig.get_axes():
        for spine in ax.spines.values():
            spine.set_linewidth(lw)
        ax.tick_params(which='both', width=lw, labelsize=fs)
        for obj in ax.findobj(Text):
            obj.set_fontsize(fs)
        for obj in ax.findobj(Line2D):
            obj.set_linewidth(lw)
        for obj in ax.findobj(Patch):
            obj.set_linewidth(lw)
        for obj in ax.findobj(Collection):
            obj.set_linewidth(lw)

        ax.tick_params(which='major', length=tick_major)
        ax.tick_params(which='minor', length=tick_minor)

    plt.tight_layout()
    fig.align_xlabels()

    # ---- Adjust variance scatter : histogram = var_hist_ratio : 1 ----
    fig.canvas.draw()   # let axes_grid1 locator compute actual positions first
    for ax_var, extras in hist_axes:
        if not extras:
            continue
        ax_hist = max(extras, key=lambda a: a.get_position().x0)   # the rightmost one is the histogram
        pv, ph = ax_var.get_position(), ax_hist.get_position()

        left, right = pv.x0, ph.x1
        pad = max(ph.x0 - pv.x1, 0)
        usable = (right - left) - pad
        w_scatter = usable * var_hist_ratio / (var_hist_ratio + 1)
        w_hist = usable / (var_hist_ratio + 1)

        # remove the locator, otherwise set_position gets overridden by axes_grid1
        ax_var.set_axes_locator(None)
        ax_hist.set_axes_locator(None)
        ax_var.set_position([left, pv.y0, w_scatter, pv.height])
        ax_hist.set_position([left + w_scatter + pad, ph.y0, w_hist, ph.height])

    return fig

def plot_ica_topomaps(ica, picks=None, ncols=5, panel_size=(1.2, 1.5), **kwargs):
    import math
    from bmi_free.viz.cortex import plot_topomap, build_montage

    picks = list(range(ica.n_components)) if picks is None else list(picks)
    nrows = math.ceil(len(picks) / ncols)
    montage = build_montage()
    components = ica.get_components()

    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(ncols * panel_size[0], nrows * panel_size[1]),
        squeeze=False,
    )
    axes = axes.ravel()

    for ax, ic in zip(axes, picks):
        plot_topomap(
            components[:, ic],
            montage=montage,
            ch_names=list(ica.ch_names),
            ax=ax,
            show_colorbar=False,
            interp_resolution=kwargs.pop('interp_resolution', 150) if False else 150,
            **kwargs,
        )
        ax.set_title(f"IC {ic:03d}", fontsize=8)

    for ax in axes[len(picks):]:
        ax.axis("off")

    fig.tight_layout()
    return fig


def plot_ica_properties(ica, inst, out_dir, picks=None, duration=1.0,
                        psd_args=None, figsize=(10, 6), dpi=200,
                        width_ratios=(8, 1), n_bins=50, max_epochs=None,
                        t_window=None, bad_spans=None):
    """
    Plot the property panels of each IC (topo, PSD, epoch image, ERP,
    variance) and save one PNG per component.

    Parameters
    ----------
    t_window : tuple of (float, float) | None
        Analysis window (start, stop) in seconds on the recording timeline
        (0 = first sample). Only this window feeds the panels; the time axes
        keep the absolute recording time. None uses the whole recording.
    bad_spans : sequence of (float, float) | None
        Bad ECoG spans (start, stop) in seconds on the recording timeline.
        In the variance panel, epochs lying entirely inside a bad span are
        drawn with a gray ``x`` marker and epochs only partially covered by a
        bad span with a black ``x`` marker.
    """
    from bmi_free.viz.cortex import plot_topomap, build_montage

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    picks = list(range(ica.n_components)) if picks is None else list(picks)
    psd_args = {'fmin': 1, 'fmax': 150} | (psd_args or {})

    montage = build_montage()
    components = ica.get_components()

    if t_window is not None:
        t_start = max(float(t_window[0]), 0.0)
        t_stop = min(float(t_window[1]), inst.times[-1])
        sources = ica.get_sources(inst, start=t_start, stop=t_stop)
    else:
        sources = ica.get_sources(inst)
    epochs = mne.make_fixed_length_epochs(sources, duration=duration, preload=True, verbose="CRITICAL")
    if max_epochs is not None and len(epochs) > max_epochs:
        idx = np.unique(np.linspace(0, len(epochs) - 1, max_epochs).round().astype(int))
        epochs = epochs[idx]
    src_data = epochs.get_data(picks='all')
    ep_times = epochs.times
    ep_start_s = epochs.events[:, 0] / epochs.info['sfreq']
    t_min = ep_start_s / 60
    inside_mask = np.zeros(len(epochs), dtype=bool)
    partial_mask = np.zeros(len(epochs), dtype=bool)
    if bad_spans:
        merged = []
        for a, b in sorted((float(a), float(b)) for a, b in bad_spans if b > a):
            if merged and a <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], b))
            else:
                merged.append((a, b))
        ep_end_s = ep_start_s + duration
        for a, b in merged:
            inside = (ep_start_s >= a - 1e-6) & (ep_end_s <= b + 1e-6)
            covered = (ep_end_s > a + 1e-6) & (ep_start_s < b - 1e-6)
            inside_mask |= inside
            partial_mask |= covered & ~inside

    psd = epochs.compute_psd(method='welch', picks='all', verbose="CRITICAL", **psd_args)
    psd_data, psd_freqs = psd.get_data(return_freqs=True)    # (n_epochs, n_ic, n_freqs)
    psd_db = 10 * np.log10(psd_data)

    paths = []
    n_ep_min = t_min[-1] + duration / 60
    span_min = n_ep_min - t_min[0]
    for ic in picks:
        data = src_data[:, ic, :]                       # (n_epochs, n_times)
        var = data.var(axis=1)
        lim = np.percentile(np.abs(data), 99)

        fig = plt.figure(figsize=figsize)
        gs = gridspec.GridSpec(3, 2, figure=fig, width_ratios=list(width_ratios),
                               height_ratios=[1.2, 1, 1], hspace=0.5, wspace=0.03)

        gs_top = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, :],
                                                  width_ratios=[1, 3], wspace=0.15)
        ax_topo = fig.add_subplot(gs_top[0])
        ax_psd = fig.add_subplot(gs_top[1])

        ax_img = fig.add_subplot(gs[1, 0])
        ax_erp = fig.add_subplot(gs[1, 1], sharey=ax_img)
        ax_var = fig.add_subplot(gs[2, 0], sharex=ax_img)
        ax_hist = fig.add_subplot(gs[2, 1], sharey=ax_var)

        plot_topomap(
            components[:, ic], montage=montage, ch_names=list(ica.ch_names),
            ax=ax_topo, show_colorbar=False, interp_resolution=150,
        )
        ax_topo.set_title(f"IC {ic:03d}")

        p_mean = psd_db[:, ic].mean(axis=0)
        p_std = psd_db[:, ic].std(axis=0, ddof=1)
        ax_psd.plot(psd_freqs, p_mean, color='k')
        ax_psd.fill_between(psd_freqs, p_mean - p_std, p_mean + p_std, color='k', alpha=0.15, lw=0)
        ax_psd.set_xscale('log')
        ax_psd.set_xlim(psd_args['fmin'], psd_args['fmax'])
        ax_psd.set_xlabel("Frequency (Hz)")
        ax_psd.set_ylabel("PSD (dB/Hz)")

        ax_img.imshow(
            data.T, aspect='auto', origin='lower', cmap='RdBu_r',
            vmin=-lim, vmax=lim,
            extent=[t_min[0], t_min[-1] + duration / 60, ep_times[0], ep_times[-1]],
        )
        ax_img.set_ylabel("Epoch time (s)")
        plt.setp(ax_img.get_xticklabels(), visible=False)

        e_mean = data.mean(axis=0)
        e_ci = 1.96 * data.std(axis=0, ddof=1) / np.sqrt(data.shape[0])
        ax_erp.plot(e_mean, ep_times, color='k')
        ax_erp.fill_betweenx(ep_times, e_mean - e_ci, e_mean + e_ci, color='k', alpha=0.15, lw=0)
        ax_erp.axvline(0, color='gray', lw=0.5)
        ax_erp.set_xlabel("AU")
        plt.setp(ax_erp.get_yticklabels(), visible=False)

        v_hi = np.percentile(var, 99) * 1.1
        normal_mask = ~(inside_mask | partial_mask)
        if normal_mask.any():
            ax_var.scatter(t_min[normal_mask], var[normal_mask], s=1, c='k',
                           linewidths=0)
        if partial_mask.any():
            ax_var.scatter(t_min[partial_mask], var[partial_mask], s=8, c='k',
                           marker='x', linewidths=0.6)
        if inside_mask.any():
            ax_var.scatter(t_min[inside_mask], var[inside_mask], s=8, c='gray',
                           marker='x', linewidths=0.6)
        ax_var.set_ylim(0, v_hi)
        ax_var.set_xlabel("Time (min)")
        ax_var.set_ylabel("Variance")

        ax_hist.hist(var[var <= v_hi], bins=n_bins, range=(0, v_hi), orientation='horizontal', color='gray')
        ax_hist.set_xlabel("Count")
        plt.setp(ax_hist.get_yticklabels(), visible=False)

        for ax in (ax_var, ax_hist):
            ax.yaxis.set_major_locator(ticker.MaxNLocator(5))
            ax.yaxis.set_minor_locator(ticker.NullLocator())
        ax_hist.xaxis.set_major_locator(ticker.MaxNLocator(3))
        ax_hist.xaxis.set_minor_locator(ticker.NullLocator())      

        ax_psd.set_xscale('log')
        ax_psd.xaxis.set_major_locator(ticker.FixedLocator([1, 10, 100]))
        ax_psd.xaxis.set_major_formatter(ticker.ScalarFormatter())
        ax_psd.xaxis.set_minor_locator(ticker.MultipleLocator(10))
        ax_psd.xaxis.set_minor_formatter(ticker.NullFormatter())
        ax_psd.yaxis.set_major_locator(ticker.MultipleLocator(10))
        ax_psd.yaxis.set_minor_locator(ticker.MultipleLocator(5))

        ax_erp.yaxis.set_major_locator(ticker.MaxNLocator(3))
        ax_var.yaxis.set_major_locator(ticker.MaxNLocator(4))
        ax_var.yaxis.set_minor_locator(ticker.AutoMinorLocator(3))

        ax_var.set_xlim(t_min[0], n_ep_min)
        ax_var.xaxis.set_major_locator(ticker.MultipleLocator(max(1, round(span_min / 30))))
        ax_var.xaxis.set_minor_locator(ticker.MultipleLocator(max(1, round(span_min / 30)) / 6))
        ax_var.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{int(x)}"))       

        path = out_dir / f"IC{ic:03d}.png"
        fig.savefig(path, dpi=dpi, bbox_inches='tight')
        plt.close(fig)
        paths.append(path)


if __name__ == "__main__":
    """
    Examples:
    - Build simulated data of channels × samples × groups
    - Use share_x / share_y for unified color mapping
    - Show layout effect for multiple samples × multiple groups
    """

    # -------------------------------
    # Create Mapper
    # -------------------------------
    mapper = NMTECoGMapper(
        maptmp="ecog64_20250606"
    )

    # -------------------------------
    # Build example data
    # -------------------------------
    # Assumptions:
    #   - 64 channels
    #   - 5 samples (e.g., time windows / trials)
    #   - 3 groups (e.g., conditions)
    n_channels = 64
    n_samples = 3
    n_groups = 2

    values = np.random.rand(
        n_channels, n_samples, n_groups
    )

    # -------------------------------
    # Call map
    # -------------------------------
    axes = mapper.map(
        values,
        share_x=True,
        share_y=True,
        funcolormap="RdBu_r",
        colorbar="yes",
        colorbartext="Power (a.u.)",
    )

    # -------------------------------
    # Show the result
    # -------------------------------
    plt.show()

    # -------------------------------
    # Clean up resources
    # -------------------------------
    mapper.close()