"""
cortex.py — Monkey cortical topomap visualization utilities
===========================================================
Layout assets (shipped with the repository, under ``viz/assets/cortex/``):

  layout_<version>.npz   cortical outline + boundary + range mask + RAS->canvas affine
  montage_<version>.fif  electrode positions (mne DigMontage)

None of the runtime code reads a PDF: the layout cache is the single source of
truth for the canvas frame, the outline and the interpolation mask.  PDF
reading only happens in :func:`build_layout`, which is reachable exclusively
through ``python -m bmi_free.viz.cortex`` and needs the optional PyMuPDF
dependency (``pip install bmi_free[cortex-assets]``).

Layering
--------
plot_cortical_frame : outline (+ optional electrodes, + optional labels)
plot_heatmap        : interpolated heatmap clipped to the layout range mask
plot_topomap        : plot_cortical_frame + plot_heatmap (+ colorbar)

Public API
----------
plot_cortical_frame, plot_heatmap, plot_topomap, plot_topomap_grid,
cortical_subplots, plot_scale_panel, build_montage, color_elec, zoom_extent
"""

from __future__ import annotations

import sys
import warnings
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple, Optional, Union

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from matplotlib.collections import EllipseCollection
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath
from scipy.interpolate import CloughTocher2DInterpolator, RBFInterpolator
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from sklearn.preprocessing import MinMaxScaler

from bmi_free.io import path as _data_path, import_elec_loc

_HERE = Path(__file__).parent
_ASSET_DIR = _HERE / "assets" / "cortex"
_ELEC_LOC_PATH = _data_path["config"]

_DEFAULT_VERSION = "64_20250606"
_SKIP_CHANNELS = {"L11", "R11"}
_PROJ_PITCH_DEG = -15.0
_DEFAULT_ELEC_DIAMETER_MM = 1.5
_DEFAULT_INFLUENCE_MM = 12.0
_DEFAULT_SNAP_TOL = 0.2
_MASK_DENSITY = 6.0
EXTRA_AXES_LABEL = "extra"

ColorSpec = Union[str, tuple, dict, list, np.ndarray]


def _ball_points(n, inner=0.0, seed=0):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5 ** 0.5) * i
    u = np.random.default_rng(seed).random(n)
    r = np.cbrt(inner ** 3 + (1 - inner ** 3) * u)
    return r[:, None] * np.column_stack([
        np.cos(theta) * np.sin(phi),
        np.sin(theta) * np.sin(phi),
        np.cos(phi),
    ])


# ===========================================================================
# 1. Layout cache
# ===========================================================================

class Layout(NamedTuple):
    """Everything the plotting code needs about the canvas frame.

    ``affine`` maps NMT RAS millimetres ``[r, a, s, 1]`` onto canvas points
    ``[x, y]``; it is a pure pitched orthographic projection, so its linear
    part has rank two.
    """

    version: str
    canvas: np.ndarray          # (2,) -> [W, H] in canvas points
    affine: np.ndarray          # (2, 4) -> [r, a, s, 1] @ affine.T -> [x, y]
    pitch_deg: float
    elec_radius: float
    outline: tuple              # tuple of mpl Path, in drawing order
    boundary: tuple             # tuple of closed mpl Path, outer contours only
    boundary_idx: np.ndarray    # indices into ``outline``
    boundary_hemi: tuple        # "L"/"R", parallel to ``boundary``
    mask: np.ndarray            # (ny, nx) bool, over [0, W] x [0, H]
    mask_density: float


def _paths_from(verts, codes, offsets) -> tuple:
    return tuple(
        MplPath(verts[a:b], codes[a:b])
        for a, b in zip(offsets[:-1], offsets[1:])
    )


def layout_path(version: str = _DEFAULT_VERSION) -> Path:
    """Return the path of the layout cache for *version*."""
    return _ASSET_DIR / f"layout_{version}.npz"


@lru_cache(maxsize=None)
def load_layout(version: str = _DEFAULT_VERSION) -> Layout:
    """Load (and memoise) the layout cache for *version*.

    The result is cached per version for the lifetime of the process, so a
    freshly rebuilt asset is only picked up after a restart.
    """
    fname = layout_path(version)
    if not fname.exists():
        raise FileNotFoundError(
            f"layout asset not found: {fname}\n"
            "Build it once from the source drawings with\n"
            "    python -m bmi_free.viz.cortex\n"
            "which requires the optional dependency PyMuPDF."
        )
    with np.load(fname, allow_pickle=False) as d:
        return Layout(
            version=str(d["version"]),
            canvas=np.asarray(d["canvas"], dtype=float),
            affine=np.asarray(d["affine"], dtype=float),
            pitch_deg=float(d["pitch_deg"]),
            elec_radius=float(d["elec_radius"]),
            outline=_paths_from(d["outline_verts"], d["outline_codes"], d["outline_offsets"]),
            boundary=_paths_from(d["boundary_verts"], d["boundary_codes"], d["boundary_offsets"]),
            boundary_idx=np.asarray(d["boundary_idx"], dtype=int),
            boundary_hemi=tuple(str(s) for s in d["boundary_hemi"]),
            mask=np.asarray(d["mask"], dtype=bool),
            mask_density=float(d["mask_density"]),
        )


def apply_affine(affine: np.ndarray, ras: np.ndarray) -> np.ndarray:
    """Map NMT RAS coordinates ``(N, 3)`` onto canvas points ``(N, 2)``."""
    ras = np.asarray(ras, dtype=float).reshape(-1, 3)
    return np.column_stack([ras, np.ones(len(ras))]) @ np.asarray(affine, float).T


def zoom_extent(zoom: str = "crop", margin: float = 0.0,
                version: str = _DEFAULT_VERSION) -> tuple[float, float, float, float]:
    """Canvas extent ``(x0, y0, x1, y1)`` that a figure shows at a given zoom.

    ``'full'`` keeps the whole canvas. ``'crop'`` keeps the full canvas width and
    fits the vertical range mask stored in the layout asset — the region the
    electrode grid covers — plus *margin* times its height as a ring, so the
    empty margins above and below the outline are removed while the outline
    stays visible from side to side. The result is clipped to the canvas.
    """
    lay = load_layout(version)
    W, H = (float(v) for v in lay.canvas)
    if zoom == "full":
        return 0.0, 0.0, W, H
    if zoom != "crop":
        raise ValueError(f"zoom must be 'crop' or 'full', got {zoom!r}")

    rows = np.nonzero(lay.mask.any(axis=1))[0]
    density = lay.mask_density
    y0, y1 = rows.min() / density, (rows.max() + 1) / density
    pad = margin * (y1 - y0)
    return 0.0, max(y0 - pad, 0.0), W, min(y1 + pad, H)


# ===========================================================================
# 2. Montage
# ===========================================================================

def montage_path(version: str = _DEFAULT_VERSION) -> Path:
    """Return the path of the electrode montage cache for *version*."""
    return _ASSET_DIR / f"montage_{version}.fif"


def build_montage(version: str = _DEFAULT_VERSION) -> mne.channels.DigMontage:
    """Load the electrode montage for *version*.

    Positions are canvas pixels (z = 0); the canvas size and the electrode
    radius are also stored in the ``nasion`` slot as ``[W, H, elec_radius]``,
    although :func:`load_layout` is the authoritative source for the frame.
    """
    fname = montage_path(version)
    if not fname.exists():
        raise FileNotFoundError(
            f"montage asset not found: {fname}\n"
            "Build it once with `python -m bmi_free.viz.cortex`."
        )
    return mne.channels.read_dig_fif(str(fname))


def _montage_info(montage, version):
    """Return (montage, W, H, R, {ch_name: xy})."""
    if montage is None:
        montage = build_montage(version=version)
    lay = load_layout(version)
    pos = montage.get_positions()
    W, H = (float(v) for v in lay.canvas)
    ch_xy = {k: np.asarray(v, dtype=float)[:2] for k, v in pos["ch_pos"].items()}
    return montage, W, H, lay.elec_radius, ch_xy


# ===========================================================================
# 3. Outline (+ electrodes, labels)
# ===========================================================================

def _resolve_colors(elec_color: ColorSpec, names: list[str]) -> np.ndarray:
    """Turn a colour spec into an (N, 4) or (1, 4) RGBA array."""
    if isinstance(elec_color, dict):
        return mcolors.to_rgba_array([elec_color.get(n, "k") for n in names])
    if mcolors.is_color_like(elec_color):
        return mcolors.to_rgba_array([elec_color])
    arr = mcolors.to_rgba_array(elec_color)
    if len(arr) != len(names):
        raise ValueError(
            f"elec_color has {len(arr)} entries but {len(names)} electrodes are drawn."
        )
    return arr


def _default_elec_size(ax: plt.Axes, W: float, R: float) -> float:
    bbox = ax.get_window_extent().transformed(ax.get_figure().dpi_scale_trans.inverted())
    data_per_point = (W / bbox.width) / 72.0
    diameter_canvas = _DEFAULT_ELEC_DIAMETER_MM / 25.4 * 72.0
    return (diameter_canvas / data_per_point) ** 2


def _draw_electrodes(
    ax, montage, version, ch_names, show_electrodes, show_labels,
    elec_color, elec_size, label_kwargs, label_offset,
):
    montage, W, H, R, ch_xy = _montage_info(montage, version)

    names = list(ch_xy) if ch_names is None else list(ch_names)
    missing = [n for n in names if n not in ch_xy]
    if missing:
        warnings.warn(f"channels not in montage (skipped): {missing}")
    names = [n for n in names if n in ch_xy]
    xy = np.array([ch_xy[n] for n in names])

    if show_electrodes:
        d = elec_size if elec_size is not None else _DEFAULT_ELEC_DIAMETER_MM * 72 / 25.4
        ax.add_collection(EllipseCollection(
            widths=d, heights=d, angles=0, units="xy",
            offsets=xy, offset_transform=ax.transData,
            facecolors=_resolve_colors(elec_color, names),
            edgecolors="none", zorder=3,
        ))

    if show_labels:
        kw = dict(fontsize=4, color="k", ha="center", va="bottom", zorder=4)
        kw.update(label_kwargs or {})
        for name, (x, y) in zip(names, xy):
            ax.annotate(
                name, (x, y),
                xytext=label_offset, textcoords="offset points",
                **kw,
            )


def plot_cortical_frame(
    ax: Optional[plt.Axes] = None,
    edgecolor: str = "k",
    alpha: float = 0.8,
    lw: float = 1,
    version: str = _DEFAULT_VERSION,
    # --- electrodes / labels ---
    show_electrodes: bool = False,
    show_labels: bool = False,
    montage: Optional[mne.channels.DigMontage] = None,
    ch_names: Optional[list[str]] = None,
    elec_color: ColorSpec = "k",
    elec_size: Optional[float] = None,
    label_kwargs: Optional[dict] = None,
    label_offset: tuple[float, float] = (0, 4),
) -> plt.Axes:
    """Draw the cortical outline from the layout cache.

    Parameters
    ----------
    ax : Axes, optional
        Target axes (``plt.gca()`` if omitted).
    edgecolor, alpha, lw :
        Outline style.
    version : str
        Layout cache version.
    show_electrodes : bool
        Draw one marker per electrode.
    show_labels : bool
        Annotate each electrode with its channel name.
    montage :
        Montage used for electrode positions (loaded from cache if None).
    ch_names : list of str, optional
        Electrodes to draw, in this order.  Defaults to all montage channels.
    elec_color : colour, dict ``{ch_name: colour}``, or sequence of colours
        A sequence must match *ch_names* (or the montage order) in length.
        Channels missing from a dict are drawn black.
    elec_size : float, optional
        Marker area in pt^2.  Defaults to the electrode size on the canvas.
    label_kwargs : dict, optional
        Forwarded to ``ax.annotate`` (e.g. ``fontsize``, ``color``).
    label_offset : (dx, dy)
        Label offset from the electrode centre, in points.
    """
    if ax is None:
        ax = plt.gca()

    lay = load_layout(version)
    W, H = (float(v) for v in lay.canvas)

    for path in lay.outline:
        ax.add_patch(PathPatch(
            path,
            facecolor="none",
            edgecolor=edgecolor,
            alpha=alpha,
            lw=lw,
            capstyle="round",
            joinstyle="round",
        ))

    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")

    if show_electrodes or show_labels:
        _draw_electrodes(
            ax, montage, version, ch_names, show_electrodes, show_labels,
            elec_color, elec_size, label_kwargs, label_offset,
        )
    return ax


# ===========================================================================
# 4. Heatmap
# ===========================================================================

def _align_data(data, ch_names, montage_ch_xy):
    """Match data values to montage channels -> (names, xy (N,2), values (N,))."""
    if isinstance(data, dict):
        ch_names = list(data.keys())
        vals = np.array(list(data.values()), dtype=float)
    else:
        vals = np.asarray(data, dtype=float).ravel()
        if ch_names is None:
            if len(vals) != len(montage_ch_xy):
                raise ValueError(
                    f"data has {len(vals)} values but montage has "
                    f"{len(montage_ch_xy)} channels.  Pass ch_names explicitly."
                )
            ch_names = list(montage_ch_xy)
        elif len(vals) != len(ch_names):
            raise ValueError(
                f"data length ({len(vals)}) != ch_names length ({len(ch_names)})."
            )

    kept, xy, out = [], [], []
    missing = []
    for name, v in zip(ch_names, vals):
        if name in montage_ch_xy:
            kept.append(name)
            xy.append(montage_ch_xy[name])
            out.append(v)
        else:
            missing.append(name)
    if missing:
        warnings.warn(f"channels not in montage (skipped): {missing}")
    return kept, np.array(xy), np.array(out)


def _reference_edges(names, version, column="reference"):
    df = import_elec_loc(postfix=f"_{version}")
    idx = {n: i for i, n in enumerate(names)}
    edges = set()
    for label, refs in df[column].dropna().items():
        if label not in idx:
            continue
        for r in str(refs).split():
            if r in idx and r != label:
                edges.add(tuple(sorted((idx[label], idx[r]))))
    linked = {i for e in edges for i in e}
    edges.update((i, i) for i in range(len(names)) if i not in linked)
    return np.array(sorted(edges), dtype=int)


def _reference_interp(xy_pts, values, edges, query, sigma_ratio=0.5, chunk=50000):
    A = xy_pts[edges[:, 0]]
    B = xy_pts[edges[:, 1]]
    AB = B - A
    len2 = np.maximum((AB ** 2).sum(1), 1e-12)
    lens = np.sqrt((AB ** 2).sum(1))
    sigma = sigma_ratio * np.median(lens[lens > 0])
    va, vb = values[edges[:, 0]], values[edges[:, 1]]

    out = np.empty(len(query))
    for s in range(0, len(query), chunk):
        q = query[s:s + chunk]
        rel = q[:, None, :] - A[None]
        t = np.clip((rel * AB[None]).sum(-1) / len2, 0, 1)
        d2 = ((rel - t[..., None] * AB[None]) ** 2).sum(-1)
        w = np.exp(-(d2 - d2.min(1, keepdims=True)) / sigma ** 2)
        lin = va[None] + t * (vb - va)[None]
        out[s:s + chunk] = (w * lin).sum(1) / w.sum(1)
    return out


def _mask_on_grid(lay: Layout, grid_x: np.ndarray, grid_y: np.ndarray) -> np.ndarray:
    """Resample the cached range mask onto the interpolation grid."""
    ny, nx = lay.mask.shape
    W, H = (float(v) for v in lay.canvas)
    ix = np.clip((grid_x * (nx / W)).astype(np.int64), 0, nx - 1)
    iy = np.clip((grid_y * (ny / H)).astype(np.int64), 0, ny - 1)
    return lay.mask[iy, ix]


def _draw_heatmap(
    ax, xy_pts, values, W, H,
    mask_outside, cmap, vmin, vmax, symmetric_cmap, interp_resolution,
    names=None, version=_DEFAULT_VERSION,
    interp_method="reference", ref_col="reference", ref_sigma=0.5,
):
    nx = int(interp_resolution * W / min(W, H))
    ny = int(interp_resolution * H / min(W, H))
    grid_x, grid_y = np.meshgrid(np.linspace(0, W, nx), np.linspace(0, H, ny))

    mask = None
    if mask_outside:
        mask = _mask_on_grid(load_layout(version), grid_x, grid_y)

    if interp_method == "reference":
        edges = _reference_edges(names, version, ref_col)
        grid_z = np.full(grid_x.shape, np.nan)
        sel = mask if mask is not None else np.ones(grid_x.shape, dtype=bool)
        query = np.column_stack([grid_x[sel], grid_y[sel]])
        grid_z[sel] = _reference_interp(xy_pts, values, edges, query, ref_sigma)
    else:
        grid_z = CloughTocher2DInterpolator(xy_pts, values)(grid_x, grid_y)
        if mask is not None:
            nan_in_mask = mask & ~np.isfinite(grid_z)
            if nan_in_mask.any():
                rbf = RBFInterpolator(xy_pts, values, kernel="cubic")
                query = np.column_stack([grid_x[nan_in_mask], grid_y[nan_in_mask]])
                grid_z[nan_in_mask] = np.clip(rbf(query), values.min(), values.max())

    if mask is not None:
        grid_z[~mask] = np.nan

    finite = grid_z[np.isfinite(grid_z)]
    if vmin is None and vmax is None:
        if symmetric_cmap and len(finite):
            lim = np.nanmax(np.abs(finite))
            vmin, vmax = -lim, lim
        else:
            vmin = float(np.nanmin(finite)) if len(finite) else 0.0
            vmax = float(np.nanmax(finite)) if len(finite) else 1.0
    elif vmin is None:
        vmin = float(np.nanmin(finite)) if len(finite) else 0.0
    elif vmax is None:
        vmax = float(np.nanmax(finite)) if len(finite) else 1.0

    norm = plt.Normalize(vmin=vmin, vmax=vmax)
    rgba = plt.get_cmap(cmap)(norm(np.where(np.isfinite(grid_z), grid_z, vmin)))
    rgba[..., 3] = mask.astype(float) if mask is not None else np.isfinite(grid_z).astype(float)

    im = ax.imshow(
        rgba,
        extent=[0, W, 0, H],
        origin="lower",
        aspect="equal",
        interpolation="bilinear",
        zorder=-10,
    )
    im.set_cmap(cmap)
    im.set_clim(vmin, vmax)
    return im


def plot_heatmap(
    data: Union[np.ndarray, dict],
    ax: Optional[plt.Axes] = None,
    montage: Optional[mne.channels.DigMontage] = None,
    ch_names: Optional[list[str]] = None,
    version: str = _DEFAULT_VERSION,
    mask_outside: bool = True,
    cmap: str = "RdBu_r",
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    symmetric_cmap: bool = True,
    interp_resolution: int = 1000,
    interp_method: str = "reference",
    ref_col: str = "reference",
    ref_sigma: float = 0.5,
):
    """Draw only the interpolated heatmap on *ax*.  Returns the AxesImage."""
    if ax is None:
        ax = plt.gca()
    montage, W, H, _R, ch_xy = _montage_info(montage, version)
    kept, xy_pts, values = _align_data(data, ch_names, ch_xy)
    return _draw_heatmap(
        ax, xy_pts, values, W, H,
        mask_outside, cmap, vmin, vmax, symmetric_cmap, interp_resolution,
        names=kept, version=version,
        interp_method=interp_method, ref_col=ref_col, ref_sigma=ref_sigma,
    )


# ===========================================================================
# 5. plot_topomap = frame (+ electrodes) -> heatmap -> colorbar
# ===========================================================================

def plot_topomap(
    data: Union[np.ndarray, dict],
    montage: Optional[mne.channels.DigMontage] = None,
    ch_names: Optional[list[str]] = None,
    version: str = _DEFAULT_VERSION,
    ax: Optional[plt.Axes] = None,
    figsize: tuple[float, float] = (2, 2.5),
    # --- frame ---
    frame_color: str = "k",
    frame_alpha: float = 0.8,
    frame_lw: float = 1,
    # --- electrodes / labels ---
    show_electrodes: bool = True,
    show_labels: bool = False,
    elec_color: ColorSpec = "k",
    elec_size: Optional[float] = None,
    label_kwargs: Optional[dict] = None,
    label_offset: tuple[float, float] = (0, 4),
    # --- heatmap ---
    mask_outside: bool = True,
    cmap: str = "RdBu_r",
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    symmetric_cmap: bool = True,
    interp_resolution: int = 1000,
    interp_method: str = "reference",
    ref_col: str = "reference",
    ref_sigma: float = 0.5,
    # --- colorbar ---
    show_colorbar: bool = True,
    cbar_label: str = "",
) -> tuple[plt.Figure, plt.Axes]:
    """Plot a topomap: cortical frame (with electrodes) first, then heatmap.

    *data* is an array of per-channel values (with optional *ch_names*) or a
    ``{ch_name: value}`` dict.  Only channels with data are drawn as electrodes.
    See :func:`plot_cortical_frame` for the frame / electrode / label options
    and :func:`plot_heatmap` for the heatmap options.
    """
    montage, W, H, _R, ch_xy = _montage_info(montage, version)
    kept, xy_pts, values = _align_data(data, ch_names, ch_xy)

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    plot_cortical_frame(
        ax=ax,
        edgecolor=frame_color, alpha=frame_alpha, lw=frame_lw,
        version=version,
        show_electrodes=show_electrodes, show_labels=show_labels,
        montage=montage, ch_names=kept,
        elec_color=elec_color, elec_size=elec_size,
        label_kwargs=label_kwargs, label_offset=label_offset,
    )

    im = _draw_heatmap(
        ax, xy_pts, values, W, H,
        mask_outside, cmap, vmin, vmax, symmetric_cmap, interp_resolution,
        names=kept, version=version,
        interp_method=interp_method, ref_col=ref_col, ref_sigma=ref_sigma,
    )

    if show_colorbar:
        cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
        if cbar_label:
            cbar.set_label(cbar_label)

    return fig, ax


# ===========================================================================
# 6. Per-electrode subplots
# ===========================================================================

def cortical_subplots(
    montage: Optional[mne.channels.DigMontage] = None,
    version: str = _DEFAULT_VERSION,
    figsize: Optional[tuple[float, float]] = None,
    ax_size: Optional[tuple[float, float]] = None,
    ax_size_scale: float = 1.0,
    aspect_ratio: float = 0.6,
    frame_color: str = "k",
    frame_alpha: float = 0.05,
    frame_lw: float = 1,
    share_x: bool = False,
    share_y: bool = False,
    zoom: str = "full",
    stretch: bool = True,
    extra: bool = False,
    extra_pos: tuple[str, str] = ("L23", "L13"),
) -> tuple[plt.Figure, np.ndarray]:
    """Create a figure with one small transparent axes centred on each electrode.

    Returns ``(fig, axes)``; ``axes`` follows the montage channel order and each
    axes is labelled with its channel name (``ax.get_label()``).

    By default each hemisphere is stretched horizontally about its own centre:
    the left hemisphere's rightmost panel has its left edge on the rightmost
    electrode and its leftmost panel has its right edge on the leftmost
    electrode, and the right hemisphere mirrors it. The panels keep their size,
    so the grid spreads out without touching its neighbours; ``stretch=False``
    leaves every panel centred on its electrode.

    ``extra=True`` adds one more panel of the same size at the crossing of the
    two electrode positions given by ``extra_pos = (x_channel, y_channel)``
    (the x of the first channel and the y of the second), and appends it to
    ``axes`` with the label :data:`EXTRA_AXES_LABEL`. Its axes are independent
    of the electrode panels (no shared x or y), so it can carry its own ticks.

    ``zoom`` is ``'full'`` (the whole canvas) or ``'crop'`` (fit the vertical
    range mask, see :func:`zoom_extent`). The panel size is kept in canvas
    units, so cropping does not resize the panels.
    """
    montage, W, H, elec_radius, ch_xy = _montage_info(montage, version)
    ch_names = list(ch_xy)
    x0, y0, x1, y1 = zoom_extent(zoom, version=version)
    span_x, span_y = x1 - x0, y1 - y0

    if figsize is None:
        figsize = (5.0 * span_x / span_y, 5.0)
    fig_w, fig_h = float(figsize[0]), float(figsize[1])

    if ax_size is None:
        ax_width = max(elec_radius / span_x * fig_w * ax_size_scale, 0.15)
        ax_size = (ax_width, ax_width * aspect_ratio)
    ax_w_frac = ax_size[0] / fig_w
    ax_h_frac = ax_size[1] / fig_h

    if stretch:
        ax_w_canvas = ax_size[0] * span_x / fig_w
        mid_x = W / 2.0
        for left_side in (True, False):
            names = [n for n in ch_names if (ch_xy[n][0] < mid_x) == left_side]
            if len(names) < 2:
                continue
            xs = np.array([ch_xy[n][0] for n in names])
            x_min, x_max = float(xs.min()), float(xs.max())
            center = 0.5 * (x_min + x_max)
            scale = 1.0 + ax_w_canvas / (x_max - x_min)
            for n in names:
                ch_xy[n][0] = center + (ch_xy[n][0] - center) * scale

    fig = plt.figure(figsize=figsize)
    bg_ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    plot_cortical_frame(
        ax=bg_ax, version=version,
        edgecolor=frame_color, alpha=frame_alpha, lw=frame_lw,
    )
    bg_ax.set_xlim(x0, x1)
    bg_ax.set_ylim(y0, y1)
    bg_ax.set_aspect("auto")
    bg_ax.patch.set_alpha(0)

    axes = np.empty(len(ch_names), dtype=object)
    ref_ax = None
    for i, name in enumerate(ch_names):
        cx, cy = ch_xy[name]
        left = (cx - x0) / span_x - ax_w_frac / 2.0
        bottom = (cy - y0) / span_y - ax_h_frac / 2.0

        kwargs = {}
        if share_x and ref_ax is not None:
            kwargs["sharex"] = ref_ax
        if share_y and ref_ax is not None:
            kwargs["sharey"] = ref_ax

        ax = fig.add_axes([left, bottom, ax_w_frac, ax_h_frac], **kwargs)
        ax.set_facecolor("none")
        ax.set_label(name)
        ax.set_xticks([])
        ax.set_yticks([])
        if ref_ax is None:
            ref_ax = ax
        axes[i] = ax

    if extra:
        x_name, y_name = extra_pos
        cx, cy = ch_xy[x_name][0], ch_xy[y_name][1]
        left = (cx - x0) / span_x - ax_w_frac / 2.0
        bottom = (cy - y0) / span_y - ax_h_frac / 2.0
        extra_ax = fig.add_axes([left, bottom, ax_w_frac, ax_h_frac])
        extra_ax.set_facecolor("none")
        extra_ax.set_label(EXTRA_AXES_LABEL)
        axes = np.append(axes, extra_ax)

    return fig, axes


def plot_scale_panel(
    ax: plt.Axes,
    mesh=None,
    xlim: tuple[float, float] = (-1.0, 1.0),
    ylim: tuple[float, float] = (0.0, 1.0),
    xlabel: str = "Time (s)",
    ylabel: str = "Frequency (Hz)",
    xlabel_loc: str = "left",
    ylabel_loc: str = "bottom",
    colorbar_kwarg: Optional[dict] = None,
) -> None:
    """Turn the extra panel into the scale panel and attach the colorbar.

    The panel shows the *xlim* range with ticks at its ends and at zero when
    the range straddles zero, the *ylim* range with ticks at its ends, only the
    left and bottom spines (shifted outward), and the axis labels at the given
    locations. When *mesh* is given, a colorbar of the same height is attached
    to the right of the panel; *colorbar_kwarg* is passed to
    :meth:`matplotlib.figure.Figure.colorbar`.
    """
    x_lo, x_hi = float(xlim[0]), float(xlim[1])
    y_lo, y_hi = float(ylim[0]), float(ylim[1])
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
    xticks = [x_lo, 0.0, x_hi] if x_lo < 0.0 < x_hi else [x_lo, x_hi]
    ax.set_xticks(xticks)
    ax.set_xticklabels([f"{v:g}" for v in xticks])
    ax.set_yticks([y_lo, y_hi])
    ax.set_yticklabels([f"{v:g}" for v in (y_lo, y_hi)])
    ax.set_xlabel(xlabel, loc=xlabel_loc)
    ax.set_ylabel(ylabel, loc=ylabel_loc)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_position(("outward", 2))
    ax.spines["bottom"].set_position(("outward", 2))
    if mesh is not None:
        cax = ax.inset_axes([1.2, 0.0, 0.2, 1.0])
        ax.get_figure().colorbar(mesh, cax=cax, **(colorbar_kwarg or {}))


# ===========================================================================
# 7. Internal helpers
# ===========================================================================

def _compute_vlim(data_flat, symmetric_cmap):
    finite = data_flat[np.isfinite(data_flat)]
    if len(finite) == 0:
        return (-1.0, 1.0) if symmetric_cmap else (0.0, 1.0)
    if symmetric_cmap:
        lim = np.nanmax(np.abs(finite))
        return -lim, lim
    return float(np.nanmin(finite)), float(np.nanmax(finite))


# ===========================================================================
# 8. plot_topomap_grid
# ===========================================================================

def plot_topomap_grid(
    data: np.ndarray,
    montage: Optional[mne.channels.DigMontage] = None,
    ch_names: Optional[list[str]] = None,
    version: str = _DEFAULT_VERSION,
    panel_size: tuple[float, float] = (0.8, 1),
    share_lim: str = "all",
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    symmetric_cmap: bool = True,
    cmap: str = "RdBu_r",
    show_colorbar: bool = True,
    cbar_label: str = "",
    colorbar_pad: float = 0.02,
    colorbar_kwarg: Optional[dict] = None,
    grid_kwarg: Optional[dict] = None,
    row_labels: Optional[list[str]] = None,
    col_labels: Optional[list[str]] = None,
    row_title: Optional[str] = None,
    col_title: Optional[str] = None,
    **topomap_kwargs,
) -> tuple[plt.Figure, np.ndarray]:
    """Grid of topomaps for data of shape (62,), (col, 62) or (row, col, 62).

    ``share_lim`` is one of "all", "row", "col", "none" and controls how the
    colour limits (and colorbars) are shared. ``colorbar_pad`` is the gap
    between the rightmost panel and a vertical colorbar, in units of the panel
    width. ``colorbar_kwarg`` is forwarded to :func:`Figure.colorbar` and
    ``grid_kwarg`` to :meth:`Figure.add_gridspec` (e.g. ``top``, ``hspace``).
    Extra keyword arguments are forwarded to :func:`plot_topomap`
    (e.g. ``elec_color``, ``show_labels``).
    """
    if share_lim not in ("all", "row", "col", "none"):
        raise ValueError('share_lim must be one of "all", "row", "col", "none"')

    data = np.asarray(data, dtype=float)
    if data.ndim == 1:
        data = data[np.newaxis, np.newaxis, :]
    elif data.ndim == 2:
        data = data[np.newaxis, :, :]
    elif data.ndim != 3:
        raise ValueError(f"data must have 1, 2, or 3 dimensions; got shape {data.shape}")

    n_row, n_col, n_ch = data.shape

    if montage is None:
        montage = build_montage(version=version)

    frame_alpha = topomap_kwargs.pop("frame_alpha", 0.8)
    frame_lw = topomap_kwargs.pop("frame_lw", 0.5)
    interp_resolution = topomap_kwargs.pop("interp_resolution", 300)

    vlims = np.empty((n_row, n_col, 2), dtype=float)

    def _lim(arr):
        lo, hi = _compute_vlim(arr.ravel(), symmetric_cmap)
        return (vmin if vmin is not None else lo, vmax if vmax is not None else hi)

    if vmin is not None and vmax is not None:
        vlims[:, :, 0], vlims[:, :, 1] = vmin, vmax
    elif share_lim == "all":
        vlims[:, :, :] = _lim(data)
    elif share_lim == "row":
        for i in range(n_row):
            vlims[i, :, :] = _lim(data[i])
    elif share_lim == "col":
        for j in range(n_col):
            vlims[:, j, :] = _lim(data[:, j, :])
    else:
        for i in range(n_row):
            for j in range(n_col):
                vlims[i, j, :] = _lim(data[i, j])

    panel_w, panel_h = panel_size
    has_row_labels = row_labels is not None
    has_col_labels = col_labels is not None
    has_row_title = row_title is not None
    has_col_title = col_title is not None

    row_title_w = 0.35 if has_row_title else 0.0
    row_label_w = 0.6 if has_row_labels else 0.0
    col_title_h = 0.35 if has_col_title else 0.0
    col_label_h = 0.4 if has_col_labels else 0.0
    cbar_margin_w = (0.35 + 11.0 * max(0.0, colorbar_pad - 0.02) * panel_w
                     if (show_colorbar and share_lim in ("all", "row")) else 0.0)
    cbar_margin_h = 0.35 if (show_colorbar and share_lim == "col") else 0.0

    n_grid_cols = n_col + int(has_row_title) + int(has_row_labels)
    n_grid_rows = n_row + int(has_col_title) + int(has_col_labels)

    fig = plt.figure(figsize=(
        n_col * panel_w + row_title_w + row_label_w + cbar_margin_w,
        n_row * panel_h + col_title_h + col_label_h + cbar_margin_h,
    ))

    width_ratios = (
        ([row_title_w] if has_row_title else [])
        + ([row_label_w] if has_row_labels else [])
        + [panel_w] * n_col
    )
    height_ratios = (
        ([col_title_h] if has_col_title else [])
        + ([col_label_h] if has_col_labels else [])
        + [panel_h] * n_row
    )

    none_cbar = show_colorbar and share_lim == "none"
    grid_kwarg = dict(grid_kwarg or {})
    grid_kwarg.setdefault("wspace", 0.5 if none_cbar else 0.05)
    grid_kwarg.setdefault("hspace", 0.01)
    gs = fig.add_gridspec(
        n_grid_rows, n_grid_cols,
        width_ratios=width_ratios,
        height_ratios=height_ratios,
        **grid_kwarg,
    )

    col0 = int(has_row_title) + int(has_row_labels)
    row0 = int(has_col_title) + int(has_col_labels)

    axes = np.empty((n_row, n_col), dtype=object)
    images = np.empty((n_row, n_col), dtype=object)

    for i in range(n_row):
        for j in range(n_col):
            ax = fig.add_subplot(gs[row0 + i, col0 + j])
            pmin, pmax = vlims[i, j]
            _, ax = plot_topomap(
                data[i, j],
                montage=montage,
                ch_names=ch_names,
                version=version,
                ax=ax,
                cmap=cmap,
                vmin=pmin,
                vmax=pmax,
                symmetric_cmap=symmetric_cmap,
                show_colorbar=show_colorbar and share_lim == "none",
                cbar_label=cbar_label,
                frame_alpha=frame_alpha,
                frame_lw=frame_lw,
                interp_resolution=interp_resolution,
                **topomap_kwargs,
            )
            axes[i, j] = ax
            for im in ax.get_images():
                images[i, j] = im

    cb_kw = dict(colorbar_kwarg or {})
    cb_label = cb_kw.pop("label", cbar_label)

    if show_colorbar and share_lim == "all":
        host_ax = axes[0, n_col - 1]
        cb = fig.colorbar(images[0, n_col - 1],
                          cax=host_ax.inset_axes([1.0 + colorbar_pad, 0.2, 0.05, 0.6]),
                          **cb_kw)
        if cb_label:
            cb.set_label(cb_label)
    elif show_colorbar and share_lim == "row":
        for i in range(n_row):
            host_ax = axes[i, n_col - 1]
            cb = fig.colorbar(images[i, n_col - 1],
                              cax=host_ax.inset_axes([1.0 + colorbar_pad, 0.2, 0.05, 0.6]),
                              **cb_kw)
            if cb_label:
                cb.set_label(cb_label)
    elif show_colorbar and share_lim == "col":
        for j in range(n_col):
            host_ax = axes[n_row - 1, j]
            cb = fig.colorbar(
                images[n_row - 1, j],
                cax=host_ax.inset_axes([0.0, -0.05, 1.0, 0.05]),
                orientation="horizontal",
                **cb_kw,
            )
            if cb_label:
                cb.set_label(cb_label)

    if has_col_labels:
        if len(col_labels) != n_col:
            raise ValueError(f"col_labels has {len(col_labels)} entries but data has {n_col} columns.")
        for j, label in enumerate(col_labels):
            lax = fig.add_subplot(gs[row0 - 1, col0 + j])
            lax.axis("off")
            lax.text(0.5, 0.1, label, ha="center", va="bottom", fontsize=11, transform=lax.transAxes)

    if has_row_labels:
        if len(row_labels) != n_row:
            raise ValueError(f"row_labels has {len(row_labels)} entries but data has {n_row} rows.")
        for i, label in enumerate(row_labels):
            lax = fig.add_subplot(gs[row0 + i, col0 - 1])
            lax.axis("off")
            lax.text(0.9, 0.5, label, ha="right", va="center", fontsize=11,
                     rotation=90, transform=lax.transAxes)

    if has_col_title:
        tax = fig.add_subplot(gs[0, col0:col0 + n_col])
        tax.axis("off")
        tax.text(0.5, 0.1, col_title, ha="center", va="bottom", fontsize=13,
                 fontweight="bold", transform=tax.transAxes)

    if has_row_title:
        tax = fig.add_subplot(gs[row0:row0 + n_row, 0])
        tax.axis("off")
        tax.text(0.9, 0.5, row_title, ha="right", va="center", fontsize=13,
                 fontweight="bold", rotation=90, transform=tax.transAxes)

    return fig, axes


# ===========================================================================
# 9. Electrode colouring
# ===========================================================================

def color_elec(df, shrink=0.5, elev=-20, wrap=360, equalize=0.9):
    """
    Assign RGB colours to electrodes: electrodes go around the centroid on the
    2D flattened surface, mapped to a full turn around the black-white
    diagonal (grey axis) of the RGB cube.

    - angle around centroid -> angle around the grey axis (hue)
    - distance from centroid -> distance from the grey axis (saturation,
      rho=1 lands exactly on the cube surface)
    - third principal component -> position along the grey axis (lightness,
      magnitude controlled by lift)
    - electrodes within the same (hemisphere, region) are first contracted
      toward the group centroid before computing colours
    - only the left hemisphere is used; the right hemisphere mirrors and
      reuses the colours in order

    Parameters
    ----------
    df : DataFrame, with ['r', 'a', 's', 'region'], label as index or a column
    shrink : contraction ratio toward the centroid within a region; larger
        makes colours within the same region closer
    rho_min : minimum saturation ratio, to avoid all-grey electrodes near the
        centroid
    lift : magnitude of lightness change with the third principal component
        (0 means fixed mid-grey)
    wrap : total hue angle covered (degrees); less than 360 avoids electrodes
        on either side of the gap having the same colour

    Returns
    -------
    dict {label: (R, G, B)}, values in [0, 1]
    """
    df = df.copy().dropna()

    if df.index.name == 'label' or 'label' not in df.columns:
        df = df.reset_index()
        if 'label' not in df.columns and 'index' in df.columns:
            df = df.rename(columns={'index': 'label'})

    df['hemi'] = df['label'].astype(str).str[0]
    coords = df[['r', 'a', 's']].to_numpy(dtype=float)

    centroids = (
        df.groupby(['hemi', 'region'], dropna=False)[['r', 'a', 's']]
        .transform('mean')
        .to_numpy(dtype=float)
    )
    shrunk = centroids + (1 - shrink) * (coords - centroids)

    left_mask = (df['hemi'] == 'L').to_numpy()
    right_mask = (df['hemi'] == 'R').to_numpy()

    left = shrunk[left_mask]
    left = left - left.mean(axis=0)
    _, _, Vt = np.linalg.svd(left, full_matrices=False)
    scores = left @ Vt.T

    if np.corrcoef(scores[:, 0], df.loc[left_mask, 'a'])[0, 1] > 0:
        scores[:, 0] *= -1
    if np.corrcoef(scores[:, 1], df.loc[left_mask, 'r'])[0, 1] < 0:
        scores[:, 1] *= -1

    ang = np.arctan2(scores[:, 1], scores[:, 0])
    rad = np.hypot(scores[:, 0], scores[:, 1])
    n = len(ang)

    srt = np.sort(ang)
    gaps = np.diff(np.append(srt, srt[0] + 2 * np.pi))
    start = srt[(np.argmax(gaps) + 1) % n]
    phi = (ang - start) % (2 * np.pi)

    def spread(x):
        lin = (x - x.min()) / (x.max() - x.min())
        rk = (rankdata(x) - 1) / (len(x) - 1)
        return (1 - equalize) * lin + equalize * rk

    hue = spread(phi) * np.deg2rad(wrap)
    lat = (2 * spread(rad) - 1) * np.deg2rad(elev)

    e1 = np.array([2, -1, -1]) / np.sqrt(6)
    e2 = np.array([0, 1, -1]) / np.sqrt(2)
    e3 = np.ones(3) / np.sqrt(3)
    u = (np.cos(lat) * np.cos(hue))[:, None] * e1 \
        + (np.cos(lat) * np.sin(hue))[:, None] * e2 \
        + np.sin(lat)[:, None] * e3

    left_norm = 0.5 + 0.5 * u / np.abs(u).max(axis=1, keepdims=True)

    labels_left = df.loc[left_mask, 'label'].to_numpy()
    labels_right = df.loc[right_mask, 'label'].to_numpy()

    order_left = np.argsort(-scores[:, 0])
    order_right = np.argsort(scores[:, 0])

    color_dict = {}
    for i in order_left:
        color_dict[labels_left[i]] = left_norm[i]
    for i in order_right:
        color_dict[labels_right[i]] = left_norm[i]

    return color_dict


# ===========================================================================
# 10. Layout builder — developer only, reachable through ``__main__``
# ===========================================================================
#
# Nothing below is imported by the plotting code.  Run
#
#     python -m bmi_free.viz.cortex
#
# to regenerate ``layout_<version>.npz`` and ``montage_<version>.fif`` from the
# source drawings.  This is the only place that needs PyMuPDF.

def _pymupdf():
    """Import PyMuPDF, which is an optional dependency."""
    try:
        import pymupdf
    except ModuleNotFoundError:
        try:
            import fitz as pymupdf
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "PyMuPDF is required to build layout assets but is not installed.\n"
                "    pip install bmi_free[cortex-assets]"
            ) from exc
    return pymupdf


def _flip(p, H):
    return (p.x, H - p.y)


def _drawing_to_path(drawing, H):
    """Convert one PDF drawing into (verts, codes) in canvas coordinates.

    Only cubic curves (``c``) and straight lines (``l``) are supported: the
    source outlines are pure bezier artwork, so anything else means the export
    changed and should be inspected rather than silently approximated.
    """
    verts, codes = [], []
    cur = None
    for item in drawing["items"]:
        kind = item[0]
        if kind not in ("c", "l"):
            raise ValueError(
                f"unsupported PDF path item {kind!r}: only cubic curves ('c') and "
                "lines ('l') are supported. Re-export the drawing without "
                "rectangles or quad curves."
            )
        p_start = item[1]
        if cur is None or not np.allclose(cur, (p_start.x, p_start.y)):
            verts.append(_flip(p_start, H))
            codes.append(MplPath.MOVETO)
        if kind == "c":
            _, _, c1, c2, p_end = item
            verts.extend([_flip(c1, H), _flip(c2, H), _flip(p_end, H)])
            codes.extend([MplPath.CURVE4] * 3)
        else:
            p_end = item[2]
            verts.append(_flip(p_end, H))
            codes.append(MplPath.LINETO)
        cur = (p_end.x, p_end.y)
    return verts, codes


def _pdf_page(fname):
    """Read one PDF page into (canvas, [(verts, codes), ...])."""
    pymupdf = _pymupdf()
    doc = pymupdf.open(str(fname))
    try:
        page = doc[0]
        canvas = np.array([page.rect.width, page.rect.height], dtype=float)
        paths = []
        for drawing in page.get_drawings():
            verts, codes = _drawing_to_path(drawing, canvas[1])
            if verts:
                paths.append((verts, codes))
    finally:
        doc.close()
    return canvas, paths


def _pdf_dot_centers(fname):
    """Read electrode dots (filled ellipses) into (centers, mean_radius, canvas)."""
    pymupdf = _pymupdf()
    doc = pymupdf.open(str(fname))
    try:
        page = doc[0]
        W, H = page.rect.width, page.rect.height
        centers, radii = [], []
        for drawing in page.get_drawings():
            r = drawing["rect"]
            centers.append([(r.x0 + r.x1) / 2, (H - r.y0 + H - r.y1) / 2])
            radii.append(((r.x1 - r.x0) + (r.y1 - r.y0)) / 4)
    finally:
        doc.close()
    return np.array(centers, dtype=float), float(np.mean(radii)), np.array([W, H], dtype=float)


def _path_gap(verts):
    """Distance between the first and last vertex of an open path."""
    return float(np.hypot(*(np.subtract(verts[-1], verts[0]))))


def _close_path(verts, codes):
    """Close a path with a straight chord, reusing the first vertex."""
    verts, codes = list(verts), list(codes)
    if codes[-1] != MplPath.CLOSEPOLY:
        verts.append(verts[0])
        codes.append(MplPath.CLOSEPOLY)
    return verts, codes


def find_boundary_candidates(paths, xy, hemi):
    """Return the indices of paths that enclose one hemisphere and not the other."""
    hemi = np.asarray(hemi)
    n_side = max(int((hemi == "L").sum()), int((hemi == "R").sum()))
    found = []
    for i, (verts, codes) in enumerate(paths):
        inside = MplPath(verts, codes).contains_points(xy)
        n_l = int((inside & (hemi == "L")).sum())
        n_r = int((inside & (hemi == "R")).sum())
        if min(n_l, n_r) > 0:
            continue
        if max(n_l, n_r) < 0.5 * n_side:
            continue
        found.append(i)
    return found


def fit_affine(ras, target, pitch_deg=_PROJ_PITCH_DEG):
    """Fit a pitched orthographic RAS -> canvas mapping against *target*.

    The pitch is taken as given (it is a design choice); the per-axis scale and
    offset are solved by least squares.  Returns ``(affine, params, rmse)``
    where ``params`` is ``[pitch_deg, sx, sy, tx, ty]``.
    """
    ras = np.asarray(ras, dtype=float)
    target = np.asarray(target, dtype=float)
    theta = np.radians(pitch_deg)
    u = ras[:, 1] * np.cos(theta) - ras[:, 2] * np.sin(theta)

    ax = np.column_stack([ras[:, 0], np.ones(len(ras))])
    ay = np.column_stack([u, np.ones(len(ras))])
    sx, tx = np.linalg.lstsq(ax, target[:, 0], rcond=None)[0]
    sy, ty = np.linalg.lstsq(ay, target[:, 1], rcond=None)[0]

    affine = np.array([
        [sx, 0.0, 0.0, tx],
        [0.0, sy * np.cos(theta), -sy * np.sin(theta), ty],
    ])
    rmse = float(np.sqrt(((apply_affine(affine, ras) - target) ** 2).sum(1).mean()))
    return affine, np.array([pitch_deg, sx, sy, tx, ty]), rmse


def _match_dots(ras, pitch_deg, centers):
    """Nearest-neighbour match of projected RAS onto PDF dot centres."""
    theta = np.radians(pitch_deg)
    loc = np.column_stack([
        ras[:, 0],
        ras[:, 1] * np.cos(theta) - ras[:, 2] * np.sin(theta),
    ])
    loc_norm = MinMaxScaler().fit_transform(loc)
    centers_norm = MinMaxScaler().fit_transform(centers)
    dist = cdist(loc_norm, centers_norm, metric="euclidean")
    matched = np.argmin(dist, axis=1)
    max_err = float(np.max(np.min(dist, axis=1)))
    return centers[matched], max_err


def _rasterize(polys, canvas, density):
    """Rasterise a list of mpl Path onto a canvas-sized boolean grid."""
    nx = int(round(canvas[0] * density))
    ny = int(round(canvas[1] * density))
    xs = (np.arange(nx) + 0.5) / density
    ys = (np.arange(ny) + 0.5) / density
    gx, gy = np.meshgrid(xs, ys)
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    mask = np.zeros(len(pts), dtype=bool)
    for p in polys:
        mask |= p.contains_points(pts)
    return mask.reshape(ny, nx)


def _influence_mask(by_hemi, canvas, radius_pt, density, sigma_pt=0.4):
    """Per-hemisphere union of influence disks, hole-filled and smoothed."""
    from scipy import ndimage

    nx = int(round(canvas[0] * density))
    ny = int(round(canvas[1] * density))
    xs = (np.arange(nx) + 0.5) / density
    ys = (np.arange(ny) + 0.5) / density
    gx, gy = np.meshgrid(xs, ys)
    pts = np.column_stack([gx.ravel(), gy.ravel()])

    out = {}
    for side, centres in by_hemi.items():
        centres = np.asarray(centres, dtype=float)
        if len(centres) == 0:
            continue
        dist = np.empty(len(pts))
        for s in range(0, len(pts), 20000):
            q = pts[s:s + 20000]
            dist[s:s + 20000] = np.sqrt(
                ((q[:, None, :] - centres[None]) ** 2).sum(-1)
            ).min(1)
        mask = (dist <= radius_pt).reshape(ny, nx)
        mask = ndimage.binary_fill_holes(mask)
        smoothed = ndimage.gaussian_filter(mask.astype(float), sigma=sigma_pt * density)
        out[side] = smoothed > 0.5
    return out


def _ratio(a, b):
    """Symmetric-difference ratio of two boolean masks."""
    union = (a | b).sum()
    return 0.0 if union == 0 else float((a ^ b).sum() / union)


def _flatten(paths):
    verts, codes, offsets = [], [], [0]
    for v, c in paths:
        verts.extend(np.asarray(v, dtype=float))
        codes.extend(np.asarray(c, dtype=np.uint8))
        offsets.append(len(verts))
    return (
        np.asarray(verts, dtype=float).reshape(-1, 2),
        np.asarray(codes, dtype=np.uint8),
        np.asarray(offsets, dtype=np.int32),
    )


# ---------------------------------------------------------------------------
# 10a. tkinter dialogues
# ---------------------------------------------------------------------------

def _tk():
    import tkinter as tk
    return tk


def _has_tk():
    try:
        _tk()
        return True
    except Exception:
        return False


def ask_choice(title, message, options, default=0):
    """Ask the user to pick one of *options*.  Returns the index or None."""
    if not _has_tk():
        print(f"\n{message}")
        for i, opt in enumerate(options):
            print(f"  [{i}] {opt}")
        raw = input(f"choice [{default}]: ").strip()
        return int(raw) if raw.isdigit() and int(raw) < len(options) else default

    tk = _tk()
    root = tk.Tk()
    root.title(title)
    var = tk.IntVar(value=default)
    result = {"value": None}

    tk.Label(root, text=message, anchor="w", justify="left").pack(
        padx=12, pady=(12, 6), fill="x")
    for i, opt in enumerate(options):
        tk.Radiobutton(root, text=opt, variable=var, value=i,
                       anchor="w", justify="left").pack(padx=20, fill="x")

    def ok():
        result["value"] = var.get()
        root.destroy()

    bar = tk.Frame(root)
    bar.pack(padx=12, pady=12, fill="x")
    tk.Button(bar, text="OK", width=10, command=ok).pack(side="right")
    tk.Button(bar, text="Cancel", width=10, command=root.destroy).pack(
        side="right", padx=(0, 8))
    root.mainloop()
    return result["value"]


def ask_values(title, fields):
    """Ask for several numeric values.  *fields* is [(label, default), ...]."""
    if not _has_tk():
        values = []
        print(f"\n{title}")
        for label, dflt in fields:
            raw = input(f"  {label} [{dflt}]: ").strip()
            values.append(float(raw) if raw else float(dflt))
        return values

    tk = _tk()
    root = tk.Tk()
    root.title(title)
    entries = []
    result = {"value": None}

    tk.Label(root, text=title, anchor="w").grid(
        row=0, column=0, columnspan=2, sticky="w", padx=12, pady=(12, 8))
    for row, (label, dflt) in enumerate(fields, start=1):
        tk.Label(root, text=label, anchor="w").grid(row=row, column=0, sticky="w", padx=12)
        var = tk.StringVar(value=str(dflt))
        tk.Entry(root, textvariable=var, width=14).grid(
            row=row, column=1, sticky="e", padx=12, pady=2)
        entries.append(var)

    def ok():
        try:
            result["value"] = [float(v.get()) for v in entries]
        except ValueError:
            return
        root.destroy()

    bar = tk.Frame(root)
    bar.grid(row=len(fields) + 1, column=0, columnspan=2, sticky="e", padx=12, pady=12)
    tk.Button(bar, text="OK", width=10, command=ok).pack(side="right")
    tk.Button(bar, text="Cancel", width=10, command=root.destroy).pack(
        side="right", padx=(0, 8))
    root.mainloop()
    return result["value"]


def pick_file(title, filetypes):
    """Ask the user for an existing file path.  Returns a Path or None."""
    if not _has_tk():
        raw = input(f"{title}: ").strip().strip('"')
        return Path(raw) if raw else None

    from tkinter import filedialog

    tk = _tk()
    root = tk.Tk()
    root.withdraw()
    chosen = filedialog.askopenfilename(title=title, filetypes=filetypes)
    root.destroy()
    return Path(chosen) if chosen else None


def _preview(paths, canvas, highlight, fname):
    """Render the outline with the highlighted paths in red."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    W, H = float(canvas[0]), float(canvas[1])
    fig = Figure(figsize=(3.2, 3.2 * H / W))
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    for i, (verts, codes) in enumerate(paths):
        on = i in highlight
        ax.add_patch(PathPatch(
            MplPath(verts, codes),
            facecolor="none",
            edgecolor="#d62728" if on else "#b8b8b8",
            lw=2.0 if on else 0.8,
        ))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(fname, dpi=110)


def ask_paths(title, paths, canvas, detected, preview_dir):
    """Let the user pick which outline paths are the outer contours.

    Returns a list of indices, or None when cancelled.
    """
    if not _has_tk():
        print(f"\n{title}")
        print(f"  detected: {detected}")
        raw = input("  indices (comma separated): ").strip()
        idx = [int(t) for t in raw.replace(",", " ").split() if t.isdigit()]
        return idx or None

    import tempfile

    tk = _tk()
    root = tk.Tk()
    root.title(title)
    result = {"value": None}

    preview_file = Path(preview_dir) / "outline_preview.png"
    _preview(paths, canvas, set(detected), preview_file)

    left = tk.Frame(root)
    left.pack(side="left", padx=(12, 6), pady=12)
    img = tk.PhotoImage(file=str(preview_file))
    label = tk.Label(left, image=img)
    label.image = img
    label.pack()

    right = tk.Frame(root)
    right.pack(side="left", padx=(6, 12), pady=12, fill="both", expand=True)
    tk.Label(right, text="Outer contours (Ctrl/Shift for multi-select)",
             anchor="w").pack(fill="x")
    listbox = tk.Listbox(right, selectmode="extended", width=42, height=16,
                         exportselection=False)
    listbox.pack(fill="both", expand=True)
    for i, (verts, codes) in enumerate(paths):
        v = np.asarray(verts, dtype=float)
        listbox.insert(
            "end",
            "path %2d  %2dp  x[%5.1f %5.1f]  y[%5.1f %5.1f]  gap %4.1f"
            % (i, len(v), v[:, 0].min(), v[:, 0].max(),
               v[:, 1].min(), v[:, 1].max(), _path_gap(verts)),
        )
    for i in detected:
        listbox.selection_set(i)

    def refresh(_event=None):
        chosen = set(listbox.curselection())
        _preview(paths, canvas, chosen, preview_file)
        new_img = tk.PhotoImage(file=str(preview_file))
        label.configure(image=new_img)
        label.image = new_img

    listbox.bind("<<ListboxSelect>>", refresh)

    def ok():
        result["value"] = sorted(int(i) for i in listbox.curselection())
        root.destroy()

    bar = tk.Frame(right)
    bar.pack(fill="x", pady=(8, 0))
    tk.Button(bar, text="OK", width=10, command=ok).pack(side="right")
    tk.Button(bar, text="Cancel", width=10, command=root.destroy).pack(
        side="right", padx=(0, 8))
    root.mainloop()
    return result["value"] or None


# ---------------------------------------------------------------------------
# 10b. build_layout
# ---------------------------------------------------------------------------

def build_layout(
    version=_DEFAULT_VERSION,
    outline_pdf=None,
    range_pdf=None,
    electrodes_pdf=None,
    elec_csv=None,
    pitch_deg=_PROJ_PITCH_DEG,
    range_mode="pdf",
    influence_mm=_DEFAULT_INFLUENCE_MM,
    snap_tol=_DEFAULT_SNAP_TOL,
    clip_to_boundary=True,
    montage_mode="ras",
    boundary_idx=None,
    density=_MASK_DENSITY,
    out_dir=None,
    interactive=True,
    verbose=True,
):
    """Regenerate ``layout_<version>.npz`` and ``montage_<version>.fif``.

    Developer-only entry point; the plotting code never calls this.  Requires
    PyMuPDF when reading source drawings.

    Parameters
    ----------
    outline_pdf, range_pdf, electrodes_pdf : path-like
        Source drawings.  ``outline_pdf`` is required; the other two depend on
        the chosen modes.
    elec_csv : path-like
        Electrode location table with NMT RAS columns ``r, a, s``.
    pitch_deg : float
        Pitch of the top-view projection, in degrees (negative tilts the
        superior axis away from the viewer).
    range_mode : {"pdf", "influence"}
        ``"pdf"`` rasterises ``range_pdf``; ``"influence"`` builds the region
        from electrode positions and the influence diameter.
    influence_mm : float
        Influence diameter in millimetres for ``range_mode="influence"``.
    snap_tol : float or None
        Symmetric-difference ratio below which a generated hemisphere region is
        replaced by the cortical boundary.  None disables snapping.
    clip_to_boundary : bool
        Intersect the generated region with the cortical boundary.
    montage_mode : {"ras", "pdf"}
        ``"ras"`` places electrodes with the fitted affine; ``"pdf"`` uses the
        dot centres drawn in ``electrodes_pdf``.
    boundary_idx : list of int, optional
        Outline path indices to treat as the outer contours.  Detected (and, in
        interactive mode, confirmed) when omitted.
    """
    if outline_pdf is None:
        raise ValueError("outline_pdf is required: point it at the cortical outline drawing")
    if elec_csv is None:
        raise ValueError("elec_csv is required to define the RAS -> canvas affine")

    out_dir = Path(out_dir) if out_dir is not None else _ASSET_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {}

    # ---- 1. electrodes -----------------------------------------------------
    df = pd.read_csv(str(elec_csv), index_col="label")
    df = df[df["r"].notna()]
    labels = [n for n in df.index if n not in _SKIP_CHANNELS]
    df = df.loc[labels]
    ras = df[["r", "a", "s"]].to_numpy(dtype=float)
    hemi = np.array([str(n)[0] for n in labels])

    # ---- 2. target positions, affine --------------------------------------
    dot_radius = None
    centers = None
    if electrodes_pdf is not None:
        centers, dot_radius, _ = _pdf_dot_centers(electrodes_pdf)
    if montage_mode == "pdf" and centers is not None:
        target, match_err = _match_dots(ras, pitch_deg, centers)
        report["dot_match_max_error"] = match_err
    else:
        fif = out_dir / f"montage_{version}.fif"
        if not fif.exists():
            fif = montage_path(version)
        if not fif.exists():
            raise FileNotFoundError(
                f"cannot fit the affine: neither montage mode 'pdf' nor an existing "
                f"montage asset ({fif.name}) is available"
            )
        old = mne.channels.read_dig_fif(str(fif))
        pos = old.get_positions()["ch_pos"]
        target = np.array([pos[n][:2] for n in labels])

    affine, params, rmse = fit_affine(ras, target, pitch_deg)
    report["affine"] = affine
    report["affine_params"] = params
    report["fit_rmse_px"] = rmse
    report["fit_max_px"] = float(np.sqrt(((apply_affine(affine, ras) - target) ** 2).sum(1)).max())
    xy = apply_affine(affine, ras)

    # ---- 3. outline --------------------------------------------------------
    canvas, paths = _pdf_page(outline_pdf)
    report["canvas"] = canvas
    if layout_path(version).exists():
        old_canvas = load_layout(version).canvas
        if not np.allclose(canvas, old_canvas):
            warnings.warn(
                f"new canvas {canvas} differs from the published layout "
                f"{old_canvas}; downstream figures will change",
                stacklevel=2,
            )

    detected = find_boundary_candidates(paths, xy, hemi)
    if boundary_idx is None:
        closed = [i for i, (v, _c) in enumerate(paths) if _path_gap(v) < 1e-3]
        if closed:
            boundary_idx = closed
        elif interactive:
            choice = ask_choice(
                "Cortical outline",
                "The outline drawing has no closed outer contour.\n"
                "How should the boundary be specified?",
                ["Auto-detect from electrode coverage", "Pick paths manually"],
                default=0,
            )
            if choice is None:
                raise RuntimeError("layout build cancelled")
            if choice == 1:
                import tempfile
                with tempfile.TemporaryDirectory() as tmp:
                    picked = ask_paths(
                        "Select the outer contours", paths, canvas, detected, tmp)
                if not picked:
                    raise RuntimeError("layout build cancelled")
                boundary_idx = picked
            else:
                boundary_idx = detected
        else:
            boundary_idx = detected

    boundary_idx = sorted(int(i) for i in boundary_idx)
    if not boundary_idx:
        raise RuntimeError("no outer contour found; pass boundary_idx explicitly")

    boundary_raw = [paths[i] for i in boundary_idx]
    gaps = [_path_gap(boundary_raw[k][0]) for k in range(len(boundary_raw))]
    report["boundary_idx"] = boundary_idx
    report["boundary_closure_gap_pt"] = gaps

    boundary = [_close_path(v, c) for v, c in boundary_raw]
    boundary_paths = [MplPath(v, c) for v, c in boundary]
    boundary_hemi = []
    for p in boundary_paths:
        inside = p.contains_points(xy)
        boundary_hemi.append("L" if (inside & (hemi == "L")).sum() >= (inside & (hemi == "R")).sum() else "R")
    report["boundary_hemi"] = boundary_hemi

    bmask = {side: _rasterize([p], canvas, density)
             for side, p in zip(boundary_hemi, boundary_paths)}

    # ---- 4. range ----------------------------------------------------------
    if range_mode == "pdf":
        if range_pdf is None:
            raise ValueError("range_mode='pdf' needs range_pdf")
        _, rpaths = _pdf_page(range_pdf)
        mask = _rasterize([MplPath(v, c) for v, c in rpaths], canvas, density)
        report["range_source"] = str(range_pdf)
    elif range_mode == "influence":
        radius_pt = influence_mm / 2.0 * params[2]
        by_hemi = {s: xy[hemi == s] for s in ("L", "R") if (hemi == s).any()}
        regions = _influence_mask(by_hemi, canvas, radius_pt, density)
        mask = np.zeros_like(next(iter(regions.values())))
        report["range_source"] = "influence"
        report["influence_mm"] = influence_mm
        report["influence_radius_pt"] = radius_pt
        snap = {}
        for side, region in regions.items():
            ref = bmask.get(side)
            if ref is not None:
                ratio = _ratio(region, ref)
                snap[side] = ratio
                if snap_tol is not None and ratio <= snap_tol:
                    region = ref
                elif clip_to_boundary:
                    region = region & ref
            mask |= region
        report["snap_ratio"] = snap
    else:
        raise ValueError(f"unknown range_mode {range_mode!r}")

    report["range_coverage_pt2"] = float(mask.sum() / density ** 2)

    # ---- 5. montage --------------------------------------------------------
    if montage_mode == "pdf" and centers is not None:
        ch_xy = target
    else:
        ch_xy = xy
    if dot_radius is not None:
        elec_radius = dot_radius
    elif layout_path(version).exists():
        elec_radius = load_layout(version).elec_radius
    else:
        elec_radius = _DEFAULT_ELEC_DIAMETER_MM / 2 * params[2]

    ch_pos = {n: np.array([ch_xy[i, 0], ch_xy[i, 1], 0.0]) for i, n in enumerate(labels)}
    montage = mne.channels.make_dig_montage(
        ch_pos=ch_pos,
        nasion=np.array([canvas[0], canvas[1], elec_radius]),
        lpa=np.zeros(3),
        rpa=np.zeros(3),
        coord_frame="unknown",
    )

    # ---- 6. write ----------------------------------------------------------
    ov, oc, oo = _flatten(paths)
    bv, bc, bo = _flatten(boundary)
    layout_file = out_dir / f"layout_{version}.npz"
    np.savez_compressed(
        layout_file,
        version=np.array(version),
        canvas=canvas,
        affine=affine,
        affine_params=params,
        pitch_deg=np.array(pitch_deg, dtype=float),
        elec_radius=np.array(elec_radius, dtype=float),
        outline_verts=ov, outline_codes=oc, outline_offsets=oo,
        boundary_idx=np.asarray(boundary_idx, dtype=np.int32),
        boundary_hemi=np.array(boundary_hemi),
        boundary_verts=bv, boundary_codes=bc, boundary_offsets=bo,
        mask=mask,
        mask_density=np.array(density, dtype=float),
        range_mode=np.array(range_mode),
    )
    montage_file = out_dir / f"montage_{version}.fif"
    montage.save(str(montage_file), overwrite=True)

    report["layout_file"] = layout_file
    report["montage_file"] = montage_file
    report["mask_shape"] = mask.shape

    if verbose:
        _print_report(report)
    return report


def _print_report(report):
    canvas = report.get("canvas")
    print("\n=== layout build ===")
    if "affine_params" in report:
        pitch, sx, sy, tx, ty = report["affine_params"]
        print("affine: pitch %+.2f deg, sx %.4f, sy %.4f, tx %.3f, ty %.3f px/mm"
              % (pitch, sx, sy, tx, ty))
        print("        fit rmse %.3f px, max %.3f px" % (report["fit_rmse_px"], report["fit_max_px"]))
        print("        matrix  x = %+.6f r %+.6f s + %.4f" % (
            report["affine"][0, 0], report["affine"][0, 2], report["affine"][0, 3]))
        print("                y = %+.6f a %+.6f s + %.4f" % (
            report["affine"][1, 1], report["affine"][1, 2], report["affine"][1, 3]))
    if "dot_match_max_error" in report:
        print("electrode dot match: max normalised error %.4f" % report["dot_match_max_error"])
    print("boundary: paths %s (%s), closure gaps %s pt" % (
        report.get("boundary_idx"), report.get("boundary_hemi"),
        ["%.2f" % g for g in report.get("boundary_closure_gap_pt", [])]))
    if report.get("snap_ratio"):
        print("range snap ratio: %s (tol may replace with boundary)" % {
            k: round(v, 4) for k, v in report["snap_ratio"].items()})
    print("range coverage: %.1f pt^2" % report.get("range_coverage_pt2", 0.0))
    print("wrote %s" % report.get("layout_file"))
    print("wrote %s" % report.get("montage_file"))
    if canvas is not None:
        print("canvas: %.3f x %.3f pt, mask %s" % (canvas[0], canvas[1], report.get("mask_shape")))


def _parse_args(argv):
    import argparse

    p = argparse.ArgumentParser(
        prog="python -m bmi_free.viz.cortex",
        description="Build the viz.cortex layout and montage caches from source "
                    "drawings. Requires PyMuPDF.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--version", default=_DEFAULT_VERSION)
    p.add_argument("--outline", dest="outline_pdf", help="cortical outline PDF")
    p.add_argument("--range", dest="range_pdf", help="range mask PDF")
    p.add_argument("--electrodes", dest="electrodes_pdf", help="electrode dot PDF")
    p.add_argument("--elec-csv", dest="elec_csv", help="electrode location CSV (NMT RAS)")
    p.add_argument("--pitch", dest="pitch_deg", type=float, default=_PROJ_PITCH_DEG)
    p.add_argument("--range-mode", choices=("pdf", "influence"), default=None)
    p.add_argument("--influence-mm", type=float, default=_DEFAULT_INFLUENCE_MM)
    p.add_argument("--snap-tol", type=float, default=_DEFAULT_SNAP_TOL)
    p.add_argument("--no-snap", action="store_true")
    p.add_argument("--no-clip", action="store_true")
    p.add_argument("--montage-mode", choices=("ras", "pdf"), default=None)
    p.add_argument("--boundary", help="comma separated outline path indices")
    p.add_argument("--density", type=float, default=_MASK_DENSITY)
    p.add_argument("--out", dest="out_dir", default=None)
    p.add_argument("--yes", action="store_true", help="accept defaults, no dialogues")
    return p.parse_args(argv)


_DRAWING_TYPES = [("PDF", "*.pdf"), ("All files", "*.*")]


def _main(argv=None):
    args = _parse_args(argv)
    interactive = not args.yes

    outline_pdf = Path(args.outline_pdf) if args.outline_pdf else None
    if outline_pdf is None and interactive:
        outline_pdf = pick_file("Select the cortical outline PDF", _DRAWING_TYPES)
    if outline_pdf is None:
        raise SystemExit("no outline PDF given; pass --outline or run interactively")

    elec_csv = Path(args.elec_csv) if args.elec_csv else None
    if elec_csv is None:
        default_csv = _ELEC_LOC_PATH / f"elec_loc_{args.version}.csv"
        if interactive:
            elec_csv = pick_file(
                f"Select the electrode location CSV (default: {default_csv})",
                [("CSV", "*.csv"), ("All files", "*.*")],
            )
        if elec_csv is None and default_csv.exists():
            elec_csv = default_csv
    if elec_csv is None:
        raise SystemExit("no electrode CSV given; pass --elec-csv or run interactively")

    range_mode = args.range_mode
    if range_mode is None:
        range_mode = "pdf" if args.range_pdf else "influence"
        if interactive and args.range_pdf is None:
            choice = ask_choice(
                "Range mask",
                "How should the interpolation region be defined?",
                ["Read a range PDF", "Build from electrode influence diameter"],
                default=1,
            )
            range_mode = "pdf" if choice == 0 else "influence"

    range_pdf = Path(args.range_pdf) if args.range_pdf else None
    if range_mode == "pdf" and range_pdf is None:
        if interactive:
            range_pdf = pick_file("Select the range mask PDF", _DRAWING_TYPES)
        if range_pdf is None:
            raise SystemExit("range_mode='pdf' needs --range")

    montage_mode = args.montage_mode
    if montage_mode is None:
        montage_mode = "ras"
        if interactive:
            choice = ask_choice(
                "Electrode montage",
                "How should the montage be generated?",
                ["From RAS + affine (recommended)",
                 "From electrode dot centres in a PDF"],
                default=0,
            )
            montage_mode = "ras" if choice == 0 else "pdf"

    electrodes_pdf = Path(args.electrodes_pdf) if args.electrodes_pdf else None
    if montage_mode == "pdf" and electrodes_pdf is None:
        if interactive:
            electrodes_pdf = pick_file("Select the electrode PDF", _DRAWING_TYPES)
        if electrodes_pdf is None:
            raise SystemExit("montage_mode='pdf' needs --electrodes")

    influence_mm = args.influence_mm
    pitch_deg = args.pitch_deg
    if interactive:
        fields = [("pitch (deg)", pitch_deg)]
        if range_mode == "influence":
            fields.append(("influence diameter (mm)", influence_mm))
        values = ask_values("Projection parameters", fields)
        if values:
            pitch_deg = values[0]
            if range_mode == "influence":
                influence_mm = values[1]

    boundary_idx = None
    if args.boundary:
        boundary_idx = [int(t) for t in args.boundary.replace(",", " ").split() if t.strip()]

    return build_layout(
        version=args.version,
        outline_pdf=outline_pdf,
        range_pdf=range_pdf,
        electrodes_pdf=electrodes_pdf,
        elec_csv=elec_csv,
        pitch_deg=pitch_deg,
        range_mode=range_mode,
        influence_mm=influence_mm,
        snap_tol=None if args.no_snap else args.snap_tol,
        clip_to_boundary=not args.no_clip,
        montage_mode=montage_mode,
        boundary_idx=boundary_idx,
        density=args.density,
        out_dir=args.out_dir,
        interactive=interactive,
    )


if __name__ == "__main__":
    _main(sys.argv[1:])
