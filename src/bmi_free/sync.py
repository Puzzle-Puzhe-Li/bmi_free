"""Synchronize the video and ECoG timelines of a block.

Shared by the ``04_synchronization`` notebooks and the browser app, so the
fitted parameters and the on-demand refit cannot drift apart.

The unit of alignment is a row of ``aligned_frames.csv``: row ``r`` holds each
camera's local frame index, defined as that camera's frame number minus its
first frame number. The standardized coordinate table shares that row index,
and triangulation already assumes the cameras are synchronous, so each row
carries exactly one time.

``fit_frame_to_sample`` maps a frame index onto the ECoG timeline::

    sample_time = slope * frame_time + intercept

``fixed_fps`` selects how the frame time is built:

- ``True``: linear in the frame index, using the block frame rate. No
  per-camera clock is consulted, so ``agg`` has no effect.
- ``False``: each camera's own timestamps define the frame time, and ``agg``
  collapses the cameras per frame.

Manual blink annotations are the only independent link to ECoG. Different
camera views judge eyelid closure at systematically different frames, so the
fit carries one annotation-bias intercept per camera. Those biases are treated
as a nuisance term and removed; the returned intercept is the balanced mean
across cameras. Annotations whose camera-corrected residual still exceeds
``OUTLIER_RESIDUAL_MS`` are trimmed iteratively so isolated mis-annotations
cannot skew the linear fit.
"""

import json

import numpy as np
import pandas as pd
from matplotlib import colormaps
from sklearn.linear_model import LinearRegression

from bmi_free.annot import (ANNOT_KIND_BEHAV, ANNOT_KIND_INVOL,
                            ANNOT_KIND_JITTER, ANNOT_KIND_KIN,
                            ANNOT_KIND_MISS, read_annots, write_annots)
from bmi_free.io import (
    get_blink_workspace_path,
    get_block_raw_path,
    get_path,
    import_aligned_frames,
    import_data_info,
    loc2sn,
)

SCHEMES = ((True, "mean"), (True, "median"), (False, "mean"), (False, "median"))

# Annotation families whose onsets live on the video-derived timeline.
VIDEO_DERIVED_KINDS = (ANNOT_KIND_INVOL, ANNOT_KIND_BEHAV, ANNOT_KIND_KIN,
                       ANNOT_KIND_MISS, ANNOT_KIND_JITTER)

# Annotations whose camera-corrected residual exceeds this limit (ms) are
# excluded from the fit, and the model is refitted iteratively.
OUTLIER_RESIDUAL_MS = 100.0
OUTLIER_MAX_ITER = 10

# One fixed colour per camera so every figure assigns the same colour to a camera.
CAMERA_ORDER = ("F", "FO", "R", "RO", "B", "BO", "L", "LO")
CAMERA_COLORS = dict(zip(CAMERA_ORDER, colormaps["tab10"].colors))


def scheme_name(fixed_fps, agg):
    """Readable scheme label, e.g. ``fixed-mean``."""
    return f"{'fixed' if fixed_fps else 'unfixed'}-{agg}"


def import_camera_clocks(block):
    """Return the aligned frame table and one clock array per camera.

    Each clock maps a camera's local frame index to seconds since that camera's
    first frame. Start times are only guaranteed within one frame, which is the
    same assumption triangulation already makes.
    """
    frames = import_aligned_frames(block)
    clocks = {}
    for loc in frames.columns:
        df = pd.read_csv(get_block_raw_path(block) / f"{loc2sn(loc)}.csv")
        frame_number = df["frame_number"].to_numpy(dtype=float)
        timestamp = df["timestamp"].to_numpy(dtype=float)
        local = (frame_number - frame_number.min()).astype(int)
        clock = np.full(int(local.max()) + 1, np.nan)
        clock[local] = (timestamp - timestamp.min()) / 1000.0
        clocks[loc] = clock
    return frames, clocks


def import_blink_annotations(block):
    """Return manual blink annotations as a long ``blink_id/camera/blink_time/frame_id`` table.

    ``blink_time`` (s on the ECoG timeline) is the stable key: it survives a
    blink re-detection, while ``blink_id`` is only the row order of the table
    that produced the workspace and may be renumbered later.
    """
    workspace = get_blink_workspace_path(block)
    records = []
    for camera_dir in sorted(p for p in workspace.iterdir() if p.is_dir()):
        path = camera_dir / f"blink_frame_{camera_dir.name}.xlsx"
        if not path.exists():
            continue
        df = pd.read_excel(path)
        df.columns = [str(column).strip() for column in df.columns]
        valid = df["blink_frame_id"].notna() & df["blink_time"].notna()
        for blink_id, blink_time, frame_id in zip(
                df.loc[valid, "blink_id"],
                df.loc[valid, "blink_time"],
                df.loc[valid, "blink_frame_id"]):
            records.append({
                "blink_id": int(blink_id),
                "camera": camera_dir.name,
                "blink_time": float(blink_time),
                "frame_id": int(frame_id),
            })
    return pd.DataFrame(records).sort_values(["blink_time", "camera"]).reset_index(drop=True)


def frame_time(block, fixed_fps=True, agg="mean"):
    """Time (s, zeroed at row 0) of every aligned frame row.

    With ``fixed_fps`` the axis is linear in the frame index and ``agg`` is
    ignored. Otherwise the per-camera clocks are aggregated per frame.
    """
    frames, clocks = import_camera_clocks(block)
    n_rows = len(frames)

    if fixed_fps:
        fps = float(import_data_info(block, if_select=False)["fps"])
        return np.arange(n_rows, dtype=float) / fps

    per_camera = np.column_stack([
        _camera_time(frames[loc], clocks[loc]) for loc in frames.columns
    ])
    aggregate = np.nanmedian if agg == "median" else np.nanmean
    return aggregate(per_camera, axis=1)


def _camera_time(row_frames, clock):
    """Map a column of local frame indices to seconds; out-of-range rows are NaN."""
    index = pd.to_numeric(row_frames, errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(index)
    out = np.full(len(index), np.nan)
    index = index[valid].astype(int)
    inside = (index >= 0) & (index < len(clock))
    values = np.full(len(index), np.nan)
    values[inside] = clock[index[inside]]
    out[valid] = values
    return out


def blink_table(block, fixed_fps=True, agg="mean"):
    """Time of every manual annotation, one row per (blink, camera) pair."""
    frames, _ = import_camera_clocks(block)
    annotations = import_blink_annotations(block)
    axis = frame_time(block, fixed_fps=fixed_fps, agg=agg)
    row_of = {
        loc: pd.Series(np.arange(len(frames)), index=frames[loc].to_numpy())
        for loc in frames.columns
    }

    times = []
    for camera, frame_id in zip(annotations["camera"], annotations["frame_id"]):
        row = row_of[camera].get(frame_id, np.nan)
        times.append(axis[int(row)] if np.isfinite(row) else np.nan)

    table = annotations.assign(video_time=np.asarray(times, dtype=float))
    table["sample_time"] = table["blink_time"]
    table.insert(0, "block", block)
    return table.dropna(subset=["video_time", "sample_time"]).reset_index(drop=True)


def _fit_camera_coefs(video_time, sample_time, cameras):
    """Least-squares fit of a common slope with one intercept per camera."""
    levels = sorted(set(cameras))
    design = np.column_stack(
        [video_time] + [(cameras == level).astype(float) for level in levels]
    )
    coef, *_ = np.linalg.lstsq(design, sample_time, rcond=None)
    per_camera = dict(zip(levels, coef[1:]))
    intercept = float(np.mean(list(per_camera.values())))
    offsets = {level: float(value - intercept) for level, value in per_camera.items()}
    return float(coef[0]), intercept, offsets


def _camera_residual_ms(table, slope, intercept, offsets):
    """Camera-corrected residuals (ms) of the annotations in ``table``."""
    video_time = table["video_time"].to_numpy(dtype=float)
    sample_time = table["sample_time"].to_numpy(dtype=float)
    cameras = table["camera"].to_numpy()
    raw_ms = (sample_time - (slope * video_time + intercept)) * 1000.0
    bias = np.array([offsets.get(c, 0.0) for c in cameras])
    return raw_ms - bias * 1000.0


def _trim_outliers(table, outlier_ms):
    """Iteratively drop annotations whose camera-corrected residual is too large.

    Each pass refits the common slope and per-camera biases, then removes the
    annotations above ``outlier_ms`` until the kept set is stable. Returns
    ``(kept_table, rejected_table)``.
    """
    kept = table.reset_index(drop=True)
    rejected = []
    for _ in range(OUTLIER_MAX_ITER):
        slope, intercept, offsets = _fit_camera_coefs(
            kept["video_time"].to_numpy(dtype=float),
            kept["sample_time"].to_numpy(dtype=float),
            kept["camera"].to_numpy())
        residual_ms = _camera_residual_ms(kept, slope, intercept, offsets)
        mask = np.abs(residual_ms) <= outlier_ms
        if mask.all():
            break
        if mask.sum() < 3 or kept.loc[mask, "camera"].nunique() < 2:
            break
        rejected.append(kept.loc[~mask])
        kept = kept.loc[mask].reset_index(drop=True)
    rejected_df = (pd.concat(rejected, ignore_index=True)
                   if rejected else table.iloc[0:0].copy())
    return kept, rejected_df


def _fit_camera_model(table, outlier_ms=None):
    """Fit the camera-bias model, optionally trimming large residuals first."""
    fit_table = table.reset_index(drop=True)
    rejected = fit_table.iloc[0:0]
    if outlier_ms is not None:
        fit_table, rejected = _trim_outliers(fit_table, outlier_ms)

    video_time = fit_table["video_time"].to_numpy(dtype=float)
    sample_time = fit_table["sample_time"].to_numpy(dtype=float)
    cameras = fit_table["camera"].to_numpy()
    if len(np.unique(cameras)) < 2:
        raise ValueError("At least two cameras are required for a camera model")

    slope, intercept, offsets = _fit_camera_coefs(video_time, sample_time, cameras)
    model = LinearRegression()
    model.coef_ = np.array([slope])
    model.intercept_ = intercept
    model.n_features_in_ = 1

    raw_ms = (sample_time - (slope * video_time + intercept)) * 1000.0
    adjusted_ms = _camera_residual_ms(fit_table, slope, intercept, offsets)
    camera_bias = pd.DataFrame({
        "camera": list(offsets.keys()),
        "bias_ms": [value * 1000.0 for value in offsets.values()],
        "n": [int(np.sum(cameras == level)) for level in offsets.keys()],
    }).sort_values("bias_ms").reset_index(drop=True)
    metrics = {
        "n_annotations": int(len(table)),
        "n_used": int(len(fit_table)),
        "n_rejected": int(len(rejected)),
        "n_blinks": int(table["blink_id"].nunique()),
        "n_blinks_used": int(fit_table["blink_id"].nunique()),
        "outlier_residual_ms": float(outlier_ms) if outlier_ms is not None else None,
        "slope": slope,
        "intercept_s": intercept,
        "rmse_annotation_raw_ms": float(np.sqrt(np.mean(raw_ms ** 2))),
        "rmse_annotation_ms": float(np.sqrt(np.mean(adjusted_ms ** 2))),
        "camera_bias_span_ms": float((camera_bias["bias_ms"].max() -
                                      camera_bias["bias_ms"].min())),
        "camera_bias": camera_bias.to_dict(orient="records"),
    }
    return model, metrics, fit_table


def fit_with_camera_bias(table, outlier_ms=None):
    """Fit a common slope plus one annotation-bias intercept per camera.

    The reported intercept is the mean of the per-camera intercepts, so the
    mapping does not depend on which cameras happened to annotate most blinks.
    When ``outlier_ms`` is given, annotations whose camera-corrected residual
    exceeds that threshold are removed and the model is refitted iteratively.
    """
    model, metrics, _ = _fit_camera_model(table, outlier_ms=outlier_ms)
    return model, metrics


def fit_frame_to_sample(block, fixed_fps=True, agg="mean",
                        outlier_ms=OUTLIER_RESIDUAL_MS):
    """Fit the frame-index to sample-time mapping and return ``(model, metrics)``.

    ``model`` maps the time axis returned by :func:`frame_time` with the same
    ``fixed_fps`` and ``agg`` onto ECoG time (origin = first sample of the raw
    recording). Outlier annotations above ``outlier_ms`` are trimmed before the
    final fit; pass ``outlier_ms=None`` to keep every annotation.
    """
    table = blink_table(block, fixed_fps=fixed_fps, agg=agg)
    model, metrics, kept = _fit_camera_model(table, outlier_ms=outlier_ms)
    metrics.update({
        "block": block,
        "scheme": scheme_name(fixed_fps, agg),
        "fixed_fps": bool(fixed_fps),
        "aggregation": agg,
        "cv_rmse_ms": cross_validate(kept, agg, True),
    })
    return model, metrics


def sync_model_path(block):
    """Path of the saved video-to-ECoG model of one block.

    The browser writes this JSON when it refits the synchronization; every
    consumer (kinematics, panels) reads it back, so the fitted parameters have
    a single home.
    """
    return get_path("ecog") / "ica" / str(block) / f"model_sync_{block}_video2ecog.json"


def load_sync_model(block):
    """Return ``(slope, intercept_s)`` of the saved video-to-ECoG model."""
    path = sync_model_path(block)
    if not path.exists():
        raise FileNotFoundError(f"No video synchronization model: {path}")
    metrics = json.loads(path.read_text(encoding="utf-8"))
    return float(metrics["slope"]), float(metrics["intercept_s"])


def _aggregate(table, column, agg):
    """Collapse annotations to one row per blink (keyed by blink time)."""
    aggregate = "median" if agg == "median" else "mean"
    keyed = table.assign(blink_time=table["blink_time"].round(6))
    return keyed.groupby("blink_time").agg(
        sample_time=("sample_time", "first"),
        video_time=(column, aggregate),
        n_cameras=("camera", "nunique"),
    ).reset_index()


def _camera_corrected_time(table, slope, offsets):
    """Shift each annotation's video time by its camera's annotation bias."""
    bias = table["camera"].map(lambda c: offsets.get(c, 0.0)).to_numpy(dtype=float)
    return table["video_time"].to_numpy(dtype=float) + bias / slope


def fit_pairs(video_time, sample_time):
    """Fit ``sample_time = slope * video_time + intercept`` and return residuals."""
    video_time = np.asarray(video_time, dtype=float).ravel()
    sample_time = np.asarray(sample_time, dtype=float).ravel()
    if len(video_time) < 3 or np.ptp(video_time) == 0:
        raise ValueError("At least three distinct valid time pairs are required")

    model = LinearRegression().fit(video_time.reshape(-1, 1), sample_time)
    residual_ms = (sample_time - model.predict(video_time.reshape(-1, 1))) * 1000.0
    sse = float(np.sum(residual_ms ** 2))
    sxx = float(np.sum((video_time - video_time.mean()) ** 2))
    metrics = {
        "n_events": int(len(video_time)),
        "slope": float(model.coef_[0]),
        "slope_se": float(np.sqrt(sse / (len(video_time) - 2) / sxx)) if sxx > 0 else np.nan,
        "slope_dev_ppm": float((model.coef_[0] - 1.0) * 1e6),
        "intercept_s": float(model.intercept_),
        "rmse_ms": float(np.sqrt(np.mean(residual_ms ** 2))),
        "mae_ms": float(np.mean(np.abs(residual_ms))),
        "max_abs_error_ms": float(np.max(np.abs(residual_ms))),
    }
    return model, metrics


def cross_validate(table, agg, camera_corrected, n_splits=5, seed=0):
    """Blink-level k-fold RMSE (ms) of the whole pairing and fitting pipeline."""
    blinks = np.unique(table["blink_time"].round(6))
    rng = np.random.default_rng(seed)
    rng.shuffle(blinks)
    errors = []
    for test_ids in np.array_split(blinks, n_splits):
        test = table["blink_time"].round(6).isin(test_ids).to_numpy()
        train = ~test
        if camera_corrected:
            slope, _, offsets = _fit_camera_coefs(
                table["video_time"].to_numpy(dtype=float)[train],
                table["sample_time"].to_numpy(dtype=float)[train],
                table["camera"].to_numpy()[train])
            shifted = _camera_corrected_time(table, slope, offsets)
        else:
            shifted = table["video_time"].to_numpy(dtype=float)

        tmp = table.assign(paired_time=shifted)
        train_pairs = _aggregate(tmp[train], "paired_time", agg)
        test_pairs = _aggregate(tmp[test], "paired_time", agg)
        model, _ = fit_pairs(train_pairs["video_time"], train_pairs["sample_time"])
        predicted = model.predict(test_pairs["video_time"].to_numpy().reshape(-1, 1))
        errors.append(test_pairs["sample_time"].to_numpy() - predicted)
    return float(np.sqrt(np.mean(np.concatenate(errors) ** 2)) * 1000.0)


def within_blink_spread(block, fixed_fps=True, agg="mean"):
    """Spread (ms) of the per-camera times of each blink seen by 2+ cameras."""
    table = blink_table(block, fixed_fps=fixed_fps, agg=agg)
    grouped = table.groupby(table["blink_time"].round(6))["video_time"]
    counts = grouped.count()
    keep = counts.index[counts >= 2]
    if len(keep) == 0:
        return np.array([]), 0
    spread_ms = ((grouped.max() - grouped.min()).loc[keep]).to_numpy(dtype=float) * 1000.0
    return spread_ms, int(len(keep))


def remap_time(t, old_slope, old_intercept, new_slope, new_intercept):
    """Map times from one video-to-ECoG model onto another.

    ``t`` is a time (s) on the ECoG timeline under the old model. The returned
    time is the same video instant on the ECoG timeline under the new model.
    """
    return new_intercept + new_slope * (
        np.asarray(t, dtype=float) - old_intercept) / old_slope


def remap_video_annotations(block, old_slope, old_intercept,
                            new_slope, new_intercept):
    """Re-time the video-derived annotation tables of a block after a re-sync.

    Involvement, behavior, velocity peaks, tracking gaps and jitter keep their
    position in video time: each onset is mapped through the old and new
    models and each duration scales with the slope ratio. ECoG-derived tables
    (bad segments, blink events) are left untouched. Returns the number of
    remapped rows per table kind.
    """
    if old_slope == new_slope and old_intercept == new_intercept:
        return {}
    ratio = new_slope / old_slope
    counts = {}
    for kind in VIDEO_DERIVED_KINDS:
        df = read_annots(block, kind)
        if df.empty:
            continue
        onset = pd.to_numeric(df["onset"], errors="coerce")
        duration = pd.to_numeric(df["duration"], errors="coerce")
        ok = onset.notna()
        if not ok.any():
            continue
        df.loc[ok, "onset"] = remap_time(
            onset[ok].to_numpy(dtype=float), old_slope, old_intercept,
            new_slope, new_intercept)
        dur_ok = duration.notna()
        df.loc[dur_ok, "duration"] = duration[dur_ok].to_numpy(dtype=float) * ratio
        write_annots(block, df, kind)
        counts[kind] = int(ok.sum())
    return counts


def time_base_deviation(block, agg="mean"):
    """Deviation of the timestamp time axis from its own best-fit straight line.

    A free affine fit absorbs every linear component of the time axis, so this
    deviation is the only part an ``fixed_fps`` axis cannot reproduce.
    """
    timeline = frame_time(block, fixed_fps=False, agg=agg)
    rows = np.arange(len(timeline), dtype=float)
    trend = np.polyfit(rows, timeline, 1)
    deviation_ms = (timeline - np.polyval(trend, rows)) * 1000.0
    frame_ms = 1000.0 / float(import_data_info(block, if_select=False)["fps"])
    return {
        "block": block,
        "aggregation": agg,
        "max_abs_dev_ms": float(np.max(np.abs(deviation_ms))),
        "max_abs_dev_frames": float(np.max(np.abs(deviation_ms)) / frame_ms),
        "std_dev_ms": float(np.std(deviation_ms)),
        "frame_ms": frame_ms,
    }


def compare_schemes(blocks, n_splits=5, seed=0):
    """Score the four schemes for each block, indexed by ``(block, scheme)``."""
    rows = []
    for block in blocks:
        frame_ms = 1000.0 / float(import_data_info(block, if_select=False)["fps"])
        for fixed_fps, agg in SCHEMES:
            table = blink_table(block, fixed_fps=fixed_fps, agg=agg)
            _, camera_metrics = fit_with_camera_bias(table)

            offsets = {row["camera"]: row["bias_ms"] / 1000.0
                       for row in camera_metrics["camera_bias"]}
            corrected = table.assign(paired_time=_camera_corrected_time(
                table, camera_metrics["slope"], offsets))
            pairs = _aggregate(corrected, "paired_time", agg)
            _, correction_metrics = fit_pairs(pairs["video_time"], pairs["sample_time"])

            spread_ms, n_spread = within_blink_spread(block, fixed_fps=fixed_fps, agg=agg)
            rows.append({
                "block": block,
                "scheme": scheme_name(fixed_fps, agg),
                "n_blinks": camera_metrics["n_blinks"],
                "n_multicam_blinks": n_spread,
                "spread_median_ms": float(np.median(spread_ms)) if n_spread else np.nan,
                "slope_dev_ppm": correction_metrics["slope_dev_ppm"],
                "rmse_camera_ms": correction_metrics["rmse_ms"],
                "rmse_camera_frames": correction_metrics["rmse_ms"] / frame_ms,
                "rmse_annotation_ms": camera_metrics["rmse_annotation_ms"],
                "camera_bias_span_ms": camera_metrics["camera_bias_span_ms"],
                "cv_camera_ms": cross_validate(table, agg, True, n_splits, seed),
            })
    comparison = pd.DataFrame(rows)
    comparison["cv_camera_frames"] = comparison["cv_camera_ms"] / comparison.apply(
        lambda row: 1000.0 / float(import_data_info(row["block"], if_select=False)["fps"]),
        axis=1)
    return comparison.set_index(["block", "scheme"])
