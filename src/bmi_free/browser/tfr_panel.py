"""Time-frequency panel: shows the TFR (dB) of a single channel over the current WINDOW_SEC window, with the playhead fixed in the center.

The TFR is computed once for the selected channel over the whole array (Morlet wavelets, chunked + downsampled), then each frame only slices out the visible part.
Power units: data µV is first converted to V, then 10*log10(V^2).
The y axis is a logarithmic frequency axis: the TFR itself is still computed on a linear frequency grid, and the display resamples it onto logarithmically uniform rows.
"""
import hashlib

import numpy as np
import pyqtgraph as pg
from mne.time_frequency import tfr_array_morlet
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

from . import config

# y-axis ticks (Hz) and number of log-spaced display rows
FREQ_TICKS = (1, 4, 8, 13, 30, 80, 150)
LIN_TICKS = (20, 40, 60, 80, 100, 120, 140)
N_LOG_ROWS = 200
FREQ_OFFSET = 10.0

class TimeAxis(pg.AxisItem):
    """When offset is None, show sample-relative time; otherwise show video time as mm:ss. Double-clicking the axis label triggers the callback."""
    offset = None
    slope = 1.0
    on_double_click = None

    def tickStrings(self, values, scale, spacing):
        if self.offset is None:
            return super().tickStrings(values, scale, spacing)
        out = []
        for v in values:
            sec = int(round((v + self.offset) / self.slope))
            m, s = divmod(abs(sec), 60)
            out.append(f"{'-' if sec < 0 else ''}{m:02d}:{s:02d}")
        return out

    def mouseClickEvent(self, ev):
        if (ev.button() == QtCore.Qt.MouseButton.LeftButton and ev.double()
                and self.on_double_click is not None
                and self.label.sceneBoundingRect().contains(ev.scenePos())):
            self.on_double_click()
            ev.accept()
            return
        super().mouseClickEvent(ev)

class FreqAxis(pg.AxisItem):
    on_double_click = None

    def mouseClickEvent(self, ev):
        if (ev.button() == QtCore.Qt.MouseButton.LeftButton and ev.double()
                and self.on_double_click is not None
                and not self.label.sceneBoundingRect().contains(ev.scenePos())):
            self.on_double_click()
            ev.accept()
            return
        super().mouseClickEvent(ev)


class SmoothImageItem(pg.ImageItem):
    """Enable smooth interpolation while drawing (similar to gouraud shading)."""

    def paint(self, p, *args):
        p.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform, True)
        super().paint(p, *args)

def jet_lut(n=256):
    """Lookup table approximating matplotlib's 'jet'; returns (n, 3) uint8."""
    x = np.linspace(0.0, 1.0, n)
    r = np.clip(1.5 - np.abs(4 * x - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * x - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * x - 1), 0, 1)
    return (np.stack([r, g, b], axis=1) * 255).astype(np.uint8)


def compute_tfr_db(x_uv, fs, freqs, n_cycles, out_fs, progress=None):
    """x_uv: (n_samples,) µV. Returns (n_freqs, n_out) float32 dB at time resolution out_fs.
    Column k corresponds to time k / out_fs (seconds)."""
    decim = max(1, int(round(fs / out_fs)))
    n = x_uv.shape[0]
    n_out = -(-n // decim)
    out = np.empty((len(freqs), n_out), dtype=np.float32)

    chunk = 60_000 - (60_000 % decim)          # input samples per chunk (~120 s at 500 Hz), a multiple of decim
    margin = 5_000 - (5_000 % decim)           # margin on both sides (~10 s at 500 Hz), also a multiple of decim
    n_chunks = -(-n // chunk)
    for k, s in enumerate(range(0, n, chunk)):
        e = min(s + chunk, n)
        rs = max(0, s - margin)
        re_ = min(n, e + margin)
        x = (x_uv[rs:re_].astype(np.float64) * 1e-6)[None, None, :]      # -> V
        p = tfr_array_morlet(x, fs, freqs, n_cycles=n_cycles,
                             output="power", decim=decim, n_jobs=1, verbose="ERROR")[0, 0]
        off = (s - rs) // decim
        cnt = -(-(e - s) // decim)
        seg = p[:, off:off + cnt]
        out[:, s // decim: s // decim + seg.shape[1]] = (10.0 * np.log10(seg + 1e-30)).astype(np.float32)
        if progress:
            progress((k + 1) / n_chunks)
    return out


class TFRPanel(QtWidgets.QWidget):
    def __init__(self, data, names, fs, clock, axis_zero=0.0, cache_tag="",
                 channel=None, video_t0=None, video_slope=1.0, extra=None, parent=None):
        super().__init__(parent)
        self.data = data
        self._n_t = -(-data.shape[1] // max(1, int(round(fs / config.TFR_FS))))        
        self.names = [n.strip() for n in names]
        self.sources = {n.strip(): (data, i, cache_tag, 0.0) for i, n in enumerate(names)}
        for tag, (d, nm, off) in (extra or {}).items():
            for i, n in enumerate(nm):
                self.sources[n.strip()] = (d, i, tag, off)        
        self.fs = float(fs)
        self.clock = clock
        self.axis_zero = float(axis_zero)
        self.video_t0 = video_t0
        self.video_slope = float(video_slope)
        self.video_mode = False        
        self.cache_tag = cache_tag
        self.half = config.WINDOW_SEC / 2.0
        self.freqs = np.asarray(config.TFR_FREQS, dtype=float)
        self.n_cycles = np.clip(self.freqs / 2.0, *config.TFR_N_CYCLES_RANGE)
        self.out_fs = float(config.TFR_FS)
        self.df = float(self.freqs[1] - self.freqs[0]) if len(self.freqs) > 1 else 1.0

        # ---- log frequency axis: interpolation matrix from linear frequency rows to log-uniform rows ----
        self.f_lo = max(float(self.freqs[0] - self.df / 2), 1e-3)   # image lower edge (Hz)
        self.f_hi = float(self.freqs[-1] + self.df / 2)             # image upper edge (Hz)
        self.log_lo, self.log_hi = np.log10(self.f_lo + FREQ_OFFSET), np.log10(self.f_hi + FREQ_OFFSET)        
        step = (self.log_hi - self.log_lo) / N_LOG_ROWS
        centers = 10.0 ** (self.log_lo + (np.arange(N_LOG_ROWS) + 0.5) * step) - FREQ_OFFSET
        self._W = self._interp_matrix(self.freqs, centers)          # (N_LOG_ROWS, n_freqs)

        self.log_mode = False
        self._cache = {}                        # channel name -> (n_freqs, n_t) dB
        self._tfr = None
        self.channel = None

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        self.title = QtWidgets.QLabel()
        self.title.setStyleSheet("font-size: 9px;")
        self.title.setContentsMargins(config.AXIS_WIDTH, 0, 0, 0)
        lay.addWidget(self.title)

        self.time_axis = TimeAxis("bottom")
        self.time_axis.on_double_click = self.toggle_time_mode
        self.freq_axis = FreqAxis("left")
        self.freq_axis.on_double_click = self.toggle_log_mode
        self.plot = pg.PlotWidget(axisItems={"bottom": self.time_axis, "left": self.freq_axis})
        self.plot.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)        
        lay.addWidget(self.plot, 1)

        pi = self.plot.getPlotItem()
        pi.setMouseEnabled(False, False)
        pi.setMenuEnabled(False)
        pi.hideButtons()
        font = QtGui.QFont()
        font.setPointSize(5)                      # match the EEG channel-name font size
        for side in ("left", "bottom"):
            pi.getAxis(side).setStyle(tickFont=font)
        left = pi.getAxis("left")
        left.setWidth(config.AXIS_WIDTH)
        pi.setLabel("bottom", "Sample-relative time (s)")
        pi.setLabel("left", "Frequency (Hz)")
        self._apply_axis()

        self.img = SmoothImageItem()
        self.img.setLookupTable(jet_lut())
        self.img.setLevels(config.TFR_DB_RANGE)
        pi.addItem(self.img)

        self.playhead = pg.InfiniteLine(pos=0, angle=90, movable=False,
                                        pen=pg.mkPen("k", width=1.5))
        pi.addItem(self.playhead)

        if channel not in self.names:
            channel = self.names[0]
        self.set_channel(channel)
        clock.timeChanged.connect(self.update_view)

    @staticmethod
    def _interp_matrix(freqs, targets):
        """Linear interpolation matrix W such that W @ x(freqs) ≈ x(targets); target frequencies beyond the range take the endpoint value."""
        W = np.zeros((len(targets), len(freqs)), dtype=np.float32)
        for j, f in enumerate(targets):
            k = int(np.searchsorted(freqs, f))
            if k <= 0:
                W[j, 0] = 1.0
            elif k >= len(freqs):
                W[j, -1] = 1.0
            else:
                w = (f - freqs[k - 1]) / (freqs[k] - freqs[k - 1])
                W[j, k - 1], W[j, k] = 1.0 - w, w
        return W

    def toggle_time_mode(self):
        if self.video_t0 is None:
            return
        self.video_mode = not self.video_mode
        self.time_axis.offset = (self.axis_zero - self.video_t0) if self.video_mode else None
        self.time_axis.slope = self.video_slope
        self.plot.getPlotItem().setLabel(
            "bottom", "Video time (mm:ss)" if self.video_mode else "Sample-relative time (s)")
        self.time_axis.picture = None
        self.time_axis.update()    

    def _apply_axis(self):
        pi = self.plot.getPlotItem()
        if self.log_mode:
            ticks = [(float(np.log10(v + FREQ_OFFSET)), f"{v:g}") for v in FREQ_TICKS]
            y_lo = min(self.log_lo, np.log10(min(FREQ_TICKS) + FREQ_OFFSET))
            y_hi = max(self.log_hi, np.log10(max(FREQ_TICKS) + FREQ_OFFSET)) + 0.05
        else:
            ticks = [(float(v), f"{v:g}") for v in LIN_TICKS]
            y_lo, y_hi = self.f_lo, self.f_hi
        pi.getAxis("left").setTicks([ticks])
        pi.setYRange(y_lo, y_hi, padding=0)

    def toggle_log_mode(self):
        self.log_mode = not self.log_mode
        self._apply_axis()
        self.update_view(self.clock.time)

    # ---- public interface ----
    def set_channel(self, name):
        name = name.strip()
        if name not in self.sources:
            return
        self.channel = name
        self.title.setText(f"TFR channel: <b>{name}</b>")
        self._tfr = self._get_tfr(name)
        self.update_view(self.clock.time)

    # ---- computation / cache ----
    def _cache_file(self, name):
        d, ch, tag, off = self.sources[name]
        key = f"{self.freqs[0]}_{self.freqs[-1]}_{len(self.freqs)}_{self.out_fs}_" \
              f"{self.n_cycles.sum():.3f}_{d.shape[1]}_{self.fs}"
        h = hashlib.md5(key.encode()).hexdigest()[:8]
        return config.CACHE_DIR / f"tfr_{tag}_{name}_{h}.npy"

    def _get_tfr(self, name):
        if name in self._cache:
            return self._cache[name]
        f = self._cache_file(name)
        if f.exists():
            tfr = np.load(f)
        else:
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
            try:
                self.title.setText(f"TFR channel: <b>{name}</b> (computing...)")
                QtWidgets.QApplication.processEvents()
                d, ch, tag, off = self.sources[name]
                tfr = compute_tfr_db(d[ch], self.fs, self.freqs,
                                     self.n_cycles, self.out_fs)
                if off:
                    shift = int(round(off * self.out_fs))
                    full = np.full((tfr.shape[0], self._n_t), tfr.min(), dtype=np.float32)
                    if shift >= 0:
                        n = min(tfr.shape[1], self._n_t - shift)
                        full[:, shift:shift + n] = tfr[:, :n]
                    else:
                        n = min(tfr.shape[1] + shift, self._n_t)
                        full[:, :n] = tfr[:, -shift:-shift + n]
                    tfr = full
                config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
                np.save(f, tfr)
            finally:
                QtWidgets.QApplication.restoreOverrideCursor()
        self._cache[name] = tfr
        return tfr

    # ---- rendering ----
    def update_view(self, t):
        tz = t - self.axis_zero
        self.plot.getPlotItem().setXRange(tz - self.half, tz + self.half, padding=0)
        self.playhead.setPos(tz)
        if self._tfr is None:
            return

        nt = self._tfr.shape[1]
        k0 = max(int(np.floor((t - self.half) * self.out_fs)) - 1, 0)
        k1 = min(int(np.ceil((t + self.half) * self.out_fs)) + 2, nt)
        if k1 - k0 < 2:
            self.img.clear()
            return

        seg = self._tfr[:, k0:k1]
        if self.log_mode:
            seg = self._W @ seg
            y0, y1 = self.log_lo, self.log_hi
        else:
            y0, y1 = self.f_lo, self.f_hi
        self.img.setImage(seg.T, autoLevels=False, levels=config.TFR_DB_RANGE)
        x0 = (k0 - 0.5) / self.out_fs - self.axis_zero
        self.img.setRect(QtCore.QRectF(x0, y0, (k1 - k0) / self.out_fs, y1 - y0))