"""Generic multi-channel curve panel (shared by EEG and kinematics).

Shows a WINDOW_SEC-second window with the playhead fixed in the center; data scrolls
with the master clock. Data time = master clock time - t_offset (i.e. the data's time
zero maps to that second of the master clock).
"""
import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

from . import config


class ClickableAxis(pg.AxisItem):
    """Left channel-name axis: double-clicking a row invokes a callback with that row's name."""

    def __init__(self, *args, names=None, on_double_click=None,
                 on_alt_click=None, on_label_click=None, on_label_double_click=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._names = list(names or [])
        self._cb = on_double_click
        self._alt_cb = on_alt_click
        self._label_cb = on_label_click
        self._label_dbl_cb = on_label_double_click

    def _row_name(self, ev):
        vb = self.linkedView()
        if vb is None or not self._names:
            return None
        y = vb.mapSceneToView(ev.scenePos()).y()
        row = len(self._names) - 1 - int(round(y))
        return self._names[row].strip() if 0 <= row < len(self._names) else None

    def mouseClickEvent(self, ev):
        if ev.button() == QtCore.Qt.MouseButton.LeftButton:
            if (self._label_dbl_cb and ev.double()
                    and self.label.sceneBoundingRect().contains(ev.scenePos())):
                self._label_dbl_cb()
                ev.accept()
                return            
            if (self._label_cb and not ev.double()
                    and self.label.sceneBoundingRect().contains(ev.scenePos())):
                self._label_cb()
                ev.accept()
                return
            if (self._alt_cb and ev.modifiers() & QtCore.Qt.KeyboardModifier.AltModifier):
                name = self._row_name(ev)
                if name is not None:
                    self._alt_cb(name)
                ev.accept()
                return
            if ev.double() and self._cb:
                name = self._row_name(ev)
                if name is not None:
                    self._cb(name)
                ev.accept()
                return
        super().mouseClickEvent(ev)

class SignalPanel(QtWidgets.QWidget):
    gainChanged = QtCore.Signal(float)     # current sensitivity (data units per channel spacing)
    channelDoubleClicked = QtCore.Signal(str)   # double-click a channel name on the left
    channelAltClicked = QtCore.Signal(str)
    axisLabelClicked = QtCore.Signal()  
    axisLabelDoubleClicked = QtCore.Signal()   
    rightClicked = QtCore.Signal(QtCore.QPoint)

    def __init__(self, data, names, fs, clock, colors=None, t_offset=0.0,
                 unit_per_spacing=100.0, remove_mean=False, zero_baseline=False,
                 show_time_axis=True, axis_zero=0.0, 
                 marks=None, mark_color=(70, 70, 70), mark_height=0.35,
                 ylabel=None, y_top_pad=None, shade=None, shade_color=(180, 180, 180, 120), parent=None):
        super().__init__(parent)
        self.data = data
        self.names = names
        self.fs = float(fs)
        self.clock = clock
        self.t_offset = float(t_offset)
        self.axis_zero = float(axis_zero)      # EEG time corresponding to axis zero
        self.unit_per_spacing = float(unit_per_spacing)
        self.remove_mean = remove_mean
        self.n_ch, self.n_samp = data.shape
        self.has_nan = bool(np.isnan(data).any())
        self.half = config.WINDOW_SEC / 2.0
        self.n_win = int(round(config.WINDOW_SEC * self.fs))
        # channel 0 at the top
        self.offsets = np.arange(self.n_ch - 1, -1, -1, dtype=np.float32)[:, None]

        left_axis = ClickableAxis("left", names=names,
                                  on_double_click=self.channelDoubleClicked.emit,
                                  on_alt_click=self.channelAltClicked.emit,
                                  on_label_click=self.axisLabelClicked.emit,
                                  on_label_double_click=self.axisLabelDoubleClicked.emit)
        self.left_axis = left_axis
        self.zero_baseline = zero_baseline
        self.y_top_pad = y_top_pad
        self.plot = pg.PlotWidget(axisItems={"left": left_axis})
        self.plot.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)        
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.plot)

        pi = self.plot.getPlotItem()
        pi.setMouseEnabled(False, False)
        pi.setMenuEnabled(False)
        pi.hideButtons()
        pi.showGrid(x=True, y=zero_baseline, alpha=0.25)

        bottom = pi.getAxis("bottom")
        if show_time_axis:
            pi.setLabel("bottom", "Time (s)")
        else:                                   # keep the grid lines, only hide tick labels
            bottom.setStyle(showValues=False)
            bottom.setHeight(6)

        ax = pi.getAxis("left")
        ax.setTicks([[(float(self.n_ch - 1 - i), n) for i, n in enumerate(names)]])
        ax.setWidth(config.AXIS_WIDTH)
        font = QtGui.QFont()
        font.setPointSize(5)
        ax.setStyle(tickFont=font)
        if ylabel:
            pi.setLabel("left", ylabel)

        if zero_baseline:
            top = self.n_ch - 1 + (y_top_pad if y_top_pad is not None else 0.6)
            pi.setYRange(-0.6, top, padding=0)
        else:
            pi.setYRange(-1, self.n_ch + 0.5, padding=0)

        colors = colors or {}
        self.curves = []                       # one curve per channel, individually colored
        for name in names:
            color = colors.get(name.strip(), config.LINE_COLOR)
            c = pg.PlotCurveItem(pen=pg.mkPen(color, width=1))
            pi.addItem(c)
            self.curves.append(c)

        self.user_regions = []
        self.shade_item = None
        self.mark_item = None
        self.shade_color = shade_color
        self.mark_color = mark_color
        self.mark_height = mark_height
        self.shade_eeg = np.asarray(shade, dtype=float) if shade is not None and len(shade) else None
        self.marks_eeg = np.asarray(marks, dtype=float) if marks is not None and len(marks) else None
        self.user_shade_eeg = None
        self.user_shade_color = (100, 100, 100, 120)
        self._rebuild_shade()
        self._rebuild_marks()

        self.playhead = pg.InfiniteLine(pos=0, angle=90, movable=False,
                                        pen=pg.mkPen("r", width=1.5))
        self.playhead.setZValue(10)        
        pi.addItem(self.playhead)

        self.peak_item = pg.ScatterPlotItem(size=config.PEAK_DOT_SIZE, pxMode=True,
                                            pen=pg.mkPen("k", width=0.8))
        self.peak_item.setZValue(5)
        pi.addItem(self.peak_item)
        self._reset_peaks()        

        self.plot.viewport().installEventFilter(self)
        clock.timeChanged.connect(self.update_view)
        self.update_view(clock.time)

    def set_data(self, data, names, fs, t_offset, colors=None,
                 unit_per_spacing=None, ylabel=None):
        pi = self.plot.getPlotItem()
        for c in self.curves:
            pi.removeItem(c)
        self.data, self.names, self.fs = data, names, float(fs)
        self.t_offset = float(t_offset)
        self.n_ch, self.n_samp = data.shape
        self.has_nan = bool(np.isnan(data).any())
        self.n_win = int(round(config.WINDOW_SEC * self.fs))
        self.offsets = np.arange(self.n_ch - 1, -1, -1, dtype=np.float32)[:, None]
        if unit_per_spacing is not None:
            self.unit_per_spacing = float(unit_per_spacing)
        self.left_axis._names = list(names)
        self.left_axis.setTicks([[(float(self.n_ch - 1 - i), n) for i, n in enumerate(names)]])
        if ylabel:
            pi.setLabel("left", ylabel)
        if self.zero_baseline:
            top = self.n_ch - 1 + (self.y_top_pad if self.y_top_pad is not None else 0.6)
            pi.setYRange(-0.6, top, padding=0)
        else:
            pi.setYRange(-1, self.n_ch + 0.5, padding=0)
        colors = colors or {}
        self.curves = []
        for name in names:
            c = pg.PlotCurveItem(pen=pg.mkPen(colors.get(name.strip(), config.LINE_COLOR), width=1))
            pi.addItem(c)
            self.curves.append(c)
        self._reset_peaks()            
        self.gainChanged.emit(self.unit_per_spacing)
        self.update_view(self.clock.time)

    def _reset_peaks(self):
        self._pk_idx = np.empty(0, dtype=np.int64)
        self._pk_row = np.empty(0, dtype=np.int64)
        self._pk_brush = np.empty(0, dtype=object)

    def set_peaks(self, times, names, colors=None):
        self._reset_peaks()
        rows = {n.strip().lower(): i for i, n in enumerate(self.names)}
        row = np.array([rows.get(n.strip().lower(), -1) for n in names], dtype=np.int64)
        idx = np.round((np.asarray(times, dtype=float) - self.t_offset) * self.fs).astype(np.int64)

        unknown = sorted({n for n, r in zip(names, row) if r < 0})
        if unknown:
            print(f"[peak] names not present in kinematics data: {unknown}")

        ok = (row >= 0) & (idx >= 0) & (idx < self.n_samp)
        order = np.argsort(idx[ok], kind="stable")
        self._pk_idx = idx[ok][order]
        self._pk_row = row[ok][order]
        colors = colors or {}
        self._pk_brush = np.array(
            [pg.mkBrush(colors.get(self.names[r].strip(), config.LINE_COLOR)) for r in self._pk_row],
            dtype=object)
        self.update_view(self.clock.time)
        return len(self._pk_idx)

    def _update_peaks(self, a, b, mean):
        lo, hi = np.searchsorted(self._pk_idx, (a, b))
        if hi <= lo:
            self.peak_item.clear()
            return
        idx, row = self._pk_idx[lo:hi], self._pk_row[lo:hi]
        val = self.data[row, idx]
        if mean is not None:
            val = val - mean[row, 0]
        y = val / self.unit_per_spacing + self.offsets[row, 0]
        x = idx / self.fs + self.t_offset - self.axis_zero
        ok = np.isfinite(y)
        self.peak_item.setData(x=x[ok], y=y[ok], brush=self._pk_brush[lo:hi][ok])

    def set_user_shade(self, spans, color=(100, 100, 100, 120)):
        self.user_shade_color = color
        self.user_shade_eeg = None if not spans else np.asarray(spans, dtype=float)
        self._rebuild_user_shade()

    def _rebuild_user_shade(self):
        pi = self.plot.getPlotItem()
        for r in self.user_regions:
            pi.removeItem(r)
        self.user_regions = []
        if self.user_shade_eeg is None or len(self.user_shade_eeg) == 0:
            return
        arr = self.user_shade_eeg - self.axis_zero
        r = pg.BarGraphItem(x0=arr[:, 0], x1=arr[:, 1], y0=-2, y1=self.n_ch + 2,
                            brush=pg.mkBrush(*self.user_shade_color), pen=pg.mkPen(None))
        r.setZValue(-9)
        pi.addItem(r)
        self.user_regions.append(r)

    def eventFilter(self, obj, ev):
        if obj is self.plot.viewport() and ev.type() == QtCore.QEvent.Type.MouseButtonRelease:
            if ev.button() == QtCore.Qt.MouseButton.RightButton:
                self.rightClicked.emit(ev.globalPosition().toPoint())
                return True
        return super().eventFilter(obj, ev)

    # ---- public interface ----
    def change_gain(self, more_sensitive):
        f = config.GAIN_STEP
        self.unit_per_spacing = self.unit_per_spacing / f if more_sensitive else self.unit_per_spacing * f
        self.gainChanged.emit(self.unit_per_spacing)
        self.update_view(self.clock.time)

    def set_remove_mean(self, on):
        self.remove_mean = bool(on)
        self.update_view(self.clock.time)

    def set_axis_zero(self, zero):
        """Re-zero the displayed time axis (sample start) and re-render all overlays."""
        self.axis_zero = float(zero)
        self._rebuild_shade()
        self._rebuild_marks()
        self._rebuild_user_shade()
        self.update_view(self.clock.time)

    def set_marks(self, marks):
        """Replace the tick marks (EEG time in seconds) and re-render them."""
        self.marks_eeg = np.asarray(marks, dtype=float) if marks is not None and len(marks) else None
        self._rebuild_marks()

    def _rebuild_shade(self):
        pi = self.plot.getPlotItem()
        if self.shade_item is not None:
            pi.removeItem(self.shade_item)
            self.shade_item = None
        if self.shade_eeg is None or len(self.shade_eeg) == 0:
            return
        arr = self.shade_eeg - self.axis_zero
        self.shade_item = pg.BarGraphItem(x0=arr[:, 0], x1=arr[:, 1], y0=-2, y1=self.n_ch + 2,
                                          brush=pg.mkBrush(*self.shade_color), pen=pg.mkPen(None))
        self.shade_item.setZValue(-10)
        pi.addItem(self.shade_item)

    def _rebuild_marks(self):
        pi = self.plot.getPlotItem()
        if self.mark_item is not None:
            pi.removeItem(self.mark_item)
            self.mark_item = None
        if self.marks_eeg is None or len(self.marks_eeg) == 0:
            return
        x = self.marks_eeg - self.axis_zero
        y = np.full_like(x, -0.45 if self.zero_baseline else -0.7)
        self.mark_item = pg.ScatterPlotItem(x=x, y=y, size=config.BLINK_DOT_SIZE,
                                            pxMode=True, pen=pg.mkPen(None),
                                            brush=pg.mkBrush(*self.mark_color))
        self.mark_item.setZValue(5)
        pi.addItem(self.mark_item)

    # ---- rendering ----
    def update_view(self, t):
        td = t - self.t_offset                          # the data's own time
        i0 = int(round((td - self.half) * self.fs))
        a = max(i0 - 1, 0)                              # take one extra sample on each side to avoid edge gaps
        b = min(i0 + self.n_win + 1, self.n_samp)

        pi = self.plot.getPlotItem()
        tz = t - self.axis_zero
        pi.setXRange(tz - self.half, tz + self.half, padding=0)
        self.playhead.setPos(tz)

        if b - a < 2:
            for c in self.curves:
                c.setData([], [])
            self.peak_item.clear()
            return

        seg = self.data[:, a:b]
        m = None
        if self.remove_mean:
            m = np.nanmean(seg, axis=1, keepdims=True) if self.has_nan else seg.mean(axis=1, keepdims=True)
            seg = seg - m

        y = seg * np.float32(1.0 / self.unit_per_spacing)
        y += self.offsets
        x = np.arange(a, b) / self.fs + self.t_offset - self.axis_zero
        for i, c in enumerate(self.curves):
            if self.has_nan:
                c.setData(x, y[i], connect="finite")
            else:
                c.setData(x, y[i], skipFiniteCheck=True)
        self._update_peaks(a, b, m)