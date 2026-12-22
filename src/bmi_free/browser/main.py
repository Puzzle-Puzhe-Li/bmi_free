"""Entry point: python -m bmi_free.browser.main [block]   e.g. python -m bmi_free.browser.main A00"""
import sys

import mne
import numpy as np
import pandas as pd
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

from . import config
from bmi_free.io import get_path
from bmi_free.prep import find_blink_time_from_sources, prepare_ica
from .clock import Clock
from .eeg_loader import apply_channel_order, load_eeg
from .signal_panel import SignalPanel
from .video_panel import VideoPanel
from .tfr_panel import TFRPanel
from .involvement_panel import InvolvementPanel

from .kinematics_loader import (KinematicsData, load_kinematics_csv, load_blink_times, load_blink_times_csv,
                                load_video_sync, load_involvement_table, load_bad_spans,
                                load_kinematics_bad_spans, read_kinematics_bad_spans, load_peak_times)
from .involvement_model import CLEAR_LABEL, InvolvementModel
from .selection import SelectionHost, SelectionOverlay, SelectionController
from .ica_colors import compute_ica_colors
from .overview_bar import OverviewBar


class IcaWorker(QtCore.QObject):
    """Fit ICA and export sources / component plots off the UI thread."""

    done = QtCore.Signal(object, object)      # emits (ica, raw)
    failed = QtCore.Signal(str)
    progress = QtCore.Signal(str)             # emits stage label text

    def __init__(self, path, block, n_components, seed, segment, sample_start):
        super().__init__()
        self._path = path
        self._block = block
        self._n_components = n_components
        self._seed = seed
        self._segment = segment
        self._sample_start = sample_start

    def run(self):
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            from bmi_free.plot import plot_ica_properties, plot_ica_topomaps

            self.progress.emit("读取原始 BDF…")
            raw = mne.io.read_raw_bdf(self._path, preload=False, verbose="ERROR")
            ica, raw = prepare_ica(
                raw, n_components=self._n_components, seed=self._seed,
                segment=self._segment, sample_start=self._sample_start,
                sample_duration=config.ICA_SAMPLE_DURATION,
                muscle_threshold=config.ICA_MUSCLE_THRESHOLD,
                muscle_freq=config.ICA_MUSCLE_FREQ,
                progress=self.progress.emit,
                fit_sfreq=config.ICA_FIT_SFREQ)

            out_dir = config.ica_dir(self._block)
            out_dir.mkdir(parents=True, exist_ok=True)

            self.progress.emit("保存 ICA 结果…")
            ica.save(config.ica_fif_in_dir_path(self._block), overwrite=True)

            self.progress.emit("导出 ICA sources…")
            sources = ica.get_sources(raw)
            sources.apply_function(
                lambda x: x * config.ICA_SOURCES_GAIN, picks="all")
            sources.set_channel_types({ch: "misc" for ch in sources.ch_names})
            n_ch = len(sources.ch_names)
            sources._raw_extras = [{"units": np.full(n_ch, 1.0)}]
            sources._read_picks = [np.arange(n_ch)]
            sources._orig_units = {ch: "uV" for ch in sources.ch_names}
            sources.export(config.ica_sources_path(self._block), fmt="bdf",
                           overwrite=True, verbose="ERROR")

            self.progress.emit("绘制成分地形图…")
            fig = plot_ica_topomaps(ica)
            fig.savefig(out_dir / config.ICA_TOPOMAP_NAME, dpi=200,
                        bbox_inches="tight")
            plt.close(fig)

            self.progress.emit("绘制成分属性图…")
            plot_ica_properties(ica, raw, out_dir=out_dir,
                                max_epochs=config.ICA_MAX_EPOCHS)

            self.done.emit(ica, raw)
        except Exception as ex:
            self.failed.emit(str(ex))


class BlinkDetectWorker(QtCore.QObject):
    """Detect blink times from a chosen ICA component off the UI thread."""

    done = QtCore.Signal(object)      # emits np.ndarray of blink times (s, relative to sample_start)
    failed = QtCore.Signal(str)

    def __init__(self, sources_path, blink_ic, sample_start):
        super().__init__()
        self._sources_path = sources_path
        self._blink_ic = blink_ic
        self._sample_start = sample_start

    def run(self):
        try:
            sources = mne.io.read_raw_bdf(
                str(self._sources_path), preload=True, verbose="ERROR")
            times = find_blink_time_from_sources(
                sources, self._blink_ic, sample_start=self._sample_start)
            self.done.emit(times)
        except Exception as ex:
            self.failed.emit(str(ex))


class HelpDialog(QtWidgets.QDialog):
    ROWS = [
        ("Keyboard", None),
        ("Space", "Play / pause"),
        ("← / →", "Back / forward 1 s"),
        ("PgUp / PgDn", "Back / forward 10 s"),
        ("Shift + ← / →", "Previous / next segment start"),
        ("Ctrl + ← / →", "Back / forward 1 frame"),
        ("G", "Go to time (sample / video time, Enter to jump)"),
        ("Numpad + / -", "Zoom vertical scale in / out"),
        ("* / /", "Playback rate up / down"),
        ("Home / End", "Jump to start / end"),
        ("Ctrl + Z", "Undo involvement edit"),
        ("H", "Toggle this help"),
        ("Mouse", None),
        ("Double-click EEG channel name", "Switch TFR channel"),
        ("Double-click TFR y-axis ticks", "Toggle linear / log frequency axis"),
        ("Drag while paused", "Select a time range and set involvement"),
        ("Right-click involvement bar", "Undo / import / export"),
        ("Right-click kinematics panel", "Import / export kinematics bad spans"),
        ("Click progress bar or color bar", "Jump to the corresponding time"),
        ("Alt + left-click ICA channel name", "View that IC in detail"),
        ("Click ICA y-axis label", "View topomap of all ICs"),
    ]

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Shortcuts & help")
        html = ["<table cellspacing='4'>"]
        for k, v in self.ROWS:
            if v is None:
                html.append(f"<tr><td colspan='2'><b>{k}</b></td></tr>")
            else:
                html.append(
                    f"<tr><td><code>{k}</code>&nbsp;&nbsp;&nbsp;</td><td>{v}</td></tr>")
        html.append("</table>")
        lab = QtWidgets.QLabel("".join(html))
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(lab)

    def keyPressEvent(self, e):
        if e.key() == QtCore.Qt.Key.Key_H:
            self.accept()
        else:
            super().keyPressEvent(e)


class GotoDialog(QtWidgets.QDialog):
    def __init__(self, t_sample, t_video, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Go to time")
        self.kind = None
        self.value = 0.0
        self.sample_edit = QtWidgets.QLineEdit(f"{t_sample:.2f}")
        self.video_edit = QtWidgets.QLineEdit(self._fmt_mmss(t_video))
        form = QtWidgets.QFormLayout(self)
        form.addRow("Sample time (s)", self.sample_edit)
        form.addRow("Video time (mm:ss)", self.video_edit)
        self.sample_edit.returnPressed.connect(
            lambda: self._submit("sample", self.sample_edit))
        self.video_edit.returnPressed.connect(
            lambda: self._submit("video", self.video_edit))
        self.sample_edit.selectAll()

    @staticmethod
    def _fmt_mmss(s):
        cs = int(round(abs(s) * 100))
        m, r = divmod(cs, 6000)
        return f"{'-' if s < 0 else ''}{m:02d}:{r / 100:05.2f}"

    @staticmethod
    def _parse_mmss(text):
        text = text.strip()
        neg = text.startswith("-")
        v = 0.0
        for p in text.lstrip("-").split(":"):
            v = v * 60 + float(p)
        return -v if neg else v

    def _submit(self, kind, edit):
        try:
            v = self._parse_mmss(edit.text()) if kind == "video" else float(
                edit.text().strip())
        except ValueError:
            return
        self.kind, self.value = kind, v
        self.accept()


class JumpSlider(QtWidgets.QSlider):
    """Click anywhere on the slider to jump directly."""

    def mousePressEvent(self, e):
        if e.button() == QtCore.Qt.MouseButton.LeftButton:
            v = QtWidgets.QStyle.sliderValueFromPosition(
                self.minimum(), self.maximum(), int(e.position().x()), self.width())
            self.setValue(v)
        super().mousePressEvent(e)


class MainWindow(QtWidgets.QWidget):

    def __init__(self, eeg, kinematics, block, ica=None, raw_path=None):
        super().__init__()
        self.setWindowTitle(f"EEG Browser - block {block}")
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        QtWidgets.QApplication.instance().focusChanged.connect(lambda *_: self.setFocus() if not self.isActiveWindow()
                                                               or not isinstance(QtWidgets.QApplication.focusWidget(), QtWidgets.QLineEdit) else None)

        # Position of motion-data time zero on the EEG timeline
        if eeg.sample_start is not None:
            self.t0, self.t0_src = eeg.sample_start, "BDF annotation"
        else:
            self.t0, self.t0_src = config.EEG_OFFSET, "default offset"
        # sample_start that on-disk derived data (kinematics/peaks/bad spans) is relative to
        self._data_t0 = self.t0
        # Raw BDF source for the automatic blink detection
        self._raw_path = raw_path
        self._block = block
        self._blink_ic_name = None

        # ICA fitted by the 处理 → 独立成分分析 workflow (used to detect blinks)
        self._ica = None
        self._ica_raw = None
        self._ica_sources_names = []
        self._ica_thread = None
        self._ica_worker = None
        self._blink_thread = None
        self._blink_worker = None

        # Position of video time zero on the EEG timeline
        self.video_slope, self.video_intercept = (load_video_sync(config.sync_model_path(block))
                                                  if config.USE_VIDEO_SYNC else (1.0, 0.0))
        print(f"[sync] video slope {self.video_slope:.6f}, intercept {self.video_intercept:.4f} s")
        if eeg.video_start is not None:
            self.v0, self.v0_src = eeg.video_start + \
                config.VIDEO_OFFSET + self.video_intercept, "BDF annotation"
        else:
            self.v0, self.v0_src = self.t0 + config.VIDEO_OFFSET + \
                self.video_intercept, "sample_start fallback"

        # Blink times: prefer the manually-selected component blink times (CSV in the
        # ICA dir), then the legacy auto-detected CSV, then the video-relative table.
        bt_path = config.ica_blink_path(block)
        if not bt_path.exists():
            bt_path = config.blink_times_path(block)
        if bt_path.exists():
            blink_rel = load_blink_times_csv(bt_path)
            self.blink_times = blink_rel + self.t0
            self._blink_rel = blink_rel
            self._blink_uses_t0 = True
        else:
            vbase = eeg.video_start if eeg.video_start is not None else self.t0
            blink_rel = load_blink_times(config.blink_path(block))
            self.blink_times = blink_rel + vbase
            self._blink_rel = blink_rel
            self._blink_uses_t0 = eeg.video_start is None
        print(f"[blink] {len(self._blink_rel)} events")

        self.clock = Clock(eeg.duration, fps=config.FPS, parent=self)

        # Video (skip when missing or unreadable; the rest keeps working)
        self.video_panel = None
        vpath = config.video_path(block)
        if vpath.exists():
            try:
                self.video_panel = VideoPanel(
                    vpath, self.clock, t_offset=self.v0, slope=self.video_slope)
            except OSError as ex:
                print(f"[video] {ex}")
        else:
            print(f"[video] not found: {vpath}")

        # Frame rate for single-frame stepping; prefer the real video FPS, else config.FPS
        self.frame_fps = (self.video_panel.fps if self.video_panel is not None else config.FPS) / self.video_slope
        W, H, video_w = self._plan_geometry()
        self.resize(W, H)

        bad_spans = [(a + self.t0, b + self.t0) for a, b in load_bad_spans(config.ica_annotation_path(block))]
        kinematics_bad = [(a + self.t0, b + self.t0) for a, b in load_kinematics_bad_spans(config.kinematics_bad_path(block))]
        print(f"[kinematics bad span] {len(kinematics_bad)} spans")
        print(f"[bad span] {len(bad_spans)} spans")
        self._bad_spans = bad_spans

        self.kinematics_panel = SignalPanel(
            kinematics.data, kinematics.names, kinematics.fs, self.clock,
            colors=config.JOINT_COLORS,
            t_offset=self.t0 + kinematics.t_start,
            unit_per_spacing=config.KINEMATICS_PER_SPACING, remove_mean=False,
            zero_baseline=True, show_time_axis=False, axis_zero=self.t0,
            ylabel="Joint velocity (cm/s)", y_top_pad=config.KINEMATICS_YPAD_TOP, shade=kinematics_bad)

        self.eeg_panel = SignalPanel(
            eeg.data, eeg.names, eeg.fs, self.clock,
            colors=config.CHANNEL_COLORS,
            t_offset=0.0,
            unit_per_spacing=config.UV_PER_SPACING, remove_mean=config.REMOVE_WINDOW_MEAN,
            zero_baseline=False, show_time_axis=False, axis_zero=self.t0,
            ylabel="EEG (μV)", shade=bad_spans)

        self.ica_panel = None
        if ica is not None:
            self.ica_panel = self._create_ica_panel(ica)
            self._ica_sources_names = [n.strip() for n in ica.names]
            self._set_blink_peaks()

        inv_df = load_involvement_table(config.involvement_path(block))
        self.inv_model = InvolvementModel(inv_df, self.t0, parent=self)
        print(f"[involvement] {len(self.inv_model.segs)} segments")
        self.inv_panel = InvolvementPanel(self.inv_model, self.clock,
                                          axis_zero=self.t0, block=block)
        if self.video_panel is not None:
            self.video_panel.inv_color_at = self._inv_color_at
            self.inv_model.changed.connect(self.video_panel.update)

        extra = None
        if ica is not None:
            ica_off, _, _ = self._ica_display(ica)
            extra = {f"{block}_ica": (ica.data, [n.strip() for n in ica.names], ica_off)}
        self.tfr_panel = TFRPanel(
            eeg.data, eeg.names, eeg.fs, self.clock,
            axis_zero=self.t0, cache_tag=block,
            channel=config.DEFAULT_TFR_CHANNEL,
            video_t0=self.v0 if self.video_panel is not None else None,
            video_slope=self.video_slope,
            extra=extra)

        for p in (self.kinematics_panel, self.eeg_panel, self.tfr_panel):
            p.setMinimumSize(100, 50)
        self.inv_panel.setMinimumSize(100, 28)

        self._updating = False
        self.user_bad = {"eeg": [], "kinematics": []}
        NF = QtCore.Qt.FocusPolicy.NoFocus     # Keep arrow keys and space handled by the main window

        self.btn = QtWidgets.QPushButton("▶ Play")
        self.btn.setFocusPolicy(NF)
        self.btn.setFixedWidth(80)

        self.slider = JumpSlider(QtCore.Qt.Orientation.Horizontal)
        self.slider.setRange(0, int(eeg.duration * 10))
        self.slider.setFocusPolicy(NF)

        self.time_label = QtWidgets.QLabel()
        self.time_label.setMinimumWidth(340)

        self.rate_box = QtWidgets.QComboBox()
        self.rate_box.setFocusPolicy(NF)
        for s in config.PLAYBACK_RATES:
            self.rate_box.addItem(f"{s:g}x", s)
        self.rate_box.setCurrentIndex(config.PLAYBACK_RATES.index(1))

        self.mean_chk = QtWidgets.QCheckBox("Subtract window mean (EEG)")
        self.mean_chk.setChecked(config.REMOVE_WINDOW_MEAN)
        self.mean_chk.setFocusPolicy(NF)

        self.info = QtWidgets.QLabel()
        self.hint = QtWidgets.QLabel("H: shortcuts & help")

        self.overview = OverviewBar(self.inv_model, self.clock, height=4)
        slider_col = QtWidgets.QVBoxLayout()
        slider_col.setSpacing(1)
        slider_col.setContentsMargins(0, 0, 0, 0)
        slider_col.addWidget(self.overview)
        slider_col.addWidget(self.slider)

        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.btn)
        row.addLayout(slider_col, 1)
        for w in (self.time_label, self.rate_box, self.mean_chk):
            row.addWidget(w)
        row2 = QtWidgets.QHBoxLayout()
        row2.addWidget(self.hint, 1)
        row2.addWidget(self.info)

        self.right_w = SelectionHost()
        right = QtWidgets.QVBoxLayout(self.right_w)
        self._right_layout = right
        right.setContentsMargins(0, 0, 0, 0)
        right.addWidget(self.kinematics_panel, config.STRETCH_KINEMATICS)
        right.addWidget(self.eeg_panel, config.STRETCH_EEG)
        if self.ica_panel is not None:
            right.addWidget(self.ica_panel, config.STRETCH_ICA)
        right.addWidget(self.inv_panel, config.STRETCH_INV)
        right.addWidget(self.tfr_panel, config.STRETCH_TFR)

        top = QtWidgets.QHBoxLayout()
        if self.video_panel is not None:
            top.addWidget(self.video_panel, video_w)
            top.addWidget(self.right_w, W - video_w)
        else:
            top.addWidget(self.right_w, 1)

        # Rubber-band selection
        self.overlay = SelectionOverlay(self.right_w, self.eeg_panel, self.t0)
        sel_panels = [self.kinematics_panel, self.eeg_panel,
                      self.inv_panel, self.tfr_panel]
        if self.ica_panel is not None:
            sel_panels.append(self.ica_panel)
        self.selector = SelectionController(
            tuple(sel_panels),
            self.eeg_panel, self.overlay, self.clock, self.t0, eeg.duration, parent=self)
        self.selector.selectionMade.connect(self._on_selection)
        self.clock.timeChanged.connect(
            lambda _: self.overlay.set_selection(None) if self.overlay.sel is not None else None)
        self.clock.playingChanged.connect(
            lambda _: self.overlay.set_selection(None) if self.overlay.sel is not None else None)
        self.inv_model.dirtyChanged.connect(self._update_title)
        self._block = block

        self.menu_bar = QtWidgets.QMenuBar()
        self.menu_bar.setFocusPolicy(NF)
        menu_select = self.menu_bar.addMenu("选择")
        self.sample_start_act = menu_select.addAction("选择 sample start")
        self.sample_start_act.triggered.connect(self._pick_sample_start)
        menu_process = self.menu_bar.addMenu("处理")
        self.ica_act = menu_process.addAction("独立成分分析")
        self.ica_act.triggered.connect(self._run_ica)
        self.blink_act = menu_process.addAction("选择眨眼成分")
        self.blink_act.triggered.connect(self._pick_blink_component)

        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(self.menu_bar)
        lay.addLayout(top, 1)
        lay.addLayout(row)
        lay.addLayout(row2)

        self.btn.clicked.connect(self.clock.toggle)
        self.slider.valueChanged.connect(self._on_slider)
        self.rate_box.currentIndexChanged.connect(
            lambda: self.clock.set_rate(self.rate_box.currentData()))
        self.mean_chk.toggled.connect(self.eeg_panel.set_remove_mean)
        self.clock.timeChanged.connect(self._on_time)
        self.clock.playingChanged.connect(
            lambda p: self.btn.setText("⏸ Pause" if p else "▶ Play"))
        self.eeg_panel.gainChanged.connect(self._refresh_info)
        self.kinematics_panel.gainChanged.connect(self._refresh_info)
        self._kinematics_lin = kinematics
        self._kinematics_alt = None
        self._kinematics_alt_on = False
        self._show_peaks()
        self.kinematics_panel.axisLabelDoubleClicked.connect(self._toggle_kinematics)
        self.eeg_panel.channelDoubleClicked.connect(self.tfr_panel.set_channel)
        self.kinematics_panel.rightClicked.connect(lambda gp: self._bad_menu("kinematics", gp))
        self.eeg_panel.rightClicked.connect(lambda gp: self._bad_menu("eeg", gp))
        self._wire_ica_panel()
        self._on_time(0.0)
        self._refresh_info()
        self.setMinimumSize(640, 480)

    def _signal_panels(self):
        ps = [self.kinematics_panel, self.eeg_panel]
        if self.ica_panel is not None:
            ps.append(self.ica_panel)
        return ps

    def _pick_sample_start(self):
        t = float(self.clock.time)
        t = min(max(t, 0.0), self.clock.duration)
        r = QtWidgets.QMessageBox.question(
            self, 'Set sample start',
            f"是否把 EEG 时间 {t:.2f} s 作为 sample_start？\n"
            f"（相对当前 sample_start 偏移 {t - self.t0:+.2f} s）",
            QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.No,
            QtWidgets.QMessageBox.StandardButton.Yes)
        if r != QtWidgets.QMessageBox.StandardButton.Yes:
            self.setFocus()
            return
        try:
            self._write_sample_start(t)
        except Exception as ex:
            QtWidgets.QMessageBox.critical(self, "写入失败", str(ex))
            self.setFocus()
            return
        self._apply_sample_start(t)

    def _write_sample_start(self, t):
        """Persist the picked sample_start (EEG time, seconds) into data_info.csv."""
        p = get_path("config") / "data_info.csv"
        df = pd.read_csv(p, index_col=0, dtype={"monkey_id": str, "start_time": str})
        if self._block not in df.index:
            raise KeyError(f"block {self._block} not found in data_info.csv")
        df.loc[self._block, "sample_start"] = round(float(t), 6)
        df.to_csv(p, encoding="utf-8-sig")

    def _apply_sample_start(self, t):
        """Re-zero the whole browser to the new sample_start `t` (EEG time in seconds)."""
        self.t0 = float(t)
        self.t0_src = "manual pick"

        # Signal panels: data and overlays stay at their fixed EEG-absolute positions.
        for p in self._signal_panels():
            p.set_axis_zero(self.t0)

        # Involvement panel and model
        self.inv_panel.axis_zero = self.t0
        self.inv_panel._rebuild()
        self.inv_panel.update_view(self.clock.time)
        self.inv_model.t0 = self.t0

        # TFR panel
        self.tfr_panel.axis_zero = self.t0
        self.tfr_panel.time_axis.offset = (
            self.t0 - self.tfr_panel.video_t0) if self.tfr_panel.video_mode else None
        self.tfr_panel.update_view(self.clock.time)

        # Selection overlay / controller
        self.overlay.set_selection(None)
        self.overlay.axis_zero = self.t0
        self.selector.axis_zero = self.t0

        # Video: in fallback mode the video time zero follows sample_start
        if self.v0_src == "sample_start fallback":
            self.v0 = self.t0 + config.VIDEO_OFFSET + self.video_intercept
            if self.video_panel is not None:
                self.video_panel.t_offset = self.v0
            if self.tfr_panel.video_t0 is not None:
                self.tfr_panel.video_t0 = self.v0
                self.tfr_panel.time_axis.offset = (
                    self.t0 - self.v0) if self.tfr_panel.video_mode else None

        # Blink peaks: shown on the ICA panel blink component
        if self._blink_uses_t0:
            self.blink_times = self._blink_rel + self.t0
            self._set_blink_peaks()

        self._refresh_info()
        self._on_time(self.clock.time)
        self.setFocus()

    ICA_SEGMENT_MAP = {"低肌肉活动段": "muscle", "干净段": "clean",
                       "采样段": "sample", "全段": "full"}

    def _run_ica(self):
        if self._raw_path is None or not self._raw_path.exists():
            QtWidgets.QMessageBox.warning(self, "Raw BDF not found",
                                          str(self._raw_path))
            self.setFocus()
            return

        first = not any(config.ica_dir(self._block).glob("*sources*.bdf"))
        d = QtWidgets.QDialog(self)
        d.setWindowTitle("独立成分分析")
        form = QtWidgets.QFormLayout()

        seed_edit = QtWidgets.QSpinBox()
        seed_edit.setRange(0, 1000000)
        seed_edit.setValue(config.ICA_DEFAULT_SEED)

        n_edit = QtWidgets.QSpinBox()
        n_edit.setRange(1, 200)
        n_edit.setValue(config.ICA_FIRST_N_COMPONENTS if first else config.ICA_DEFAULT_N_COMPONENTS)

        seg_box = QtWidgets.QComboBox()
        seg_box.addItems(config.ICA_SEGMENT_LABELS)
        seg_box.setCurrentText(config.ICA_FIRST_SEGMENT if first else config.ICA_DEFAULT_SEGMENT)

        form.addRow("种子数", seed_edit)
        form.addRow("成分数", n_edit)
        form.addRow("段落", seg_box)

        btns = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok |
            QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(d.accept)
        btns.rejected.connect(d.reject)
        lay = QtWidgets.QVBoxLayout(d)
        lay.addLayout(form)
        lay.addWidget(btns)

        if d.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            self.setFocus()
            return

        self._ica_progress = QtWidgets.QProgressDialog(
            "正在拟合 ICA…", "", 0, 0, self)
        self._ica_progress.setCancelButton(None)
        self._ica_progress.setWindowTitle("处理")
        self._ica_progress.setWindowModality(QtCore.Qt.WindowModality.WindowModal)
        self._ica_progress.show()

        self._ica_thread = QtCore.QThread(self)
        self._ica_worker = IcaWorker(str(self._raw_path), self._block,
                                     n_edit.value(), seed_edit.value(),
                                     self.ICA_SEGMENT_MAP[seg_box.currentText()],
                                     self.t0)
        self._ica_worker.moveToThread(self._ica_thread)
        self._ica_thread.started.connect(self._ica_worker.run)
        self._ica_worker.progress.connect(self._ica_progress.setLabelText)
        self._ica_worker.done.connect(self._on_ica_ready)
        self._ica_worker.failed.connect(self._on_ica_failed)
        self._ica_worker.done.connect(self._ica_thread.quit)
        self._ica_worker.failed.connect(self._ica_thread.quit)
        self._ica_thread.finished.connect(self._ica_worker.deleteLater)
        self._ica_thread.finished.connect(self._ica_thread.deleteLater)
        self._ica_thread.start()

    def _pick_blink_component(self):
        names = list(self._ica_sources_names)
        if not names:
            QtWidgets.QMessageBox.information(
                self, "ICA 未就绪", "请先运行「处理 → 独立成分分析」。")
            self.setFocus()
            return
        name, ok = QtWidgets.QInputDialog.getItem(
            self, "选择眨眼成分", "请选择眨眼成分：", names, 0, False)
        if not ok:
            self.setFocus()
            return
        self._start_blink_detect(name)

    def _start_blink_detect(self, blink_ic):
        sources_path = config.ica_sources_path(self._block)
        if not sources_path.exists():
            QtWidgets.QMessageBox.warning(
                self, "ICA sources 未找到",
                f"未找到 ICA sources 文件：\n{sources_path}")
            self.setFocus()
            return
        self._blink_ic_name = blink_ic
        self._blink_progress = QtWidgets.QProgressDialog(
            "正在检测眨眼时刻…", "", 0, 0, self)
        self._blink_progress.setCancelButton(None)
        self._blink_progress.setWindowTitle("处理")
        self._blink_progress.setWindowModality(QtCore.Qt.WindowModality.WindowModal)
        self._blink_progress.show()

        self._blink_thread = QtCore.QThread(self)
        self._blink_worker = BlinkDetectWorker(
            sources_path, blink_ic, self.t0)
        self._blink_worker.moveToThread(self._blink_thread)
        self._blink_thread.started.connect(self._blink_worker.run)
        self._blink_worker.done.connect(self._on_blink_detect_ready)
        self._blink_worker.failed.connect(self._on_blink_detect_failed)
        self._blink_worker.done.connect(self._blink_thread.quit)
        self._blink_worker.failed.connect(self._blink_thread.quit)
        self._blink_thread.finished.connect(self._blink_worker.deleteLater)
        self._blink_thread.finished.connect(self._blink_thread.deleteLater)
        self._blink_thread.start()

    def _on_ica_ready(self, ica, raw):
        self._ica_progress.close()
        self._ica = ica
        self._ica_raw = raw

        sources_path = config.ica_sources_path(self._block)
        if sources_path.exists():
            try:
                ica_data = load_with_dialog(sources_path, ch_prefix=config.ICA_PREFIX)
                self._set_ica_panel_data(ica_data)
            except Exception as ex:
                print(f"[ICA] failed to load sources into the panel: {ex}")

        out_dir = config.ica_dir(self._block)
        QtGui.QDesktopServices.openUrl(
            QtCore.QUrl.fromLocalFile(str(out_dir)))
        QtWidgets.QMessageBox.information(
            self, "ICA 完成",
            f"ICA 拟合完成（{ica.n_components} 个成分），结果已保存到：\n{out_dir}\n\n"
            "请目视检查成分图，然后运行「处理 → 选择眨眼成分」。")
        self.setFocus()

    def _on_ica_failed(self, msg):
        self._ica_progress.close()
        QtWidgets.QMessageBox.critical(self, "ICA 失败", msg)
        self.setFocus()

    def _on_blink_detect_ready(self, times):
        self._blink_progress.close()
        times = np.asarray(times, dtype=float)
        self._blink_rel = times
        self._blink_uses_t0 = True
        self.blink_times = times + self.t0
        self._set_blink_peaks()
        p = config.ica_blink_path(self._block)
        p.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"sample_time": np.round(times, 6)}).to_csv(
            p, index=False, encoding="utf-8-sig")
        config.ica_blink_ic_path(self._block).write_text(self._blink_ic_name, encoding="utf-8")
        QtWidgets.QMessageBox.information(
            self, "眨眼检测完成",
            f"成分 {self._blink_ic_name} 检测到 {len(times)} 个眨眼时刻，已写入：\n{p}")
        self.setFocus()

    def _on_blink_detect_failed(self, msg):
        self._blink_progress.close()
        QtWidgets.QMessageBox.critical(self, "眨眼检测失败", msg)
        self.setFocus()

    def _ica_display(self, ica_data):
        if ica_data.sample_start is not None:
            ica_off = self.t0 - ica_data.sample_start
        else:
            print("[ICA] no sample_start annotation; treating t_offset=0")
            ica_off = 0.0
        print(f"[ICA] {ica_data.data.shape[0]} components, {ica_data.duration:.2f} s, "
              f"sample_start = {ica_data.sample_start}, t_offset = {ica_off:.3f}")

        ica_colors, ica_labels = {}, {}
        fp = config.ica_fif_in_dir_path(self._block)
        if not fp.exists():
            fp = config.ica_fif_path(self._block)
        if fp.exists():
            try:
                ica_colors, ica_labels = compute_ica_colors(
                    fp, ica_data.names, config.CHANNEL_COLORS)
            except Exception as ex:
                print(f"[ICA] failed to read weights; leaving uncolored: {ex}")
        else:
            print(f"[ICA] not found: {fp}; leaving uncolored")

        disp_names = [ica_labels.get(n.strip(), n) for n in ica_data.names]
        self._ica_name_map = {d: n.strip() for d, n in zip(disp_names, ica_data.names)}
        colors = {ica_labels[k]: v for k, v in ica_colors.items()}
        return ica_off, disp_names, colors

    def _create_ica_panel(self, ica_data):
        ica_off, disp_names, colors = self._ica_display(ica_data)
        panel = SignalPanel(
            ica_data.data, disp_names, ica_data.fs, self.clock,
            colors=colors, t_offset=ica_off,
            unit_per_spacing=config.ICA_UV_PER_SPACING,
            remove_mean=config.REMOVE_WINDOW_MEAN,
            zero_baseline=False, show_time_axis=False, axis_zero=self.t0,
            ylabel="ICA", shade=self._bad_spans)
        panel.setMinimumSize(100, 50)
        return panel

    def _update_ica_panel_data(self, ica_data):
        ica_off, disp_names, colors = self._ica_display(ica_data)
        self.ica_panel.set_data(
            ica_data.data, disp_names, ica_data.fs, ica_off,
            colors=colors, unit_per_spacing=config.ICA_UV_PER_SPACING,
            ylabel="ICA")

    def _set_ica_panel_data(self, ica_data):
        self._ica_sources_names = [n.strip() for n in ica_data.names]
        ica_off, disp_names, _ = self._ica_display(ica_data)
        for i, n in enumerate(disp_names):
            self.tfr_panel.sources[n.strip()] = (ica_data.data, i, f"{self._block}_ica", ica_off)
        if self.ica_panel is None:
            self.ica_panel = self._create_ica_panel(ica_data)
            self._right_layout.insertWidget(2, self.ica_panel, config.STRETCH_ICA)
            self._wire_ica_panel()
            self.selector.add_panel(self.ica_panel)
        else:
            self._update_ica_panel_data(ica_data)
        self._set_blink_peaks()

    def _set_blink_peaks(self):
        if self.ica_panel is None:
            return
        name = self._blink_ic_name
        if not name:
            p = config.ica_blink_ic_path(self._block)
            if p.exists():
                name = p.read_text(encoding="utf-8").strip() or None
        if not name or self.blink_times is None or len(self.blink_times) == 0:
            self.ica_panel.set_peaks([], [])
            return
        self.ica_panel.set_peaks(self.blink_times, [name] * len(self.blink_times),
                                 colors={name: config.BLINK_COLOR})

    def _wire_ica_panel(self):
        p = self.ica_panel
        if p is None:
            return
        self.mean_chk.toggled.connect(p.set_remove_mean)
        p.rightClicked.connect(lambda gp: self._bad_menu("eeg", gp))
        p.channelDoubleClicked.connect(self._ica_tfr)
        p.channelAltClicked.connect(self._show_ic)
        p.axisLabelClicked.connect(self._show_topomap)

    def _toggle_kinematics(self):
        if self._kinematics_alt is None:
            p = config.kinematics_alt_path(self._block)
            if not p.exists():
                QtWidgets.QMessageBox.warning(self, "File not found", str(p))
                self.setFocus()
                return
            self._kinematics_alt = load_kinematics_csv(p)
        self._kinematics_alt_on = not self._kinematics_alt_on
        if self._kinematics_alt_on:
            m, upp, lab = self._kinematics_alt, config.KINEMATICS_ALT_PER_SPACING, config.KINEMATICS_ALT_LABEL
        else:
            m, upp, lab = self._kinematics_lin, config.KINEMATICS_PER_SPACING, "Global velocity (cm/s)"
        self.kinematics_panel.set_data(
            m.data, m.names, m.fs, self._data_t0 + m.t_start,
            colors=config.JOINT_COLORS,
            unit_per_spacing=upp, ylabel=lab)
        self._show_peaks()
        self.setFocus()

    def _show_peaks(self):
        frame = "local" if self._kinematics_alt_on else "global"
        times, joints = load_peak_times(config.peak_path(self._block, frame))
        n = self.kinematics_panel.set_peaks(times + self._data_t0, joints,
                                            colors=config.JOINT_COLORS)
        print(f"[peak] {frame}: matched {n}/{len(times)}")

    def _inv_color_at(self, t):
        for s, e, l, _ in self.inv_model.segs:
            if s <= t < e:
                return self.inv_panel.color_of(l)
        return None

    def _ica_tfr(self, disp_name):
        self.tfr_panel.set_channel(self._ica_name_map.get(disp_name, disp_name))

    def _show_image(self, path, title):
        if not path.exists():
            QtWidgets.QMessageBox.warning(self, "Image not found", str(path))
            return
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(path)))

    def _show_ic(self, disp_name):
        i = list(self._ica_name_map).index(disp_name)
        self._show_image(config.ica_img_dir(self._block) / f"IC{i:03d}.png", disp_name)

    def _show_topomap(self):
        self._show_image(config.ica_img_dir(self._block) / config.ICA_TOPOMAP_NAME, "ICA topomap")

    def _goto(self):
        t = self.clock.time
        dlg = GotoDialog(t - self.t0, (t - self.v0) / self.video_slope, self)
        if dlg.exec() == QtWidgets.QDialog.DialogCode.Accepted:
            if dlg.kind == "sample":
                self.clock.seek(self.t0 + dlg.value)
            else:
                self.clock.seek(self.v0 + self.video_slope * dlg.value)
        self.setFocus()

    def _update_title(self, dirty=None):
        d = self.inv_model.dirty if dirty is None else dirty
        self.setWindowTitle(
            f"EEG Browser - block {self._block}" + (" *" if d else ""))

    def _on_selection(self, a, b, gp):
        # Defer the menu to the event loop to avoid blocking inside eventFilter
        QtCore.QTimer.singleShot(0, lambda: self._show_assign_menu(a, b, gp))

    def _show_assign_menu(self, a, b, gp):
        m = QtWidgets.QMenu(self)
        title = m.addAction(
            f"{a - self.t0:.2f} – {b - self.t0:.2f} s ({b - a:.2f} s) set as:")
        title.setEnabled(False)
        m.addSeparator()
        for name in config.INVOLVEMENT_ORDER:
            pm = QtGui.QPixmap(12, 12)
            pm.fill(QtGui.QColor(*self.inv_panel.color_of(name)))
            act = m.addAction(QtGui.QIcon(pm), name)
            act.triggered.connect(
                lambda _=False, n=name: self.inv_model.assign(a, b, n))
        pm = QtGui.QPixmap(12, 12)
        pm.fill(QtGui.QColor(255, 255, 255))
        act = m.addAction(QtGui.QIcon(pm), CLEAR_LABEL)
        act.triggered.connect(
            lambda _=False: self.inv_model.assign(a, b, CLEAR_LABEL))
        m.addSeparator()
        for text, kind in (("Mark EEG bad span", "eeg"), ("Mark kinematics bad span", "kinematics")):
            m.addAction(text).triggered.connect(
                lambda _=False, k=kind: self._mark_bad(k, a, b))
        m.addAction("Clear manual bad-span marks").triggered.connect(
            lambda _=False: [self._mark_bad(k, a, b, False) for k in self.user_bad])
        m.addSeparator()
        m.addAction("Cancel")
        m.exec(gp)
        self.overlay.set_selection(None)

    def _mark_bad(self, kind, a, b, add=True):
        out = []
        for s, e in self.user_bad[kind]:
            if e <= a or s >= b:
                out.append((s, e))
            else:
                if s < a:
                    out.append((s, a))
                if e > b:
                    out.append((b, e))
        if add:
            out.append((a, b))
        out.sort()
        self._set_bad(kind, out)

    def _set_bad(self, kind, spans):
        merged = []
        for s, e in sorted(spans):
            if merged and s <= merged[-1][1] + 1e-6:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e))
            else:
                merged.append((s, e))
        self.user_bad[kind] = merged
        panels = [self.kinematics_panel] if kind == "kinematics" else [self.eeg_panel, self.ica_panel]
        for p in panels:
            if p is not None:
                p.set_user_shade(merged)

    def _bad_menu(self, kind, gp):
        m = QtWidgets.QMenu(self)
        name = "EEG" if kind == "eeg" else "kinematics"
        if kind == "kinematics":
            m.addAction("Import kinematics bad spans (csv / xlsx) …").triggered.connect(
                self._import_kinematics_bad)
        m.addAction(f"Export {name} manual bad spans (csv) …").triggered.connect(
            lambda: self._export_bad(kind))
        m.exec(gp)
        self.setFocus()

    def _import_kinematics_bad(self):
        start_dir = str(config.involvement_path(self._block).parent)
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Import kinematics bad spans", start_dir, "Table (*.csv *.xlsx);;CSV (*.csv);;Excel (*.xlsx)")
        if not path:
            return
        try:
            spans = read_kinematics_bad_spans(path)
        except Exception as ex:
            QtWidgets.QMessageBox.critical(self, "Import failed", str(ex))
            return
        spans = [(max(a + self._data_t0, 0.0), min(b + self._data_t0, self.clock.duration))
                 for a, b in spans]
        spans = [(a, b) for a, b in spans if b > a]
        if not spans:
            QtWidgets.QMessageBox.warning(self, "Import failed", "No valid bad spans within the data time range")
            return
        n = len(spans)
        if self.user_bad["kinematics"]:
            Box = QtWidgets.QMessageBox
            box = Box(Box.Icon.Question, "Existing manual kinematics bad spans", "How should the imported spans be handled?", parent=self)
            b_merge = box.addButton("Merge", Box.ButtonRole.AcceptRole)
            b_replace = box.addButton("Replace", Box.ButtonRole.DestructiveRole)
            box.addButton("Cancel", Box.ButtonRole.RejectRole)
            box.exec()
            if box.clickedButton() is b_merge:
                spans += self.user_bad["kinematics"]
            elif box.clickedButton() is not b_replace:
                return
        self._set_bad("kinematics", spans)
        QtWidgets.QMessageBox.information(self, "Import complete", f"Imported {n} bad spans:\n{path}")

    def _export_bad(self, kind):
        default = str(config.involvement_path(self._block).parent
                      / f"bad_{kind}_{self._block}_manual.csv")
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export bad spans", default, "CSV (*.csv)")
        if not path:
            return
        if not path.lower().endswith(".csv"):
            path += ".csv"
        rows = [{"Onset": round(s - self.t0, 6), "Duration": round(e - s, 6),
                 "Annotation": "bad_manual"} for s, e in self.user_bad[kind]]
        try:
            pd.DataFrame(rows, columns=["Onset", "Duration", "Annotation"]).to_csv(
                path, index=False, encoding="utf-8-sig")
        except Exception as ex:
            QtWidgets.QMessageBox.critical(self, "Export failed", str(ex))
            return
        QtWidgets.QMessageBox.information(self, "Export complete", f"Saved to:\n{path}")

    def place_normal(self):
        """Call before show(): set the "normal (non-maximized)" size and position centered in the available screen area."""
        screen = self.screen() or QtGui.QGuiApplication.primaryScreen()
        geo = screen.availableGeometry()
        W, H, _ = self._plan_geometry()
        self.resize(W, H)
        x = geo.left() + (geo.width() - W) // 2
        y = geo.top() + max((geo.height() - H) // 2 - 20, 0)   # leave room for the title bar
        self.move(x, y)

    def changeEvent(self, e):
        # When restoring from maximized/minimized to normal, re-fit using the real frame size
        if e.type() == QtCore.QEvent.Type.WindowStateChange:
            old = e.oldState()
            if (old & QtCore.Qt.WindowState.WindowMaximized or
                    old & QtCore.Qt.WindowState.WindowMinimized) \
                    and self.windowState() == QtCore.Qt.WindowState.WindowNoState:
                QtCore.QTimer.singleShot(0, self.fit_to_screen)
        super().changeEvent(e)

    def fit_to_screen(self):
        if self.isMaximized() or self.isFullScreen():
            return
        screen = self.screen() or QtGui.QGuiApplication.primaryScreen()
        geo = screen.availableGeometry()
        fg, g = self.frameGeometry(), self.geometry()
        frame_w, frame_h = fg.width() - g.width(), fg.height() - g.height()

        # Keep the total frame size within the available area, with a small margin
        w = min(fg.width(), geo.width())
        h = min(fg.height(), geo.height())
        self.resize(w - frame_w, h - frame_h)

        fg = self.frameGeometry()
        x = min(max(geo.center().x() - fg.width() // 2, geo.left()),
                geo.right() - fg.width() + 1)
        y = min(max(geo.center().y() - fg.height() // 2, geo.top()),
                geo.bottom() - fg.height() + 1)
        self.move(x, y)

    def _plan_geometry(self):
        """Return (W, H, video_w): W/H are the target client sizes (already minus the window frame);
        video_w is the video column width in pixels (also used as the stretch factor)."""
        screen = self.screen() or QtGui.QGuiApplication.primaryScreen()
        geo = screen.availableGeometry()

        # Window frame (title bar + borders) thickness; frameGeometry is unreliable before show(),
        # so use a conservative estimate
        frame_w, frame_h = 16, 48
        fg, g = self.frameGeometry(), self.geometry()
        if fg.height() > g.height():                 # use the real values once available
            frame_w, frame_h = fg.width() - g.width(), fg.height() - g.height()

        W = int(geo.width() * config.WINDOW_SCREEN_FRAC[0]) - frame_w
        H = int(geo.height() * config.WINDOW_SCREEN_FRAC[1]) - frame_h
        W, H = max(W, 640), max(H, 480)

        video_w = 0
        if self.video_panel is not None:
            avail_h = H - 110                            # subtract the bottom control bar
            ideal = self.video_panel.aspect * avail_h
            video_w = int(min(max(ideal, config.VIDEO_MIN_FRAC * W),
                              config.VIDEO_MAX_FRAC * W))
        return W, H, video_w

    def _on_slider(self, v):
        if not self._updating:
            self.clock.seek(v / 10.0)

    def _on_time(self, t):
        self._updating = True
        self.slider.setValue(int(t * 10))
        self._updating = False
        self.time_label.setText(
            f"Time {t - self.t0:8.2f} s   |   EEG {t:8.2f} / {self.clock.duration:.2f} s")

    def _refresh_info(self, *_):
        txt = (f"Scale  EEG {self.eeg_panel.unit_per_spacing:.0f} µV/row   "
               f"kinematics {self.kinematics_panel.unit_per_spacing:.3g} cm·s^(-1)/row   "
               f"motion t0 {self.t0:.3f} s ({self.t0_src})")
        self.info.setText(txt)

    def _jump_segment(self, direction):
        """Jump to the start of the next (direction>0) or previous (direction<0) segment."""
        starts = sorted(s[0] for s in self.inv_model.segs)
        t, eps = self.clock.time, 1e-3
        if direction > 0:
            cand = [s for s in starts if s > t + eps]
            target = cand[0] if cand else None
        else:
            cand = [s for s in starts if s < t - eps]
            target = cand[-1] if cand else None
        if target is not None:
            self.clock.seek(target)

    def _change_play_rate(self, delta):
        i = self.rate_box.currentIndex() + delta
        i = min(max(i, 0), self.rate_box.count() - 1)
        self.rate_box.setCurrentIndex(i)      # triggers clock.set_rate

    def keyPressEvent(self, e):
        K = QtCore.Qt.Key
        M = QtCore.Qt.KeyboardModifier
        shift = (e.modifiers() & M.ShiftModifier) == M.ShiftModifier
        ctrl = (e.modifiers() & M.ControlModifier) == M.ControlModifier
        k = e.key()
        if k == K.Key_Space:
            self.clock.toggle()
        elif ctrl and k == K.Key_Z:
            self.inv_model.undo()
        elif k in (K.Key_Left, K.Key_Right):
            sign = -1 if k == K.Key_Left else 1
            if ctrl:
                self.clock.step(sign / self.frame_fps)      # ±1 frame
            elif shift:
                self._jump_segment(sign)                    # previous / next segment start
            else:
                self.clock.step(sign * 1.0)                 # ±1 s
        elif k == K.Key_PageUp:
            self.clock.step(-10.0)
        elif k == K.Key_PageDown:
            self.clock.step(10.0)
        elif k in (K.Key_Plus, K.Key_Minus):
            more = (k == K.Key_Plus)                        # + zoom in, - zoom out
            self.kinematics_panel.change_gain(more)
            self.eeg_panel.change_gain(more)
            if self.ica_panel is not None:
                self.ica_panel.change_gain(more)
        elif k == K.Key_Asterisk:
            self._change_play_rate(+1)
        elif k == K.Key_Slash:
            self._change_play_rate(-1)
        elif k == K.Key_Home:
            self.clock.seek(0)
        elif k == K.Key_End:
            self.clock.seek(self.clock.duration)
        elif k == K.Key_G:
            self._goto()
        elif k == K.Key_H:
            HelpDialog(self).exec()
            self.setFocus()
        elif k in (K.Key_Plus, K.Key_Equal, K.Key_Minus):
            more = (k in (K.Key_Plus, K.Key_Equal))
        else:
            super().keyPressEvent(e)

    def closeEvent(self, e):
        if self.inv_model.dirty:
            r = QtWidgets.QMessageBox.question(
                self, "Unsaved changes", "Involvement has unsaved changes. Exit anyway?")
            if r != QtWidgets.QMessageBox.StandardButton.Yes:
                e.ignore()
                return
        self._shutdown_workers()
        if self.video_panel is not None:
            self.video_panel.release()
        super().closeEvent(e)

    def _shutdown_workers(self):
        for attr in ("_ica_thread", "_blink_thread"):
            thread = getattr(self, attr, None)
            if thread is None:
                continue
            try:
                if thread.isRunning():
                    thread.quit()
                    thread.wait(3000)
            except RuntimeError:
                pass
            setattr(self, attr, None)


def load_with_dialog(path, **kw):
    dlg = QtWidgets.QProgressDialog("Loading…", "Cancel", 0, 100)
    dlg.setCancelButton(None)
    dlg.setWindowModality(QtCore.Qt.WindowModality.WindowModal)
    dlg.setMinimumDuration(0)
    dlg.setValue(0)

    def cb(frac, msg):
        dlg.setLabelText(msg)
        dlg.setValue(int(frac * 100))
        QtWidgets.QApplication.processEvents()

    eeg = load_eeg(path, progress=cb, **kw)
    dlg.close()
    return eeg


def main():
    pg.setConfigOptions(antialias=True, background="w", foreground="k",
                        useOpenGL=config.USE_OPENGL)
    app = pg.mkQApp("EEG Browser")

    block = sys.argv[1] if len(sys.argv) > 1 else None
    if block is None:
        block, ok = QtWidgets.QInputDialog.getItem(
            None, "Select block", "Block:", config.BLOCKS, 0, False)
        if not ok:
            return

    raw_path = config.raw_eeg_path(block)
    eeg_path = config.eeg_path(block)
    if eeg_path.exists():
        eeg = load_with_dialog(eeg_path)
    else:
        print(f"[EEG] preprocessed file not found: {eeg_path}; falling back to raw BDF")
        print(f"[EEG] raw BDF: {raw_path}")
        eeg = load_with_dialog(raw_path, highpass=config.RAW_HIGHPASS)
    eeg = apply_channel_order(eeg, config.CHANNEL_ORDER_PATH)

    kinematics_path = config.kinematics_path(block)
    if kinematics_path.exists():
        kinematics = load_kinematics_csv(kinematics_path)
    else:
        print(f"[kinematics] not found: {kinematics_path}; leaving the panel empty")
        kinematics = KinematicsData(np.empty((0, 0), dtype=np.float32), [], config.FPS, 0.0)
    ica = None
    ica_p = config.ica_sources_path(block)
    if ica_p.exists():
        ica = load_with_dialog(ica_p, ch_prefix=config.ICA_PREFIX)
    else:
        print(f"[ICA] not found: {ica_p}")

    # Diagnostics (console)
    print(
        f"[EEG] {eeg.data.shape[0]} channels, {eeg.duration:.2f} s, sample_start = {eeg.sample_start}")
    print(f"[EEG] annotations (first 10): {(eeg.annotations or [])[:10]}")
    print(f"[kinematics] {kinematics.data.shape[0]} joints, {kinematics.fs:g} Hz, {kinematics.duration:.2f} s, "
          f"start {kinematics.t_start:g} s")

    win = MainWindow(eeg, kinematics, block, ica=ica, raw_path=raw_path)
    win.place_normal()                       # set the "restored" size and position first
    if config.START_MAXIMIZED:
        win.showMaximized()
    else:
        win.show()
        QtCore.QTimer.singleShot(0, win.fit_to_screen)
    win.setFocus()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()