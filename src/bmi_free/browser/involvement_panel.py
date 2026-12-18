"""Involvement color-bar panel: redraws with the InvolvementModel; right-click to undo / export."""
from pathlib import Path

import numpy as np
import pandas as pd
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

from . import config
from .signal_panel import load_colors


class InvolvementPanel(QtWidgets.QWidget):
    def __init__(self, model, clock, axis_zero=0.0, block="", parent=None):
        super().__init__(parent)
        self.model = model
        self.clock = clock
        self.block = block
        self.axis_zero = float(axis_zero)
        self.half = config.WINDOW_SEC / 2.0
        self.bars = None

        raw = load_colors(config.INVOLVEMENT_CMAP_PATH)
        self.colors = {k.lower(): v for k, v in raw.items()}

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        legend = "&nbsp;&nbsp;".join(
            f"<span style='color:rgb{self.color_of(n)}'>■</span> {n}"
            for n in config.INVOLVEMENT_ORDER)
        self.legend = QtWidgets.QLabel(legend)
        self.legend.setStyleSheet("font-size: 9px;")
        self.legend.setContentsMargins(config.AXIS_WIDTH, 0, 0, 0)
        lay.addWidget(self.legend)

        self.plot = pg.PlotWidget()
        self.plot.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        lay.addWidget(self.plot, 1)

        pi = self.plot.getPlotItem()
        pi.setMouseEnabled(False, False)
        pi.setMenuEnabled(False)
        pi.hideButtons()
        pi.showGrid(x=True, y=False, alpha=0.25)
        pi.setYRange(0, 1, padding=0)
        left = pi.getAxis("left")
        left.setTicks([[]])
        left.setWidth(config.AXIS_WIDTH)
        left.setStyle(showValues=False)
        bottom = pi.getAxis("bottom")
        bottom.setStyle(showValues=False)
        bottom.setHeight(6)

        self.playhead = pg.InfiniteLine(pos=0, angle=90, movable=False,
                                        pen=pg.mkPen("r", width=1.5))
        pi.addItem(self.playhead)

        self._rebuild()
        model.changed.connect(self._rebuild)
        self.plot.viewport().installEventFilter(self)      # right-click menu
        clock.timeChanged.connect(self.update_view)
        self.update_view(clock.time)

    def color_of(self, name):
        return self.colors.get(name.lower(), config.INVOLVEMENT_DEFAULT_COLOR)

    def _rebuild(self):
        pi = self.plot.getPlotItem()
        if self.bars is not None:
            pi.removeItem(self.bars)
            self.bars = None
        s, e, labels = self.model.arrays()
        if len(s) == 0:
            return
        brushes = [pg.mkBrush(self.color_of(l)) for l in labels]
        self.bars = pg.BarGraphItem(x0=s - self.axis_zero, x1=e - self.axis_zero,
                                    y0=0, y1=1, brushes=brushes, pen=pg.mkPen(None))
        self.bars.setZValue(-1)                            # keep the playhead on top
        pi.addItem(self.bars)

    def update_view(self, t):
        tz = t - self.axis_zero
        self.plot.getPlotItem().setXRange(tz - self.half, tz + self.half, padding=0)
        self.playhead.setPos(tz)

    # ---- right-click menu ----
    def eventFilter(self, obj, ev):
        if (obj is self.plot.viewport()
                and ev.type() == QtCore.QEvent.Type.MouseButtonRelease
                and ev.button() == QtCore.Qt.MouseButton.RightButton):
            self._context_menu(ev.globalPosition().toPoint())
            return True
        return super().eventFilter(obj, ev)

    def _context_menu(self, gp):
        m = QtWidgets.QMenu(self)
        a_undo = m.addAction("Undo last edit (Ctrl+Z)")
        a_undo.setEnabled(self.model.can_undo)
        a_undo.triggered.connect(self.model.undo)
        m.addSeparator()
        a_imp = m.addAction("Import involvement table (csv) …")
        a_imp.triggered.connect(self.import_dialog)
        a_exp = m.addAction(f"Export involvement_{self.block}_edited.csv …")
        a_exp.triggered.connect(self.export_dialog)
        m.exec(gp)

    def import_dialog(self):
        if self.model.dirty:
            r = QtWidgets.QMessageBox.question(
                self, "Unsaved changes",
                "Current edits are not exported yet; importing will replace them (still undoable with Ctrl+Z). Continue?")
            if r != QtWidgets.QMessageBox.StandardButton.Yes:
                return
        start_dir = str(config.involvement_path(self.block).parent)
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Import involvement", start_dir, "Table (*.csv *.xlsx);;CSV (*.csv);;Excel (*.xlsx)")
        if not path:
            return
        try:
            if Path(path).suffix.lower() == ".xlsx":       # support previously exported xlsx
                df = pd.read_excel(path)
            else:
                df = pd.read_csv(path, encoding="utf-8-sig")
            n = self.model.import_df(df)
        except Exception as ex:
            QtWidgets.QMessageBox.critical(self, "Import failed", str(ex))
            return
        QtWidgets.QMessageBox.information(self, "Import complete", f"Imported {n} segments:\n{path}")

    def export_dialog(self):
        default = config.involvement_path(self.block).parent / f"involvement_{self.block}_edited.csv"
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export involvement", str(default), "CSV (*.csv)")
        if not path:
            return
        if not path.lower().endswith(".csv"):
            path += ".csv"
        try:
            self.model.export(path)
        except Exception as ex:
            QtWidgets.QMessageBox.critical(self, "Export failed", str(ex))
            return
        QtWidgets.QMessageBox.information(self, "Export complete", f"Saved to:\n{path}")