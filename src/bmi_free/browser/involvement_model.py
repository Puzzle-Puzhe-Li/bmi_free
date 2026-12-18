"""Editable Involvement segment model. Internal times are uniformly in EEG time (seconds)."""
import numpy as np
import pandas as pd
from pyqtgraph.Qt import QtCore

MERGE_EPS = 1e-6   # two segments are treated as contiguous if their ends differ by at most this value (seconds)
REQUIRED_COLS = {"Onset", "Duration", "Annotation", "Involvement"}
CLEAR_LABEL = "Clear"


class InvolvementModel(QtCore.QObject):
    changed = QtCore.Signal()          # segment change -> repaint the panel
    dirtyChanged = QtCore.Signal(bool)  # unsaved-edit state

    def __init__(self, df, t0, parent=None):
        """df: the raw involvement table (may be None); t0: position of sample_start on the EEG time axis."""
        super().__init__(parent)
        self.t0 = float(t0)
        self.ss_onset = 0.0
        self.columns = ["Onset", "Duration", "Annotation", "Involvement"]
        self.others = pd.DataFrame(columns=self.columns)   # non-segment rows such as sample_start, kept verbatim
        self.segs = []                  # [(s, e, label, meta_dict)]
        self._undo = []
        self.dirty = False

        if df is None:
            return
        try:
            self._apply(self._parse(df))
        except ValueError as ex:
            print(f"[involvement] {ex}")

    # ---- parse / snapshot ----
    def _parse(self, df):
        """Parse the table into (columns, others, segs, ss_onset); raises ValueError on a malformed table without mutating state."""
        df = df.copy()
        df.columns = [str(c).strip() for c in df.columns]
        if not REQUIRED_COLS.issubset(df.columns):
            raise ValueError(f"Missing columns {REQUIRED_COLS - set(df.columns)}, present columns: {list(df.columns)}")
        columns = list(df.columns)

        ann = df["Annotation"].astype(str).str.strip().str.lower()
        is_ss = ann == "sample_start"
        ss_onset = float(pd.to_numeric(df.loc[is_ss, "Onset"], errors="coerce").iloc[0]) if is_ss.any() else 0.0
        if not np.isfinite(ss_onset):
            ss_onset = 0.0
        onset = pd.to_numeric(df["Onset"], errors="coerce")
        dur = pd.to_numeric(df["Duration"], errors="coerce")
        is_seg = ~is_ss & df["Involvement"].notna() & onset.notna() & dur.notna()

        others = df[~is_seg].copy()
        segs = []
        for idx in df.index[is_seg]:
            meta = df.loc[idx].drop(["Onset", "Duration", "Involvement"]).to_dict()
            s = self.t0 + float(onset[idx]) - ss_onset
            segs.append((s, s + float(dur[idx]), str(df.at[idx, "Involvement"]).strip(), meta))
        segs.sort(key=lambda x: x[0])
        return columns, others, segs, ss_onset

    def _apply(self, state):
        self.columns, self.others, self.segs, self.ss_onset = state

    def _snapshot(self):
        return (list(self.columns), self.others.copy(), list(self.segs), self.ss_onset)

    # ---- read ----
    def arrays(self):
        s = np.array([x[0] for x in self.segs], dtype=float)
        e = np.array([x[1] for x in self.segs], dtype=float)
        return s, e, [x[2] for x in self.segs]

    @property
    def can_undo(self):
        return bool(self._undo)

    # ---- edit ----
    def assign(self, t0, t1, label):
        """Set the interval [t0, t1] to label: overlapping old segments are trimmed/split and the new interval is overlaid;
        if the new interval is contiguous with an adjacent segment of the same label, they are merged into one."""
        if t1 - t0 <= 0:
            return

        pre, post = [], []                 # segments kept to the left / right of the new interval
        for s, e, l, meta in self.segs:
            if e <= t0:
                pre.append((s, e, l, meta))
            elif s >= t1:
                post.append((s, e, l, meta))
            else:                          # overlaps the new interval: trim / split
                if s < t0:
                    pre.append((s, t0, l, meta))
                if e > t1:
                    post.append((t1, e, l, meta))

        if label == CLEAR_LABEL:
            out = pre + post
        else:
            ns, ne = t0, t1
            merged_meta = None
            while pre and pre[-1][2] == label and abs(pre[-1][1] - ns) <= MERGE_EPS:
                s, e, l, meta = pre.pop()
                ns = min(ns, s)
                merged_meta = dict(meta)
            while post and post[0][2] == label and abs(post[0][0] - ne) <= MERGE_EPS:
                s, e, l, meta = post.pop(0)
                ne = max(ne, e)
                if merged_meta is None:
                    merged_meta = dict(meta)

            if merged_meta is None:
                merged_meta = {"Annotation": "manual_edit"}
            else:
                merged_meta["Annotation"] = "manual_edit"

            out = pre + [(ns, ne, label, merged_meta)] + post
            
        out.sort(key=lambda x: x[0])
        if out == self.segs:
            return

        self._undo.append(self._snapshot())
        self.segs = out
        self._set_dirty(True)
        self.changed.emit()

    def undo(self):
        if self._undo:
            self._apply(self._undo.pop())
            self._set_dirty(True)
            self.changed.emit()

    def _set_dirty(self, v):
        if self.dirty != v:
            self.dirty = v
            self.dirtyChanged.emit(v)

    # ---- import / export ----
    def import_df(self, df):
        """Replace all current segments with the imported table (undoable). Raises ValueError on a malformed table."""
        state = self._parse(df)
        self._undo.append(self._snapshot())
        self._apply(state)
        self._set_dirty(False)             # just read from disk, so it matches the file
        self.changed.emit()
        return len(self.segs)

    def to_dataframe(self):
        rows = []
        for s, e, l, meta in self.segs:
            r = dict(meta)
            r["Onset"] = round(s - self.t0 + self.ss_onset, 6)
            r["Duration"] = round(e - s, 6)
            r["Involvement"] = l
            rows.append(r)
        seg_df = pd.DataFrame(rows, columns=self.columns)
        parts = [d for d in (self.others, seg_df) if len(d)]
        df = pd.concat(parts, ignore_index=True) if parts else seg_df
        df["_o"] = pd.to_numeric(df["Onset"], errors="coerce")
        df = df.sort_values("_o", kind="stable", na_position="last").drop(columns="_o")
        return df[self.columns]

    def export(self, path):
        # utf-8-sig: opens correctly in Excel; pandas can also read it back with encoding="utf-8-sig"
        self.to_dataframe().to_csv(path, index=False, encoding="utf-8-sig")
        self._set_dirty(False)