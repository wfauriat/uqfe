"""Shared Qt widgets used across Phases 2 and 3 tabs (no ``ufe`` or ``uqkit`` imports)."""

from __future__ import annotations

from typing import Any

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QPushButton,
    QSlider,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ufe_gui.canvas import PlotPanel
from ufe_gui.theme import plot_colors

__all__ = ["CornerPlot", "ParamTable", "ProgressStrip", "ResultTable", "SliderPanel"]

DIST_TYPES = ("Uniform", "Normal", "LogNormal", "TruncNormal")


class ProgressStrip(QWidget):
    """Start / Stop buttons, progress bar, and rich-text status label."""

    start_clicked = Signal()
    stop_clicked = Signal()

    def __init__(self, start_label: str = "Run  ▶", stop_label: str = "Stop  ■",
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.start_btn = QPushButton(start_label)
        self.start_btn.setStyleSheet("font-weight: bold;")
        self.stop_btn = QPushButton(stop_label)
        self.stop_btn.setEnabled(False)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setValue(0)
        self.progress.setFormat("%p%")
        self.status = QLabel("idle")
        self.status.setTextFormat(Qt.TextFormat.RichText)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.start_btn)
        lay.addWidget(self.stop_btn)
        lay.addWidget(self.progress, 1)
        lay.addWidget(self.status, 1)

        self.start_btn.clicked.connect(self.start_clicked.emit)
        self.stop_btn.clicked.connect(self.stop_clicked.emit)

    def set_running(self, running: bool, *, busy: bool = False) -> None:
        self.start_btn.setEnabled(not running)
        self.stop_btn.setEnabled(running)
        if running and busy:
            self.progress.setRange(0, 0)
        else:
            self.progress.setRange(0, 1000)

    def set_fraction(self, frac: float) -> None:
        if self.progress.maximum() == 0:
            self.progress.setRange(0, 1000)
        self.progress.setValue(int(np.clip(frac, 0.0, 1.0) * 1000))

    def set_status(self, badge: str, kind: str = "fg", detail: str = "") -> None:
        c = plot_colors()
        col = c.get(kind, c["fg"])
        self.status.setText(f"<b><span style='color:{col}'>{badge}</span></b> &nbsp; {detail}")


class ResultTable(QTableWidget):
    """Read-only table with optional traffic-light cell colouring (``ok`` / ``warn`` / ``bad``)."""

    def __init__(self, headers: list[str] | None = None, parent: QWidget | None = None) -> None:
        super().__init__(0, len(headers) if headers else 2, parent)
        if headers:
            self.setHorizontalHeaderLabels(headers)
        self.verticalHeader().setVisible(False)
        self.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.horizontalHeader().setStretchLastSection(True)
        self.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.setAlternatingRowColors(True)

    def set_rows(
        self,
        rows: list[tuple[str, ...]],
        headers: list[str] | None = None,
        colors: dict[tuple[int, int], str] | None = None,
    ) -> None:
        if headers is not None:
            self.setColumnCount(len(headers))
            self.setHorizontalHeaderLabels(headers)
        self.setRowCount(len(rows))
        palette = plot_colors()
        colors = colors or {}
        for i, row in enumerate(rows):
            for j, val in enumerate(row):
                item = QTableWidgetItem(str(val))
                if (i, j) in colors:
                    col_key = colors[(i, j)]
                    item.setForeground(QColor(palette.get(col_key, col_key)))
                self.setItem(i, j, item)


def _num_spin(val: float, lo: float = -1e6, hi: float = 1e6, decimals: int = 6) -> QDoubleSpinBox:
    w = QDoubleSpinBox()
    w.setRange(lo, hi)
    w.setDecimals(decimals)
    w.setStepType(QDoubleSpinBox.StepType.AdaptiveDecimalStepType)
    w.setValue(float(val))
    w.setKeyboardTracking(False)
    return w


class ParamTable(QWidget):
    """Editable parameter-space table (physical units).

    Each row is represented by a plain dict::

        {
            "name": str,
            "include": bool,
            "dist": "Uniform" | "Normal" | "LogNormal" | "TruncNormal",
            "p1": float,       # a (Uniform) or mu (Normal/LogNormal/TruncNormal)
            "p2": float,       # b (Uniform) or sigma (Normal/LogNormal/TruncNormal)
            "low": float,      # TruncNormal lower bound
            "high": float,     # TruncNormal upper bound
            "nominal": float,  # nominal / fixed value
            "unit": str,
        }
    """

    changed = Signal()

    _COLS = ("Active", "Param", "Distribution", "a / mu", "b / sigma", "low", "high", "Nominal / Fixed")

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._loading = False
        self._rows: list[dict[str, Any]] = []
        self.table = QTableWidget(0, len(self._COLS))
        self.table.setHorizontalHeaderLabels(list(self._COLS))
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.table)

    def set_specs(self, specs: list[dict[str, Any]]) -> None:
        self._loading = True
        try:
            self._rows = []
            self.table.setRowCount(len(specs))
            for i, sp in enumerate(specs):
                chk = QCheckBox()
                chk.setChecked(bool(sp.get("include", True)))
                name_item = QTableWidgetItem(sp["name"])
                name_item.setFlags(name_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                dist = QComboBox()
                dist.addItems(list(DIST_TYPES))
                dname = sp.get("dist", "Uniform")
                idx = dist.findText(dname)
                dist.setCurrentIndex(max(0, idx))
                p1 = _num_spin(sp.get("p1", 0.0))
                p2 = _num_spin(sp.get("p2", 1.0))
                lo = _num_spin(sp.get("low", sp.get("p1", 0.0)))
                hi = _num_spin(sp.get("high", sp.get("p2", 1.0)))
                nom = _num_spin(sp.get("nominal", 0.5 * (sp.get("p1", 0.0) + sp.get("p2", 1.0))))
                unit = sp.get("unit", "")

                self.table.setCellWidget(i, 0, chk)
                self.table.setItem(i, 1, name_item)
                self.table.setCellWidget(i, 2, dist)
                self.table.setCellWidget(i, 3, p1)
                self.table.setCellWidget(i, 4, p2)
                self.table.setCellWidget(i, 5, lo)
                self.table.setCellWidget(i, 6, hi)
                self.table.setCellWidget(i, 7, nom)

                row_rec = {
                    "name": sp["name"],
                    "unit": unit,
                    "chk": chk,
                    "dist": dist,
                    "p1": p1,
                    "p2": p2,
                    "low": lo,
                    "high": hi,
                    "nominal": nom,
                }
                self._rows.append(row_rec)
                self._update_row_enabled(row_rec)

                chk.toggled.connect(lambda _=False, r=row_rec: self._on_row_change(r))
                dist.currentIndexChanged.connect(lambda _=0, r=row_rec: self._on_row_change(r))
                for w in (p1, p2, lo, hi, nom):
                    w.valueChanged.connect(lambda _=0.0, r=row_rec: self._on_row_change(r))
        finally:
            self._loading = False
        self.changed.emit()

    def _update_row_enabled(self, r: dict[str, Any]) -> None:
        active = r["chk"].isChecked()
        trunc = r["dist"].currentText() == "TruncNormal"
        r["dist"].setEnabled(active)
        r["p1"].setEnabled(active)
        r["p2"].setEnabled(active)
        r["low"].setEnabled(active and trunc)
        r["high"].setEnabled(active and trunc)
        r["nominal"].setEnabled(True)

    def _on_row_change(self, r: dict[str, Any]) -> None:
        self._update_row_enabled(r)
        if not self._loading:
            self.changed.emit()

    def specs(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for r in self._rows:
            out.append({
                "name": r["name"],
                "unit": r["unit"],
                "include": r["chk"].isChecked(),
                "dist": r["dist"].currentText(),
                "p1": float(r["p1"].value()),
                "p2": float(r["p2"].value()),
                "low": float(r["low"].value()),
                "high": float(r["high"].value()),
                "nominal": float(r["nominal"].value()),
            })
        return out


class SliderPanel(QWidget):
    """Physical-unit parameter sliders with 20 Hz throttled ``values_changed`` signal."""

    values_changed = Signal(object)   # dict[str, float]

    _STEPS = 1000

    def __init__(self, parent: QWidget | None = None, interval_ms: int = 50) -> None:
        super().__init__(parent)
        self._lay = QVBoxLayout(self)
        self._lay.setContentsMargins(0, 0, 0, 0)
        self._items: list[dict[str, Any]] = []
        self._syncing = False
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(interval_ms)    # throttle (default 20 Hz)
        self._timer.timeout.connect(self._emit_now)

    def set_params(self, params: list[tuple[str, float, float, float, str]]) -> None:
        """Configure sliders from ``[(name, lo, hi, value, unit), ...]``."""
        while self._lay.count():
            child = self._lay.takeAt(0)
            if child.widget() is not None:
                child.widget().deleteLater()
        self._items = []
        self._syncing = True
        try:
            for name, lo, hi, val, unit in params:
                row = QWidget()
                rl = QHBoxLayout(row)
                rl.setContentsMargins(0, 2, 0, 2)
                lbl_txt = f"{name} ({unit})" if unit else name
                lbl = QLabel(lbl_txt)
                lbl.setMinimumWidth(90)
                sl = QSlider(Qt.Orientation.Horizontal)
                sl.setRange(0, self._STEPS)
                span = max(hi - lo, 1e-12)
                pos = int(round(np.clip((val - lo) / span, 0.0, 1.0) * self._STEPS))
                sl.setValue(pos)
                sp = _num_spin(val, lo=lo, hi=hi, decimals=6)
                sp.setMaximumWidth(110)
                rl.addWidget(lbl)
                rl.addWidget(sl, 1)
                rl.addWidget(sp)
                self._lay.addWidget(row)
                rec = {"name": name, "lo": float(lo), "hi": float(hi), "slider": sl, "spin": sp}
                self._items.append(rec)
                sl.valueChanged.connect(lambda v, r=rec: self._on_slider(r, v))
                sp.valueChanged.connect(lambda v, r=rec: self._on_spin(r, v))
        finally:
            self._syncing = False

    def _on_slider(self, r: dict[str, Any], pos: int) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            val = r["lo"] + (pos / self._STEPS) * (r["hi"] - r["lo"])
            r["spin"].setValue(val)
        finally:
            self._syncing = False
        self._schedule_emit()

    def _on_spin(self, r: dict[str, Any], val: float) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            span = max(r["hi"] - r["lo"], 1e-12)
            pos = int(round(np.clip((val - r["lo"]) / span, 0.0, 1.0) * self._STEPS))
            r["slider"].setValue(pos)
        finally:
            self._syncing = False
        self._schedule_emit()

    def _schedule_emit(self) -> None:
        if not self._timer.isActive():
            self._timer.start()

    def _emit_now(self) -> None:
        self.values_changed.emit(self.values())

    def values(self) -> dict[str, float]:
        return {r["name"]: float(r["spin"].value()) for r in self._items}

    def vector(self) -> np.ndarray:
        return np.array([float(r["spin"].value()) for r in self._items], dtype=float)

    def set_values(self, values) -> None:
        """Move every slider (order of ``set_params``) without emitting ``values_changed``."""
        self._syncing = True
        try:
            for r, v in zip(self._items, values, strict=True):
                r["spin"].setValue(float(v))
                span = max(r["hi"] - r["lo"], 1e-12)
                r["slider"].setValue(int(round(np.clip((v - r["lo"]) / span, 0.0, 1.0) * self._STEPS)))
        finally:
            self._syncing = False


class CornerPlot(PlotPanel):
    """Pair-plot panel (1-D marginals on the diagonal, 2-D scatter off-diagonal); full use in Phase 3."""

    def __init__(self, parent: QWidget | None = None, figsize=(7, 7)) -> None:
        super().__init__(parent=parent, figsize=figsize)

    def plot_samples(
        self,
        samples: np.ndarray,
        names: list[str],
        *,
        truth: np.ndarray | None = None,
        bounds: list[tuple[float, float]] | None = None,
    ) -> None:
        self.clear()
        arr = np.atleast_2d(np.asarray(samples, dtype=float))
        d = arr.shape[1]
        c = plot_colors()
        axs = self.figure.subplots(d, d) if d > 1 else np.array([[self.figure.add_subplot(111)]])
        for i in range(d):
            for j in range(d):
                ax = axs[i, j]
                if j > i:
                    ax.set_visible(False)
                    continue
                if i == j:
                    ax.hist(arr[:, i], bins=25, color=c["highlight"], alpha=0.75)
                    if truth is not None:
                        ax.axvline(truth[i], color=c["bad"], lw=1.4)
                    if bounds is not None:
                        ax.set_xlim(*bounds[i])
                else:
                    ax.scatter(arr[:, j], arr[:, i], s=4, alpha=0.35, color=c["highlight"])
                    if truth is not None:
                        ax.axvline(truth[j], color=c["bad"], lw=1.0, ls="--")
                        ax.axhline(truth[i], color=c["bad"], lw=1.0, ls="--")
                    if bounds is not None:
                        ax.set_xlim(*bounds[j])
                        ax.set_ylim(*bounds[i])
                if i == d - 1:
                    ax.set_xlabel(names[j], fontsize=8)
                else:
                    ax.set_xticklabels([])
                if j == 0 and i > 0:
                    ax.set_ylabel(names[i], fontsize=8)
                elif j > 0:
                    ax.set_yticklabels([])
        self.finish()
