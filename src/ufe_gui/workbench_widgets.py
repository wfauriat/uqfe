"""Painted widgets of the workbench: a fast field canvas and a clickable design map."""

from __future__ import annotations

import sys
import traceback

import numpy as np
from contourpy import contour_generator
from matplotlib import colormaps
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QToolTip, QWidget

from ufe_gui.backend_workbench import rasterize
from ufe_gui.theme import plot_colors

__all__ = ["DesignMap", "FieldCanvas"]


def _lut(name: str) -> np.ndarray:
    rgb = (np.asarray(colormaps[name](np.linspace(0.0, 1.0, 256)))[:, :3] * 255).round().astype(np.uint32)
    return (0xFF000000 | (rgb[:, 0] << 16) | (rgb[:, 1] << 8) | rgb[:, 2]).astype(np.uint32)


def _colour(values: np.ndarray, lo: float, hi: float, lut: np.ndarray, background: str) -> QImage:
    t = np.clip((values - lo) / max(hi - lo, 1e-300), 0.0, 1.0)
    outside = ~np.isfinite(values)
    argb = np.ascontiguousarray(lut[np.nan_to_num(t * 255).astype(np.intp)])
    argb[outside] = QColor(background).rgb()
    h, w = values.shape
    return QImage(argb.data, w, h, 4 * w, QImage.Format.Format_RGB32).copy()


class _SafeWidget(QWidget):
    """Widget whose ``QPainter`` is always ended and whose paint errors are reported once, not propagated.

    An exception escaping ``paintEvent`` keeps the painter alive through the stored traceback: Qt then prints
    "endPaint() called with active painter" and every later paint of the widget fails. Subclasses implement
    :meth:`_paint`; ``failed`` carries one message per distinct error (the tab sends it to the log).
    """

    failed = Signal(str)
    _last_error = ""

    def paintEvent(self, _ev) -> None:  # noqa: N802 - Qt override
        p = QPainter(self)
        try:
            self._paint(p)
        except Exception as exc:  # noqa: BLE001 - a bad frame must not take the application down
            self._paint_failed(p, exc)
        finally:
            p.end()

    def _paint(self, p: QPainter) -> None:
        raise NotImplementedError

    def _paint_failed(self, p: QPainter, exc: Exception) -> None:
        msg = f"{type(exc).__name__}: {exc}"
        if msg != self._last_error:
            self._last_error = msg
            traceback.print_exc(file=sys.stderr)
            self.failed.emit(f"{type(self).__name__} cannot draw ({msg})")
        try:
            c = plot_colors()
            p.fillRect(self.rect(), QColor(c["fig"]))
            p.setPen(QColor(c["bad"]))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "cannot draw this view (see log)")
        except Exception:  # noqa: BLE001 - nothing more can be done for this frame
            pass


def _check_mesh(points: np.ndarray, cells: np.ndarray, values: np.ndarray) -> None:
    """``rasterize`` is compiled without bounds checks: refuse inputs that do not describe one mesh."""
    n = len(points)
    if points.ndim != 2 or points.shape[1] < 2 or n == 0 or not np.all(np.isfinite(points[:, :2])):
        raise ValueError("mesh points are empty or not finite")
    if values.shape != (n,):
        raise ValueError(f"field has shape {values.shape} but the mesh has {n} points")
    if cells.ndim != 2 or cells.shape[1] < 3 or cells.size == 0 or cells.min() < 0 or cells.max() >= n:
        raise ValueError("cells refer to points outside this mesh (field and mesh are from different campaigns)")


class FieldCanvas(_SafeWidget):
    """Nodal field on a triangulation, with title, colour bar and a value read-out under the mouse."""

    _TOP, _BOTTOM = 18, 34

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setMinimumSize(320, 120)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._data = None
        self._buffer: np.ndarray | None = None
        self._rect = QRectF()
        self.message = "no field"

    def set_field(self, points, cells, values, lo, hi, cmap, title) -> None:
        self._data = (np.asarray(points, float), cells, np.ascontiguousarray(values, dtype=np.float64),
                      float(lo), float(hi), cmap, title)
        self.update()

    def clear(self, message: str) -> None:
        self._data, self._buffer, self.message = None, None, message
        self.update()

    def _paint(self, p: QPainter) -> None:
        c = plot_colors()
        p.fillRect(self.rect(), QColor(c["fig"]))
        p.setPen(QColor(c["fg"]))
        if self._data is None:
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.message)
            return
        points, cells, values, lo, hi, cmap, title = self._data
        _check_mesh(points, cells, values)
        x0, y0 = points.min(axis=0)
        x1, y1 = points.max(axis=0)
        if x1 <= x0 or y1 <= y0:
            raise ValueError("mesh has zero extent")
        avail_h = self.height() - self._TOP - self._BOTTOM
        scale = min(self.width() / (x1 - x0), avail_h / (y1 - y0))
        w, h = max(int((x1 - x0) * scale), 2), max(int((y1 - y0) * scale), 2)
        self._rect = QRectF((self.width() - w) // 2, self._TOP, w, h)
        dpr = self.devicePixelRatioF()
        W, H = int(w * dpr), int(h * dpr)
        px = (points[:, 0] - x0) / (x1 - x0) * W
        py = (y1 - points[:, 1]) / (y1 - y0) * H
        self._buffer = rasterize(px, py, values, cells, W, H)
        lut = _lut(cmap)
        p.drawImage(self._rect, _colour(self._buffer, lo, hi, lut, c["fig"]))
        p.drawText(QRectF(0, 0, self.width(), self._TOP), Qt.AlignmentFlag.AlignCenter, title)

        bar = QRectF(self._rect.left() + 20, self._rect.bottom() + 6, self._rect.width() - 40, 10)
        ramp = np.tile(np.linspace(0.0, 1.0, 256, dtype=np.float32), (1, 1))
        p.drawImage(bar, _colour(ramp, 0.0, 1.0, lut, c["fig"]))
        for k in range(5):
            x = bar.left() + bar.width() * k / 4
            p.drawText(QRectF(x - 45, bar.bottom() + 1, 90, 15), Qt.AlignmentFlag.AlignCenter,
                       f"{lo + (hi - lo) * k / 4:.3g}")

    def mouseMoveEvent(self, ev) -> None:  # noqa: N802 - Qt override
        pos = ev.position()
        if self._buffer is None or not self._rect.contains(pos):
            QToolTip.hideText()
            return
        j = int((pos.y() - self._rect.top()) / self._rect.height() * self._buffer.shape[0])
        i = int((pos.x() - self._rect.left()) / self._rect.width() * self._buffer.shape[1])
        v = self._buffer[min(j, self._buffer.shape[0] - 1), min(i, self._buffer.shape[1] - 1)]
        pts = self._data[0]
        x = pts[:, 0].min() + (pos.x() - self._rect.left()) / self._rect.width() * np.ptp(pts[:, 0])
        y = pts[:, 1].max() - (pos.y() - self._rect.top()) / self._rect.height() * np.ptp(pts[:, 1])
        if np.isfinite(v):
            QToolTip.showText(ev.globalPosition().toPoint(), f"x={x:.3f}  y={y:.3f}\nvalue={v:.4g}", self)
        else:
            QToolTip.hideText()


class DesignMap(_SafeWidget):
    """Two-parameter plane: predicted QoI as background, campaign runs, current and pinned points.

    A click on a run emits ``run_picked``; a click or drag elsewhere emits ``point_moved`` (unit plane coords).
    """

    run_picked = Signal(int)
    point_moved = Signal(float, float)

    _M = 26

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(220, 220)
        self._grid = None
        self._onset: list[np.ndarray] = []
        self._runs: list[tuple[int, float, float, str]] = []
        self._current = self._pinned = None
        self._labels = ("x", "y")
        self._range = (0.0, 1.0)

    def set_data(self, grid, runs, current, pinned, labels, onset=None) -> None:
        """``runs``: ``(row, x, y, kind)``, kind ``used`` / ``excluded`` / ``failed``, ``x, y`` in [0, 1] of the
        slider ranges.  ``onset``: ``lambda1_re`` on the same plane, whose zero line is drawn."""
        self._onset = []
        if onset is not None:
            n = onset.shape[0] - 1
            self._onset = [line / n for line in contour_generator(z=np.asarray(onset, float)).lines(0.0)]
        self._grid, self._runs, self._current, self._pinned, self._labels = grid, runs, current, pinned, labels
        if grid is not None:
            self._range = (float(np.min(grid)), float(np.max(grid)))
        self.update()

    def _plot_rect(self) -> QRectF:
        side = max(min(self.width(), self.height()) - 2 * self._M, 10)
        return QRectF(self._M, 6, side, side)

    def _pos(self, x: float, y: float) -> QPointF:
        r = self._plot_rect()
        return QPointF(r.left() + x * r.width(), r.bottom() - y * r.height())

    def _paint(self, p: QPainter) -> None:
        c = plot_colors()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        r = self._plot_rect()
        if self._grid is not None:
            lo, hi = self._range
            img = _colour(np.asarray(self._grid, np.float32)[::-1], lo, hi, _lut("viridis"), c["fig"])
            p.drawImage(r, img)
        p.setPen(QColor(c["grid"]))
        p.drawRect(r)
        p.setPen(QPen(QColor("#ff9f1c"), 2.2, Qt.PenStyle.DashLine))
        for line in self._onset:
            p.drawPolyline([self._pos(x, y) for x, y in line])
        fill = {"used": "#222222", "excluded": "#b0b0b0", "failed": c["bad"]}
        for _, x, y, kind in self._runs:
            p.setPen(QPen(QColor("#ffffff"), 1.2))
            p.setBrush(QColor(fill[kind]))
            p.drawEllipse(self._pos(x, y), 3.5, 3.5)
        p.setBrush(Qt.BrushStyle.NoBrush)
        if self._pinned is not None:
            p.setPen(QPen(QColor("#ffffff"), 2.5))
            p.drawEllipse(self._pos(*self._pinned), 8, 8)
        if self._current is not None:
            q = self._pos(*self._current)
            p.setPen(QPen(QColor("#ff2d2d"), 2.5))
            p.drawLine(q + QPointF(-9, 0), q + QPointF(9, 0))
            p.drawLine(q + QPointF(0, -9), q + QPointF(0, 9))
        p.setPen(QColor(c["fg"]))
        text = f"x: {self._labels[0]}    y: {self._labels[1]}"
        if self._grid is not None:
            text += f"    colour {self._range[0]:.3g} … {self._range[1]:.3g}"
        p.drawText(QRectF(0, r.bottom() + 3, self.width(), 18), Qt.AlignmentFlag.AlignLeft, text)

    def _unit(self, pos: QPointF) -> tuple[float, float]:
        r = self._plot_rect()
        return (float(np.clip((pos.x() - r.left()) / r.width(), 0, 1)),
                float(np.clip((r.bottom() - pos.y()) / r.height(), 0, 1)))

    def mousePressEvent(self, ev) -> None:  # noqa: N802 - Qt override
        for row, x, y, kind in self._runs:
            d = self._pos(x, y) - ev.position()
            if kind == "used" and d.x() ** 2 + d.y() ** 2 <= 36:
                self.run_picked.emit(row)
                return
        self.point_moved.emit(*self._unit(ev.position()))

    def mouseMoveEvent(self, ev) -> None:  # noqa: N802 - Qt override
        if ev.buttons() & Qt.MouseButton.LeftButton:
            self.point_moved.emit(*self._unit(ev.position()))
