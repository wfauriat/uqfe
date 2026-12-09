"""Matplotlib canvas embedded in Qt, following the current theme."""

from __future__ import annotations

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtWidgets import QVBoxLayout, QWidget

from ufe_gui.theme import plot_colors

__all__ = ["PlotPanel", "style_axes"]


def style_axes(fig: Figure, axes) -> None:
    """Apply the current theme to a figure and its axes (call after drawing, before ``canvas.draw``)."""
    c = plot_colors()
    fig.set_facecolor(c["fig"])
    for ax in axes:
        ax.set_facecolor(c["axes"])
        ax.tick_params(colors=c["fg"], labelsize=8)
        for sp in ax.spines.values():
            sp.set_color(c["grid"])
        ax.xaxis.label.set_color(c["fg"])
        ax.yaxis.label.set_color(c["fg"])
        ax.title.set_color(c["fg"])
    for cax in getattr(fig, "_ufe_colorbars", []):
        cax.ax.tick_params(colors=c["fg"], labelsize=7)
        cax.outline.set_edgecolor(c["grid"])


class PlotPanel(QWidget):
    """A figure + canvas + navigation toolbar (zoom/pan/save)."""

    def __init__(self, parent: QWidget | None = None, figsize=(8, 4), toolbar: bool = True) -> None:
        super().__init__(parent)
        self.figure = Figure(figsize=figsize, layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        if toolbar:
            self.toolbar = NavigationToolbar2QT(self.canvas, self)
            lay.addWidget(self.toolbar)
        lay.addWidget(self.canvas)

    def clear(self) -> None:
        self.figure.clear()
        self.figure._ufe_colorbars = []

    def finish(self) -> None:
        style_axes(self.figure, self.figure.axes)
        self.canvas.draw_idle()
