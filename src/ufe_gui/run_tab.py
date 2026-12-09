"""Run tab: start / stop a solver run (separate process), live force history, summary, field viewer."""

from __future__ import annotations

import time

import numpy as np
from matplotlib.tri import LinearTriInterpolator, Triangulation
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QPushButton,
    QSlider,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ufe.config import RunConfig
from ufe_gui import backend as be
from ufe_gui.canvas import PlotPanel
from ufe_gui.theme import plot_colors

__all__ = ["FieldViewer", "RunTab"]

REGIONS = {"near wake": (-0.15, 1.0), "obstacle": (-0.08, 0.25), "full channel": None}


class FieldViewer(QWidget):
    """Field selector + plot; animated fields (limit cycle, snapshots) get a frame slider and play button."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.bundle: be.RunBundle | None = None
        self.views: dict[str, be.FieldView] = {}
        self._tri: Triangulation | None = None
        self.field = QComboBox()
        self.field.setMinimumContentsLength(28)
        self.region = QComboBox()
        self.region.addItems(list(REGIONS))
        self.mesh = QCheckBox("mesh")
        self.stream = QCheckBox("streamlines")
        self.stream.setChecked(True)
        self.fixed = QCheckBox("one colour scale for all frames")
        self.fixed.setChecked(True)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.play = QPushButton("▶ Play")
        self.play.setCheckable(True)
        self.frame_label = QLabel("")
        self.plot = PlotPanel(figsize=(9, 3.2))
        self._timer = QTimer(self)
        self._timer.setInterval(120)
        self._timer.timeout.connect(self._next_frame)

        top = QHBoxLayout()
        top.addWidget(QLabel("field"))
        top.addWidget(self.field, 1)
        top.addWidget(QLabel("region"))
        top.addWidget(self.region)
        top.addWidget(self.mesh)
        top.addWidget(self.stream)
        anim = QHBoxLayout()
        anim.addWidget(self.play)
        anim.addWidget(self.slider, 1)
        anim.addWidget(self.frame_label)
        anim.addWidget(self.fixed)
        lay = QVBoxLayout(self)
        lay.addLayout(top)
        lay.addWidget(self.plot, 1)
        lay.addLayout(anim)
        self.field.currentIndexChanged.connect(self._on_field)
        for w in (self.region, ):
            w.currentIndexChanged.connect(self.redraw)
        for w in (self.mesh, self.stream, self.fixed):
            w.toggled.connect(self.redraw)
        self.slider.valueChanged.connect(self.redraw)
        self.play.toggled.connect(self._on_play)
        self._set_anim_enabled(False)

    def set_bundle(self, bundle: be.RunBundle | None) -> None:
        self.play.setChecked(False)
        self.bundle = bundle
        self.views = bundle.field_views() if bundle is not None and bundle.points is not None else {}
        self._tri = (Triangulation(bundle.points[:, 0], bundle.points[:, 1], bundle.cells)
                     if self.views else None)
        keep = self.field.currentText()
        self.field.blockSignals(True)
        self.field.clear()
        self.field.addItems(list(self.views))
        if keep in self.views:
            self.field.setCurrentText(keep)
        elif "vorticity, limit cycle" in self.views:
            self.field.setCurrentText("vorticity, limit cycle")
        self.field.blockSignals(False)
        self._on_field()

    def current_view(self) -> be.FieldView | None:
        return self.views.get(self.field.currentText())

    def _set_anim_enabled(self, on: bool) -> None:
        for w in (self.slider, self.play, self.fixed):
            w.setEnabled(on)
        if not on:
            self.frame_label.setText("")

    def _on_field(self, *_) -> None:
        v = self.current_view()
        anim = v is not None and v.animated
        self._set_anim_enabled(anim)
        self.slider.blockSignals(True)
        self.slider.setRange(0, (len(v.values) - 1) if anim else 0)
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self.stream.setEnabled(v is not None and v.vector is not None)
        self.redraw()

    def _on_play(self, on: bool) -> None:
        self.play.setText("⏸ Pause" if on else "▶ Play")
        (self._timer.start if on else self._timer.stop)()

    def _next_frame(self) -> None:
        n = self.slider.maximum() + 1
        self.slider.setValue((self.slider.value() + 1) % max(n, 1))

    def redraw(self, *_) -> None:
        pl = self.plot
        pl.clear()
        ax = pl.figure.add_subplot(111)
        c = plot_colors()
        v = self.current_view()
        if v is None or self._tri is None:
            ax.text(0.5, 0.5, "no fields: run a case or open a saved run", ha="center", va="center",
                    transform=ax.transAxes, color=c["fg"])
            ax.set_axis_off()
            pl.finish()
            return
        b = self.bundle
        g = dict(be.DEFAULT_GEOMETRY)
        g.update(b.config.mesh.geometry)
        if v.animated:
            k = self.slider.value()
            vals = v.values[k]
            self.frame_label.setText(f"{v.frame_labels[k] if v.frame_labels else k} ({k + 1}/{len(v.values)})")
            ref = v.values if self.fixed.isChecked() else vals
        else:
            vals, ref = v.values, v.values
        if v.symmetric:          # robust scale: the obstacle boundary layer would otherwise wash out the wake
            lim = float(np.nanpercentile(np.abs(ref), 90)) or 1.0
            vmin, vmax, cmap = -lim, lim, v.cmap
        else:
            vmin, vmax, cmap = float(np.nanmin(ref)), float(np.nanpercentile(ref, 99.5)), v.cmap
        tpc = ax.tripcolor(self._tri, np.asarray(vals, float), shading="gouraud", cmap=cmap, vmin=vmin, vmax=vmax)
        pl.figure._ufe_colorbars.append(pl.figure.colorbar(tpc, ax=ax, fraction=0.03, pad=0.01,
                                                           extend="both" if v.symmetric else "max"))
        reg = REGIONS[self.region.currentText()]
        xlim = (0.0, g["L"]) if reg is None else (max(0.0, g["cx"] + reg[0]), min(g["L"], g["cx"] + reg[1]))
        if self.mesh.isChecked():
            ax.triplot(self._tri, lw=0.2, color=c["fg"], alpha=0.5)
        if v.vector is not None and self.stream.isChecked():
            gx = np.linspace(*xlim, 300)
            gy = np.linspace(0.0, g["H"], 80)
            X, Y = np.meshgrid(gx, gy)
            U = np.ma.filled(LinearTriInterpolator(self._tri, v.vector[:, 0])(X, Y), np.nan)
            V = np.ma.filled(LinearTriInterpolator(self._tri, v.vector[:, 1])(X, Y), np.nan)
            ax.streamplot(gx, gy, U, V, color="w", linewidth=0.5, density=1.6, arrowsize=0.5)
        ax.set_aspect("equal")
        ax.set_xlim(*xlim)
        ax.set_ylim(0.0, g["H"])
        ax.set_title(f"{v.label}   [{b.status}, {b.config.mesh.level}, Re = "
                     f"{be.derived_quantities(b.config)['Re']:.4g}]", fontsize=9)
        pl.finish()


class RunTab(QWidget):
    rerun_requested = Signal()
    bundle_ready = Signal(object)        # RunBundle
    log = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.job: be.RunJob | None = None
        self.bundle: be.RunBundle | None = None
        self._live: dict[str, list[float]] = {}
        self._last_draw = 0.0
        self._nsteps = 0

        self.run_btn = QPushButton("Run current case  ▶")
        self.stop_btn = QPushButton("Stop  ■")
        self.stop_btn.setEnabled(False)
        self.progress = QProgressBar()
        self.progress.setFormat("%p%")
        self.status = QLabel("idle")
        self.status.setTextFormat(Qt.TextFormat.RichText)
        bar = QHBoxLayout()
        bar.addWidget(self.run_btn)
        bar.addWidget(self.stop_btn)
        bar.addWidget(self.progress, 1)
        bar.addWidget(self.status, 1)

        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["quantity", "value"])
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.forces = PlotPanel(figsize=(9, 3.6))
        self.viewer = FieldViewer()
        self.views = QTabWidget()
        self.views.addTab(self.viewer, "Fields")
        self.views.addTab(self.forces, "Forces")
        split = QSplitter()
        split.addWidget(self.table)
        split.addWidget(self.views)
        split.setStretchFactor(1, 1)
        split.setSizes([300, 900])
        lay = QVBoxLayout(self)
        lay.addLayout(bar)
        lay.addWidget(split, 1)

        self._timer = QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self._poll)
        self.run_btn.clicked.connect(self.rerun_requested.emit)
        self.stop_btn.clicked.connect(self.stop)
        self._draw_forces()
        self.viewer.redraw()

    # -- running ------------------------------------------------------------------------------------------------
    @property
    def running(self) -> bool:
        return self.job is not None and self.job.state == "running"

    def start(self, cfg: RunConfig) -> bool:
        if self.running:
            self.log.emit("a run is already in progress: stop it first")
            return False
        self.job = be.RunJob(cfg).start()
        self.bundle = None
        self.table.setRowCount(0)                       # never show the previous run's numbers next to a new run
        self.viewer.set_bundle(None)
        self._live = {"t": [], "cd": [], "cl": [], "dp": []}
        self._nsteps = 0
        steady = cfg.numerics.solver == "steady"
        self.progress.setRange(0, 0 if steady else 1000)      # busy indicator for the steady solver
        self.progress.setValue(0)
        self.run_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self._set_status("running", "warn", f"started ({cfg.numerics.solver}, {cfg.mesh.level}), hash "
                         f"{cfg.hash[:12]}")
        self.log.emit(f"run started: {cfg.numerics.solver}, {cfg.mesh.level}, hash {cfg.hash[:16]}")
        self._draw_forces()
        self._timer.start()
        return True

    def stop(self) -> None:
        if self.running:
            self.job.cancel()
            self._finish()

    def _poll(self) -> None:
        job = self.job
        if job is None:
            return
        for ev in job.poll():
            if ev["stage"] == "setup":
                self.log.emit(f"mesh ready: {ev['nv']} vertices, {ev['nt']} cells")
            elif ev["stage"] == "step":
                for k in ("t", "cd", "cl", "dp"):
                    self._live[k].append(ev[k])
                self._nsteps = ev["nsteps"]
                self.progress.setValue(int(1000 * ev["step"] / max(ev["nsteps"], 1)))
        if job.state == "running":
            el = job.elapsed
            if self._live["t"]:
                frac = self.progress.value() / 1000
                eta = el * (1 - frac) / frac if frac > 0 else float("nan")
                self._set_status("running", "warn", f"t = {self._live['t'][-1]:.3f}, {el:.0f} s elapsed, "
                                 f"~{eta:.0f} s left")
            else:
                self._set_status("running", "warn", f"{el:.0f} s elapsed")
            if time.time() - self._last_draw > 0.7:
                self._draw_forces()
            return
        self._finish()

    def _finish(self) -> None:
        self._timer.stop()
        job = self.job
        self.run_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.progress.setRange(0, 1000)
        if job.state == "done":
            b = job.bundle
            self.progress.setValue(1000 if b.ok else self.progress.value())
            self._set_status(b.status, "ok" if b.ok else "bad",
                             f"{b.wall:.1f} s" + (f": {b.message}" if b.message else ""))
            self.log.emit(f"run finished: {b.status} in {b.wall:.1f} s {b.message}")
            self.show_bundle(b)
            self.bundle_ready.emit(b)
        elif job.state == "cancelled":
            self._set_status("CANCELLED", "warn", f"after {job.elapsed:.0f} s")
            self.log.emit("run cancelled")
            self._draw_forces()
        else:
            self._set_status(job.state.upper(), "bad", job.error.strip().splitlines()[-1] if job.error else "")
            self.log.emit(f"run {job.state}:\n{job.error}")

    def _set_status(self, name: str, kind: str, detail: str = "") -> None:
        c = plot_colors()
        self.status.setText(f"<b><span style='color:{c[kind]}'>{name}</span></b> &nbsp; {detail}")

    # -- display ------------------------------------------------------------------------------------------------
    def show_bundle(self, b: be.RunBundle) -> None:
        self.bundle = b
        rows = b.summary_rows()
        self.table.setRowCount(len(rows))
        for i, (k, v) in enumerate(rows):
            self.table.setItem(i, 0, QTableWidgetItem(k))
            self.table.setItem(i, 1, QTableWidgetItem(v))
        if not self.running:
            self._live = {k: list(np.asarray(b.history.get(k, []), float)) for k in ("t", "cd", "cl", "dp")}
        self._draw_forces()
        self.viewer.set_bundle(b)
        self.views.setCurrentWidget(self.viewer if self.viewer.views else self.forces)

    def _draw_forces(self) -> None:
        self._last_draw = time.time()
        pl = self.forces
        pl.clear()
        c = plot_colors()
        h = self._live
        axs = pl.figure.subplots(3, 1, sharex=True)
        if not h.get("t"):
            msg = "steady run: no time history" if self.bundle is not None and self.bundle.steady else \
                "force history appears here while a run is in progress"
            axs[0].text(0.5, 0.5, msg, ha="center", va="center", transform=axs[0].transAxes, color=c["fg"])
        t = np.asarray(h.get("t", []))
        for ax, k, lab in zip(axs, ("cd", "cl", "dp"), ("C_D", "C_L", "Δp"), strict=True):
            if len(t):
                ax.plot(t, h[k], lw=0.8, color=c["highlight"])
            ax.set_ylabel(lab)
            ax.grid(True, color=c["grid"], lw=0.4)
        b = self.bundle
        if b is not None and not self.running and b.config.outputs.t_avg is not None and len(t):
            for ax in axs:
                ax.axvspan(b.config.outputs.t_avg, t[-1], color=c["highlight"], alpha=0.08)
        axs[-1].set_xlabel("t")
        pl.finish()
