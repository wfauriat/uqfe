"""Tab 7 (Workbench): move design values by hand and see surrogate fields and QoIs of a campaign respond."""

from __future__ import annotations

import math
import os

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ufe_gui import backend_workbench as bw
from ufe_gui.state import AppState
from ufe_gui.theme import plot_colors
from ufe_gui.widgets import ProgressStrip, ResultTable, SliderPanel
from ufe_gui.workbench_widgets import DesignMap, FieldCanvas

__all__ = ["WorkbenchTab"]

SHOW = ("prediction", "GP std", "prediction − pinned", "prediction − nearest run")
_FRAME_MS = 60
_CYCLE_MS = 2000


class WorkbenchTab(QWidget):
    log = Signal(str)

    def __init__(self, state: AppState, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.state = state
        self.bench: bw.Workbench | None = None
        self.job: bw.FitWorkbenchJob | None = None
        self.pinned: np.ndarray | None = None
        self.nearest_row: int | None = None
        self._frames: dict = {}
        self._phase = 0.0

        # ---- left: data source, design point, QoIs, map -------------------------------------------------------
        self.store_combo = QComboBox()
        self.store_combo.setMinimumContentsLength(22)
        self.open_btn = QPushButton("Open")
        self.refresh_btn = QPushButton("↻")
        self.refresh_btn.setMaximumWidth(32)
        self.ds_lbl = QLabel()
        self.ds_lbl.setWordWrap(True)
        self.rank_spin = QSpinBox()
        self.rank_spin.setRange(1, 64)
        self.rank_spin.setValue(10)
        self.strip = ProgressStrip("Build surrogates  ▶", "Stop  ■")
        self.strip.status.setWordWrap(True)
        self.strip.progress.setMaximumWidth(70)
        self.store_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        g_src = QGroupBox("Campaign")
        src = QVBoxLayout(g_src)
        row = QHBoxLayout()
        row.addWidget(self.store_combo, 1)
        row.addWidget(self.refresh_btn)
        row.addWidget(self.open_btn)
        src.addLayout(row)
        src.addWidget(self.ds_lbl)
        row = QHBoxLayout()
        row.addWidget(QLabel("field POD rank"))
        row.addWidget(self.rank_spin)
        row.addStretch(1)
        src.addLayout(row)
        src.addWidget(self.strip)

        self.sliders = SliderPanel(interval_ms=16)
        self.centre_btn = QPushButton("Centre")
        self.snap_btn = QPushButton("Snap to nearest run")
        self.pin_btn = QPushButton("Pin as baseline")
        self.back_btn = QPushButton("Back to pinned")
        self.send_btn = QPushButton("Send to solver (tab 1)")
        self.re_lbl = QLabel()
        self.re_lbl.setStyleSheet("font-size: 18pt; font-weight: bold;")
        self.re_lbl.setToolTip("Re = Ubar · 2R / nu")
        self.info_lbl = QLabel()
        self.info_lbl.setWordWrap(True)
        g_pt = QGroupBox("Design point")
        pt = QVBoxLayout(g_pt)
        pt.addWidget(self.re_lbl)
        pt.addWidget(self.sliders)
        for pair in ((self.centre_btn, self.snap_btn), (self.pin_btn, self.back_btn), (self.send_btn,)):
            row = QHBoxLayout()
            for b in pair:
                row.addWidget(b)
            pt.addLayout(row)
        pt.addWidget(self.info_lbl)

        self.qoi_table = ResultTable(["QoI", "prediction", "± 2σ", "Δ pinned", "nearest run", "CV Q²"])
        self.qoi_table.setMinimumHeight(170)
        g_qoi = QGroupBox("Quantities of interest")
        QVBoxLayout(g_qoi).addWidget(self.qoi_table)

        self.map_x = QComboBox()
        self.map_y = QComboBox()
        self.map_qoi = QComboBox()
        self.map = DesignMap()
        g_map = QGroupBox("Design map (click a run, drag to move)")
        ml = QVBoxLayout(g_map)
        row = QHBoxLayout()
        for text, w in (("x", self.map_x), ("y", self.map_y), ("colour", self.map_qoi)):
            row.addWidget(QLabel(text))
            row.addWidget(w, 1)
        ml.addLayout(row)
        ml.addWidget(self.map)

        left = QWidget()
        ll = QVBoxLayout(left)
        for g in (g_src, g_pt):
            ll.addWidget(g)
        ll.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidget(left)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(400)

        # ---- right: field views -------------------------------------------------------------------------------
        self.field_combo = QComboBox()
        self.field_combo.setMinimumContentsLength(14)
        self.show_combo = QComboBox()
        self.show_combo.addItems(SHOW)
        self.run_chk = QCheckBox("show nearest run")
        self.run_chk.setChecked(True)
        self.play_btn = QPushButton("⏸ Pause")
        self.play_btn.setCheckable(True)
        self.play_btn.setChecked(True)
        self.field_lbl = QLabel()
        self.field_lbl.setWordWrap(True)
        self.canvas = FieldCanvas()
        self.run_canvas = FieldCanvas()
        right = QWidget()
        rl = QVBoxLayout(right)
        row = QHBoxLayout()
        row.addWidget(QLabel("field"))
        row.addWidget(self.field_combo)
        row.addWidget(QLabel("show"))
        row.addWidget(self.show_combo)
        row.addWidget(self.run_chk)
        row.addWidget(self.play_btn)
        row.addStretch(1)
        rl.addLayout(row)
        rl.addWidget(self.canvas, 1)
        rl.addWidget(self.run_canvas, 1)
        rl.addWidget(self.field_lbl)

        bottom = QSplitter()
        bottom.addWidget(g_qoi)
        bottom.addWidget(g_map)
        bottom.setStretchFactor(0, 1)
        bottom.setSizes([560, 420])
        stack = QSplitter(Qt.Orientation.Vertical)
        stack.addWidget(right)
        stack.addWidget(bottom)
        stack.setStretchFactor(0, 1)
        stack.setSizes([560, 340])
        split = QSplitter()
        split.addWidget(scroll)
        split.addWidget(stack)
        split.setStretchFactor(1, 1)
        split.setSizes([420, 1000])
        QHBoxLayout(self).addWidget(split)

        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(100)
        self._poll_timer.timeout.connect(self._poll)
        self._anim = QTimer(self)
        self._anim.setInterval(_FRAME_MS)
        self._anim.timeout.connect(self._tick)

        self.refresh_btn.clicked.connect(self.refresh_stores)
        self.open_btn.clicked.connect(self._open_store)
        self.strip.start_btn.clicked.connect(self.build)
        self.strip.stop_btn.clicked.connect(self.stop)
        self.sliders.values_changed.connect(lambda _: self.update_point())
        self.centre_btn.clicked.connect(self._centre)
        self.snap_btn.clicked.connect(lambda: self.goto_run(self.nearest_row))
        self.pin_btn.clicked.connect(self.pin)
        self.back_btn.clicked.connect(lambda: self.set_point(self.pinned))
        self.send_btn.clicked.connect(self._send)
        for w in (self.map_x, self.map_y, self.map_qoi):
            w.currentIndexChanged.connect(lambda _: self._update_map())
        self.map.run_picked.connect(self.goto_run)
        self.map.point_moved.connect(self._on_map_moved)
        for w in (self.field_combo, self.show_combo):
            w.currentIndexChanged.connect(lambda _: self._update_fields())
        self.run_chk.toggled.connect(lambda _: self._update_fields())
        self.play_btn.toggled.connect(self._on_play)
        state.dataset_changed.connect(self._on_dataset_changed)

        self.refresh_stores()
        self._on_dataset_changed(state.dataset)

    # -- data source --------------------------------------------------------------------------------------------
    def refresh_stores(self) -> None:
        self.store_combo.clear()
        for path in bw.list_stores():
            self.store_combo.addItem(os.path.basename(path), path)
        self.open_btn.setEnabled(self.store_combo.count() > 0)

    def _open_store(self) -> None:
        self.state.request_store(self.store_combo.currentData())

    def _on_dataset_changed(self, ds) -> None:
        self.stop()
        self.bench = None
        self.pinned = None
        self.nearest_row = None
        self._set_enabled(False)
        self.qoi_table.setRowCount(0)
        self.map.set_data(None, [], None, None, ("-", "-"))
        self.canvas.clear("build the surrogates to see predicted fields")
        self.run_canvas.clear("")
        self.re_lbl.clear()
        self.info_lbl.clear()
        self.field_lbl.clear()
        ok = ds is not None and int(ds.valid().sum()) >= 4
        self.strip.start_btn.setEnabled(ok)
        if ds is None:
            self.ds_lbl.setText("no campaign loaded: open a store here, or run / open one in tab 3")
            return
        name = os.path.basename(str(self.state.store_path or "")) or "in memory"
        k = self.store_combo.findText(name)
        if k < 0:
            self.refresh_stores()
            k = self.store_combo.findText(name)
        if k >= 0:
            self.store_combo.setCurrentIndex(k)
        self.ds_lbl.setText(f"{name}: {int(ds.valid().sum())}/{ds.n} OK runs, {len(ds.space.names)} parameters, "
                            f"{len(ds.scalar_names)} scalars, {len(ds.field_specs)} fields"
                            + ("" if ok else " (at least 4 successful runs are needed)"))
        self.strip.set_status("not built", "warn", "")

    def _set_enabled(self, on: bool) -> None:
        for w in (self.sliders, self.centre_btn, self.snap_btn, self.pin_btn, self.send_btn, self.map,
                  self.field_combo, self.show_combo, self.run_chk, self.play_btn):
            w.setEnabled(on)
        self.back_btn.setEnabled(on and self.pinned is not None)

    # -- fitting ------------------------------------------------------------------------------------------------
    @property
    def running(self) -> bool:
        return self.job is not None

    def build(self) -> bool:
        ds = self.state.dataset
        if ds is None or self.running or int(ds.valid().sum()) < 4:
            return False
        self._context = bw.study_context(self.state.store_path, self.state.model_config)
        self.job = bw.FitWorkbenchJob(ds, self._context[0], self.rank_spin.value())
        self._job_ds = ds
        self.job.start()
        self.strip.set_running(True)
        self.strip.set_status("FITTING", "warn", "")
        self._poll_timer.start()
        return True

    def stop(self) -> None:
        self._poll_timer.stop()
        if self.job is not None:
            self.job.cancel()
            self.job = None
            self.strip.set_running(False)

    def _poll(self) -> None:
        job = self.job
        if job is None:
            return
        for msg in job.poll():
            if msg.get("stage") == "progress":
                self.strip.set_fraction(msg["done"] / max(msg["n"], 1))
                self.strip.set_status("FITTING", "warn", msg["name"])
        if job.state == "running":
            return
        self._poll_timer.stop()
        self.job = None
        self.strip.set_running(False)
        if job.state != "done":
            last = job.error.strip().splitlines()[-1] if job.error else job.state
            self.strip.set_status(job.state.upper(), "bad", last)
            self.log.emit(f"workbench fit {job.state}:\n{job.error}")
            return
        try:
            self.set_fits(self._job_ds, job.result, *self._context)
        except Exception as e:  # noqa: BLE001 - shown to the user
            self.strip.set_status("FAILED", "bad", str(e))
            self.log.emit(f"workbench: {e}")

    def set_fits(self, ds, fits: bw.WorkbenchFits, model_cfg=None, fixed=None) -> None:
        self.bench = b = bw.Workbench(ds, fits, model_cfg, fixed)
        self.pinned = None
        for s in fits.skipped:
            self.log.emit(f"workbench: skipped {s}")
        self.strip.set_fraction(1.0)
        self.strip.set_status("READY", "ok", f"{len(fits.scalars)} scalars, {len(fits.fields)} fields"
                              + (f", {len(fits.skipped)} skipped (see log)" if fits.skipped else ""))
        widgets = (self.field_combo, self.map_x, self.map_y, self.map_qoi)
        for w in widgets:
            w.blockSignals(True)
            w.clear()
        self.field_combo.addItems(list(b.views))
        preferred = next((k for k in ("|vel|", "|vel_mean|") if k in b.views), None)
        if preferred:
            self.field_combo.setCurrentText(preferred)
        self.map_x.addItems(list(b.space.names))
        self.map_y.addItems(list(b.space.names))
        self.map_y.setCurrentIndex(min(1, len(b.space.names) - 1))
        self.map_qoi.addItems(list(fits.scalars))
        for w in widgets:
            w.blockSignals(False)
        self.sliders.set_params([(p.name, lo, hi, 0.5 * (lo + hi), p.unit)
                                 for p, (lo, hi) in zip(b.space.params, b.bounds, strict=True)])
        self._set_enabled(True)
        has_fields = bool(b.views)
        for w in (self.field_combo, self.show_combo, self.run_chk, self.play_btn):
            w.setEnabled(has_fields)
        self.send_btn.setEnabled(b.run_config(self.theta()) is not None if has_fields else False)
        if not has_fields:
            self.canvas.clear("this campaign stores no fields: QoIs and design map only")
            self.run_canvas.clear("")
        self.update_point()

    # -- design point -------------------------------------------------------------------------------------------
    def theta(self) -> np.ndarray:
        return self.sliders.vector()

    def set_point(self, theta) -> None:
        if self.bench is None or theta is None:
            return
        self.sliders.set_values(theta)
        self.update_point()

    def goto_run(self, row: int | None) -> None:
        if self.bench is not None and row is not None:
            self.set_point(np.asarray(self.bench.ds.theta[row], float))

    def _centre(self) -> None:
        self.set_point(np.array([0.5 * (lo + hi) for lo, hi in self.bench.bounds]))

    def pin(self) -> None:
        if self.bench is None:
            return
        self.pinned = self.theta().copy()
        self.back_btn.setEnabled(True)
        self.update_point()

    def _send(self) -> None:
        cfg = self.bench.run_config(self.theta()) if self.bench else None
        if cfg is not None:
            self.state.request_single_run(cfg)

    def _on_map_moved(self, x: float, y: float) -> None:
        if self.bench is None:
            return
        th = self.theta().copy()
        for j, f in ((self.map_x.currentIndex(), x), (self.map_y.currentIndex(), y)):
            lo, hi = self.bench.bounds[j]
            th[j] = lo + f * (hi - lo)
        self.set_point(th)

    def update_point(self) -> None:
        b = self.bench
        if b is None:
            return
        near = b.nearest(self.theta())
        self.nearest_row = None if near is None else near[0]
        info = []
        re = b.reynolds(self.theta())
        self.re_lbl.setText("" if re is None else f"Re = {re:.1f}")
        if b.model_cfg and b.model_cfg.get("mode"):
            info.append(f"{b.model_cfg['mode']} campaign")
        if near is not None:
            info.append(f"nearest run: row {near[0]} (distance {near[1]:.3f} in the unit cube)")
        pred = b.predict_scalars(self.theta())
        if "lambda1_re" in pred:
            mu, sd = pred["lambda1_re"]
            prob = 0.5 * (1.0 + math.erf(mu / max(sd, 1e-12) / math.sqrt(2.0)))
            info.append(f"P(unsteady) = {prob:.2f}")
        self.info_lbl.setText("  ·  ".join(info))
        self._update_table(pred)
        self._update_map()
        self._update_fields()

    def _update_table(self, pred: dict) -> None:
        b, c = self.bench, plot_colors()
        base = None if self.pinned is None else b.predict_scalars(self.pinned)
        self.qoi_table.setRowCount(len(pred))
        for i, (name, (mu, sd)) in enumerate(pred.items()):
            met = b.fits.scalars[name].cv_metrics[name]
            run = (None if self.nearest_row is None
                   else float(b.ds.scalars[self.nearest_row, b.ds.scalar_names.index(name)]))
            cells = (name, f"{mu:.4g}", f"{2 * sd:.2g}", "" if base is None else f"{mu - base[name][0]:+.3g}",
                     "" if run is None else f"{run:.4g}", f"{met['q2']:.3f}")
            for j, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if j == 5:
                    item.setForeground(QColor(c[met["light"]]))
                self.qoi_table.setItem(i, j, item)

    def _update_map(self) -> None:
        b = self.bench
        if b is None:
            return
        ix, iy, name = self.map_x.currentIndex(), self.map_y.currentIndex(), self.map_qoi.currentText()

        def plane(theta) -> tuple[float, float]:
            return tuple(float(np.clip((theta[j] - b.bounds[j][0]) / (b.bounds[j][1] - b.bounds[j][0]), 0, 1))
                         for j in (ix, iy))

        grid = b.qoi_plane(name, ix, iy, self.theta()) if name and ix != iy else None
        ok = set(b.rows.tolist())
        runs = [(i, *plane(b.ds.theta[i]), i in ok) for i in range(b.ds.n)]
        self.map.set_data(grid, runs, plane(self.theta()),
                          None if self.pinned is None else plane(self.pinned),
                          (self.map_x.currentText(), self.map_y.currentText()))

    # -- fields -------------------------------------------------------------------------------------------------
    def _update_fields(self) -> None:
        b = self.bench
        if b is None or not b.views:
            return
        view = b.views[self.field_combo.currentText()]
        theta, row = self.theta(), self.nearest_row
        points, warning = b.mesh_points(theta)
        mean, std = b.predict_field(view, theta)
        mode = self.show_combo.currentText()
        data, lo, hi, cmap, title, note = mean, view.lo, view.hi, view.cmap, f"{view.label}: prediction", ""
        if mode == SHOW[1]:
            data, lo, hi, cmap, title = std, 0.0, float(std.max()) or 1.0, "magma", f"{view.label}: GP std"
        elif mode in (SHOW[2], SHOW[3]):
            other = None
            if mode == SHOW[2] and self.pinned is not None:
                other = b.predict_field(view, self.pinned)[0]
            elif mode == SHOW[3] and row is not None:
                other = b.run_field(view, row)
            if other is None:
                note = "pin a baseline first: showing the prediction"
            else:
                data = mean - other
                a = float(np.percentile(np.abs(data), 99.5)) or 1.0
                lo, hi, cmap, title = -a, a, "RdBu_r", f"{view.label}: {mode}"
                note = "difference taken node by node on the morphed mesh (same material point, not same x, y)"
        self._frames = {"main": (points, data, lo, hi, cmap, title), "run": None, "animated": view.animated}
        self.run_canvas.setVisible(self.run_chk.isChecked())
        if self.run_chk.isChecked() and row is not None:
            self._frames["run"] = (b.mesh_points(b.ds.theta[row])[0], b.run_field(view, row), view.lo, view.hi,
                                   view.cmap, f"{view.label}: solver, nearest run (row {row})")
        fit = b.fits.fields[view.source]
        notes = [f"rank {fit.rank} · CV field Q² {fit.cv_metrics['cv_q2']:.3f} · "
                 f"POD truncation {100 * fit.cv_metrics['pod_tail_rel']:.1f} %", note, warning]
        self.field_lbl.setText("   ".join(n for n in notes if n))
        self.play_btn.setEnabled(view.animated)
        self._sync_animation()
        self._draw()

    def _draw(self) -> None:
        for canvas, key in ((self.canvas, "main"), (self.run_canvas, "run")):
            frame = self._frames.get(key)
            if frame is None:
                canvas.clear("")
                continue
            points, data, lo, hi, cmap, title = frame
            if self._frames["animated"]:
                nt = len(data)
                s = self._phase * nt
                k, w = int(s) % nt, s - int(s)
                data = (1.0 - w) * data[k] + w * data[(k + 1) % nt]
                title = f"{title}, phase {self._phase:.2f}"
            canvas.set_field(points, self.bench.cells, data, lo, hi, cmap, title)

    def _sync_animation(self) -> None:
        on = bool(self._frames.get("animated")) and self.play_btn.isChecked() and self.isVisible()
        if on and not self._anim.isActive():
            self._anim.start()
        elif not on:
            self._anim.stop()

    def _tick(self) -> None:
        self._phase = (self._phase + _FRAME_MS / _CYCLE_MS) % 1.0
        self._draw()

    def _on_play(self, on: bool) -> None:
        self.play_btn.setText("⏸ Pause" if on else "▶ Play")
        self._sync_animation()

    def showEvent(self, ev) -> None:  # noqa: N802 - Qt override
        super().showEvent(ev)
        self._sync_animation()

    def hideEvent(self, ev) -> None:  # noqa: N802 - Qt override
        super().hideEvent(ev)
        self._anim.stop()

    def redraw_plots(self) -> None:
        if self.bench is not None:
            self.update_point()
        self.canvas.update()
        self.run_canvas.update()
