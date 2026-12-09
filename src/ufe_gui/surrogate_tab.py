"""Tab 4 (Surrogates and sensitivity): GP/PCE, CV parity, slices, FieldSurrogate, Sobol/HSIC/Morris/FieldSobol."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
from matplotlib.tri import LinearTriInterpolator, Triangulation
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ufe_gui import backend as be
from ufe_gui import backend_analysis as ba
from ufe_gui.canvas import PlotPanel
from ufe_gui.state import AppState
from ufe_gui.theme import plot_colors
from ufe_gui.widgets import ProgressStrip, ResultTable, SliderPanel

__all__ = ["FieldMapPanel", "SurrogateTab"]


class FieldMapPanel(QWidget):
    """Triangulated field viewer for :class:`~ufe_gui.backend.FieldView` dicts (static or animated)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.views: dict[str, be.FieldView] = {}
        self._tri: Triangulation | None = None
        self.view_combo = QComboBox()
        self.view_combo.setMinimumContentsLength(24)
        self.mesh_chk = QCheckBox("mesh")
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.play_btn = QPushButton("▶ Play")
        self.play_btn.setCheckable(True)
        self.frame_lbl = QLabel("")
        self.plot = PlotPanel(figsize=(7, 3.2))
        self._timer = QTimer(self)
        self._timer.setInterval(120)
        self._timer.timeout.connect(self._next_frame)

        top = QHBoxLayout()
        top.addWidget(QLabel("map:"))
        top.addWidget(self.view_combo, 1)
        top.addWidget(self.mesh_chk)
        anim = QHBoxLayout()
        anim.addWidget(self.play_btn)
        anim.addWidget(self.slider, 1)
        anim.addWidget(self.frame_lbl)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(top)
        lay.addWidget(self.plot, 1)
        lay.addLayout(anim)

        self.view_combo.currentIndexChanged.connect(self._on_view)
        self.mesh_chk.toggled.connect(self.redraw)
        self.slider.valueChanged.connect(self.redraw)
        self.play_btn.toggled.connect(self._on_play)
        self._set_anim(False)

    def set_views(
        self,
        views: dict[str, be.FieldView],
        points: np.ndarray | None,
        cells: np.ndarray | None,
    ) -> None:
        self.play_btn.setChecked(False)
        self.views = dict(views)
        self._tri = (Triangulation(points[:, 0], points[:, 1], cells)
                     if points is not None and cells is not None and len(views) else None)
        keep = self.view_combo.currentText()
        self.view_combo.blockSignals(True)
        self.view_combo.clear()
        self.view_combo.addItems(list(self.views))
        if keep in self.views:
            self.view_combo.setCurrentText(keep)
        self.view_combo.blockSignals(False)
        self._on_view()

    def _set_anim(self, on: bool) -> None:
        self.slider.setEnabled(on)
        self.play_btn.setEnabled(on)
        if not on:
            self.frame_lbl.setText("")

    def _on_view(self, *_) -> None:
        v = self.views.get(self.view_combo.currentText())
        anim = v is not None and v.animated
        self._set_anim(anim)
        self.slider.blockSignals(True)
        self.slider.setRange(0, (len(v.values) - 1) if anim else 0)
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self.redraw()

    def _on_play(self, on: bool) -> None:
        self.play_btn.setText("⏸ Pause" if on else "▶ Play")
        (self._timer.start if on else self._timer.stop)()

    def _next_frame(self) -> None:
        n = self.slider.maximum() + 1
        self.slider.setValue((self.slider.value() + 1) % max(n, 1))

    def redraw(self, *_) -> None:
        pl = self.plot
        pl.clear()
        ax = pl.figure.add_subplot(111)
        c = plot_colors()
        v = self.views.get(self.view_combo.currentText())
        if v is None or self._tri is None:
            ax.text(0.5, 0.5, "fit a field surrogate or run Field Sobol to view maps",
                    ha="center", va="center", transform=ax.transAxes, color=c["fg"])
            ax.set_axis_off()
            pl.finish()
            return
        if v.animated:
            k = self.slider.value()
            vals = v.values[k]
            self.frame_lbl.setText(f"{v.frame_labels[k] if v.frame_labels else k} ({k + 1}/{len(v.values)})")
            ref = v.values
        else:
            vals, ref = v.values, v.values
        if v.symmetric:
            lim = float(np.nanpercentile(np.abs(ref), 90)) or 1.0
            vmin, vmax = -lim, lim
        else:
            vmin = float(np.nanmin(ref))
            vmax = float(np.nanpercentile(ref, 99.5))
            if vmax <= vmin:
                vmax = vmin + 1.0
        tpc = ax.tripcolor(self._tri, np.asarray(vals, float), shading="gouraud",
                           cmap=v.cmap, vmin=vmin, vmax=vmax)
        pl.figure._ufe_colorbars.append(pl.figure.colorbar(tpc, ax=ax, fraction=0.03, pad=0.01))
        if self.mesh_chk.isChecked():
            ax.triplot(self._tri, lw=0.2, color=c["fg"], alpha=0.4)
        if v.vector is not None and not v.animated:
            x0, x1 = float(self._tri.x.min()), float(self._tri.x.max())
            y0, y1 = float(self._tri.y.min()), float(self._tri.y.max())
            gx = np.linspace(x0, x1, 160)
            gy = np.linspace(y0, y1, 60)
            X, Y = np.meshgrid(gx, gy)
            U = np.ma.filled(LinearTriInterpolator(self._tri, v.vector[:, 0])(X, Y), np.nan)
            V = np.ma.filled(LinearTriInterpolator(self._tri, v.vector[:, 1])(X, Y), np.nan)
            ax.streamplot(gx, gy, U, V, color="w", linewidth=0.5, density=1.2, arrowsize=0.5)
        ax.set_aspect("equal")
        ax.set_title(v.label, fontsize=9)
        pl.finish()


class SurrogateTab(QWidget):
    """Tab 4: scalar & field surrogates, CV parity, slice explorer, and global sensitivity analysis."""

    log = Signal(str)

    def __init__(self, state: AppState, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.state = state
        self._job: be.ProcessJob | None = None
        self._job_kind: str = ""
        self._pending_jobs: list[tuple[str, be.ProcessJob]] = []
        self._scalar_checks: dict[str, QCheckBox] = {}
        self.scalar_fits: dict[str, ba.ScalarFitResult] = {}
        self.field_fits: dict[str, ba.FieldFitResult] = {}
        self.sens_results: dict[str, dict[str, Any]] = {}

        # ---- Left panel: controls -----------------------------------------------------------------------------
        left = QWidget()
        ll = QVBoxLayout(left)

        # 1. Data & regime selection
        g_data = QGroupBox("Dataset and regime split")
        f_data = QFormLayout(g_data)
        self.ds_info = QLabel("no dataset loaded (run or open one in Tab 3)")
        self.ds_info.setWordWrap(True)
        self.outputs_box = QWidget()
        self.outputs_lay = QHBoxLayout(self.outputs_box)
        self.outputs_lay.setContentsMargins(0, 0, 0, 0)
        self.regime_chk = QCheckBox("split by column:")
        self.regime_col = QComboBox()
        self.regime_col.setEnabled(False)
        self.regime_thr = QDoubleSpinBox()
        self.regime_thr.setRange(-1e6, 1e6)
        self.regime_thr.setDecimals(4)
        self.regime_thr.setValue(0.0)
        self.regime_thr.setEnabled(False)
        reg_row = QWidget()
        rrl = QHBoxLayout(reg_row)
        rrl.setContentsMargins(0, 0, 0, 0)
        rrl.addWidget(self.regime_chk)
        rrl.addWidget(self.regime_col, 1)
        rrl.addWidget(QLabel("thr:"))
        rrl.addWidget(self.regime_thr)
        f_data.addRow("dataset", self.ds_info)
        f_data.addRow("scalars", self.outputs_box)
        f_data.addRow("regime", reg_row)

        # 2. Scalar surrogate controls
        g_sc = QGroupBox("Scalar surrogate")
        f_sc = QFormLayout(g_sc)
        self.surr_kind = QComboBox()
        self.surr_kind.addItem("GaussianProcess", "gp")
        self.surr_kind.addItem("PolynomialChaos", "pce")
        self.gp_kernel = QComboBox()
        self.gp_kernel.addItems(["matern52", "matern32", "rbf"])
        self.gp_noise = QComboBox()
        self.gp_noise.addItem("0 (interpolating)", "0")
        self.gp_noise.addItem("learn", "learn")
        self.gp_shared = QCheckBox("shared kernel")
        self.gp_shared.setChecked(False)
        self.gp_shared.setToolTip(
            "Off (default): independent GP per output. On: pools one kernel and amplitude across outputs."
        )
        self.gp_restarts = QSpinBox()
        self.gp_restarts.setRange(1, 20)
        self.gp_restarts.setValue(2)
        self.pce_degree = QSpinBox()
        self.pce_degree.setRange(1, 12)
        self.pce_degree.setValue(4)
        self.pce_q = QDoubleSpinBox()
        self.pce_q.setRange(0.2, 1.0)
        self.pce_q.setSingleStep(0.1)
        self.pce_q.setValue(1.0)
        self.pce_method = QComboBox()
        self.pce_method.addItems(["ls", "lars", "omp"])
        self.cv_method = QComboBox()
        self.cv_method.addItems(["kfold", "loo"])
        self.cv_k = QSpinBox()
        self.cv_k.setRange(2, 20)
        self.cv_k.setValue(5)
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 1_000_000)
        self.seed_spin.setValue(0)
        self.fit_scalar_btn = QPushButton("Fit scalar surrogate  ▶")
        self.fit_scalar_btn.setStyleSheet("font-weight: bold;")
        f_sc.addRow("type", self.surr_kind)
        f_sc.addRow("GP kernel", self.gp_kernel)
        f_sc.addRow("GP noise", self.gp_noise)
        f_sc.addRow("", self.gp_shared)
        f_sc.addRow("GP restarts", self.gp_restarts)
        f_sc.addRow("PCE degree", self.pce_degree)
        f_sc.addRow("PCE q", self.pce_q)
        f_sc.addRow("PCE method", self.pce_method)
        f_sc.addRow("CV method", self.cv_method)
        f_sc.addRow("CV folds k", self.cv_k)
        f_sc.addRow("seed", self.seed_spin)
        f_sc.addRow(self.fit_scalar_btn)

        # 3. Field surrogate controls
        g_fl = QGroupBox("Field surrogate (POD + GP)")
        f_fl = QFormLayout(g_fl)
        self.field_combo = QComboBox()
        self.field_rank = QSpinBox()
        self.field_rank.setRange(1, 64)
        self.field_rank.setValue(6)
        self.field_use_energy = QCheckBox("by energy:")
        self.field_energy = QDoubleSpinBox()
        self.field_energy.setRange(0.5, 0.9999)
        self.field_energy.setDecimals(4)
        self.field_energy.setSingleStep(0.01)
        self.field_energy.setValue(0.995)
        self.field_energy.setEnabled(False)
        en_row = QWidget()
        erl = QHBoxLayout(en_row)
        erl.setContentsMargins(0, 0, 0, 0)
        erl.addWidget(self.field_use_energy)
        erl.addWidget(self.field_energy, 1)
        self.fit_field_btn = QPushButton("Fit field surrogate  ▶")
        f_fl.addRow("field", self.field_combo)
        f_fl.addRow("rank", self.field_rank)
        f_fl.addRow("", en_row)
        f_fl.addRow(self.fit_field_btn)

        # 4. Sensitivity controls
        g_sens = QGroupBox("Sensitivity analysis")
        f_sens = QFormLayout(g_sens)
        self.sobol_n = QSpinBox()
        self.sobol_n.setRange(64, 65536)
        self.sobol_n.setSingleStep(256)
        self.sobol_n.setValue(4096)
        self.sobol_boot = QSpinBox()
        self.sobol_boot.setRange(0, 1000)
        self.sobol_boot.setValue(100)
        self.hsic_perm = QSpinBox()
        self.hsic_perm.setRange(20, 2000)
        self.hsic_perm.setValue(200)
        self.morris_r = QSpinBox()
        self.morris_r.setRange(2, 200)
        self.morris_r.setValue(12)
        self.fsobol_n = QSpinBox()
        self.fsobol_n.setRange(64, 8192)
        self.fsobol_n.setValue(512)
        s_btns1 = QHBoxLayout()
        self.sobol_gp_btn = QPushButton("Sobol (GP)")
        self.sobol_pce_btn = QPushButton("PCE Sobol")
        s_btns1.addWidget(self.sobol_gp_btn)
        s_btns1.addWidget(self.sobol_pce_btn)
        s_btns2 = QHBoxLayout()
        self.hsic_btn = QPushButton("HSIC")
        self.morris_btn = QPushButton("Morris")
        self.fsobol_btn = QPushButton("Field Sobol")
        s_btns2.addWidget(self.hsic_btn)
        s_btns2.addWidget(self.morris_btn)
        s_btns2.addWidget(self.fsobol_btn)
        f_sens.addRow("Sobol N", self.sobol_n)
        f_sens.addRow("bootstrap", self.sobol_boot)
        f_sens.addRow("HSIC perms", self.hsic_perm)
        f_sens.addRow("Morris r", self.morris_r)
        f_sens.addRow("Field Sobol N", self.fsobol_n)
        f_sens.addRow(s_btns1)
        f_sens.addRow(s_btns2)

        # 5. Persistence buttons
        g_io = QGroupBox("Analysis persistence (JSON, no pickles)")
        io_lay = QHBoxLayout(g_io)
        self.save_btn = QPushButton("Save analysis…")
        self.load_btn = QPushButton("Load analysis…")
        io_lay.addWidget(self.save_btn)
        io_lay.addWidget(self.load_btn)

        for g in (g_data, g_sc, g_fl, g_sens, g_io):
            ll.addWidget(g)
        ll.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidget(left)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(380)

        # ---- Right panel: progress strip + result sub-tabs ----------------------------------------------------
        right = QWidget()
        rl = QVBoxLayout(right)
        self.strip = ProgressStrip("Fit scalar  ▶", "Stop  ■")
        rl.addWidget(self.strip)

        # Active surrogate selector bar
        sel_bar = QHBoxLayout()
        self.active_fit_combo = QComboBox()
        self.active_out_combo = QComboBox()
        self.fit_meta_lbl = QLabel("no surrogate fitted yet")
        sel_bar.addWidget(QLabel("surrogate:"))
        sel_bar.addWidget(self.active_fit_combo)
        sel_bar.addWidget(QLabel("output:"))
        sel_bar.addWidget(self.active_out_combo)
        sel_bar.addWidget(self.fit_meta_lbl, 1)
        rl.addLayout(sel_bar)

        self.right_tabs = QTabWidget()

        # Sub-tab 1: CV metrics & parity
        cv_page = QWidget()
        cvl = QVBoxLayout(cv_page)
        self.cv_table = ResultTable(["Output", "Q2", "NRMSE", "90% coverage", "Rows used"])
        self.cv_table.setMaximumHeight(160)
        self.parity_plot = PlotPanel(figsize=(7, 4))
        cvl.addWidget(self.cv_table)
        cvl.addWidget(self.parity_plot, 1)
        self.right_tabs.addTab(cv_page, "CV and parity")

        # Sub-tab 2: Slice explorer
        sl_page = QWidget()
        sll = QVBoxLayout(sl_page)
        self.slider_panel = SliderPanel()
        self.slice_pred_lbl = QLabel("fit a scalar surrogate to explore 1-D slices")
        self.slice_pred_lbl.setWordWrap(True)
        self.slice_plot = PlotPanel(figsize=(8, 4.2))
        sll.addWidget(self.slider_panel)
        sll.addWidget(self.slice_pred_lbl)
        sll.addWidget(self.slice_plot, 1)
        self.right_tabs.addTab(sl_page, "Slice explorer")

        # Sub-tab 3: Field surrogate
        fl_page = QWidget()
        fll = QVBoxLayout(fl_page)
        self.field_meta_lbl = QLabel("fit a field surrogate to view POD energy curve and predicted fields")
        self.field_meta_lbl.setWordWrap(True)
        fl_split = QSplitter(Qt.Orientation.Vertical)
        self.energy_plot = PlotPanel(figsize=(7, 2.4))
        self.field_viewer = FieldMapPanel()
        fl_split.addWidget(self.energy_plot)
        fl_split.addWidget(self.field_viewer)
        fl_split.setSizes([200, 380])
        fll.addWidget(self.field_meta_lbl)
        fll.addWidget(fl_split, 1)
        self.right_tabs.addTab(fl_page, "Field surrogate")

        # Sub-tab 4: Sensitivity
        sens_page = QWidget()
        sensl = QVBoxLayout(sens_page)
        self.sens_meta_lbl = QLabel("run Sobol / PCE Sobol / HSIC / Morris / Field Sobol")
        self.sens_meta_lbl.setWordWrap(True)
        self.sens_tabs = QTabWidget()
        self.sobol_plot = PlotPanel(figsize=(7, 4))
        self.hsic_table = ResultTable(["Parameter", "HSIC (norm)", "p-value"])
        self.morris_plot = PlotPanel(figsize=(7, 4))
        fsob_page = QWidget()
        fsbl = QVBoxLayout(fsob_page)
        self.fsob_bar_plot = PlotPanel(figsize=(7, 2.2))
        self.fsob_map_viewer = FieldMapPanel()
        fsbl.addWidget(self.fsob_bar_plot)
        fsbl.addWidget(self.fsob_map_viewer, 1)
        self.sens_tabs.addTab(self.sobol_plot, "Sobol (GP / PCE)")
        self.sens_tabs.addTab(self.hsic_table, "HSIC")
        self.sens_tabs.addTab(self.morris_plot, "Morris")
        self.sens_tabs.addTab(fsob_page, "Field Sobol")
        sensl.addWidget(self.sens_meta_lbl)
        sensl.addWidget(self.sens_tabs, 1)
        self.right_tabs.addTab(sens_page, "Sensitivity")

        rl.addWidget(self.right_tabs, 1)

        split = QSplitter()
        split.addWidget(scroll)
        split.addWidget(right)
        split.setStretchFactor(1, 1)
        lay = QVBoxLayout(self)
        lay.addWidget(split)

        # ---- Wiring -------------------------------------------------------------------------------------------
        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(120)
        self._poll_timer.timeout.connect(self._poll)

        self.state.dataset_changed.connect(self._on_dataset_changed)
        self.regime_chk.toggled.connect(self._on_regime_toggled)
        self.surr_kind.currentIndexChanged.connect(self._on_surr_kind_changed)
        self.cv_method.currentTextChanged.connect(lambda t: self.cv_k.setEnabled(t == "kfold"))
        self.field_use_energy.toggled.connect(self._on_field_mode_toggled)

        self.fit_scalar_btn.clicked.connect(self.fit_scalar)
        self.strip.start_clicked.connect(self.fit_scalar)
        self.strip.stop_clicked.connect(self.stop)
        self.fit_field_btn.clicked.connect(self.fit_field)
        self.sobol_gp_btn.clicked.connect(self.run_sobol_gp)
        self.sobol_pce_btn.clicked.connect(self.run_pce_sobol)
        self.hsic_btn.clicked.connect(self.run_hsic)
        self.morris_btn.clicked.connect(self.run_morris)
        self.fsobol_btn.clicked.connect(self.run_field_sobol)
        self.save_btn.clicked.connect(self._save_dialog)
        self.load_btn.clicked.connect(self._load_dialog)

        self.active_fit_combo.currentIndexChanged.connect(self._on_active_fit_changed)
        self.active_out_combo.currentIndexChanged.connect(self._on_active_out_changed)
        self.slider_panel.values_changed.connect(self._on_sliders_changed)

        self._on_surr_kind_changed()
        self._on_dataset_changed(self.state.dataset)

    # ---- Dataset sync -----------------------------------------------------------------------------------------
    def _on_dataset_changed(self, ds: Any) -> None:
        while self.outputs_lay.count():
            item = self.outputs_lay.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        self._scalar_checks = {}
        self.regime_col.clear()
        self.field_combo.clear()

        if ds is None or ds.n == 0:
            self.ds_info.setText("no dataset loaded (run or open one in Tab 3)")
            return

        n_ok = int(ds.valid().sum())
        fails = ds.failures()
        fail_str = ", ".join(f"{k}={v}" for k, v in fails.items()) if fails else "none"
        h = str(ds.meta.get("config_hash", ""))[:16] or "-"
        self.ds_info.setText(f"{n_ok}/{ds.n} OK | failures: {fail_str} | hash: {h}")

        for s in ds.scalar_names:
            cb = QCheckBox(s)
            cb.setChecked(True)
            self.outputs_lay.addWidget(cb)
            self._scalar_checks[s] = cb
        self.outputs_lay.addStretch(1)

        self.regime_col.addItems(list(ds.scalar_names))
        for preferred in ("stable", "lambda1_re"):
            if preferred in ds.scalar_names:
                self.regime_col.setCurrentText(preferred)
                break

        self.field_combo.addItems(list(ds.field_specs))
        self.fit_field_btn.setEnabled(bool(ds.field_specs))

        # Populate SliderPanel from space
        params = []
        for p in ds.space.params:
            lo, hi = float(p.dist.ppf(0.0)), float(p.dist.ppf(1.0))
            if not np.isfinite(lo):
                lo = float(p.dist.ppf(0.01))
            if not np.isfinite(hi):
                hi = float(p.dist.ppf(0.99))
            nom = float(p.nominal) if p.nominal is not None else 0.5 * (lo + hi)
            params.append((p.name, lo, hi, nom, p.unit))
        self.slider_panel.set_params(params)

    def _on_regime_toggled(self, on: bool) -> None:
        self.regime_col.setEnabled(on)
        self.regime_thr.setEnabled(on)

    def _on_surr_kind_changed(self, *_) -> None:
        is_gp = self.surr_kind.currentData() == "gp"
        for w in (self.gp_kernel, self.gp_noise, self.gp_shared, self.gp_restarts):
            w.setEnabled(is_gp)
        for w in (self.pce_degree, self.pce_q, self.pce_method):
            w.setEnabled(not is_gp)

    def _on_field_mode_toggled(self, by_energy: bool) -> None:
        self.field_energy.setEnabled(by_energy)
        self.field_rank.setEnabled(not by_energy)

    def selected_scalars(self) -> list[str]:
        return [k for k, cb in self._scalar_checks.items() if cb.isChecked()]

    def scalar_config(self) -> dict[str, Any]:
        kind = self.surr_kind.currentData()
        cfg: dict[str, Any] = {
            "kind": kind,
            "outputs": self.selected_scalars(),
            "cv_method": self.cv_method.currentText(),
            "k": int(self.cv_k.value()),
            "cv_seed": int(self.seed_spin.value()),
            "seed": int(self.seed_spin.value()),
        }
        if kind == "gp":
            cfg.update(
                kernel=self.gp_kernel.currentText(),
                noise_variance="learn" if self.gp_noise.currentData() == "learn" else 0.0,
                shared_kernel=self.gp_shared.isChecked(),
                n_restarts=int(self.gp_restarts.value()),
            )
        else:
            cfg.update(
                degree=int(self.pce_degree.value()),
                q=float(self.pce_q.value()),
                method=self.pce_method.currentText(),
            )
        return cfg

    # ---- Job runner -------------------------------------------------------------------------------------------
    @property
    def running(self) -> bool:
        return self._job is not None and self._job.state == "running"

    def _launch_jobs(self, jobs: list[tuple[str, be.ProcessJob]], label: str) -> bool:
        if self.running:
            self.log.emit("an analysis job is already running")
            return False
        self._pending_jobs = list(jobs)
        self._start_next_job(label)
        return True

    def _start_next_job(self, label: str = "") -> None:
        if not self._pending_jobs:
            return
        kind, job = self._pending_jobs.pop(0)
        self._job_kind = kind
        self._job = job.start()
        self.strip.set_running(True, busy=True)
        self.strip.set_status("RUNNING", "warn", label or kind)
        self._poll_timer.start()

    def stop(self) -> None:
        self._pending_jobs.clear()
        if self._job is not None and self._job.state == "running":
            self._job.cancel()
            self._poll_timer.stop()
            self.strip.set_running(False)
            self.strip.set_status("CANCELLED", "warn", f"{self._job_kind} cancelled")
            self.log.emit(f"analysis job cancelled ({self._job_kind})")

    def _poll(self) -> None:
        job = self._job
        if job is None:
            self._poll_timer.stop()
            return
        job.poll()
        if job.state == "running":
            self.strip.set_status("RUNNING", "warn", f"{self._job_kind} ({job.elapsed:.1f} s)")
            return
        self._poll_timer.stop()
        self._on_job_finished(self._job_kind, job)
        if self._pending_jobs and job.state == "done":
            self._start_next_job()
        else:
            self._pending_jobs.clear()
            self.strip.set_running(False)

    def _on_job_finished(self, kind: str, job: be.ProcessJob) -> None:
        if job.state != "done":
            last = job.error.strip().splitlines()[-1] if job.error else job.state
            self.strip.set_status(job.state.upper(), "bad", last)
            self.log.emit(f"analysis {kind} {job.state}:\n{job.error}")
            QMessageBox.warning(self, f"Analysis ({kind})", last)
            return

        res = job.result
        self.strip.set_fraction(1.0)
        if kind.startswith("scalar:"):
            key = kind.split(":", 1)[1]
            self.scalar_fits[key] = res
            self.state.set_surrogate(key, res)
            self._refresh_fit_combos(select=key)
            self.strip.set_status(
                "DONE", "ok",
                f"{key}: {res.n_used}/{res.n_total} rows in {res.wall:.2f} s (hash {res.config_hash})",
            )
            self.log.emit(f"fitted scalar surrogate {key} ({res.n_used}/{res.n_total} rows, {res.wall:.2f} s)")
            self.right_tabs.setCurrentIndex(0)
        elif kind.startswith("field:"):
            key = kind.split(":", 1)[1]
            self.field_fits[key] = res
            self.state.set_surrogate(f"field:{key}", res)
            self._display_field_fit(res)
            self.strip.set_status(
                "DONE", "ok",
                f"field {key}: Q2={res.cv_metrics['cv_q2']:.4f}, rank={res.rank} ({res.wall:.2f} s)",
            )
            self.log.emit(f"fitted field surrogate {key}: CV Q2={res.cv_metrics['cv_q2']:.4f}, rank={res.rank}")
            self.right_tabs.setCurrentIndex(2)
        elif kind.startswith("sens:"):
            mname = kind.split(":", 1)[1]
            self.sens_results[mname] = res
            self.state.set_result(f"sensitivity:{mname}", res)
            self._display_sensitivity(mname, res)
            self.strip.set_status("DONE", "ok", f"{mname} in {res['wall']:.2f} s")
            self.log.emit(f"sensitivity {mname} finished in {res['wall']:.2f} s")
            self.right_tabs.setCurrentIndex(3)

    # ---- Actions ----------------------------------------------------------------------------------------------
    def fit_scalar(self) -> bool:
        ds = self.state.dataset
        if ds is None or ds.n == 0:
            QMessageBox.information(self, "Fit scalar surrogate", "Load or run a dataset in Tab 3 first.")
            return False
        cfg = self.scalar_config()
        if not cfg["outputs"]:
            QMessageBox.warning(self, "Fit scalar surrogate", "Select at least one scalar output.")
            return False
        if self.regime_chk.isChecked():
            col = self.regime_col.currentText()
            try:
                parts = ba.split_dataset_by_regime(ds, col, threshold=float(self.regime_thr.value()))
            except Exception as e:  # noqa: BLE001
                QMessageBox.warning(self, "Regime split", str(e))
                return False
            jobs = []
            for label, sub in parts.items():
                if int(sub.valid().sum()) >= 4:
                    jobs.append((f"scalar:{cfg['kind']} [{label}]", ba.FitScalarJob(sub, cfg, regime_label=label)))
            if not jobs:
                QMessageBox.warning(self, "Regime split", "Neither regime has >= 4 valid rows.")
                return False
            return self._launch_jobs(jobs, f"fitting {len(jobs)} regime surrogates")
        key = cfg["kind"]
        return self._launch_jobs([(f"scalar:{key}", ba.FitScalarJob(ds, cfg))], f"fitting {key}")

    def fit_field(self) -> bool:
        ds = self.state.dataset
        if ds is None or not ds.field_specs:
            QMessageBox.information(self, "Fit field surrogate", "Active dataset has no fields.")
            return False
        fname = self.field_combo.currentText()
        cfg: dict[str, Any] = {
            "field_name": fname,
            "kernel": self.gp_kernel.currentText(),
            "noise_variance": "learn" if self.gp_noise.currentData() == "learn" else 0.0,
            "shared_kernel": self.gp_shared.isChecked(),
            "n_restarts": int(self.gp_restarts.value()),
            "k": int(self.cv_k.value()),
            "cv_seed": int(self.seed_spin.value()),
            "seed": int(self.seed_spin.value()),
        }
        if self.field_use_energy.isChecked():
            cfg["energy"] = float(self.field_energy.value())
        else:
            cfg["rank"] = int(self.field_rank.value())
        return self._launch_jobs(
            [(f"field:{fname}", ba.FitFieldJob(ds, cfg, model_cfg=self.state.model_config))],
            f"fitting field surrogate ({fname})",
        )

    def _current_scalar_fit(self) -> ba.ScalarFitResult | None:
        return self.scalar_fits.get(self.active_fit_combo.currentText())

    def run_sobol_gp(self) -> bool:
        fit = self._current_scalar_fit()
        if fit is None:
            QMessageBox.information(self, "Sobol (GP)", "Fit a scalar surrogate first.")
            return False
        return self._launch_jobs([(
            "sens:sobol_gp",
            ba.SensitivityJob({
                "method": "sobol_gp",
                "fit": fit,
                "N": int(self.sobol_n.value()),
                "n_boot": int(self.sobol_boot.value()),
                "seed": int(self.seed_spin.value()),
            }),
        )], "Sobol (GP)")

    def run_pce_sobol(self) -> bool:
        ds = self.state.dataset
        outs = self.selected_scalars()
        if ds is None or not outs:
            QMessageBox.information(self, "PCE Sobol", "Load a dataset and select scalar outputs.")
            return False
        return self._launch_jobs([(
            "sens:pce_sobol",
            ba.SensitivityJob({
                "method": "pce_sobol",
                "dataset": ds,
                "outputs": outs,
                "degree": int(self.pce_degree.value()),
                "q": float(self.pce_q.value()),
                "pce_method": self.pce_method.currentText(),
            }),
        )], "PCE Sobol")

    def run_hsic(self) -> bool:
        ds = self.state.dataset
        outs = self.selected_scalars()
        if ds is None or not outs:
            QMessageBox.information(self, "HSIC", "Load a dataset and select scalar outputs.")
            return False
        return self._launch_jobs([(
            "sens:hsic",
            ba.SensitivityJob({
                "method": "hsic",
                "dataset": ds,
                "outputs": outs,
                "n_perm": int(self.hsic_perm.value()),
                "seed": int(self.seed_spin.value()),
            }),
        )], "HSIC")

    def run_morris(self) -> bool:
        fit = self._current_scalar_fit()
        ds = self.state.dataset
        if fit is None and ds is None:
            QMessageBox.information(self, "Morris", "Fit a scalar surrogate or load a Morris dataset first.")
            return False
        return self._launch_jobs([(
            "sens:morris",
            ba.SensitivityJob({
                "method": "morris",
                "fit": fit,
                "dataset": ds,
                "outputs": fit.outputs if fit is not None else self.selected_scalars(),
                "r": int(self.morris_r.value()),
                "levels": 4,
                "seed": int(self.seed_spin.value()),
                "from_dataset": fit is None,
            }),
        )], "Morris")

    def run_field_sobol(self) -> bool:
        fname = self.field_combo.currentText()
        ff = self.field_fits.get(fname) or (next(iter(self.field_fits.values())) if self.field_fits else None)
        if ff is None:
            QMessageBox.information(self, "Field Sobol", "Fit a field surrogate first.")
            return False
        return self._launch_jobs([(
            "sens:field_sobol",
            ba.SensitivityJob({
                "method": "field_sobol",
                "field_fit": ff,
                "N": int(self.fsobol_n.value()),
                "seed": int(self.seed_spin.value()),
            }),
        )], f"Field Sobol ({ff.field_name})")

    # ---- Display updates --------------------------------------------------------------------------------------
    def _refresh_fit_combos(self, select: str | None = None) -> None:
        self.active_fit_combo.blockSignals(True)
        self.active_fit_combo.clear()
        self.active_fit_combo.addItems(list(self.scalar_fits))
        if select and select in self.scalar_fits:
            self.active_fit_combo.setCurrentText(select)
        self.active_fit_combo.blockSignals(False)
        self._on_active_fit_changed()

    def _on_active_fit_changed(self, *_) -> None:
        fit = self._current_scalar_fit()
        self.active_out_combo.blockSignals(True)
        self.active_out_combo.clear()
        if fit is not None:
            self.active_out_combo.addItems(fit.outputs)
        self.active_out_combo.blockSignals(False)
        self._display_scalar_fit(fit)

    def _on_active_out_changed(self, *_) -> None:
        fit = self._current_scalar_fit()
        self._draw_parity(fit)
        self._update_slices()
        self._draw_sobol()

    def _display_scalar_fit(self, fit: ba.ScalarFitResult | None) -> None:
        if fit is None:
            self.fit_meta_lbl.setText("no surrogate fitted yet")
            self.cv_table.set_rows([])
            self._draw_parity(None)
            return
        fail_str = ", ".join(f"{k}={v}" for k, v in fit.failures.items()) if fit.failures else "none"
        c = plot_colors()
        txt = (
            f"hash {fit.config_hash} | {fit.n_used}/{fit.n_total} rows (dropped {fit.n_dropped}: {fail_str}) | "
            f"wall {fit.wall:.2f} s"
        )
        if fit.warnings:
            txt += f"<br><span style='color:{c['warn']}'>Warning: {'; '.join(fit.warnings)}</span>"
        self.fit_meta_lbl.setText(txt)
        rows = []
        colors: dict[tuple[int, int], str] = {}
        for i, name in enumerate(fit.outputs):
            m = fit.cv_metrics[name]
            cov = f"{m['coverage']:.3f}" if np.isfinite(m["coverage"]) else "-"
            rows.append((name, f"{m['q2']:.5f}", f"{m['nrmse']:.5f}", cov, f"{fit.n_used}/{fit.n_total}"))
            colors[(i, 1)] = m["light"]
        self.cv_table.set_rows(rows, colors=colors)
        self._draw_parity(fit)
        self._update_slices()

    def _draw_parity(self, fit: ba.ScalarFitResult | None) -> None:
        pl = self.parity_plot
        pl.clear()
        ax = pl.figure.add_subplot(111)
        c = plot_colors()
        out_name = self.active_out_combo.currentText()
        if fit is None or out_name not in fit.cv_parity:
            ax.text(0.5, 0.5, "fit a scalar surrogate to view cross-validation parity",
                    ha="center", va="center", transform=ax.transAxes, color=c["fg"])
            ax.set_axis_off()
            pl.finish()
            return
        p = fit.cv_parity[out_name]
        yt, yp, ys, fold = p["y_true"], p["y_pred"], p["y_std"], p["fold"]
        lo, hi = float(np.nanmin([yt.min(), yp.min()])), float(np.nanmax([yt.max(), yp.max()]))
        ax.plot([lo, hi], [lo, hi], "--", color=c["fg"], lw=0.9, alpha=0.6)
        has_std = np.any(np.isfinite(ys))
        for f in np.unique(fold):
            m = fold == f
            if has_std:
                ax.errorbar(yt[m], yp[m], yerr=2.0 * ys[m], fmt="o", ms=4, elinewidth=0.7,
                            capsize=2, alpha=0.8, label=f"fold {int(f)}")
            else:
                ax.scatter(yt[m], yp[m], s=20, alpha=0.8, label=f"fold {int(f)}")
        met = fit.cv_metrics[out_name]
        ax.set_xlabel(f"true {out_name}")
        ax.set_ylabel(f"CV predicted {out_name}")
        ax.set_title(f"{out_name} — Q2 = {met['q2']:.4f}, NRMSE = {met['nrmse']:.4f} ({fit.regime_label})", fontsize=9)
        ax.grid(True, color=c["grid"], lw=0.4)
        if len(np.unique(fold)) <= 8:
            ax.legend(frameon=False, fontsize=7, ncol=2)
        pl.finish()

    def _on_sliders_changed(self, _vals: dict[str, float]) -> None:
        self._update_slices()
        self._update_field_prediction()

    def _update_slices(self) -> None:
        fit = self._current_scalar_fit()
        pl = self.slice_plot
        pl.clear()
        c = plot_colors()
        if fit is None or not self.slider_panel.values():
            ax = pl.figure.add_subplot(111)
            ax.text(0.5, 0.5, "fit a scalar surrogate to explore 1-D slices",
                    ha="center", va="center", transform=ax.transAxes, color=c["fg"])
            ax.set_axis_off()
            pl.finish()
            return
        th = self.slider_panel.vector()
        if len(th) != fit.space.d:
            return
        oi = max(0, self.active_out_combo.currentIndex())
        res = ba.predict_point_and_slices(fit, th, output_index=oi, n_grid=50)
        parts = []
        for nm in fit.outputs:
            mu, sd = res["point_mean"][nm], res["point_std"][nm]
            parts.append(f"<b>{nm}</b> = {mu:.5g}" + (f" ± {2 * sd:.3g} (2σ)" if np.isfinite(sd) else ""))
        self.slice_pred_lbl.setText(" &nbsp;|&nbsp; ".join(parts))

        slices = res["slices"]
        d = len(slices)
        ncols = min(d, 3)
        nrows = int(np.ceil(d / ncols))
        axs = pl.figure.subplots(nrows, ncols, squeeze=False).ravel()
        out_name = fit.outputs[oi]
        for idx, sl in enumerate(slices):
            ax = axs[idx]
            ax.plot(sl["x"], sl["mean"], color=c["highlight"], lw=1.4)
            if np.any(np.isfinite(sl["std"])):
                ax.fill_between(sl["x"], sl["mean"] - 2 * sl["std"], sl["mean"] + 2 * sl["std"],
                                color=c["highlight"], alpha=0.2)
            if len(sl["x_train"]):
                ax.scatter(sl["x_train"], sl["y_train"], s=14, color=c["fg"], alpha=0.6)
            ax.axvline(sl["x_current"], color=c["warn"], ls="--", lw=0.9)
            ax.set_xlabel(sl["name"], fontsize=8)
            if idx % ncols == 0:
                ax.set_ylabel(out_name, fontsize=8)
            ax.grid(True, color=c["grid"], lw=0.4)
        for idx in range(d, len(axs)):
            axs[idx].set_visible(False)
        pl.finish()

    def _display_field_fit(self, ff: ba.FieldFitResult) -> None:
        b = ff.error_budget
        self.field_meta_lbl.setText(
            f"field <b>{ff.field_name}</b> | hash {ff.config_hash} | rank {ff.rank} | "
            f"CV Q2 = {ff.cv_metrics['cv_q2']:.4f} | rel error budget: trunc {b['relative_truncation']:.4f}, "
            f"regr {b['relative_regression']:.4f}, total {b['relative_total']:.4f} | "
            f"{ff.n_used}/{ff.n_total} rows"
        )
        pl = self.energy_plot
        pl.clear()
        ax = pl.figure.add_subplot(111)
        c = plot_colors()
        ec = ff.energy_curve
        modes = np.arange(1, len(ec) + 1)
        ax.plot(modes, ec, "o-", ms=3, color=c["highlight"])
        ax.axvline(ff.rank, color=c["warn"], ls="--", lw=1.0, label=f"rank = {ff.rank}")
        ax.set_xlabel("POD mode")
        ax.set_ylabel("cumulative energy")
        ax.set_ylim(0.0, 1.02)
        ax.set_title(f"{ff.field_name} POD cumulative energy", fontsize=9)
        ax.grid(True, color=c["grid"], lw=0.4)
        ax.legend(frameon=False, fontsize=8)
        pl.finish()
        self._update_field_prediction()

    def _update_field_prediction(self) -> None:
        if not self.field_fits:
            return
        fname = self.field_combo.currentText()
        ff = self.field_fits.get(fname) or next(iter(self.field_fits.values()))
        th = self.slider_panel.vector()
        if len(th) != ff.space.d:
            return
        pred = ba.predict_field_at_point(ff, th)
        views = ba.field_views_from_prediction(ff.field_name, pred["mean"], pred["std"], ff.surrogate.spec)
        self.field_viewer.set_views(views, ff.points, ff.cells)

    def _display_sensitivity(self, mname: str, res: dict[str, Any]) -> None:
        fail_str = ", ".join(f"{k}={v}" for k, v in res.get("failures", {}).items()) or "none"
        self.sens_meta_lbl.setText(
            f"latest: <b>{mname}</b> | rows {res['n_used']}/{res['n_total']} "
            f"(dropped {res['n_dropped']}: {fail_str}) | wall {res['wall']:.2f} s"
        )
        if mname in ("sobol_gp", "pce_sobol"):
            self._draw_sobol()
            self.sens_tabs.setCurrentIndex(0)
        elif mname == "hsic":
            oi = 0
            out_name = self.active_out_combo.currentText()
            if out_name in res["outputs"]:
                oi = res["outputs"].index(out_name)
            rows = []
            colors: dict[tuple[int, int], str] = {}
            for i, nm in enumerate(res["names"]):
                pv = float(res["p_value"][i, oi])
                rows.append((nm, f"{float(res['normalised'][i, oi]):.4f}", f"{pv:.4g}"))
                colors[(i, 2)] = "ok" if pv < 0.05 else "fg"
            self.hsic_table.set_rows(rows, colors=colors)
            self.sens_tabs.setCurrentIndex(1)
        elif mname == "morris":
            self._draw_morris(res)
            self.sens_tabs.setCurrentIndex(2)
        elif mname == "field_sobol":
            self._draw_field_sobol(res)
            self.sens_tabs.setCurrentIndex(3)

    def _draw_sobol(self) -> None:
        pl = self.sobol_plot
        pl.clear()
        ax = pl.figure.add_subplot(111)
        c = plot_colors()
        gp_r = self.sens_results.get("sobol_gp")
        pce_r = self.sens_results.get("pce_sobol")
        if gp_r is None and pce_r is None:
            ax.text(0.5, 0.5, "run Sobol (GP) or PCE Sobol to plot indices",
                    ha="center", va="center", transform=ax.transAxes, color=c["fg"])
            ax.set_axis_off()
            pl.finish()
            return
        ref = gp_r or pce_r
        names = ref["names"]
        out_name = self.active_out_combo.currentText()
        if out_name not in ref["outputs"]:
            out_name = ref["outputs"][0]
        x = np.arange(len(names))
        w = 0.2 if (gp_r and pce_r) else 0.35

        if gp_r is not None and out_name in gp_r["outputs"]:
            j = gp_r["outputs"].index(out_name)
            s1, st = gp_r["S1"][:, j], gp_r["ST"][:, j]
            err1 = errt = None
            if gp_r.get("S1_ci") is not None:
                c1 = gp_r["S1_ci"][:, :, j] if gp_r["S1_ci"].ndim == 3 else gp_r["S1_ci"]
                ct = gp_r["ST_ci"][:, :, j] if gp_r["ST_ci"].ndim == 3 else gp_r["ST_ci"]
                err1 = np.vstack([np.maximum(s1 - c1[0], 0.0), np.maximum(c1[1] - s1, 0.0)])
                errt = np.vstack([np.maximum(st - ct[0], 0.0), np.maximum(ct[1] - st, 0.0)])
            off = -1.5 * w if pce_r else -0.5 * w
            ax.bar(x + off, s1, w, yerr=err1, capsize=2, label="S1 (GP)")
            ax.bar(x + off + w, st, w, yerr=errt, capsize=2, label="ST (GP)")
        if pce_r is not None and out_name in pce_r["outputs"]:
            j = pce_r["outputs"].index(out_name)
            off = 0.5 * w if gp_r else -0.5 * w
            ax.bar(x + off, pce_r["S1"][:, j], w, alpha=0.8, label="S1 (PCE)")
            ax.bar(x + off + w, pce_r["ST"][:, j], w, alpha=0.8, label="ST (PCE)")
        ax.set_xticks(x)
        ax.set_xticklabels(names)
        ax.set_ylim(0.0, 1.1)
        ax.set_ylabel("Sobol index")
        ax.set_title(f"Sobol indices — {out_name}", fontsize=9)
        ax.grid(True, axis="y", color=c["grid"], lw=0.4)
        ax.legend(frameon=False, fontsize=8)
        pl.finish()

    def _draw_morris(self, res: dict[str, Any]) -> None:
        pl = self.morris_plot
        pl.clear()
        ax = pl.figure.add_subplot(111)
        c = plot_colors()
        oi = 0
        out_name = self.active_out_combo.currentText()
        if out_name in res["outputs"]:
            oi = res["outputs"].index(out_name)
        ms, sg = res["mu_star"][:, oi], res["sigma"][:, oi]
        ax.scatter(ms, sg, s=45, color=c["highlight"])
        for i, nm in enumerate(res["names"]):
            ax.annotate(nm, (ms[i], sg[i]), xytext=(4, 4), textcoords="offset points", fontsize=8, color=c["fg"])
        ax.set_xlabel("μ*")
        ax.set_ylabel("σ")
        ax.set_title(f"Morris elementary effects — {res['outputs'][oi]} ({res['method']})", fontsize=9)
        ax.grid(True, color=c["grid"], lw=0.4)
        pl.finish()

    def _draw_field_sobol(self, res: dict[str, Any]) -> None:
        pl = self.fsob_bar_plot
        pl.clear()
        ax = pl.figure.add_subplot(111)
        c = plot_colors()
        x = np.arange(len(res["names"]))
        ax.bar(x - 0.18, res["S1_agg"], 0.36, label="S1 (agg)")
        ax.bar(x + 0.18, res["ST_agg"], 0.36, label="ST (agg)")
        ax.set_xticks(x)
        ax.set_xticklabels(res["names"])
        ax.set_ylim(0.0, 1.05)
        ax.set_ylabel("Aggregated index")
        ax.set_title(f"Field Sobol — {res['field_name']}", fontsize=9)
        ax.grid(True, axis="y", color=c["grid"], lw=0.4)
        ax.legend(frameon=False, fontsize=8)
        pl.finish()

        ff = self.field_fits.get(res["field_name"])
        if ff is not None:
            views = {**ba.field_sobol_views(res, "ST"), **ba.field_sobol_views(res, "S1")}
            self.fsob_map_viewer.set_views(views, ff.points, ff.cells)

    # ---- Persistence ------------------------------------------------------------------------------------------
    def save_analysis_file(self, path: str) -> str:
        ds = self.state.dataset
        dhash = str(ds.meta.get("config_hash", "")) if ds is not None else ""
        out = ba.save_analysis(
            path,
            store_path=self.state.store_path,
            dataset_hash=dhash,
            scalar_fits=self.scalar_fits,
            field_fits=self.field_fits,
            sensitivity=self.sens_results,
        )
        # Save figures next to analysis.json
        base = os.path.splitext(out)[0]
        for suffix, panel in (
            ("parity", self.parity_plot),
            ("slices", self.slice_plot),
            ("sobol", self.sobol_plot),
        ):
            if panel.figure.axes:
                panel.figure.savefig(f"{base}_{suffix}.png", dpi=130)
        self.log.emit(f"analysis saved to {out}")
        return out

    def load_analysis_file(self, path: str) -> dict[str, Any]:
        loaded = ba.load_and_verify_analysis(path, ds=self.state.dataset)
        if self.state.dataset is None:
            self.state.set_dataset(loaded["dataset"], store_path=loaded["doc"].get("store_path"))
        self.scalar_fits.update(loaded["scalar_fits"])
        for k, sf in loaded["scalar_fits"].items():
            self.state.set_surrogate(k, sf)
        self.field_fits.update(loaded["field_fits"])
        for k, ff in loaded["field_fits"].items():
            self.state.set_surrogate(f"field:{k}", ff)
        if self.scalar_fits:
            self._refresh_fit_combos(select=next(iter(self.scalar_fits)))
        if self.field_fits:
            self._display_field_fit(next(iter(self.field_fits.values())))
        if loaded["verified"]:
            self.strip.set_status("VERIFIED", "ok", "loaded & refit CV matches saved metrics (< 1e-8 rel)")
        else:
            self.strip.set_status("MISMATCH", "bad", "; ".join(loaded["mismatches"][:2]))
        self.log.emit(f"analysis loaded from {path} (verified={loaded['verified']})")
        return loaded

    def _save_dialog(self) -> None:
        if not self.scalar_fits and not self.field_fits:
            QMessageBox.information(self, "Save analysis", "Fit a surrogate first.")
            return
        os.makedirs("runs/gui_studies", exist_ok=True)
        p, _ = QFileDialog.getSaveFileName(self, "Save analysis", "runs/gui_studies/analysis.json", "JSON (*.json)")
        if p:
            self.save_analysis_file(p)

    def _load_dialog(self) -> None:
        p, _ = QFileDialog.getOpenFileName(self, "Load analysis", "runs/gui_studies", "JSON (*.json)")
        if p:
            try:
                self.load_analysis_file(p)
            except Exception as e:  # noqa: BLE001
                QMessageBox.warning(self, "Load analysis", str(e))

    def redraw_plots(self) -> None:
        self._draw_parity(self._current_scalar_fit())
        self._update_slices()
        self._draw_sobol()
        self.field_viewer.redraw()
        self.fsob_map_viewer.redraw()
