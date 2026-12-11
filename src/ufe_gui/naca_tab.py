"""Tab 8: NACA 4-digit airfoil case definition, mesh preview, steady/SA-neg/unsteady runner, and flow visualiser."""

from __future__ import annotations

import math
import time

import numpy as np
from matplotlib.tri import LinearTriInterpolator, Triangulation
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ufe.config import MeshConfig, NumericsConfig, OutputConfig, PhysicsConfig, RunConfig, TurbulenceConfig
from ufe_gui import backend as be
from ufe_gui import backend_naca as bn
from ufe_gui.canvas import PlotPanel
from ufe_gui.theme import plot_colors

__all__ = ["NacaTab"]

_NACA_REGIONS = ("near wake", "airfoil", "full channel")


def _dspin(val: float, lo: float, hi: float, step: float, dec: int = 4) -> QDoubleSpinBox:
    sb = QDoubleSpinBox()
    sb.setRange(lo, hi)
    sb.setDecimals(dec)
    sb.setSingleStep(step)
    sb.setValue(val)
    return sb


class NacaTab(QWidget):
    """Self-contained Tab 8 for NACA 4-digit case setup, mesh preview, SA-neg / laminar runs, and flow visualisation."""

    log = Signal(str)
    bundle_ready = Signal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.job: be.RunJob | None = None
        self.bundle: be.RunBundle | None = None
        self.last_preview: be.MeshPreview | None = None
        self.views: dict[str, be.FieldView] = {}
        self._tri: Triangulation | None = None
        self._live_t: list[float] = []
        self._live_cd: list[float] = []
        self._live_cl: list[float] = []
        self._t_start: float = 0.0

        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(80)
        self._poll_timer.timeout.connect(self._poll_job)

        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(120)
        self._anim_timer.timeout.connect(self._next_frame)

        self._build_ui()
        self.set_config(bn.naca_preset("naca0012-steady"))

    # -- UI construction -----------------------------------------------------------------------------------------
    def _build_ui(self) -> None:
        left_inner = QWidget()
        left_lay = QVBoxLayout(left_inner)
        left_lay.setContentsMargins(6, 6, 6, 6)

        # Presets
        preset_box = QGroupBox("Preset")
        pf = QFormLayout(preset_box)
        self.preset_cb = QComboBox()
        for key, label in bn.NACA_PRESET_LABELS.items():
            self.preset_cb.addItem(label, key)
        self.preset_cb.currentIndexChanged.connect(self._on_preset)
        pf.addRow(self.preset_cb)
        left_lay.addWidget(preset_box)

        # Airfoil geometry
        geo_box = QGroupBox("NACA 4-digit geometry")
        gf = QFormLayout(geo_box)
        self.aoa_deg = _dspin(4.0, -30.0, 30.0, 1.0, 2)
        self.thickness = _dspin(0.12, 0.04, 0.30, 0.01, 3)
        self.camber = _dspin(0.0, -0.08, 0.08, 0.01, 3)
        self.camber_pos = _dspin(0.4, 0.15, 0.80, 0.05, 2)
        self.chord = _dspin(0.2, 0.08, 0.50, 0.02, 3)
        self.cx = _dspin(0.5, 0.2, 1.5, 0.05, 3)
        self.cy = _dspin(0.6, 0.2, 1.5, 0.05, 3)
        self.H = _dspin(1.2, 0.5, 4.0, 0.1, 2)
        self.L = _dspin(2.6, 1.2, 6.0, 0.2, 2)
        for lbl, w in (
            ("AoA (deg)", self.aoa_deg),
            ("thickness (t/c)", self.thickness),
            ("camber (m/c)", self.camber),
            ("camber pos (p/c)", self.camber_pos),
            ("chord c", self.chord),
            ("pivot cx", self.cx),
            ("pivot cy", self.cy),
            ("channel H", self.H),
            ("channel L", self.L),
        ):
            gf.addRow(lbl, w)
            w.valueChanged.connect(self._on_param_changed)
        left_lay.addWidget(geo_box)

        # Mesh
        mesh_box = QGroupBox("Mesh")
        mf = QFormLayout(mesh_box)
        self.level_cb = QComboBox()
        self.level_cb.addItems(list(bn.NACA_LEVEL_NAMES))
        self.morph_chk = QCheckBox("morph template (fixed topology)")
        self.morph_chk.setChecked(True)
        self.preview_btn = QPushButton("Preview mesh")
        self.preview_btn.clicked.connect(self.preview_mesh)
        mf.addRow("level", self.level_cb)
        mf.addRow(self.morph_chk)
        mf.addRow(self.preview_btn)
        self.level_cb.currentIndexChanged.connect(self._on_param_changed)
        self.morph_chk.toggled.connect(self._on_param_changed)
        left_lay.addWidget(mesh_box)

        # Physics & Turbulence
        phys_box = QGroupBox("Physics and turbulence")
        phf = QFormLayout(phys_box)
        self.nu = _dspin(2e-3, 1e-6, 0.1, 1e-4, 6)
        self.Ubar = _dspin(1.0, 0.05, 5.0, 0.1, 3)
        self.tilt = _dspin(0.0, -0.5, 0.5, 0.05, 3)
        self.ramp = _dspin(0.0, 0.0, 5.0, 0.1, 2)
        self.turb_cb = QComboBox()
        self.turb_cb.addItems(["none", "sa_neg"])
        self.chi_inf = _dspin(3.0, 0.0, 20.0, 0.5, 2)
        self.supg_chk = QCheckBox("SUPG stabilisation (SA-neg)")
        self.supg_chk.setChecked(True)
        sa_def = bn.default_sa_constants()
        self.sa_spins: dict[str, QDoubleSpinBox] = {
            "cb1": _dspin(sa_def["cb1"], 0.05, 0.30, 0.005, 4),
            "cv1": _dspin(sa_def["cv1"], 2.0, 15.0, 0.2, 2),
            "kappa": _dspin(sa_def["kappa"], 0.25, 0.60, 0.01, 3),
            "sigma": _dspin(sa_def["sigma"], 0.30, 1.50, 0.05, 4),
        }
        for lbl, w in (
            ("nu", self.nu),
            ("Ubar", self.Ubar),
            ("tilt", self.tilt),
            ("ramp", self.ramp),
            ("turbulence", self.turb_cb),
            ("chi_inf", self.chi_inf),
        ):
            phf.addRow(lbl, w)
        phf.addRow(self.supg_chk)
        for k, sb in self.sa_spins.items():
            phf.addRow(f"SA {k}", sb)
            sb.valueChanged.connect(self._on_param_changed)
        for w in (self.nu, self.Ubar, self.tilt, self.ramp, self.chi_inf):
            w.valueChanged.connect(self._on_param_changed)
        self.turb_cb.currentIndexChanged.connect(self._on_solver_or_turb_changed)
        self.supg_chk.toggled.connect(self._on_param_changed)
        left_lay.addWidget(phys_box)

        # Solver
        sol_box = QGroupBox("Solver")
        sf = QFormLayout(sol_box)
        self.solver_cb = QComboBox()
        self.solver_cb.addItems(["steady", "ipcs"])
        self.dt = _dspin(5e-4, 1e-5, 1e-2, 1e-4, 5)
        self.suggest_dt_btn = QPushButton("Suggest dt")
        self.suggest_dt_btn.clicked.connect(self._suggest_dt)
        dt_row = QHBoxLayout()
        dt_row.addWidget(self.dt, 1)
        dt_row.addWidget(self.suggest_dt_btn)
        self.T = _dspin(2.4, 0.0, 50.0, 0.5, 2)
        self.snap_every = QSpinBox()
        self.snap_every.setRange(0, 5000)
        self.snap_every.setValue(80)
        self.rans_tol = _dspin(1e-7, 1e-12, 1e-3, 1e-7, 9)
        self.rans_maxit = QSpinBox()
        self.rans_maxit.setRange(5, 500)
        self.rans_maxit.setValue(60)
        sf.addRow("solver", self.solver_cb)
        sf.addRow("dt", dt_row)
        sf.addRow("T (unsteady)", self.T)
        sf.addRow("snapshot every", self.snap_every)
        sf.addRow("RANS tol", self.rans_tol)
        sf.addRow("RANS maxit", self.rans_maxit)
        self.solver_cb.currentIndexChanged.connect(self._on_solver_or_turb_changed)
        for w in (self.dt, self.T, self.rans_tol):
            w.valueChanged.connect(self._on_param_changed)
        self.snap_every.valueChanged.connect(self._on_param_changed)
        self.rans_maxit.valueChanged.connect(self._on_param_changed)
        left_lay.addWidget(sol_box)

        # Derived info + Run/Stop
        self.derived_lbl = QLabel("")
        self.derived_lbl.setWordWrap(True)
        left_lay.addWidget(self.derived_lbl)

        btn_row = QHBoxLayout()
        self.run_btn = QPushButton("Run NACA")
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setEnabled(False)
        self.run_btn.clicked.connect(self.start_run)
        self.stop_btn.clicked.connect(self.stop_run)
        btn_row.addWidget(self.run_btn, 1)
        btn_row.addWidget(self.stop_btn)
        left_lay.addLayout(btn_row)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.status_lbl = QLabel("idle")
        left_lay.addWidget(self.progress)
        left_lay.addWidget(self.status_lbl)
        left_lay.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(left_inner)
        scroll.setMinimumWidth(320)

        # Right panel: 3 visualiser tabs
        self.view_tabs = QTabWidget()

        # 1) Flow field visualiser
        flow_w = QWidget()
        flow_lay = QVBoxLayout(flow_w)
        bar = QHBoxLayout()
        self.field_cb = QComboBox()
        self.field_cb.setMinimumContentsLength(22)
        self.region_cb = QComboBox()
        self.region_cb.addItems(list(_NACA_REGIONS))
        self.mesh_ov_chk = QCheckBox("mesh")
        self.stream_chk = QCheckBox("streamlines")
        self.stream_chk.setChecked(True)
        bar.addWidget(QLabel("field"))
        bar.addWidget(self.field_cb, 1)
        bar.addWidget(QLabel("region"))
        bar.addWidget(self.region_cb)
        bar.addWidget(self.mesh_ov_chk)
        bar.addWidget(self.stream_chk)
        flow_lay.addLayout(bar)
        self.flow_plot = PlotPanel(figsize=(9, 4.4))
        flow_lay.addWidget(self.flow_plot, 1)
        anim = QHBoxLayout()
        self.play_btn = QPushButton("Play")
        self.play_btn.setCheckable(True)
        self.frame_slider = QSlider(Qt.Orientation.Horizontal)
        self.frame_lbl = QLabel("")
        anim.addWidget(self.play_btn)
        anim.addWidget(self.frame_slider, 1)
        anim.addWidget(self.frame_lbl)
        flow_lay.addLayout(anim)
        self.field_cb.currentIndexChanged.connect(self._on_field_changed)
        self.region_cb.currentIndexChanged.connect(self.redraw_field)
        self.mesh_ov_chk.toggled.connect(self.redraw_field)
        self.stream_chk.toggled.connect(self.redraw_field)
        self.frame_slider.valueChanged.connect(self.redraw_field)
        self.play_btn.toggled.connect(self._on_play)
        self._set_anim_enabled(False)
        self.view_tabs.addTab(flow_w, "Flow field")

        # 2) Mesh & geometry preview
        mesh_w = QWidget()
        mesh_lay = QVBoxLayout(mesh_w)
        self.mesh_status_lbl = QLabel("Adjust geometry for live outline, or click Preview mesh.")
        self.mesh_plot = PlotPanel(figsize=(9, 4.4))
        mesh_lay.addWidget(self.mesh_status_lbl)
        mesh_lay.addWidget(self.mesh_plot, 1)
        self.view_tabs.addTab(mesh_w, "Mesh & geometry")

        # 3) Forces & summary
        sum_w = QWidget()
        sum_lay = QVBoxLayout(sum_w)
        self.force_plot = PlotPanel(figsize=(9, 2.8))
        self.summary_table = QTableWidget(0, 2)
        self.summary_table.setHorizontalHeaderLabels(["Quantity", "Value"])
        self.summary_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.summary_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        sum_lay.addWidget(self.force_plot, 1)
        sum_lay.addWidget(self.summary_table, 1)
        self.view_tabs.addTab(sum_w, "Forces & summary")

        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(scroll)
        split.addWidget(self.view_tabs)
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setSizes([360, 1000])

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.addWidget(split)

    # -- Config <-> Form -----------------------------------------------------------------------------------------
    def config(self) -> RunConfig:
        geom = {
            "aoa": float(math.radians(self.aoa_deg.value())),
            "thickness": float(self.thickness.value()),
            "camber": float(self.camber.value()),
            "camber_pos": float(self.camber_pos.value()),
            "chord": float(self.chord.value()),
            "cx": float(self.cx.value()),
            "cy": float(self.cy.value()),
            "H": float(self.H.value()),
            "L": float(self.L.value()),
        }
        solver = self.solver_cb.currentText()
        turb_model = self.turb_cb.currentText() if solver == "steady" else "none"
        sa_def = bn.default_sa_constants()
        sa_params = {
            k: float(sb.value())
            for k, sb in self.sa_spins.items()
            if not math.isclose(sb.value(), sa_def[k], rel_tol=1e-9)
        }
        return RunConfig(
            case="airfoil_channel",
            mesh=MeshConfig(level=self.level_cb.currentText(), geometry=geom, morph=self.morph_chk.isChecked()),
            physics=PhysicsConfig(
                nu=float(self.nu.value()),
                Ubar=float(self.Ubar.value()),
                tilt=float(self.tilt.value()),
                ramp=float(self.ramp.value()),
            ),
            numerics=NumericsConfig(
                solver=solver,
                dt=float(self.dt.value()),
                T=0.0 if solver == "steady" else float(self.T.value()),
                rans_tol=float(self.rans_tol.value()),
                rans_maxit=int(self.rans_maxit.value()),
            ),
            outputs=OutputConfig(
                history_every=4 if solver == "ipcs" else 1,
                snapshot_every=int(self.snap_every.value()) if solver == "ipcs" else 0,
                save_state=False,
                save_fields=(solver == "steady"),
            ),
            turbulence=TurbulenceConfig(
                model=turb_model,
                chi_inf=float(self.chi_inf.value()),
                supg=self.supg_chk.isChecked(),
                params=sa_params,
            ),
        )

    def set_config(self, cfg: RunConfig) -> None:
        g = dict(bn.NACA_DEFAULT_GEOMETRY)
        g.update(cfg.mesh.geometry)
        widgets = (
            self.aoa_deg, self.thickness, self.camber, self.camber_pos, self.chord,
            self.cx, self.cy, self.H, self.L, self.level_cb, self.morph_chk,
            self.nu, self.Ubar, self.tilt, self.ramp, self.turb_cb, self.chi_inf,
            self.supg_chk, self.solver_cb, self.dt, self.T, self.snap_every,
            self.rans_tol, self.rans_maxit, *self.sa_spins.values(),
        )
        for w in widgets:
            w.blockSignals(True)
        try:
            self.aoa_deg.setValue(math.degrees(g["aoa"]))
            self.thickness.setValue(g["thickness"])
            self.camber.setValue(g["camber"])
            self.camber_pos.setValue(g["camber_pos"])
            self.chord.setValue(g["chord"])
            self.cx.setValue(g["cx"])
            self.cy.setValue(g["cy"])
            self.H.setValue(g["H"])
            self.L.setValue(g["L"])
            self.level_cb.setCurrentText(cfg.mesh.level)
            self.morph_chk.setChecked(bool(cfg.mesh.morph))
            self.nu.setValue(cfg.physics.nu)
            self.Ubar.setValue(cfg.physics.Ubar)
            self.tilt.setValue(cfg.physics.tilt)
            self.ramp.setValue(cfg.physics.ramp)
            self.solver_cb.setCurrentText(cfg.numerics.solver)
            self.dt.setValue(cfg.numerics.dt)
            self.T.setValue(cfg.numerics.T if cfg.numerics.T > 0 else 2.4)
            self.snap_every.setValue(cfg.outputs.snapshot_every if cfg.outputs.snapshot_every > 0 else 80)
            self.rans_tol.setValue(cfg.numerics.rans_tol)
            self.rans_maxit.setValue(cfg.numerics.rans_maxit)
            self.turb_cb.setCurrentText(cfg.turbulence.model)
            self.chi_inf.setValue(cfg.turbulence.chi_inf)
            self.supg_chk.setChecked(bool(cfg.turbulence.supg))
            sa_def = bn.default_sa_constants()
            for k, sb in self.sa_spins.items():
                sb.setValue(float(cfg.turbulence.params.get(k, sa_def[k])))
        finally:
            for w in widgets:
                w.blockSignals(False)
        self._sync_enabled()
        self._refresh_derived()
        self._draw_mesh_or_outline()

    def _on_preset(self) -> None:
        key = self.preset_cb.currentData()
        if key:
            self.set_config(bn.naca_preset(str(key)))
            self.log.emit(f"NACA preset loaded: {key}")

    def _on_solver_or_turb_changed(self) -> None:
        self._sync_enabled()
        self._on_param_changed()

    def _sync_enabled(self) -> None:
        steady = self.solver_cb.currentText() == "steady"
        sa_on = steady and self.turb_cb.currentText() == "sa_neg"
        self.turb_cb.setEnabled(steady)
        self.chi_inf.setEnabled(sa_on)
        self.supg_chk.setEnabled(sa_on)
        for sb in self.sa_spins.values():
            sb.setEnabled(sa_on)
        self.rans_tol.setEnabled(sa_on)
        self.rans_maxit.setEnabled(sa_on)
        self.dt.setEnabled(not steady)
        self.suggest_dt_btn.setEnabled(not steady)
        self.T.setEnabled(not steady)
        self.snap_every.setEnabled(not steady)

    def _suggest_dt(self) -> None:
        self.dt.setValue(bn.suggest_naca_dt(self.level_cb.currentText(), self.Ubar.value(), self.chord.value()))

    def _on_param_changed(self) -> None:
        self.last_preview = None
        self._refresh_derived()
        self._draw_mesh_or_outline()

    def _refresh_derived(self) -> None:
        d = bn.naca_derived(self.config())
        parts = [f"Re_c = {d['Re']:.1f}", f"AoA = {d['aoa_deg']:.1f} deg", d["regime"]]
        if "nsteps" in d:
            parts.append(f"{d['nsteps']} steps")
        parts.append(f"hash {d['hash'][:10]}")
        self.derived_lbl.setText(" · ".join(parts))

    # -- Mesh preview --------------------------------------------------------------------------------------------
    def preview_mesh(self) -> None:
        cfg = self.config()
        prev = bn.naca_mesh_preview(cfg)
        self.last_preview = prev
        self._draw_mesh_or_outline()
        self.view_tabs.setCurrentIndex(1)
        if prev.ok:
            q = prev.quality
            self.log.emit(
                f"NACA mesh OK: {len(prev.points)} verts, {len(prev.cells)} cells, "
                f"min_angle={q['min_angle_deg']:.1f} deg ({prev.wall:.2f}s)"
            )
        else:
            self.log.emit(f"NACA mesh {prev.status}: {prev.message}")

    def _draw_mesh_or_outline(self) -> None:
        cfg = self.config()
        c = plot_colors()
        self.mesh_plot.clear()
        ax = self.mesh_plot.figure.add_subplot(111)
        g = dict(bn.NACA_DEFAULT_GEOMETRY)
        g.update(cfg.mesh.geometry)
        prev = self.last_preview
        if prev is not None and prev.ok and prev.points is not None and prev.cells is not None:
            tri = Triangulation(prev.points[:, 0], prev.points[:, 1], prev.cells)
            ax.triplot(tri, lw=0.45, color=c["fg"], alpha=0.45)
            q = prev.quality
            self.mesh_status_lbl.setText(
                f"OK: {len(prev.points)} verts, {len(prev.cells)} cells · "
                f"min angle {q['min_angle_deg']:.1f} deg · min det ratio {q['min_det_ratio']:.3f} ({prev.wall:.2f}s)"
            )
        elif prev is not None and not prev.ok:
            self.mesh_status_lbl.setText(f"{prev.status}: {prev.message}")
        else:
            self.mesh_status_lbl.setText("Live outline preview (click Preview mesh to build/check triangulation).")

        poly = bn.naca_outline(cfg)
        if poly is not None:
            ax.fill(poly[:, 0], poly[:, 1], facecolor=c["fg"], alpha=0.22, edgecolor=c["fg"], lw=1.4)
        ax.plot([0, g["L"], g["L"], 0, 0], [0, 0, g["H"], g["H"], 0], color=c["grid"], lw=1.2)
        ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title(
            f"NACA geometry (AoA={math.degrees(g['aoa']):.1f} deg, "
            f"t/c={g['thickness']:.2f}, m/c={g['camber']:.2f})"
        )
        self.mesh_plot.finish()

    # -- Solver execution (spawned child process) ----------------------------------------------------------------
    def start_run(self) -> bool:
        if self.job is not None and self.job.state == "running":
            return False
        cfg = self.config()
        self._live_t.clear()
        self._live_cd.clear()
        self._live_cl.clear()
        self._t_start = time.time()
        self.job = be.RunJob(cfg).start()
        self.run_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.progress.setRange(0, 0 if cfg.numerics.solver == "steady" else 100)
        self.status_lbl.setText(f"running {bn.naca_derived(cfg)['regime']}...")
        self._poll_timer.start()
        self.log.emit(f"started NACA run ({cfg.numerics.solver}, turb={cfg.turbulence.model}, hash={cfg.hash[:12]})")
        return True

    def stop_run(self) -> None:
        if self.job is not None:
            self.job.cancel()
            self.job = None
        self._poll_timer.stop()
        self.run_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.status_lbl.setText("cancelled")
        self.log.emit("NACA run cancelled")

    def _poll_job(self) -> None:
        if self.job is None:
            self._poll_timer.stop()
            return
        for ev in self.job.poll():
            if ev.get("stage") == "step":
                step, nsteps = int(ev.get("step", 0)), max(int(ev.get("nsteps", 1)), 1)
                self.progress.setRange(0, 100)
                self.progress.setValue(int(100 * step / nsteps))
                self._live_t.append(float(ev.get("t", 0.0)))
                self._live_cd.append(float(ev.get("cd", float("nan"))))
                self._live_cl.append(float(ev.get("cl", float("nan"))))
                elapsed = time.time() - self._t_start
                self.status_lbl.setText(f"step {step}/{nsteps} · t={ev.get('t', 0.0):.3f} ({elapsed:.1f}s)")
        if self._live_t and self.view_tabs.currentIndex() == 2:
            self._draw_forces()
        if self.job.state == "running":
            return
        self._poll_timer.stop()
        self.run_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.progress.setRange(0, 100)
        if self.job.state == "done" and self.job.bundle is not None:
            self.progress.setValue(100)
            self.set_bundle(self.job.bundle)
            self.view_tabs.setCurrentIndex(0)
            self.log.emit(f"NACA run finished: {self.job.bundle.status} ({self.job.bundle.wall:.2f}s)")
        else:
            self.progress.setValue(0)
            msg = self.job.error or self.job.state
            self.status_lbl.setText(f"error: {self.job.state}")
            self.log.emit(f"NACA run failed: {msg}")
        self.job = None

    # -- Display bundle ------------------------------------------------------------------------------------------
    def set_bundle(self, bundle: be.RunBundle) -> None:
        self.play_btn.setChecked(False)
        self.bundle = bundle
        self.status_lbl.setText(f"{bundle.status} ({bundle.wall:.2f}s)")
        self.views = bundle.field_views() if bundle.points is not None and bundle.cells is not None else {}
        self._tri = Triangulation(bundle.points[:, 0], bundle.points[:, 1], bundle.cells) if self.views else None
        keep = self.field_cb.currentText()
        self.field_cb.blockSignals(True)
        self.field_cb.clear()
        self.field_cb.addItems(list(self.views))
        if keep in self.views:
            self.field_cb.setCurrentText(keep)
        elif "nu_t / nu" in self.views:
            self.field_cb.setCurrentText("nu_t / nu")
        elif "vorticity, snapshots" in self.views:
            self.field_cb.setCurrentText("vorticity, snapshots")
        self.field_cb.blockSignals(False)
        self._on_field_changed()
        self._fill_summary()
        self._draw_forces()
        self.bundle_ready.emit(bundle)

    def _set_anim_enabled(self, on: bool) -> None:
        self.play_btn.setEnabled(on)
        self.frame_slider.setEnabled(on)
        self.frame_lbl.setVisible(on)

    def _on_field_changed(self) -> None:
        self.play_btn.setChecked(False)
        fv = self.views.get(self.field_cb.currentText())
        if fv is not None and fv.animated:
            self.frame_slider.blockSignals(True)
            self.frame_slider.setRange(0, len(fv.values) - 1)
            self.frame_slider.setValue(len(fv.values) - 1)
            self.frame_slider.blockSignals(False)
            self._set_anim_enabled(True)
        else:
            self._set_anim_enabled(False)
        self.redraw_field()

    def _on_play(self, checked: bool) -> None:
        if checked:
            self.play_btn.setText("Pause")
            self._anim_timer.start()
        else:
            self.play_btn.setText("Play")
            self._anim_timer.stop()

    def _next_frame(self) -> None:
        n = self.frame_slider.maximum() + 1
        if n > 1:
            self.frame_slider.setValue((self.frame_slider.value() + 1) % n)

    def redraw_field(self) -> None:
        self.flow_plot.clear()
        ax = self.flow_plot.figure.add_subplot(111)
        fv = self.views.get(self.field_cb.currentText())
        c = plot_colors()
        if fv is None or self._tri is None or self.bundle is None:
            ax.text(0.5, 0.5, "Run a NACA case to visualise flow fields.", ha="center", va="center",
                    transform=ax.transAxes, color=c["fg"], alpha=0.6)
            self.flow_plot.finish()
            return
        if fv.animated:
            idx = min(self.frame_slider.value(), len(fv.values) - 1)
            vals = fv.values[idx]
            flab = fv.frame_labels[idx] if idx < len(fv.frame_labels) else f"frame {idx}"
            self.frame_lbl.setText(flab)
            title = f"{fv.label} ({flab})"
        else:
            vals = fv.values
            title = fv.label
        vals = np.asarray(vals, float)
        if fv.symmetric:
            vmax = float(np.percentile(np.abs(vals), 98.5))
            vmax = max(vmax, 1e-6)
            levels = np.linspace(-vmax, vmax, 33)
            cf = ax.tricontourf(self._tri, np.clip(vals, -vmax, vmax), levels=levels, cmap=fv.cmap, extend="both")
        else:
            cf = ax.tricontourf(self._tri, vals, levels=32, cmap=fv.cmap)
        cb = self.flow_plot.figure.colorbar(cf, ax=ax, shrink=0.85)
        self.flow_plot.figure._ufe_colorbars.append(cb)
        if self.mesh_ov_chk.isChecked():
            ax.triplot(self._tri, lw=0.35, color=c["fg"], alpha=0.28)
        if self.stream_chk.isChecked() and fv.vector is not None:
            pts = self.bundle.points
            bnds = bn.naca_view_bounds(self.bundle.config, self.region_cb.currentText())
            x0, x1 = bnds[0] if bnds else (float(pts[:, 0].min()), float(pts[:, 0].max()))
            y0, y1 = bnds[1] if bnds else (float(pts[:, 1].min()), float(pts[:, 1].max()))
            gx = np.linspace(x0, x1, 60)
            gy = np.linspace(y0, y1, 40)
            GX, GY = np.meshgrid(gx, gy)
            iu = LinearTriInterpolator(self._tri, fv.vector[:, 0])(GX, GY)
            iv = LinearTriInterpolator(self._tri, fv.vector[:, 1])(GX, GY)
            ax.streamplot(gx, gy, np.ma.filled(iu, 0.0), np.ma.filled(iv, 0.0),
                          color=c["fg"], density=1.1, linewidth=0.7, arrowsize=0.8)
        poly = bn.naca_outline(self.bundle.config)
        if poly is not None:
            ax.fill(poly[:, 0], poly[:, 1], facecolor="#1e293b", edgecolor="#f8fafc", lw=1.1, zorder=6)
        bnds = bn.naca_view_bounds(self.bundle.config, self.region_cb.currentText())
        if bnds is not None:
            ax.set_xlim(*bnds[0])
            ax.set_ylim(*bnds[1])
        ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title(title)
        self.flow_plot.finish()

    def _fill_summary(self) -> None:
        if self.bundle is None:
            return
        rows = self.bundle.summary_rows()
        self.summary_table.setRowCount(len(rows))
        for i, (k, v) in enumerate(rows):
            self.summary_table.setItem(i, 0, QTableWidgetItem(k))
            self.summary_table.setItem(i, 1, QTableWidgetItem(v))

    def _draw_forces(self) -> None:
        self.force_plot.clear()
        ax = self.force_plot.figure.add_subplot(111)
        c = plot_colors()
        if self.bundle is not None and len(self.bundle.history.get("t", ())):
            t = self.bundle.history["t"]
            ax.plot(t, self.bundle.history["cl"], label="C_L", color="#2563eb", lw=1.5)
            ax.plot(t, self.bundle.history["cd"], label="C_D", color="#dc2626", lw=1.5)
            ax.legend(fontsize=8)
            ax.set_xlabel("t")
            ax.set_ylabel("Force coefficient")
            ax.grid(alpha=0.25)
        elif self._live_t:
            ax.plot(self._live_t, self._live_cl, label="C_L", color="#2563eb", lw=1.4)
            ax.plot(self._live_t, self._live_cd, label="C_D", color="#dc2626", lw=1.4)
            ax.legend(fontsize=8)
            ax.set_xlabel("t")
            ax.set_ylabel("Force coefficient")
            ax.grid(alpha=0.25)
        else:
            ax.text(0.5, 0.5, "Force time history appears here for unsteady IPCS runs.",
                    ha="center", va="center", transform=ax.transAxes, color=c["fg"], alpha=0.6)
        self.force_plot.finish()

    def redraw_plots(self) -> None:
        self._draw_mesh_or_outline()
        self.redraw_field()
        self._draw_forces()
