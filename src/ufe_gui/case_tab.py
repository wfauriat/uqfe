"""Case tab: edit a run configuration (mesh, geometry, physics, solver, outputs) and preview the mesh."""

from __future__ import annotations

import math

import numpy as np
from matplotlib.tri import Triangulation
from PySide6.QtCore import QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ufe.config import RunConfig
from ufe_gui import backend as be
from ufe_gui.canvas import PlotPanel
from ufe_gui.theme import plot_colors

__all__ = ["CaseTab", "SciSpin"]


class SciSpin(QDoubleSpinBox):
    """Spin box showing values with 6 significant digits (viscosities, time steps)."""

    def __init__(self, lo: float, hi: float, value: float, parent=None) -> None:
        super().__init__(parent)
        self.setDecimals(12)
        self.setRange(lo, hi)
        self.setStepType(QDoubleSpinBox.StepType.AdaptiveDecimalStepType)
        self.setValue(value)
        self.setKeyboardTracking(False)

    def textFromValue(self, v: float) -> str:  # noqa: N802 - Qt override
        return f"{v:.6g}"

    def valueFromText(self, text: str) -> float:  # noqa: N802 - Qt override
        try:
            return float(text)
        except ValueError:
            return self.value()

    def validate(self, text: str, pos: int):
        from PySide6.QtGui import QValidator

        t = text.strip()
        try:
            float(t)
            return QValidator.State.Acceptable, text, pos
        except ValueError:
            ok = t == "" or t[-1] in "eE-+." or t in ("-", "+")
            return (QValidator.State.Intermediate if ok else QValidator.State.Invalid), text, pos


class _MeshThread(QThread):
    done = Signal(object, int)          # (MeshPreview, request id)

    def __init__(self, cfg: RunConfig, rid: int, parent=None) -> None:
        super().__init__(parent)
        self.cfg, self.rid = cfg, rid

    def run(self) -> None:
        self.done.emit(be.mesh_preview(self.cfg), self.rid)


def _spin(lo: float, hi: float, value: float, step: float, decimals: int = 4) -> QDoubleSpinBox:
    w = QDoubleSpinBox()
    w.setRange(lo, hi)
    w.setDecimals(decimals)
    w.setSingleStep(step)
    w.setValue(value)
    w.setKeyboardTracking(False)
    return w


class CaseTab(QWidget):
    """Form <-> :class:`RunConfig`.  Fields the form does not show are kept from the last loaded configuration."""

    run_requested = Signal(object)        # RunConfig
    config_changed = Signal(object)       # RunConfig
    log = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._base = be.preset("dfg-2d2")
        self._loading = False
        self._mesh_rid = 0
        self._threads: list[_MeshThread] = []
        self.last_preview: be.MeshPreview | None = None
        info = be.param_info()

        # -- presets and mesh ----------------------------------------------------------------------------------
        self.preset = QComboBox()
        for k, lab in be.PRESET_LABELS.items():
            self.preset.addItem(lab, k)
        self.preset.addItem("custom (edited)", "")
        self.preset.setCurrentIndex(1)
        self.level = QComboBox()
        for lv in be.LEVEL_NAMES:
            self.level.addItem(lv, lv)
        self.geom_order = QComboBox()
        self.geom_order.addItem("isoparametric (curved obstacle)", 2)
        self.geom_order.addItem("straight-sided cells", 1)

        # -- geometry ----------------------------------------------------------------------------------------
        steps = dict(cx=0.005, cy=0.005, R=0.002, aspect=0.05, angle=0.02, H=0.01, L=0.05)
        # wide input limits; the case family's advisory ranges only trigger a warning (a loaded case is never clamped)
        hard = dict(cx=(0.0, 10.0), cy=(0.0, 2.0), R=(0.002, 0.5), aspect=(0.1, 10.0), angle=(-3.1416, 3.1416),
                    H=(0.05, 2.0), L=(0.2, 20.0))
        self.geom: dict[str, QDoubleSpinBox] = {}
        for k in be.GEOMETRY_KEYS:
            p = info[k]
            w = _spin(*hard[k], p.default, steps[k], 4)
            w.setToolTip(f"{p.description} (advisory range {p.bounds[0]:g} .. {p.bounds[1]:g})")
            self.geom[k] = w

        # -- physics -----------------------------------------------------------------------------------------
        self.phys: dict[str, QDoubleSpinBox] = {
            "nu": SciSpin(1e-5, 1.0, info["nu"].default),
            "Ubar": _spin(1e-4, 100.0, info["Ubar"].default, 0.05, 4),
            "tilt": _spin(-1.0, 1.0, info["tilt"].default, 0.02, 3),
            "ramp": _spin(0.0, 5.0, info["ramp"].default, 0.1, 3),
        }
        for k, w in self.phys.items():
            w.setToolTip(info[k].description + (f" (advisory range {info[k].bounds[0]:g} .. {info[k].bounds[1]:g})"
                                                 if k in info else ""))

        # -- solver ------------------------------------------------------------------------------------------
        self.solver = QComboBox()
        self.solver.addItem("unsteady (IPCS time marching)", "ipcs")
        self.solver.addItem("steady (Newton, continuation)", "steady")
        self.dt = SciSpin(1e-6, 1e-1, 5e-4)
        self.dt_suggest = QPushButton("Suggest")
        self.dt_suggest.setToolTip("Time step verified on DFG 2D-2 for this level, scaled to keep the CFL number")
        self.T = _spin(0.001, 200.0, 8.0, 0.5, 3)
        self.avg_on = QCheckBox("phase-invariant statistics from t =")
        self.t_avg = _spin(0.0, 200.0, 5.0, 0.5, 3)
        self.cycle_phases = QSpinBox()
        self.cycle_phases.setRange(0, 64)
        self.snap_every = QSpinBox()
        self.snap_every.setRange(0, 1_000_000)
        self.snap_every.setSpecialValueText("off")
        self.snap_every.setToolTip("Store vertex snapshots every N time steps (for the snapshot animation)")
        self.stability = QSpinBox()
        self.stability.setRange(0, 8)
        self.stability.setSpecialValueText("off")
        self.stability.setToolTip("Number of leading eigenvalues of the linearised operator (Hopf check)")
        self.sens = {k: QCheckBox(k) for k in be.SENSITIVITY_KEYS}
        sens_box = QWidget()
        sl = QHBoxLayout(sens_box)
        sl.setContentsMargins(0, 0, 0, 0)
        for w in self.sens.values():
            sl.addWidget(w)
        sl.addStretch(1)

        # -- layout: form --------------------------------------------------------------------------------------
        form = QWidget()
        fl = QVBoxLayout(form)
        g0 = QGroupBox("Preset and mesh")
        f0 = QFormLayout(g0)
        f0.addRow("preset", self.preset)
        f0.addRow("mesh level", self.level)
        f0.addRow("obstacle cells", self.geom_order)
        g1 = QGroupBox("Geometry (obstacle: area-equivalent radius R, ellipse aspect rx/ry, rotation)")
        f1 = QFormLayout(g1)
        labels = dict(cx="centre x", cy="centre y", R="radius R", aspect="aspect rx/ry", angle="angle (rad)",
                      H="channel height H", L="channel length L")
        for k in be.GEOMETRY_KEYS:
            f1.addRow(labels[k], self.geom[k])
        g2 = QGroupBox("Physics (density 1)")
        f2 = QFormLayout(g2)
        for k, lab in (("nu", "viscosity nu"), ("Ubar", "mean inflow Ubar"), ("tilt", "inflow tilt"),
                       ("ramp", "start-up ramp")):
            f2.addRow(lab, self.phys[k])
        g3 = QGroupBox("Solver and outputs")
        f3 = QFormLayout(g3)
        f3.addRow("solver", self.solver)
        dtrow = QWidget()
        dl = QHBoxLayout(dtrow)
        dl.setContentsMargins(0, 0, 0, 0)
        dl.addWidget(self.dt, 1)
        dl.addWidget(self.dt_suggest)
        f3.addRow("time step dt", dtrow)
        f3.addRow("end time T", self.T)
        avgrow = QWidget()
        al = QHBoxLayout(avgrow)
        al.setContentsMargins(0, 0, 0, 0)
        al.addWidget(self.avg_on)
        al.addWidget(self.t_avg, 1)
        f3.addRow(avgrow)
        f3.addRow("limit-cycle phases", self.cycle_phases)
        f3.addRow("snapshots every (steps)", self.snap_every)
        f3.addRow("eigenvalues", self.stability)
        f3.addRow("sensitivities d/d", sens_box)
        self._unsteady_widgets = [self.dt, self.dt_suggest, self.T, self.avg_on, self.t_avg, self.cycle_phases,
                                  self.snap_every]
        self._steady_widgets = [self.stability, *self.sens.values()]
        for g in (g0, g1, g2, g3):
            fl.addWidget(g)
        fl.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidget(form)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(380)

        # -- right side: derived quantities, mesh preview, run --------------------------------------------------
        self.derived = QLabel()
        self.derived.setWordWrap(True)
        self.quality = QLabel("mesh: not built yet")
        self.quality.setWordWrap(True)
        self.preview_btn = QPushButton("Preview mesh")
        self.zoom = QCheckBox("zoom on obstacle")
        self.zoom.setChecked(True)
        self.auto_preview = QCheckBox("auto")
        self.auto_preview.setChecked(True)
        self.auto_preview.setToolTip("Rebuild the preview after geometry or mesh changes")
        self.plot = PlotPanel(figsize=(8, 3.2))
        self.run_btn = QPushButton("Run  ▶")
        self.run_btn.setStyleSheet("font-weight: bold; padding: 6px 18px;")
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.addWidget(self.derived)
        bar = QHBoxLayout()
        bar.addWidget(self.preview_btn)
        bar.addWidget(self.auto_preview)
        bar.addWidget(self.zoom)
        bar.addStretch(1)
        bar.addWidget(self.run_btn)
        rl.addLayout(bar)
        rl.addWidget(self.plot, 1)
        rl.addWidget(self.quality)
        split = QSplitter()
        split.addWidget(scroll)
        split.addWidget(right)
        split.setStretchFactor(1, 1)
        lay = QVBoxLayout(self)
        lay.addWidget(split)

        # -- wiring ---------------------------------------------------------------------------------------------
        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(400)
        self._debounce.timeout.connect(self.request_preview)
        self.preset.currentIndexChanged.connect(self._on_preset)
        mesh_widgets = [self.level, self.geom_order, *self.geom.values()]
        for w in [*mesh_widgets, *self.phys.values(), self.solver, self.dt, self.T, self.t_avg, self.cycle_phases,
                  self.snap_every, self.stability]:
            sig = w.currentIndexChanged if isinstance(w, QComboBox) else w.valueChanged
            sig.connect(self._on_edit)
        for w in [self.avg_on, *self.sens.values()]:
            w.toggled.connect(self._on_edit)
        for w in mesh_widgets:
            sig = w.currentIndexChanged if isinstance(w, QComboBox) else w.valueChanged
            sig.connect(self._on_mesh_edit)
        self.dt_suggest.clicked.connect(self._suggest_dt)
        self.preview_btn.clicked.connect(self.request_preview)
        self.zoom.toggled.connect(lambda _=None: self._draw_preview(self.last_preview))
        self.run_btn.clicked.connect(lambda: self.run_requested.emit(self.config()))
        self.set_config(self._base)

    # -- configuration <-> form ----------------------------------------------------------------------------------
    def config(self) -> RunConfig:
        d0 = be.DEFAULT_GEOMETRY
        geom = {k: float(w.value()) for k, w in self.geom.items() if not math.isclose(w.value(), d0[k])}
        b = self._base
        solver = self.solver.currentData()
        numerics = {"solver": solver}
        outputs = {}
        if solver == "steady":
            numerics["T"] = 0.0
            outputs.update(stability=int(self.stability.value()),
                           sensitivities=tuple(k for k, w in self.sens.items() if w.isChecked()), save_fields=True)
        else:
            numerics.update(dt=float(self.dt.value()), T=float(self.T.value()))
            outputs.update(t_avg=float(self.t_avg.value()) if self.avg_on.isChecked() else None,
                           cycle_phases=int(self.cycle_phases.value()), snapshot_every=int(self.snap_every.value()))
        return b.replace(
            mesh={"level": self.level.currentData(), "geometry": geom, "geometry_order": self.geom_order.currentData()},
            physics={k: float(w.value()) for k, w in self.phys.items()},
            numerics=numerics, outputs=outputs,
        )

    def set_config(self, cfg: RunConfig) -> None:
        self._loading = True
        try:
            self._base = cfg
            self.level.setCurrentIndex(max(0, self.level.findData(cfg.mesh.level)))
            self.geom_order.setCurrentIndex(max(0, self.geom_order.findData(cfg.mesh.geometry_order)))
            g = dict(be.DEFAULT_GEOMETRY)
            g.update(cfg.mesh.geometry)
            for k, w in self.geom.items():
                w.setValue(g[k])
            for k, w in self.phys.items():
                w.setValue(getattr(cfg.physics, k))
            nm, oc = cfg.numerics, cfg.outputs
            self.solver.setCurrentIndex(max(0, self.solver.findData(nm.solver)))
            if nm.solver != "steady":
                self.dt.setValue(nm.dt)
                self.T.setValue(nm.T)
            self.avg_on.setChecked(oc.t_avg is not None)
            if oc.t_avg is not None:
                self.t_avg.setValue(oc.t_avg)
            self.cycle_phases.setValue(oc.cycle_phases)
            self.snap_every.setValue(oc.snapshot_every)
            self.stability.setValue(oc.stability)
            for k, w in self.sens.items():
                w.setChecked(k in oc.sensitivities)
            self._sync_preset_combo(cfg)
        finally:
            self._loading = False
        if self.config().hash != cfg.hash:
            self.log.emit("warning: the form could not represent this case exactly (value outside the input limits?)")
        self._refresh()
        if self.auto_preview.isChecked():
            self._debounce.start()

    def _sync_preset_combo(self, cfg: RunConfig) -> None:
        idx = self.preset.count() - 1
        for i in range(self.preset.count() - 1):
            if be.preset(self.preset.itemData(i)).hash == cfg.hash:
                idx = i
        self.preset.blockSignals(True)
        self.preset.setCurrentIndex(idx)
        self.preset.blockSignals(False)

    # -- slots ---------------------------------------------------------------------------------------------------
    def _on_preset(self, i: int) -> None:
        key = self.preset.itemData(i)
        if key:
            self.set_config(be.preset(key))
            self.log.emit(f"preset {key} loaded")

    def _on_edit(self, *_) -> None:
        if self._loading:
            return
        cfg = self.config()
        self._base = cfg
        self._sync_preset_combo(cfg)
        self._refresh()

    def _on_mesh_edit(self, *_) -> None:
        if not self._loading and self.auto_preview.isChecked():
            self._debounce.start()

    def _suggest_dt(self) -> None:
        dt = be.suggest_dt(self.level.currentData(), self.phys["Ubar"].value(), self.geom["R"].value())
        self.dt.setValue(dt)
        self.log.emit(f"suggested dt = {dt:.4g} for {self.level.currentData()}, Ubar = {self.phys['Ubar'].value():g}")

    def _refresh(self) -> None:
        cfg = self.config()
        steady = cfg.numerics.solver == "steady"
        for w in self._unsteady_widgets:
            w.setEnabled(not steady)
        self.t_avg.setEnabled(not steady and self.avg_on.isChecked())
        for w in self._steady_widgets:
            w.setEnabled(steady)
        d = be.derived_quantities(cfg)
        c = plot_colors()
        lines = [f"<b>Re</b> = Ubar D / nu = <b>{d['Re']:.4g}</b> &nbsp; (D = {d['D']:.4g}) &nbsp; "
                 f"<i>{d['regime']}</i>"]
        if not steady:
            lines.append(f"{d['nsteps']} time steps &nbsp; (suggested dt for this level: "
                         f"{be.suggest_dt(cfg.mesh.level, cfg.physics.Ubar, self.geom['R'].value()):.3g})")
            if cfg.outputs.t_avg is not None and cfg.outputs.t_avg >= cfg.numerics.T:
                lines.append(f"<span style='color:{c['bad']}'>t_avg must be below T</span>")
        info = be.param_info()
        vals = {**{k: w.value() for k, w in self.geom.items()}, **{k: w.value() for k, w in self.phys.items()}}
        out = [k for k, x in vals.items() if k in info and not info[k].bounds[0] <= x <= info[k].bounds[1]]
        if out:
            lines.append(f"<span style='color:{c['warn']}'>outside the advisory (verified) range: "
                         f"{', '.join(out)}</span>")
        lines.append(f"run identity (config hash): <tt>{d['hash']}</tt>")
        self.derived.setText("<br>".join(lines))
        self.config_changed.emit(cfg)

    # -- mesh preview -------------------------------------------------------------------------------------------
    def request_preview(self) -> None:
        self._mesh_rid += 1
        self.quality.setText("mesh: building ...")
        th = _MeshThread(self.config(), self._mesh_rid, self)
        th.done.connect(self._on_preview)
        th.finished.connect(lambda th=th: self._threads.remove(th) if th in self._threads else None)
        self._threads.append(th)
        th.start()

    def _on_preview(self, pv: be.MeshPreview, rid: int) -> None:
        if rid != self._mesh_rid:            # a newer request is pending
            return
        self.last_preview = pv
        c = plot_colors()
        if pv.ok:
            q = pv.quality
            self.quality.setText(
                f"<span style='color:{c['ok']}'>mesh OK</span> ({pv.wall:.2f} s): {int(q['nv'])} vertices, "
                f"{int(q['nt'])} cells; angles {q['min_angle_deg']:.1f}..{q['max_angle_deg']:.1f} deg, "
                f"min det ratio {q['min_det_ratio']:.3f}, curved Jacobian ratio {q['min_curved_jac_ratio']:.3f}")
        else:
            self.quality.setText(f"<span style='color:{c['bad']}'>{pv.status}</span>: {pv.message}")
        self._draw_preview(pv)

    def _draw_preview(self, pv: be.MeshPreview | None) -> None:
        self.plot.clear()
        ax = self.plot.figure.add_subplot(111)
        c = plot_colors()
        g = dict(be.DEFAULT_GEOMETRY)
        g.update(self.config().mesh.geometry)
        if pv is not None and pv.ok:
            tri = Triangulation(pv.points[:, 0], pv.points[:, 1], pv.cells)
            ax.triplot(tri, lw=0.3, color=c["fg"], alpha=0.7)
        th = np.linspace(0, 2 * np.pi, 200)
        rx, ry = g["R"] * math.sqrt(g["aspect"]), g["R"] / math.sqrt(g["aspect"])
        ca, sa = math.cos(g["angle"]), math.sin(g["angle"])
        ex, ey = rx * np.cos(th), ry * np.sin(th)
        ax.fill(g["cx"] + ca * ex - sa * ey, g["cy"] + sa * ex + ca * ey, color=c["highlight"], alpha=0.5)
        ax.plot([0, g["L"], g["L"], 0, 0], [0, 0, g["H"], g["H"], 0], color=c["fg"], lw=0.8)
        ax.set_aspect("equal")
        if self.zoom.isChecked():
            ax.set_xlim(g["cx"] - 4 * g["R"], g["cx"] + 10 * g["R"])
            ax.set_ylim(0, g["H"])
        else:
            ax.set_xlim(0, g["L"])
            ax.set_ylim(0, g["H"])
        if pv is not None and not pv.ok:
            ax.set_title(f"{pv.status}: {pv.message}", fontsize=8, color=c["bad"])
        self.plot.finish()
