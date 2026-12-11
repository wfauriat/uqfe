"""Tab 3 (Campaign): model & parameter space, design preview, resumable StudyJob, dataset browser."""

from __future__ import annotations

import os
import time
from typing import Any

import numpy as np
from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableView,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ufe_gui import backend_study as bs
from ufe_gui.canvas import PlotPanel
from ufe_gui.pair_panel import PairPanel
from ufe_gui.state import AppState
from ufe_gui.theme import plot_colors
from ufe_gui.widgets import ParamTable, ProgressStrip

__all__ = ["CampaignTab", "DatasetTableModel"]


class _CornerCheckThread(QThread):
    done = Signal(object, int)

    def __init__(self, model_cfg: dict[str, Any], rows: list[dict[str, Any]], rid: int, parent=None) -> None:
        super().__init__(parent)
        self.model_cfg, self.rows, self.rid = model_cfg, rows, rid

    def run(self) -> None:
        try:
            res = bs.validate_geometry_corners(self.model_cfg, self.rows)
        except Exception as e:  # noqa: BLE001
            res = {"error": str(e)}
        self.done.emit(res, self.rid)


class DatasetTableModel(QAbstractTableModel):
    """Virtual table model for arbitrarily large ``uqkit`` datasets (physical parameters + status + scalars)."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._headers: list[str] = []
        self._rows: list[list[str]] = []
        self._orig_indices: list[int] = []

    def set_dataset(self, ds: Any, status_filter: str = "ALL") -> None:
        self.beginResetModel()
        self._headers = []
        self._rows = []
        self._orig_indices = []
        if ds is not None and ds.n > 0:
            self._headers = ["row", *ds.space.names, "status", "cost (s)", *ds.scalar_names]
            for i in range(ds.n):
                st_name = _status_name(int(ds.status[i]))
                if status_filter != "ALL" and st_name != status_filter:
                    continue
                self._orig_indices.append(i)
                vals = [
                    str(i),
                    *[f"{float(x):.5g}" for x in ds.theta[i]],
                    st_name,
                    f"{float(ds.cost[i]):.3g}",
                    *[f"{float(x):.5g}" if np.isfinite(x) else "NaN" for x in ds.scalars[i]],
                ]
                self._rows.append(vals)
        self.endResetModel()

    def original_row(self, view_row: int) -> int:
        if 0 <= view_row < len(self._orig_indices):
            return self._orig_indices[view_row]
        return -1

    def rowCount(self, parent: QModelIndex | None = None) -> int:  # noqa: N802 - Qt override
        return 0 if (parent is not None and parent.isValid()) else len(self._rows)

    def columnCount(self, parent: QModelIndex | None = None) -> int:  # noqa: N802 - Qt override
        return 0 if (parent is not None and parent.isValid()) else len(self._headers)

    def headerData(self, section: int, orientation: Qt.Orientation, role: int = Qt.ItemDataRole.DisplayRole):  # noqa: N802
        if role == Qt.ItemDataRole.DisplayRole and orientation == Qt.Orientation.Horizontal:
            if 0 <= section < len(self._headers):
                return self._headers[section]
        return None

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole):
        if not index.isValid() or role != Qt.ItemDataRole.DisplayRole:
            return None
        return self._rows[index.row()][index.column()]


_STATUS_NAMES = {0: "OK", 1: "CFL_BLOWUP", 2: "MESH_FAIL", 3: "NO_CONVERGENCE", 4: "TIMEOUT", 5: "OTHER"}


def _status_name(code: int) -> str:
    return _STATUS_NAMES.get(code, str(code))


class CampaignTab(QWidget):
    """Tab 3: configure and run a resumable UQ campaign, inspect or import datasets."""

    log = Signal(str)

    def __init__(self, state: AppState, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.state = state
        self.job: bs.StudyJob | None = None
        self.pilot_job: bs.PilotJob | None = None
        self._pilot_wall: float | None = None
        self._custom_store = False
        self._corner_rid = 0
        self._corner_threads: list[_CornerCheckThread] = []
        self._last_preview: dict[str, Any] | None = None
        self._last_live_draw = 0.0
        self._live_done = 0
        self._live_n = 0
        self._live_existing = 0
        self._scalar_checks: dict[str, QCheckBox] = {}
        self._field_checks: dict[str, QCheckBox] = {}
        self._last_study_wall = 0.0
        self._last_study_hash = ""

        # ---- Left side: configuration form in a scroll area ---------------------------------------------------
        left = QWidget()
        ll = QVBoxLayout(left)

        # 1. Model group
        g_mod = QGroupBox("Model")
        f_mod = QFormLayout(g_mod)
        self.model_kind = QComboBox()
        self.model_kind.addItem("CylinderModel (steady)", "cylinder:steady")
        self.model_kind.addItem("CylinderModel (unsteady)", "cylinder:unsteady")
        self.model_kind.addItem("Test: IshigamiModel (3-D scalar)", "ishigami:steady")
        self.model_kind.addItem("Test: SyntheticFieldModel (4-D field)", "synthetic_field:steady")
        self.level = QComboBox()
        for lv in ("level0", "level1", "level2"):
            self.level.addItem(lv, lv)
        self.level_warn = QLabel("")
        self.level_warn.setWordWrap(True)
        self.stability = QSpinBox()
        self.stability.setRange(0, 4)
        self.stability.setSpecialValueText("off")
        self.T_spin = QDoubleSpinBox()
        self.T_spin.setRange(0.1, 200.0)
        self.T_spin.setValue(8.0)
        self.t_avg_spin = QDoubleSpinBox()
        self.t_avg_spin.setRange(0.0, 200.0)
        self.t_avg_spin.setValue(5.0)
        self.dt_auto = QCheckBox("auto dt (5e-4 / max(1, Ubar_max))")
        self.dt_auto.setChecked(True)
        self.dt_spin = QDoubleSpinBox()
        self.dt_spin.setDecimals(6)
        self.dt_spin.setRange(1e-6, 1e-1)
        self.dt_spin.setValue(5e-4)
        self.dt_spin.setEnabled(False)
        self.cycle_phases = QSpinBox()
        self.cycle_phases.setRange(0, 64)
        self.cycle_phases.setValue(16)
        self.require_shedding = QCheckBox("require shedding")
        self.require_shedding.setChecked(True)
        self.flaky_on = QCheckBox("wrap with FlakyModel, p =")
        self.flaky_p = QDoubleSpinBox()
        self.flaky_p.setRange(0.0, 0.9)
        self.flaky_p.setSingleStep(0.05)
        self.flaky_p.setValue(0.2)
        self.flaky_p.setEnabled(False)
        flaky_row = QWidget()
        frl = QHBoxLayout(flaky_row)
        frl.setContentsMargins(0, 0, 0, 0)
        frl.addWidget(self.flaky_on)
        frl.addWidget(self.flaky_p)
        self.include_geom = QCheckBox("include geometry parameters (R, cy, aspect, angle)")
        self.outputs_box = QWidget()
        self.outputs_lay = QVBoxLayout(self.outputs_box)
        self.outputs_lay.setContentsMargins(0, 0, 0, 0)

        f_mod.addRow("model", self.model_kind)
        f_mod.addRow("mesh level", self.level)
        f_mod.addRow("", self.level_warn)
        f_mod.addRow("stability eigvals", self.stability)
        f_mod.addRow("end time T", self.T_spin)
        f_mod.addRow("t_avg", self.t_avg_spin)
        f_mod.addRow(self.dt_auto, self.dt_spin)
        f_mod.addRow("cycle phases", self.cycle_phases)
        f_mod.addRow("", self.require_shedding)
        f_mod.addRow("", self.include_geom)
        f_mod.addRow("failure test", flaky_row)
        f_mod.addRow("outputs", self.outputs_box)

        # 2. Parameter space group
        g_sp = QGroupBox("Parameter space (physical units)")
        sp_lay = QVBoxLayout(g_sp)
        self.param_table = ParamTable()
        self.param_table.setMinimumHeight(180)
        sp_bar = QHBoxLayout()
        self.check_corners_btn = QPushButton("Check box corners")
        self.corner_info = QLabel("Re range: -")
        self.corner_info.setWordWrap(True)
        sp_bar.addWidget(self.check_corners_btn)
        sp_bar.addWidget(self.corner_info, 1)
        sp_lay.addWidget(self.param_table)
        sp_lay.addLayout(sp_bar)

        # 3. Design group
        g_des = QGroupBox("Design of experiments")
        f_des = QFormLayout(g_des)
        self.design_combo = QComboBox()
        self.design_combo.addItems(list(bs.DESIGN_NAMES))
        self.n_spin = QSpinBox()
        self.n_spin.setRange(2, 100_000)
        self.n_spin.setValue(32)
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 1_000_000)
        self.seed_spin.setValue(0)
        self.lhs_opt = QComboBox()
        self.lhs_opt.addItem("none", "")
        self.lhs_opt.addItem("random-cd", "random-cd")
        self.lhs_opt.addItem("lloyd", "lloyd")
        self.morris_levels = QSpinBox()
        self.morris_levels.setRange(2, 16)
        self.morris_levels.setValue(4)
        self.morris_r = QSpinBox()
        self.morris_r.setRange(1, 500)
        self.morris_r.setValue(8)
        des_btns = QHBoxLayout()
        self.preview_design_btn = QPushButton("Preview plan")
        self.pilot_btn = QPushButton("Pilot run (nominal)")
        des_btns.addWidget(self.preview_design_btn)
        des_btns.addWidget(self.pilot_btn)
        self.cost_label = QLabel("")
        self.cost_label.setWordWrap(True)
        f_des.addRow("design", self.design_combo)
        f_des.addRow("samples n", self.n_spin)
        f_des.addRow("seed", self.seed_spin)
        f_des.addRow("LHS optimize", self.lhs_opt)
        f_des.addRow("Morris levels", self.morris_levels)
        f_des.addRow("Morris r", self.morris_r)
        f_des.addRow(des_btns)
        f_des.addRow("cost estimate", self.cost_label)

        # 4. Run settings group
        g_run = QGroupBox("Execution and store")
        f_run = QFormLayout(g_run)
        store_row = QWidget()
        srl = QHBoxLayout(store_row)
        srl.setContentsMargins(0, 0, 0, 0)
        self.store_edit = QLineEdit()
        self.store_browse = QPushButton("Browse…")
        srl.addWidget(self.store_edit, 1)
        srl.addWidget(self.store_browse)
        self.workers_spin = QSpinBox()
        ncpu = os.cpu_count() or 1
        self.workers_spin.setRange(1, max(1, ncpu))
        self.workers_spin.setValue(max(1, ncpu - 1))
        self.chunk_spin = QSpinBox()
        self.chunk_spin.setRange(0, 10_000)
        self.chunk_spin.setSpecialValueText("auto")
        self.chunk_spin.setValue(0)
        self.chunk_spin.setToolTip(
            "Rows written to the store (and table / scatter refreshed) once per chunk; work lost on a crash is at most "
            "one chunk. auto = max(8, 4 x workers). Progress is reported after every finished run regardless."
        )
        self.hash_label = QLabel("")
        f_run.addRow("store dir", store_row)
        f_run.addRow("workers", self.workers_spin)
        f_run.addRow("chunk size", self.chunk_spin)
        f_run.addRow("config hash", self.hash_label)

        for g in (g_mod, g_sp, g_des, g_run):
            ll.addWidget(g)
        ll.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidget(left)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(420)

        # ---- Right side: progress strip + tabs (Design / Live scatter / Dataset) ------------------------------
        right = QWidget()
        rl = QVBoxLayout(right)
        self.strip = ProgressStrip("Run campaign  ▶", "Stop  ■")
        rl.addWidget(self.strip)

        self.right_tabs = QTabWidget()

        # Tab A: Design preview
        des_page = QWidget()
        dpl = QVBoxLayout(des_page)
        dp_bar = QHBoxLayout()
        self.des_x = QComboBox()
        self.des_y = QComboBox()
        self.des_metrics = QLabel("click 'Preview plan' to inspect space-filling metrics")
        self.des_metrics.setWordWrap(True)
        dp_bar.addWidget(QLabel("x:"))
        dp_bar.addWidget(self.des_x)
        dp_bar.addWidget(QLabel("y:"))
        dp_bar.addWidget(self.des_y)
        dp_bar.addWidget(self.des_metrics, 1)
        self.design_plot = PlotPanel(figsize=(7, 4))
        dpl.addLayout(dp_bar)
        dpl.addWidget(self.design_plot, 1)
        self.right_tabs.addTab(des_page, "Design preview")

        # Tab B: Live / Dataset scatter
        sc_page = QWidget()
        scl = QVBoxLayout(sc_page)
        sc_bar = QHBoxLayout()
        self.sc_x = QComboBox()
        self.sc_y = QComboBox()
        self.sc_c = QComboBox()
        sc_bar.addWidget(QLabel("x:"))
        sc_bar.addWidget(self.sc_x)
        sc_bar.addWidget(QLabel("y:"))
        sc_bar.addWidget(self.sc_y)
        sc_bar.addWidget(QLabel("colour:"))
        sc_bar.addWidget(self.sc_c)
        sc_bar.addStretch(1)
        self.scatter_plot = PlotPanel(figsize=(7, 4))
        scl.addLayout(sc_bar)
        scl.addWidget(self.scatter_plot, 1)
        self.right_tabs.addTab(sc_page, "Scatter")

        # Tab C: Dataset table
        ds_page = QWidget()
        dsl = QVBoxLayout(ds_page)
        ds_bar = QHBoxLayout()
        self.open_store_btn = QPushButton("Open store…")
        self.import_csv_btn = QPushButton("Import campaign CSV…")
        self.export_csv_btn = QPushButton("Export CSV…")
        self.open_row_btn = QPushButton("Open row as single run")
        self.status_filter = QComboBox()
        self.status_filter.addItems(["ALL", "OK", "CFL_BLOWUP", "MESH_FAIL", "NO_CONVERGENCE", "TIMEOUT", "OTHER"])
        ds_bar.addWidget(self.open_store_btn)
        ds_bar.addWidget(self.import_csv_btn)
        ds_bar.addWidget(self.export_csv_btn)
        ds_bar.addWidget(self.open_row_btn)
        ds_bar.addStretch(1)
        ds_bar.addWidget(QLabel("status:"))
        ds_bar.addWidget(self.status_filter)
        self.ds_summary = QLabel("no dataset loaded")
        self.ds_summary.setWordWrap(True)
        self.table_model = DatasetTableModel(self)
        self.table_view = QTableView()
        self.table_view.setModel(self.table_model)
        self.table_view.setSelectionBehavior(QTableView.SelectionBehavior.SelectRows)
        self.table_view.setSelectionMode(QTableView.SelectionMode.SingleSelection)
        self.table_view.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        dsl.addLayout(ds_bar)
        dsl.addWidget(self.ds_summary)
        dsl.addWidget(self.table_view, 1)
        self.right_tabs.addTab(ds_page, "Dataset")

        # Tab D: regime pair (steady + adaptive unsteady campaign over one box)
        self.pair_panel = PairPanel(state)
        self.pair_panel.log.connect(self.log)
        self.right_tabs.addTab(self.pair_panel, "Regime pair")

        rl.addWidget(self.right_tabs, 1)

        split = QSplitter()
        split.addWidget(scroll)
        split.addWidget(right)
        split.setStretchFactor(1, 1)
        lay = QVBoxLayout(self)
        lay.addWidget(split)

        # ---- Timers and wiring --------------------------------------------------------------------------------
        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(150)
        self._poll_timer.timeout.connect(self._poll)

        self.model_kind.currentIndexChanged.connect(self._on_model_changed)
        self.level.currentIndexChanged.connect(self._refresh_config)
        self.stability.valueChanged.connect(self._on_stability_changed)
        self.T_spin.valueChanged.connect(self._refresh_config)
        self.t_avg_spin.valueChanged.connect(self._refresh_config)
        self.dt_auto.toggled.connect(self._on_dt_auto)
        self.dt_spin.valueChanged.connect(self._refresh_config)
        self.cycle_phases.valueChanged.connect(self._refresh_config)
        self.require_shedding.toggled.connect(self._refresh_config)
        self.include_geom.toggled.connect(self._on_include_geom_changed)
        self.flaky_on.toggled.connect(self._on_flaky_toggled)
        self.flaky_p.valueChanged.connect(self._refresh_config)
        self.param_table.changed.connect(self._refresh_config)

        self.design_combo.currentIndexChanged.connect(self._refresh_config)
        self.n_spin.valueChanged.connect(self._refresh_config)
        self.seed_spin.valueChanged.connect(self._refresh_config)
        self.lhs_opt.currentIndexChanged.connect(self._refresh_config)
        self.morris_levels.valueChanged.connect(self._refresh_config)
        self.morris_r.valueChanged.connect(self._refresh_config)
        self.workers_spin.valueChanged.connect(self._refresh_config)
        self.chunk_spin.valueChanged.connect(self._refresh_config)
        self.store_edit.textEdited.connect(self._on_store_edited)
        self.store_browse.clicked.connect(self._browse_store)

        self.check_corners_btn.clicked.connect(self.check_corners)
        self.preview_design_btn.clicked.connect(self.preview_design)
        self.pilot_btn.clicked.connect(self.run_pilot)
        self.strip.start_clicked.connect(self.start_campaign)
        self.strip.stop_clicked.connect(self.stop)

        self.des_x.currentIndexChanged.connect(self._draw_design)
        self.des_y.currentIndexChanged.connect(self._draw_design)
        self.sc_x.currentIndexChanged.connect(self._draw_scatter)
        self.sc_y.currentIndexChanged.connect(self._draw_scatter)
        self.sc_c.currentIndexChanged.connect(self._draw_scatter)

        self.open_store_btn.clicked.connect(self._open_store_dialog)
        self.import_csv_btn.clicked.connect(self._import_csv_dialog)
        self.export_csv_btn.clicked.connect(self._export_csv_dialog)
        self.open_row_btn.clicked.connect(self.open_selected_row)
        self.status_filter.currentTextChanged.connect(self._refresh_table)

        self._on_model_changed()

    # ---- Model & config builders ------------------------------------------------------------------------------
    def _model_kind_mode(self) -> tuple[str, str]:
        kind, mode = str(self.model_kind.currentData()).split(":", 1)
        return kind, mode

    def _rebuild_output_checkboxes(self) -> None:
        while self.outputs_lay.count():
            item = self.outputs_lay.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        kind, mode = self._model_kind_mode()
        sc_list, fl_list = bs.default_outputs(kind, mode, stability=self.stability.value())
        self._scalar_checks = {}
        self._field_checks = {}

        if sc_list:
            row_sc = QWidget()
            hl = QHBoxLayout(row_sc)
            hl.setContentsMargins(0, 0, 0, 0)
            hl.addWidget(QLabel("scalars:"))
            for s in sc_list:
                cb = QCheckBox(s)
                cb.setChecked(True)
                cb.toggled.connect(self._refresh_config)
                hl.addWidget(cb)
                self._scalar_checks[s] = cb
            hl.addStretch(1)
            self.outputs_lay.addWidget(row_sc)
        if fl_list:
            row_fl = QWidget()
            hl2 = QHBoxLayout(row_fl)
            hl2.setContentsMargins(0, 0, 0, 0)
            hl2.addWidget(QLabel("fields:"))
            for f in fl_list:
                cb = QCheckBox(f)
                cb.setChecked(True)
                cb.toggled.connect(self._refresh_config)
                hl2.addWidget(cb)
                self._field_checks[f] = cb
            hl2.addStretch(1)
            self.outputs_lay.addWidget(row_fl)

    def _on_model_changed(self, *_) -> None:
        kind, mode = self._model_kind_mode()
        is_cyl = kind == "cylinder"
        is_steady = mode == "steady"
        self.level.setEnabled(is_cyl)
        self.stability.setEnabled(is_cyl and is_steady)
        for w in (self.T_spin, self.t_avg_spin, self.dt_auto, self.cycle_phases, self.require_shedding):
            w.setEnabled(is_cyl and not is_steady)
        self.dt_spin.setEnabled(is_cyl and not is_steady and not self.dt_auto.isChecked())
        self.include_geom.setEnabled(is_cyl)
        self.check_corners_btn.setEnabled(is_cyl)
        self._pilot_wall = None
        self._custom_store = False
        self._rebuild_output_checkboxes()
        self.param_table.set_specs(bs.default_param_rows(kind, mode, include_geometry=self.include_geom.isChecked()))
        self._refresh_config()

    def _on_stability_changed(self, *_) -> None:
        self._rebuild_output_checkboxes()
        self._refresh_config()

    def _on_include_geom_changed(self, *_) -> None:
        kind, mode = self._model_kind_mode()
        if kind == "cylinder":
            rows = bs.default_param_rows(kind, mode, include_geometry=self.include_geom.isChecked())
            self.param_table.set_specs(rows)
            self._refresh_config()

    def _on_dt_auto(self, checked: bool) -> None:
        kind, mode = self._model_kind_mode()
        self.dt_spin.setEnabled(kind == "cylinder" and mode == "unsteady" and not checked)
        self._refresh_config()

    def _on_flaky_toggled(self, checked: bool) -> None:
        self.flaky_p.setEnabled(checked)
        self._refresh_config()

    def _on_store_edited(self, _text: str) -> None:
        self._custom_store = True

    def model_config(self) -> dict[str, Any]:
        kind, mode = self._model_kind_mode()
        cfg: dict[str, Any] = {"kind": kind}
        if kind == "cylinder":
            cfg.update(
                mode=mode,
                level=self.level.currentData(),
                scalars=[k for k, cb in self._scalar_checks.items() if cb.isChecked()],
                fields=[k for k, cb in self._field_checks.items() if cb.isChecked()],
            )
            if mode == "steady":
                cfg["stability"] = int(self.stability.value())
            else:
                cfg.update(
                    T=float(self.T_spin.value()),
                    t_avg=float(self.t_avg_spin.value()),
                    dt=None if self.dt_auto.isChecked() else float(self.dt_spin.value()),
                    cycle_phases=int(self.cycle_phases.value()),
                    require_shedding=self.require_shedding.isChecked(),
                )
        if self.flaky_on.isChecked():
            cfg["flaky_p"] = float(self.flaky_p.value())
            cfg["flaky_mode"] = "status"
        return cfg

    def design_config(self) -> dict[str, Any]:
        name = self.design_combo.currentText()
        cfg: dict[str, Any] = {"name": name, "seed": int(self.seed_spin.value())}
        if name == "LatinHypercube":
            cfg["optimize"] = self.lhs_opt.currentData() or None
        elif name == "MorrisTrajectories":
            cfg["levels"] = int(self.morris_levels.value())
            cfg["r"] = int(self.morris_r.value())
        return cfg

    def _refresh_config(self, *_) -> None:
        c = plot_colors()
        kind, mode = self._model_kind_mode()
        lv = self.level.currentData()
        if kind == "cylinder" and lv in ("level1", "level2"):
            mult = "2.5x" if lv == "level1" else "9x"
            self.level_warn.setText(
                f"<span style='color:{c['warn']}'>cost warning: {lv} is ~{mult} slower than level0</span>"
            )
        else:
            self.level_warn.setText("")

        dname = self.design_combo.currentText()
        self.lhs_opt.setEnabled(dname == "LatinHypercube")
        self.morris_levels.setEnabled(dname == "MorrisTrajectories")
        self.morris_r.setEnabled(dname == "MorrisTrajectories")

        mcfg = self.model_config()
        rows = self.param_table.specs()
        try:
            space, fixed = bs.rows_to_space_and_fixed(rows)
            payload = bs.build_study_payload(
                mcfg, space, fixed, self.design_config(),
                n=self.n_spin.value(), seed=self.seed_spin.value(),
                store_path=self.store_edit.text() or "runs/gui_studies/default",
                workers=self.workers_spin.value(),
                chunk_size=self.chunk_spin.value() or None,
            )
            h = bs.study_config_hash({k: payload[k] for k in ("model", "space", "fixed", "design", "seed")})
            self.hash_label.setText(f"<tt>{h}</tt>")
            if not self._custom_store:
                self.store_edit.setText(bs.default_store_dir(
                    {k: payload[k] for k in ("model", "space", "fixed", "design", "seed")}
                ))
            cost = bs.estimate_cost(mcfg, self.n_spin.value(), self.workers_spin.value(), self._pilot_wall)
            src = "pilot" if self._pilot_wall else "table"
            self.cost_label.setText(
                f"~{cost['total_min']:.1f} min on {self.workers_spin.value()} workers "
                f"({cost['per_run_s']:.2g} s/run, {src}), ~{cost['memory_mb']} MB RAM"
            )
            if kind == "cylinder":
                # Quick Re range without building meshes
                by_name = {r["name"]: r for r in rows}
                if "Ubar" in by_name and "nu" in by_name:
                    u0, u1 = (by_name["Ubar"]["p1"], by_name["Ubar"]["p2"]) if by_name["Ubar"]["include"] else (
                        by_name["Ubar"]["nominal"], by_name["Ubar"]["nominal"])
                    n0, n1 = (by_name["nu"]["p1"], by_name["nu"]["p2"]) if by_name["nu"]["include"] else (
                        by_name["nu"]["nominal"], by_name["nu"]["nominal"])
                    r0, r1 = (by_name["R"]["p1"], by_name["R"]["p2"]) if by_name.get("R", {}).get("include") else (
                        by_name.get("R", {}).get("nominal", 0.05), by_name.get("R", {}).get("nominal", 0.05))
                    re_lo = u0 * 2 * r0 / max(n1, 1e-12)
                    re_hi = u1 * 2 * r1 / max(n0, 1e-12)
                    txt = f"Re in [{re_lo:.1f}, {re_hi:.1f}]"
                    if re_lo < 48.7 < re_hi:
                        txt += (f" — <span style='color:{c['warn']}'>straddles Hopf (~48.7): "
                                "consider stability &gt; 0 &amp; regime split</span>")
                    self.corner_info.setText(txt)
            else:
                self.corner_info.setText(f"{space.d} active parameters")
        except Exception as e:  # noqa: BLE001
            self.hash_label.setText(f"<span style='color:{c['bad']}'>invalid: {e}</span>")

    # ---- Corner check, design preview, pilot run --------------------------------------------------------------
    def check_corners(self) -> None:
        self._corner_rid += 1
        self.corner_info.setText("checking mesh corners …")
        th = _CornerCheckThread(self.model_config(), self.param_table.specs(), self._corner_rid, self)
        th.done.connect(self._on_corners_done)
        th.finished.connect(lambda th=th: self._corner_threads.remove(th) if th in self._corner_threads else None)
        self._corner_threads.append(th)
        th.start()

    def _on_corners_done(self, res: dict[str, Any], rid: int) -> None:
        if rid != self._corner_rid:
            return
        c = plot_colors()
        if "error" in res:
            self.corner_info.setText(f"<span style='color:{c['bad']}'>error: {res['error']}</span>")
            return
        ok_c = res["n_checked"] - res["n_failed"]
        msg = f"Re in [{res['re_min']:.1f}, {res['re_max']:.1f}]; corners: {ok_c}/{res['n_checked']} OK"
        if res["n_failed"]:
            msg += f" (<span style='color:{c['bad']}'>{res['n_failed']} MESH_FAIL</span>)"
            self.log.emit(f"corner check: {res['n_failed']} failed corners: {res['failures'][:2]}")
        if res["straddles_hopf"]:
            msg += f"; <span style='color:{c['warn']}'>straddles Hopf (~48.7)</span>"
        self.corner_info.setText(msg)

    def preview_design(self) -> None:
        try:
            space, _ = bs.rows_to_space_and_fixed(self.param_table.specs())
            pv = bs.preview_design(space, self.design_config(), self.n_spin.value(), self.seed_spin.value())
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "Design preview", str(e))
            return
        self._last_preview = pv
        for cb in (self.des_x, self.des_y):
            cb.blockSignals(True)
            cb.clear()
            cb.addItems(pv["names"])
            cb.blockSignals(False)
        if len(pv["names"]) > 1:
            self.des_y.setCurrentIndex(1)
        m = pv["metrics"]
        m_txt = ", ".join(f"{k}={v:.4g}" for k, v in m.items() if isinstance(v, (int, float)))
        self.des_metrics.setText(f"n = {pv['n']}  ({m_txt})")
        self._draw_design()
        self.right_tabs.setCurrentIndex(0)

    def _draw_design(self, *_) -> None:
        pl = self.design_plot
        pl.clear()
        ax = pl.figure.add_subplot(111)
        c = plot_colors()
        pv = self._last_preview
        if pv is None or not pv["names"]:
            ax.text(0.5, 0.5, "click 'Preview plan' to plot the 2-D design projection",
                    ha="center", va="center", transform=ax.transAxes, color=c["fg"])
            ax.set_axis_off()
            pl.finish()
            return
        ix = max(0, self.des_x.currentIndex())
        iy = max(0, self.des_y.currentIndex())
        th = pv["theta"]
        ax.scatter(th[:, ix], th[:, iy], s=18, color=c["highlight"], alpha=0.8)
        ax.set_xlabel(pv["names"][ix])
        ax.set_ylabel(pv["names"][iy])
        ax.set_title(f"{self.design_combo.currentText()} design (n = {pv['n']})", fontsize=9)
        ax.grid(True, color=c["grid"], lw=0.4)
        pl.finish()

    def run_pilot(self) -> None:
        if self.running:
            return
        try:
            space, fixed = bs.rows_to_space_and_fixed(self.param_table.specs())
            mcfg = self.model_config()
            if mcfg.get("kind") == "cylinder" and mcfg.get("mode") == "unsteady" and mcfg["t_avg"] >= mcfg["T"]:
                raise ValueError("t_avg must be strictly less than T")
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "Pilot run", str(e))
            return
        self.pilot_job = bs.PilotJob(mcfg, space, fixed).start()
        self.strip.set_running(True, busy=True)
        self.strip.set_status("PILOT", "warn", "running nominal point …")
        self.log.emit("pilot run started at nominal point")
        self._poll_timer.start()

    # ---- Campaign execution -----------------------------------------------------------------------------------
    @property
    def running(self) -> bool:
        return (self.job is not None and self.job.state == "running") or (
            self.pilot_job is not None and self.pilot_job.state == "running"
        ) or self.pair_panel.running

    def start_campaign(self) -> bool:
        if self.running:
            self.log.emit("a campaign or pilot is already running")
            return False
        try:
            space, fixed = bs.rows_to_space_and_fixed(self.param_table.specs())
            mcfg = self.model_config()
            if mcfg.get("kind") == "cylinder" and mcfg.get("mode") == "unsteady" and mcfg["t_avg"] >= mcfg["T"]:
                raise ValueError("t_avg must be strictly less than T")
            store_path = self.store_edit.text().strip()
            if not store_path:
                raise ValueError("store directory cannot be empty")
            payload = bs.build_study_payload(
                mcfg, space, fixed, self.design_config(),
                n=self.n_spin.value(), seed=self.seed_spin.value(),
                store_path=store_path, workers=self.workers_spin.value(),
                chunk_size=self.chunk_spin.value() or None,
            )
            diffs = bs.check_store_compatibility(store_path, payload)
            if diffs:
                QMessageBox.warning(
                    self, "Store config mismatch",
                    "Existing store has a different configuration (will not overwrite):\n\n" + "\n".join(diffs[:12]),
                )
                return False
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "Campaign configuration", str(e))
            return False

        self._live_done = 0
        self._live_existing = 0
        self._live_n = payload["n"]
        self.job = bs.StudyJob(payload).start()
        self.strip.set_running(True, busy=True)        # busy until the first run finishes (then determinate)
        self.strip.set_status("RUNNING", "warn",
                              f"0 / {self._live_n}: waiting for the first run to finish ({payload['workers']} workers)")
        self.log.emit(f"campaign started: {mcfg['kind']}, n={payload['n']}, workers={payload['workers']}, "
                      f"store={store_path}")
        self._poll_timer.start()
        return True

    def stop(self) -> None:
        if self.job is not None and self.job.state == "running":
            self.job.cancel()
            self._finish_study()
        if self.pilot_job is not None and self.pilot_job.state == "running":
            self.pilot_job.cancel()
            self._finish_pilot()
        self.pair_panel.stop()

    def _poll(self) -> None:
        if self.pilot_job is not None:
            self.pilot_job.poll()
            if self.pilot_job.state == "running":
                self.strip.set_status("PILOT", "warn", f"{self.pilot_job.elapsed:.1f} s elapsed")
                return
            self._finish_pilot()
            return

        job = self.job
        if job is None:
            self._poll_timer.stop()
            return
        for ev in job.poll():
            if ev.get("stage") == "setup":
                self._live_n = int(ev.get("n", self._live_n))
                self._last_study_hash = str(ev.get("config_hash", ""))[:16]
                self._live_existing = min(int(ev.get("n_existing", 0)), self._live_n)
                if self._live_existing > 0:             # resumed: rows already in the store count as done
                    self._live_done = self._live_existing
                    self.strip.set_fraction(self._live_done / max(self._live_n, 1))
            elif ev.get("stage") == "progress":
                self._live_done = int(ev["done"])
                self._live_n = int(ev["n"])
                self.strip.set_fraction(self._live_done / max(self._live_n, 1))
        if job.state == "running":
            el = job.elapsed
            new = self._live_done - self._live_existing
            todo = self._live_n - self._live_existing
            if new > 0 and todo > 0:                    # ETA from the runs computed in this session only
                eta = el * (todo - new) / new
                self.strip.set_status("RUNNING", "warn",
                                      f"{self._live_done} / {self._live_n} ({el:.0f} s, ~{eta:.0f} s left)")
            else:
                self.strip.set_status("RUNNING", "warn", f"{self._live_done} / {self._live_n} ({el:.0f} s): "
                                      "waiting for the first run to finish")
            if self._live_done > 0 and time.time() - self._last_live_draw > 1.0:
                self._last_live_draw = time.time()
                self._try_refresh_live_scatter()
            return
        self._finish_study()

    def _try_refresh_live_scatter(self) -> None:
        if self.job is None:
            return
        try:
            ds, _ = bs.load_store(self.job.store_path)
            self._set_active_dataset(ds, store_path=self.job.store_path, model_config=self.model_config(),
                                     emit_state=False)
        except Exception:  # noqa: BLE001 - store may be mid-write
            pass

    def _finish_pilot(self) -> None:
        self._poll_timer.stop()
        job = self.pilot_job
        self.pilot_job = None
        self.strip.set_running(False)
        if job is None:
            return
        if job.state == "done":
            r = job.result
            self._pilot_wall = float(r["wall"])
            self.strip.set_status(r["status"], "ok" if r["status"] == "OK" else "bad",
                                  f"pilot {r['wall']:.2f} s")
            self.log.emit(f"pilot finished: {r['status']} in {r['wall']:.2f} s; scalars={r['scalars']}")
            self._refresh_config()
        elif job.state == "cancelled":
            self.strip.set_status("CANCELLED", "warn", "pilot cancelled")
        else:
            last_line = job.error.strip().splitlines()[-1] if job.error else ""
            self.strip.set_status("ERROR", "bad", last_line)
            self.log.emit(f"pilot {job.state}:\n{job.error}")
            QMessageBox.warning(self, "Pilot error", last_line or job.state)

    def _finish_study(self) -> None:
        self._poll_timer.stop()
        job = self.job
        self.strip.set_running(False)
        if job is None:
            return
        if job.state == "done":
            res: bs.StudyResult = job.result
            self._last_study_wall = res.wall
            self._last_study_hash = res.config_hash[:16]
            self.strip.set_fraction(1.0)
            fails_txt = (
                (", failures: " + ", ".join(f"{k}={v}" for k, v in res.failures.items())) if res.failures else ""
            )
            run_txt = (
                f"{res.n_computed} new, {res.n_existing} resumed"
                if res.n_existing > 0 else f"{res.n_computed} new"
            )
            self.strip.set_status(
                "DONE", "ok" if not res.failures else "warn",
                f"{res.n_ok}/{res.n_rows} OK ({run_txt}) in {res.wall:.1f} s{fails_txt}",
            )
            self.log.emit(f"campaign done: {res.n_ok}/{res.n_rows} OK ({run_txt}) in {res.wall:.1f} s "
                          f"(hash {res.config_hash[:16]}){fails_txt}")
            try:
                ds, _ = bs.load_store(res.store_path)
                self._set_active_dataset(ds, store_path=res.store_path, model_config=self.model_config(),
                                         emit_state=True)
            except Exception as e:  # noqa: BLE001
                self.log.emit(f"error loading finished store: {e}")
        elif job.state == "cancelled":
            self.strip.set_status("CANCELLED", "warn", f"after {job.elapsed:.1f} s")
            self.log.emit("campaign cancelled")
            try:
                ds, _ = bs.load_store(job.store_path)
                self._set_active_dataset(ds, store_path=job.store_path, model_config=self.model_config(),
                                         emit_state=True)
            except Exception:  # noqa: BLE001
                pass
        else:
            last_line = job.error.strip().splitlines()[-1] if job.error else ""
            self.strip.set_status(job.state.upper(), "bad", last_line)
            self.log.emit(f"campaign {job.state}:\n{job.error}")
            QMessageBox.warning(self, "Campaign error", last_line or job.state)

    # ---- Dataset display, import/export, open row -------------------------------------------------------------
    def _set_active_dataset(
        self,
        ds: Any,
        *,
        store_path: str | None = None,
        model_config: dict[str, Any] | None = None,
        emit_state: bool = True,
    ) -> None:
        self._active_ds = ds
        if emit_state:
            self.state.set_dataset(ds, store_path=store_path, model_config=model_config)
        self._refresh_table()
        self._refresh_scatter_combos()
        self._draw_scatter()

    def _refresh_table(self, *_) -> None:
        ds = getattr(self, "_active_ds", None) or self.state.dataset
        self.table_model.set_dataset(ds, self.status_filter.currentText())
        if ds is None:
            self.ds_summary.setText("no dataset loaded")
            return
        n_ok = int(ds.valid().sum())
        fails = ds.failures()
        fail_str = ", ".join(f"{k}={v}" for k, v in fails.items()) if fails else "none"
        h = str(ds.meta.get("config_hash", self._last_study_hash))[:16] or "-"
        fields_str = ", ".join(ds.field_specs) if ds.field_specs else "none"
        self.ds_summary.setText(
            f"rows: {n_ok}/{ds.n} OK | failures: {fail_str} | fields: {fields_str} | "
            f"hash: {h} | wall: {self._last_study_wall:.1f} s"
        )

    def _refresh_scatter_combos(self) -> None:
        ds = getattr(self, "_active_ds", None) or self.state.dataset
        if ds is None:
            return
        pnames = list(ds.space.names)
        snames = list(ds.scalar_names)
        for cb, items in ((self.sc_x, pnames), (self.sc_y, pnames), (self.sc_c, snames)):
            cur = cb.currentText()
            cb.blockSignals(True)
            cb.clear()
            cb.addItems(items)
            if cur in items:
                cb.setCurrentText(cur)
            cb.blockSignals(False)
        if len(pnames) > 1 and self.sc_y.currentIndex() == 0:
            self.sc_y.setCurrentIndex(1)

    def _draw_scatter(self, *_) -> None:
        pl = self.scatter_plot
        pl.clear()
        ax = pl.figure.add_subplot(111)
        c = plot_colors()
        ds = getattr(self, "_active_ds", None) or self.state.dataset
        if ds is None or ds.n == 0 or not ds.scalar_names:
            ax.text(0.5, 0.5, "run a campaign or open a dataset to plot finished points",
                    ha="center", va="center", transform=ax.transAxes, color=c["fg"])
            ax.set_axis_off()
            pl.finish()
            return
        ix = max(0, self.sc_x.currentIndex())
        iy = max(0, self.sc_y.currentIndex())
        ic = max(0, self.sc_c.currentIndex())
        ok = ds.valid()
        if np.any(ok):
            sc = ax.scatter(ds.theta[ok, ix], ds.theta[ok, iy], c=ds.scalars[ok, ic],
                            cmap="viridis", s=24, edgecolors="none")
            pl.figure._ufe_colorbars.append(pl.figure.colorbar(sc, ax=ax, label=ds.scalar_names[ic]))
        if np.any(~ok):
            ax.scatter(ds.theta[~ok, ix], ds.theta[~ok, iy], marker="x", color=c["bad"], s=36, label="failed")
            ax.legend(frameon=False, fontsize=8)
        ax.set_xlabel(ds.space.names[ix])
        ax.set_ylabel(ds.space.names[iy])
        ax.set_title(f"{ds.scalar_names[ic]} ({int(ok.sum())}/{ds.n} OK)", fontsize=9)
        ax.grid(True, color=c["grid"], lw=0.4)
        pl.finish()

    def _browse_store(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Choose store directory", self.store_edit.text() or "runs")
        if d:
            self._custom_store = True
            self.store_edit.setText(d)

    def _open_store_dialog(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Open uqkit DatasetStore", "runs")
        if d:
            self.load_store_dir(d)

    def load_store_dir(self, path: str) -> bool:
        try:
            ds, extra = bs.load_store(path)
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "Open store", str(e))
            return False
        mcfg = (extra.get("gui_study_config") or {}).get("model")
        self._set_active_dataset(ds, store_path=path, model_config=mcfg, emit_state=True)
        self.right_tabs.setCurrentIndex(2)
        self.log.emit(f"loaded store {path}: {int(ds.valid().sum())}/{ds.n} OK")
        return True

    def _import_csv_dialog(self) -> None:
        p, _ = QFileDialog.getOpenFileName(self, "Import campaign design CSV", "campaign", "CSV files (*.csv)")
        if p:
            self.import_campaign_file(p)

    def import_campaign_file(self, design_csv: str) -> bool:
        try:
            res_csv = os.path.join(os.path.dirname(design_csv), "results.csv")
            ds = bs.import_campaign_csv(design_csv, res_csv if os.path.isfile(res_csv) else None)
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "Import campaign CSV", str(e))
            return False
        mcfg = {"kind": "cylinder", "mode": "steady", "level": "level0", "stability": 4}
        self._set_active_dataset(ds, store_path=design_csv, model_config=mcfg, emit_state=True)
        self.right_tabs.setCurrentIndex(2)
        self.log.emit(f"imported campaign CSV {design_csv}: {ds.n} rows, {ds.space.d} params")
        return True

    def _export_csv_dialog(self) -> None:
        ds = getattr(self, "_active_ds", None) or self.state.dataset
        if ds is None or ds.n == 0:
            QMessageBox.information(self, "Export CSV", "No dataset to export.")
            return
        p, _ = QFileDialog.getSaveFileName(self, "Export dataset CSV", "runs/dataset.csv", "CSV files (*.csv)")
        if p:
            bs.export_dataset_csv(ds, p)
            self.log.emit(f"exported dataset CSV to {p}")

    def open_selected_row(self) -> bool:
        ds = getattr(self, "_active_ds", None) or self.state.dataset
        if ds is None or ds.n == 0:
            QMessageBox.information(self, "Open row", "No dataset loaded.")
            return False
        sel = self.table_view.selectionModel().selectedRows()
        view_row = sel[0].row() if sel else 0
        orig_row = self.table_model.original_row(view_row)
        if orig_row < 0:
            return False
        try:
            cfg = bs.row_to_run_config(ds, orig_row, model_cfg=self.state.model_config)
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "Open row as single run", str(e))
            return False
        self.state.request_single_run(cfg)
        return True

    def redraw_plots(self) -> None:
        self._draw_design()
        self._draw_scatter()
