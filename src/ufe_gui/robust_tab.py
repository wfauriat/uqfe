"""Tab 6 (Robust optimisation): risk-averse design under uncertainty, SAA / surrogate_saa / BO, design map & verify."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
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
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ufe_gui import backend as be
from ufe_gui import backend_robust as br
from ufe_gui.canvas import PlotPanel
from ufe_gui.state import AppState
from ufe_gui.theme import plot_colors
from ufe_gui.widgets import ProgressStrip, ResultTable

__all__ = ["RobustTab"]


def _spin(val: float, lo: float = -1e6, hi: float = 1e6, dec: int = 4) -> QDoubleSpinBox:
    w = QDoubleSpinBox()
    w.setRange(lo, hi)
    w.setDecimals(dec)
    w.setStepType(QDoubleSpinBox.StepType.AdaptiveDecimalStepType)
    w.setValue(float(val))
    w.setKeyboardTracking(False)
    return w


_FAILURE_NOTES = {
    "penalize": "failed runs receive a large finite penalty (steers optimiser away from unstable/MESH_FAIL regions)",
    "drop": "failed runs are dropped and remaining uncertain weights renormalised (optimistic if failures cluster)",
    "raise": "any failed run aborts the optimisation immediately",
}


class RobustTab(QWidget):
    """Tab 6: risk-averse design under uncertainty with SAA, surrogate SAA, BO, design maps, and verification."""

    log = Signal(str)

    def __init__(self, state: AppState, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.state = state
        self._job: be.ProcessJob | None = None
        self._job_kind: str = ""
        self._role_rows: list[dict[str, Any]] = []
        self._last_prob_cfg: dict[str, Any] | None = None
        self._last_law: dict[str, Any] | None = None
        self.last_result: br.RobustRunResult | None = None
        self.last_map: dict[str, Any] | None = None
        self.last_verify: dict[str, Any] | None = None

        # ---- Left panel: problem builder ----------------------------------------------------------------------
        left = QWidget()
        ll = QVBoxLayout(left)

        # 1. Source / preset
        g_src = QGroupBox("Problem source / preset")
        f_src = QFormLayout(g_src)
        self.source_combo = QComboBox()
        self.source_combo.addItem("Test: linear (known answer)", "test:linear")
        self.source_combo.addItem("Test: chance constraint", "test:chance")
        self.source_combo.addItem("Test: 2-D tail problem", "test:tail")
        self.source_combo.addItem("Test: newsvendor", "test:newsvendor")
        self.source_combo.addItem("Preset U6-I: cylinder (max CVaR cd, Q95 lam1 <= 0)", "preset:u6i")
        self.source_combo.addItem("Active surrogate (from Tab 4)", "surrogate")
        self.source_combo.addItem("Active solver (CylinderModel)", "solver")
        self.seed_from_ds = QCheckBox("seed surrogate_saa from active campaign dataset (0 extra runs)")
        self.seed_from_ds.setChecked(True)
        f_src.addRow("source", self.source_combo)
        f_src.addRow("", self.seed_from_ds)

        # 2. Variable roles (for active space)
        g_var = QGroupBox("Variables (design x vs uncertain ξ)")
        vl = QVBoxLayout(g_var)
        self.role_tbl = QTableWidget(0, 3)
        self.role_tbl.setHorizontalHeaderLabels(["Param", "Role", "Fixed value"])
        self.role_tbl.verticalHeader().setVisible(False)
        self.role_tbl.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.role_tbl.horizontalHeader().setStretchLastSection(True)
        self.role_tbl.setMinimumHeight(110)
        vl.addWidget(self.role_tbl)

        # 3. Objective & constraint
        g_obj = QGroupBox("Objective and constraint")
        f_obj = QFormLayout(g_obj)
        self.obj_out = QComboBox()
        self.obj_out.setEditable(True)
        self.obj_risk = QComboBox()
        self.obj_risk.addItems(list(br.RISK_NAMES))
        self.obj_risk.setCurrentText("CVaR")
        self.obj_param = _spin(0.9, -1e4, 1e4, 3)
        self.obj_sense = QComboBox()
        self.obj_sense.addItems(["min", "max"])
        self.con_on = QCheckBox("enable constraint")
        self.con_out = QComboBox()
        self.con_out.setEditable(True)
        self.con_risk = QComboBox()
        self.con_risk.addItems(["Quantile", "CVaR", "ExceedProb", "Mean"])
        self.con_param = _spin(0.95, -1e4, 1e4, 3)
        self.con_op = QComboBox()
        self.con_op.addItems(["<=", ">="])
        self.con_bound = _spin(0.0, -1e6, 1e6, 4)
        self.failure_combo = QComboBox()
        self.failure_combo.addItems(list(br.FAILURE_POLICIES))
        self.failure_note = QLabel(_FAILURE_NOTES["penalize"])
        self.failure_note.setWordWrap(True)

        f_obj.addRow("objective output", self.obj_out)
        f_obj.addRow("objective risk", self.obj_risk)
        f_obj.addRow("risk param (α/κ)", self.obj_param)
        f_obj.addRow("sense", self.obj_sense)
        f_obj.addRow("", self.con_on)
        f_obj.addRow("constraint output", self.con_out)
        f_obj.addRow("constraint risk", self.con_risk)
        f_obj.addRow("con param", self.con_param)
        f_obj.addRow("operator", self.con_op)
        f_obj.addRow("bound", self.con_bound)
        f_obj.addRow("failure policy", self.failure_combo)
        f_obj.addRow("", self.failure_note)

        # 4. Solver / method & uncertainty sample
        g_meth = QGroupBox("Optimisation method and ξ sample")
        f_meth = QFormLayout(g_meth)
        self.method_combo = QComboBox()
        self.method_combo.addItems(list(br.ROBUST_METHODS))
        self.method_combo.setCurrentText("saa_solve")
        self.n_xi_spin = QSpinBox()
        self.n_xi_spin.setRange(8, 8192)
        self.n_xi_spin.setValue(256)
        self.n_iter_spin = QSpinBox()
        self.n_iter_spin.setRange(1, 50)
        self.n_iter_spin.setValue(4)
        self.batch_spin = QSpinBox()
        self.batch_spin.setRange(1, 32)
        self.batch_spin.setValue(4)
        self.max_runs_spin = QSpinBox()
        self.max_runs_spin.setRange(4, 2000)
        self.max_runs_spin.setValue(32)
        self.workers_spin = QSpinBox()
        ncpu = os.cpu_count() or 1
        self.workers_spin.setRange(1, max(1, ncpu))
        self.workers_spin.setValue(max(1, ncpu - 1))
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 1_000_000)
        self.seed_spin.setValue(0)
        f_meth.addRow("method", self.method_combo)
        f_meth.addRow("N_ξ (CRN Sobol)", self.n_xi_spin)
        f_meth.addRow("iterations", self.n_iter_spin)
        f_meth.addRow("batch", self.batch_spin)
        f_meth.addRow("max evals / runs", self.max_runs_spin)
        f_meth.addRow("workers", self.workers_spin)
        f_meth.addRow("seed", self.seed_spin)

        # 5. Verification & persistence
        g_io = QGroupBox("Verification and persistence")
        io_lay = QHBoxLayout(g_io)
        self.verify_btn = QPushButton("Verify by solver")
        self.save_btn = QPushButton("Save…")
        self.load_btn = QPushButton("Load…")
        io_lay.addWidget(self.verify_btn)
        io_lay.addWidget(self.save_btn)
        io_lay.addWidget(self.load_btn)

        for g in (g_src, g_var, g_obj, g_meth, g_io):
            ll.addWidget(g)
        ll.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidget(left)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(410)

        # ---- Right panel: progress + optimum table + plots ----------------------------------------------------
        right = QWidget()
        rl = QVBoxLayout(right)
        self.strip = ProgressStrip("Run robust optimisation  ▶", "Stop  ■")
        self.meta_lbl = QLabel("configure problem and click Run robust optimisation")
        self.meta_lbl.setWordWrap(True)
        self.opt_table = ResultTable(["Quantity", "Value", "90% Band / Detail"])
        self.opt_table.setMaximumHeight(165)

        self.right_tabs = QTabWidget()
        self.map_plot = PlotPanel(figsize=(7, 4.2))
        self.conv_plot = PlotPanel(figsize=(7, 4.0))
        self.verify_plot = PlotPanel(figsize=(7, 4.0))
        self.right_tabs.addTab(self.map_plot, "Design map")
        self.right_tabs.addTab(self.conv_plot, "Convergence")
        self.right_tabs.addTab(self.verify_plot, "Verification histograms")

        rl.addWidget(self.strip)
        rl.addWidget(self.meta_lbl)
        rl.addWidget(self.opt_table)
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

        self.state.dataset_changed.connect(self._sync_from_state)
        self.state.surrogates_changed.connect(self._sync_from_state)
        self.source_combo.currentIndexChanged.connect(self._on_source_changed)
        self.con_on.toggled.connect(self._on_con_toggled)
        self.failure_combo.currentTextChanged.connect(lambda k: self.failure_note.setText(_FAILURE_NOTES.get(k, "")))
        self.method_combo.currentTextChanged.connect(self._on_method_changed)
        self.strip.start_clicked.connect(self.run_optimisation)
        self.strip.stop_clicked.connect(self.stop)
        self.verify_btn.clicked.connect(self.run_verify)
        self.save_btn.clicked.connect(self._save_dialog)
        self.load_btn.clicked.connect(self._load_dialog)

        self._on_con_toggled(False)
        self._on_source_changed()
        self._on_method_changed()
        self._sync_from_state()

    # ---- Sync & form helpers ----------------------------------------------------------------------------------
    def _populate_roles(
        self,
        params_info: list[tuple[str, int, float]],
    ) -> None:
        self._role_rows = []
        self.role_tbl.setRowCount(len(params_info))
        for i, (name, role_idx, val) in enumerate(params_info):
            nm = QTableWidgetItem(name)
            nm.setFlags(nm.flags() & ~Qt.ItemFlag.ItemIsEditable)
            role_cb = QComboBox()
            role_cb.addItems(["Design (x)", "Uncertain (ξ)", "Fixed"])
            role_cb.setCurrentIndex(role_idx)
            fix_sp = _spin(val)
            self.role_tbl.setItem(i, 0, nm)
            self.role_tbl.setCellWidget(i, 1, role_cb)
            self.role_tbl.setCellWidget(i, 2, fix_sp)
            self._role_rows.append({"name": name, "role": role_cb, "fixed": fix_sp})

    def _populate_u6i_roles(self) -> None:
        p = br.u6i_preset_config()
        dset = set(p["design_names"])
        nom = p["nominal_xi"]
        space = self.state.space
        if space is not None and dset.issubset(set(space.names)):
            info = []
            for param in space.params:
                if param.name in dset:
                    r_idx = 0
                elif param.name in p["uncertain_names"]:
                    r_idx = 1
                else:
                    r_idx = 2
                v = float(nom[param.name]) if param.name in nom else (
                    float(param.nominal) if param.nominal is not None else float(param.dist.ppf(0.5))
                )
                info.append((param.name, r_idx, v))
        else:
            info = [(nm, 0, 1.0 if nm == "aspect" else 0.0) for nm in p["design_names"]]
            info += [(nm, 1, float(nom.get(nm, 0.0))) for nm in p["uncertain_names"]]
        self._populate_roles(info)

    def _sync_from_state(self, *_) -> None:
        if str(self.source_combo.currentData()) == "preset:u6i":
            self._populate_u6i_roles()
            return
        space = self.state.space
        if space is None:
            self._role_rows = []
            self.role_tbl.setRowCount(0)
            return
        info = []
        for i, p in enumerate(space.params):
            r_idx = 0 if p.name in ("aspect", "angle") or i == 0 else 1
            nom = float(p.nominal) if p.nominal is not None else float(p.dist.ppf(0.5))
            info.append((p.name, r_idx, nom))
        self._populate_roles(info)

    def _on_source_changed(self, *_) -> None:
        key = str(self.source_combo.currentData())
        is_test = key.startswith("test:")
        self.role_tbl.setEnabled(not is_test and key != "preset:u6i")
        if key == "test:linear":
            self._set_obj("J", "CVaR", 0.9, "min")
            self.con_on.setChecked(False)
            self.method_combo.setCurrentText("saa_solve")
        elif key == "test:chance":
            self._set_obj("x", "Mean", 0.0, "min")
            self.con_on.setChecked(True)
            self._set_con("g", "Quantile", 0.95, "<=", 0.0)
            self.method_combo.setCurrentText("saa_solve")
        elif key in ("test:tail", "test:newsvendor"):
            self._set_obj("J", "CVaR", 0.9, "min")
            self.con_on.setChecked(False)
            self.method_combo.setCurrentText("surrogate_saa" if key == "test:tail" else "saa_solve")
        elif key == "preset:u6i":
            p = br.u6i_preset_config()
            self._populate_u6i_roles()
            self._set_obj(p["objective"]["output"], p["objective"]["risk"], p["objective"]["param"],
                          p["objective"]["sense"])
            c0 = p["constraints"][0]
            self.con_on.setChecked(True)
            self._set_con(c0["output"], c0["risk"], c0["param"], c0["op"], c0["bound"])
            self.method_combo.setCurrentText("surrogate_saa")
            self.n_xi_spin.setValue(64)
        else:
            self._sync_from_state()
            ds = self.state.dataset
            if ds is not None and ds.scalar_names:
                self.obj_out.clear()
                self.obj_out.addItems(ds.scalar_names)
                self.con_out.clear()
                self.con_out.addItems(ds.scalar_names)

    def _set_obj(self, out: str, risk: str, param: float, sense: str) -> None:
        self.obj_out.setCurrentText(out)
        self.obj_risk.setCurrentText(risk)
        self.obj_param.setValue(float(param))
        self.obj_sense.setCurrentText(sense)

    def _set_con(self, out: str, risk: str, param: float, op: str, bound: float) -> None:
        self.con_out.setCurrentText(out)
        self.con_risk.setCurrentText(risk)
        self.con_param.setValue(float(param))
        self.con_op.setCurrentText(op)
        self.con_bound.setValue(float(bound))

    def _on_con_toggled(self, on: bool) -> None:
        for w in (self.con_out, self.con_risk, self.con_param, self.con_op, self.con_bound):
            w.setEnabled(on)

    def _on_method_changed(self, *_) -> None:
        m = self.method_combo.currentText()
        self.n_iter_spin.setEnabled(m == "surrogate_saa")
        self.batch_spin.setEnabled(m in ("surrogate_saa", "bayes_opt"))
        self.max_runs_spin.setEnabled(m in ("surrogate_saa", "bayes_opt"))

    def _build_payload(self) -> dict[str, Any]:
        key = str(self.source_combo.currentData())
        obj_cfg = {
            "output": self.obj_out.currentText().strip(),
            "risk": self.obj_risk.currentText(),
            "param": float(self.obj_param.value()),
            "sense": self.obj_sense.currentText(),
        }
        cons_cfg = []
        if self.con_on.isChecked():
            cons_cfg.append({
                "output": self.con_out.currentText().strip(),
                "risk": self.con_risk.currentText(),
                "param": float(self.con_param.value()),
                "op": self.con_op.currentText(),
                "bound": float(self.con_bound.value()),
            })
        failure = self.failure_combo.currentText()
        surr_map = None
        law = None
        nominal_xi = None
        initial = None

        if key.startswith("test:"):
            prob_cfg = {
                "source_kind": "test",
                "test_problem": key.split(":", 1)[1],
                "objective": obj_cfg,
                "constraints": cons_cfg,
                "failure": failure,
            }
        elif key == "preset:u6i":
            ds = self.state.dataset
            if ds is None:
                raise ValueError("import campaign/design_stability.csv in Tab 3 first for the U6-I preset")
            p = br.u6i_preset_config()
            sp, fixed = br.build_robust_space(ds.space, p["design_names"], p["uncertain_names"])
            prob_cfg = {
                "source_kind": "solver",
                "model_cfg": p["model_cfg"],
                "space": sp.to_config(),
                "fixed": fixed,
                "objective": obj_cfg,
                "constraints": cons_cfg,
                "failure": failure,
            }
            law = p["law"]
            nominal_xi = p["nominal_xi"]
            if self.seed_from_ds.isChecked():
                initial = ds
        else:
            if self.state.space is None:
                raise ValueError("no active parameter space (load or run a campaign in Tab 3 first)")
            d_names = [r["name"] for r in self._role_rows if r["role"].currentIndex() == 0]
            u_names = [r["name"] for r in self._role_rows if r["role"].currentIndex() == 1]
            fixed_in = {r["name"]: float(r["fixed"].value()) for r in self._role_rows if r["role"].currentIndex() == 2}
            sp, fixed = br.build_robust_space(self.state.space, d_names, u_names, fixed_in)
            if key == "surrogate":
                surrs = {k: v for k, v in self.state.surrogates.items() if not k.startswith("field:")}
                if not surrs:
                    raise ValueError("fit a scalar surrogate in Tab 4 first")
                fit = next(iter(surrs.values()))
                surr_map = {out: fit.surrogate for out in fit.outputs}
                prob_cfg = {
                    "source_kind": "surrogate",
                    "space": sp.to_config(),
                    "fixed": fixed,
                    "objective": obj_cfg,
                    "constraints": cons_cfg,
                    "failure": failure,
                }
            else:
                mcfg = dict(self.state.model_config or {"kind": "cylinder", "mode": "steady", "level": "level0"})
                prob_cfg = {
                    "source_kind": "solver",
                    "model_cfg": mcfg,
                    "space": sp.to_config(),
                    "fixed": fixed,
                    "objective": obj_cfg,
                    "constraints": cons_cfg,
                    "failure": failure,
                }
                if self.seed_from_ds.isChecked() and self.state.dataset is not None:
                    initial = self.state.dataset

        self._last_prob_cfg = prob_cfg
        self._last_law = law
        return {
            "prob_cfg": prob_cfg,
            "surrogate_map": surr_map,
            "law": law,
            "nominal_xi": nominal_xi,
            "initial": initial,
            "method": self.method_combo.currentText(),
            "method_cfg": {
                "n_iter": int(self.n_iter_spin.value()),
                "batch": int(self.batch_spin.value()),
                "max_runs": int(self.max_runs_spin.value()),
                "max_evals": int(self.max_runs_spin.value()),
                "n_starts": 4,
            },
            "n_xi": int(self.n_xi_spin.value()),
            "workers": int(self.workers_spin.value()),
            "seed": int(self.seed_spin.value()),
        }

    # ---- Execution --------------------------------------------------------------------------------------------
    @property
    def running(self) -> bool:
        return self._job is not None and self._job.state == "running"

    def run_optimisation(self) -> bool:
        if self.running:
            return False
        try:
            payload = self._build_payload()
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "Robust setup", str(e))
            return False
        self._job_kind = "solve"
        self._job = br.RobustJob(payload).start()
        self.strip.set_running(True, busy=True)
        self.strip.set_status("RUNNING", "warn", f"{payload['method']} …")
        self.log.emit(f"robust optimisation started: {payload['method']} (N_xi={payload['n_xi']})")
        self._poll_timer.start()
        return True

    def run_verify(self) -> bool:
        if self.running or self.last_result is None or self._last_prob_cfg is None:
            return False
        payload = {
            "prob_cfg": self._last_prob_cfg,
            "law": self._last_law,
            "x_rob": self.last_result.x_opt.tolist(),
            "x_nom": None if self.last_result.x_nom is None else self.last_result.x_nom.tolist(),
            "n_verify": 32,
            "workers": int(self.workers_spin.value()),
            "seed": int(self.seed_spin.value()) + 101,
        }
        self._job_kind = "verify"
        self._job = br.RobustVerifyJob(payload).start()
        self.strip.set_running(True, busy=True)
        self.strip.set_status("VERIFY", "warn", "evaluating independent ξ sample (N=32) …")
        self._poll_timer.start()
        return True

    def stop(self) -> None:
        if self._job is not None and self._job.state == "running":
            self._job.cancel()
            self._poll_timer.stop()
            self.strip.set_running(False)
            self.strip.set_status("CANCELLED", "warn", "cancelled")
            self.log.emit("robust optimisation cancelled")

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
        self.strip.set_running(False)
        if job.state != "done":
            last = job.error.strip().splitlines()[-1] if job.error else job.state
            self.strip.set_status(job.state.upper(), "bad", last)
            self.log.emit(f"robust {job.state}:\n{job.error}")
            QMessageBox.warning(self, "Robust optimisation error", last)
            return

        self.strip.set_fraction(1.0)
        if self._job_kind == "solve":
            res: br.RobustRunResult = job.result["result"]
            self.last_result = res
            self.last_map = job.result["design_map"]
            self.state.set_result("robust", res)
            self._display_result(res)
            self.strip.set_status(
                "DONE", "ok" if res.feasible else "warn",
                f"{res.method}: risk={res.objective_risk:.4g}, evals={res.n_evals} ({res.wall:.2f} s)",
            )
            self.log.emit(f"robust solve done: {res.method}, x*={np.round(res.x_opt, 4).tolist()}, "
                          f"risk={res.objective_risk:.4g}, evals={res.n_evals}")
        else:
            self.last_verify = job.result
            self._display_verify(job.result)
            self.strip.set_status("VERIFIED", "ok", f"verified in {job.result['wall']:.2f} s")
            self.right_tabs.setCurrentIndex(2)

    # ---- Display ----------------------------------------------------------------------------------------------
    def _display_result(self, res: br.RobustRunResult) -> None:
        c = plot_colors()
        feas_tag = "FEASIBLE (GP mean)" if (res.feasible and res.p_feasible is not None) else (
            "FEASIBLE" if res.feasible else "INFEASIBLE"
        )
        f_html = (f"<span style='color:{c['ok']}'><b>{feas_tag}</b></span>" if res.feasible
                  else f"<span style='color:{c['bad']}'><b>{feas_tag}</b></span>")
        parts = [f"method <b>{res.method}</b>", f"hash <tt>{res.config_hash}</tt>", f_html,
                 f"evals {res.n_evals}", f"wall {res.wall:.2f} s"]
        if res.p_feasible is not None:
            parts.append(f"P_GP(feasible) = {res.p_feasible:.2f} (GP posterior path fraction)")
        self.meta_lbl.setText(" &nbsp;|&nbsp; ".join(parts))

        rows = []
        colors: dict[tuple[int, int], str] = {}
        for j, (nm, val) in enumerate(zip(res.design_names, res.x_opt, strict=True)):
            nom_s = ""
            if res.x_nom is not None:
                nom_s = f"nominal opt: {res.x_nom[j]:.5g}"
                if j == 0 and res.nominal_xi_label:
                    nom_s += f"  @ {res.nominal_xi_label}"
            rows.append((f"x*[{nm}]", f"{val:.5g}", nom_s))
        sense_tag = f", {res.objective_sense}" if res.objective_sense else ""
        rows.append((
            f"objective risk ({res.objective_name}{sense_tag})",
            f"{res.objective_risk:.5g}",
            f"[{res.objective_ci[0]:.5g}, {res.objective_ci[1]:.5g}]",
        ))
        bounds_map = res.constraint_bounds or {}
        for cn, margin in res.constraint_margins.items():
            scale = max(1.0, abs(float(bounds_map.get(cn, 0.0))))
            tol = 1e-6 * scale
            r_idx = len(rows)
            if abs(margin) <= tol:
                status = f"active (|margin| <= {tol:.0e})"
                colors[(r_idx, 2)] = "ok"
            elif margin > 0.0:
                status = "feasible (> 0)"
                colors[(r_idx, 2)] = "ok"
            else:
                status = "violated (< 0)"
                colors[(r_idx, 2)] = "bad"
            rows.append((f"margin ({cn})", f"{margin:+.5g}", status))
        self.opt_table.set_rows(rows, colors=colors)

        self._draw_map()
        self._draw_convergence(res)

    def _draw_map(self) -> None:
        pl = self.map_plot
        pl.clear()
        ax = pl.figure.add_subplot(111)
        c = plot_colors()
        res, gm = self.last_result, self.last_map
        if res is None or gm is None:
            ax.text(0.5, 0.5, "run robust optimisation to view the design map",
                    ha="center", va="center", transform=ax.transAxes, color=c["fg"])
            ax.set_axis_off()
            pl.finish()
            return
        sense_tag = f" ({res.objective_sense})" if res.objective_sense else ""
        if gm["ndim"] == 1:
            ax.plot(gm["x1"], gm["obj"], color=c["highlight"], lw=1.6, label="objective risk")
            ax.axvline(res.x_opt[0], color=c["ok"], ls="--", lw=1.2, label=f"x* = {res.x_opt[0]:.4g}")
            if res.x_nom is not None:
                ax.axvline(res.x_nom[0], color=c["warn"], ls=":", lw=1.2, label=f"x_nom = {res.x_nom[0]:.4g}")
            ax.set_xlabel(gm["name1"])
            ax.set_ylabel(f"risk {res.objective_name}{sense_tag}")
            ax.set_title("1-D robust design risk curve", fontsize=9)
            ax.grid(True, color=c["grid"], lw=0.4)
            ax.legend(frameon=False, fontsize=8)
        else:
            cf = ax.contourf(gm["X1"], gm["X2"], gm["obj"], levels=20, cmap="viridis")
            pl.figure._ufe_colorbars.append(
                pl.figure.colorbar(cf, ax=ax, label=f"risk {res.objective_name}{sense_tag}")
            )
            if np.any(gm["feas"] < 0.5) and np.any(gm["feas"] > 0.5):
                ax.contour(gm["X1"], gm["X2"], gm["feas"], levels=[0.5], colors=["white"], linewidths=1.5)
            path_x = [h["x"] for h in res.history if "x" in h and len(h["x"]) >= 2]
            if len(path_x) > 1:
                arr = np.asarray(path_x, dtype=float)
                ax.plot(arr[:, gm["ix"]], arr[:, gm["iy"]], "o-", color="white", ms=3, lw=1.0, label="path")
            ax.scatter([res.x_opt[gm["ix"]]], [res.x_opt[gm["iy"]]], marker="*", s=130,
                       color=c["ok"], edgecolors="black", zorder=6, label="robust x*")
            if res.x_nom is not None:
                ax.scatter([res.x_nom[gm["ix"]]], [res.x_nom[gm["iy"]]], marker="^", s=80,
                           color=c["warn"], edgecolors="black", zorder=6, label="nominal x_nom")
            ax.set_xlabel(gm["name1"])
            ax.set_ylabel(gm["name2"])
            ax.set_title("2-D design map (objective risk & feasibility boundary)", fontsize=9)
            ax.legend(frameon=False, fontsize=8)
        pl.finish()

    def _draw_convergence(self, res: br.RobustRunResult | None) -> None:
        pl = self.conv_plot
        pl.clear()
        ax = pl.figure.add_subplot(111)
        c = plot_colors()
        if res is None or not res.history:
            ax.text(0.5, 0.5, "convergence history appears after optimisation",
                    ha="center", va="center", transform=ax.transAxes, color=c["fg"])
            ax.set_axis_off()
            pl.finish()
            return
        iters = [h["iter"] for h in res.history]
        risks = [h["risk"] for h in res.history]
        ax.plot(iters, risks, "o-", color=c["highlight"], label="risk estimate")
        lo = [h.get("band_lo", np.nan) for h in res.history]
        hi = [h.get("band_hi", np.nan) for h in res.history]
        if any(np.isfinite(lo)):
            ax.fill_between(iters, lo, hi, color=c["highlight"], alpha=0.2, label="90% band")
        ax.set_xlabel("iteration")
        ax.set_ylabel(f"risk ({res.objective_name}, {res.objective_sense})")
        ax.set_title("Optimisation convergence", fontsize=9)
        ax.grid(True, color=c["grid"], lw=0.4)
        ax.legend(frameon=False, fontsize=8)
        pl.finish()

    def _display_verify(self, ver: dict[str, Any]) -> None:
        pl = self.verify_plot
        pl.clear()
        c = plot_colors()
        outs = ver["outputs"]
        n_out = len(outs)
        src_kind = str(ver.get("source", "model"))
        src_title = {
            "model": "Solver verification",
            "surrogate": "Surrogate prediction",
            "surrogates": "Surrogate prediction",
            "callable": "Analytic verification",
        }.get(src_kind, f"Verification ({src_kind})")
        axs = pl.figure.subplots(1, n_out, squeeze=False).ravel()
        for j, nm in enumerate(outs):
            ax = axs[j]
            ax.hist(ver["rob_samples"][:, j], bins=14, alpha=0.65, color=c["ok"], label="robust x*")
            if ver["nom_samples"] is not None:
                ax.hist(ver["nom_samples"][:, j], bins=14, alpha=0.5, color=c["warn"], label="nominal x_nom")
            ax.set_xlabel(nm)
            ax.set_ylabel("count")
            extra = ""
            if j == 0 and ver.get("rob_objective") is not None:
                extra = f" | risk: {ver['rob_objective']:.3g}"
                if ver.get("nom_objective") is not None:
                    extra += f" vs {ver['nom_objective']:.3g}"
            ax.set_title(f"{nm} (N={len(ver['rob_samples'])}{extra})", fontsize=9)
            ax.grid(True, color=c["grid"], lw=0.4)
            ax.legend(frameon=False, fontsize=8)
        pl.figure.suptitle(src_title, fontsize=10)
        pl.finish()

    # ---- Persistence ------------------------------------------------------------------------------------------
    def save_robust_file(self, path_prefix: str) -> tuple[str, str | None]:
        if self.last_result is None:
            raise ValueError("no robust result to save")
        jp, cp = br.save_robust(path_prefix, self.last_result)
        base = os.path.splitext(jp)[0]
        if self.map_plot.figure.axes:
            self.map_plot.figure.savefig(f"{base}_map.png", dpi=130)
        if self.verify_plot.figure.axes:
            self.verify_plot.figure.savefig(f"{base}_verify.png", dpi=130)
        self.log.emit(f"robust result saved to {jp}")
        return jp, cp

    def _save_dialog(self) -> None:
        if self.last_result is None:
            QMessageBox.information(self, "Save robust result", "Run robust optimisation first.")
            return
        os.makedirs("runs/gui_studies", exist_ok=True)
        p, _ = QFileDialog.getSaveFileName(self, "Save robust result", "runs/gui_studies/robust.json", "JSON (*.json)")
        if p:
            self.save_robust_file(p)

    def _load_dialog(self) -> None:
        p, _ = QFileDialog.getOpenFileName(self, "Load robust result", "runs/gui_studies", "JSON (*.json)")
        if p:
            try:
                doc = br.load_robust(p)
                self.log.emit(f"loaded robust result {p} (method={doc['method']}, risk={doc['objective_risk']:.4g})")
                self.strip.set_status("LOADED", "ok", f"{doc['method']} (risk={doc['objective_risk']:.4g})")
            except Exception as e:  # noqa: BLE001
                QMessageBox.warning(self, "Load robust result", str(e))

    def redraw_plots(self) -> None:
        self._draw_map()
        self._draw_convergence(self.last_result)
        if self.last_verify is not None:
            self._display_verify(self.last_verify)
