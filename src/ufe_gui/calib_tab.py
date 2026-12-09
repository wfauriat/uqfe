"""Tab 5 (Calibration): Bayesian calibration from synthetic or entered observations, diagnostics, PPC, solver verify."""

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
    QLineEdit,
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
from ufe_gui import backend_calib as bc
from ufe_gui.canvas import PlotPanel
from ufe_gui.state import AppState
from ufe_gui.theme import plot_colors
from ufe_gui.widgets import CornerPlot, ProgressStrip, ResultTable

__all__ = ["CalibTab"]


def _spin(val: float, lo: float = -1e6, hi: float = 1e6, dec: int = 6) -> QDoubleSpinBox:
    w = QDoubleSpinBox()
    w.setRange(lo, hi)
    w.setDecimals(dec)
    w.setStepType(QDoubleSpinBox.StepType.AdaptiveDecimalStepType)
    w.setValue(float(val))
    w.setKeyboardTracking(False)
    return w


class CalibTab(QWidget):
    """Tab 5: Bayesian calibration with surrogate or direct solver, corner/trace/PPC plots, and solver verification."""

    log = Signal(str)

    def __init__(self, state: AppState, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.state = state
        self._job: be.ProcessJob | None = None
        self._job_kind: str = ""
        self._param_rows: list[dict[str, Any]] = []
        self._obs_checks: dict[str, QCheckBox] = {}
        self.last_result: bc.CalibResult | None = None
        self.last_verify: dict[str, Any] | None = None

        # ---- Left panel: configuration ------------------------------------------------------------------------
        left = QWidget()
        ll = QVBoxLayout(left)

        # 1. Forward model
        g_fwd = QGroupBox("Forward model")
        f_fwd = QFormLayout(g_fwd)
        self.source_combo = QComboBox()
        self.source_combo.addItem("Surrogate (from Tab 4)", "surrogate")
        self.source_combo.addItem("Direct solver (steady / test model)", "solver")
        self.surr_combo = QComboBox()
        self.surr_var_chk = QCheckBox("include surrogate variance (recommended)")
        self.surr_var_chk.setChecked(True)
        self.fwd_warn = QLabel("")
        self.fwd_warn.setWordWrap(True)
        f_fwd.addRow("forward", self.source_combo)
        f_fwd.addRow("surrogate", self.surr_combo)
        f_fwd.addRow("", self.surr_var_chk)
        f_fwd.addRow("", self.fwd_warn)

        # 2. Parameters to calibrate
        g_par = QGroupBox("Parameters (calibrate vs fixed, synthetic truth)")
        pl = QVBoxLayout(g_par)
        self.param_tbl = QTableWidget(0, 4)
        self.param_tbl.setHorizontalHeaderLabels(["Calibrate", "Param", "Fixed value", "θ_true (synth)"])
        self.param_tbl.verticalHeader().setVisible(False)
        self.param_tbl.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.param_tbl.horizontalHeader().setStretchLastSection(True)
        self.param_tbl.setMinimumHeight(130)
        pl.addWidget(self.param_tbl)

        # 3. Observations & noise
        g_obs = QGroupBox("Observations and noise")
        f_obs = QFormLayout(g_obs)
        self.obs_box = QWidget()
        self.obs_lay = QHBoxLayout(self.obs_box)
        self.obs_lay.setContentsMargins(0, 0, 0, 0)
        self.obs_mode = QComboBox()
        self.obs_mode.addItem("Synthetic (finer mesh / true model)", "synthetic")
        self.obs_mode.addItem("Entered values / CSV", "entered")
        self.truth_level_lbl = QLabel("truth: next finer level / true model")
        self.entered_edit = QLineEdit()
        self.entered_edit.setPlaceholderText("comma-separated values matching selected outputs")
        self.load_csv_btn = QPushButton("Load CSV…")
        ent_row = QWidget()
        erl = QHBoxLayout(ent_row)
        erl.setContentsMargins(0, 0, 0, 0)
        erl.addWidget(self.entered_edit, 1)
        erl.addWidget(self.load_csv_btn)
        self.noise_mode = QComboBox()
        self.noise_mode.addItem("relative (% of |y|)", "relative")
        self.noise_mode.addItem("absolute σ", "absolute")
        self.noise_val = _spin(0.01, 1e-6, 1e4, 5)
        self.noise_floor = _spin(1e-3, 1e-9, 1e3, 6)
        self.noise_est = QCheckBox("estimate noise scale")
        f_obs.addRow("outputs", self.obs_box)
        f_obs.addRow("data source", self.obs_mode)
        f_obs.addRow("", self.truth_level_lbl)
        f_obs.addRow("values", ent_row)
        f_obs.addRow("noise mode", self.noise_mode)
        f_obs.addRow("noise σ / frac", self.noise_val)
        f_obs.addRow("noise floor", self.noise_floor)
        f_obs.addRow("", self.noise_est)

        # 4. Engine
        g_eng = QGroupBox("Inference engine")
        f_eng = QFormLayout(g_eng)
        self.engine_combo = QComboBox()
        self.engine_combo.addItems(list(bc.CALIB_ENGINES))
        self.n_samples_spin = QSpinBox()
        self.n_samples_spin.setRange(50, 50_000)
        self.n_samples_spin.setValue(800)
        self.n_chains_spin = QSpinBox()
        self.n_chains_spin.setRange(4, 16)
        self.n_chains_spin.setValue(4)
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 1_000_000)
        self.seed_spin.setValue(0)
        f_eng.addRow("engine", self.engine_combo)
        f_eng.addRow("particles / draws", self.n_samples_spin)
        f_eng.addRow("chains (AM)", self.n_chains_spin)
        f_eng.addRow("seed", self.seed_spin)

        # 5. Actions (verify & save/load)
        g_io = QGroupBox("Verification and persistence")
        io_lay = QHBoxLayout(g_io)
        self.verify_btn = QPushButton("Verify with solver")
        self.save_btn = QPushButton("Save…")
        self.load_btn = QPushButton("Load…")
        io_lay.addWidget(self.verify_btn)
        io_lay.addWidget(self.save_btn)
        io_lay.addWidget(self.load_btn)

        for g in (g_fwd, g_par, g_obs, g_eng, g_io):
            ll.addWidget(g)
        ll.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidget(left)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(400)

        # ---- Right panel: progress + summary + plots ----------------------------------------------------------
        right = QWidget()
        rl = QVBoxLayout(right)
        self.strip = ProgressStrip("Run calibration  ▶", "Stop  ■")
        self.meta_lbl = QLabel("configure observations and click Run calibration")
        self.meta_lbl.setWordWrap(True)
        self.summary_table = ResultTable(
            ["Parameter", "Mean", "Std", "q05", "q50", "q95", "R-hat", "ESS", "Truth (90% CI)"]
        )
        self.summary_table.setMaximumHeight(165)

        self.right_tabs = QTabWidget()
        self.corner_plot = CornerPlot(figsize=(6.5, 5.5))
        self.trace_plot = PlotPanel(figsize=(7, 4))
        self.ppc_plot = PlotPanel(figsize=(7, 4))
        ver_page = QWidget()
        vl = QVBoxLayout(ver_page)
        self.verify_table = ResultTable(["Output", "Observed", "Predicted (mean)", "Solved (mean)", "Solved draws sd"])
        self.verify_table.setMaximumHeight(150)
        self.verify_plot = PlotPanel(figsize=(7, 3.5))
        vl.addWidget(self.verify_table)
        vl.addWidget(self.verify_plot, 1)

        self.right_tabs.addTab(self.corner_plot, "Corner plot")
        self.right_tabs.addTab(self.trace_plot, "Trace plots")
        self.right_tabs.addTab(self.ppc_plot, "Posterior predictive")
        self.right_tabs.addTab(ver_page, "Solver verification")

        rl.addWidget(self.strip)
        rl.addWidget(self.meta_lbl)
        rl.addWidget(self.summary_table)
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
        self.surr_combo.currentIndexChanged.connect(self._rebuild_outputs)
        self.obs_mode.currentIndexChanged.connect(self._on_obs_mode_changed)
        self.engine_combo.currentTextChanged.connect(self._on_engine_changed)
        self.load_csv_btn.clicked.connect(self._load_csv_dialog)
        self.strip.start_clicked.connect(self.run_calibration)
        self.strip.stop_clicked.connect(self.stop)
        self.verify_btn.clicked.connect(self.run_verify)
        self.save_btn.clicked.connect(self._save_dialog)
        self.load_btn.clicked.connect(self._load_dialog)

        self._on_source_changed()
        self._on_obs_mode_changed()
        self._on_engine_changed()
        self._sync_from_state()

    # ---- State sync -------------------------------------------------------------------------------------------
    def _scalar_surrogates(self) -> dict[str, Any]:
        return {k: v for k, v in self.state.surrogates.items() if not k.startswith("field:")}

    def _sync_from_state(self, *_) -> None:
        surrs = self._scalar_surrogates()
        cur = self.surr_combo.currentText()
        self.surr_combo.blockSignals(True)
        self.surr_combo.clear()
        self.surr_combo.addItems(list(surrs))
        if cur in surrs:
            self.surr_combo.setCurrentText(cur)
        self.surr_combo.blockSignals(False)

        space = self.state.space
        if space is None and surrs:
            space = next(iter(surrs.values())).space
        self._rebuild_param_table(space)
        self._rebuild_outputs()
        self._on_source_changed()

    def _rebuild_param_table(self, space: Any) -> None:
        self._param_rows = []
        if space is None:
            self.param_tbl.setRowCount(0)
            return
        self.param_tbl.setRowCount(space.d)
        for i, p in enumerate(space.params):
            chk = QCheckBox()
            chk.setChecked(True)
            nm_item = QTableWidgetItem(p.name)
            nm_item.setFlags(nm_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            nom = float(p.nominal) if p.nominal is not None else float(p.dist.ppf(0.5))
            # Slightly offset synthetic truth from nominal so it's non-trivial
            t_val = float(p.dist.ppf(0.62)) if np.isfinite(p.dist.ppf(0.62)) else nom
            fix_sp = _spin(nom)
            tru_sp = _spin(t_val)
            self.param_tbl.setCellWidget(i, 0, chk)
            self.param_tbl.setItem(i, 1, nm_item)
            self.param_tbl.setCellWidget(i, 2, fix_sp)
            self.param_tbl.setCellWidget(i, 3, tru_sp)
            self._param_rows.append({"name": p.name, "chk": chk, "fixed": fix_sp, "truth": tru_sp})

    def _rebuild_outputs(self, *_) -> None:
        while self.obs_lay.count():
            item = self.obs_lay.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        self._obs_checks = {}
        surrs = self._scalar_surrogates()
        outs: list[str] = []
        if self.source_combo.currentData() == "surrogate" and self.surr_combo.currentText() in surrs:
            outs = list(surrs[self.surr_combo.currentText()].outputs)
        elif self.state.dataset is not None:
            outs = list(self.state.dataset.scalar_names)
        for o in outs:
            cb = QCheckBox(o)
            cb.setChecked(True)
            self.obs_lay.addWidget(cb)
            self._obs_checks[o] = cb
        self.obs_lay.addStretch(1)

    def _on_source_changed(self, *_) -> None:
        is_surr = self.source_combo.currentData() == "surrogate"
        self.surr_combo.setEnabled(is_surr)
        self.surr_var_chk.setEnabled(is_surr)
        c = plot_colors()
        if not is_surr:
            mcfg = self.state.model_config or {"kind": "cylinder", "mode": "steady", "level": "level0"}
            if mcfg.get("kind") == "cylinder":
                self.fwd_warn.setText(
                    f"<span style='color:{c['warn']}'>Direct solver mode (steady only; Laplace/MAP recommended; "
                    "exact Jacobians used for physics-only spaces).</span>"
                )
            else:
                self.fwd_warn.setText(f"Direct test model ({mcfg.get('kind')}).")
        else:
            self.fwd_warn.setText("")
        self._rebuild_outputs()

    def _on_obs_mode_changed(self, *_) -> None:
        is_syn = self.obs_mode.currentData() == "synthetic"
        self.entered_edit.setEnabled(not is_syn)
        self.load_csv_btn.setEnabled(not is_syn)
        mcfg = self.state.model_config or {"kind": "cylinder", "mode": "steady", "level": "level0"}
        if is_syn:
            if mcfg.get("kind") == "cylinder":
                nxt = bc.next_finer_level(str(mcfg.get("level", "level0")))
                self.truth_level_lbl.setText(f"truth: direct CylinderModel on {nxt} (non-inverse-crime)")
            else:
                self.truth_level_lbl.setText(f"truth: exact {mcfg.get('kind', 'model')} (non-inverse-crime)")
        else:
            self.truth_level_lbl.setText("enter comma-separated observations or load 2-col CSV")

    def _on_engine_changed(self, *_) -> None:
        eng = self.engine_combo.currentText()
        self.n_chains_spin.setEnabled(eng == "adaptive_metropolis")
        self.n_samples_spin.setEnabled(eng != "map_estimate")

    def _load_csv_dialog(self) -> None:
        p, _ = QFileDialog.getOpenFileName(self, "Load observations CSV", "runs", "CSV files (*.csv)")
        if not p:
            return
        try:
            obs = bc.load_observations_csv(p)
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "Load CSV", str(e))
            return
        outs = [k for k, cb in self._obs_checks.items() if cb.isChecked()]
        vals = [str(obs[k]) for k in outs if k in obs]
        if vals:
            self.entered_edit.setText(", ".join(vals))
            self.obs_mode.setCurrentIndex(self.obs_mode.findData("entered"))
            self.log.emit(f"loaded {len(vals)} observations from {p}")

    # ---- Calibration execution --------------------------------------------------------------------------------
    @property
    def running(self) -> bool:
        return self._job is not None and self._job.state == "running"

    def _collect_setup(self) -> tuple[Any, dict[str, float], list[str], list[float]]:
        space = self.state.space
        if space is None:
            raise ValueError("no active parameter space (load or run a campaign in Tab 3 first)")
        cal_names = [r["name"] for r in self._param_rows if r["chk"].isChecked()]
        fixed = {r["name"]: float(r["fixed"].value()) for r in self._param_rows if not r["chk"].isChecked()}
        cal_space, fixed_out = bc.build_calibrate_space(space, cal_names, fixed)
        outs = [k for k, cb in self._obs_checks.items() if cb.isChecked()]
        if not outs:
            raise ValueError("select at least one observation output")
        theta_true = [float(r["truth"].value()) for r in self._param_rows if r["chk"].isChecked()]
        return cal_space, fixed_out, outs, theta_true

    def run_calibration(self) -> bool:
        if self.running:
            return False
        try:
            cal_space, fixed, outs, theta_true = self._collect_setup()
            src_kind = self.source_combo.currentData()
            surr_fit = None
            mcfg = dict(self.state.model_config or {"kind": "cylinder", "mode": "steady", "level": "level0"})
            if src_kind == "surrogate":
                surrs = self._scalar_surrogates()
                sname = self.surr_combo.currentText()
                if sname not in surrs:
                    raise ValueError("fit a scalar surrogate in Tab 4 first (or switch to Direct solver)")
                surr_fit = surrs[sname]
            elif mcfg.get("kind") == "cylinder" and mcfg.get("mode") != "steady":
                raise ValueError("direct solver calibration supports steady mode only")

            obs_mode = self.obs_mode.currentData()
            payload: dict[str, Any] = {
                "source_kind": src_kind,
                "cal_space": cal_space.to_config(),
                "fixed": fixed,
                "outputs": outs,
                "surrogate_fit": surr_fit,
                "model_cfg": mcfg,
                "obs_mode": obs_mode,
                "noise_mode": self.noise_mode.currentData(),
                "noise_value": float(self.noise_val.value()),
                "noise_floor": float(self.noise_floor.value()),
                "noise_estimate": self.noise_est.isChecked(),
                "surrogate_variance": self.surr_var_chk.isChecked(),
                "engine": self.engine_combo.currentText(),
                "engine_cfg": {
                    "n_particles": int(self.n_samples_spin.value()),
                    "n_samples": int(self.n_samples_spin.value()),
                    "n_steps": int(self.n_samples_spin.value()),
                    "n_ens": int(self.n_samples_spin.value()),
                    "n_chains": int(self.n_chains_spin.value()),
                },
                "seed": int(self.seed_spin.value()),
            }
            if obs_mode == "synthetic":
                truth_mcfg = dict(mcfg)
                if truth_mcfg.get("kind") == "cylinder":
                    truth_mcfg["level"] = bc.next_finer_level(str(truth_mcfg.get("level", "level0")))
                    truth_mcfg["fields"] = []
                payload["truth_kind"] = "solver"
                payload["truth_model_cfg"] = truth_mcfg
                payload["theta_true"] = theta_true
                payload["obs_seed"] = int(self.seed_spin.value()) + 123
            else:
                parts = [float(x.strip()) for x in self.entered_edit.text().split(",") if x.strip()]
                if len(parts) != len(outs):
                    raise ValueError(f"expected {len(outs)} observation value(s), got {len(parts)}")
                payload["y_obs"] = parts
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "Calibration setup", str(e))
            return False

        self._job_kind = "calib"
        self._job = bc.CalibrationJob(payload).start()
        self.strip.set_running(True, busy=True)
        self.strip.set_status("RUNNING", "warn", f"{payload['engine']} …")
        self.log.emit(f"calibration started: {payload['engine']} ({src_kind}, {obs_mode})")
        self._poll_timer.start()
        return True

    def run_verify(self) -> bool:
        if self.running or self.last_result is None:
            return False
        try:
            cal_space, fixed, outs, _ = self._collect_setup()
            mcfg = dict(self.state.model_config or {"kind": "cylinder", "mode": "steady", "level": "level0"})
            if mcfg.get("kind") == "cylinder":
                mcfg["fields"] = []
            surrs = self._scalar_surrogates()
            surr_fit = surrs.get(self.surr_combo.currentText())
            payload = {
                "model_cfg": mcfg,
                "cal_space": cal_space.to_config(),
                "fixed": fixed,
                "outputs": outs,
                "samples": self.last_result.samples,
                "k_draws": 8,
                "seed": int(self.seed_spin.value()),
                "surrogate_fit": surr_fit,
            }
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "Solver verification", str(e))
            return False
        self._job_kind = "verify"
        self._job = bc.VerifySolverJob(payload).start()
        self.strip.set_running(True, busy=True)
        self.strip.set_status("VERIFY", "warn", "running solver at posterior mean + 8 draws …")
        self._poll_timer.start()
        return True

    def stop(self) -> None:
        if self._job is not None and self._job.state == "running":
            self._job.cancel()
            self._poll_timer.stop()
            self.strip.set_running(False)
            self.strip.set_status("CANCELLED", "warn", "cancelled")
            self.log.emit("calibration job cancelled")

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
            self.log.emit(f"calibration {job.state}:\n{job.error}")
            QMessageBox.warning(self, "Calibration error", last)
            return

        self.strip.set_fraction(1.0)
        if self._job_kind == "calib":
            res: bc.CalibResult = job.result
            self.last_result = res
            self.state.set_result("calibration", res)
            self._display_result(res)
            self.strip.set_status("DONE", "ok", f"{res.engine} in {res.wall:.2f} s (hash {res.config_hash})")
            self.log.emit(f"calibration done: {res.engine} in {res.wall:.2f} s (hash {res.config_hash})")
        else:
            self.last_verify = job.result
            self._display_verify(job.result)
            self.strip.set_status("VERIFIED", "ok", f"solver check in {job.result['wall']:.2f} s")
            self.right_tabs.setCurrentIndex(3)

    # ---- Display ----------------------------------------------------------------------------------------------
    def _display_result(self, res: bc.CalibResult) -> None:
        c = plot_colors()
        crime_html = (f"<span style='color:{c['bad']}'><b>INVERSE CRIME</b></span>"
                      if res.inverse_crime else f"<span style='color:{c['ok']}'>non-inverse-crime</span>")
        parts = [f"engine <b>{res.engine}</b>", f"hash <tt>{res.config_hash}</tt>", crime_html,
                 f"wall {res.wall:.2f} s"]
        if res.log_evidence is not None:
            parts.append(f"log Z = {res.log_evidence:.3f}")
        if "n_stages" in res.diagnostics:
            parts.append(f"stages = {res.diagnostics['n_stages']}")
        if "acceptance_mean" in res.diagnostics:
            parts.append(f"accept = {res.diagnostics['acceptance_mean']:.2f}")
        self.meta_lbl.setText(" &nbsp;|&nbsp; ".join(parts))

        rows = []
        colors: dict[tuple[int, int], str] = {}
        for i, nm in enumerate(res.names):
            e = res.summary[nm]
            rh = f"{e['rhat']:.3f}" if "rhat" in e else "-"
            es = f"{e['ess']:.0f}" if "ess" in e else "-"
            if "truth" in e:
                tr = f"{e['truth']:.4g} ({'IN' if e['in_90'] else 'OUT'})"
                colors[(i, 8)] = "ok" if e["in_90"] else "bad"
            else:
                tr = "-"
            rows.append((nm, f"{e['mean']:.5g}", f"{e['sd']:.3g}", f"{e['q05']:.5g}",
                         f"{e['q50']:.5g}", f"{e['q95']:.5g}", rh, es, tr))
            if "rhat_light" in e:
                colors[(i, 6)] = e["rhat_light"]
            if "ess_light" in e:
                colors[(i, 7)] = e["ess_light"]
        self.summary_table.set_rows(rows, colors=colors)

        # Corner plot
        d_plot = len(res.prior_bounds)
        self.corner_plot.plot_samples(
            res.samples[:, :d_plot], res.names[:d_plot],
            truth=res.theta_true, bounds=res.prior_bounds,
        )
        self._draw_traces(res)
        self._draw_ppc(res)

    def _draw_traces(self, res: bc.CalibResult | None) -> None:
        pl = self.trace_plot
        pl.clear()
        c = plot_colors()
        if res is None or res.chains is None:
            ax = pl.figure.add_subplot(111)
            ax.text(0.5, 0.5, "trace plots available for MCMC chain engines (e.g. adaptive_metropolis)",
                    ha="center", va="center", transform=ax.transAxes, color=c["fg"])
            ax.set_axis_off()
            pl.finish()
            return
        chains = res.chains
        d = chains.shape[2]
        axs = pl.figure.subplots(d, 1, sharex=True, squeeze=False).ravel()
        for j in range(d):
            for ch in range(chains.shape[0]):
                axs[j].plot(chains[ch, :, j], lw=0.6, alpha=0.75)
            axs[j].set_ylabel(res.names[j], fontsize=8)
            axs[j].grid(True, color=c["grid"], lw=0.4)
        axs[-1].set_xlabel("iteration (post burn-in)")
        pl.finish()

    def _draw_ppc(self, res: bc.CalibResult | None) -> None:
        pl = self.ppc_plot
        pl.clear()
        c = plot_colors()
        if res is None or res.ppc is None:
            ax = pl.figure.add_subplot(111)
            ax.text(0.5, 0.5, "posterior predictive check appears after calibration",
                    ha="center", va="center", transform=ax.transAxes, color=c["fg"])
            ax.set_axis_off()
            pl.finish()
            return
        names = list(res.obs_names)
        m = len(names)
        ym = np.asarray(res.ppc["y_mean"], dtype=float)
        q05 = np.asarray(res.ppc["y_q05"], dtype=float)
        q95 = np.asarray(res.ppc["y_q95"], dtype=float)
        y_obs = np.asarray(res.y_obs, dtype=float)
        y_sd = np.asarray(res.ppc.get("y_sd", np.maximum((q95 - q05) / 3.29, 1e-12)), dtype=float)

        ncols = min(m, 4)
        nrows = int(np.ceil(m / ncols))
        axs = pl.figure.subplots(nrows, ncols, squeeze=False).ravel()
        for j in range(m):
            ax = axs[j]
            lo_err = max(float(ym[j] - q05[j]), 0.0)
            hi_err = max(float(q95[j] - ym[j]), 0.0)
            ax.errorbar(
                [0.0], [ym[j]], yerr=[[lo_err], [hi_err]], fmt="o", capsize=5,
                color=c["highlight"], label="pred. mean ± 90% band",
            )
            ax.scatter([0.0], [y_obs[j]], marker="*", s=110, color=c["bad"], zorder=5, label="observed y")
            z = (y_obs[j] - ym[j]) / max(float(y_sd[j]), 1e-12)
            ax.set_title(f"{names[j]} (z = {z:+.2f}σ)", fontsize=9)
            ax.set_xticks([])
            ax.set_xlim(-0.5, 0.5)
            ax.grid(True, axis="y", color=c["grid"], lw=0.4)
            if j == 0:
                ax.legend(frameon=False, fontsize=7.5, loc="best")
        for j in range(m, len(axs)):
            axs[j].set_axis_off()
        pl.figure.suptitle("Posterior predictive check (per-output scale)", fontsize=10)
        pl.finish()

    def _display_verify(self, ver: dict[str, Any]) -> None:
        res = self.last_result
        rows = []
        for i, nm in enumerate(ver["outputs"]):
            obs_v = f"{res.y_obs[i]:.5g}" if res is not None and i < len(res.y_obs) else "-"
            pred_v = f"{ver['predicted_mean_pt'][i]:.5g}" if ver["predicted_mean_pt"] is not None else "-"
            sol_v = f"{ver['solved_mean_pt'][i]:.5g}"
            sd_v = f"{np.nanstd(ver['solved_draws'][:, i]):.3g}"
            rows.append((nm, obs_v, pred_v, sol_v, sd_v))
        self.verify_table.set_rows(rows)

        pl = self.verify_plot
        pl.clear()
        ax = pl.figure.add_subplot(111)
        c = plot_colors()
        x = np.arange(len(ver["outputs"]))
        if ver["predicted_mean_pt"] is not None:
            ax.scatter(x - 0.12, ver["predicted_mean_pt"], s=55, label="surrogate at post. mean", color=c["highlight"])
        ax.scatter(x + 0.12, ver["solved_mean_pt"], marker="s", s=55, label="solver at post. mean", color=c["ok"])
        if res is not None and len(res.y_obs) == len(ver["outputs"]):
            ax.scatter(x, res.y_obs, marker="*", s=95, label="observed y", color=c["bad"])
        ax.set_xticks(x)
        ax.set_xticklabels(ver["outputs"])
        ax.set_title("Direct solver verification vs surrogate prediction", fontsize=9)
        ax.grid(True, axis="y", color=c["grid"], lw=0.4)
        ax.legend(frameon=False, fontsize=8)
        pl.finish()

    # ---- Persistence ------------------------------------------------------------------------------------------
    def save_calibration_file(self, path_prefix: str) -> tuple[str, str]:
        if self.last_result is None:
            raise ValueError("no calibration result to save")
        jp, npzp = bc.save_calibration(path_prefix, self.last_result)
        base = os.path.splitext(jp)[0]
        if self.corner_plot.figure.axes:
            self.corner_plot.figure.savefig(f"{base}_corner.png", dpi=130)
        if self.ppc_plot.figure.axes:
            self.ppc_plot.figure.savefig(f"{base}_ppc.png", dpi=130)
        self.log.emit(f"calibration saved to {jp} (+ {os.path.basename(npzp)})")
        return jp, npzp

    def _save_dialog(self) -> None:
        if self.last_result is None:
            QMessageBox.information(self, "Save calibration", "Run calibration first.")
            return
        os.makedirs("runs/gui_studies", exist_ok=True)
        p, _ = QFileDialog.getSaveFileName(self, "Save calibration", "runs/gui_studies/calib.json", "JSON (*.json)")
        if p:
            self.save_calibration_file(p)

    def _load_dialog(self) -> None:
        p, _ = QFileDialog.getOpenFileName(self, "Load calibration", "runs/gui_studies", "JSON (*.json)")
        if p:
            try:
                data = bc.load_calibration(p)
                eng = data["doc"]["engine"]
                nd = len(data["arrays"]["samples"])
                self.log.emit(f"loaded calibration {p} (engine={eng}, n={nd})")
                self.strip.set_status("LOADED", "ok", f"{eng} ({nd} draws)")
            except Exception as e:  # noqa: BLE001
                QMessageBox.warning(self, "Load calibration", str(e))

    def redraw_plots(self) -> None:
        if self.last_result is not None:
            self._display_result(self.last_result)
        if self.last_verify is not None:
            self._display_verify(self.last_verify)
