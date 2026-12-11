"""Regime pair panel (page of Tab 3): one box, a steady campaign with stability, an adaptive unsteady campaign.

The panel is a thin Qt layer over :mod:`ufe_gui.backend_pair`: it builds the payload of a :class:`PairJob`, shows its
three phases, summarises existing pairs and adopts two existing stores as a pair.  See ``docs/specs/PAIR_SPEC.md``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)
from uqkit.core import DatasetStore

from ufe_gui import backend_pair as bp
from ufe_gui import backend_study as bs
from ufe_gui.backend_workbench import list_stores
from ufe_gui.state import AppState
from ufe_gui.theme import plot_colors
from ufe_gui.widgets import ParamTable, ProgressStrip

__all__ = ["PairPanel"]

_RE_C_DFG = 48.7        # campaign/analysis/REPORT.md: critical Re of the DFG circle (GP; S3 direct 48.68)
_PHASE_TEXT = {"base": "1/3 steady campaign", "plan": "2/3 choosing unsteady points", "shed": "3/3 unsteady campaign"}


def _store_label(path: str) -> str:
    try:
        cfg = DatasetStore(Path(path)).extra().get("gui_study_config") or {}
        mode = (cfg.get("model") or {}).get("mode", "?")
    except Exception:  # noqa: BLE001 - listed anyway, adoption reports the problem
        mode = "?"
    return f"{os.path.basename(path)}  [{mode}]"


class PairPanel(QWidget):
    """Create, run, inspect and adopt regime pairs."""

    log = Signal(str)
    pair_changed = Signal(str)          # pair directory, after a run, an adoption or a selection

    def __init__(self, state: AppState, root: str = os.path.join("runs", "gui_pairs"), parent: QWidget | None = None):
        super().__init__(parent)
        self.state = state
        self.job: bp.PairJob | None = None
        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(150)
        self._poll_timer.timeout.connect(self._poll)

        body = QWidget()
        lay = QVBoxLayout(body)

        # ---- New pair -------------------------------------------------------------------------------------------
        g_new = QGroupBox("New pair: one box, two campaigns")
        f = QFormLayout(g_new)
        self.name_edit = QLineEdit("pair")
        self.root_edit = QLineEdit(root)
        self.geom_chk = QCheckBox("include geometry parameters (R, cy, aspect, angle)")
        self.param_table = ParamTable()
        self.param_table.setMinimumHeight(170)
        self.param_table.set_specs(bp.pair_default_rows())
        self.level = QComboBox()
        for lv in ("level0", "level1", "level2"):
            self.level.addItem(lv, lv)
        self.stability = QSpinBox()
        self.stability.setRange(1, 4)
        self.stability.setToolTip("Leading eigenvalues of the linearised operator. At least 1: lambda1_re decides "
                                  "which points shed.")
        self.n_base = QSpinBox()
        self.n_base.setRange(8, 5000)
        self.n_base.setValue(64)
        self.seed = QSpinBox()
        self.seed.setRange(0, 10**6)
        self.n_regime = QSpinBox()
        self.n_regime.setRange(2, 2000)
        self.n_regime.setValue(24)
        self.p_min = QDoubleSpinBox()
        self.p_min.setRange(0.05, 0.95)
        self.p_min.setSingleStep(0.05)
        self.p_min.setValue(bp.P_MIN)
        self.p_min.setToolTip("Unsteady runs are placed where the steady campaign predicts P(shedding) >= p_min. "
                              "Lower keeps points on the stable side of onset, so the transition is sampled.")
        self.pool = QSpinBox()
        self.pool.setRange(256, 200000)
        self.pool.setValue(bp.POOL_SIZE)
        self.T = QDoubleSpinBox()
        self.T.setRange(0.1, 200.0)
        self.T.setValue(8.0)
        self.t_avg = QDoubleSpinBox()
        self.t_avg.setRange(0.0, 200.0)
        self.t_avg.setValue(5.0)
        self.workers = QSpinBox()
        ncpu = os.cpu_count() or 1
        self.workers.setRange(1, max(1, ncpu))
        self.workers.setValue(max(1, ncpu - 1))
        self.re_lbl = QLabel()
        self.re_lbl.setWordWrap(True)
        self.cost_lbl = QLabel()
        self.cost_lbl.setWordWrap(True)

        f.addRow("pair name", self.name_edit)
        f.addRow("folder", self.root_edit)
        f.addRow(self.geom_chk)
        f.addRow(self.param_table)
        f.addRow("", self.re_lbl)
        f.addRow("mesh level", self.level)
        f.addRow("stability eigvals", self.stability)
        f.addRow("steady runs", self.n_base)
        f.addRow("seed", self.seed)
        f.addRow("unsteady runs", self.n_regime)
        f.addRow("p_min", self.p_min)
        f.addRow("candidate pool", self.pool)
        f.addRow("end time T", self.T)
        f.addRow("averaging window", self.t_avg)
        f.addRow("workers", self.workers)
        f.addRow("", self.cost_lbl)
        lay.addWidget(g_new)

        # ---- Existing pairs ---------------------------------------------------------------------------------------
        g_ex = QGroupBox("Existing pairs")
        ve = QVBoxLayout(g_ex)
        bar = QHBoxLayout()
        self.pairs_combo = QComboBox()
        self.refresh_btn = QPushButton("Refresh")
        self.open_base_btn = QPushButton("Open steady store")
        self.open_shed_btn = QPushButton("Open unsteady store")
        for w in (self.pairs_combo, self.refresh_btn, self.open_base_btn, self.open_shed_btn):
            bar.addWidget(w)
        bar.setStretch(0, 1)
        self.summary_lbl = QLabel("no pair selected")
        self.summary_lbl.setWordWrap(True)
        ve.addLayout(bar)
        ve.addWidget(self.summary_lbl)
        lay.addWidget(g_ex)

        # ---- Adopt ------------------------------------------------------------------------------------------------
        g_ad = QGroupBox("Adopt two existing stores as a pair")
        fa = QFormLayout(g_ad)
        self.adopt_base = QComboBox()
        self.adopt_shed = QComboBox()
        self.adopt_btn = QPushButton("Adopt as pair (uses the name above)")
        fa.addRow("steady store (with stability)", self.adopt_base)
        fa.addRow("unsteady store", self.adopt_shed)
        fa.addRow(self.adopt_btn)
        lay.addWidget(g_ad)
        lay.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(body)
        self.strip = ProgressStrip("Run pair  ▶", "Stop  ■")
        self.phase_lbl = QLabel("")
        self.phase_lbl.setWordWrap(True)
        intro = QLabel("<b>Regime pair.</b> Its own box and settings, independent of the single-campaign form on the "
                       "left and of the Run campaign button above. One steady campaign with linear stability, then an "
                       "unsteady campaign only where the flow is predicted to shed.")
        intro.setWordWrap(True)
        outer = QVBoxLayout(self)
        outer.addWidget(intro)
        outer.addWidget(self.strip)
        outer.addWidget(self.phase_lbl)
        outer.addWidget(scroll, 1)

        self.strip.start_clicked.connect(self.start)
        self.strip.stop_clicked.connect(self.stop)
        self.geom_chk.toggled.connect(lambda on: self.param_table.set_specs(bp.pair_default_rows(on)))
        self.param_table.changed.connect(self._refresh_labels)
        for w in (self.level, self.stability, self.n_base, self.n_regime, self.workers, self.T, self.t_avg):
            sig = w.currentIndexChanged if isinstance(w, QComboBox) else w.valueChanged
            sig.connect(self._refresh_labels)
        self.refresh_btn.clicked.connect(self.refresh)
        self.pairs_combo.currentIndexChanged.connect(self._show_summary)
        self.open_base_btn.clicked.connect(lambda: self._open_member("base"))
        self.open_shed_btn.clicked.connect(lambda: self._open_member("shed"))
        self.adopt_btn.clicked.connect(self.adopt)
        self.refresh()
        self._refresh_labels()

    # -- inputs -----------------------------------------------------------------------------------------------------
    @property
    def pair_dir(self) -> str:
        return os.path.join(self.root_edit.text().strip(), self.name_edit.text().strip())

    def _configs(self) -> tuple[dict, dict]:
        return bp.pair_model_configs(self.level.currentData(), self.stability.value(), self.T.value(),
                                     self.t_avg.value())

    def payload(self) -> dict[str, Any]:
        """Validated :class:`PairJob` payload for the current form (raises ``ValueError`` / ``PairError``)."""
        bp.check_name(self.name_edit.text().strip())
        if not self.root_edit.text().strip():
            raise ValueError("the folder cannot be empty")
        if self.t_avg.value() >= self.T.value():
            raise ValueError("the averaging window must be shorter than the end time T")
        space, fixed = bs.rows_to_space_and_fixed(self.param_table.specs())
        base, regime = self._configs()
        return bp.build_pair_payload(self.pair_dir, self.name_edit.text().strip(), space, fixed, base, regime,
                                     self.n_base.value(), self.n_regime.value(), self.seed.value(), self.p_min.value(),
                                     self.pool.value(), self.workers.value())

    def _refresh_labels(self, *_) -> None:
        c = plot_colors()
        rows = self.param_table.specs()
        by = {r["name"]: r for r in rows}
        try:
            lo_u, hi_u = bs._param_box_bounds(by["Ubar"])
            lo_n, hi_n = bs._param_box_bounds(by["nu"])
            r_lo, r_hi = bs._param_box_bounds(by["R"])
            re_lo, re_hi = lo_u * 2 * r_lo / max(hi_n, 1e-12), hi_u * 2 * r_hi / max(lo_n, 1e-12)
            ub = (lo_u, hi_u)
            re_nom = 2.0 * float(by["R"]["nominal"]) / (0.5 * (lo_n + hi_n))
            above = float(np.clip((ub[1] - _RE_C_DFG / re_nom) / max(ub[1] - ub[0], 1e-12), 0.0, 1.0))
            self.re_lbl.setText(
                f"Re = Ubar 2R / nu spans about {re_lo:.0f} to {re_hi:.0f}. The box must straddle onset (an earlier "
                f"campaign found Re_c between 36 and 73 over the geometry box). Roughly {100 * above:.0f}% of the "
                f"Ubar range is above Re {_RE_C_DFG} (DFG circle, nominal R and nu): the steady campaign needs at "
                f"least {bp.K_MIN} runs on each side, so keep that share away from 0 and 100%.")
        except Exception:  # noqa: BLE001 - incomplete table while editing
            self.re_lbl.setText("")
        try:
            base, regime = self._configs()
            est = bp.estimate_pair_cost(base, regime, self.n_base.value(), self.n_regime.value(),
                                        self.workers.value())
            self.cost_lbl.setText(f"rough cost: {est['total_min']:.1f} min "
                                  f"(steady {est['base_s'] / 60:.1f}, unsteady {est['regime_s'] / 60:.1f}); "
                                  f"<span style='color:{c['warn']}'>the unsteady runs go only to points "
                                  "predicted to shed</span>")
        except Exception:  # noqa: BLE001
            self.cost_lbl.setText("")

    # -- running ----------------------------------------------------------------------------------------------------
    @property
    def running(self) -> bool:
        return self.job is not None and self.job.state == "running"

    def start(self) -> bool:
        if self.running:
            return False
        try:
            payload = self.payload()
            space, fixed = bs.rows_to_space_and_fixed(self.param_table.specs())
            base, regime = self._configs()
            bp.ensure_pair(payload["pair_dir"], payload["name"], space, fixed, base, regime,
                           {"name": "Sobol", "seed": payload["seed"], "n": payload["n_base"]},
                           {"n": payload["n_regime"], "p_min": payload["p_min"], "pool": payload["pool"],
                            "seed": payload["seed"] + 1})
        except Exception as e:  # noqa: BLE001 - shown to the user
            QMessageBox.warning(self, "Regime pair", str(e))
            return False
        self.job = bp.PairJob(payload).start()
        self.strip.set_running(True, busy=True)
        self.strip.set_status("RUNNING", "warn", "starting")
        self.phase_lbl.setText("")
        self.log.emit(f"pair {payload['name']} started: {payload['n_base']} steady + up to {payload['n_regime']} "
                      f"unsteady runs, {payload['workers']} workers, folder {payload['pair_dir']}")
        self._poll_timer.start()
        return True

    def stop(self) -> None:
        if self.running:
            self.job.cancel()
            self._poll_timer.stop()
            self.strip.set_running(False)
            self.strip.set_status("CANCELLED", "warn", "run again to resume: finished runs are kept")
            self.log.emit("pair cancelled; the same set-up resumes from the stored runs")
            self.refresh()

    def _poll(self) -> None:
        job = self.job
        if job is None:
            self._poll_timer.stop()
            return
        for ev in job.poll():
            if ev.get("stage") == "phase":
                self.phase_lbl.setText(f"<b>{_PHASE_TEXT.get(ev['phase'], ev['phase'])}</b>: {ev.get('label', '')}")
            elif ev.get("stage") == "progress" and "frac" in ev:
                self.strip.set_fraction(ev["frac"])
                self.strip.set_status("RUNNING", "warn", f"{ev['done']} / {ev['n']} in "
                                      f"{_PHASE_TEXT.get(ev.get('phase', ''), '')} ({job.elapsed:.0f} s)")
            elif ev.get("stage") == "plan":
                self.log.emit("pair: " + "; ".join(ev["notes"]) + f" ({ev['n_points']} unsteady points chosen "
                              f"from {ev['n_eligible']} eligible candidates)")
        if job.state == "running":
            return
        self._poll_timer.stop()
        self.strip.set_running(False)
        self.job = None
        if job.state == "done":
            r = job.result
            self.strip.set_fraction(1.0)
            self.strip.set_status("DONE", "ok", f"{r.n_base_ok}/{r.n_base} steady, {r.n_regime_ok}/{r.n_regime} "
                                  f"unsteady runs OK in {r.wall:.0f} s")
            self.log.emit(f"pair done: {r.pair_dir}")
            self.refresh(select=r.pair_dir)
            self.pair_changed.emit(r.pair_dir)
        else:
            last = job.error.strip().splitlines()[-1] if job.error else job.state
            self.strip.set_status(job.state.upper(), "bad", last)
            self.log.emit(f"pair {job.state}:\n{job.error}")
            self.refresh()

    # -- existing pairs and adoption ----------------------------------------------------------------------------------
    def refresh(self, select: str | None = None) -> None:
        keep = select or self.pairs_combo.currentData()
        self.pairs_combo.blockSignals(True)
        self.pairs_combo.clear()
        for p in bp.list_pairs(self.root_edit.text().strip() or "runs/gui_pairs"):
            self.pairs_combo.addItem(os.path.basename(p), p)
        k = self.pairs_combo.findData(keep) if keep else -1
        self.pairs_combo.setCurrentIndex(max(k, 0) if self.pairs_combo.count() else -1)
        self.pairs_combo.blockSignals(False)
        for combo in (self.adopt_base, self.adopt_shed):
            kept = combo.currentData()
            combo.clear()
            for s in list_stores():
                combo.addItem(_store_label(s), s)
            combo.setCurrentIndex(max(combo.findData(kept), 0) if combo.count() else -1)
        self._show_summary()

    def _show_summary(self, *_) -> None:
        path = self.pairs_combo.currentData()
        self.open_base_btn.setEnabled(path is not None)
        self.open_shed_btn.setEnabled(path is not None)
        if path is None:
            self.summary_lbl.setText("no pair yet: run one above, or adopt two stores")
            return
        c = plot_colors()
        try:
            s = bp.pair_summary(path)
        except Exception as e:  # noqa: BLE001
            self.summary_lbl.setText(f"<span style='color:{c['bad']}'>{e}</span>")
            return
        lines = []
        for m in s["members"]:
            req = f" of {m['requested']}" if m["requested"] else ""
            lines.append(f"<b>{m['id']}</b> ({m['mode']}, {m['state']}): {m['n_ok']} OK / {m['n_rows']} rows{req}")
        if s["onset"] is not None:
            lines.append(s["onset"].message)
        if s["pool"] is not None:
            lines.append(f"adaptive pool: {s['pool']} points")
        for e in s["checks"].errors:
            lines.append(f"<span style='color:{c['bad']}'>{e}</span>")
        for w in s["checks"].warnings:
            lines.append(f"<span style='color:{c['warn']}'>{w}</span>")
        self.summary_lbl.setText("<br>".join(lines))
        self.pair_changed.emit(path)

    def _open_member(self, mid: str) -> None:
        path = self.pairs_combo.currentData()
        if path is None:
            return
        spec = bp.load_pair(path)
        self.state.request_store(str(bp.store_path(path, spec.member(mid))))

    def adopt(self) -> bool:
        try:
            base, shed = self.adopt_base.currentData(), self.adopt_shed.currentData()
            if not base or not shed or base == shed:
                raise ValueError("choose two different stores: the steady one with stability, and the unsteady one")
            name = self.name_edit.text().strip()
            bp.check_name(name)
            bp.adopt_pair(self.pair_dir, name, {"base": base, "shed": shed}, "base")
        except Exception as e:  # noqa: BLE001 - shown to the user
            QMessageBox.warning(self, "Adopt pair", str(e))
            return False
        self.log.emit(f"adopted {os.path.basename(base)} + {os.path.basename(shed)} as pair {name}")
        self.refresh(select=self.pair_dir)
        return True
