"""Offscreen Qt tests of the regime pair panel (chunk 3 of docs/specs/PAIR_SPEC.md).

The job is replaced by an in-process stand-in running the real ``_run_pair_job`` on toy onset models, so no solver and
no child process is involved; the real spawned job is covered by ``test_real_cylinder_pair_in_a_child_process``.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
try:
    from PySide6.QtWidgets import QApplication, QMessageBox
except ImportError as e:
    if os.environ.get("UFE_REQUIRE_GUI"):
        raise
    pytest.skip(f"GUI tests need the 'gui' extra and Qt system libraries: {e} "
                "(set UFE_REQUIRE_GUI=1 to make this an error)", allow_module_level=True)

pytestmark = pytest.mark.filterwarnings("ignore:Enum value:DeprecationWarning")

from uqkit.core import DatasetStore, Result  # noqa: E402

from test_pair_backend import OnsetModel, ShedModel, _record, _run  # noqa: E402
from ufe_gui import backend_pair as bp  # noqa: E402
from ufe_gui import backend_study as bs  # noqa: E402
from ufe_gui import pair_panel as pp  # noqa: E402
from ufe_gui.app import MainWindow  # noqa: E402
from ufe_gui.state import AppState  # noqa: E402
from ufe_gui.theme import apply_theme  # noqa: E402


@pytest.fixture(scope="module")
def app():
    a = QApplication.instance() or QApplication([])
    apply_theme(a, "light")
    return a


class _Onset3(OnsetModel):
    """3-D toy (Ubar, nu, tilt): the onset line only involves Ubar and tilt."""

    def evaluate(self, theta):
        u, _nu, t = np.asarray(theta, float)
        return Result(scalars={"lambda1_re": 4.0 * (u - 0.55 - 0.2 * t), "cd": 1.0 + u})


class _Shed3(ShedModel):
    def evaluate(self, theta):
        u, _nu, t = np.asarray(theta, float)
        return Result(scalars={"cd_mean": 1.2 + u, "cl_amp": max(u - 0.55 - 0.2 * t, 0.0)})


class _InProcessJob:
    """Stand-in for PairJob: runs the real job body synchronously on ``start``."""

    started: list = []
    cancelled: list = []

    def __init__(self, payload):
        self.payload, self.pair_dir = payload, payload["pair_dir"]
        self.state, self.result, self.error, self.elapsed = "idle", None, "", 0.0
        self._events: list = []

    def start(self):
        try:
            self.result = bp._run_pair_job(self.payload, self._events.append)
            self.state = "done"
        except Exception:  # noqa: BLE001
            import traceback
            self.error, self.state = traceback.format_exc(), "error"
        _InProcessJob.started.append(self)
        return self

    def poll(self):
        ev, self._events = self._events, []
        return ev

    def cancel(self):
        _InProcessJob.cancelled.append(self)
        self.state = "cancelled"


@pytest.fixture
def toy(monkeypatch, tmp_path):
    def fake(model_cfg, space, fixed):
        cls = _Onset3 if model_cfg["mode"] == "steady" else _Shed3
        return cls(space=space), space, {}

    monkeypatch.setattr(bs, "build_model", fake)
    monkeypatch.setattr(bp, "PairJob", _InProcessJob)
    _InProcessJob.started, _InProcessJob.cancelled = [], []
    warnings: list[str] = []
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: warnings.append(str(a[2]))))
    monkeypatch.setattr(pp, "list_stores", lambda root="": [])
    return warnings


@pytest.fixture
def panel(app, toy, tmp_path):
    p = pp.PairPanel(AppState(), root=str(tmp_path / "pairs"))
    p.n_base.setValue(40)
    p.n_regime.setValue(10)
    p.pool.setValue(512)
    p.workers.setValue(1)
    yield p
    p.stop()


def test_panel_is_a_page_of_tab_3_and_defaults_to_one_shared_box(app):
    w = MainWindow()
    try:
        tabs = w.campaign_tab.right_tabs
        names = [tabs.tabText(i) for i in range(tabs.count())]
        assert "Regime pair" in names and isinstance(w.campaign_tab.pair_panel, pp.PairPanel)
        p = w.campaign_tab.pair_panel
        by = {r["name"]: r for r in p.param_table.specs() if r["include"]}
        assert set(by) == {"Ubar", "nu", "tilt"}
        assert (by["Ubar"]["p1"], by["Ubar"]["p2"]) == bs.CAMPAIGN_BOX["Ubar"]
        assert "Re" in p.re_lbl.text() and "min" in p.cost_lbl.text()
        assert p.p_min.value() == pytest.approx(0.3) and p.stability.minimum() == 1
    finally:
        w.campaign_tab.stop()
        w.close()


def test_payload_validation(panel):
    pl = panel.payload()
    assert pl["base_model"]["mode"] == "steady" and pl["base_model"]["stability"] >= 1
    assert pl["regime_model"]["mode"] == "unsteady" and pl["n_regime"] == 10 and pl["p_min"] == pytest.approx(0.3)
    panel.name_edit.setText("bad name")
    with pytest.raises(bp.PairError):
        panel.payload()
    panel.name_edit.setText("ok")
    panel.t_avg.setValue(panel.T.value())
    with pytest.raises(ValueError, match="shorter"):
        panel.payload()


def test_geometry_toggle_adds_parameters(panel):
    panel.geom_chk.setChecked(True)
    assert {"R", "cy", "aspect", "angle"} <= {r["name"] for r in panel.param_table.specs() if r["include"]}


def test_run_flow_creates_a_pair_and_reports_it(app, panel, toy, tmp_path):
    seen, opened = [], []
    panel.pair_changed.connect(seen.append)
    panel.state.open_store.connect(opened.append)
    assert panel.start()
    panel._poll()
    assert panel.job is None and "DONE" in panel.strip.status.text()
    assert panel.pairs_combo.count() == 1 and panel.pairs_combo.currentData() == panel.pair_dir
    summary = panel.summary_lbl.text()
    assert "base" in summary and "shed" in summary and "40 OK" in summary and "10 OK" in summary
    assert seen and seen[-1] == panel.pair_dir
    panel._open_member("shed")
    assert opened and opened[-1].endswith(os.path.join("members", "shed"))
    assert panel.strip.start_btn.isEnabled() and not panel.strip.stop_btn.isEnabled()
    assert not toy                                              # no warning dialogs on the happy path


def test_second_start_with_another_box_is_refused_before_launching(app, panel, toy):
    panel.start()
    panel._poll()
    n_before = len(_InProcessJob.started)
    rows = panel.param_table.specs()
    rows[0]["p2"] = rows[0]["p2"] * 0.9
    panel.param_table.set_specs(rows)
    assert not panel.start()
    assert len(_InProcessJob.started) == n_before and "space_hash" in toy[-1]


def test_a_box_that_misses_onset_reports_the_reason(app, panel, toy):
    rows = panel.param_table.specs()
    for r in rows:
        if r["name"] == "Ubar":
            r["p1"], r["p2"] = 0.2, 0.4          # entirely stable for the toy onset line
    panel.param_table.set_specs(rows)
    panel.start()
    panel._poll()
    text = panel.strip.status.text()
    assert "ERROR" in text and "straddle" in text and panel.job is None


def test_stop_cancels_and_marks_the_state(app, panel, toy):
    panel.job = _InProcessJob(panel.payload())
    panel.job.state = "running"
    assert panel.running
    panel.stop()
    assert _InProcessJob.cancelled and "CANCELLED" in panel.strip.status.text()
    panel._poll_timer.stop()


def test_adopting_two_stores(app, panel, toy, monkeypatch, tmp_path):
    sp = bs.rows_to_space_and_fixed(bp.pair_default_rows())[0]
    a = _run(_Onset3(space=sp), tmp_path / "gs" / "a", n=16)
    b = _run(_Shed3(space=sp), tmp_path / "gs" / "b", n=8)
    _record(a, "steady", sp, {}, stability=1)
    _record(b, "unsteady", sp, {})
    monkeypatch.setattr(pp, "list_stores", lambda root="": [str(tmp_path / "gs" / "a"), str(tmp_path / "gs" / "b")])
    panel.refresh()
    assert panel.adopt_base.count() == 2 and "[steady]" in panel.adopt_base.itemText(0)
    assert "[unsteady]" in panel.adopt_shed.itemText(1)
    panel.name_edit.setText("adopted")
    panel.adopt_base.setCurrentIndex(0)
    panel.adopt_shed.setCurrentIndex(1)
    assert panel.adopt()
    assert panel.pairs_combo.currentData() == panel.pair_dir and "base" in panel.summary_lbl.text()
    assert not panel.adopt()                                   # same name again: refused, not overwritten
    assert "already exists" in toy[-1]
    panel.adopt_shed.setCurrentIndex(0)
    panel.name_edit.setText("same")
    assert not panel.adopt() and "two different stores" in toy[-1]
    assert DatasetStore(tmp_path / "gs" / "a").exists()        # source stores untouched


def test_adopt_refuses_an_existing_pair_in_the_backend(tmp_path):
    sp = bs.rows_to_space_and_fixed(bp.pair_default_rows())[0]
    a = _run(_Onset3(space=sp), tmp_path / "a", n=16)
    b = _run(_Shed3(space=sp), tmp_path / "b", n=8)
    _record(a, "steady", sp, {}, stability=1)
    _record(b, "unsteady", sp, {})
    bp.adopt_pair(tmp_path / "p", "p", {"base": str(tmp_path / "a"), "shed": str(tmp_path / "b")}, "base")
    with pytest.raises(bp.PairError, match="already exists"):
        bp.adopt_pair(tmp_path / "p", "p", {"base": str(tmp_path / "a"), "shed": str(tmp_path / "b")}, "base")
