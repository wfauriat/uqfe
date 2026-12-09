"""Offscreen Qt tests for Tab 3 (Campaign) in P2.2."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
try:
    from PySide6.QtWidgets import QApplication
except ImportError as e:
    if os.environ.get("UFE_REQUIRE_GUI"):
        raise
    pytest.skip(f"GUI tests need the 'gui' extra and Qt system libraries: {e} "
                "(set UFE_REQUIRE_GUI=1 to make this an error)", allow_module_level=True)

pytestmark = pytest.mark.filterwarnings("ignore:Enum value:DeprecationWarning")

from ufe_gui.app import MainWindow  # noqa: E402
from ufe_gui.theme import apply_theme  # noqa: E402


def _spin(app, cond, timeout=60.0):
    t0 = time.time()
    while not cond():
        app.processEvents()
        time.sleep(0.02)
        assert time.time() - t0 < timeout, "GUI did not reach the expected state in time"
    app.processEvents()


@pytest.fixture(scope="module")
def app():
    a = QApplication.instance() or QApplication([])
    apply_theme(a, "light")
    return a


@pytest.fixture
def win(app):
    w = MainWindow()
    w.show()
    yield w
    w.campaign_tab.stop()
    w.run_tab.stop()
    w.close()


def test_campaign_tab_ishigami_flow(app, win, tmp_path):
    ct = win.campaign_tab
    win.tabs.setCurrentWidget(ct)
    # Select Ishigami test model
    idx = ct.model_kind.findData("ishigami:steady")
    assert idx >= 0
    ct.model_kind.setCurrentIndex(idx)
    ct.n_spin.setValue(32)
    ct.workers_spin.setValue(1)
    ct.store_edit.setText(str(tmp_path / "ishi_gui"))
    ct._custom_store = True

    # Preview design
    ct.preview_design_btn.click()
    assert ct._last_preview is not None and ct._last_preview["n"] == 32

    # Run campaign by clicking Run
    ct.strip.start_btn.click()
    assert ct.running
    # Until the first run finishes the bar is busy (indeterminate), not a frozen 0 %
    assert ct.strip.progress.maximum() == 0
    assert "waiting for the first run" in ct.strip.status.text()
    _spin(app, lambda: not ct.running, timeout=60)
    assert ct.strip.progress.maximum() == 1000 and ct.strip.progress.value() == 1000
    assert win.state.dataset is not None
    assert win.state.dataset.n == 32
    assert int(win.state.dataset.valid().sum()) == 32
    assert ct.table_model.rowCount() == 32
    assert "32/32 OK" in ct.ds_summary.text()


def test_campaign_tab_import_csv_and_open_row(app, win):
    ct = win.campaign_tab
    csv_path = Path(__file__).resolve().parents[1] / "campaign" / "design_stability.csv"
    assert ct.import_campaign_file(str(csv_path))
    assert win.state.dataset is not None and win.state.dataset.n == 128
    assert ct.table_model.rowCount() == 128

    # Filter status
    ct.status_filter.setCurrentText("OK")
    assert ct.table_model.rowCount() == int(win.state.dataset.valid().sum())
    ct.status_filter.setCurrentText("ALL")
    assert ct.table_model.rowCount() == 128

    # Open row 0 as single run -> switches to Tab 1 Case with matching Ubar
    assert ct.open_selected_row()
    assert win.tabs.currentWidget() is win.case_tab
    expected_ubar = float(win.state.dataset.theta[0, 0])
    assert win.case_tab.config().physics.Ubar == pytest.approx(expected_ubar, rel=1e-4)

    # Dark theme switch
    win.set_theme("dark")
    win.set_theme("light")
