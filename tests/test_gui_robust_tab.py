"""Offscreen Qt tests for Tab 6 (Robust optimisation) in P3.4."""

from __future__ import annotations

import os
import time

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

from ufe_gui import backend_robust as br  # noqa: E402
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
    w.robust_tab.stop()
    w.calib_tab.stop()
    w.surrogate_tab.stop()
    w.campaign_tab.stop()
    w.run_tab.stop()
    w.close()


def test_robust_tab_linear_click_flow_verify_and_save_load(app, win, tmp_path):
    rt = win.robust_tab
    win.tabs.setCurrentWidget(rt)
    rt.source_combo.setCurrentIndex(rt.source_combo.findData("test:linear"))
    rt.n_xi_spin.setValue(256)
    rt.strip.start_btn.click()
    _spin(app, lambda: not rt.running, timeout=45)

    assert rt.last_result is not None
    assert rt.last_result.feasible is True
    assert rt.opt_table.rowCount() >= 2
    assert len(rt.map_plot.figure.axes) == 1

    # Verify histograms by clicking
    rt.verify_btn.click()
    _spin(app, lambda: not rt.running, timeout=45)
    assert rt.last_verify is not None
    assert len(rt.verify_plot.figure.axes) == 1

    # Save & load round-trip
    jp, _ = rt.save_robust_file(str(tmp_path / "rob_save"))
    assert os.path.isfile(jp)
    loaded = br.load_robust(jp)
    assert loaded["config_hash"] == rt.last_result.config_hash

    # Theme switch
    win.set_theme("dark")
    win.set_theme("light")
