"""Offscreen Qt tests for Tab 4 (Surrogates and sensitivity) in P2.4."""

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
    w.surrogate_tab.stop()
    w.campaign_tab.stop()
    w.run_tab.stop()
    w.close()


def test_ishigami_click_flow_gp_sobol_and_save_load(app, win, tmp_path):
    ct, st = win.campaign_tab, win.surrogate_tab

    # 1. Configure & run Ishigami campaign by clicking
    ct.model_kind.setCurrentIndex(ct.model_kind.findData("ishigami:steady"))
    ct.n_spin.setValue(64)
    ct.workers_spin.setValue(1)
    ct.store_edit.setText(str(tmp_path / "ishi_flow"))
    ct._custom_store = True
    ct.strip.start_btn.click()
    _spin(app, lambda: not ct.running, timeout=45)
    assert win.state.dataset is not None and win.state.dataset.n == 64

    # 2. Switch to Tab 4, fit GP by clicking
    win.tabs.setCurrentWidget(st)
    st.gp_restarts.setValue(1)
    st.sobol_n.setValue(512)
    st.sobol_boot.setValue(30)
    st.fit_scalar_btn.click()
    _spin(app, lambda: not st.running, timeout=45)
    assert "gp" in st.scalar_fits
    assert st.cv_table.rowCount() == 1
    assert len(st.parity_plot.figure.axes) == 1
    assert len(st.slice_plot.figure.axes) >= 3

    # 3. Run GP Sobol by clicking
    st.sobol_gp_btn.click()
    _spin(app, lambda: not st.running, timeout=45)
    assert "sobol_gp" in st.sens_results
    assert len(st.sobol_plot.figure.axes) == 1

    # 4. Save & load analysis round-trip (verified)
    out_json = st.save_analysis_file(str(tmp_path / "analysis.json"))
    assert os.path.isfile(out_json)
    st.scalar_fits.clear()
    loaded = st.load_analysis_file(out_json)
    assert loaded["verified"] is True
    assert "gp" in st.scalar_fits
    assert "VERIFIED" in st.strip.status.text()

    # 5. Theme switch
    win.set_theme("dark")
    win.set_theme("light")


def test_regime_split_creates_two_surrogates(app, win):
    ct, st = win.campaign_tab, win.surrogate_tab
    csv_path = Path(__file__).resolve().parents[1] / "campaign" / "design_stability.csv"
    assert ct.import_campaign_file(str(csv_path))

    win.tabs.setCurrentWidget(st)
    # Select only 'cd' to keep fit fast
    for name, cb in st._scalar_checks.items():
        cb.setChecked(name == "cd")
    st.regime_chk.setChecked(True)
    st.regime_col.setCurrentText("stable")
    st.gp_restarts.setValue(1)
    st.cv_k.setValue(3)
    st.fit_scalar_btn.click()
    _spin(app, lambda: not st.running and not st._pending_jobs, timeout=60)
    assert "gp [stable]" in st.scalar_fits
    assert "gp [unstable]" in st.scalar_fits
