"""Offscreen Qt tests for Tab 5 (Calibration) in P3.2."""

from __future__ import annotations

import os
import time

import pytest
from uqkit.design import Sobol
from uqkit.exec import SerialExecutor, Study
from uqkit.testing import IshigamiModel

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
try:
    from PySide6.QtWidgets import QApplication
except ImportError as e:
    if os.environ.get("UFE_REQUIRE_GUI"):
        raise
    pytest.skip(f"GUI tests need the 'gui' extra and Qt system libraries: {e} "
                "(set UFE_REQUIRE_GUI=1 to make this an error)", allow_module_level=True)

pytestmark = pytest.mark.filterwarnings("ignore:Enum value:DeprecationWarning")

from ufe_gui import backend_analysis as ba  # noqa: E402
from ufe_gui import backend_calib as bc  # noqa: E402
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
    w.calib_tab.stop()
    w.surrogate_tab.stop()
    w.campaign_tab.stop()
    w.run_tab.stop()
    w.close()


def test_calib_tab_synthetic_ishigami_click_flow(app, win, tmp_path):
    # Pre-populate AppState with a fast in-process Ishigami dataset + GP surrogate
    study = Study(IshigamiModel(), Sobol(seed=0), tmp_path / "ishi64", seed=0)
    ds = study.run(SerialExecutor(), n=64)
    fit = ba.fit_scalar_surrogate(
        ds, {"kind": "gp", "kernel": "matern52", "n_restarts": 1, "k": 5, "outputs": ["y"], "seed": 0}
    )
    win.state.set_dataset(ds, store_path=str(tmp_path / "ishi64"), model_config={"kind": "ishigami"})
    win.state.set_surrogate("gp", fit)

    cal = win.calib_tab
    win.tabs.setCurrentWidget(cal)
    cal.n_samples_spin.setValue(300)
    cal.strip.start_btn.click()
    _spin(app, lambda: not cal.running, timeout=45)

    assert cal.last_result is not None
    assert cal.last_result.inverse_crime is False
    assert cal.summary_table.rowCount() == 3
    assert len(cal.corner_plot.figure.axes) == 9
    assert len(cal.ppc_plot.figure.axes) == 1
    assert "non-inverse-crime" in cal.meta_lbl.text()

    # Save & load round-trip
    jp, npzp = cal.save_calibration_file(str(tmp_path / "cal_save"))
    assert os.path.isfile(jp) and os.path.isfile(npzp)
    loaded = bc.load_calibration(jp)
    assert loaded["doc"]["engine"] == "tempered_smc"

    # Theme switch
    win.set_theme("dark")
    win.set_theme("light")
