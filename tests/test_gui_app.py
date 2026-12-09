"""Qt GUI (offscreen): form <-> configuration, a real run through the Run button, field viewer, save/load, themes.

Skipped, with the reason shown, when PySide6 (``uv sync --extra gui``) or its system libraries are missing.  Set
``UFE_REQUIRE_GUI=1`` to turn that skip into a failure (CI, or after installing the extra): a skip is not a pass.
"""

import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
try:
    from PySide6.QtWidgets import QApplication
except ImportError as e:            # PySide6 absent, or a system library (libEGL, libxkbcommon, ...) missing
    if os.environ.get("UFE_REQUIRE_GUI"):
        raise
    pytest.skip(f"GUI tests need the 'gui' extra and Qt system libraries: {e} "
                "(set UFE_REQUIRE_GUI=1 to make this an error)", allow_module_level=True)

from ufe_gui import backend as be  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore:Enum value:DeprecationWarning")  # matplotlib's Qt backend
from ufe_gui.app import MainWindow  # noqa: E402
from ufe_gui.theme import apply_theme  # noqa: E402


def _spin(app, cond, timeout=120.0):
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
    w.run_tab.stop()
    w.close()


def test_form_roundtrips_presets_and_flags_edits(app, win):
    ct = win.case_tab
    for key in ("dfg-2d1", "dfg-2d2"):
        cfg = be.preset(key)
        ct.set_config(cfg)
        assert ct.config().hash == cfg.hash, key                       # the form loses nothing
        assert ct.preset.currentData() == key
    ct.phys["nu"].setValue(2e-3)
    assert ct.config().physics.nu == pytest.approx(2e-3)
    assert ct.preset.currentData() == "" and "Re</b> = Ubar D / nu = <b>50" in ct.derived.text()
    ct.geom["aspect"].setValue(1.3)
    assert ct.config().mesh.geometry == {"aspect": pytest.approx(1.3)}   # only non-default geometry is stored
    ct.T.setValue(2.0)
    assert "t_avg must be below T" in ct.derived.text()
    ct.solver.setCurrentIndex(ct.solver.findData("steady"))
    assert not ct.dt.isEnabled() and ct.stability.isEnabled()


def test_mesh_preview_reports_failure(app, win):
    ct = win.case_tab
    _spin(app, lambda: ct.last_preview is not None)
    assert ct.last_preview.ok and "mesh OK" in ct.quality.text()
    bad = be.preset("dfg-2d2").replace(mesh={"geometry": {"cy": 0.36, "R": 0.08}})
    ct.last_preview = None
    ct.set_config(bad)
    assert ct.config().hash == bad.hash                              # loaded as is, not clamped
    assert "outside the advisory" in ct.derived.text() and "cy" in ct.derived.text()
    ct.request_preview()
    _spin(app, lambda: ct.last_preview is not None and ct._mesh_rid and not ct.last_preview.ok)
    assert "MESH_FAIL" in ct.quality.text() and "wall" in ct.quality.text()


def test_steady_run_through_the_gui_then_save_and_reload(app, win, tmp_path):
    ct, rt = win.case_tab, win.run_tab
    ct.set_config(be.preset("dfg-2d1"))
    ct.run_btn.click()
    assert rt.running and win.tabs.currentWidget() is rt
    _spin(app, lambda: not rt.running, 240)
    assert rt.bundle is not None and rt.bundle.ok, rt.status.text()
    assert "OK" in rt.status.text()
    v = rt.viewer
    assert {"|u|", "pressure", "vorticity"} <= set(v.views) and not v.slider.isEnabled()
    rows = {rt.table.item(i, 0).text(): rt.table.item(i, 1).text() for i in range(rt.table.rowCount())}
    assert abs(float(rows["cd"]) - 5.578) < 2e-3
    path = rt.bundle.save(str(tmp_path / "run.npz"))
    win.run_tab.bundle = None
    win.load_run_file(path)
    assert rt.bundle is not None and rt.bundle.config.hash == be.preset("dfg-2d1").hash
    win.set_theme("dark")
    win.set_theme("light")


def test_stop_cancels_a_running_case(app, win):
    rt = win.run_tab
    win.start_run(be.preset("dfg-2d2"))
    _spin(app, lambda: len(rt._live["t"]) > 0, 120)
    rt.stop_btn.click()
    assert not rt.running and "CANCELLED" in rt.status.text() and rt.run_btn.isEnabled()


def test_animated_fields_in_the_viewer(app, win):
    from ufe.runner import run

    cfg = be.preset("dfg-2d2").replace(numerics={"T": 0.2}, outputs={"t_avg": 0.1, "snapshot_every": 50})
    b = be.RunBundle.from_result(run(cfg))
    rt = win.run_tab
    rt.show_bundle(b)
    v = rt.viewer
    v.field.setCurrentText("vorticity, snapshots")
    assert v.slider.isEnabled() and v.slider.maximum() == 7
    v.slider.setValue(3)
    assert "t = 0.1000" in v.frame_label.text()
    v.play.setChecked(True)
    _spin(app, lambda: v.slider.value() != 3, 10)
    v.play.setChecked(False)
    v.region.setCurrentText("full channel")
    v.mesh.setChecked(True)
    assert len(v.plot.figure.axes) == 2                         # field + colour bar
