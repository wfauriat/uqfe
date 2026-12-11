"""Tab 7 robustness: replacing a campaign after a build, and painting that cannot fail the application.

Regression for a crash seen after running a campaign in the same session: the widgets of the previous campaign were
repopulated while their signals were live (surrogates of the new campaign evaluated at the old sliders), and a paint
error left a ``QPainter`` active ("endPaint() called with active painter").
"""

from __future__ import annotations

import os
import sys
import traceback
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
try:
    from PySide6.QtCore import qInstallMessageHandler
    from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget
except ImportError as e:
    if os.environ.get("UFE_REQUIRE_GUI"):
        raise
    pytest.skip(f"GUI tests need the 'gui' extra and Qt system libraries: {e} "
                "(set UFE_REQUIRE_GUI=1 to make this an error)", allow_module_level=True)

pytestmark = pytest.mark.filterwarnings("ignore:Enum value:DeprecationWarning")

from uqkit.design import Sobol  # noqa: E402
from uqkit.exec import SerialExecutor, Study  # noqa: E402
from uqkit.testing import IshigamiModel, SyntheticFieldModel  # noqa: E402

from ufe_gui import backend_workbench as bw  # noqa: E402
from ufe_gui.app import MainWindow  # noqa: E402
from ufe_gui.theme import apply_theme  # noqa: E402
from ufe_gui.workbench_widgets import DesignMap, FieldCanvas  # noqa: E402


@pytest.fixture(scope="module")
def app():
    a = QApplication.instance() or QApplication([])
    apply_theme(a, "light")
    return a


@pytest.fixture
def watch():
    """Collect Qt messages and Python exceptions that reach the excepthook (slots, paint events)."""
    qt, excs = [], []
    prev_handler = qInstallMessageHandler(lambda _mode, _ctx, msg: qt.append(msg))
    prev_hook = sys.excepthook
    sys.excepthook = lambda t, v, tb: excs.append("".join(traceback.format_exception(t, v, tb)))
    yield SimpleNamespace(qt=qt, excs=excs)
    qInstallMessageHandler(prev_handler)
    sys.excepthook = prev_hook


@pytest.fixture(scope="module")
def campaigns(tmp_path_factory):
    d = tmp_path_factory.mktemp("robust")
    out = {}
    for name, model, n in (("field60", SyntheticFieldModel(n_nodes=60), 24),
                           ("field90", SyntheticFieldModel(n_nodes=90), 24), ("ishigami", IshigamiModel(), 24)):
        Study(model, Sobol(seed=0), str(d / name), seed=0).run(SerialExecutor(), n=n)
        ds, _ = bw.bs.load_store(str(d / name))
        cfg = ({"kind": "synthetic_field", "n_nodes": model.n_nodes} if hasattr(model, "n_nodes")
               else {"kind": "ishigami"})
        out[name] = (ds, bw.fit_workbench(ds, cfg, rank=6), cfg)
    return out


def _show(win, campaign):
    ds, fits, cfg = campaign
    wt = win.workbench_tab
    wt.set_fits(ds, fits, cfg, {})
    win.grab()
    return wt


def test_replacing_the_campaign_after_a_build_raises_nothing(app, campaigns, watch):
    win = MainWindow()
    win.show()
    try:
        win.tabs.setCurrentWidget(win.workbench_tab)
        # fields -> other space and no fields -> other mesh -> back: what a session with a new campaign does
        for name in ("field60", "ishigami", "field90", "field60", "field60"):
            wt = _show(win, campaigns[name])
            wt.set_point(np.array([0.5 * (lo + hi) for lo, hi in wt.bench.bounds]))
            for i in range(wt.show_combo.count()):
                wt.show_combo.setCurrentIndex(i)
                app.processEvents()
                win.grab()
        assert watch.excs == [], watch.excs[0]
        assert not [m for m in watch.qt if "painter" in m.lower() or "QBackingStore" in m], watch.qt
    finally:
        win.close()


def test_sliders_and_bench_always_agree_after_a_rebuild(app, campaigns, watch):
    win = MainWindow()
    try:
        wt = _show(win, campaigns["field60"])
        assert len(wt.theta()) == 4
        wt = _show(win, campaigns["ishigami"])
        assert len(wt.theta()) == 3 == len(wt.bench.bounds) and wt.map_x.count() == 3
        assert wt.field_combo.count() == 0 and wt.canvas.message
        assert watch.excs == []
    finally:
        win.close()


def test_frames_keep_the_mesh_they_were_made_on(app, campaigns, watch):
    win = MainWindow()
    win.show()
    try:
        wt = _show(win, campaigns["field60"])
        wt._update_fields()
        cells60 = wt.bench.cells
        assert wt._frames["cells"] is cells60
        wt.bench = campaigns["field90"] and bw.Workbench(*campaigns["field90"][:2], campaigns["field90"][2], {})
        assert wt.bench.cells is not cells60                   # the displayed bench changed under the frames ...
        wt._draw()                                             # ... and the old frames must still draw on their mesh
        win.grab()
        assert wt.canvas._data[1] is cells60
        assert watch.excs == [] and not [m for m in watch.qt if "painter" in m.lower()]
    finally:
        win.close()


def test_a_field_on_another_mesh_is_refused_not_rasterised(app, watch):
    canvas = FieldCanvas()
    canvas.resize(400, 300)
    failures = []
    canvas.failed.connect(failures.append)
    pts = np.random.default_rng(0).random((10, 2))
    cells = np.array([[0, 1, 2], [1, 2, 50]], dtype=np.int64)          # index 50 does not exist: unchecked in numba
    canvas.set_field(pts, cells, np.ones(10), 0.0, 1.0, "viridis", "t")
    for _ in range(3):
        assert not canvas.grab().isNull()
    assert len(failures) == 1 and "different campaigns" in failures[0]
    canvas.set_field(pts, cells[:1], np.ones(7), 0.0, 1.0, "viridis", "t")     # wrong number of values
    canvas.grab()
    assert len(failures) == 2 and "7" in failures[1]
    canvas.clear("ok again")
    canvas.set_field(pts, cells[:1], np.ones(10), 0.0, 1.0, "viridis", "t")    # a consistent field still draws
    canvas.grab()
    assert len(failures) == 2
    assert watch.excs == [] and not [m for m in watch.qt if "painter" in m.lower()]


def test_a_paint_error_does_not_leave_the_painter_active(app, watch):
    """Both paint paths: an ordinary repaint through the event loop (the one that printed "endPaint() called with
    active painter" and ended in a segmentation fault before) and ``grab``."""
    host = QWidget()
    QVBoxLayout(host).addWidget(dm := DesignMap())
    host.resize(400, 400)
    host.show()
    failures = []
    dm.failed.connect(failures.append)
    dm.set_data(None, [(0, 0.5, 0.5, "not-a-kind")], (0.5, 0.5), None, ("x", "y"))
    for _ in range(6):
        dm.update()
        host.update()
        app.processEvents()
    for _ in range(3):
        dm.grab()
    assert len(failures) == 1 and "KeyError" in failures[0]
    assert not [m for m in watch.qt if "painter" in m.lower() or "QBackingStore" in m], watch.qt
    dm.set_data(None, [(0, 0.5, 0.5, "used")], (0.5, 0.5), None, ("x", "y"))      # recovers on valid data
    dm.grab()
    assert len(failures) == 1 and watch.excs == []
