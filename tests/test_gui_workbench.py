"""Workbench (Tab 7): backend against uqkit and the raw dataset, and an offscreen click flow."""

from __future__ import annotations

import os
import time

import numpy as np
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

from uqkit.core import DatasetStore  # noqa: E402
from uqkit.exec import SerialExecutor, Study  # noqa: E402
from uqkit.testing import SyntheticFieldModel  # noqa: E402

from ufe_gui import backend_workbench as bw  # noqa: E402
from ufe_gui.app import MainWindow  # noqa: E402
from ufe_gui.theme import apply_theme  # noqa: E402


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    path = tmp_path_factory.mktemp("wb") / "synth"
    model = SyntheticFieldModel(n_nodes=60)
    Study(model, bw.bs.build_design({"name": "Sobol", "seed": 0}), str(path), seed=0).run(SerialExecutor(), n=32)
    DatasetStore(path).update_extra(gui_study_config={"model": {"kind": "synthetic_field", "n_nodes": 60},
                                                      "fixed": {}})
    return str(path)


def test_rasterize_reproduces_a_linear_field():
    px, py = np.array([0.0, 40.0, 0.0, 40.0]), np.array([0.0, 0.0, 20.0, 20.0])
    cells = np.array([[0, 1, 2], [1, 3, 2]])
    img = bw.rasterize(px, py, 2 * px + 3 * py, cells, 40, 20)
    i, j = np.meshgrid(np.arange(40) + 0.5, np.arange(20) + 0.5)
    np.testing.assert_allclose(img, 2 * i + 3 * j, rtol=1e-6)


def test_workbench_backend_interpolates_the_campaign(store):
    ds, _ = bw.bs.load_store(store)
    model_cfg, fixed = bw.study_context(store, None)
    assert model_cfg["kind"] == "synthetic_field"
    b = bw.Workbench(ds, bw.fit_workbench(ds, model_cfg, rank=10), model_cfg, fixed)
    row, dist = b.nearest(ds.theta[5])
    assert row == 5 and dist < 1e-8
    pred = b.predict_scalars(ds.theta[5])
    for name, (mu, sd) in pred.items():
        truth = ds.scalars[5, ds.scalar_names.index(name)]
        assert abs(mu - truth) < 1e-2 * np.ptp(ds.scalars[:, ds.scalar_names.index(name)]) and sd >= 0
    view = next(iter(b.views.values()))
    mean, std = b.predict_field(view, ds.theta[5])
    truth = b.run_field(view, 5)
    assert mean.shape == truth.shape == std.shape
    # at a training point the GP interpolates the coefficients: what is left is the POD truncation only
    reducer = b.fits.fields[view.source].surrogate.reducer
    projected = view.values(np.asarray(reducer.decode(reducer.encode(ds.fields[view.source][5:6])))[0])
    assert np.linalg.norm(mean - projected) < 1e-2 * np.linalg.norm(truth)
    plane = b.qoi_plane(next(iter(b.fits.scalars)), 0, 1, ds.theta[5], n=7)
    assert plane.shape == (7, 7) and np.isfinite(plane).all()


def test_click_flow(store):
    app = QApplication.instance() or QApplication([])
    apply_theme(app, "light")
    win = MainWindow()
    win.show()
    wt = win.workbench_tab
    try:
        win.state.request_store(store)          # goes through tab 3, so every tab sees the same campaign
        win.tabs.setCurrentWidget(wt)
        assert wt.build()
        t0 = time.time()
        while wt.running:
            app.processEvents()
            time.sleep(0.02)
            assert time.time() - t0 < 90
        assert wt.bench is not None and wt.qoi_table.rowCount() == 2
        wt.goto_run(7)
        assert wt.nearest_row == 7
        wt.pin()
        assert wt.qoi_table.item(0, 3).text() in ("+0", "-0")
        wt.map.point_moved.emit(0.9, 0.1)
        assert wt.qoi_table.item(0, 3).text() not in ("+0", "-0")
        for mode in range(wt.show_combo.count()):
            wt.show_combo.setCurrentIndex(mode)
            assert not wt.canvas.grab().isNull()
        win.state.set_dataset(None)
        assert wt.bench is None
    finally:
        win.close()
