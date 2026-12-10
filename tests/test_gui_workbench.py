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

from uqkit.core import Dataset, DatasetStore, Param, ParamSpace, Result, Status, Uniform  # noqa: E402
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


# ---------------------------------------------------------------------------------------------------------------------
# Regime pair, on a toy problem whose onset is known: lambda1_re = (Re - 50) / 50 with Re = 0.1 Ubar / nu
# ---------------------------------------------------------------------------------------------------------------------
SPACE = ParamSpace((Param("Ubar", Uniform(0.2, 1.1)), Param("nu", Uniform(0.9e-3, 1.1e-3))))


def _toy(mode: str, n: int = 40) -> Dataset:
    theta = SPACE.from_unit(np.random.default_rng(1).random((n, SPACE.d)))
    results = []
    for ubar, nu in theta:
        re = 0.1 * ubar / nu
        if mode == "steady":
            results.append(Result(scalars={"cd": 3.0 + ubar, "lambda1_re": (re - 50.0) / 50.0}))
        elif re > 50.0:
            results.append(Result(scalars={"cd_mean": 5.0 + ubar, "cl_growth": 1.0}))
        else:
            results.append(Result.failed(Status.OTHER, "no shedding"))
    names = ["cd", "lambda1_re"] if mode == "steady" else ["cd_mean", "cl_growth"]
    ds = Dataset(SPACE, names, field_specs={})
    ds.append(theta, results)
    return ds


def test_counterparts():
    assert bw.counterpart("cd", {"cd_mean"}) == "cd_mean"
    assert bw.counterpart("|vel_mean|", {"|vel|"}) == "|vel|"
    assert bw.counterpart("St", {"cd"}) is None


def test_regime_pair_switches_at_the_known_onset():
    app = QApplication.instance() or QApplication([])
    steady, unsteady = _toy("steady"), _toy("unsteady")
    cfgs = {m: {"kind": "cylinder", "mode": m} for m in ("steady", "unsteady")}
    assert 0 < bw.regime_mask(steady, "steady").sum() < steady.n
    pair = bw.fit_pair(steady, unsteady, cfgs)
    win = MainWindow()
    wt = win.workbench_tab
    try:
        wt.set_pair(pair, {"steady": steady, "unsteady": unsteady}, cfgs)
        assert abs(wt.classifier.critical_re([0.5, 1.0e-3]) - 50.0) < 0.5

        wt.set_point(np.array([0.3, 1.0e-3]))                      # Re = 30
        assert wt.regime == "steady" and wt.qoi_table.item(0, 0).text() == "cd"
        assert wt.nearest_row in wt.benches["steady"].rows
        wt.pin()
        assert "Close to onset" not in wt.regime_lbl.text()
        wt.set_point(np.array([0.54, 1.0e-3]))                     # Re = 54, just above onset
        assert "Close to onset" in wt.regime_lbl.text()
        wt.set_point(np.array([0.9, 1.0e-3]))                      # Re = 90
        assert wt.regime == "unsteady" and wt.qoi_table.item(0, 0).text() == "cd_mean"
        assert wt.map_qoi.currentText() == "cd_mean"
        delta = float(wt.qoi_table.item(0, 3).text())             # across regimes: cd_mean(0.9) - cd(0.3)
        assert abs(delta - (5.9 - 3.3)) < 0.05

        wt.regime_btns["steady"].setChecked(True)
        assert wt.regime == "steady" and "extrapolating" in wt.regime_lbl.text()
        wt.regime_btns["auto"].setChecked(True)
        assert wt.regime == "unsteady"
        app.processEvents()
    finally:
        win.close()


def test_compatible_partners_requires_same_box_and_stability(tmp_path):
    def make(name, mode, stability=0, hi=1.1):
        space = ParamSpace((Param("Ubar", Uniform(0.2, hi)),))
        study = Study(SyntheticFieldModel(n_nodes=20), bw.bs.build_design({"name": "Sobol"}), str(tmp_path / name),
                      seed=0)
        study.run(SerialExecutor(), n=2)
        model = {"kind": "cylinder", "mode": mode, "level": "level0", "stability": stability}
        DatasetStore(tmp_path / name).update_extra(
            gui_study_config={"model": model, "space": space.to_config(), "fixed": {"L": 2.2}})
        return str(tmp_path / name)

    steady, unsteady = make("s", "steady", stability=1), make("u", "unsteady")
    make("no_stability", "steady")
    make("other_box", "unsteady", hi=1.5)
    assert bw.compatible_partners(steady, str(tmp_path)) == [unsteady]
    assert bw.compatible_partners(unsteady, str(tmp_path)) == [steady]
