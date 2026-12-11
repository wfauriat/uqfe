"""Tab 7 on a regime pair (chunk 4 of docs/specs/PAIR_SPEC.md): context, loading, the tab flow, failure messages.

Pairs are built on disk by the real job body with toy 3-D onset models (``lambda1_re = 4 (Ubar - 0.55 - 0.2 tilt)``,
so onset at Re = 55 for tilt 0, nu = 1e-3); the surrogates are fitted by the real ``FitWorkbenchJob`` child process.
"""

from __future__ import annotations

import os
import time
from types import SimpleNamespace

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

from test_pair_backend import Onset3, Shed3, _record, _run  # noqa: E402
from ufe_gui import backend_pair as bp  # noqa: E402
from ufe_gui import backend_study as bs  # noqa: E402
from ufe_gui import backend_workbench as bw  # noqa: E402
from ufe_gui.app import MainWindow  # noqa: E402
from ufe_gui.theme import apply_theme  # noqa: E402

BASE = {"kind": "toy_onset", "mode": "steady", "level": "level0", "stability": 1}
SHED = {"kind": "toy_shed", "mode": "unsteady", "level": "level0"}


@pytest.fixture(scope="module")
def app():
    a = QApplication.instance() or QApplication([])
    apply_theme(a, "light")
    return a


def _spin(app, cond, timeout=120.0):
    t0 = time.time()
    while not cond():
        app.processEvents()
        time.sleep(0.02)
        assert time.time() - t0 < timeout, "GUI did not reach the expected state in time"
    app.processEvents()


@pytest.fixture(scope="module")
def pair_dir(tmp_path_factory):
    """A finished toy pair on disk (40 steady runs, 12 adaptive unsteady runs)."""
    mp = pytest.MonkeyPatch()
    mp.setattr(bs, "build_model",
               lambda cfg, space, fixed: ((Onset3 if cfg["mode"] == "steady" else Shed3)(space=space), space, {}))
    try:
        d = tmp_path_factory.mktemp("wbpair") / "demo"
        space, fixed = bs.rows_to_space_and_fixed(bp.pair_default_rows())
        bp._run_pair_job(bp.build_pair_payload(str(d), "demo", space, fixed, BASE, SHED, 40, 12, pool=512,
                                               workers=1, chunk_size=8), lambda m: None)
    finally:
        mp.undo()
    return str(d)


# ------------------------------------------------------------------------------------------------ backend
def test_context_keys_are_modes_when_unique_else_member_ids(pair_dir):
    spec = bp.load_pair(pair_dir)
    ctx = bw.PairContext.from_spec(spec)
    assert ctx.keys == ["steady", "unsteady"] and ctx.member == {"steady": "base", "unsteady": "shed"}
    assert ctx.base == "base" and ctx.base_key == "steady" and ctx.positive == "unsteady"
    assert ctx.modes == {"base": "steady", "shed": "unsteady"}
    three = bp.PairSpec(
        name="t", invariants=spec.invariants,
        members=[*spec.members, bp.Member("shed_hi", "regime", "unsteady", "members/shed_hi", level="level1")],
        classifier=spec.classifier, regimes={"stable": "base", "shed": "shed", "shed_fine": "shed_hi"})
    c3 = bw.PairContext.from_spec(three)
    assert c3.keys == ["base", "shed", "shed_hi"] and c3.positive == "shed" and c3.base_key == "base"
    bad = bp.PairSpec(name="t", invariants=spec.invariants, members=spec.members,
                      classifier={**spec.classifier, "positive_means": "nope"}, regimes=spec.regimes)
    with pytest.raises(bp.PairError, match="positive_means"):
        bw.PairContext.from_spec(bad)


def test_load_pair_inputs(pair_dir):
    i = bw.load_pair_inputs(pair_dir)
    assert set(i.datasets) == {"base", "shed"} and i.datasets["base"].n == 40 and i.datasets["shed"].n == 12
    assert i.model_cfgs["base"]["mode"] == "steady" and i.model_cfgs["shed"]["mode"] == "unsteady"
    assert i.fixed == bp.load_pair(pair_dir).invariants["fixed"] and i.spec is not None


def test_load_pair_inputs_reports_what_is_missing(tmp_path):
    d = tmp_path / "p"
    space, fixed = bs.rows_to_space_and_fixed(bp.pair_default_rows())
    bp.ensure_pair(d, "p", space, fixed, BASE, SHED, {"name": "Sobol"}, {"n": 4})
    with pytest.raises(ValueError, match="no runs yet"):
        bw.load_pair_inputs(str(d))
    _run(Onset3(space=space), d / "members" / "base", n=8)
    with pytest.raises(ValueError, match="'shed'"):
        bw.load_pair_inputs(str(d))
    other = _run(Shed3(space=bs.rows_to_space_and_fixed(bp.pair_default_rows(True))[0]), d / "members" / "shed", n=4)
    assert other.exists()
    with pytest.raises(ValueError, match="parameter space"):
        bw.load_pair_inputs(str(d))


def test_legacy_inputs_key_by_mode(tmp_path):
    space = bs.rows_to_space_and_fixed(bp.pair_default_rows())[0]
    a, b = _run(Onset3(space=space), tmp_path / "a", n=16), _run(Shed3(space=space), tmp_path / "b", n=8)
    _record(a, "steady", space, {}, stability=1)
    _record(b, "unsteady", space, {})
    ds = a.load(mmap=False)
    i = bw.legacy_inputs(ds, a.extra()["gui_study_config"]["model"], {}, str(tmp_path / "b"))
    assert i.ctx.keys == ["steady", "unsteady"] and set(i.datasets) == {"steady", "unsteady"}
    assert i.datasets["steady"].n == 16 and i.datasets["unsteady"].n == 8 and i.spec is None


# ------------------------------------------------------------------------------------------------ the tab
@pytest.fixture
def win(app, pair_dir, monkeypatch):
    monkeypatch.setattr(bw, "list_stores", lambda root="": [])
    monkeypatch.setattr(bw.bp, "list_pairs", lambda root="": [pair_dir])
    w = MainWindow()
    w.show()
    yield w
    w.workbench_tab.stop()
    w.campaign_tab.stop()
    w.close()


def _load_base(win, pair_dir):
    spec = bp.load_pair(pair_dir)
    path = str(bp.store_path(pair_dir, spec.base))
    ds, _ = bs.load_store(path)
    win.state.set_dataset(ds, store_path=path, model_config=bw.study_context(path, None)[0])
    return path


def test_pair_is_offered_for_a_member_store_and_drives_the_regime_switch(app, win, pair_dir):
    wt = win.workbench_tab
    _load_base(win, pair_dir)
    assert wt.pair_combo.count() == 2                                    # the pair, then "(none: single regime)"
    sel = wt.pair_combo.currentData()
    assert sel == {"kind": "pair", "path": pair_dir} and wt.pair_combo.itemText(0).startswith("⇄ demo")
    assert "demo/base" in wt.ds_lbl.text()
    assert wt.build()
    _spin(app, lambda: wt.job is None)
    assert wt.strip.status.text().count("READY"), wt.strip.status.text()
    assert wt.ctx.keys == ["steady", "unsteady"] and list(wt.regime_btns) == ["auto", "steady", "unsteady"]
    assert not wt.regime_box.isHidden() and set(wt.benches) == {"steady", "unsteady"}
    assert abs(wt.classifier.critical_re([0.5, 1.0e-3, 0.0]) - 55.0) < 1.0
    assert len(wt.benches["unsteady"].rows) == 12

    wt.set_point(np.array([0.3, 1.0e-3, 0.0]))                           # Re = 30
    assert wt.regime == "steady" and wt.qoi_table.item(0, 0).text() == "cd"
    wt.set_point(np.array([0.9, 1.0e-3, 0.0]))                           # Re = 90
    assert wt.regime == "unsteady" and wt.qoi_table.item(0, 0).text() == "cd_mean"
    wt.regime_btns["steady"].setChecked(True)
    assert wt.regime == "steady" and "extrapolating" in wt.regime_lbl.text()
    wt.regime_btns["auto"].setChecked(True)
    assert wt.regime == "unsteady" and "P(unsteady)" in wt.regime_lbl.text()


def test_opening_a_pair_from_the_campaign_selector_loads_its_steady_store(app, win, pair_dir):
    wt = win.workbench_tab
    wt.refresh_stores()
    k = wt.store_combo.findData({"pair": pair_dir})
    assert k >= 0 and "pair" in wt.store_combo.itemText(k)
    wt.store_combo.setCurrentIndex(k)
    wt._open_store()
    _spin(app, lambda: win.state.dataset is not None)
    assert str(win.state.store_path).endswith(os.path.join("members", "base"))
    assert wt.pair_combo.currentData() == {"kind": "pair", "path": pair_dir}
    assert wt._want_pair is None


def test_a_non_member_store_is_not_offered_the_pair(app, win, pair_dir, tmp_path):
    space = bs.rows_to_space_and_fixed(bp.pair_default_rows())[0]
    st = _run(Onset3(space=space), tmp_path / "solo", n=12)
    _record(st, "steady", space, {}, stability=1)
    ds = st.load(mmap=False)
    win.state.set_dataset(ds, store_path=str(tmp_path / "solo"), model_config=None)
    assert win.workbench_tab.pair_combo.count() == 1
    assert win.workbench_tab.pair_combo.currentData() is None


def test_an_unfinished_pair_fails_with_the_reason_instead_of_fitting(app, win, tmp_path, monkeypatch):
    d = tmp_path / "half"
    space, fixed = bs.rows_to_space_and_fixed(bp.pair_default_rows())
    bp.ensure_pair(d, "half", space, fixed, BASE, SHED, {"name": "Sobol"}, {"n": 4})
    st = _run(Onset3(space=space), d / "members" / "base", n=12)
    _record(st, "steady", space, fixed, stability=1)
    monkeypatch.setattr(bw.bp, "list_pairs", lambda root="": [str(d)])
    ds = st.load(mmap=False)
    win.state.set_dataset(ds, store_path=str(d / "members" / "base"), model_config=None)
    wt = win.workbench_tab
    assert wt.pair_combo.currentData() == {"kind": "pair", "path": str(d)}
    assert not wt.build() and wt.job is None
    assert "FAILED" in wt.strip.status.text() and "'shed'" in wt.strip.status.text()


def test_switching_between_a_pair_and_a_single_campaign_resets_the_regime_box(app, win, pair_dir):
    wt = win.workbench_tab
    _load_base(win, pair_dir)
    wt.build()
    _spin(app, lambda: wt.job is None)
    assert not wt.regime_box.isHidden() and wt.ctx is not None
    wt.pair_combo.setCurrentIndex(wt.pair_combo.count() - 1)             # "(none: single regime)"
    assert wt.ctx is None and wt.classifier is None and wt.regime_box.isHidden()
    assert wt.build()
    _spin(app, lambda: wt.job is None)
    assert wt.classifier is None and wt.ctx is None and wt.bench is not None
    assert DatasetStore(bp.store_path(pair_dir, bp.load_pair(pair_dir).base)).exists()


def test_colour_limits_are_shared_across_all_regimes():
    spec = lambda lo, hi: bw.FieldViewSpec("|vel|", "vel", True, False, "viridis", lo, hi)  # noqa: E731
    mk = lambda lo, hi, name: SimpleNamespace(views={name: spec(lo, hi)})  # noqa: E731
    benches = {"a": mk(0.0, 1.0, "|vel|"), "b": mk(0.0, 3.0, "|vel|"), "c": mk(-1.0, 2.0, "|vel|")}
    bw.share_all_colour_limits(benches, ["a", "b", "c"])
    got = {k: (b.views["|vel|"].lo, b.views["|vel|"].hi) for k, b in benches.items()}
    assert set(got.values()) == {(-1.0, 3.0)}                  # one common scale, including the first partner


def test_opening_a_pair_selects_that_pair_even_when_the_store_is_in_two(app, win, pair_dir, tmp_path, monkeypatch):
    spec = bp.load_pair(pair_dir)
    second = tmp_path / "second"
    bp.adopt_pair(second, "second", {"base": str(bp.store_path(pair_dir, spec.base)),
                                     "shed": str(bp.store_path(pair_dir, spec.member("shed")))}, "base")
    monkeypatch.setattr(bw.bp, "list_pairs", lambda root="": [pair_dir, str(second)])
    wt = win.workbench_tab
    wt.refresh_stores()
    wt.store_combo.setCurrentIndex(wt.store_combo.findData({"pair": str(second)}))
    wt._open_store()
    _spin(app, lambda: win.state.dataset is not None)
    paths = [(wt.pair_combo.itemData(i) or {}).get("path") for i in range(wt.pair_combo.count())]
    assert paths[:2] == [pair_dir, str(second)]
    assert wt.pair_combo.currentData() == {"kind": "pair", "path": str(second)}     # not simply the first one
