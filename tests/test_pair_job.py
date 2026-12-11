"""Chunk 3 backend of docs/specs/PAIR_SPEC.md: ensure_pair, the three-phase job, defaults, cost, summary.

The job body is called in-process with ``build_model`` patched to the toy onset models (fast, solver-free); one slow
test runs the real cylinder solver in a spawned child process.
"""

from __future__ import annotations

import numpy as np
import pytest
from uqkit.core import DatasetStore

from test_pair_backend import OnsetModel, ShedModel, _space
from ufe_gui import backend_pair as bp
from ufe_gui import backend_study as bs

BASE = {"kind": "toy_onset", "mode": "steady", "level": "level0", "stability": 1}
SHED = {"kind": "toy_shed", "mode": "unsteady", "level": "level0"}


@pytest.fixture
def toy(monkeypatch):
    def fake(model_cfg, space, fixed):
        cls = OnsetModel if model_cfg["kind"] == "toy_onset" else ShedModel
        offset = model_cfg.get("offset", 0.0)
        m = cls(space=space) if cls is ShedModel else cls(space=space, offset=offset)
        return m, space, {}

    monkeypatch.setattr(bs, "build_model", fake)


def _payload(tmp_path, name="demo", nb=40, nr=10, base=BASE, **kw):
    return bp.build_pair_payload(str(tmp_path / name), name, _space(), {}, base, SHED, nb, nr, pool=512,
                                 workers=1, chunk_size=8, **kw)


def test_pipeline_runs_all_three_phases(tmp_path, toy):
    events = []
    res = bp._run_pair_job(_payload(tmp_path), events.append)
    assert (res.n_base, res.n_base_ok, res.n_regime, res.n_regime_ok) == (40, 40, 10, 10)
    assert res.pool_size == 10 and res.n_eligible >= 10
    pd = tmp_path / "demo"
    spec = bp.load_pair(pd)
    assert spec.state == {"base": "done", "shed": "done"}
    assert [m.id for m in spec.members] == ["base", "shed"] and spec.base.stability == 1
    pool = bp.load_pool(pd)
    shed = DatasetStore(bp.store_path(pd, spec.member("shed")))
    np.testing.assert_allclose(shed.load_plan(), pool)
    # unsteady rows sit at / above onset: true lambda1_re = 4 (Ubar - 0.55 - 0.2 tilt)
    th = shed.load(mmap=False).theta
    assert (4.0 * (th[:, 0] - 0.55 - 0.2 * th[:, 1])).min() > -0.3
    assert DatasetStore(bp.store_path(pd, spec.base)).extra()["gui_pair"] == {"name": "demo", "member": "base"}
    assert shed.extra()["gui_pair"] == {"name": "demo", "member": "shed"}
    assert shed.extra()["gui_study_config"]["design"]["name"] == "Pool"
    assert bp.check_members(pd, spec).ok
    phases = [e["phase"] for e in events if e.get("stage") == "phase"]
    assert phases == ["base", "plan", "shed"]
    fr = [e["frac"] for e in events if "frac" in e]
    assert fr == sorted(fr) and fr[-1] == pytest.approx(1.0) and 0.0 <= fr[0] <= 1.0


def test_rerun_is_a_no_op_and_keeps_the_pool(tmp_path, toy):
    p = _payload(tmp_path)
    bp._run_pair_job(p, lambda m: None)
    pool = bp.load_pool(tmp_path / "demo").copy()
    res = bp._run_pair_job(p, lambda m: None)
    assert (res.n_base, res.n_regime) == (40, 10)
    np.testing.assert_array_equal(bp.load_pool(tmp_path / "demo"), pool)
    assert "pool reused" in res.notes[0]


def test_a_crash_between_phases_resumes_to_the_same_result(tmp_path, toy, monkeypatch):
    p = _payload(tmp_path)
    real = bs._run_study_job
    calls = []

    def flaky(payload, emit):
        calls.append(payload["pair"]["member"])
        if payload["pair"]["member"] == "shed":
            raise RuntimeError("worker died")
        return real(payload, emit)

    monkeypatch.setattr(bs, "_run_study_job", flaky)
    with pytest.raises(RuntimeError, match="worker died"):
        bp._run_pair_job(p, lambda m: None)
    pd = tmp_path / "demo"
    assert bp.load_pair(pd).state == {"base": "done", "shed": "running"}
    assert bp.load_pool(pd) is not None                       # planned before the regime phase started
    monkeypatch.setattr(bs, "_run_study_job", real)
    res = bp._run_pair_job(p, lambda m: None)
    assert (res.n_base, res.n_regime) == (40, 10)
    assert bp.load_pair(pd).state == {"base": "done", "shed": "done"}


def test_a_box_that_misses_onset_never_launches_the_regime_member(tmp_path, toy):
    p = _payload(tmp_path, base={**BASE, "offset": -10.0})
    with pytest.raises(bp.OnsetError, match="straddle"):
        bp._run_pair_job(p, lambda m: None)
    pd = tmp_path / "demo"
    assert bp.load_pair(pd).state == {"base": "done", "shed": "planned"}
    assert bp.load_pool(pd) is None
    assert not DatasetStore(pd / "members" / "shed").exists()


def test_ensure_pair_refuses_another_box_under_the_same_name(tmp_path):
    kw = dict(base_model=BASE, regime_model=SHED, base_design={"name": "Sobol"}, adaptive={"n": 5})
    bp.ensure_pair(tmp_path / "p", "p", _space(), {}, **kw)
    assert bp.ensure_pair(tmp_path / "p", "p", _space(), {}, **kw).name == "p"        # same box: returned as is
    with pytest.raises(bp.PairError, match="space_hash"):
        bp.ensure_pair(tmp_path / "p", "p", _space(0.75, 1.25), {}, **kw)
    with pytest.raises(bp.PairError, match="fixed"):
        bp.ensure_pair(tmp_path / "p", "p", _space(), {"R": 0.05}, **kw)


def test_summary_describes_progress(tmp_path, toy):
    bp._run_pair_job(_payload(tmp_path), lambda m: None)
    s = bp.pair_summary(tmp_path / "demo")
    rows = {m["id"]: m for m in s["members"]}
    assert rows["base"]["n_ok"] == 40 and rows["shed"]["n_rows"] == 10 and rows["shed"]["requested"] == 10
    assert s["onset"].ok and s["pool"] == 10 and s["checks"].ok


# ------------------------------------------------------------------------------------------------ defaults and cost
def test_default_rows_form_one_box_that_straddles_onset():
    rows = bp.pair_default_rows()
    space, fixed = bs.rows_to_space_and_fixed(rows)
    assert space.names == ("Ubar", "nu", "tilt") or list(space.names) == ["Ubar", "nu", "tilt"]
    by = {r["name"]: r for r in rows}
    assert (by["Ubar"]["p1"], by["Ubar"]["p2"]) == bs.CAMPAIGN_BOX["Ubar"]
    # the per-mode defaults really are disjoint, which is why they cannot form a pair
    from ufe.uq import DEFAULT_BOUNDS
    assert DEFAULT_BOUNDS["steady"]["Ubar"][1] < DEFAULT_BOUNDS["unsteady"]["Ubar"][0]
    re_lo = by["Ubar"]["p1"] * 2 * fixed["R"] / by["nu"]["p2"]
    re_hi = by["Ubar"]["p2"] * 2 * fixed["R"] / by["nu"]["p1"]
    # campaign/analysis/REPORT.md: Re_c in [36.2, 73.0] over the geometry box (48.7 for the DFG circle)
    assert re_lo < 36.2 and re_hi > 73.0
    geo = bp.pair_default_rows(include_geometry=True)
    assert {r["name"] for r in geo if r["include"]} >= {"Ubar", "nu", "tilt", "R", "cy", "aspect", "angle"} - {"cx"}


def test_model_configs_and_cost_estimate():
    base, regime = bp.pair_model_configs("level0", stability=1)
    assert base["mode"] == "steady" and base["stability"] == 1 and regime["mode"] == "unsteady"
    c = bp.estimate_pair_cost(base, regime, 100, 40, workers=4)
    b, r = bs.estimate_cost(base, 100, 4), bs.estimate_cost(regime, 40, 4)
    assert c["total_s"] == pytest.approx(b["total_s"] + r["total_s"])
    assert 0.0 < c["base_share"] < 1.0 and c["base_share"] == pytest.approx(b["total_s"] / c["total_s"])
    assert bp.estimate_pair_cost(base, regime, 100, 40, 4, (30.0, None))["base_s"] == pytest.approx(30.0 * 100 / 4)
    assert bs.build_design({"name": "Sobol", "seed": 0}) is not None


# ------------------------------------------------------------------------------------------------ real solver
@pytest.mark.slow
def test_real_cylinder_pair_in_a_child_process(tmp_path):
    """Tiny but real: steady+stability base, adaptive unsteady member; mesh_id agrees across the two stores."""
    rows = bp.pair_default_rows()
    for r in rows:
        if r["name"] == "Ubar":          # Re ~ 18..78: onset (~49) near the middle, so both sides of the guard fill up
            r["p2"] = r["high"] = 0.8
    space, fixed = bs.rows_to_space_and_fixed(rows)
    base, regime = bp.pair_model_configs("level0", 1, T=0.6, t_avg=0.3, cycle_phases=4, require_shedding=False)
    regime["dt"] = 2e-3
    payload = bp.build_pair_payload(str(tmp_path / "real"), "real", space, fixed, base, regime, n_base=24, n_regime=2,
                                    pool=256, workers=3, chunk_size=4)
    job = bp.PairJob(payload).start()
    events = job.wait(timeout=900)
    assert job.state == "done", job.error
    phases = [e["phase"] for e in events if e.get("stage") == "phase"]
    assert phases == ["base", "plan", "shed"]
    spec = bp.load_pair(tmp_path / "real")
    assert spec.base.mesh_id is not None and spec.base.mesh_id == spec.member("shed").mesh_id
    assert bp.check_members(tmp_path / "real", spec).ok and not bp.check_members(tmp_path / "real", spec).warnings
    assert job.result.n_regime == 2
