"""ufe_gui.backend (Qt-free): configurations, mesh preview, runs in a child process, run bundles."""

import numpy as np
import pytest

from ufe.status import Status
from ufe_gui import backend as be


def test_presets_and_derived_quantities():
    c2, c1 = be.preset("dfg-2d2"), be.preset("dfg-2d1")
    d = be.derived_quantities(c2)
    assert d["Re"] == pytest.approx(100.0) and d["D"] == pytest.approx(0.1) and d["nsteps"] == 16000
    assert "shedding" in d["regime"]
    assert be.derived_quantities(c1)["Re"] == pytest.approx(20.0)
    assert "steady" in be.derived_quantities(c1)["regime"]
    ell = c2.replace(mesh={"geometry": {"aspect": 1.3}})
    assert "geometry" in be.derived_quantities(ell)["regime"]
    assert be.suggest_dt("level1", 1.0) == pytest.approx(3.5e-4)
    assert be.suggest_dt("level0", 2.0) == pytest.approx(2.5e-4)
    info = be.param_info()
    assert info["R"].group == "geometry" and info["R"].default == pytest.approx(0.05)
    assert info["nu"].bounds[0] < 1e-3 < info["nu"].bounds[1]


def test_mesh_preview_ok_and_failure_is_data():
    ok = be.mesh_preview(be.preset("dfg-2d2"))
    assert ok.ok and ok.points.shape[1] == 2 and ok.quality["nt"] == len(ok.cells)
    bad = be.mesh_preview(be.preset("dfg-2d2").replace(mesh={"geometry": {"cy": 0.33, "R": 0.08}}))
    assert bad.status == Status.MESH_FAIL.name and "wall" in bad.message and bad.points is None


def test_steady_job_bundle_roundtrip(tmp_path):
    job = be.RunJob(be.preset("dfg-2d1")).start()
    events = job.wait(timeout=180)
    assert job.state == "done", job.error
    assert events and events[0]["stage"] == "setup"
    b = job.bundle
    assert b.ok and b.steady and abs(b.summary["cd"] - 5.578) < 2e-3
    views = b.field_views()
    assert {"|u|", "pressure", "vorticity"} <= set(views)
    assert views["|u|"].values.shape == (len(b.points),) and views["|u|"].vector is not None
    path = b.save(str(tmp_path / "steady"))
    assert path.endswith(".npz")
    b2 = be.RunBundle.load(path)
    assert b2.config.hash == b.config.hash and b2.summary["cd"] == b.summary["cd"]
    assert np.array_equal(b2.fields["vel"], b.fields["vel"]) and np.array_equal(b2.cells, b.cells)
    assert dict(b2.summary_rows())["status"] == "OK"


def test_unsteady_job_progress_and_cancel():
    job = be.RunJob(be.preset("dfg-2d2")).start()
    steps = []
    import time

    t0 = time.time()
    while not steps and time.time() - t0 < 120:
        steps = [e for e in job.poll() if e["stage"] == "step"]
        time.sleep(0.05)
    assert steps and steps[0]["nsteps"] == 16000 and 0.0 < steps[0]["t"] < 8.0
    job.cancel()
    assert job.state == "cancelled" and job.bundle is None


def test_failed_run_is_reported_with_status():
    job = be.RunJob(be.preset("dfg-2d2").replace(numerics={"dt": 5e-3, "T": 2.0}, outputs={"t_avg": None})).start()
    job.wait(timeout=180)
    assert job.state == "done" and job.bundle.status == Status.CFL_BLOWUP.name and "t=" in job.bundle.message


def test_unsteady_bundle_views(tmp_path):
    from ufe.runner import run

    cfg = be.preset("dfg-2d2").replace(numerics={"T": 0.2}, outputs={"t_avg": 0.1, "snapshot_every": 50})
    b = be.RunBundle.from_result(run(cfg))
    views = b.field_views()
    assert "mean |u|" in views and "vorticity, snapshots" in views
    snap = views["vorticity, snapshots"]
    assert snap.animated and snap.values.shape == (8, len(b.points)) and len(snap.frame_labels) == 8
    b2 = be.RunBundle.load(b.save(str(tmp_path / "u.npz")))
    assert set(b2.field_views()) == set(views)
    with pytest.raises(ValueError):
        np.savez(tmp_path / "other.npz", meta=np.array('{"format": "x"}'))
        be.RunBundle.load(str(tmp_path / "other.npz"))
