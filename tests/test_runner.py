import json
import os

import numpy as np

from ufe.__main__ import main
from ufe.runner import load_result, run
from ufe.status import Status


def test_short_run_writes_outputs_and_is_idempotent(dfg2d2, tmp_path):
    cfg = dfg2d2.replace(numerics={"T": 0.05})
    r = run(cfg, str(tmp_path))
    assert r.ok and r.n_steps == 100 and abs(r.t_end - 0.05) < 1e-12
    for f in ("config.json", "result.json", "history.npz", "mesh.npz", "state.npz"):
        assert os.path.exists(os.path.join(r.path, f)), f
    assert json.load(open(os.path.join(r.path, "result.json")))["config_hash"] == cfg.hash
    assert np.isfinite(r.history["cd"]).all() and len(r.history["t"]) == 100
    again = run(cfg, str(tmp_path))
    assert again.wall == r.wall and np.array_equal(again.history["cd"], r.history["cd"])   # loaded, not rerun
    assert load_result(r.path).summary.keys() == r.summary.keys()


def test_restart_is_bit_identical(dfg2d2, tmp_path):
    a = run(dfg2d2.replace(numerics={"T": 0.1}), str(tmp_path / "a"))
    full = run(dfg2d2.replace(numerics={"T": 0.2}), str(tmp_path / "full"))
    cont = run(dfg2d2.replace(numerics={"T": 0.2}), str(tmp_path / "cont"),
               restart=os.path.join(a.path, "state.npz"))
    assert a.ok and full.ok and cont.ok and cont.n_steps == 200
    sf, sc = np.load(os.path.join(full.path, "state.npz")), np.load(os.path.join(cont.path, "state.npz"))
    for k in ("U", "p", "N_cur", "N_prev", "t", "step"):
        assert np.array_equal(sf[k], sc[k]), k
    np.testing.assert_array_equal(full.history["cd"][200:], cont.history["cd"])


def test_restart_from_other_dynamics_is_refused(dfg2d2, tmp_path):
    a = run(dfg2d2.replace(numerics={"T": 0.01}), str(tmp_path / "a"))
    r = run(dfg2d2.replace(physics={"nu": 2e-3}, numerics={"T": 0.02}), None,
            restart=os.path.join(a.path, "state.npz"))
    assert r.status == Status.OTHER and "restart state does not match" in r.message


def test_failures_are_reported_not_nan(dfg2d2):
    blow = run(dfg2d2.replace(numerics={"dt": 5e-3, "T": 2.0}))
    assert blow.status == Status.CFL_BLOWUP and "t=" in blow.message and blow.t_end < 2.0
    bad = run(dfg2d2.replace(mesh={"level": "nope"}))
    assert bad.status == Status.MESH_FAIL
    unknown = run(dfg2d2.replace(case="nope"))
    assert unknown.status == Status.OTHER and "unknown case family" in unknown.message


def test_cli_preset(tmp_path, capsys):
    assert main(["preset", "dfg-2d2", "--T", "0.01", "--out", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert '"status_name": "OK"' in out
    assert main(["preset", "dfg-2d1", "--print-config"]) == 0


def test_snapshot_times_hit_nearest_steps(dfg2d2, tmp_path):
    times = (0.0201, 0.03, 0.03, 0.0499)          # duplicate and off-grid times collapse to one snapshot per step
    cfg = dfg2d2.replace(numerics={"T": 0.05}, outputs={"snapshot_times": times})
    assert cfg.outputs.snapshot_times == tuple(sorted(times))
    r = run(cfg, str(tmp_path))
    assert r.ok
    t = r.snapshots["t"]
    dt = cfg.numerics.dt
    assert len(t) == 3 and np.all(np.abs(t - np.array([0.02, 0.03, 0.05])) <= 0.5 * dt + 1e-12)
    assert r.snapshots["omega"].shape[0] == 3
    assert run(dfg2d2.replace(numerics={"T": 0.05}), str(tmp_path)).snapshots == {}      # default: none


def test_progress_callback_reports_setup_and_steps(dfg2d2):
    events = []
    r = run(dfg2d2.replace(numerics={"T": 0.05}), callback=events.append, callback_every=25)
    assert r.ok
    assert events[0]["stage"] == "setup" and events[0]["nt"] > 0
    steps = [e for e in events if e["stage"] == "step"]
    assert [e["step"] for e in steps] == [25, 50, 75, 100]
    assert steps[-1]["nsteps"] == 100 and abs(steps[-1]["t"] - 0.05) < 1e-12
    assert steps[-1]["cd"] == r.history["cd"][-1] and steps[-1]["cl"] == r.history["cl"][-1]
