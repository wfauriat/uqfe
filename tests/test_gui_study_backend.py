"""Qt-free tests for backend_study.py (P2.1) and §8 changes (CylinderModel.run_config, Study.run progress)."""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pytest
from uqkit.core import Status
from uqkit.design import Sobol
from uqkit.exec import SerialExecutor, Study
from uqkit.testing import FlakyModel, IshigamiModel

from ufe.runner import run as run_solver
from ufe.uq import CylinderModel
from ufe_gui import backend_study as bs


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    stat_path = f"/proc/{pid}/stat"
    if os.path.exists(stat_path):
        try:
            with open(stat_path) as f:
                fields = f.read().rsplit(")", 1)[1].split()
            if fields and fields[0] == "Z":
                return False
        except OSError:
            return False
    return True


def _child_pids(ppid: int) -> list[int]:
    """Return PIDs on Linux whose PPID is ``ppid``."""
    out: list[int] = []
    if not os.path.isdir("/proc"):
        return out
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        pid = int(entry)
        try:
            with open(f"/proc/{pid}/stat") as f:
                fields = f.read().rsplit(")", 1)[1].split()
            if len(fields) >= 2 and int(fields[1]) == ppid and fields[0] != "Z":
                out.append(pid)
        except OSError:
            continue
    return out


# ---------------------------------------------------------------------------------------------------------------------
# §8 tests: Study.run progress callback and CylinderModel.run_config
# ---------------------------------------------------------------------------------------------------------------------
def test_study_run_progress_callback(tmp_path):
    seen: list[tuple[int, int]] = []
    study = Study(IshigamiModel(), Sobol(seed=0), tmp_path / "prog", seed=0, chunk_size=16)
    ds = study.run(SerialExecutor(), n=48, progress=lambda done, total: seen.append((done, total)))
    assert ds.n == 48
    assert seen == [(16, 48), (32, 48), (48, 48)]


def test_cylinder_model_run_config_reproduces_evaluate():
    model = CylinderModel(mode="steady", level="level0", fields=())
    theta = np.array([0.2, 1.0e-3, 0.05])
    res_m = model.evaluate(theta)
    assert res_m.ok
    cfg = model.run_config(theta)
    res_s = run_solver(cfg)
    assert res_s.ok
    for k in model.scalar_names:
        assert res_s.summary[k] == pytest.approx(res_m.scalars[k], rel=1e-12, abs=1e-12)


# ---------------------------------------------------------------------------------------------------------------------
# Acceptance tests (§4.3 rows 1-3, 7-8)
# ---------------------------------------------------------------------------------------------------------------------
def test_study_job_ishigami(tmp_path):
    store_dir = str(tmp_path / "ishi")
    rows = bs.default_param_rows("ishigami")
    space, fixed = bs.rows_to_space_and_fixed(rows)
    payload = bs.build_study_payload(
        {"kind": "ishigami"}, space, fixed, {"name": "Sobol", "seed": 0}, n=512, seed=0,
        store_path=store_dir, workers=2, chunk_size=64,
    )
    job = bs.StudyJob(payload).start()
    events = job.wait(timeout=60)
    assert job.state == "done", job.error
    res = job.result
    assert res.n_rows == 512 and res.n_ok == 512 and res.failures == {}
    assert res.n_existing == 0 and res.n_computed == 512

    prog = [e["done"] for e in events if e.get("stage") == "progress"]
    assert prog and prog[-1] == 512
    assert all(a <= b for a, b in zip(prog, prog[1:], strict=False))

    # Resumable: re-run with n=600 adds exactly 88 rows
    payload2 = dict(payload, n=600)
    job2 = bs.StudyJob(payload2).start()
    job2.wait(timeout=60)
    assert job2.state == "done", job2.error
    assert job2.result.n_existing == 512 and job2.result.n_computed == 88
    ds, _ = bs.load_store(store_dir)
    assert ds.n == 600 and int(ds.valid().sum()) == 600

    # Config mismatch detected with differing keys
    bad_payload = dict(payload, seed=99)
    diffs = bs.check_store_compatibility(store_dir, bad_payload)
    assert any("seed" in d for d in diffs)


def test_study_job_reports_progress_per_run_within_a_chunk(tmp_path):
    """A campaign that fits in one chunk (auto chunk = 8 >= n) must still report progress run by run."""
    rows = bs.default_param_rows("ishigami")
    space, fixed = bs.rows_to_space_and_fixed(rows)
    payload = bs.build_study_payload(
        {"kind": "ishigami", "delay": 0.25}, space, fixed, {"name": "Sobol", "seed": 0},
        n=8, seed=0, store_path=str(tmp_path / "per_run"), workers=2, chunk_size=None,
    )
    job = bs.StudyJob(payload).start()
    events = job.wait(timeout=120)
    assert job.state == "done", job.error
    done = [e["done"] for e in events if e.get("stage") == "progress"]
    assert done[-1] == 8 and all(a <= b for a, b in zip(done, done[1:], strict=False))
    assert len({d for d in done if d < 8}) >= 2, f"no intermediate progress: {done}"


def test_study_cancel_no_orphans(tmp_path):
    store_dir = str(tmp_path / "ishi_cancel")
    rows = bs.default_param_rows("ishigami")
    space, fixed = bs.rows_to_space_and_fixed(rows)
    payload = bs.build_study_payload(
        {"kind": "ishigami", "delay": 0.2}, space, fixed, {"name": "Sobol", "seed": 0},
        n=64, seed=0, store_path=store_dir, workers=2, chunk_size=4,
    )
    job = bs.StudyJob(payload).start()
    child_pid = None
    t0 = time.time()
    while time.time() - t0 < 30:
        for ev in job.poll():
            if ev.get("stage") == "setup":
                child_pid = ev["child_pid"]
            elif ev.get("stage") == "progress" and ev["done"] >= 4:
                break
        else:
            if child_pid is not None and time.time() - t0 > 1.5:
                break
            time.sleep(0.05)
            continue
        break
    assert child_pid is not None, f"job never started (state={job.state}, err={job.error})"
    worker_pids = _child_pids(child_pid)

    job.cancel()
    assert job.state == "cancelled"

    tracked = [child_pid, *worker_pids]
    t1 = time.time()
    while any(_pid_alive(p) for p in tracked) and time.time() - t1 < 5.0:
        time.sleep(0.05)
    assert not [p for p in tracked if _pid_alive(p)]

    # Store is readable if any chunk finished, and has <= n rows
    if (Path(store_dir) / "manifest.json").exists():
        ds, _ = bs.load_store(store_dir)
        assert ds.n <= 64


def test_failures_are_counted(tmp_path):
    store_dir = str(tmp_path / "flaky")
    rows = bs.default_param_rows("ishigami")
    space, fixed = bs.rows_to_space_and_fixed(rows)
    payload = bs.build_study_payload(
        {"kind": "ishigami", "flaky_p": 0.2, "flaky_mode": "status", "flaky_seed": 0},
        space, fixed, {"name": "Sobol", "seed": 0},
        n=128, seed=0, store_path=store_dir, workers=2, chunk_size=32,
    )
    job = bs.StudyJob(payload).start()
    job.wait(timeout=60)
    assert job.state == "done", job.error
    ds, _ = bs.load_store(store_dir)
    flaky = FlakyModel(IshigamiModel(), p=0.2, mode="status", seed=0)
    expected_fails = sum(1 for th in ds.theta if flaky.fails(th))
    assert expected_fails > 0
    assert ds.failures() == {Status.CFL_BLOWUP.name: expected_fails}
    assert int(ds.valid().sum()) == ds.n - expected_fails


@pytest.mark.slow
def test_cylinder_campaign_smoke(tmp_path):
    store_dir = str(tmp_path / "cyl_smoke")
    rows = bs.default_param_rows("cylinder", mode="steady", include_geometry=False)
    space, fixed = bs.rows_to_space_and_fixed(rows)
    mcfg = {"kind": "cylinder", "mode": "steady", "level": "level0", "stability": 0, "fields": []}
    payload = bs.build_study_payload(
        mcfg, space, fixed, {"name": "Sobol", "seed": 0},
        n=8, seed=0, store_path=store_dir, workers=2, chunk_size=4,
    )
    job = bs.StudyJob(payload).start()
    job.wait(timeout=180)
    assert job.state == "done", job.error
    ds, _ = bs.load_store(store_dir)
    assert ds.n == 8 and int(ds.valid().sum()) == 8

    # Check cd around Re ~ 20 points
    cd_idx = ds.scalar_names.index("cd")
    u_idx, nu_idx = ds.space.index("Ubar"), ds.space.index("nu")
    re_vals = ds.theta[:, u_idx] * 0.1 / ds.theta[:, nu_idx]
    near_20 = np.where((re_vals >= 15.0) & (re_vals <= 25.0))[0]
    if len(near_20):
        for i in near_20:
            assert 4.5 <= ds.scalars[i, cd_idx] <= 7.0

    # "Open row as single run" reproduces the row's cd to 1e-10
    cfg = bs.row_to_run_config(ds, 0, model_cfg=mcfg, fixed=fixed)
    res = run_solver(cfg)
    assert res.ok
    assert res.summary["cd"] == pytest.approx(ds.scalars[0, cd_idx], rel=1e-10, abs=1e-10)


def test_campaign_import():
    csv_path = Path(__file__).resolve().parents[1] / "campaign" / "design_stability.csv"
    ds = bs.import_campaign_csv(str(csv_path))
    assert ds.n == 128
    assert ds.space.d == 7
    assert ds.space.names == list(bs.CAMPAIGN_NAMES)
    assert "lambda1_re" in ds.scalar_names
    assert "stable" in ds.scalar_names
    st_idx = ds.scalar_names.index("stable")
    n_unstable = int(np.sum(ds.scalars[:, st_idx] == 0.0))
    assert n_unstable == 82


# ---------------------------------------------------------------------------------------------------------------------
# Design preview, corner validation, cost estimate, pilot run, CSV export
# ---------------------------------------------------------------------------------------------------------------------
def test_design_preview_corners_cost_pilot_and_csv(tmp_path):
    rows = bs.default_param_rows("cylinder", mode="steady", include_geometry=True)
    space, fixed = bs.rows_to_space_and_fixed(rows)
    assert space.d == 7
    val = bs.validate_geometry_corners({"kind": "cylinder", "level": "level0"}, rows)
    assert val["n_checked"] == 16 and val["n_failed"] == 0
    assert val["re_min"] < val["re_max"]

    for dname in bs.DESIGN_NAMES:
        pv = bs.preview_design(space, {"name": dname, "seed": 0, "levels": 4, "r": 2}, n=16, seed=0)
        assert pv["U"].shape[1] == space.d and pv["theta"].shape == pv["U"].shape
        assert isinstance(pv["metrics"], dict)

    cost = bs.estimate_cost({"kind": "cylinder", "mode": "steady", "level": "level0", "stability": 3}, n=32, workers=4)
    assert cost["per_run_s"] == pytest.approx(13.0) and cost["memory_mb"] == 600

    # Pilot run on Ishigami
    i_rows = bs.default_param_rows("ishigami")
    i_space, i_fixed = bs.rows_to_space_and_fixed(i_rows)
    pjob = bs.PilotJob({"kind": "ishigami"}, i_space, i_fixed).start()
    pjob.wait(timeout=30)
    assert pjob.state == "done", pjob.error
    assert pjob.result["status"] == "OK" and "y" in pjob.result["scalars"]

    # CSV export
    csv_path = Path(__file__).resolve().parents[1] / "campaign" / "design_stability.csv"
    ds = bs.import_campaign_csv(str(csv_path))
    out_csv = bs.export_dataset_csv(ds, str(tmp_path / "export.csv"))
    lines = Path(out_csv).read_text().splitlines()
    assert len(lines) == 129 and "lambda1_re" in lines[0]
