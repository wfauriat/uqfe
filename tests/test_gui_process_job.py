"""Tests for ProcessJob (including orphan-free cancel), AppState, and shared widgets (P2.0)."""

from __future__ import annotations

import multiprocessing as mp
import os
import time

import numpy as np
import pytest

from ufe_gui import backend as be


# ---------------------------------------------------------------------------------------------------------------------
# Top-level job targets (spawned children import them by dotted path)
# ---------------------------------------------------------------------------------------------------------------------
def _echo_job(payload: dict, emit) -> dict:
    for i in range(payload["steps"]):
        emit({"step": i + 1, "total": payload["steps"]})
        time.sleep(0.01)
    return {"sum": sum(payload["values"]), "omp": os.environ.get("OMP_NUM_THREADS")}


def _failing_job(payload: dict, emit) -> None:
    emit({"stage": "start"})
    raise RuntimeError(f"boom: {payload['msg']}")


def _crashing_job(payload: dict, emit) -> None:
    emit({"stage": "about_to_crash"})
    os._exit(42)


def _sleep_worker(sec: float) -> int:
    time.sleep(sec)
    return os.getpid()


def _pool_spawning_job(payload: dict, emit) -> int:
    """Spawn a multiprocessing Pool of workers, report their PIDs, then sleep until cancelled."""
    ctx = mp.get_context("spawn")
    pool = ctx.Pool(payload["workers"])
    try:
        pids = pool.map(_sleep_worker, [0.01] * payload["workers"])
        emit({"stage": "setup", "child_pid": os.getpid(), "worker_pids": sorted(set(pids))})
        pool.map(_sleep_worker, [30.0] * payload["workers"])
        return len(pids)
    finally:
        pool.terminate()
        pool.join()


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # Check for zombie on Linux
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


# ---------------------------------------------------------------------------------------------------------------------
# ProcessJob tests (Qt-free)
# ---------------------------------------------------------------------------------------------------------------------
def test_process_job_success_and_progress():
    job = be.ProcessJob(f"{__name__}._echo_job", {"steps": 4, "values": [1, 2, 3, 4]}).start()
    events = job.wait(timeout=30)
    assert job.state == "done", job.error
    assert job.result == {"sum": 10, "omp": "1"}
    assert [e["step"] for e in events] == [1, 2, 3, 4]
    assert job.elapsed > 0.0


def test_process_job_error_keeps_traceback():
    job = be.ProcessJob(f"{__name__}._failing_job", {"msg": "bad input"}).start()
    events = job.wait(timeout=30)
    assert job.state == "error"
    assert job.result is None
    assert "RuntimeError: boom: bad input" in job.error
    assert "Traceback" in job.error
    assert events and events[0]["stage"] == "start"


def test_process_job_crash_reported():
    job = be.ProcessJob(f"{__name__}._crashing_job", {}).start()
    job.wait(timeout=30)
    assert job.state == "crashed"
    assert "42" in job.error


def test_process_job_cancel_no_orphans():
    job = be.ProcessJob(f"{__name__}._pool_spawning_job", {"workers": 2}).start()
    setup_ev = None
    t0 = time.time()
    while setup_ev is None and time.time() - t0 < 30:
        for ev in job.poll():
            if ev.get("stage") == "setup":
                setup_ev = ev
        time.sleep(0.05)
    assert setup_ev is not None, f"never received setup event (state={job.state}, err={job.error})"
    pids = [setup_ev["child_pid"], *setup_ev["worker_pids"]]
    assert len(pids) >= 2
    assert all(_pid_alive(p) for p in pids)

    job.cancel()
    assert job.state == "cancelled"
    assert job.result is None

    # All child and worker PIDs must be gone within 5 s
    t1 = time.time()
    while any(_pid_alive(p) for p in pids) and time.time() - t1 < 5.0:
        time.sleep(0.05)
    survivors = [p for p in pids if _pid_alive(p)]
    assert not survivors, f"orphan processes survived cancel: {survivors}"


# ---------------------------------------------------------------------------------------------------------------------
# AppState & widgets tests (offscreen Qt)
# ---------------------------------------------------------------------------------------------------------------------
def _require_qt():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    try:
        from PySide6.QtWidgets import QApplication
    except ImportError as e:
        if os.environ.get("UFE_REQUIRE_GUI"):
            raise
        pytest.skip(f"GUI tests need PySide6: {e}")
    return QApplication.instance() or QApplication([])


def test_app_state_and_widgets_offscreen():
    app = _require_qt()
    from ufe_gui.state import AppState
    from ufe_gui.theme import apply_theme
    from ufe_gui.widgets import CornerPlot, ParamTable, ProgressStrip, ResultTable, SliderPanel

    apply_theme(app, "light")
    st = AppState()
    seen: list[str] = []
    st.space_changed.connect(lambda _: seen.append("space"))
    st.dataset_changed.connect(lambda _: seen.append("dataset"))
    st.surrogates_changed.connect(lambda _: seen.append("surr"))
    st.result_ready.connect(lambda k, _: seen.append(f"res:{k}"))

    st.set_space({"d": 3})
    st.set_dataset(None, store_path="/tmp/x")
    st.set_surrogate("gp", {"q2": 0.99})
    st.set_result("sobol", {"S1": [0.5]})
    assert seen == ["space", "dataset", "surr", "res:sobol"]

    strip = ProgressStrip()
    strip.set_running(True)
    strip.set_fraction(0.42)
    strip.set_status("RUNNING", "warn", "42%")
    assert strip.progress.value() == 420 and strip.stop_btn.isEnabled()

    tbl = ResultTable(["Output", "Q2"])
    tbl.set_rows([("cd", "0.99")], colors={(0, 1): "ok"})
    assert tbl.rowCount() == 1 and tbl.item(0, 1).text() == "0.99"

    pt = ParamTable()
    pt.set_specs([
        {"name": "Ubar", "include": True, "dist": "Uniform", "p1": 0.1, "p2": 0.3, "nominal": 0.2},
        {"name": "nu", "include": False, "dist": "Normal", "p1": 1e-3, "p2": 1e-4, "nominal": 1e-3},
    ])
    specs = pt.specs()
    assert len(specs) == 2 and specs[0]["include"] is True and specs[1]["include"] is False

    sp = SliderPanel()
    sp.set_params([("Ubar", 0.1, 0.3, 0.2, "m/s"), ("nu", 5e-4, 2e-3, 1e-3, "")])
    assert sp.values()["Ubar"] == pytest.approx(0.2)
    assert sp.vector().shape == (2,)

    cp = CornerPlot()
    cp.plot_samples(np.random.default_rng(0).normal(size=(40, 2)), ["a", "b"], truth=np.array([0.0, 0.0]))
    assert len(cp.figure.axes) == 4
