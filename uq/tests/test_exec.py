import os
import signal
import subprocess
import sys
import textwrap
import time

import numpy as np
import pytest
from helpers import UniformDesign, datasets_equal

from uqkit.core import Status
from uqkit.exec import ConfigMismatchError, LocalPoolExecutor, SerialExecutor, Study
from uqkit.testing import FlakyModel, IshigamiModel, SyntheticFieldModel, worker_environment


def _square(x):
    return x * x


@pytest.fixture(scope="module")
def pool():
    with LocalPoolExecutor(workers=2) as ex:
        yield ex


def test_executors_order_and_env(pool):
    items = list(range(37))
    assert SerialExecutor().map(_square, items) == [i * i for i in items]
    assert pool.map(_square, items) == [i * i for i in items]
    assert pool.map(_square, []) == []
    envs = pool.map(lambda_free_env, range(4))
    assert all(set(e.values()) == {"1"} for e in envs)


def test_pool_restores_parent_environment():
    before = dict(os.environ)
    with LocalPoolExecutor(workers=1) as ex:
        assert ex.map(_square, [3]) == [9]
    assert dict(os.environ) == before


def lambda_free_env(_):
    return worker_environment()


def test_pool_identical_to_serial_with_failures(tmp_path, pool):
    model = FlakyModel(SyntheticFieldModel(60), p=0.25, mode="raise")
    ds_s = Study(model, UniformDesign(), tmp_path / "s", seed=4, chunk_size=7).run(
        SerialExecutor(), 30)
    ds_p = Study(model, UniformDesign(), tmp_path / "p", seed=4, chunk_size=11).run(pool, 30)
    # cost is wall-clock time: compare everything else exactly
    for ds in (ds_s, ds_p):
        ds.cost = np.zeros(len(ds))
    assert datasets_equal(ds_s, ds_p)
    assert 0 < (~ds_s.valid()).sum() < 30
    assert set(ds_s.failures()) == {"OTHER"}
    assert all("injected failure" in r["message"]
               for r, ok in zip(ds_s.row_meta, ds_s.valid(), strict=True) if not ok)
    assert np.all(ds_s.U >= 0) and np.all(ds_s.U <= 1)


def test_study_resume_after_interruption_no_dup_no_loss(tmp_path):
    model = IshigamiModel()
    ref = Study(model, UniformDesign(), tmp_path / "ref", seed=1, chunk_size=5).run(
        SerialExecutor(), 23)

    class Dying(SerialExecutor):
        calls = 0

        def map(self, fn, items):
            Dying.calls += 1
            if Dying.calls == 3:
                raise KeyboardInterrupt  # killed in the middle of the third chunk
            return super().map(fn, items)

    st = Study(model, UniformDesign(), tmp_path / "x", seed=1, chunk_size=5)
    with pytest.raises(KeyboardInterrupt):
        st.run(Dying(), 23)
    assert st.store.n_rows == 10
    ds = Study(model, UniformDesign(), tmp_path / "x", seed=1, chunk_size=5).run(
        SerialExecutor(), 23)
    for d in (ds, ref):
        d.cost = np.zeros(len(d))
    assert len(ds) == 23 and datasets_equal(ds, ref)
    assert len({tuple(r) for r in ds.theta}) == 23


def test_study_real_sigkill_and_resume(tmp_path):
    script = textwrap.dedent(f"""
        import sys; sys.path.insert(0, {os.path.dirname(__file__)!r})
        from helpers import UniformDesign
        from uqkit.exec import SerialExecutor, Study
        from uqkit.testing import IshigamiModel
        Study(IshigamiModel(delay=0.03), UniformDesign(), {str(tmp_path / 'k')!r}, seed=2,
              chunk_size=4).run(SerialExecutor(), 400)
    """)
    proc = subprocess.Popen([sys.executable, "-c", script])
    manifest = tmp_path / "k" / "manifest.json"
    t0 = time.time()
    while time.time() - t0 < 30:
        if manifest.exists() and '"seg_000002"' in manifest.read_text():
            break
        time.sleep(0.02)
    os.kill(proc.pid, signal.SIGKILL)
    proc.wait()
    st = Study(IshigamiModel(), UniformDesign(), tmp_path / "k", seed=2, chunk_size=4)
    # the model config does not include the delay, so the hash is unchanged
    killed = st.store.n_rows
    assert 8 <= killed < 400 and killed % 4 == 0
    ds = st.run(SerialExecutor(), 40)
    ref = Study(IshigamiModel(), UniformDesign(), tmp_path / "r", seed=2).run(SerialExecutor(), 40)
    assert len(ds) == 40
    np.testing.assert_array_equal(ds.theta, ref.theta)
    np.testing.assert_array_equal(ds.scalars, ref.scalars)


def test_study_grow_n_and_config_guard(tmp_path):
    m = SyntheticFieldModel(40)
    st = Study(m, UniformDesign(), tmp_path / "g", seed=3)
    a = st.run(SerialExecutor(), 12)
    b = Study(m, UniformDesign(), tmp_path / "g", seed=3).run(SerialExecutor(), 20)
    assert len(b) == 20 and np.array_equal(a.theta, b.theta[:12])
    assert len(st.run(SerialExecutor(), 5)) == 20  # nothing to do, nothing lost
    assert np.all(b.valid()) and np.all(b.cost > 0)
    assert b.row_meta[0]["config_hash"] == st.config_hash
    with pytest.raises(ConfigMismatchError):
        Study(m, UniformDesign(), tmp_path / "g", seed=4).run(SerialExecutor(), 5)
    with pytest.raises(ConfigMismatchError):
        Study(SyntheticFieldModel(40, seed=1), UniformDesign(), tmp_path / "g", seed=3).run(
            SerialExecutor(), 5)


def test_status_failures_recorded_via_study(tmp_path):
    m = FlakyModel(IshigamiModel(), p=0.3, mode="status")
    ds = Study(m, UniformDesign(), tmp_path / "f").run(SerialExecutor(), 50)
    assert set(np.unique(ds.status)) <= {int(Status.OK), int(Status.CFL_BLOWUP)}
    assert np.all(np.isnan(ds.scalars[~ds.valid()])) and np.all(np.isfinite(ds.scalars[ds.valid()]))
