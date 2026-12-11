"""Chunk 2 of docs/specs/PAIR_SPEC.md: early gui_study_config, gui_pair tag, Pool design, fit_members.

Qt-free and solver-free (Ishigami / toy onset models).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest
from uqkit.core import DatasetStore
from uqkit.design import Sobol
from uqkit.exec import ConfigMismatchError, Study
from uqkit.testing import IshigamiModel

from test_pair_backend import OnsetModel, ShedModel, _run
from ufe_gui import backend_pair as bp
from ufe_gui import backend_study as bs
from ufe_gui import backend_workbench as bw


def _payload(store: Path, n=8, delay=0.0, pair=None, design=None, **kw):
    space, fixed = bs.rows_to_space_and_fixed(bs.default_param_rows("ishigami"))
    return bs.build_study_payload({"kind": "ishigami", "delay": delay}, space, fixed,
                                  design or {"name": "Sobol", "seed": 0}, n=n, seed=0, store_path=str(store),
                                  workers=1, chunk_size=kw.pop("chunk_size", 4), pair=pair, **kw)


def _events(emitted):
    return lambda m: emitted.append(m)


# ------------------------------------------------------------------------------------------------ early record
def test_study_config_record_is_written_before_any_run_finishes(tmp_path, monkeypatch):
    """A campaign that dies in its first run still leaves a store that identifies itself."""
    store = tmp_path / "interrupted"

    def boom(self, *a, **k):
        raise RuntimeError("killed mid-run")

    monkeypatch.setattr(bs.Study, "run", boom)
    with pytest.raises(RuntimeError, match="killed"):
        bs._run_study_job(_payload(store), lambda m: None)
    st = DatasetStore(store)
    assert st.exists() and st.n_rows == 0
    rec = st.extra()["gui_study_config"]
    assert rec["model"]["kind"] == "ishigami" and rec["seed"] == 0 and "design" in rec
    model_cfg, fixed = bw.study_context(str(store), None)
    assert model_cfg == rec["model"] and fixed == {}


def test_cancelled_job_keeps_its_record_and_the_resume_completes_it(tmp_path):
    store = tmp_path / "cancelled"
    job = bs.StudyJob(_payload(store, n=64, delay=0.2, chunk_size=4)).start()
    t0 = time.time()
    while time.time() - t0 < 30 and not (store / "manifest.json").is_file():
        job.poll()
        time.sleep(0.05)
    job.cancel()
    assert "gui_study_config" in DatasetStore(store).extra()
    again = bs.StudyJob(_payload(store, n=8)).start()
    again.wait(timeout=60)
    assert again.state == "done", again.error
    assert DatasetStore(store).n_rows == 8


def test_a_store_without_a_record_gets_one_on_resume(tmp_path):
    store = tmp_path / "legacy"
    bs._run_study_job(_payload(store, n=4), lambda m: None)
    m = DatasetStore(store).manifest()                     # strip the record: what a pre-chunk-2 store looks like
    del m["extra"]["gui_study_config"]
    (store / "manifest.json").write_text(json.dumps(m))
    assert "gui_study_config" not in DatasetStore(store).extra()
    bs._run_study_job(_payload(store, n=8), lambda m: None)
    assert DatasetStore(store).extra()["gui_study_config"]["model"]["kind"] == "ishigami"
    assert DatasetStore(store).n_rows == 8


def test_a_mismatched_resume_keeps_the_stored_record_and_explains_the_diff(tmp_path):
    store = tmp_path / "s"
    bs._run_study_job(_payload(store, n=4), lambda m: None)
    before = DatasetStore(store).extra()["gui_study_config"]
    bad = _payload(store, n=8)
    bad["seed"] = 99
    with pytest.raises(ConfigMismatchError, match="seed"):
        bs._run_study_job(bad, lambda m: None)
    assert DatasetStore(store).extra()["gui_study_config"] == before


def test_pair_tag_is_a_sibling_key_and_does_not_disturb_resume(tmp_path):
    store = tmp_path / "tagged"
    bs._run_study_job(_payload(store, n=4, pair={"name": "demo", "member": "shed"}), lambda m: None)
    extra = DatasetStore(store).extra()
    assert extra["gui_pair"] == {"name": "demo", "member": "shed"}
    assert "pair" not in extra["gui_study_config"]
    resume = _payload(store, n=8, pair={"name": "demo", "member": "shed"})
    assert bs.check_store_compatibility(str(store), resume) == []
    bs._run_study_job(resume, lambda m: None)
    assert DatasetStore(store).n_rows == 8
    assert "pair" not in _payload(store)                  # untagged payloads carry no pair key


# ------------------------------------------------------------------------------------------------ Pool design in jobs
def test_pool_design_runs_through_the_study_job_and_clamps_n(tmp_path):
    pool = np.random.default_rng(1).random((6, 3))
    np.save(tmp_path / "pool_U.npy", pool)
    design = {"name": "Pool", "path": str(tmp_path / "pool_U.npy")}
    assert isinstance(bs.build_design(design), bp.PoolDesign)
    res = bs._run_study_job(_payload(tmp_path / "s", n=50, design=design), lambda m: None)
    assert res.n_rows == 6                                # asked 50, the pool holds 6
    np.testing.assert_allclose(DatasetStore(tmp_path / "s").load_plan(), pool)
    other = np.random.default_rng(2).random((6, 3))
    np.save(tmp_path / "pool_V.npy", other)
    with pytest.raises(ConfigMismatchError):
        bs._run_study_job(_payload(tmp_path / "s", n=6, design={"name": "Pool", "path": str(tmp_path / "pool_V.npy")}),
                          lambda m: None)


# ------------------------------------------------------------------------------------------------ Study.open
def test_study_open_creates_the_store_and_guards_the_config(tmp_path):
    st = Study(IshigamiModel(), Sobol(seed=0), str(tmp_path / "o"), seed=0)
    assert not st.store.exists()
    st.open()
    assert st.store.exists() and st.store.n_rows == 0
    st.open()                                              # idempotent
    with pytest.raises(ConfigMismatchError):
        Study(IshigamiModel(a=3.0), Sobol(seed=0), str(tmp_path / "o"), seed=0).open()


# ------------------------------------------------------------------------------------------------ fit_members
@pytest.fixture(scope="module")
def datasets(tmp_path_factory):
    d = tmp_path_factory.mktemp("fit")
    return (_run(OnsetModel(), d / "base", n=48).load(mmap=False), _run(ShedModel(), d / "shed", n=24).load(mmap=False))


def test_fit_members_keyed_by_member_id(datasets):
    base, shed = datasets
    seen = []
    out = bw.fit_members({"base": base, "shed": shed}, {"base": "steady", "shed": "unsteady"},
                         {"base": None, "shed": None}, "base", "lambda1_re", 6, seen.append)
    assert out.classifier.outputs == ["lambda1_re"]
    assert set(out.members) == {"base", "shed"}
    assert set(out.members["base"].scalars) == {"cd"}                    # lambda1_re is a diagnostic, not a QoI
    assert set(out.members["shed"].scalars) == {"cd_mean", "cl_amp"}
    assert {m["name"].split(":")[0] for m in seen} == {"base", "shed"}
    # the steady member is trained on stable rows only
    assert out.members["base"].scalars["cd"].n_used == int(bw.regime_mask(base, "steady").sum()) < base.n


def test_fit_pair_is_the_two_member_case(datasets):
    base, shed = datasets
    pair = bw.fit_pair(base, shed, {"steady": None, "unsteady": None}, rank=6)
    gen = bw.fit_members({"steady": base, "unsteady": shed}, {"steady": "steady", "unsteady": "unsteady"},
                         {}, "steady", "lambda1_re", 6)
    assert set(pair.steady.scalars) == set(gen.members["steady"].scalars)
    np.testing.assert_allclose(pair.classifier.surrogate.predict(base.U[:5]),
                               gen.classifier.surrogate.predict(base.U[:5]))


def test_fit_members_needs_enough_usable_runs(datasets):
    base, shed = datasets
    with pytest.raises(ValueError, match="only .* usable shed runs"):
        bw.fit_members({"base": base, "shed": shed.subset(slice(0, 4))}, {"base": "steady", "shed": "unsteady"},
                       {}, "base")


def test_member_job_payload_runs_in_process(datasets):
    base, shed = datasets
    job = bw.FitWorkbenchJob.members({"base": base, "shed": shed}, {"base": "steady", "shed": "unsteady"},
                                     {"base": None, "shed": None}, "base", 6)
    out = bw._run_fit_workbench_job(job.payload, lambda m: None)
    assert isinstance(out, bw.MemberFits) and set(out.members) == {"base", "shed"}
