import json

import numpy as np
import pytest
import scipy.sparse as sp
from helpers import datasets_equal

from uqkit.core import (
    Dataset,
    DatasetStore,
    FieldSpec,
    MeshMismatchError,
    Param,
    ParamSpace,
    Result,
    SchemaMismatchError,
    Status,
    Uniform,
)
from uqkit.exec import evaluate_safely
from uqkit.testing import FlakyModel, IshigamiModel, SyntheticFieldModel


def make(model, n, seed=0, **kw):
    rng = np.random.default_rng(seed)
    ds = Dataset(model.space, model.scalar_names, model.field_specs)
    th = model.space.sample(n, rng)
    ds.append(th, [evaluate_safely(model, t) for t in th], **kw)
    return ds


def test_save_load_roundtrip_exact(tmp_path):
    for model in (IshigamiModel(), SyntheticFieldModel(40, n_comp=2),
                  SyntheticFieldModel(30, nt=5)):
        ds = make(model, 25)
        p = tmp_path / type(model).__name__ / str(getattr(model, "nt", 0))
        ds.save(p)
        back = Dataset.load(p, mmap=False)
        assert datasets_equal(ds, back)
        assert back.space.config_hash() == ds.space.config_hash()
        for k, s in ds.field_specs.items():
            b = back.field_specs[k]
            assert (b.mesh_id, b.n_nodes, b.n_comp, b.nt) == (s.mesh_id, s.n_nodes, s.n_comp, s.nt)
            np.testing.assert_array_equal(b.weights, s.weights)
            np.testing.assert_array_equal(b.coords, s.coords)
        with pytest.raises(FileExistsError):
            ds.save(p)
        ds.save(p, overwrite=True)


def test_sparse_weights_roundtrip_and_mmap(tmp_path):
    n = 8
    M = sp.diags([np.full(n, 2.0), np.full(n - 1, 0.5), np.full(n - 1, 0.5)], [0, 1, -1],
                 format="csr")
    spec = FieldSpec("f", n, M, "mid", coords=np.arange(n * 2.0).reshape(n, 2))
    space = ParamSpace((Param("x", Uniform(0, 1)),))
    ds = Dataset(space, ["s"], {"f": spec})
    th = np.linspace(0, 1, 6)[:, None]
    ds.append(th, [Result({"s": float(t[0])}, {"f": np.full((n, 1), t[0])}) for t in th])
    ds.save(tmp_path / "d")
    back = Dataset.load(tmp_path / "d")  # mmap by default
    assert isinstance(back.fields["f"], np.memmap) and isinstance(back.theta, np.memmap)
    assert abs(back.field_specs["f"].weights - M).max() == 0
    assert datasets_equal(ds, back)
    sub = back.subset(np.array([0, 3]))  # views of mmap can be sliced / copied
    assert len(sub) == 2 and not isinstance(sub.fields["f"], np.memmap)


def test_mesh_id_mismatch_refused(tmp_path):
    a, b = SyntheticFieldModel(40, seed=0), SyntheticFieldModel(40, seed=1)
    assert a.field_specs["u"].mesh_id != b.field_specs["u"].mesh_id
    da, db = make(a, 5), make(b, 5)
    with pytest.raises(MeshMismatchError):
        Dataset.concat([da, db])
    store = DatasetStore(tmp_path / "s")
    da.save(tmp_path / "s")
    with pytest.raises(MeshMismatchError):
        store.append(db)
    # different scalars / spaces are schema errors
    with pytest.raises(SchemaMismatchError):
        Dataset.concat([make(IshigamiModel(), 3), da])
    assert len(Dataset.concat([da, make(a, 4, seed=9)])) == 9


def test_failures_are_data_never_silent_nan():
    base = SyntheticFieldModel(30)
    th = base.space.sample(4, np.random.default_rng(0))
    ok = base.evaluate(th[0])
    bad_nan = base.evaluate(th[1])
    bad_nan.fields["u"] = bad_nan.fields["u"] * np.nan
    missing = Result(scalars={"mass": 1.0}, fields={})
    blow = Result.failed(Status.CFL_BLOWUP, "cfl")
    ds = Dataset(base.space, base.scalar_names, base.field_specs)
    ds.append(th, [ok, bad_nan, missing, blow])
    assert ds.status.tolist() == [0, 9, 9, 1]
    assert ds.valid().tolist() == [True, False, False, False]
    assert "non-finite" in ds.row_meta[1]["message"]
    assert "missing" in ds.row_meta[2]["message"]
    assert ds.row_meta[3]["message"] == "cfl"
    assert ds.failures() == {"CFL_BLOWUP": 1, "OTHER": 2}
    assert np.all(np.isfinite(ds.fields["u"][0])) and np.all(np.isnan(ds.fields["u"][3]))
    # only valid rows have finite data
    assert np.all(np.isfinite(ds.scalars[ds.valid()]))
    with pytest.raises(ValueError):  # wrong shape is a programming error, not a data failure
        ds.append(th[:1], [Result({"mass": 1, "peak": 1}, {"u": np.zeros((3, 1))})])


def test_flaky_model_modes_recorded():
    for mode in ("status", "nan", "raise"):
        m = FlakyModel(IshigamiModel(), p=0.4, mode=mode)
        ds = make(m, 200)
        nfail = int((~ds.valid()).sum())
        assert 50 < nfail < 110
        expected = {"status": "CFL_BLOWUP", "nan": "OTHER", "raise": "OTHER"}[mode]
        assert set(ds.failures()) == {expected}
        assert all(r["message"] for r, ok in zip(ds.row_meta, ds.valid(), strict=True) if not ok)


def test_subset_split_and_stratify():
    ds = make(IshigamiModel(), 100)
    sub = ds.subset(ds.theta[:, 0] > 0)
    assert np.all(sub.theta[:, 0] > 0) and len(sub.row_meta) == len(sub)
    tr, te = ds.split(0.7, np.random.default_rng(0))
    assert (len(tr), len(te)) == (70, 30)
    both = np.concatenate([tr.theta[:, 0], te.theta[:, 0]])
    assert sorted(both) == sorted(ds.theta[:, 0])  # partition, no duplicates
    lab = np.arange(100) % 4 == 0
    tr, te = ds.split(0.8, np.random.default_rng(1), stratify=lab)
    assert len(tr) + len(te) == 100
    assert int(np.sum(lab)) == 25 and sum(1 for x in tr.theta[:, 0] if x in ds.theta[lab, 0]) == 20
    tr2, _ = ds.split(0.7, np.random.default_rng(0))
    np.testing.assert_array_equal(tr.U.shape[1], tr2.U.shape[1])
    assert datasets_equal(ds.split(0.7, np.random.default_rng(5))[0],
                          ds.split(0.7, np.random.default_rng(5))[0])


def test_segments_atomic_append_and_compact(tmp_path):
    m = IshigamiModel()
    store = DatasetStore(tmp_path / "s")
    store.create(make(m, 0))
    parts = [make(m, 4, seed=i) for i in range(3)]
    for p in parts:
        store.append(p)
    # an orphan segment (crash after rename, before manifest update) is ignored then replaced
    (tmp_path / "s" / "seg_000003").mkdir()
    assert store.n_rows == 12 and len(store.load()) == 12
    extra = make(m, 2, seed=7)
    store.append(extra)
    full = Dataset.concat([*parts, extra])
    assert datasets_equal(store.load(), full)
    store.compact()
    assert len(store.manifest()["segments"]) == 1
    loaded = store.load()
    assert isinstance(loaded.theta, np.memmap) and datasets_equal(loaded, full)
    store.append(make(m, 1, seed=11))  # appending after compaction must not clobber data
    assert len(store.load()) == 15 and datasets_equal(store.load().subset(slice(0, 14)), full)
    json.loads((tmp_path / "s" / "manifest.json").read_text())
