import numpy as np
import pytest
import scipy.sparse as sp

from uqkit.core import FieldSpec, Result, Status, mesh_hash


def test_diag_and_sparse_weights_inner_products():
    rng = np.random.default_rng(0)
    n = 12
    w = rng.random(n) + 0.5
    M = sp.diags([w * 2, -0.3 * np.ones(n - 1), -0.3 * np.ones(n - 1)], [0, 1, -1], format="csr")
    a, b = rng.normal(size=(5, n, 2)), rng.normal(size=(5, n, 2))
    d = FieldSpec("f", n, w, "m", n_comp=2)
    s = FieldSpec("f", n, M, "m", n_comp=2)
    ref_d = np.einsum("sic,i,sic->s", a, w, b)
    np.testing.assert_allclose(d.inner(a, b), ref_d)
    ref_s = np.einsum("sic,ij,sjc->s", a, M.toarray(), b)
    np.testing.assert_allclose(s.inner(a, b), ref_s)
    np.testing.assert_allclose(s.inner(a[0], b[0]), ref_s[0])
    assert s.sample_shape == (n, 2) and not s.is_diagonal


def test_time_resolved_spec():
    spec = FieldSpec("f", 4, np.ones(4), "m", t=np.linspace(0, 1, 6))
    assert spec.sample_shape == (6, 4, 1) and spec.nt == 6
    a = np.ones((3, 6, 4, 1))
    np.testing.assert_allclose(spec.inner(a, a), 24.0)


def test_weights_validation():
    with pytest.raises(ValueError):
        FieldSpec("f", 3, np.array([1.0, 0.0, 1.0]), "m")
    with pytest.raises(ValueError):
        FieldSpec("f", 3, np.ones(4), "m")
    with pytest.raises(ValueError):
        FieldSpec("f", 3, sp.csr_matrix(np.array([[1, 2, 0], [0, 1, 0], [0, 0, 1.0]])), "m")
    with pytest.raises(ValueError):
        FieldSpec("f", 2, np.ones(2), "m", coords=np.zeros((3, 2)))


def test_mesh_hash_sensitivity():
    a = np.arange(6.0).reshape(3, 2)
    assert mesh_hash(a) == mesh_hash(a.copy())
    assert mesh_hash(a) != mesh_hash(a + 1e-9)
    assert mesh_hash(sp.eye(3, format="csr")) == mesh_hash(sp.eye(3, format="csc"))


def test_result_failed():
    r = Result.failed(Status.CFL_BLOWUP, "boom")
    assert not r.ok and r.meta["message"] == "boom" and np.isnan(r.cost)
    assert Result(scalars={"a": 1.0}).ok
