import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse as sp

from uqkit.core import Dataset, FieldInputSpec, FieldSpec, Normal, ParamSpace, mesh_hash
from uqkit.reduce import (
    Exponential,
    FieldPCA,
    KLExpansion,
    Matern32,
    SpaceTimePOD,
    SquaredExponential,
    field_error,
    kl_input_field,
    kl_params,
)
from uqkit.testing import SyntheticFieldModel
from uqkit.testing.fields_u2 import (
    decaying_spectrum_fields,
    p1_mass_matrix,
    two_zone_fields,
)


def _model_data(n=40, n_nodes=120, n_comp=1, nt=None, seed=0):
    m = SyntheticFieldModel(n_nodes, seed=1, n_comp=n_comp, nt=nt)
    th = m.space.sample(n, np.random.default_rng(seed))
    X = np.stack([m.evaluate(t).fields["u"] for t in th])
    return m, th, X


def _oracle(X, spec, center=True):
    """numpy SVD in W^{1/2}-transformed coordinates (diagonal W)."""
    n = X.shape[0]
    Xf = X.reshape(n, -1)
    Xc = Xf - Xf.mean(0) if center else Xf
    sw = np.sqrt(np.broadcast_to(spec.weights[:, None], spec.sample_shape[-2:]))
    sw = np.broadcast_to(sw, spec.sample_shape).ravel()
    return np.linalg.svd(Xc * sw, full_matrices=False), sw


def test_eckart_young_and_svd_oracle_nonuniform_weights():
    m, _, X = _model_data()
    spec = m.field_specs["u"]
    assert spec.weights.max() / spec.weights.min() > 5
    (U, S, Vt), sw = _oracle(X, spec)
    for method in ("snapshot", "randomized"):
        p = FieldPCA(method=method, n_iter=4, oversample=20).fit(X, spec)
        k = 8
        np.testing.assert_allclose(p.singular_values[:k], S[:k], rtol=1e-6 if method == "snapshot"
                                   else 1e-5)
        # subspace agreement (up to sign) with the oracle modes W^{-1/2} v_k
        V = (Vt[:k] / sw)
        Phi = p.modes.reshape(p.rank, -1)[:k]
        P = Phi @ (V * sw**2).T                      # W-inner products
        np.testing.assert_allclose(np.abs(np.diag(P)), 1.0, atol=1e-6)
    p = FieldPCA(method="snapshot")
    for r in (1, 3, 7):
        p.fit(X, spec, rank=r)
        rep = p.reconstruction_error(X)
        err = np.sqrt(np.sum(spec.inner(X - p.reconstruct(X), X - p.reconstruct(X))))
        assert err == pytest.approx(np.sqrt(np.sum(S[r:] ** 2)), abs=1e-10)
        assert rep.tail_bound == pytest.approx(np.sqrt(np.sum(S[r:] ** 2)), abs=1e-10)
        assert rep.per_sample.shape == (X.shape[0],) and rep.rank == r


def test_matches_sklearn_pca_unit_weights():
    from sklearn.decomposition import PCA

    rng = np.random.default_rng(0)
    X = rng.standard_normal((30, 20, 1)) @ np.diag(np.linspace(1, 0.1, 1))[0:1, :] \
        + rng.standard_normal((30, 20, 1)) * np.linspace(2, 0.1, 20)[:, None]
    spec = FieldSpec("a", 20, np.ones(20), "m")
    p = FieldPCA(method="snapshot").fit(X, spec, rank=5)
    sk = PCA(n_components=5, svd_solver="full").fit(X.reshape(30, -1))
    np.testing.assert_allclose(p.singular_values, sk.singular_values_, rtol=1e-8)
    for a, b in zip(p.modes.reshape(5, -1), sk.components_, strict=True):
        assert min(np.abs(a - b).max(), np.abs(a + b).max()) < 1e-6
    np.testing.assert_allclose(p.mean.ravel(), sk.mean_, atol=1e-12)


def test_weighted_differs_from_unweighted_and_is_better():
    X, spec = two_zone_fields()
    unit = FieldSpec("v", spec.n_nodes, np.ones(spec.n_nodes), "m")
    pw = FieldPCA(method="snapshot").fit(X, spec, rank=1)
    pu = FieldPCA(method="snapshot").fit(X, unit, rank=1)
    ew = field_error(X, pw.reconstruct(X), spec)[1]
    # unweighted modes decode in the same (W) norm
    Xu = pu.decode(pu.encode(X))
    eu = field_error(X, Xu, spec)[1]
    assert ew < 0.5 * eu           # unweighted POD is demonstrably suboptimal in the W norm
    assert not np.allclose(np.abs(pw.modes.ravel()), np.abs(pu.modes.ravel()), atol=1e-3)


@pytest.mark.parametrize("method", ["snapshot", "randomized"])
def test_roundtrip_orthonormal_monotone(method):
    m, _, X = _model_data(n_comp=2)
    spec = m.field_specs["u"]
    p = FieldPCA(method=method).fit(X, spec)
    assert p.method_used == "snapshot"            # full rank always uses the exact path
    G = np.array([[spec.inner(a, b) for b in p.modes] for a in p.modes])
    np.testing.assert_allclose(G, np.eye(p.rank), atol=1e-10)
    np.testing.assert_allclose(p.decode(p.encode(X)), X, atol=1e-6 * np.abs(X).max())
    np.testing.assert_allclose(p.cumulative_energy[-1], 1.0, atol=1e-10)
    errs = []
    for r in range(1, 15):
        q = FieldPCA(method=method, oversample=20).fit(X, spec, rank=r)
        errs.append(q.reconstruction_error(X).aggregate)
    assert np.all(np.diff(errs) <= 1e-9)
    # single-sample encode/decode and plain POD (no mean)
    c = p.encode(X[0])
    assert c.shape == (p.rank,) and p.decode(c).shape == X[0].shape
    q = FieldPCA(center=False, method="snapshot").fit(X, spec)
    assert not np.any(q.mean) and q.reconstruction_error(X).aggregate < 1e-6


def test_truncation_by_energy_and_tol():
    m, _, X = _model_data()
    spec = m.field_specs["u"]
    p = FieldPCA(method="snapshot").fit(X, spec, energy=0.999)
    assert p.cumulative_energy[-1] >= 0.999 and p.cumulative_energy[-2] < 0.999
    q = FieldPCA(method="snapshot").fit(X, spec, tol=1e-2)
    rep = q.reconstruction_error(X)
    assert rep.aggregate <= 1e-2 + 1e-12 and rep.tail_bound_relative <= 1e-2 + 1e-12
    q2 = FieldPCA(method="snapshot").fit(X, spec, rank=q.rank - 1)
    assert q2.reconstruction_error(X).aggregate > 1e-2 * 0.999
    r = FieldPCA(method="randomized", seed=1).fit(X, spec, tol=1e-2)
    assert r.method_used == "randomized" and r.rank == q.rank
    with pytest.raises(ValueError):
        FieldPCA().fit(X, spec, rank=3, tol=0.1)
    with pytest.raises(ValueError):
        FieldPCA().fit(X[:, :-1], spec)


def test_randomized_matches_exact_on_fast_decay():
    spec = FieldSpec("a", 200, np.random.default_rng(0).uniform(0.5, 5, 200), "m")
    X = decaying_spectrum_fields(150, spec, decay=0.4, seed=2, rank=40)
    ex = FieldPCA(method="snapshot").fit(X, spec, rank=10)
    rn = FieldPCA(method="randomized", n_iter=3).fit(X, spec, rank=10)
    assert rn.method_used == "randomized"
    np.testing.assert_allclose(rn.singular_values, ex.singular_values, rtol=1e-8)
    e1, e2 = ex.reconstruction_error(X).aggregate, rn.reconstruction_error(X).aggregate
    assert e2 == pytest.approx(e1, rel=1e-6)
    assert FieldPCA(method="auto").fit(X, spec, rank=5).method_used == "randomized"
    assert FieldPCA(method="auto").fit(X, spec, rank=60).method_used == "snapshot"


def test_sparse_weights():
    rng = np.random.default_rng(3)
    nn = 60
    w = rng.uniform(0.5, 3, nn)
    sd = FieldSpec("a", nn, w, "m")
    ss = FieldSpec("a", nn, sp.diags(w, format="csr"), "m")
    X = decaying_spectrum_fields(30, sd, decay=0.5, seed=1)[..., :]
    pd = FieldPCA(method="snapshot").fit(X, sd, rank=6)
    for method in ("snapshot", "randomized"):
        ps = FieldPCA(method=method, n_iter=3).fit(X, ss, rank=6)
        np.testing.assert_allclose(ps.singular_values, pd.singular_values, rtol=1e-8)
        np.testing.assert_allclose(ps.encode(X) ** 2, pd.encode(X) ** 2, atol=1e-8)
        np.testing.assert_allclose(ps.reconstruct(X), pd.reconstruct(X), atol=1e-8)
    # genuinely banded (consistent P1 mass) W: Eckart-Young + oracle via dense Cholesky
    x = np.sort(rng.random(nn))
    Mm = p1_mass_matrix(x)
    sb = FieldSpec("a", nn, Mm, "m")
    Xb = rng.standard_normal((25, nn, 1)) * np.exp(-3 * x)[None, :, None]
    L = np.linalg.cholesky(Mm.toarray())
    Xc = Xb[..., 0] - Xb[..., 0].mean(0)
    S = np.linalg.svd(Xc @ L, compute_uv=False)
    for method in ("snapshot", "randomized"):
        pb = FieldPCA(method=method, n_iter=4, oversample=10).fit(Xb, sb, rank=5)
        np.testing.assert_allclose(pb.singular_values, S[:5], rtol=1e-4 if method == "randomized"
                                   else 1e-8)
        G = np.array([[sb.inner(a, b) for b in pb.modes] for a in pb.modes])
        np.testing.assert_allclose(G, np.eye(5), atol=1e-10)
        ref = np.sqrt(np.sum((Xb[..., 0] @ Mm.toarray()) * Xb[..., 0]))
        rep = pb.reconstruction_error(Xb)
        rtol = 1e-3 if method == "randomized" else 1e-8
        assert rep.aggregate == pytest.approx(np.sqrt(np.sum(S[5:] ** 2)) / ref, rel=rtol)
        assert rep.tail_bound == pytest.approx(np.sqrt(np.sum(S[5:] ** 2)), rel=rtol)


def test_space_time_pod():
    m, _, X = _model_data(n=30, n_nodes=80, nt=9)
    spec = m.field_specs["u"]
    assert X.shape == (30, 9, 80, 1)
    (_, S, _), _ = _oracle(X, spec)
    pj = SpaceTimePOD("joint", method="snapshot").fit(X, spec)
    np.testing.assert_allclose(pj.singular_values[:6], S[:6], rtol=1e-6)
    assert pj.encode(X).shape == (30, pj.rank) and pj.modes.shape[1:] == (9, 80, 1)
    np.testing.assert_allclose(pj.decode(pj.encode(X)), X, atol=1e-6)
    ps = SpaceTimePOD("stacked", method="snapshot").fit(X, spec, energy=0.9999)
    C = ps.encode(X)
    assert C.shape == (30, 9, ps.rank) and ps.modes.shape[1:] == (80, 1)
    rep = ps.reconstruction_error(X)
    assert rep.aggregate < 2e-2 and rep.aggregate == pytest.approx(rep.tail_bound_relative,
                                                                    rel=1e-6, abs=1e-12)
    assert ps.decode(C).shape == X.shape
    # joint truncation at the same rank is at least as good per-snapshot-set (fewer dof)
    with pytest.raises(ValueError):
        SpaceTimePOD().fit(X[:, 0], SyntheticFieldModel(80, seed=1).field_specs["u"])


def test_fit_on_dataset_fields():
    m = SyntheticFieldModel(100, seed=1)
    th = m.space.sample(25, np.random.default_rng(5))
    ds = Dataset(m.space, m.scalar_names, m.field_specs)
    ds.append(th, [m.evaluate(t) for t in th])
    X = ds.fields["u"][ds.valid()]
    p = FieldPCA().fit(X, ds.field_specs["u"], energy=0.999)
    assert 1 <= p.rank < 25 and p.reconstruction_error(X).aggregate < 0.05


# ---------------------------------------------------------------------------------------- KL
def _grid(n=80):
    x = (np.arange(n) + 0.5) / n
    return x[:, None], np.full(n, 1.0 / n)


def test_kl_se_matches_dense_eigendecomposition_and_trace():
    X, w = _grid()
    ker = SquaredExponential(variance=2.0, length_scale=0.2)
    kl = KLExpansion(X, ker, k=80, weights=w)
    lam = np.sort(sla.eig(ker(X, X) * w[None, :])[0].real)[::-1]      # C W phi = lam phi
    np.testing.assert_allclose(kl.eigenvalues[:15], lam[:15], rtol=1e-8, atol=1e-13)
    assert kl.eigenvalues.sum() == pytest.approx(np.sum(np.diag(ker(X, X)) * w), rel=1e-10)
    assert kl.captured_fraction == pytest.approx(1.0, abs=1e-10)
    G = (kl.basis * w[:, None]).T @ kl.basis
    np.testing.assert_allclose(G, np.eye(80), atol=1e-9)
    # eigenfunctions satisfy C W phi = lam phi
    np.testing.assert_allclose(ker(X, X) @ (w[:, None] * kl.basis[:, :5]),
                               kl.basis[:, :5] * kl.eigenvalues[:5], atol=1e-10)
    spec, frac = kl_input_field(X, ker, 6, weights=w)
    assert isinstance(spec, FieldInputSpec) and spec.k == 6 and 0.5 < frac < 1.0
    assert frac == pytest.approx(kl.eigenvalues[:6].sum() / kl.total_variance)


def test_kl_exponential_analytic_eigenvalues():
    n = 1000
    X, w = _grid(n)
    ell, var = 0.5, 1.5
    kl = KLExpansion(X, Exponential(var, ell), k=6, weights=w)
    b, a = 1.0 / ell, 0.5     # domain [0,1] centred: [-a, a]; roots of c - om tan(om a) = 0 etc.
    from scipy.optimize import brentq

    roots = []
    for j in range(8):
        lo = (j * np.pi) / (2 * a)
        f = (lambda om: b - om * np.tan(om * a)) if j % 2 == 0 else (
            lambda om: om + b * np.tan(om * a))
        # even: root in (j pi/2a, (j pi + pi/2)/... ) -> bracket in the branch of tan
        lo_, hi_ = (lo + 1e-9, lo + np.pi / (2 * a) - 1e-9)
        roots.append(brentq(f, lo_, hi_))
    ana = np.sort(2 * b * var / (np.array(roots) ** 2 + b * b))[::-1]
    np.testing.assert_allclose(kl.eigenvalues, ana[:6], rtol=2e-3)


def test_kl_sample_covariance_converges_to_kernel():
    X, w = _grid(60)
    ker = SquaredExponential(1.0, 0.3)
    kl = KLExpansion(X, ker, k=25, weights=w)
    assert kl.captured_fraction > 1 - 1e-8
    Z = kl.sample(20000, np.random.default_rng(0))
    err = np.abs(np.cov(Z.T) - ker(X, X)).max()
    assert err < 0.06
    # exact (noise-free) covariance of the truncated field is the kernel to the tail variance
    Ct = (kl.basis * kl.eigenvalues) @ kl.basis.T
    assert np.abs(Ct - ker(X, X)).max() < 1e-7


def test_kl_kernels_anisotropy_nonuniform_and_sparse_weights():
    rng = np.random.default_rng(1)
    X = rng.random((70, 2))
    w = rng.uniform(0.5, 2, 70) / 70
    for ker in (Exponential(1, (0.3, 1.0)), Matern32(1, (0.5, 0.2)),
                SquaredExponential(1, (1.0, 0.1))):
        kl = KLExpansion(X, ker, k=10, weights=w, mean=3.0)
        assert np.all(np.diff(kl.eigenvalues) <= 1e-12) and 0 < kl.captured_fraction <= 1
        np.testing.assert_allclose((kl.basis * w[:, None]).T @ kl.basis, np.eye(10), atol=1e-9)
        assert np.all(kl.spec.mean == 3.0)
    # anisotropy matters
    assert not np.allclose(SquaredExponential(1, (0.1, 1.0))(X, X),
                           SquaredExponential(1, (1.0, 0.1))(X, X))
    a = KLExpansion(X, Matern32(1, 0.4), 8, weights=w)
    b = KLExpansion(X, Matern32(1, 0.4), 8, weights=sp.diags(w, format="csr"))
    np.testing.assert_allclose(a.eigenvalues, b.eigenvalues, rtol=1e-9)
    c = KLExpansion(X, Matern32(1, 0.4), 8, weights=w, solver="lanczos")
    np.testing.assert_allclose(a.eigenvalues, c.eigenvalues, rtol=1e-8)


def test_kl_params_group_and_paramspace():
    X, w = _grid(40)
    kl = KLExpansion(X, SquaredExponential(1, 0.3), 4, weights=w, name="inflow")
    ps = kl.params()
    assert [p.name for p in ps] == [f"inflow_xi{j}" for j in range(4)]
    assert all(p.group == "inflow" and p.dist == Normal(0, 1) for p in ps)
    space = ParamSpace(ps, field_inputs={"inflow": kl.spec})
    assert space.groups()["inflow"].k == 4 and space.group_indices("inflow") == [0, 1, 2, 3]
    assert kl_params("a", 2)[1].name == "a_xi1"
    with pytest.raises(ValueError):
        KLExpansion(X, SquaredExponential(), 41)


def test_field_error_helper():
    m, _, X = _model_data(n=5)
    spec = m.field_specs["u"]
    per, agg = field_error(X, 1.1 * X, spec)
    np.testing.assert_allclose(per, 0.1, rtol=1e-12)
    assert agg == pytest.approx(0.1, rel=1e-12)
    assert mesh_hash(X)  # smoke
