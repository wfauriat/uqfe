import numpy as np
import pytest
from scipy.stats import qmc

from uqkit.surrogate import PolynomialChaos, multi_indices
from uqkit.testing.functions_u3 import (
    ishigami_unit,
    ishigami_unit_exact,
    known_polynomial,
    sobol_g,
    sobol_g_exact,
)


def test_multi_index_counts():
    assert len(multi_indices(3, 4)) == 35  # C(3+4, 4)
    assert multi_indices(3, 4)[0].tolist() == [0, 0, 0]
    hyper = multi_indices(4, 6, q=0.5)
    assert len(hyper) < len(multi_indices(4, 6))
    assert all((a**0.5).sum() ** 2 <= 6 + 1e-6 for a in hyper)


@pytest.mark.parametrize("basis", ["legendre", "hermite"])
def test_exact_for_polynomial_within_degree(basis):
    rng = np.random.default_rng(0)
    U = rng.random((120, 3))
    T = rng.random((200, 3)) * 0.98 + 0.01
    f = lambda A: known_polynomial(A, basis)  # noqa: E731
    pce = PolynomialChaos(3, basis).fit(U, f(U))
    np.testing.assert_allclose(pce.predict(T), f(T), atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(pce.loo_residuals(), 0.0, atol=1e-9)
    # mixed bases per dimension
    mixed = ["legendre", "hermite", "legendre"]
    from scipy.special import ndtri
    g = lambda A: 1 + (2 * A[:, 0] - 1) * ndtri(A[:, 1]) ** 2 + (2 * A[:, 2] - 1) ** 3  # noqa: E731
    pm = PolynomialChaos(3, mixed).fit(U, g(U))
    np.testing.assert_allclose(pm.predict(T), g(T), atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("basis", ["legendre", "hermite"])
def test_gradient_matches_finite_differences(basis):
    U = np.random.default_rng(1).random((100, 3))
    Y = np.column_stack([known_polynomial(U, basis), U[:, 0] ** 2])
    pce = PolynomialChaos(3, basis).fit(U, Y)
    T = np.random.default_rng(2).random((5, 3)) * 0.6 + 0.2
    g = pce.gradient(T)
    assert g.shape == (5, 2, 3)
    h = 1e-6
    for k in range(3):
        e = h * np.eye(3)[k]
        fd = (pce.predict(T + e) - pce.predict(T - e)) / (2 * h)
        np.testing.assert_allclose(g[:, :, k], fd, rtol=1e-5, atol=1e-6)


def test_orthonormality_by_quadrature():
    # E[Psi_a Psi_b] = delta_ab for both families (MC with a large QMC sample, loose tolerance)
    U = qmc.Sobol(2, seed=0).random(2**16)
    for basis in ("legendre", "hermite"):
        p = PolynomialChaos(4, basis)
        p.d_, p.bases_ = 2, [basis, basis]
        A = multi_indices(2, 4)
        Phi = p._design(U, A)
        G = Phi.T @ Phi / len(U)
        np.testing.assert_allclose(G, np.eye(len(A)), atol=0.1 if basis == "hermite" else 2e-3)


@pytest.mark.slow
def test_ishigami_moments_and_sobol_analytic():
    ex = ishigami_unit_exact()
    U = qmc.Sobol(3, seed=1).random(2**11)
    pce = PolynomialChaos(14).fit(U, ishigami_unit(U))
    assert len(pce.alphas_) == 680
    mom, sob = pce.moments(), pce.sobol()
    assert mom["mean"] == pytest.approx(ex["mean"], abs=1e-3)
    assert mom["variance"] == pytest.approx(ex["variance"], rel=5e-3)
    np.testing.assert_allclose(sob["S1"], ex["S1"], atol=0.01)
    np.testing.assert_allclose(sob["ST"], ex["ST"], atol=0.01)
    T = qmc.Sobol(3, seed=9).random(1024)
    err = np.sqrt(np.mean((pce.predict(T) - ishigami_unit(T)) ** 2)) / np.sqrt(ex["variance"])
    assert err < 0.01
    # sparse selection reaches the same statistics with far fewer terms
    sp = PolynomialChaos(14, method="lars").fit(U, ishigami_unit(U))
    assert sp.n_terms_[0] < 0.5 * len(sp.alphas_)
    np.testing.assert_allclose(sp.sobol()["ST"], ex["ST"], atol=0.02)


def test_ishigami_moments_fast():
    ex = ishigami_unit_exact()
    U = qmc.Sobol(3, seed=1).random(2**10)
    pce = PolynomialChaos(10).fit(U, ishigami_unit(U))
    assert pce.moments()["mean"] == pytest.approx(ex["mean"], abs=0.02)
    assert pce.moments()["variance"] == pytest.approx(ex["variance"], rel=0.03)
    np.testing.assert_allclose(pce.sobol()["S1"], ex["S1"], atol=0.03)
    np.testing.assert_allclose(pce.sobol()["ST"], ex["ST"], atol=0.03)


def test_sobol_g_indices_from_pce():
    a = (0.0, 1.0, 4.5, 9.0)
    ex = sobol_g_exact(a)
    U = qmc.Sobol(4, seed=2).random(2**10)
    pce = PolynomialChaos(8, q=0.75, method="lars").fit(U, sobol_g(U, a))
    np.testing.assert_allclose(pce.sobol()["ST"], ex["ST"], atol=0.05)
    assert pce.moments()["mean"] == pytest.approx(1.0, abs=0.02)


@pytest.mark.parametrize("method", ["omp", "lars"])
def test_sparse_methods_recover_sparse_support(method):
    rng = np.random.default_rng(4)
    U = rng.random((60, 5))
    xi = 2 * U - 1
    # exact sparse polynomial in the orthonormal Legendre basis (support known)
    true = {(0, 0, 0, 0, 0): 1.0, (1, 0, 0, 0, 0): 2.0, (0, 0, 1, 0, 0): -1.5,
            (0, 2, 0, 0, 0): 1.0, (1, 0, 1, 0, 0): 0.8}
    pce0 = PolynomialChaos(3)
    pce0.d_, pce0.bases_ = 5, ["legendre"] * 5
    al = np.array(list(true))
    y = pce0._design(U, al) @ np.array(list(true.values()))
    pce = PolynomialChaos(3, method=method).fit(U, y)  # P = 56 terms, n = 60
    sup = {tuple(a) for a in pce.support()}
    assert sup == set(true), sup
    pos = [list(map(tuple, pce.alphas_)).index(k) for k in true]
    np.testing.assert_allclose(pce.coef_[pos, 0], list(true.values()), atol=1e-8)
    # n < P: plain LS is underdetermined, sparse methods still recover the support
    pce = PolynomialChaos(4, method=method).fit(U[:40], y[:40])  # P = 126 > n = 40
    assert {tuple(a) for a in pce.support()} == set(true)
    del xi


def test_degree_selection_by_loo():
    U = qmc.Sobol(2, seed=0).random(64)
    y = 1 + U[:, 0] ** 3 - U[:, 1]
    pce = PolynomialChaos([1, 2, 3, 4, 5]).fit(U, y)
    assert pce.degree_ in (3, 4, 5)
    np.testing.assert_allclose(pce.predict(U), y, atol=1e-8)


def test_multi_output_shapes_and_errors():
    U = np.random.default_rng(0).random((50, 3))
    Y = np.column_stack([U[:, 0], U[:, 1] ** 2])
    pce = PolynomialChaos(2).fit(U, Y)
    assert pce.predict(U).shape == (50, 2) and pce.sobol()["S1"].shape == (2, 3)
    assert pce.moments()["mean"].shape == (2,) and pce.loo_residuals().shape == (50, 2)
    with pytest.raises(ValueError, match="std"):
        pce.predict(U, return_std=True)
    bad = U.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        pce.fit(bad, Y)
    with pytest.raises(ValueError):
        PolynomialChaos(2, basis="foo").fit(U, Y)
