"""Tests for uqkit.design (WP U1)."""

import json

import numpy as np
import pytest

from uqkit.core import Param, ParamSpace, Uniform
from uqkit.design import (
    AcquisitionDesign,
    FullFactorial,
    Halton,
    LatinHypercube,
    MaximinAugment,
    MonteCarlo,
    MorrisTrajectories,
    SaltelliLayout,
    SaltelliMatrices,
    Sobol,
    describe,
    metrics,
    morris_effects,
)
from uqkit.exec import SerialExecutor, Study
from uqkit.testing import IshigamiModel


def space(d):
    return ParamSpace(tuple(Param(f"x{i}", Uniform(0, 1)) for i in range(d)))


def gen(design, d, n, seed=0, existing=None):
    return design.generate(space(d), n, np.random.default_rng(seed), existing=existing)


def mean_metric(make, fn, seeds=range(8)):
    return float(np.mean([fn(make(s)) for s in seeds]))


# --- space filling ------------------------------------------------------------------------

def test_space_filling_beats_mc():
    d, n = 4, 64
    mc = lambda s: gen(MonteCarlo(), d, n, s)  # noqa: E731
    lhs = lambda s: gen(LatinHypercube(optimize=True), d, n, s)  # noqa: E731
    sob = lambda s: gen(Sobol(), d, n, s)  # noqa: E731
    hal = lambda s: gen(Halton(), d, n, s)  # noqa: E731
    cd_mc = mean_metric(mc, metrics.cd2_discrepancy)
    for make in (sob, hal, lhs):  # QMC and LHS: at least 2x lower CD2 on average
        assert mean_metric(make, metrics.cd2_discrepancy) < 0.5 * cd_mc
    l2 = metrics.l2star_discrepancy
    assert mean_metric(sob, l2) < mean_metric(mc, l2)
    # maximin LHS: clearly larger minimum distance than MC and than plain LHS
    md = lambda M: mean_metric(M, metrics.maximin_distance)  # noqa: E731
    plain = lambda s: gen(LatinHypercube(), d, n, s)  # noqa: E731
    assert md(lhs) > 2.0 * md(mc)
    assert md(lhs) > 1.2 * md(plain)


def test_lhs_stratification_exact():
    for kw in ({}, {"centered": True}, {"optimize": True}, {"optimize": True, "centered": True}):
        U = gen(LatinHypercube(**kw), 5, 30, seed=2)
        assert np.all((U >= 0) & (U < 1))
        bins = np.floor(U * 30).astype(int)
        for j in range(5):
            assert sorted(bins[:, j]) == list(range(30))
        assert metrics.stratification_coverage(U) == 1.0
        if kw.get("centered"):
            assert np.allclose((U * 30 - 0.5) % 1.0, 0.0, atol=1e-9)
    mcs = [metrics.stratification_coverage(gen(MonteCarlo(), 5, 30, s)) for s in range(5)]
    assert np.mean(mcs) < 0.8


def test_lhs_with_existing_keeps_distance_to_it():
    ex = gen(Sobol(), 3, 8, seed=1)
    new = gen(LatinHypercube(optimize=True), 3, 8, seed=2, existing=ex)
    assert new.shape == (8, 3)
    rnd = gen(LatinHypercube(), 3, 8, seed=2)
    dmin = lambda P: np.linalg.norm(P[:, None] - ex[None], axis=-1).min()  # noqa: E731
    assert dmin(new) >= dmin(rnd) - 1e-12


def test_metrics_describe_and_sanity():
    U = gen(Sobol(), 3, 32)
    desc = describe(U)
    json.dumps(desc)
    assert {"cd2", "wd2", "l2star", "maximin", "stratification", "proj1", "proj2"} <= set(desc)
    clump = np.full((20, 2), 0.5) + 1e-3 * np.random.default_rng(0).random((20, 2))
    assert metrics.cd2_discrepancy(clump) > 10 * metrics.cd2_discrepancy(gen(Sobol(), 2, 32))
    p1 = metrics.projection_discrepancy(U, 1)
    assert p1["max"] >= p1["mean"] > 0
    # a diagonal set: perfect 1D projections, bad 2D ones
    t = (np.arange(32) + 0.5) / 32
    diag = np.c_[t, t]
    assert metrics.projection_discrepancy(diag, 2)["mean"] > 5 * metrics.projection_discrepancy(
        gen(Sobol(), 2, 32), 2)["mean"]
    with pytest.raises(ValueError):
        metrics.cd2_discrepancy(np.zeros((1, 2)))


# --- QMC continuation, factorial ----------------------------------------------------------

@pytest.mark.parametrize("cls", [Sobol, Halton])
def test_qmc_continuation(cls):
    des = cls(seed=11)
    first = gen(des, 3, 16, seed=0)
    more = gen(des, 3, 16, seed=1, existing=first)
    full = des.sequence(3, 32)
    assert np.allclose(np.concatenate([first, more]), full)
    # existing from another generator: fresh points, not a continuation
    other = gen(MonteCarlo(), 3, 16, seed=5)
    fresh = gen(des, 3, 16, seed=1, existing=other)
    assert not np.allclose(fresh, full[16:])
    assert np.all((fresh >= 0) & (fresh <= 1))


def test_full_factorial():
    ff = FullFactorial([2, 3])
    U = gen(ff, 2, 6)
    assert U.shape == (6, 2)
    assert np.allclose(sorted(set(U[:, 0])), [0.25, 0.75])
    assert np.allclose(sorted(set(U[:, 1])), [1 / 6, 0.5, 5 / 6])
    G = gen(FullFactorial(3, endpoints=True), 2, 9)
    assert np.allclose(sorted(set(G[:, 0])), [0, 0.5, 1])
    assert len({tuple(r) for r in G}) == 9
    # chunked growth continues the grid
    nxt = gen(ff, 2, 2, existing=U[:4])
    assert np.allclose(nxt, U[4:])
    with pytest.raises(ValueError):
        gen(ff, 2, 5)
    with pytest.raises(ValueError):
        gen(ff, 3, 6)


# --- Morris ------------------------------------------------------------------------------

@pytest.mark.parametrize("radial", [False, True])
@pytest.mark.parametrize("levels,delta", [(4, None), (6, 3 / 5), (5, 0.5)])
def test_morris_structure_and_linear_effects(radial, levels, delta):
    d, r = 5, 12
    des = MorrisTrajectories(levels=levels, delta=delta, radial=radial)
    U = gen(des, d, r * (d + 1), seed=3)
    assert U.shape == (r * (d + 1), d) and np.all((U >= 0) & (U <= 1))
    grid_ok = np.abs(U * (levels - 1) - np.round(U * (levels - 1))) < 1e-9
    assert grid_ok.all()
    for t in range(r):
        P = U[t * (d + 1):(t + 1) * (d + 1)]
        changed = []
        for k in range(1, d + 1):
            diff = P[k] - P[0 if radial else k - 1]
            nz = np.nonzero(np.abs(diff) > 1e-12)[0]
            assert len(nz) == 1 and np.isclose(abs(diff[nz[0]]), des.delta)
            changed.append(nz[0])
        assert sorted(changed) == list(range(d))
    beta = np.array([1.0, -2.0, 0.0, 3.5, 0.5])
    out = morris_effects(U, 4.0 + U @ beta, radial=radial)
    assert np.allclose(out["mu"], beta) and np.allclose(out["mu_star"], np.abs(beta))
    assert np.allclose(out["sigma"], 0.0, atol=1e-9)
    # multi-output, nonlinear: sigma > 0 for an interaction term
    Y = np.c_[U @ beta, U[:, 0] * U[:, 1]]
    out2 = morris_effects(U, Y, radial=radial)
    assert out2["mu"].shape == (d, 2) and out2["sigma"][0, 1] > 0


def test_morris_size_check_and_determinism():
    with pytest.raises(ValueError):
        gen(MorrisTrajectories(), 3, 10)
    with pytest.raises(ValueError):
        MorrisTrajectories(levels=4, delta=0.4)


# --- Saltelli ----------------------------------------------------------------------------

@pytest.mark.parametrize("second", [False, True])
@pytest.mark.parametrize("base", ["sobol", "halton", "mc"])
def test_saltelli_structure(second, base):
    d, N = 4, 16
    des = SaltelliMatrices(second_order=second, base=base)
    lay = des.layout(d, N)
    n = des.n_points(d, N)
    assert n == lay.n_total == N * (2 * d + 2 if second else d + 2)
    X = gen(des, d, n, seed=4)
    assert X.shape == (n, d) and np.all((X >= 0) & (X <= 1))
    A, B = X[lay.index("A")], X[lay.index("B")]
    assert A.shape == B.shape == (N, d) and not np.allclose(A, B)
    for i in range(d):
        AB = X[lay.index("AB", i)]
        cols = [j for j in range(d) if j != i]
        assert np.array_equal(AB[:, cols], A[:, cols]) and np.array_equal(AB[:, i], B[:, i])
        if second:
            BA = X[lay.index("BA", i)]
            assert np.array_equal(BA[:, cols], B[:, cols]) and np.array_equal(BA[:, i], A[:, i])
    # A and B are independent halves: no correlation beyond sampling noise, columns differ
    assert np.abs(np.corrcoef(A.ravel(), B.ravel())[0, 1]) < 0.25
    parts = lay.split(np.arange(n, dtype=float))
    assert parts["AB"].shape == (d, N) and parts["A"][0] == 0 and parts["B"][0] == N
    assert ("BA" in parts) == second
    with pytest.raises(ValueError):
        gen(des, d, n + 1)
    with pytest.raises(ValueError):
        gen(des, d, n, existing=X)
    with pytest.raises(ValueError):
        SaltelliLayout(N, d).index("BA", 0)


def test_saltelli_sobol_indices_estimate():
    """Jansen estimator on Ishigami-like additive function using the layout (smoke check)."""
    d, N = 3, 512
    des = SaltelliMatrices()
    X = gen(des, d, des.n_points(d, N), seed=1)
    lay = des.layout(d, N)
    Y = X @ np.array([1.0, 2.0, 0.0])  # additive: S_i = b_i^2 / sum b^2
    p = lay.split(Y)
    var = np.var(np.r_[p["A"], p["B"]])
    S = np.array([1 - np.mean((p["B"] - p["AB"][i]) ** 2) / (2 * var) for i in range(d)])
    assert np.allclose(S, np.array([1, 4, 0]) / 5, atol=0.05)


# --- augmentation ------------------------------------------------------------------------

def test_maximin_augment_keeps_existing_and_improves():
    d = 3
    ex = gen(LatinHypercube(optimize=True), d, 12, seed=0)
    ex0 = ex.copy()
    new = gen(MaximinAugment(), d, 12, seed=1, existing=ex)
    assert new.shape == (12, d) and np.array_equal(ex, ex0)
    full = np.concatenate([ex, new])
    assert np.array_equal(full[:12], ex0)
    wins = []
    for s in range(6):
        a = gen(MaximinAugment(), d, 12, seed=10 + s, existing=ex)
        r = gen(MonteCarlo(), d, 12, seed=10 + s)
        mm = metrics.maximin_distance
        wins.append((mm(np.r_[ex, a]), mm(np.r_[ex, r])))
    wins = np.array(wins)
    assert wins[:, 0].mean() > 1.3 * wins[:, 1].mean()
    assert (wins[:, 0] > wins[:, 1]).all()
    # from scratch works too
    assert gen(MaximinAugment(), d, 5, seed=0).shape == (5, d)


def test_acquisition_design():
    d = 2
    target = np.array([0.8, 0.2])
    acq = lambda U: -np.linalg.norm(U - target, axis=1)  # noqa: E731
    ex = np.array([[0.1, 0.9], [0.5, 0.5]])
    des = AcquisitionDesign(acq)
    new = gen(des, d, 6, seed=0, existing=ex)
    assert new.shape == (6, d)
    assert np.linalg.norm(new[0] - target) < 0.1  # first point maximises the acquisition
    # penalty spreads the batch: no (near-)duplicates
    dm = metrics.maximin_distance(np.r_[ex, new])
    assert dm > 0.05
    no_pen = gen(AcquisitionDesign(acq, radius=1e-9), d, 6, seed=0, existing=ex)
    assert metrics.maximin_distance(no_pen) < metrics.maximin_distance(new)
    # flat acquisition falls back to space filling
    flat = gen(AcquisitionDesign(lambda U: np.zeros(len(U))), d, 4, seed=0)
    assert flat.shape == (4, d)
    with pytest.raises(ValueError):
        gen(AcquisitionDesign(lambda U: np.zeros(3)), d, 2)


# --- reproducibility, protocol -------------------------------------------------------------

ALL = [
    (MonteCarlo(), 8), (LatinHypercube(), 8), (LatinHypercube(optimize=True, centered=True), 8),
    (Sobol(), 8), (Halton(), 8), (FullFactorial(2), 8), (MorrisTrajectories(), 8),
    (SaltelliMatrices(), 10 * 5), (MaximinAugment(), 8),
    (AcquisitionDesign(lambda U: U[:, 0]), 8),
]


@pytest.mark.parametrize("design,n", ALL, ids=[type(a).__name__ + str(i) for i, (a, _) in
                                                enumerate(ALL)])
def test_reproducible_and_seed_sensitive(design, n):
    from uqkit.core import Design
    assert isinstance(design, Design)
    json.dumps(design.config())
    a, b, c = (gen(design, 3, n, seed=s) for s in (5, 5, 6))
    assert np.array_equal(a, b)
    if not isinstance(design, FullFactorial):  # deterministic grid by construction
        assert not np.allclose(a, c)
    assert a.shape == (n, 3) and np.all((a >= 0) & (a <= 1))


def test_seeded_qmc_is_seed_independent_of_rng_but_unseeded_is_not():
    assert np.array_equal(gen(Sobol(seed=3), 2, 8, 0), gen(Sobol(seed=3), 2, 8, 99))
    assert not np.allclose(gen(Sobol(), 2, 8, 0), gen(Sobol(), 2, 8, 99))


# --- Study integration -------------------------------------------------------------------

STUDY = [
    (MonteCarlo(), 6, 12), (LatinHypercube(optimize=True), 6, 12), (Sobol(seed=1), 8, 16),
    (Halton(seed=1), 8, 16), (FullFactorial(2), 8, 8), (MorrisTrajectories(), 8, 16),
    (SaltelliMatrices(), 10, 10), (MaximinAugment(), 6, 12),
    (AcquisitionDesign(lambda U: U.sum(1)), 6, 12),
]


def test_study_chunked_resume_all_designs(tmp_path):
    model = IshigamiModel()
    for k, (design, n1, n2) in enumerate(STUDY):
        path = tmp_path / f"s{k}"
        st = Study(model, design, path, seed=3, chunk_size=3)
        ds1 = st.run(SerialExecutor(), n1)
        assert len(ds1) == n1 and ds1.valid().all()
        ds2 = Study(model, design, path, seed=3, chunk_size=4).run(SerialExecutor(), n2)
        assert len(ds2) == n2 and ds2.valid().all()
        assert np.array_equal(ds2.U[:n1], ds1.U)
        if n2 == n1:
            continue
        plan = ds2.U
        assert len({tuple(r) for r in plan}) == n2  # no duplicated points across growth
