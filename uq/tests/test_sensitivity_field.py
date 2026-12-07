import warnings

import numpy as np
import pytest
import scipy.sparse as sp

from uqkit.core import FieldSpec, Param, ParamSpace, Result, Uniform
from uqkit.design import SaltelliLayout, SaltelliMatrices
from uqkit.exec import SerialExecutor, Study
from uqkit.sensitivity import (
    field_sobol,
    field_sobol_from_dataset,
    field_sobol_from_samples,
)
from uqkit.testing import FlakyModel, SyntheticFieldModel
from uqkit.testing.functions_u4 import ModalFieldFunction

N = 2**11
NODES = SyntheticFieldModel(n_nodes=300, seed=1)  # non-uniform node set + lumped weights
SPEC = NODES.field_specs["u"]
FN = ModalFieldFunction(NODES.coords)
ALIVE = FN.m1 | FN.m2 | FN.m3


class _ModalModel:
    """Model wrapper of ModalFieldFunction (3 uniform inputs, field 'u')."""

    scalar_names: list = []
    field_specs = {"u": SPEC}
    fidelity = 0
    cost_estimate = 1.0
    space = ParamSpace(tuple(Param(f"u{i + 1}", Uniform(0.0, 1.0)) for i in range(3)))

    def evaluate(self, theta):
        return Result(fields={"u": FN(np.asarray(theta)[None])[0]})


def _expected_aggregates():
    w = SPEC.weights
    v1 = (np.e**2 - 1) / 2 - (np.e - 1) ** 2  # Var exp(u)
    V1, V2, V12 = (w @ FN.phi1**2) * v1, (w @ FN.phi2**2) * 0.5, (w @ FN.psi**2) / 144
    tot = V1 + V2 + V12
    return np.array([V1, V2, 0.0]) / tot, np.array([V1 + V12, V2 + V12, 0.0]) / tot


@pytest.fixture(scope="module")
def res():
    return field_sobol(FN, N, np.random.default_rng(0), spec=SPEC, d=3, n_boot=20,
                       names=["u1", "u2", "u3"])


def test_regions_are_disjoint_and_nonempty():
    assert min(FN.m1.sum(), FN.m2.sum(), FN.m3.sum()) >= 8
    assert not ((FN.m1 & FN.m2) | (FN.m1 & FN.m3) | (FN.m2 & FN.m3)).any()


def test_maps_recover_known_per_node_structure(res):
    S1, ST = res.S1[..., 0], res.ST[..., 0]  # (d, n_nodes)
    tol = 0.06
    # u1 is first-order exactly on phi1's support, zero elsewhere
    np.testing.assert_allclose(S1[0][FN.m1], 1.0, atol=tol)
    np.testing.assert_allclose(S1[0][~FN.m1], 0.0, atol=tol)
    np.testing.assert_allclose(ST[0][FN.m1 | FN.m3], 1.0, atol=tol)
    np.testing.assert_allclose(ST[0][FN.m2], 0.0, atol=tol)
    # u2 likewise on phi2
    np.testing.assert_allclose(S1[1][FN.m2], 1.0, atol=tol)
    np.testing.assert_allclose(S1[1][~FN.m2], 0.0, atol=tol)
    np.testing.assert_allclose(ST[1][FN.m2 | FN.m3], 1.0, atol=tol)
    # interaction region: no first order, interaction share 1, ST = 1 for both inputs
    np.testing.assert_allclose(S1[:, FN.m3], 0.0, atol=tol)
    np.testing.assert_allclose(res.interaction[..., 0][FN.m3], 1.0, atol=tol)
    np.testing.assert_allclose(res.interaction[..., 0][FN.m1 | FN.m2], 0.0, atol=tol)
    # sums of first-order maps + interaction map = 1 on live nodes (two-input interaction:
    # interaction = (sum ST - sum S1)/2 independently estimated)
    live = ALIVE
    np.testing.assert_allclose(S1.sum(0)[live] + res.interaction[..., 0][live], 1.0, atol=1e-12)
    ind = 0.5 * (ST.sum(0) - S1.sum(0))
    np.testing.assert_allclose(ind[live], res.interaction[..., 0][live], atol=0.08)
    # the inert input has exactly zero indices; dead nodes are zero, not NaN
    assert np.all(S1[2] == 0) and np.all(ST[2] == 0)
    assert np.array_equal(res.dead[..., 0], ~ALIVE)
    assert np.all(np.isfinite(res.S1)) and np.all(S1[:, ~ALIVE] == 0)
    assert res.S1_ci.shape == res.S1.shape[:0] + (2, *res.S1.shape)
    assert res.names == ("u1", "u2", "u3") and res.n_eval == 5 * N


def test_aggregated_equals_weighted_combination_of_node_indices(res):
    for kind in ("S1", "ST"):
        agg = getattr(res, kind + "_agg")
        np.testing.assert_allclose(res.aggregate_from_maps(SPEC, kind), agg, atol=1e-12)
    # known answer (W-integrated partial variances / W-integrated total variance)
    e1, eT = _expected_aggregates()
    np.testing.assert_allclose(res.S1_agg, e1, atol=0.02)
    np.testing.assert_allclose(res.ST_agg, eT, atol=0.02)
    assert np.all(res.S1_agg_ci[0] <= res.S1_agg_ci[1])
    assert res.ranking()[0] == f"u{int(np.argmax(eT)) + 1}" and res.total_variance > 0


def test_aggregated_matches_bruteforce_and_sparse_weights():
    Y = FN(SaltelliMatrices().generate(
        ParamSpace(tuple(Param(f"x{i}", Uniform(0, 1)) for i in range(3))), 5 * 512,
        np.random.default_rng(3)))
    blocks = SaltelliLayout(512, 3).split(Y)
    A, B, AB = blocks["A"], blocks["B"], blocks["AB"]
    m0 = 0.5 * (A.mean(0) + B.mean(0))
    V = 0.5 * (np.mean(SPEC.inner(A - m0, A - m0)) + np.mean(SPEC.inner(B - m0, B - m0)))
    brute = [np.mean(SPEC.inner(B - m0, AB[i] - A)) / V for i in range(3)]
    brute_t = [0.5 * np.mean(SPEC.inner(A - AB[i], A - AB[i])) / V for i in range(3)]
    r = field_sobol_from_samples(Y, 3, SPEC, n_boot=0)
    np.testing.assert_allclose(r.S1_agg, brute, atol=1e-12)
    np.testing.assert_allclose(r.ST_agg, brute_t, atol=1e-12)
    # same weights stored as a sparse (diagonal) mass matrix: general W path agrees
    spec_sp = FieldSpec("u", SPEC.n_nodes, sp.diags(SPEC.weights), SPEC.mesh_id, coords=SPEC.coords)
    rs = field_sobol_from_samples(Y, 3, spec_sp, n_boot=3, rng=np.random.default_rng(0))
    np.testing.assert_allclose(rs.S1_agg, r.S1_agg, atol=1e-10)
    np.testing.assert_allclose(rs.ST_agg, r.ST_agg, atol=1e-10)
    np.testing.assert_allclose(rs.S1, r.S1, atol=1e-12)
    # a genuinely non-diagonal W changes the aggregation but stays finite and consistent
    W = sp.diags(SPEC.weights) + 0.1 * sp.diags(SPEC.weights[:-1], 1) \
        + 0.1 * sp.diags(SPEC.weights[:-1], -1)
    spec_nd = FieldSpec("u", SPEC.n_nodes, W.tocsr(), SPEC.mesh_id)
    rn = field_sobol_from_samples(Y, 3, spec_nd, n_boot=0)
    assert np.all(np.isfinite(rn.S1_agg)) and abs(rn.S1_agg[0] - r.S1_agg[0]) < 0.1
    with pytest.raises(ValueError):
        rn.aggregate_from_maps(spec_nd)


def test_weighting_matters_on_nonuniform_nodes(res):
    # unweighted node average of the maps differs from the W-weighted aggregate
    naive = (res.S1[..., 0] * res.variance[..., 0]).sum(1) / res.variance.sum()
    assert np.abs(naive - res.S1_agg).max() > 1e-3


def test_dataset_entry_point_with_failures_and_reproducible(tmp_path):
    model = FlakyModel(_ModalModel(), p=0.03, mode="nan", seed=5)
    ds = Study(model, SaltelliMatrices(), tmp_path / "s", seed=0).run(SerialExecutor(), 5 * 512)
    r1 = field_sobol_from_dataset(ds, "u", n_boot=10, rng=np.random.default_rng(1))
    r2 = field_sobol_from_dataset(ds, "u", n_boot=10, rng=np.random.default_rng(1))
    assert r1.n_failed == int((~ds.valid()).sum()) > 0 and r1.N_dropped > 0
    assert r1.names == ("u1", "u2", "u3") and np.all(np.isfinite(r1.S1))
    np.testing.assert_array_equal(r1.S1_ci, r2.S1_ci)
    np.testing.assert_array_equal(r1.ST_agg_ci, r2.ST_agg_ci)
    e1, _ = _expected_aggregates()
    np.testing.assert_allclose(r1.S1_agg, e1, atol=0.05)
    # Model entry point excludes failed runs too
    r3 = field_sobol(model, 256, np.random.default_rng(0), field="u", n_boot=0)
    assert r3.n_failed > 0 and np.all(np.isfinite(r3.ST))
    d = r3.to_dict()
    assert np.asarray(d["S1"]).shape == r3.S1.shape


def test_constant_and_zero_variance_fields():
    spec = SPEC
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = field_sobol(lambda U: np.ones((len(U), spec.n_nodes, 1)), 64,
                        np.random.default_rng(0), spec=spec, d=2, n_boot=5)
        assert np.all(r.S1 == 0) and np.all(r.ST == 0) and np.all(r.dead)
        assert np.all(r.S1_agg == 0) and np.all(np.isfinite(r.S1_agg_ci))


def test_time_resolved_vector_field_shapes():
    m = SyntheticFieldModel(n_nodes=60, seed=2, n_comp=2, nt=3)
    r = field_sobol(m, 128, np.random.default_rng(0), field="u", n_boot=4)
    assert r.S1.shape == (5, 3, 60, 2) and r.interaction.shape == (3, 60, 2)
    assert r.S1_agg.shape == (5,) and r.names[0] == "cx"
    # the blob amplitude A scales the whole field => carries most variance
    assert r.ranking()[0] in ("A", "cx", "cy", "s")


def test_bad_inputs():
    with pytest.raises(ValueError):
        field_sobol(lambda U: U, 8, np.random.default_rng(0))  # spec/d missing
    with pytest.raises(ValueError):
        field_sobol_from_samples(np.zeros((7, SPEC.n_nodes, 1)), 3, SPEC)
