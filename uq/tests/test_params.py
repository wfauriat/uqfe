import numpy as np
import pytest
from helpers import mixed_space
from scipy import integrate

from uqkit.core import (
    Discrete,
    FieldInputSpec,
    Normal,
    Param,
    ParamSpace,
    Role,
    TruncNormal,
    Uniform,
    config_hash,
)

RNG = np.random.default_rng(1)


def test_unit_roundtrip_continuous_and_discrete():
    sp = mixed_space()
    U = RNG.random((500, sp.d))
    Th = sp.from_unit(U)
    # theta -> U -> theta is exact for every marginal (incl. truncated / discrete)
    np.testing.assert_allclose(sp.from_unit(sp.to_unit(Th)), Th, rtol=1e-9, atol=1e-9)
    # U -> theta -> U is the identity except on the discrete column (interval midpoint)
    cont = [i for i, p in enumerate(sp.params) if not isinstance(p.dist, Discrete)]
    np.testing.assert_allclose(sp.to_unit(Th)[:, cont], U[:, cont], atol=1e-9)
    k = sp.index("k")
    lo = np.array([0.0, 0.2, 0.7])
    hi = np.array([0.2, 0.7, 1.0])
    idx = np.searchsorted(np.array([1.0, 2.0, 5.0]), Th[:, k])
    assert np.all((U[:, k] >= lo[idx]) & (U[:, k] <= hi[idx]))
    assert np.all((sp.to_unit(Th)[:, k] > lo[idx]) & (sp.to_unit(Th)[:, k] < hi[idx]))


def test_support_and_truncation_respected():
    sp = mixed_space()
    Th = sp.sample(2000, np.random.default_rng(3))
    assert Th[:, sp.index("t")].min() >= -0.5 and Th[:, sp.index("t")].max() <= 2.0
    assert Th[:, sp.index("u")].min() >= -2.0 and Th[:, sp.index("u")].max() <= 3.0
    assert set(np.unique(Th[:, sp.index("k")])) <= {1.0, 2.0, 5.0}
    assert Th[:, sp.index("b")].min() >= 10 and Th[:, sp.index("b")].max() <= 20
    # extreme unit values stay finite
    ext = sp.from_unit(np.array([[0.0] * sp.d, [1.0] * sp.d]))
    assert np.all(np.isfinite(ext))


def test_logpdf_normalised_and_consistent():
    for dist in (Uniform(-1, 2), Normal(0.5, 2.0), TruncNormal(0, 1, -1, 2)):
        sp = ParamSpace((Param("x", dist),))
        lo, hi = float(dist.ppf(1e-12)), float(dist.ppf(1 - 1e-12))
        val, _ = integrate.quad(
            lambda x, sp=sp: np.exp(sp.logpdf(np.array([[x]]))[0]), lo, hi, limit=200)
        assert val == pytest.approx(1.0, abs=1e-6)
    d = Discrete((0.0, 1.0, 3.0), (0.1, 0.2, 0.7))
    sp = ParamSpace((Param("k", d),))
    assert np.exp(sp.logpdf(np.array([[3.0], [1.0], [0.0]]))).tolist() == pytest.approx(
        [0.7, 0.2, 0.1])
    assert sp.logpdf(np.array([[2.0]]))[0] == -np.inf
    # Normal pdf and cdf are consistent
    n = Normal(1.0, 0.5)
    x = np.linspace(-1, 3, 7)
    h = 1e-6
    np.testing.assert_allclose((n.cdf(x + h) - n.cdf(x - h)) / (2 * h),
                               np.exp(n.logpdf(x)), rtol=1e-5)


def test_sampling_statistics_and_1d_inputs():
    sp = ParamSpace((Param("a", Normal(2.0, 3.0)), Param("b", Uniform(0, 1))))
    S = sp.sample(20000, np.random.default_rng(0))
    assert S[:, 0].mean() == pytest.approx(2.0, abs=0.1)
    assert S[:, 0].std() == pytest.approx(3.0, abs=0.1)
    assert sp.from_unit(np.array([0.5, 0.5])).shape == (2,)
    assert sp.to_unit(np.array([2.0, 0.5])) == pytest.approx([0.5, 0.5])
    assert np.shape(sp.logpdf(np.array([2.0, 0.5]))) == ()
    with pytest.raises(ValueError):
        sp.from_unit(np.zeros((3, 5)))


def test_roles_select_and_duplicates():
    sp = mixed_space()
    assert sp.select(Role.UNCERTAIN).names == ["u", "t", "k"]
    assert sp.select((Role.DESIGN, Role.CALIBRATE)).names == ["n", "b"]
    with pytest.raises(ValueError):
        ParamSpace((Param("x", Uniform(0, 1)), Param("x", Uniform(0, 2))))


def test_kl_groups():
    basis = np.linalg.qr(RNG.normal(size=(10, 3)))[0]
    kl = FieldInputSpec("inflow", np.ones(10), basis, np.array([4.0, 1.0, 0.25]))
    ps = tuple(Param(f"xi{i}", Normal(0, 1), group="inflow") for i in range(3))
    sp = ParamSpace(ps + (Param("nu", Uniform(0, 1)),), {"inflow": kl})
    assert sp.groups()["inflow"].k == 3 and sp.group_indices("inflow") == [0, 1, 2]
    f = kl.realize(np.array([1.0, 0.0, 0.0]))
    np.testing.assert_allclose(f, 1.0 + 2.0 * basis[:, 0])
    assert sp.select(Role.UNCERTAIN).groups().keys() == {"inflow"}
    with pytest.raises(ValueError):  # rank / group size mismatch
        ParamSpace(ps[:2], {"inflow": kl})


def test_config_roundtrip_and_hash():
    sp = mixed_space()
    sp2 = ParamSpace.from_config(sp.to_config())
    assert sp2.config_hash() == sp.config_hash()
    np.testing.assert_array_equal(sp2.from_unit(np.full((1, sp.d), 0.3)),
                                  sp.from_unit(np.full((1, sp.d), 0.3)))
    other = ParamSpace((Param("x", Uniform(0, 1)),))
    assert other.config_hash() != ParamSpace((Param("x", Uniform(0, 2)),)).config_hash()
    # hash independent of dict ordering / numpy-vs-python scalars
    assert config_hash({"a": 1, "b": [np.float64(2.5), np.int64(3)]}) == \
        config_hash({"b": [2.5, 3], "a": 1})
    assert config_hash({"x": np.arange(3)}) != config_hash({"x": np.arange(4)})
    assert config_hash({"x": float("nan")}) == config_hash({"x": np.nan})


def test_nominal_embed_and_validation():
    sp = ParamSpace((
        Param("a", Uniform(0, 1), Role.UNCERTAIN),
        Param("b", Uniform(0, 1), Role.DESIGN, nominal=0.25),
        Param("c", Discrete((1.0, 2.0)), Role.CALIBRATE),
        Param("k", Discrete((1.0, 2.0)), Role.NUISANCE, nominal=2.0),
    ))
    sub = sp.select(Role.UNCERTAIN)
    with pytest.raises(ValueError, match="'c'"):
        sp.embed(np.array([[0.7]]), sub)
    full = sp.embed(np.array([[0.7], [0.1]]), sub, fixed={"c": 1.0})
    np.testing.assert_array_equal(full, [[0.7, 0.25, 1.0, 2.0], [0.1, 0.25, 1.0, 2.0]])
    full = sp.embed(np.array([0.7]), sub, fixed={"c": 2.0, "b": 0.9})
    np.testing.assert_array_equal(full, [0.7, 0.9, 2.0, 2.0])
    with pytest.raises(ValueError):
        sp.nominal_vector()
    with pytest.raises(ValueError):
        sp.embed(np.array([0.7]), sub, fixed={"zzz": 1.0})
    with pytest.raises(ValueError):
        Param("x", Uniform(0, 1), nominal=2.0)
    with pytest.raises(ValueError):
        Param("x", Discrete((1.0, 2.0)), nominal=1.5)
    assert ParamSpace.from_config(sp.to_config()).config_hash() == sp.config_hash()
    assert ParamSpace((sp.params[1], sp.params[3])).nominal_vector().tolist() == [0.25, 2.0]
