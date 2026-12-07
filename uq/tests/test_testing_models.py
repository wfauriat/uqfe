import numpy as np
import pytest

from uqkit.testing import IshigamiModel, SyntheticFieldModel, ishigami_exact


def test_ishigami_moments_match_analytic():
    m = IshigamiModel()
    th = m.space.sample(200_000, np.random.default_rng(0))
    y = np.array([m.evaluate(t).scalars["y"] for t in th[:20000]])
    ex = ishigami_exact()
    assert y.mean() == pytest.approx(ex["mean"], abs=0.1)
    assert y.var() == pytest.approx(ex["variance"], rel=0.05)
    assert ex["variance"] == pytest.approx(13.8446, abs=1e-3)
    np.testing.assert_allclose(ex["S1"], [0.3139, 0.4424, 0.0], atol=1e-4)
    np.testing.assert_allclose(ex["ST"], [0.5576, 0.4424, 0.2437], atol=1e-4)


def test_field_model_weights_consistent_with_mesh():
    m = SyntheticFieldModel(200, seed=3)
    w = m.field_specs["u"].weights
    assert w.sum() == pytest.approx(1.0, abs=1e-12) and np.all(w > 0)
    assert w.max() / w.min() > 5  # genuinely non-uniform
    # quadrature of a smooth function converges to its integral (x*y -> 1/4)
    f = m.coords[:, 0] * m.coords[:, 1]
    assert w @ f == pytest.approx(0.25, abs=0.03)
    # blob mass ~ 2 pi s^2 A for a small centred-in-domain blob
    r = m.evaluate(np.array([0.5, 0.5, 0.1, 1.0]))
    assert r.scalars["mass"] == pytest.approx(2 * np.pi * 0.01, rel=0.25)


def test_field_model_varies_with_theta_and_variants():
    m = SyntheticFieldModel(80, n_comp=2)
    a = m.evaluate(np.array([0.4, 0.5, 0.1, 1.0]))
    b = m.evaluate(np.array([0.6, 0.5, 0.1, 1.0]))
    assert a.fields["u"].shape == (80, 2) and not np.allclose(a.fields["u"], b.fields["u"])
    np.testing.assert_allclose(a.fields["u"][:, 1], 1.5 * a.fields["u"][:, 0])
    mt = SyntheticFieldModel(80, nt=7)
    r = mt.evaluate(np.array([0.4, 0.5, 0.1, 1.0, 0.15]))
    assert r.fields["u"].shape == (7, 80, 1) == mt.field_specs["u"].sample_shape
    assert not np.allclose(r.fields["u"][0], r.fields["u"][-1])
    # identical nodes for the same seed -> same mesh_id
    assert SyntheticFieldModel(80, nt=7).field_specs["u"].mesh_id == mt.field_specs["u"].mesh_id
