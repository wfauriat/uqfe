import numpy as np
import pytest
from scipy.stats import qmc

from uqkit.surrogate import FieldSurrogate, GaussianProcess, KernelRidge, PolynomialChaos, Reducer
from uqkit.testing import SyntheticFieldModel


class WeightedPOD:
    """Test-local weighted POD (diagonal weights): W-orthonormal modes of centred snapshots."""

    def fit(self, X, spec, rank=None, energy=None):
        n = X.shape[0]
        w = np.broadcast_to(spec.weights[:, None], spec.sample_shape[-2:]) \
            if spec.t is None else np.broadcast_to(spec.weights[None, :, None], spec.sample_shape)
        self.w, self.shape = np.asarray(w).reshape(-1), spec.sample_shape
        F = X.reshape(n, -1)
        self.mean = F.mean(0)
        Z = (F - self.mean) * np.sqrt(self.w)
        _, s, Vt = np.linalg.svd(Z, full_matrices=False)
        r = rank if rank is not None else int(np.searchsorted(
            np.cumsum(s**2) / np.sum(s**2), energy or 1.0 - 1e-12) + 1)
        self.sv, self.modes = s[:r], Vt[:r] / np.sqrt(self.w)       # W-orthonormal rows
        return self

    def encode(self, X):
        return ((X.reshape(len(X), -1) - self.mean) * self.w) @ self.modes.T

    def decode(self, C):
        return (self.mean + C @ self.modes).reshape(len(C), *self.shape)

    def reconstruction_error(self, X, spec):
        d = X - self.decode(self.encode(X))
        return float(np.sqrt(np.mean(spec.inner(d, d))))


@pytest.fixture(scope="module")
def blobs():
    m = SyntheticFieldModel(150, seed=2)
    rng = np.random.default_rng(0)
    U = rng.random((120, m.space.d))
    X = np.stack([m.evaluate(t).fields["u"] for t in m.space.from_unit(U)])
    return m, U, X


def test_pod_is_w_orthonormal_and_protocol(blobs):
    m, U, X = blobs
    spec = m.field_specs["u"]
    pod = WeightedPOD().fit(X, spec, rank=5)
    assert isinstance(pod, Reducer)
    G = (pod.modes * pod.w) @ pod.modes.T
    np.testing.assert_allclose(G, np.eye(5), atol=1e-10)


@pytest.mark.parametrize("make", [
    lambda: GaussianProcess("matern52", n_restarts=1),
    lambda: KernelRidge("matern52"),
    lambda: PolynomialChaos(5, method="lars"),
], ids=["gp", "kr", "pce"])
def test_error_budget_pythagoras_and_accuracy(blobs, make):
    m, U, X = blobs
    spec = m.field_specs["u"]
    tr, te = slice(0, 90), slice(90, 120)
    fs = FieldSurrogate(WeightedPOD(), make, rank=12).fit(U[tr], X[tr], spec)
    eb = fs.error_budget(U[te], X[te])
    # total^2 = truncation^2 + regression^2 (W-orthogonal projection)
    assert eb["pythagoras_gap"] < 1e-12
    np.testing.assert_allclose(eb["total_per_sample"] ** 2,
                               eb["truncation_per_sample"] ** 2 + eb["regression_per_sample"] ** 2,
                               rtol=1e-9, atol=1e-14)
    # regression part == Euclidean coefficient error
    C_true = fs.reducer.encode(X[te])
    C_hat = fs.predict_coefficients(U[te])
    np.testing.assert_allclose(eb["regression_per_sample"], np.linalg.norm(C_true - C_hat, axis=1),
                               rtol=1e-8, atol=1e-12)
    assert eb["relative_total"] < 0.2
    pred = fs.predict_field(U[te])
    assert pred.shape == X[te].shape
    if make().__class__ is GaussianProcess:
        assert eb["relative_total"] < 0.15  # measured 0.125


def test_truncation_dominates_at_low_rank_and_decreases_with_rank(blobs):
    m, U, X = blobs
    spec = m.field_specs["u"]
    out = []
    for r in (1, 3, 8):
        fs = FieldSurrogate(WeightedPOD(), lambda: GaussianProcess(n_restarts=1), rank=r)
        out.append(fs.fit(U[:90], X[:90], spec).error_budget(U[90:], X[90:]))
    tr = [o["truncation"] for o in out]
    assert tr[0] > tr[1] > tr[2]
    assert out[0]["truncation"] > 3 * out[0]["regression"]  # rank 1: truncation-dominated
    assert out[2]["total"] < out[0]["total"]


def test_predict_field_std_and_energy_rank(blobs):
    m, U, X = blobs
    spec = m.field_specs["u"]
    fs = FieldSurrogate(WeightedPOD(), lambda: GaussianProcess(n_restarts=1),
                        energy=0.999).fit(U[:60], X[:60], spec)
    mu, sd = fs.predict_field(U[60:65], return_std=True)
    assert mu.shape == sd.shape == (5, *spec.sample_shape) and np.all(sd >= 0) and sd.max() > 0
    np.testing.assert_allclose(mu, fs.predict_field(U[60:65]))
    # variance formula: sum_k s_k^2 phi_k^2 + truncation_var_ at one node (and reg-only opt-out)
    _, S = fs.predict_coefficients(U[60:65], return_std=True)
    phi = fs.reducer.modes.reshape(fs.r_, *spec.sample_shape)
    reg_var = np.tensordot(S[0] ** 2, phi**2, axes=(0, 0))
    np.testing.assert_allclose(sd[0] ** 2, reg_var + fs.truncation_var_, rtol=1e-8, atol=1e-14)
    mu_reg, sd_reg = fs.predict_field(U[60:65], return_std=True, include_truncation=False)
    np.testing.assert_allclose(mu_reg, mu)
    np.testing.assert_allclose(sd_reg[0] ** 2, reg_var, rtol=1e-8, atol=1e-14)


def test_predict_field_std_includes_truncation_at_low_rank(blobs):
    m, U, X = blobs
    spec = m.field_specs["u"]
    fs = FieldSurrogate(WeightedPOD(), lambda: GaussianProcess(n_restarts=1),
                        rank=3).fit(U[:60], X[:60], spec)
    mu, sd_tot = fs.predict_field(U[60:90], return_std=True)
    _, sd_reg = fs.predict_field(U[60:90], return_std=True, include_truncation=False)
    assert np.all(sd_tot >= sd_reg) and fs.truncation_var_.max() > 0
    rms_z_tot = np.sqrt(np.mean(((X[60:90] - mu) / np.maximum(sd_tot, 1e-12)) ** 2))
    rms_z_reg = np.sqrt(np.mean(((X[60:90] - mu) / np.maximum(sd_reg, 1e-12)) ** 2))
    assert rms_z_tot < rms_z_reg and rms_z_tot < 2.0


def test_time_resolved_vector_field_and_errors():
    m = SyntheticFieldModel(60, seed=1, n_comp=2, nt=5)
    spec = m.field_specs["u"]
    U = qmc.LatinHypercube(m.space.d, seed=0).random(50)
    X = np.stack([m.evaluate(t).fields["u"] for t in m.space.from_unit(U)])
    fs = FieldSurrogate(WeightedPOD(), lambda: GaussianProcess(n_restarts=1), rank=6)
    fs.fit(U[:40], X[:40], spec)
    eb = fs.error_budget(U[40:], X[40:])
    assert eb["pythagoras_gap"] < 1e-12 and eb["relative_total"] < 0.5
    with pytest.raises(ValueError):
        fs.fit(U[:40], X[:40, :3], spec)
    bad = X[:40].copy()
    bad[2, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        fs.fit(U[:40], bad, spec)
