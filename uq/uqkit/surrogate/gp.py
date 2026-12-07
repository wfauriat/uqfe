"""Gaussian-process regression (own implementation).

Model, with ``u in [0,1]^d``, ``f ~ GP(mu, k)`` and ``y_i = f(u_i) + e_i``, ``e_i ~ N(0, s_i)``::

    k(u, u') = sf2 * kappa(r),   r^2 = sum_k (u_k - u'_k)^2 / l_k^2        (ARD)
    K_y = K + sn2 I + diag(noise) + jitter I,  alpha = K_y^{-1} (y - mu)
    log p(y) = -1/2 (y-mu)^T alpha - sum_i log L_ii - n/2 log 2 pi         (K_y = L L^T)
    d log p / d theta_j = 1/2 tr[(alpha alpha^T - K_y^{-1}) dK_y/d theta_j]
    mean(u*) = mu + k*^T alpha,   var(u*) = sf2 - k*^T K_y^{-1} k*  (+ sn2 for noisy y)
    LOO (Dubrule 1983):  y_i - mu_i = alpha_i / [K_y^{-1}]_ii,   var_i = 1 / [K_y^{-1}]_ii

``theta = (log l_1..log l_d, log sf2 [, log sn2])`` is fitted by L-BFGS-B with random restarts.
The mean is a fixed constant per output (``"constant"``: training mean, ``"zero"`` or a float),
not a hyperparameter, so the gradient above is exact.  A fixed small jitter
(``1e-10 * var(y)``) is added to the diagonal and escalated by x10 on Cholesky failure.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import LinAlgError, cho_solve, cholesky, solve_triangular
from scipy.optimize import minimize

from uqkit.surrogate._common import check_fit_inputs, check_points, kernel_and_g

__all__ = ["GaussianProcess"]

_LOG2PI = np.log(2.0 * np.pi)


def _chol(Ky: np.ndarray, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """Lower Cholesky factor of ``Ky``; adds ``scale * 10^j`` to the diagonal on failure."""
    extra = 0.0
    for j in range(12):
        try:
            M = Ky if extra == 0.0 else Ky + extra * np.eye(Ky.shape[0])
            return cholesky(M, lower=True), M
        except LinAlgError:
            extra = scale * 10.0 ** (j - 6) if extra == 0.0 else extra * 10.0
    raise LinAlgError("covariance matrix is not positive definite even with jitter")


class _Core:
    """One kernel with one hyperparameter set, ``m`` right-hand sides sharing it."""

    def __init__(self, kernel: str, d: int, learn_noise: bool, noise_fixed: float):
        self.kernel, self.d = kernel, d
        self.learn_noise, self.noise_fixed = learn_noise, noise_fixed

    # -- covariance ---------------------------------------------------------------------------
    def _unpack(self, theta):
        d = self.d
        ls, s2 = np.exp(theta[:d]), float(np.exp(theta[d]))
        sn2 = float(np.exp(theta[d + 1])) if self.learn_noise else self.noise_fixed
        return ls, s2, sn2

    def _assemble(self, theta, need_q=False):
        ls, s2, sn2 = self._unpack(theta)
        Q = (self.U[:, None, :] - self.U[None, :, :]) ** 2 / ls**2
        k, g = kernel_and_g(self.kernel, Q.sum(-1))
        Ky = s2 * k
        Ky[np.diag_indices_from(Ky)] += sn2 + self.hetero + self.jit
        return Ky, k, g, Q, s2, sn2

    def lml(self, theta, grad: bool = True):
        """Log marginal likelihood (summed over outputs) and optionally its gradient."""
        n, m = self.Yc.shape
        Ky, k, g, Q, s2, sn2 = self._assemble(theta)
        L, Ky = _chol(Ky, self.jit)
        alpha = cho_solve((L, True), self.Yc)
        val = (-0.5 * np.sum(self.Yc * alpha) - m * np.sum(np.log(np.diag(L)))
               - 0.5 * n * m * _LOG2PI)
        if not grad:
            return val
        Kinv = cho_solve((L, True), np.eye(n))
        Wm = alpha @ alpha.T - m * Kinv
        gr = np.empty_like(theta)
        for j in range(self.d):
            gr[j] = 0.5 * np.sum(Wm * (s2 * g * Q[:, :, j]))
        gr[self.d] = 0.5 * np.sum(Wm * (s2 * k))
        if self.learn_noise:
            gr[self.d + 1] = 0.5 * sn2 * np.trace(Wm)
        return val, gr

    # -- fitting ------------------------------------------------------------------------------
    def fit(self, U, Yc, hetero, theta0=None, optimize=True, n_restarts=3, rng=None):
        n, _ = Yc.shape
        self.U, self.Yc, self.hetero = U, Yc, hetero
        v = float(np.mean(Yc**2))
        v = v if v > 1e-300 else 1.0
        self.var_y = v
        self.jit = 1e-10 * v
        d = self.d
        if optimize:
            lo = np.r_[np.full(d, np.log(0.02)), np.log(v * 1e-4)]
            hi = np.r_[np.full(d, np.log(100.0)), np.log(v * 1e4)]
            if self.learn_noise:
                lo, hi = np.r_[lo, np.log(v * 1e-9)], np.r_[hi, np.log(v)]
            starts = [np.r_[np.full(d, np.log(0.5)), np.log(v)]]
            if self.learn_noise:
                starts[0] = np.r_[starts[0], np.log(0.01 * v)]
            for _ in range(n_restarts):
                s = np.r_[rng.uniform(np.log(0.05), np.log(2.0), d),
                          np.log(v) + rng.uniform(np.log(0.3), np.log(3.0))]
                if self.learn_noise:
                    s = np.r_[s, np.log(v) + rng.uniform(np.log(1e-4), np.log(0.1))]
                starts.append(s)

            def obj(th):
                try:
                    val, gr = self.lml(th)
                except LinAlgError:
                    return 1e25, np.zeros_like(th)
                if not np.isfinite(val):
                    return 1e25, np.zeros_like(th)
                return -val, -gr

            best = None
            for s in starts:
                res = minimize(obj, np.clip(s, lo, hi), jac=True, method="L-BFGS-B",
                               bounds=list(zip(lo, hi, strict=True)),
                               options={"maxiter": 200})
                if best is None or res.fun < best.fun:
                    best = res
            theta = best.x
        else:
            theta = np.asarray(theta0, dtype=float)
        self.theta = theta
        self._finalise()

    def _finalise(self):
        Ky, *_ = self._assemble(self.theta)
        self.L, _ = _chol(Ky, self.jit)
        self.alpha = cho_solve((self.L, True), self.Yc)
        self.ls, self.s2, self.sn2 = self._unpack(self.theta)
        self.lml_value = self.lml(self.theta, grad=False)

    # -- prediction ---------------------------------------------------------------------------
    def _cross(self, Us):
        Q = (Us[:, None, :] - self.U[None, :, :]) ** 2 / self.ls**2
        k, g = kernel_and_g(self.kernel, Q.sum(-1))
        return self.s2 * k, self.s2 * g

    def predict(self, Us, return_var: bool, include_noise: bool):
        ks, _ = self._cross(Us)
        mean = ks @ self.alpha
        if not return_var:
            return mean, None
        v = solve_triangular(self.L, ks.T, lower=True)
        var = np.maximum(self.s2 - np.sum(v * v, axis=0), 0.0)
        if include_noise:
            var = var + self.sn2
        return mean, var

    def gradient(self, Us):
        """``d mean / d u``: shape ``(n*, m, d)`` (centred mean, constant offset irrelevant)."""
        _, sg = self._cross(Us)
        diff = (Us[:, None, :] - self.U[None, :, :]) / self.ls**2          # (n*, n, d)
        return -np.einsum("sn,snd,nm->smd", sg, diff, self.alpha)

    def loo(self):
        Kinv_diag = np.diag(cho_solve((self.L, True), np.eye(self.L.shape[0])))
        return self.alpha / Kinv_diag[:, None], 1.0 / Kinv_diag


class GaussianProcess:
    """GP regression on unit-cube inputs; see module docstring for the equations.

    Parameters
    ----------
    kernel : ``"rbf"``, ``"matern32"`` or ``"matern52"`` (ARD, one length scale per input).
    noise_variance : float (fixed homoscedastic ``sn2``, default 0) or ``"learn"``.  A per-point
        ``noise`` vector (variances) passed to :meth:`fit` is added on top (heteroscedastic).
    mean : ``"constant"`` (training mean per output), ``"zero"`` or a float.
    shared_kernel : for ``Y`` of shape ``(n, m)``: one hyperparameter set for all outputs
        (log-likelihoods add) if True, else ``m`` independent GPs.
    n_restarts : extra random L-BFGS-B starts besides the default start.
    optimize : if False use ``length_scales`` / ``signal_variance`` (and ``noise_variance``) as is.
    """

    def __init__(self, kernel: str = "matern52", noise_variance: float | str = 0.0,
                 mean: float | str = "constant", shared_kernel: bool = True, n_restarts: int = 3,
                 seed: int = 0, optimize: bool = True, length_scales=None,
                 signal_variance: float | None = None):
        kernel_and_g(kernel, np.zeros((1, 1)))
        if noise_variance != "learn" and (not np.isscalar(noise_variance) or noise_variance < 0):
            raise ValueError("noise_variance must be 'learn' or a non-negative float")
        if not optimize and (length_scales is None or signal_variance is None):
            raise ValueError("optimize=False needs length_scales and signal_variance")
        self.kernel, self.noise_variance, self.mean = kernel, noise_variance, mean
        self.shared_kernel, self.n_restarts, self.seed = shared_kernel, n_restarts, seed
        self.optimize, self._ls0, self._sf0 = optimize, length_scales, signal_variance
        self._cores: list[_Core] = []

    # -- fit ----------------------------------------------------------------------------------
    def fit(self, U, Y, noise=None) -> GaussianProcess:
        """Fit hyperparameters (max. log marginal likelihood) and condition on the data."""
        U, Y, self._was_1d, noise = check_fit_inputs(U, Y, noise)
        n, d = U.shape
        m = Y.shape[1]
        if isinstance(self.mean, str):
            if self.mean not in ("constant", "zero"):
                raise ValueError("mean must be 'constant', 'zero' or a float")
            mu = Y.mean(0) if self.mean == "constant" else np.zeros(m)
        else:
            mu = np.full(m, float(self.mean))
        self.mean_, self.d_, self.m_ = mu, d, m
        self._U, self._Y = U, Y
        hetero = np.zeros(n) if noise is None else noise
        rng = np.random.default_rng(self.seed)
        learn = self.noise_variance == "learn"
        nf = 0.0 if learn else float(self.noise_variance)
        groups = [np.arange(m)] if (self.shared_kernel or m == 1) else [[j] for j in range(m)]
        self._groups, self._cores = groups, []
        for cols in groups:
            core = _Core(self.kernel, d, learn, nf)
            theta0 = None
            if not self.optimize:
                ls = np.broadcast_to(np.asarray(self._ls0, dtype=float), (d,))
                theta0 = np.r_[np.log(ls), np.log(self._sf0)]
                if learn:
                    theta0 = np.r_[theta0, np.log(max(nf, 1e-12))]
            core.fit(U, Y[:, cols] - mu[cols], hetero, theta0, self.optimize, self.n_restarts, rng)
            self._cores.append(core)
        return self

    # -- hyperparameters ----------------------------------------------------------------------
    @property
    def length_scales_(self) -> np.ndarray:
        """ARD length scales ``(d,)`` (``(n_groups, d)`` for independent multi-output)."""
        a = np.array([c.ls for c in self._cores])
        return a[0] if len(a) == 1 else a

    @property
    def signal_variance_(self):
        a = np.array([c.s2 for c in self._cores])
        return float(a[0]) if len(a) == 1 else a

    @property
    def noise_variance_(self):
        a = np.array([c.sn2 for c in self._cores])
        return float(a[0]) if len(a) == 1 else a

    @property
    def log_marginal_likelihood_(self) -> float:
        """Log marginal likelihood at the fitted hyperparameters (sum over outputs)."""
        return float(sum(c.lml_value for c in self._cores))

    def log_marginal_likelihood(self, theta=None, return_grad: bool = False):
        """LML (and gradient) at log-hyperparameters ``theta = (log l, log sf2[, log sn2])``.

        Single-kernel fits only; ``theta=None`` uses the fitted values.
        """
        if len(self._cores) != 1:
            raise ValueError("only available for a single shared kernel")
        c = self._cores[0]
        th = c.theta if theta is None else np.asarray(theta, dtype=float)
        return c.lml(th, grad=return_grad)

    # -- prediction ---------------------------------------------------------------------------
    def _shape(self, A):
        return A[:, 0] if self._was_1d else A

    def predict(self, U, return_std: bool = False, include_noise: bool = False):
        """Posterior mean (and std) at ``U``.  ``include_noise`` adds ``sn2`` (observation std)."""
        U = check_points(U, self.d_)
        mean = np.empty((U.shape[0], self.m_))
        var = np.empty_like(mean)
        for cols, c in zip(self._groups, self._cores, strict=True):
            mu, v = c.predict(U, return_std, include_noise)
            mean[:, cols] = mu + self.mean_[cols]
            if return_std:
                var[:, cols] = v[:, None]
        if not return_std:
            return self._shape(mean)
        return self._shape(mean), self._shape(np.sqrt(var))

    def gradient(self, U) -> np.ndarray:
        """Analytic gradient of the posterior mean: ``(n, d)`` for 1D ``Y``, else ``(n, m, d)``."""
        U = check_points(U, self.d_)
        g = np.empty((U.shape[0], self.m_, self.d_))
        for cols, c in zip(self._groups, self._cores, strict=True):
            g[:, cols, :] = c.gradient(U)
        return g[:, 0, :] if self._was_1d else g

    def loo_predict(self) -> tuple[np.ndarray, np.ndarray]:
        """Closed-form leave-one-out predictive mean and variance of ``y_i`` (Dubrule)."""
        res = np.empty_like(self._Y)
        var = np.empty_like(self._Y)
        for cols, c in zip(self._groups, self._cores, strict=True):
            r, v = c.loo()
            res[:, cols] = r
            var[:, cols] = v[:, None]
        return self._shape(self._Y - res), self._shape(var)

    def loo_residuals(self) -> np.ndarray:
        """Closed-form LOO residuals ``y_i - mu_{-i}(u_i) = [K^-1 (y-mu)]_i / [K^-1]_ii``."""
        res = np.empty_like(self._Y)
        for cols, c in zip(self._groups, self._cores, strict=True):
            res[:, cols] = c.loo()[0]
        return self._shape(res)
