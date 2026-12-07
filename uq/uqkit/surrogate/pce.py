"""Polynomial chaos expansion (own implementation) in unit-cube coordinates.

Inputs ``u in [0,1]^d`` are mapped per dimension to the germ ``xi`` of an orthonormal family:

* ``"legendre"``: ``xi = 2u - 1`` (uniform on [-1,1]),  ``psi_n = sqrt(2n+1) P_n(xi)``,
  ``(n+1) P_{n+1} = (2n+1) xi P_n - n P_{n-1}``.
* ``"hermite"``:  ``xi = Phi^{-1}(u)`` (standard normal), ``psi_n = He_n(xi)/sqrt(n!)``,
  ``He_{n+1} = xi He_n - n He_{n-1}``.

The model is ``Y(u) = sum_alpha c_alpha Psi_alpha(u)``, ``Psi_alpha = prod_i psi_{alpha_i}(xi_i)``,
with index set ``{alpha : (sum_i alpha_i^q)^(1/q) <= p}`` (``q = 1``: total degree;
``q < 1``: hyperbolic truncation).  Orthonormality gives analytically

    mean = c_0,  Var = sum_{alpha != 0} c_alpha^2,
    S_i  = sum_{alpha: supp = {i}} c_alpha^2 / Var,   ST_i = sum_{alpha_i > 0} c_alpha^2 / Var.

Fit: ``method="ls"`` (ordinary least squares), ``"omp"`` (orthogonal matching pursuit) or
``"lars"`` (least-angle-regression ordering); for the sparse methods the active-set size is
chosen by the closed-form LOO error ``e_i / (1 - h_ii)`` of the OLS refit on each active set
(hybrid LARS, Blatman & Sudret 2011).  The constant term is always kept.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.special import ndtri

from uqkit.surrogate._common import check_fit_inputs, check_points

__all__ = ["PolynomialChaos", "multi_indices"]


def multi_indices(d: int, degree: int, q: float = 1.0) -> np.ndarray:
    """All ``alpha in N^d`` with ``(sum alpha_i^q)^(1/q) <= degree``, sorted by total degree."""
    if not 0.0 < q <= 1.0:
        raise ValueError("q must be in (0, 1]")
    out: list[tuple[int, ...]] = []
    cap = degree**q + 1e-9

    def rec(prefix: tuple[int, ...], used: float):
        if len(prefix) == d:
            out.append(prefix)
            return
        for a in range(degree + 1):
            u = used + (a**q if a else 0.0)
            if u > cap:
                break
            rec((*prefix, a), u)

    rec((), 0.0)
    A = np.array(out, dtype=int)
    order = np.lexsort(tuple(A[:, ::-1].T) + (A.sum(1),))
    return A[order]


def _germ(U: np.ndarray, bases: Sequence[str]):
    """Germ ``xi`` and its derivative ``dxi/du`` per column."""
    xi = np.empty_like(U)
    dxi = np.empty_like(U)
    for k, b in enumerate(bases):
        if b == "legendre":
            xi[:, k], dxi[:, k] = 2.0 * U[:, k] - 1.0, 2.0
        else:
            x = ndtri(np.clip(U[:, k], 1e-16, 1 - 1e-16))
            xi[:, k] = x
            dxi[:, k] = np.sqrt(2.0 * np.pi) * np.exp(0.5 * x * x)
    return xi, dxi


def _univariate(x: np.ndarray, basis: str, nmax: int):
    """Orthonormal polynomials and derivatives, each ``(len(x), nmax + 1)``."""
    n = x.shape[0]
    P = np.zeros((n, nmax + 1))
    D = np.zeros((n, nmax + 1))
    P[:, 0] = 1.0
    if basis == "legendre":
        if nmax >= 1:
            P[:, 1], D[:, 1] = x, 1.0
        for k in range(1, nmax):
            P[:, k + 1] = ((2 * k + 1) * x * P[:, k] - k * P[:, k - 1]) / (k + 1)
            D[:, k + 1] = D[:, k - 1] + (2 * k + 1) * P[:, k]
        nrm = np.sqrt(2.0 * np.arange(nmax + 1) + 1.0)
    else:
        if nmax >= 1:
            P[:, 1], D[:, 1] = x, 1.0
        for k in range(1, nmax):
            P[:, k + 1] = x * P[:, k] - k * P[:, k - 1]
            D[:, k + 1] = (k + 1) * P[:, k]
        f = np.cumprod(np.r_[1.0, np.arange(1, nmax + 1)])
        nrm = 1.0 / np.sqrt(f)
    return P * nrm, D * nrm


def _ols_loo(Phi: np.ndarray, y: np.ndarray):
    """OLS coefficients and closed-form LOO residuals (``e_i / (1 - h_ii)``)."""
    Q, R = np.linalg.qr(Phi)
    c = np.linalg.lstsq(R, Q.T @ y, rcond=None)[0] if Phi.shape[1] else np.zeros(0)
    h = np.sum(Q * Q, axis=1)
    e = y - Phi @ c
    return c, e / np.maximum(1.0 - h, 1e-12)


def _lars_order(X: np.ndarray, y: np.ndarray, kmax: int) -> list[int]:
    """Order in which unit-norm columns ``X`` enter least angle regression for target ``y``."""
    n, p = X.shape
    r = y.copy()
    active: list[int] = []
    sgn: list[float] = []
    for _ in range(min(kmax, p)):
        c = X.T @ r
        ca = np.abs(c)
        ca[active] = -1.0
        j = int(np.argmax(ca))
        if ca[j] < 1e-12 * max(1.0, np.abs(y).max()):
            break
        active.append(j)
        sgn.append(np.sign(c[j]))
        Xa = X[:, active] * np.array(sgn)
        G = Xa.T @ Xa
        gi1 = np.linalg.solve(G + 1e-12 * np.eye(len(active)), np.ones(len(active)))
        Aa = 1.0 / np.sqrt(gi1.sum())
        w = Aa * gi1
        u = Xa @ w
        a = X.T @ u
        C = np.abs(c[j])
        rest = np.setdiff1d(np.arange(p), active)
        if rest.size == 0:
            break
        with np.errstate(divide="ignore", invalid="ignore"):
            g1 = (C - c[rest]) / (Aa - a[rest])
            g2 = (C + c[rest]) / (Aa + a[rest])
        cand = np.r_[g1, g2]
        cand = cand[np.isfinite(cand) & (cand > 1e-14)]
        gamma = cand.min() if cand.size else C / Aa
        r = r - gamma * u
    return active


def _omp_order(X: np.ndarray, y: np.ndarray, kmax: int, c0: np.ndarray) -> list[int]:
    """Greedy orthogonal matching pursuit on centred unit-norm columns (const. always fitted)."""
    active: list[int] = []
    r = y.copy()
    for _ in range(min(kmax, X.shape[1])):
        s = np.abs(X.T @ r)
        s[active] = -1.0
        j = int(np.argmax(s))
        if s[j] < 1e-12 * max(1.0, np.abs(y).max()):
            break
        active.append(j)
        Phi = np.column_stack([c0, X[:, active]])
        c = np.linalg.lstsq(Phi, y, rcond=None)[0]
        r = y - Phi @ c
    return active


class PolynomialChaos:
    """Orthonormal PCE surrogate with analytic moments and Sobol indices.

    Parameters
    ----------
    degree : int, or a sequence of ints (the one with smallest LOO error is kept).
    basis : ``"legendre"``, ``"hermite"`` or one of these per input dimension.
    q : hyperbolic truncation exponent (1 = total degree).
    method : ``"ls"``, ``"omp"`` or ``"lars"``.
    max_terms : cap on the number of selected non-constant terms (sparse methods; default
        ``n // 2``).
    """

    def __init__(self, degree: int | Sequence[int] = 3, basis: str | Sequence[str] = "legendre",
                 q: float = 1.0, method: str = "ls", max_terms: int | None = None):
        if method not in ("ls", "omp", "lars"):
            raise ValueError("method must be 'ls', 'omp' or 'lars'")
        self.degree, self.basis, self.q, self.method = degree, basis, q, method
        self.max_terms = max_terms

    # -- fitting ------------------------------------------------------------------------------
    def _bases(self, d: int) -> list[str]:
        b = [self.basis] * d if isinstance(self.basis, str) else list(self.basis)
        if len(b) != d or any(x not in ("legendre", "hermite") for x in b):
            raise ValueError("basis must be 'legendre'/'hermite' (one per dimension)")
        return b

    def _design(self, U: np.ndarray, alphas: np.ndarray) -> np.ndarray:
        xi, _ = _germ(U, self.bases_)
        nmax = int(alphas.max()) if alphas.size else 0
        Phi = np.ones((U.shape[0], alphas.shape[0]))
        for k in range(self.d_):
            P, _ = _univariate(xi[:, k], self.bases_[k], nmax)
            Phi *= P[:, alphas[:, k]]
        return Phi

    def _fit_one(self, Phi: np.ndarray, y: np.ndarray):
        """Coefficients (full length) and LOO-MSE for one output."""
        P = Phi.shape[1]
        if self.method == "ls":
            c, e = _ols_loo(Phi, y)
            return c, float(np.mean(e**2)), e, np.arange(P)
        n = Phi.shape[0]
        kmax = self.max_terms if self.max_terms is not None else n // 2
        kmax = max(1, min(kmax, n - 2, P - 1))
        c0 = Phi[:, 0]
        # centre the other columns (and y) w.r.t. the constant term, unit-normalise
        X = Phi[:, 1:] - (c0 @ Phi[:, 1:]) / (c0 @ c0) * c0[:, None]
        nrm = np.linalg.norm(X, axis=0)
        ok = nrm > 1e-10 * max(1.0, nrm.max())
        X = np.where(ok, X / np.where(ok, nrm, 1.0), 0.0)
        yc = y - (c0 @ y) / (c0 @ c0) * c0
        order = (_lars_order(X, yc, kmax) if self.method == "lars"
                 else _omp_order(X, yc, kmax, c0))
        trials = []
        best_mse, since = np.inf, 0
        for k in range(0, len(order) + 1):
            cols = np.r_[0, 1 + np.array(order[:k], dtype=int)].astype(int)
            c, e = _ols_loo(Phi[:, cols], y)
            mse = float(np.mean(e**2))
            trials.append((mse, cols, c, e))
            since = 0 if mse < best_mse else since + 1
            best_mse = min(best_mse, mse)
            if since >= 15:  # LOO error has stopped improving along the path
                break
        # smallest model within a negligible tolerance of the best LOO error
        tol = 1e-12 * float(np.mean(y**2)) + 1e-300
        best = next(t for t in trials if t[0] <= best_mse + tol)
        mse, cols, c, e = best
        full = np.zeros(P)
        full[cols] = c
        return full, mse, e, cols

    def fit(self, U, Y, noise=None) -> PolynomialChaos:
        """Fit by (sparse) least squares.  ``noise`` is ignored (unweighted regression)."""
        U, Y, self._was_1d, _ = check_fit_inputs(U, Y, noise)
        self.d_ = U.shape[1]
        self.bases_ = self._bases(self.d_)
        degs = [int(self.degree)] if np.isscalar(self.degree) else [int(p) for p in self.degree]
        best = None
        for p in degs:
            alphas = multi_indices(self.d_, p, self.q)
            Phi = self._design(U, alphas)
            fits = [self._fit_one(Phi, Y[:, j]) for j in range(Y.shape[1])]
            score = sum(f[1] for f in fits)
            if best is None or score < best[0]:
                best = (score, p, alphas, fits)
        _, self.degree_, self.alphas_, fits = best
        self.coef_ = np.column_stack([f[0] for f in fits])
        self.loo_mse_ = np.array([f[1] for f in fits])
        self._loo = np.column_stack([f[2] for f in fits])
        self.n_terms_ = np.array([np.count_nonzero(self.coef_[:, j]) for j in range(Y.shape[1])])
        self.m_ = Y.shape[1]
        return self

    # -- prediction ---------------------------------------------------------------------------
    def _shape(self, A):
        return A[:, 0] if self._was_1d else A

    def predict(self, U, return_std: bool = False):
        """Surrogate mean.  ``return_std`` is unsupported (a PCE has no predictive variance)."""
        if return_std:
            raise ValueError("PolynomialChaos has no predictive std; use a GP for that")
        U = check_points(U, self.d_)
        return self._shape(self._design(U, self.alphas_) @ self.coef_)

    def gradient(self, U) -> np.ndarray:
        """Analytic gradient wrt ``u``: ``(n, d)`` for 1D ``Y``, else ``(n, m, d)``."""
        U = check_points(U, self.d_)
        xi, dxi = _germ(U, self.bases_)
        nmax = int(self.alphas_.max())
        P, D = [], []
        for k in range(self.d_):
            p, dd = _univariate(xi[:, k], self.bases_[k], nmax)
            P.append(p[:, self.alphas_[:, k]])
            D.append(dd[:, self.alphas_[:, k]] * dxi[:, k:k + 1])
        out = np.empty((U.shape[0], self.m_, self.d_))
        for k in range(self.d_):
            Phi = np.ones((U.shape[0], self.alphas_.shape[0]))
            for j in range(self.d_):
                Phi *= D[j] if j == k else P[j]
            out[:, :, k] = Phi @ self.coef_
        return out[:, 0, :] if self._was_1d else out

    def loo_residuals(self) -> np.ndarray:
        """Closed-form LOO residuals ``e_i/(1-h_ii)`` of the OLS fit on the selected terms."""
        return self._shape(self._loo)

    # -- analytic statistics ------------------------------------------------------------------
    def moments(self) -> dict[str, np.ndarray | float]:
        """``{"mean": c_0, "variance": sum_{alpha != 0} c_alpha^2}`` under the input law."""
        c = self.coef_
        mean, var = c[0].copy(), np.sum(c[1:] ** 2, axis=0)
        if self._was_1d:
            return {"mean": float(mean[0]), "variance": float(var[0])}
        return {"mean": mean, "variance": var}

    def sobol(self) -> dict[str, np.ndarray]:
        """First-order ``S1`` and total ``ST`` Sobol indices, shape ``(d,)`` (``(m, d)``)."""
        a, c2 = self.alphas_, self.coef_**2
        var = np.sum(c2[1:], axis=0)
        s1 = np.zeros((self.m_, self.d_))
        st = np.zeros((self.m_, self.d_))
        nz = (a > 0)
        for i in range(self.d_):
            only = nz[:, i] & (nz.sum(1) == 1)
            s1[:, i] = c2[only].sum(0) / var
            st[:, i] = c2[nz[:, i]].sum(0) / var
        if self._was_1d:
            return {"S1": s1[0], "ST": st[0]}
        return {"S1": s1, "ST": st}

    def support(self, output: int = 0) -> np.ndarray:
        """Multi-indices with non-zero coefficient for one output."""
        return self.alphas_[self.coef_[:, output] != 0]
