"""Risk measures on weighted samples (the SAA building block of robust optimisation).

A risk measure maps loss samples ``J (..., N)`` with weights ``w (N,)`` (``sum w = 1``) to
``rho (...)`` along the last axis.  Losses: larger is worse (``sense="max"`` objectives are negated
by the caller).  Every measure also returns ``weight_grad(J, w) = d rho / d J_j`` (almost
everywhere), so ``d rho / dx = sum_j (d rho / d J_j) dJ_j/dx`` for any output gradient.

* ``Mean``                ``E J``
* ``MeanStd(kappa)``      ``E J + kappa sd J`` (population sd under the weights, no Bessel factor)
* ``Quantile(alpha)``     VaR: smallest ``J_(k)`` whose cumulative weight reaches ``alpha``
* ``CVaR(alpha)``         Rockafellar-Uryasev ``min_t t + E (J - t)_+ / (1 - alpha)``; exact
                          discrete value ``VaR + E (J - VaR)_+ / (1 - alpha)``.
                          ``smoothing = eps > 0`` replaces ``(.)_+`` by
                          ``eps log(1 + exp(./eps))`` (absolute width, in units of J) and
                          minimises over ``t`` exactly (smooth in J).
* ``ExceedProb(t)``       ``P(J > t)``; ``smoothing = eps > 0`` uses a logistic step of width eps.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.special import expit

__all__ = ["RiskMeasure", "Mean", "MeanStd", "Quantile", "CVaR", "ExceedProb",
           "risk_from_config"]

_TIE = 1e-12  # tolerance on cumulative weights (floating-point sums of 1/N)


def _prep(J, w) -> tuple[np.ndarray, np.ndarray]:
    J = np.asarray(J, dtype=float)
    N = J.shape[-1]
    if w is None:
        w = np.full(N, 1.0 / N)
    w = np.asarray(w, dtype=float)
    if w.shape != (N,) or np.any(w < 0) or not abs(w.sum() - 1.0) < 1e-9:
        raise ValueError("weights must be (N,), non-negative and sum to 1")
    return J, w


def _var_index(J: np.ndarray, w: np.ndarray, alpha: float) -> np.ndarray:
    """Index (into the last axis of J) of the alpha-VaR atom, shape ``J.shape[:-1]``."""
    order = np.argsort(J, axis=-1, kind="stable")
    cw = np.cumsum(w[order], axis=-1)
    k = np.argmax(cw >= alpha - _TIE, axis=-1)
    return np.take_along_axis(order, k[..., None], axis=-1)[..., 0]


class RiskMeasure:
    """Base class: subclasses implement ``value`` and ``weight_grad``."""

    smooth: bool = True

    def value(self, J, w=None) -> np.ndarray:
        raise NotImplementedError

    def weight_grad(self, J, w=None) -> np.ndarray:
        raise NotImplementedError

    def __call__(self, J, w=None) -> np.ndarray:
        return self.value(J, w)

    def config(self) -> dict[str, Any]:
        return {"type": type(self).__name__, **self.__dict__}


@dataclass(frozen=True)
class Mean(RiskMeasure):
    """Expected loss."""

    def value(self, J, w=None):
        J, w = _prep(J, w)
        return J @ w

    def weight_grad(self, J, w=None):
        J, w = _prep(J, w)
        return np.broadcast_to(w, J.shape).copy()

    def config(self):
        return {"type": "Mean"}


@dataclass(frozen=True)
class MeanStd(RiskMeasure):
    """``E J + kappa sd J`` (weighted population standard deviation)."""

    kappa: float = 1.0

    def _ms(self, J, w):
        m = J @ w
        s = np.sqrt(np.maximum(((J - m[..., None]) ** 2) @ w, 0.0))
        return m, s

    def value(self, J, w=None):
        J, w = _prep(J, w)
        m, s = self._ms(J, w)
        return m + self.kappa * s

    def weight_grad(self, J, w=None):
        J, w = _prep(J, w)
        m, s = self._ms(J, w)
        safe = np.where(s > 0, s, 1.0)[..., None]
        dev = np.where(s[..., None] > 0, (J - m[..., None]) / safe, 0.0)
        return w * (1.0 + self.kappa * dev)

    def config(self):
        return {"type": "MeanStd", "kappa": self.kappa}


@dataclass(frozen=True)
class Quantile(RiskMeasure):
    """Value-at-risk ``inf {t : P(J <= t) >= alpha}`` (non-smooth; subgradient one-hot)."""

    alpha: float = 0.9
    smooth = False

    def __post_init__(self):
        if not 0 < self.alpha < 1:
            raise ValueError("alpha must be in (0, 1)")

    def value(self, J, w=None):
        J, w = _prep(J, w)
        k = _var_index(J, w, self.alpha)
        return np.take_along_axis(J, k[..., None], axis=-1)[..., 0]

    def weight_grad(self, J, w=None):
        J, w = _prep(J, w)
        k = _var_index(J, w, self.alpha)
        g = np.zeros_like(J)
        np.put_along_axis(g, k[..., None], 1.0, axis=-1)
        return g

    def config(self):
        return {"type": "Quantile", "alpha": self.alpha}


@dataclass(frozen=True)
class CVaR(RiskMeasure):
    """Conditional value-at-risk (upper tail of the loss), optionally softplus-smoothed."""

    alpha: float = 0.9
    smoothing: float = 0.0

    def __post_init__(self):
        if not 0 < self.alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        if not self.smoothing >= 0:
            raise ValueError("smoothing must be >= 0")

    @property
    def smooth(self) -> bool:  # type: ignore[override]
        return self.smoothing > 0

    def _t_smooth(self, J, w):
        """Minimiser t of t + E sp_eps(J - t)/(1-a): solves E sigmoid((J-t)/eps) = 1 - a."""
        eps, target = self.smoothing, 1.0 - self.alpha
        lo = J.min(axis=-1) - 40 * eps
        hi = J.max(axis=-1) + 40 * eps
        for _ in range(200):  # bisection on a monotone function (vectorised)
            mid = 0.5 * (lo + hi)
            f = expit((J - mid[..., None]) / eps) @ w - target
            lo = np.where(f > 0, mid, lo)
            hi = np.where(f > 0, hi, mid)
            if np.all(hi - lo <= 1e-14 * (1 + np.abs(mid))):
                break
        return 0.5 * (lo + hi)

    def value(self, J, w=None):
        J, w = _prep(J, w)
        if self.smoothing > 0:
            t = self._t_smooth(J, w)
            z = (J - t[..., None]) / self.smoothing
            sp = self.smoothing * np.logaddexp(0.0, z)
            return t + (sp @ w) / (1 - self.alpha)
        k = _var_index(J, w, self.alpha)
        t = np.take_along_axis(J, k[..., None], axis=-1)[..., 0]
        return t + (np.maximum(J - t[..., None], 0.0) @ w) / (1 - self.alpha)

    def weight_grad(self, J, w=None):
        J, w = _prep(J, w)
        if self.smoothing > 0:  # envelope theorem: t is optimal
            t = self._t_smooth(J, w)
            return w * expit((J - t[..., None]) / self.smoothing) / (1 - self.alpha)
        k = _var_index(J, w, self.alpha)
        t = np.take_along_axis(J, k[..., None], axis=-1)
        above = J > t
        g = w * above / (1 - self.alpha)
        atom = 1.0 - (above * w).sum(axis=-1) / (1 - self.alpha)  # fractional VaR atom
        np.put_along_axis(g, k[..., None], atom[..., None], axis=-1)
        return g

    def config(self):
        return {"type": "CVaR", "alpha": self.alpha, "smoothing": self.smoothing}


@dataclass(frozen=True)
class ExceedProb(RiskMeasure):
    """``P(J > threshold)``; with ``smoothing = eps`` a logistic step ``sigmoid((J - t)/eps)``."""

    threshold: float = 0.0
    smoothing: float = 0.0

    @property
    def smooth(self) -> bool:  # type: ignore[override]
        return self.smoothing > 0

    def value(self, J, w=None):
        J, w = _prep(J, w)
        if self.smoothing > 0:
            return expit((J - self.threshold) / self.smoothing) @ w
        return (J > self.threshold) @ w

    def weight_grad(self, J, w=None):
        J, w = _prep(J, w)
        if self.smoothing > 0:
            s = expit((J - self.threshold) / self.smoothing)
            return w * s * (1 - s) / self.smoothing
        return np.zeros_like(J)

    def config(self):
        return {"type": "ExceedProb", "threshold": self.threshold, "smoothing": self.smoothing}


_REGISTRY = {"Mean": Mean, "MeanStd": MeanStd, "Quantile": Quantile, "CVaR": CVaR,
             "ExceedProb": ExceedProb}


def risk_from_config(cfg: dict[str, Any]) -> RiskMeasure:
    """Inverse of ``RiskMeasure.config()``."""
    cfg = dict(cfg)
    return _REGISTRY[cfg.pop("type")](**cfg)
