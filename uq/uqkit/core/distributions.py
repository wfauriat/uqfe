"""One-dimensional marginal distributions with unit-cube transforms.

Every distribution provides ``ppf`` (inverse CDF, ``[0,1] -> support``), ``cdf``, ``logpdf`` and
``to_config`` / :func:`distribution_from_config`.  ``Discrete`` is a finite distribution on numeric
levels (categorical variables are coded as numbers); its ``cdf`` is a step function, so the
canonical unit coordinate of a level is the *midpoint* of its CDF interval (see DECISIONS.md D3).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np
from scipy import special, stats

__all__ = [
    "Distribution",
    "Uniform",
    "Normal",
    "TruncNormal",
    "LogNormal",
    "Beta",
    "Discrete",
    "distribution_from_config",
]

_EPS = 1e-16  # unit-coordinate clip for unbounded supports (avoids +-inf)


@runtime_checkable
class Distribution(Protocol):
    """Protocol of a 1D marginal."""

    def ppf(self, u: np.ndarray) -> np.ndarray: ...
    def cdf(self, x: np.ndarray) -> np.ndarray: ...
    def logpdf(self, x: np.ndarray) -> np.ndarray: ...
    def to_config(self) -> dict[str, Any]: ...


def _clip_unbounded(u: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(u, dtype=float), _EPS, 1.0 - _EPS)


@dataclass(frozen=True)
class Uniform:
    """Uniform on ``[a, b]``."""

    a: float
    b: float

    def __post_init__(self) -> None:
        if not self.b > self.a:
            raise ValueError("Uniform requires b > a")

    def ppf(self, u):
        u = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
        return self.a + (self.b - self.a) * u

    def cdf(self, x):
        return np.clip((np.asarray(x, dtype=float) - self.a) / (self.b - self.a), 0.0, 1.0)

    def logpdf(self, x):
        x = np.asarray(x, dtype=float)
        inside = (x >= self.a) & (x <= self.b)
        return np.where(inside, -np.log(self.b - self.a), -np.inf)

    def to_config(self):
        return {"type": "Uniform", "a": self.a, "b": self.b}


@dataclass(frozen=True)
class Normal:
    """Normal with mean ``mu`` and standard deviation ``sigma``."""

    mu: float
    sigma: float

    def __post_init__(self) -> None:
        if not self.sigma > 0:
            raise ValueError("Normal requires sigma > 0")

    def ppf(self, u):
        return self.mu + self.sigma * special.ndtri(_clip_unbounded(u))

    def cdf(self, x):
        return special.ndtr((np.asarray(x, dtype=float) - self.mu) / self.sigma)

    def logpdf(self, x):
        z = (np.asarray(x, dtype=float) - self.mu) / self.sigma
        return -0.5 * z * z - np.log(self.sigma) - 0.5 * np.log(2.0 * np.pi)

    def to_config(self):
        return {"type": "Normal", "mu": self.mu, "sigma": self.sigma}


@dataclass(frozen=True)
class TruncNormal:
    """Normal(``mu``, ``sigma``) truncated to ``[low, high]`` (bounds may be +-inf)."""

    mu: float
    sigma: float
    low: float
    high: float

    def __post_init__(self) -> None:
        if not self.sigma > 0 or not self.high > self.low:
            raise ValueError("TruncNormal requires sigma > 0 and high > low")

    def _d(self):
        return stats.truncnorm((self.low - self.mu) / self.sigma,
                               (self.high - self.mu) / self.sigma, loc=self.mu, scale=self.sigma)

    def ppf(self, u):
        return np.clip(self._d().ppf(np.clip(np.asarray(u, dtype=float), 0.0, 1.0)),
                       self.low, self.high)

    def cdf(self, x):
        return self._d().cdf(np.asarray(x, dtype=float))

    def logpdf(self, x):
        return self._d().logpdf(np.asarray(x, dtype=float))

    def to_config(self):
        return {"type": "TruncNormal", "mu": self.mu, "sigma": self.sigma,
                "low": self.low, "high": self.high}


@dataclass(frozen=True)
class LogNormal:
    """``exp(N(mu, sigma))``: ``mu`` and ``sigma`` are those of the *logarithm*."""

    mu: float
    sigma: float

    def __post_init__(self) -> None:
        if not self.sigma > 0:
            raise ValueError("LogNormal requires sigma > 0")

    def ppf(self, u):
        return np.exp(self.mu + self.sigma * special.ndtri(_clip_unbounded(u)))

    def cdf(self, x):
        x = np.asarray(x, dtype=float)
        with np.errstate(divide="ignore"):
            return np.where(x > 0, special.ndtr((np.log(np.maximum(x, 1e-300)) - self.mu)
                                                / self.sigma), 0.0)

    def logpdf(self, x):
        x = np.asarray(x, dtype=float)
        lx = np.log(np.maximum(x, 1e-300))
        z = (lx - self.mu) / self.sigma
        return np.where(x > 0, -0.5 * z * z - lx - np.log(self.sigma) - 0.5 * np.log(2 * np.pi),
                        -np.inf)

    def to_config(self):
        return {"type": "LogNormal", "mu": self.mu, "sigma": self.sigma}


@dataclass(frozen=True)
class Beta:
    """Beta(``a``, ``b``) rescaled to ``[low, high]`` (default ``[0, 1]``)."""

    a: float
    b: float
    low: float = 0.0
    high: float = 1.0

    def __post_init__(self) -> None:
        if not (self.a > 0 and self.b > 0 and self.high > self.low):
            raise ValueError("Beta requires a, b > 0 and high > low")

    def ppf(self, u):
        u = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
        return self.low + (self.high - self.low) * special.betaincinv(self.a, self.b, u)

    def cdf(self, x):
        z = np.clip((np.asarray(x, dtype=float) - self.low) / (self.high - self.low), 0.0, 1.0)
        return special.betainc(self.a, self.b, z)

    def logpdf(self, x):
        x = np.asarray(x, dtype=float)
        z = (x - self.low) / (self.high - self.low)
        inside = (z > 0) & (z < 1)
        zz = np.where(inside, z, 0.5)
        lp = ((self.a - 1) * np.log(zz) + (self.b - 1) * np.log1p(-zz)
              - special.betaln(self.a, self.b) - np.log(self.high - self.low))
        return np.where(inside, lp, -np.inf)

    def to_config(self):
        return {"type": "Beta", "a": self.a, "b": self.b, "low": self.low, "high": self.high}


@dataclass(frozen=True)
class Discrete:
    """Finite distribution on numeric ``levels`` with probabilities ``probs`` (default uniform).

    ``ppf(u)`` returns the first level whose cumulative probability exceeds ``u`` (so ``u`` in
    ``[cum_{i-1}, cum_i)`` maps to level ``i``).  ``cdf(x)`` is the right-continuous step CDF.
    :meth:`unit_midpoint` gives the canonical unit coordinate of a level (interval midpoint),
    which satisfies ``ppf(unit_midpoint(x)) == x`` exactly.
    """

    levels: tuple[float, ...]
    probs: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        lv = np.asarray(self.levels, dtype=float)
        if lv.ndim != 1 or lv.size < 1 or np.unique(lv).size != lv.size:
            raise ValueError("Discrete levels must be a non-empty 1D set of distinct numbers")
        order = np.argsort(lv)
        lv = lv[order]
        p = np.full(lv.size, 1.0 / lv.size) if self.probs is None else \
            np.asarray(self.probs, dtype=float)[order]
        if p.shape != lv.shape or np.any(p <= 0):
            raise ValueError("Discrete probs must be positive and match levels")
        p = p / p.sum()
        object.__setattr__(self, "levels", tuple(float(v) for v in lv))
        object.__setattr__(self, "probs", tuple(float(v) for v in p))

    @property
    def _lv(self) -> np.ndarray:
        return np.asarray(self.levels)

    @property
    def _cum(self) -> np.ndarray:
        c = np.cumsum(np.asarray(self.probs))
        c[-1] = 1.0
        return c

    def ppf(self, u):
        u = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
        idx = np.minimum(np.searchsorted(self._cum, u, side="right"), len(self.levels) - 1)
        return self._lv[idx]

    def cdf(self, x):
        x = np.asarray(x, dtype=float)
        idx = np.searchsorted(self._lv, x, side="right")  # number of levels <= x
        cum0 = np.concatenate([[0.0], self._cum])
        return cum0[idx]

    def _index(self, x) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        idx = np.clip(np.searchsorted(self._lv, x), 0, len(self.levels) - 1)
        match = np.isclose(self._lv[idx], x, rtol=1e-12, atol=1e-12)
        return np.where(match, idx, -1)

    def unit_midpoint(self, x):
        """Canonical unit coordinate (interval midpoint) of level(s) ``x``; error if not a level."""
        idx = self._index(x)
        if np.any(idx < 0):
            raise ValueError("value is not a level of this Discrete distribution")
        cum0 = np.concatenate([[0.0], self._cum])
        return 0.5 * (cum0[idx] + cum0[idx + 1])

    def logpdf(self, x):
        """Log probability mass (``-inf`` off the levels)."""
        idx = self._index(x)
        lp = np.log(np.asarray(self.probs))
        return np.where(idx >= 0, lp[np.maximum(idx, 0)], -np.inf)

    def to_config(self):
        return {"type": "Discrete", "levels": list(self.levels), "probs": list(self.probs)}


_REGISTRY = {c.__name__: c for c in (Uniform, Normal, TruncNormal, LogNormal, Beta, Discrete)}


def distribution_from_config(cfg: dict[str, Any]) -> Distribution:
    """Rebuild a distribution from ``to_config()`` output."""
    cfg = dict(cfg)
    cls = _REGISTRY[cfg.pop("type")]
    if cls is Discrete:
        return Discrete(tuple(cfg["levels"]), tuple(cfg["probs"]))
    return cls(**cfg)
