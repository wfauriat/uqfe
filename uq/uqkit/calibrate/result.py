"""Common result type of all calibration engines."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = ["Posterior"]


@dataclass
class Posterior:
    """Posterior approximation returned by every engine.

    Attributes
    ----------
    samples : ``(N, dim)`` physical parameters (CALIBRATE theta, then ``noise_scale`` if the
        noise scale is estimated), in the column order of ``names``.
    samples_z : ``(N, dim)`` the same draws in the sampler's z-coordinates.
    weights : ``None`` (equally weighted) or ``(N,)`` normalised importance weights.
    logp : ``(N,)`` unnormalised z-space log target density at the samples (NaN if not computed).
    log_evidence : estimate of ``log p(y)`` or ``None`` if the engine does not provide one.
    chains : ``(n_chains, n_iter, dim)`` physical draws kept as chains (MCMC engines) or ``None``.
    diagnostics : engine-specific dict (acceptance rates, step sizes, tempering schedule, ...).
    """

    samples: np.ndarray
    samples_z: np.ndarray
    names: list[str]
    engine: str
    weights: np.ndarray | None = None
    logp: np.ndarray | None = None
    log_evidence: float | None = None
    chains: np.ndarray | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def _w(self) -> np.ndarray:
        n = self.samples.shape[0]
        return np.full(n, 1.0 / n) if self.weights is None else self.weights / self.weights.sum()

    def mean(self) -> np.ndarray:
        """Weighted posterior mean of the physical parameters."""
        return self._w() @ self.samples

    def cov(self) -> np.ndarray:
        """Weighted posterior covariance (``(dim, dim)``)."""
        w = self._w()
        D = self.samples - w @ self.samples
        return (D * w[:, None]).T @ D / (1.0 - np.sum(w**2)) if self.samples.shape[0] > 1 \
            else np.zeros((self.samples.shape[1],) * 2)

    def std(self) -> np.ndarray:
        return np.sqrt(np.diag(self.cov()))

    def quantile(self, q) -> np.ndarray:
        """Weighted quantiles per parameter, shape ``(len(q), dim)``."""
        q = np.atleast_1d(np.asarray(q, dtype=float))
        w = self._w()
        out = np.empty((q.size, self.samples.shape[1]))
        for j in range(self.samples.shape[1]):
            o = np.argsort(self.samples[:, j])
            c = np.cumsum(w[o]) - 0.5 * w[o]
            out[:, j] = np.interp(q, c, self.samples[o, j])
        return out

    @property
    def ess(self) -> float:
        """Kish effective sample size of the weights (``N`` if unweighted)."""
        w = self._w()
        return float(1.0 / np.sum(w**2))

    def resample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """``n`` equally weighted physical draws (multinomial resampling when weighted)."""
        idx = rng.choice(self.samples.shape[0], size=n, p=self._w()) if self.weights is not None \
            else rng.integers(0, self.samples.shape[0], size=n)
        return self.samples[idx]

    def summary(self) -> dict[str, Any]:
        """Per-parameter mean/sd/quantiles (+ split R-hat and ESS for chain-based engines)."""
        from uqkit.calibrate.diagnostics import effective_sample_size, split_rhat

        m, s = self.mean(), self.std()
        qs = self.quantile([0.05, 0.5, 0.95])
        rh = ess = None
        if self.chains is not None and self.chains.shape[1] >= 8:
            rh = np.atleast_1d(split_rhat(self.chains))
            ess = np.atleast_1d(effective_sample_size(self.chains))
        else:
            if "rhat" in self.diagnostics and self.diagnostics["rhat"] is not None:
                rh = np.atleast_1d(self.diagnostics["rhat"])
            if "ess" in self.diagnostics and self.diagnostics["ess"] is not None:
                ess = np.atleast_1d(self.diagnostics["ess"])
        params = {}
        for j, n in enumerate(self.names):
            e = {"mean": float(m[j]), "sd": float(s[j]), "q05": float(qs[0, j]),
                 "q50": float(qs[1, j]), "q95": float(qs[2, j])}
            if rh is not None and j < rh.size:
                e["rhat"] = float(rh[j])
            if ess is not None and j < ess.size:
                e["ess"] = float(ess[j])
            params[n] = e
        return {"engine": self.engine, "n_samples": int(self.samples.shape[0]),
                "ess_weights": self.ess, "log_evidence": self.log_evidence, "params": params,
                "diagnostics": {k: v for k, v in self.diagnostics.items()
                                if np.isscalar(v) or isinstance(v, str)}}

    def __str__(self) -> str:
        s = self.summary()
        lines = [f"Posterior[{s['engine']}] n={s['n_samples']} logZ={s['log_evidence']}"]
        for n, e in s["params"].items():
            extra = f" rhat={e['rhat']:.3f} ess={e['ess']:.0f}" if "rhat" in e else ""
            lines.append(f"  {n:>12s}: {e['mean']:+.4g} +- {e['sd']:.3g} "
                         f"[{e['q05']:.4g}, {e['q95']:.4g}]{extra}")
        return "\n".join(lines)
