"""Shared helpers of the engines."""

from __future__ import annotations

import numpy as np

from uqkit.calibrate.diagnostics import effective_sample_size, split_rhat
from uqkit.calibrate.result import Posterior
from uqkit.calibrate.target import Target


def rng_of(seed) -> np.random.Generator:
    return seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)


def initial_points(target: Target, n: int, x0, rng: np.random.Generator,
                   tries: int = 100) -> np.ndarray:
    """``n`` starting points with finite density: ``x0`` (``(dim,)`` or ``(n, dim)``) or prior."""
    if x0 is not None:
        X = np.atleast_2d(np.asarray(x0, dtype=float))
        X = np.repeat(X, n, axis=0) if X.shape[0] == 1 else X
        if X.shape != (n, target.dim):
            raise ValueError(f"x0 must have shape ({n}, {target.dim}) or ({target.dim},)")
        if not np.all(np.isfinite(target.logpdf_z(X))):
            raise ValueError("x0 has zero posterior density")
        return X.copy()
    X = target.sample_prior_z(n, rng)
    for _ in range(tries):
        bad = ~np.isfinite(target.logpdf_z(X))
        if not bad.any():
            return X
        X[bad] = target.sample_prior_z(int(bad.sum()), rng)
    raise RuntimeError("could not find starting points with finite posterior density")


def posterior_from_chains(target: Target, Zc: np.ndarray, logp: np.ndarray, engine: str,
                          diagnostics: dict, weights=None, with_chains: bool = True) -> Posterior:
    """Build a ``Posterior`` from z-chains ``(m, n, dim)`` and their log densities ``(m, n)``."""
    m, n, d = Zc.shape
    Zf = Zc.reshape(-1, d)
    phys = target.to_physical(Zf)
    chains = phys.reshape(m, n, -1)
    if n >= 8:
        diagnostics = dict(diagnostics)
        diagnostics["rhat"] = np.atleast_1d(split_rhat(chains)) if m > 1 or n >= 8 else None
        diagnostics["ess"] = np.atleast_1d(effective_sample_size(chains))
    return Posterior(samples=phys, samples_z=Zf, names=list(target.names), engine=engine,
                     weights=weights, logp=logp.reshape(-1),
                     chains=chains if with_chains else None, diagnostics=diagnostics)
