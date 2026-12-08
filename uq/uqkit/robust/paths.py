"""Surrogate (epistemic) uncertainty of the SAA risk from joint GP posterior paths (U6b, part 1).

For a problem evaluated on surrogates (``RobustProblem({"J": gp, ...})``) the SAA risk at a design
``x`` is a nonlinear functional of the surrogate over the ``N`` joint points ``(u_x, u_xi_j)``.
Its uncertainty needs the **joint** posterior over those points (CVaR looks at a correlated tail),
not per-point standard deviations: draw ``S`` paths ``J^(s) ~ N(mu, Sigma)`` per output with
``gp.sample_paths``, apply each term's risk measure to each path, summarise.

What the interval covers: the SAA risk of the *true* model on the *same* sample ``xi`` (surrogate
error only).  The sampling error of ``xi`` itself is a separate term (``evaluate_risk`` on the
true model, or RQMC replicates).  Outputs are sampled independently of each other (one GP each).

``independent=True`` draws each point independently from its marginal (diagonal covariance); it
exists to show why the joint draw is needed (it understates the spread of tail measures).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from uqkit.core.hashing import to_jsonable
from uqkit.robust.problem import RobustProblem, UncertainSample

__all__ = ["SurrogateRiskEstimate", "surrogate_risk"]


@dataclass(frozen=True)
class SurrogateRiskEstimate:
    """Risk under surrogate uncertainty at one design (loss-signed, like ``RobustProblem.risks``).

    ``plugin``: risk of the posterior mean; ``mean`` / ``std`` / ``ci``: over the paths;
    ``constraints*`` likewise per constraint (``(K,)`` / ``(K, 2)``); ``p_feasible``: fraction of
    paths satisfying every constraint; ``paths``: the path risks ``(S, 1 + K)``.
    """

    plugin: float
    mean: float
    std: float
    ci: tuple[float, float]
    constraints_plugin: np.ndarray
    constraints_mean: np.ndarray
    constraints_ci: np.ndarray
    p_feasible: float
    level: float
    n_paths: int
    N: int
    independent: bool
    paths: np.ndarray = field(repr=False)

    def to_dict(self) -> dict[str, Any]:
        d = {k: getattr(self, k) for k in self.__dataclass_fields__ if k != "paths"}
        return to_jsonable(d, inline_arrays=True)


def surrogate_risk(prob: RobustProblem, x, xi: UncertainSample, n_paths: int = 64,
                   level: float = 0.9, seed: int = 0, independent: bool = False
                   ) -> SurrogateRiskEstimate:
    """Distribution of the SAA risks at the physical design ``x`` induced by the surrogates.

    Every surrogate of ``prob`` must offer ``predict(U, return_cov=True)`` (``GaussianProcess``)
    or ``sample_paths``.  ``xi`` must not be replicated (use one RQMC replicate).
    """
    if prob.kind != "surrogates":
        raise ValueError("surrogate_risk needs a problem built on {output: surrogate}")
    if xi.groups is not None:
        raise ValueError("use a single (non-replicated) uncertain sample")
    if xi.d != prob.d_xi:
        raise ValueError("xi dimension does not match the problem")
    u = np.atleast_1d(prob.to_unit_x(x)).astype(float)
    Uj = prob.joint_points(u[None], xi)
    rng = np.random.default_rng(seed)
    T = len(prob.terms)
    draws = np.empty((n_paths, xi.N, T))
    plug = np.empty((xi.N, T))
    for i, name in enumerate(prob.output_names):
        sur = prob.model[name]
        mu, cov = sur.predict(Uj, return_cov=True)
        mu = np.asarray(mu, dtype=float).reshape(xi.N)
        cov = np.asarray(cov, dtype=float)
        if cov.ndim != 2:
            raise ValueError(f"surrogate for {name!r} must be single-output")
        plug[:, i] = mu
        z = rng.standard_normal((n_paths, xi.N))
        if independent:
            draws[:, :, i] = mu + z * np.sqrt(np.clip(np.diag(cov), 0, None))
        else:
            from uqkit.surrogate.gp import _sqrt_psd

            draws[:, :, i] = mu + z @ _sqrt_psd(cov).T
    signs = np.array([t.sign for t in prob.terms])
    draws *= signs
    plug *= signs
    R = np.column_stack([t.risk.value(draws[:, :, i], xi.w) for i, t in enumerate(prob.terms)])
    r_plug = np.array([t.risk.value(plug[:, i], xi.w) for i, t in enumerate(prob.terms)])
    a = 1 - level
    ci = np.quantile(R, [a / 2, 1 - a / 2], axis=0).T            # (T, 2)
    feas = (np.all(prob.margins(R[:, 1:]) >= 0, axis=1) if prob.K
            else np.ones(n_paths, dtype=bool))
    return SurrogateRiskEstimate(
        plugin=float(r_plug[0]), mean=float(R[:, 0].mean()), std=float(R[:, 0].std(ddof=1)),
        ci=(float(ci[0, 0]), float(ci[0, 1])), constraints_plugin=r_plug[1:],
        constraints_mean=R[:, 1:].mean(0), constraints_ci=ci[1:], p_feasible=float(feas.mean()),
        level=level, n_paths=n_paths, N=xi.N, independent=independent, paths=R)
