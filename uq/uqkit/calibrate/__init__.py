"""Bayesian calibration: forward maps, noise models, posterior engines and diagnostics.

Typical use::

    fwd = ForwardMap(model, operator=H)                    # theta (CALIBRATE) -> observations
    lp = LogPosterior(fwd, y, NoiseModel.iid(0.05))        # prior from ParamSpace
    post = tempered_smc(lp)                                # or laplace / hmc / ensemble_sampler ...
    print(post)

All engines sample in unconstrained z-coordinates (see :mod:`uqkit.calibrate.target`) and return
a :class:`Posterior` with physical samples.
"""

from uqkit.calibrate.diagnostics import (
    autocorrelation,
    effective_sample_size,
    integrated_autocorr_time,
    posterior_predictive,
    sbc,
    sbc_problem,
    split_rhat,
)
from uqkit.calibrate.eki import eki, es_mda
from uqkit.calibrate.forward import (
    ForwardMap,
    InverseCrimeError,
    ObservationOperator,
    is_inverse_crime,
    synthetic_data,
)
from uqkit.calibrate.mcmc import adaptive_metropolis, ensemble_sampler, hmc
from uqkit.calibrate.noise import NoiseModel
from uqkit.calibrate.optim import laplace, map_estimate
from uqkit.calibrate.result import Posterior
from uqkit.calibrate.smc import tempered_smc
from uqkit.calibrate.target import FunctionTarget, LogPosterior, Target

__all__ = [
    "ForwardMap", "FunctionTarget", "InverseCrimeError", "LogPosterior", "NoiseModel",
    "ObservationOperator", "Posterior", "Target", "adaptive_metropolis", "autocorrelation",
    "effective_sample_size", "ensemble_sampler", "eki", "es_mda", "hmc",
    "integrated_autocorr_time", "is_inverse_crime", "laplace", "map_estimate",
    "posterior_predictive", "sbc", "sbc_problem", "split_rhat", "synthetic_data",
    "tempered_smc",
]
