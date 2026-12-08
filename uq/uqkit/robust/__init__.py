"""Robust optimisation under uncertainty (U6): risk measures, SAA, surrogate SAA, Bayesian opt.

Typical use::

    prob = RobustProblem(model, objective=Objective("cd", CVaR(0.9)),
                         constraints=[Constraint("re_lam1", Quantile(0.95), "<=", 0.0)])
    xi = UncertainSample.sobol(prob, 64, seed=0)          # common random numbers
    res = saa_solve(prob, xi, out_of_sample=UncertainSample.rqmc(prob, 256, R=8, seed=1))
    print(res)

Design variables are optimised in their unit cube; DESIGN / UNCERTAIN roles of the
``ParamSpace`` define the split (see :mod:`uqkit.robust.problem`).
"""

from uqkit.robust.bo import BayesOptResult, bayes_opt, expected_improvement
from uqkit.robust.paths import SurrogateRiskEstimate, surrogate_risk
from uqkit.robust.problem import (
    Constraint,
    Objective,
    RobustEvaluationError,
    RobustProblem,
    UncertainSample,
)
from uqkit.robust.result import RiskEstimate, RobustResult
from uqkit.robust.risk import (
    CVaR,
    ExceedProb,
    Mean,
    MeanStd,
    Quantile,
    RiskMeasure,
    risk_from_config,
)
from uqkit.robust.saa import evaluate_risk, saa_solve, tradeoff_sweep
from uqkit.robust.surrogate_saa import (
    SurrogateSAAResult,
    WarpedSurrogate,
    surrogate_saa,
    warp_mask,
)

__all__ = [
    "BayesOptResult", "CVaR", "Constraint", "ExceedProb", "Mean", "MeanStd", "Objective",
    "Quantile", "RiskEstimate", "RiskMeasure", "RobustEvaluationError", "RobustProblem",
    "RobustResult", "SurrogateRiskEstimate", "SurrogateSAAResult", "UncertainSample",
    "WarpedSurrogate", "bayes_opt", "evaluate_risk", "expected_improvement", "risk_from_config",
    "saa_solve", "surrogate_risk", "surrogate_saa", "tradeoff_sweep", "warp_mask",
]
