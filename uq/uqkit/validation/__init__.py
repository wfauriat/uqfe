"""Validation of surrogates: cross-validation drivers and metrics."""

from uqkit.validation.cv import CVResult, holdout, kfold, loo
from uqkit.validation.metrics import (
    calibration_curve,
    coverage,
    crps_gaussian,
    field_errors,
    nrmse,
    q2,
    rmse,
)

__all__ = ["CVResult", "calibration_curve", "coverage", "crps_gaussian", "field_errors",
           "holdout", "kfold", "loo", "nrmse", "q2", "rmse"]
