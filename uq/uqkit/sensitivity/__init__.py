"""Global sensitivity analysis on the unit cube: Morris, Sobol (MC and PCE-analytic), HSIC,
active subspaces and field-valued Sobol maps.

Every method takes a ``Model`` (``uqkit.core``), a ``Surrogate`` or a plain callable
``f(U) -> Y`` on ``U in [0,1]^d`` and works in unit-cube coordinates (indices of independent
inputs are invariant under the per-input transform to physical values).  Failed runs are
excluded and counted; results are small frozen dataclasses with ``to_dict()``.
"""

from uqkit.sensitivity._adapters import ModelFunction, as_function
from uqkit.sensitivity.active import (
    ActiveSubspaceResult,
    active_subspace,
    finite_difference_gradient,
)
from uqkit.sensitivity.field import (
    FieldSobolResult,
    field_sobol,
    field_sobol_from_blocks,
    field_sobol_from_dataset,
    field_sobol_from_samples,
)
from uqkit.sensitivity.hsic import HSICResult, hsic
from uqkit.sensitivity.morris import MorrisResult, morris
from uqkit.sensitivity.sobol import (
    SobolConvergence,
    SobolResult,
    pce_sobol,
    sobol,
    sobol_convergence,
    sobol_from_blocks,
    sobol_from_dataset,
    sobol_from_samples,
)

__all__ = [
    "ActiveSubspaceResult", "FieldSobolResult", "HSICResult", "ModelFunction", "MorrisResult",
    "SobolConvergence", "SobolResult", "active_subspace", "as_function", "field_sobol",
    "field_sobol_from_blocks", "field_sobol_from_dataset", "field_sobol_from_samples",
    "finite_difference_gradient", "hsic", "morris", "pce_sobol", "sobol", "sobol_convergence",
    "sobol_from_blocks", "sobol_from_dataset", "sobol_from_samples",
]
