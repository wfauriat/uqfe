"""Forward parametric sensitivities of steady solutions (S3b): implicit-function theorem on ``R_F(x(θ); θ) = 0``.

With ``x_B = g(θ)`` on the Dirichlet dofs and ``J`` the Jacobian at the converged state::

    J_FF dx_F/dθ = -(∂R_F/∂θ + J_FB dg_B/dθ),     dx_B/dθ = dg_B/dθ

One factorisation of ``J_FF`` at the converged state (kept on the result) and one back-solve per parameter, whatever
the number of outputs.  Each parameter is described by ``(∂R/∂θ or None, dg_B/dθ (len(B), 2) or None)``; case families
supply these (``cylinder_channel``: ν, Ubar, tilt).  Adjoint sensitivities would use ``factor.solve(b, trans="T")``.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from ufe.solvers.steady import SteadyNS, SteadyResult

__all__ = ["ParamDerivative", "state_sensitivities", "force_sensitivities"]

ParamDerivative = tuple[np.ndarray | None, np.ndarray | None]


def state_sensitivities(solver: SteadyNS, res: SteadyResult,
                        params: Mapping[str, ParamDerivative]) -> dict[str, np.ndarray]:
    """``{θ: dx/dθ}`` (full vectors ``(u_x, u_y, p)``) at the converged state ``res``."""
    if not params:
        return {}
    lu = solver.factor_at(res)
    J, F = solver.jacobian_at(res), solver.free
    lifts, rhs = {}, []
    for name, (dR, dg) in params.items():
        xb = solver.lift(np.zeros((len(solver.B), 2)) if dg is None else np.asarray(dg, float))
        r = -(J @ xb)[F]
        if dR is not None:
            r = r - np.asarray(dR, float)[F]
        lifts[name] = xb
        rhs.append(r)
    X = lu.solve(np.column_stack(rhs))                     # one back-solve per parameter (multi right-hand side)
    out = {}
    for j, name in enumerate(params):
        dx = lifts[name].copy()
        dx[F] = X[:, j]
        out[name] = dx
    return out


def force_sensitivities(solver: SteadyNS, res: SteadyResult, dx: np.ndarray, dR: np.ndarray | None,
                        tag: str) -> np.ndarray:
    """``dF/dθ`` of the variational force on ``tag``: ``F = -Σ_cyl R`` ⇒ ``dF = -Σ_cyl (J dx + ∂R/∂θ)``."""
    c = solver._force_rows[tag]
    d = solver.jacobian_at(res) @ dx
    if dR is not None:
        d = d + dR
    return -np.array([d[c].sum(), d[solver.nd + c].sum()])
