"""Natural-parameter continuation of steady solutions in the viscosity (equivalently in Re at fixed data).

* :func:`reach`: from a viscosity ``nu0`` where Newton converges (e.g. Re = 20) to ``nu_target``, by geometric steps
  in ``nu``, each warm-started from the previous solution; a failed step is halved (in ``log nu``), a cheap one grows
  the next.  This is the last globalisation stage of :meth:`SteadyNS.solve`.
* :func:`branch`: the steady branch over a given list of viscosities (e.g. for stability sweeps).

Both leave ``solver.nu`` as they found it.  The probe (``benchmarks/s3_probe.py``) saw no fold on the cylinder branch
up to Re = 80, so pseudo-arclength continuation is not implemented.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ufe.solvers.steady import SteadyNS, SteadyResult
from ufe.status import SolverFailure, Status

__all__ = ["reach", "branch"]


def reach(solver: SteadyNS, nu_target: float, nu0: float, f=None, x0: np.ndarray | None = None, ratio: float = 1.5,
          max_ratio: float = 2.0, max_halvings: int = 8, **newton_kw) -> tuple[SteadyResult, list[tuple[float, int]]]:
    """Steady solution at ``nu_target`` reached by continuation from ``nu0``; returns it and the path
    ``[(nu, newton iterations), ...]``.  Raises ``SolverFailure(NO_CONVERGENCE)`` when a step cannot be completed
    after ``max_halvings`` halvings."""
    nu_orig = solver.nu
    path: list[tuple[float, int]] = []
    try:
        solver.set_nu(nu0)
        r = solver.solve(f, method="newton", x0=x0, continuation_nu0=None, **newton_kw)
        path.append((nu0, r.iterations))
        lnu, lt = np.log(nu0), np.log(nu_target)
        step, halvings = np.log(ratio), 0
        while abs(lnu - lt) > 1e-14:
            ln_next = lt if abs(lt - lnu) <= step else lnu + np.sign(lt - lnu) * step
            solver.set_nu(float(np.exp(ln_next)) if ln_next != lt else nu_target)
            try:
                r_next = solver.solve(f, method="newton", x0=r.x, continuation_nu0=None, fallback=False,
                                      **newton_kw)
            except SolverFailure as e:
                halvings += 1
                if halvings > max_halvings:
                    raise SolverFailure(Status.NO_CONVERGENCE, f"continuation stalled at nu = {np.exp(lnu):.4g} "
                                        f"(target {nu_target:.4g}): {e.message}") from e
                step /= 2
                continue
            r, lnu, halvings = r_next, ln_next, 0
            path.append((solver.nu, r.iterations))
            if r.iterations <= 4:
                step = min(step * 1.5, np.log(max_ratio))
        return r, path
    finally:
        solver.set_nu(nu_orig)


def branch(solver: SteadyNS, nus: Sequence[float], f=None, x0: np.ndarray | None = None,
           **solve_kw) -> list[SteadyResult]:
    """Steady solutions at the viscosities ``nus`` (in the given order), each warm-started from the previous one."""
    nu_orig, out, x = solver.nu, [], x0
    try:
        for nu in nus:
            solver.set_nu(nu)
            r = solver.solve(f, method="newton", x0=x, **solve_kw)
            out.append(r)
            x = r.x
        return out
    finally:
        solver.set_nu(nu_orig)
