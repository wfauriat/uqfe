"""S3b: forward parametric sensitivities (spec docs/specs/S3_SPEC.md §6, criteria b1-b4), level 0, Re = 20."""

import numpy as np
import pytest

from ufe.cases.cylinder_channel import geometry, inflow_profile, recirculation_length
from ufe.qoi import force_coefficients

PARAMS = ("nu", "Ubar", "tilt")


@pytest.fixture(scope="module")
def sens(steady_l0, steady_l0_solution):
    dq, dxs = steady_l0.qoi_sensitivities(steady_l0_solution, PARAMS)
    return dq, dxs


def _solve_at(S, x0, nu, Ubar, tilt):
    """QoIs and state of the shared set-up at perturbed parameters (restores the solver afterwards)."""
    s, g = S.solver, geometry(S.cfg.mesh)
    nu0, inflow0 = s.nu, s.velocity_bc["inflow"]
    try:
        s.set_nu(nu)
        s.velocity_bc["inflow"] = inflow_profile(g, Ubar, tilt, ramp=0.0)
        r = s.solve(x0=x0, tol=1e-12)
    finally:
        s.set_nu(nu0)
        s.velocity_bc["inflow"] = inflow0
    cd, cl = force_coefficients(r.forces["cylinder"], Ubar, S.D)
    pp = S.probes @ r.p
    return dict(cd=cd, cl=cl, dp=pp[0] - pp[1], La=recirculation_length(S.V, r.U, g)), r.x


@pytest.mark.parametrize("param", PARAMS)
def test_qoi_and_field_sensitivities_match_fd(steady_l0, steady_l0_solution, sens, param):         # b1, b2
    S, x0 = steady_l0, steady_l0_solution.x
    base = dict(nu=S.cfg.physics.nu, Ubar=S.cfg.physics.Ubar, tilt=S.cfg.physics.tilt)
    h = 1e-4 * base[param] if base[param] else 1e-4
    plus, xp = _solve_at(S, x0, **{**base, param: base[param] + h})
    minus, xm = _solve_at(S, x0, **{**base, param: base[param] - h})
    dq, dxs = sens
    for q in ("cd", "cl", "dp", "La"):
        fd = (plus[q] - minus[q]) / (2 * h)
        tol = 1e-4 if q == "La" else 1e-5
        assert abs(dq[f"d{q}_d{param}"] - fd) <= tol * abs(fd), (q, dq[f"d{q}_d{param}"], fd)
    nd, M = S.solver.nd, S.ops.M2
    du_fd = ((xp - xm) / (2 * h))[:2 * nd].reshape(2, nd)
    du = dxs[param][:2 * nd].reshape(2, nd)
    l2 = lambda v: np.sqrt(sum(c @ (M @ c) for c in v))  # noqa: E731
    assert l2(du - du_fd) / l2(du_fd) < 1e-5


def test_cost_one_factorisation_and_one_solve_per_parameter(steady_l0, dfg2d1):                    # b3
    from ufe.solvers.sensitivity import state_sensitivities

    s = steady_l0.solver
    r = s.solve()
    n0 = s.n_factorizations
    state_sensitivities(s, r, steady_l0.param_derivatives(r, PARAMS))
    assert s.n_factorizations == n0 + 1 and r.factor.n_solves == len(PARAMS)


def test_dimensional_analysis_identity(steady_l0_solution, sens, steady_l0):                       # b4
    dq, _ = sens
    nu, U = steady_l0.cfg.physics.nu, steady_l0.cfg.physics.Ubar
    q = steady_l0.qoi(steady_l0_solution.forces, steady_l0_solution.p)
    for k in ("cd", "cl", "La"):          # C_D, C_L and L_a / D depend on Re = U D / nu only
        a, b = nu * dq[f"d{k}_dnu"], U * dq[f"d{k}_dUbar"]
        assert abs(a + b) <= 1e-7 * abs(a), (k, a, b)
    a, b = nu * dq["ddp_dnu"], U * dq["ddp_dUbar"]              # Δp / U^2 depends on Re only
    assert abs(a + b - 2 * q["dp"]) <= 1e-8 * abs(2 * q["dp"])
