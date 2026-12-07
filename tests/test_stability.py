"""S3c: linear stability of the steady branch (spec docs/specs/S3_SPEC.md §6, criteria c1-c3), level 0."""

import numpy as np
import pytest

from ufe.cases.cylinder_channel import setup
from ufe.solvers.continuation import branch
from ufe.solvers.stability import RESIDUAL_TOL, leading_eigenpairs


@pytest.fixture(scope="module")
def states(steady_l0):
    """Steady states at Re = 45 and 55 (Ubar = 0.2, D = 0.1)."""
    return dict(zip((45, 55), branch(steady_l0.solver, [0.02 / 45, 0.02 / 55]), strict=True))


@pytest.fixture(scope="module")
def single(steady_l0, states):
    """Leading eigenpairs from the onset shift only."""
    return {Re: leading_eigenpairs(steady_l0.solver, r, n_eig=2, shifts=(1j * steady_l0.omega_guess,))
            for Re, r in states.items()}


def test_eigenpairs_residuals_and_shift_independence(steady_l0, states, single):                  # c1
    full = leading_eigenpairs(steady_l0.solver, states[45], n_eig=4, shifts=steady_l0.default_shifts())
    assert np.all(full.residuals <= RESIDUAL_TOL), full.residuals
    assert abs(full.leading - single[45].leading) <= 1e-8 * abs(full.leading)
    assert np.all(np.diff(full.values.real) <= 0) and np.all(full.values.imag >= 0)


def test_sign_of_leading_eigenvalue(single):                                                       # c3
    l45, l55 = single[45].leading, single[55].leading
    assert l45.real < 0 < l55.real, (l45, l55)
    assert single[45].stable and not single[55].stable
    for lam in (l45, l55):
        assert 3.3 <= lam.imag <= 3.4, lam


def test_scale_invariance(dfg2d1, steady_l0, single):                                              # c2
    S1 = setup(dfg2d1.replace(physics={"Ubar": 1.0, "nu": 0.1 / 45}))
    ep = leading_eigenpairs(S1.solver, S1.solver.solve(), n_eig=2, shifts=(1j * S1.omega_guess,))
    assert abs(ep.leading - 5 * single[45].leading) <= 1e-7 * abs(ep.leading), (ep.leading, single[45].leading)


def test_jacobian_uses_the_viscosity_of_the_state(steady_l0, states):
    """A stored state is linearised with its own viscosity, whatever the solver's current one."""
    s = steady_l0.solver
    nu0 = s.nu
    assert nu0 != states[55].nu
    J = s.jacobian_at(states[55])
    s.set_nu(states[55].nu)
    try:
        assert abs(J - s.jacobian(states[55].x)).max() == 0
    finally:
        s.set_nu(nu0)
