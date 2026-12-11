"""P2 verification tests: variable-viscosity NS, SA-neg pointwise/Jacobian derivatives, MMS, and RANS NACA 0012."""

from __future__ import annotations

import numpy as np
import pytest

from ufe.config import MeshConfig, NumericsConfig, OutputConfig, PhysicsConfig, RunConfig, TurbulenceConfig
from ufe.fem import GeometryMap, Space
from ufe.mesh import rectangle
from ufe.physics import SAConstants, SAOperators, TaylorHoodOperators, sa_neg_pointwise
from ufe.runner import run
from ufe.solvers import SteadyNS


def test_sa_neg_pointwise_derivatives_vs_fd():
    """Verify exact analytic derivatives of SA-neg on both positive (clipped & unclipped) and negative branches."""
    c = SAConstants()
    nu = 1e-3
    # Include negative, small positive, moderate positive, large positive (r_lim), and high-d/low-omega cases
    nt = np.array([-5e-3, -1e-4, 2e-4, 3e-3, 1.5e-2, 5e-2, 0.2])
    omega = np.array([10.0, 2.0, 5.0, 15.0, 1.0, 20.0, 0.5])
    d = np.array([0.05, 0.1, 0.08, 0.04, 0.2, 0.03, 0.15])

    nu_t, dnut, diff, ddiff, react, dreact = sa_neg_pointwise(nt, nu, omega, d, c)
    # Check C^0 continuity across nt = 0
    eps0 = 1e-10
    p0 = sa_neg_pointwise(np.array([eps0]), nu, np.array([5.0]), np.array([0.1]), c)
    m0 = sa_neg_pointwise(np.array([-eps0]), nu, np.array([5.0]), np.array([0.1]), c)
    assert np.isclose(p0[0][0], m0[0][0], atol=1e-12)
    assert np.isclose(p0[2][0], m0[2][0], atol=1e-9)
    assert np.isclose(p0[4][0], m0[4][0], atol=1e-8)

    h = 1e-7 * np.maximum(np.abs(nt), nu)
    rp = sa_neg_pointwise(nt + h, nu, omega, d, c)
    rm = sa_neg_pointwise(nt - h, nu, omega, d, c)
    fd_nut = (rp[0] - rm[0]) / (2.0 * h)
    fd_diff = (rp[2] - rm[2]) / (2.0 * h)
    fd_react = (rp[4] - rm[4]) / (2.0 * h)

    assert np.allclose(dnut, fd_nut, rtol=1e-6, atol=1e-9)
    assert np.allclose(ddiff, fd_diff, rtol=1e-6, atol=1e-9)
    assert np.allclose(dreact, fd_react, rtol=1e-5, atol=1e-8)


@pytest.mark.parametrize("supg", [False, True])
def test_sa_operators_jacobian_vs_fd(supg):
    """Verify SAOperators exact Jacobian against central FD on a mixed-sign state."""
    mesh = rectangle(6, 6)
    geo = GeometryMap(mesh, 1)
    V, Q = Space(mesh, 2, geo), Space(mesh, 1, geo)
    sa = SAOperators(V, Q, wall_tags=("bottom", "top"), degree=5, supg=supg)
    rng = np.random.default_rng(7)
    U = rng.normal(scale=0.5, size=(V.ndof, 2))
    U[:, 0] += 1.0
    ux_q, uy_q, omega_q = sa.velocity_fields_at_q(U)
    nu = 1e-2
    # State crossing zero so both positive and negative SA-neg branches are active
    nt = rng.uniform(-0.02, 0.05, size=Q.ndof)
    # Fix tau so we test the exact frozen-tau Jacobian
    _, _, diff0, _, _, _ = sa_neg_pointwise(sa.os.val @ nt, nu, omega_q, sa.d_q, sa.constants)
    tau = sa._tau_supg(ux_q, uy_q, diff0) if supg else None

    R, J = sa.residual_and_jacobian(nt, ux_q, uy_q, omega_q, nu, need_jacobian=True, tau_override=tau)
    v = rng.normal(size=Q.ndof)
    h = 1e-7
    Rp, _ = sa.residual_and_jacobian(nt + h * v, ux_q, uy_q, omega_q, nu, need_jacobian=False, tau_override=tau)
    Rm, _ = sa.residual_and_jacobian(nt - h * v, ux_q, uy_q, omega_q, nu, need_jacobian=False, tau_override=tau)
    Jv_fd = (Rp - Rm) / (2.0 * h)
    Jv_an = J @ v
    rel = np.linalg.norm(Jv_an - Jv_fd) / max(np.linalg.norm(Jv_fd), 1e-12)
    assert rel < 1e-6, f"SA Jacobian mismatch (supg={supg}): rel={rel:.2e}"


def test_mms_variable_viscosity_ns_convergence():
    """MMS #1: Variable-viscosity symmetric-gradient NS converges at optimal P2/P1 orders (u ~ 3, p ~ 2)."""
    pi = np.pi

    def nu_fn(x):
        return 0.08 * (1.0 + 0.5 * np.sin(pi * x[:, 0]) * np.cos(pi * x[:, 1]))

    def dnu_fn(x):
        dnx = 0.04 * pi * np.cos(pi * x[:, 0]) * np.cos(pi * x[:, 1])
        dny = -0.04 * pi * np.sin(pi * x[:, 0]) * np.sin(pi * x[:, 1])
        return dnx, dny

    def u_exact(x, _t=0.0):
        xx, yy = x[:, 0], x[:, 1]
        return np.column_stack([np.sin(pi * xx) * np.cos(pi * yy), -np.cos(pi * xx) * np.sin(pi * yy)])

    def p_exact(x):
        return np.cos(pi * x[:, 0]) * np.cos(pi * x[:, 1])

    def rhs_fn(x):
        xx, yy = x[:, 0], x[:, 1]
        sx, cx = np.sin(pi * xx), np.cos(pi * xx)
        sy, cy = np.sin(pi * yy), np.cos(pi * yy)
        ux, uy = sx * cy, -cx * sy
        ux_x, ux_y = pi * cx * cy, -pi * sx * sy
        uy_x, uy_y = pi * sx * sy, -pi * cx * cy
        ux_xx, ux_yy = -(pi ** 2) * ux, -(pi ** 2) * ux
        uy_xx, uy_yy = -(pi ** 2) * uy, -(pi ** 2) * uy
        nu = nu_fn(x)
        dnx, dny = dnu_fn(x)
        # -div(2 nu S(u)) = -nu Laplacian(u) - 2 S(u) grad(nu)  (since div u = 0)
        visc_x = -nu * (ux_xx + ux_yy) - (2.0 * ux_x * dnx + (ux_y + uy_x) * dny)
        visc_y = -nu * (uy_xx + uy_yy) - ((ux_y + uy_x) * dnx + 2.0 * uy_y * dny)
        conv_x = ux * ux_x + uy * ux_y
        conv_y = ux * uy_x + uy * uy_y
        px = -pi * sx * cy
        py = -pi * cx * sy
        return np.column_stack([visc_x + conv_x + px, visc_y + conv_y + py])

    errs_u, errs_p = [], []
    for n in (4, 8):
        mesh = rectangle(n, n)
        geo = GeometryMap(mesh, 1)
        V, Q = Space(mesh, 2, geo), Space(mesh, 1, geo)
        ops = TaylorHoodOperators(V, Q, degree=6)
        bc = {t: u_exact for t in ("left", "right", "bottom", "top")}
        ns = SteadyNS(ops, nu=0.08, velocity_bc=bc, pin_pressure=True, degree_rhs=6)
        ns.set_nu_field(nu_fn(ops._ov.xq))
        r = ns.solve(f=rhs_fn, tol=1e-11, maxit=20)
        # L2 errors at quadrature points
        ov, oq = ops._ov, ops._oq
        eu = ov.val @ r.U - u_exact(ov.xq)
        errs_u.append(float(np.sqrt(np.sum(ov.wq * np.sum(eu * eu, axis=1)))))
        ep = oq.val @ r.p - p_exact(oq.xq)
        ep = ep - np.sum(oq.wq * ep) / np.sum(oq.wq)
        errs_p.append(float(np.sqrt(np.sum(oq.wq * ep * ep))))

    order_u = np.log2(errs_u[0] / errs_u[1])
    order_p = np.log2(errs_p[0] / errs_p[1])
    assert order_u > 2.8, f"variable-nu NS velocity L2 order {order_u:.2f} < 2.8"
    assert order_p > 1.8, f"variable-nu NS pressure L2 order {order_p:.2f} < 1.8"


def test_mms_sa_neg_convergence():
    """MMS #2: SA-neg PDE with exact solution crossing zero converges at optimal P1 order (~2.0)."""
    pi = np.pi
    c = SAConstants()
    nu = 1e-2

    def nt_exact(x):
        # Crosses zero inside [0, 1]^2 (exercises both positive and negative SA-neg branches)
        return 0.03 * np.sin(pi * x[:, 0]) * np.sin(2.0 * pi * x[:, 1])

    def nt_grad_lap(x):
        xx, yy = x[:, 0], x[:, 1]
        sx, cx = np.sin(pi * xx), np.cos(pi * xx)
        s2y, c2y = np.sin(2.0 * pi * yy), np.cos(2.0 * pi * yy)
        val = 0.03 * sx * s2y
        gx = 0.03 * pi * cx * s2y
        gy = 0.06 * pi * sx * c2y
        lap = -(pi ** 2 + 4.0 * pi ** 2) * val
        return val, gx, gy, lap

    errs = []
    for n in (6, 12):
        mesh = rectangle(n, n)
        geo = GeometryMap(mesh, 1)
        V, Q = Space(mesh, 2, geo), Space(mesh, 1, geo)
        sa = SAOperators(V, Q, wall_tags=("bottom", "top"), degree=5, constants=c, supg=False)
        # Constant velocity field (1, 0.2) and nonzero constant vorticity
        U = np.column_stack([np.ones(V.ndof), 0.2 * np.ones(V.ndof)])
        ux_q, uy_q, _ = sa.velocity_fields_at_q(U)
        omega_q = np.full_like(ux_q, 2.0)

        # Manufactured source f_q = u.grad(nt) - div(diff grad(nt)) - (cb2/sigma)|grad(nt)|^2 + react
        nt_q, gx, gy, lap = nt_grad_lap(sa.os.xq)
        _, _, diff, ddiff, react, _ = sa_neg_pointwise(nt_q, nu, omega_q, sa.d_q, c)
        grad2 = gx * gx + gy * gy
        f_q = ux_q * gx + uy_q * gy - (ddiff * grad2 + diff * lap) - (c.cb2 / c.sigma) * grad2 + react

        # Solve with Dirichlet BC = nt_exact on all boundaries
        B = Q.dofs_on(["left", "right", "bottom", "top"])
        free = np.ones(Q.ndof, bool)
        free[B] = False
        F = np.where(free)[0]
        nt_dof = np.zeros(Q.ndof)
        nt_dof[B] = nt_exact(Q.dof_coords[B])
        from ufe.linalg import factorize

        for _ in range(15):
            R, J = sa.residual_and_jacobian(nt_dof, ux_q, uy_q, omega_q, nu, f_q=f_q, need_jacobian=True)
            if np.linalg.norm(R[F]) < 1e-12:
                break
            nt_dof[F] += factorize(J[F][:, F]).solve(-R[F])
        assert np.linalg.norm(R[F]) < 1e-10
        err = sa.os.val @ nt_dof - nt_q
        errs.append(float(np.sqrt(np.sum(sa.wq * err * err))))

    order = np.log2(errs[0] / errs[1])
    assert order > 1.85, f"SA-neg P1 MMS L2 order {order:.2f} < 1.85 (errs={errs})"


def test_sa_neg_laminar_limit_and_turbulent_airfoil():
    """Laminar limit (chi_inf -> 0) recovers SteadyNS; turbulent SA-neg at Re_c=4000 converges with nu_t > 0."""
    # 1) Laminar limit at Re_c = 100, AoA = 4 deg
    base = RunConfig(
        case="airfoil_channel",
        mesh=MeshConfig(level="level0", geometry={"aoa": float(np.radians(4.0))}),
        physics=PhysicsConfig(nu=2e-3, Ubar=1.0, ramp=0.0),
        numerics=NumericsConfig(solver="steady", T=0.0),
    )
    r_lam = run(base)
    r_sa0 = run(base.replace(turbulence={"model": "sa_neg", "chi_inf": 1e-8}))
    assert r_lam.ok and r_sa0.ok, f"lam={r_lam.message}, sa0={r_sa0.message}"
    # Symmetric-gradient vs Laplacian natural outflow differs slightly (~0.6% on cl at level0)
    assert np.isclose(r_sa0.summary["cd"], r_lam.summary["cd"], rtol=1e-2)
    assert np.isclose(r_sa0.summary["cl"], r_lam.summary["cl"], rtol=1e-2)
    assert r_sa0.summary["nut_max_ratio"] < 1e-6

    # 2) Turbulent SA-neg NACA 0012 at Re_c = 4000, AoA = 4 deg
    cfg_turb = RunConfig(
        case="airfoil_channel",
        mesh=MeshConfig(level="level0", geometry={"aoa": float(np.radians(4.0))}),
        physics=PhysicsConfig(nu=5e-5, Ubar=1.0, ramp=0.0),
        numerics=NumericsConfig(solver="steady", T=0.0, rans_tol=1e-7, rans_maxit=60),
        outputs=OutputConfig(save_fields=True),
        turbulence=TurbulenceConfig(model="sa_neg", chi_inf=3.0),
    )
    r_t = run(cfg_turb)
    assert r_t.ok, r_t.message
    assert r_t.summary["cl"] > 0.1
    assert r_t.summary["cd"] > 0.01
    assert r_t.summary["nut_max_ratio"] > 0.05
    assert "nu_t" in r_t.fields
    assert np.all(r_t.fields["nu_t"] >= 0.0)
