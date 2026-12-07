"""Verification ladder (PLAN §8, S2-S3): manufactured and exact solutions with measured convergence orders.

    python -m ufe.verification [--quick] [--out docs/verification]

Each study returns a list of rows ``dict(h, ndof, errors...)``; ``orders(rows, key)`` gives the observed orders
``log(e_i / e_{i+1}) / log(h_i / h_{i+1})``.  The tests in ``tests/test_verification.py`` assert the expected orders.
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import scipy.linalg as sla
import scipy.sparse.linalg as spla

from ufe.fem import GeometryMap, Space, form
from ufe.mesh import Mesh, annulus, rectangle
from ufe.physics import TaylorHoodOperators
from ufe.solvers import IPCS, SteadyNS

__all__ = ["orders", "poisson_mms", "stokes_mms", "infsup", "kovasznay", "taylor_green", "hopf_growth", "main"]

PI = np.pi


def orders(rows, key, hkey="h"):
    e = np.array([r[key] for r in rows])
    h = np.array([r[hkey] for r in rows])
    return np.log(e[:-1] / e[1:]) / np.log(h[:-1] / h[1:])


def _h(mesh: Mesh) -> float:
    return float(mesh.h_cells().max())


# ----------------------------------------------------------------------------------------------- Poisson
def _poisson_solve(S: Space, f, g, degree=8):
    o = S.ops(degree)
    K = form(o.dx, o.dx, o.wq) + form(o.dy, o.dy, o.wq)
    b = o.val.T @ (o.wq * f(o.xq))
    bd = S.dofs_on(S.mesh.tags)
    u = np.zeros(S.ndof)
    u[bd] = g(S.dof_coords[bd])
    free = np.setdiff1d(np.arange(S.ndof), bd)
    u[free] = spla.spsolve(K[free][:, free].tocsc(), b[free] - K[free][:, bd] @ u[bd])
    return u


def _u_sin(x):
    return np.sin(PI * x[:, 0]) * np.cos(PI * x[:, 1]) + 0.5 * x[:, 0] * x[:, 1]


def _f_sin(x):
    return 2 * PI ** 2 * np.sin(PI * x[:, 0]) * np.cos(PI * x[:, 1])


def _g_sin(x):
    return np.column_stack([PI * np.cos(PI * x[:, 0]) * np.cos(PI * x[:, 1]) + 0.5 * x[:, 1],
                            -PI * np.sin(PI * x[:, 0]) * np.sin(PI * x[:, 1]) + 0.5 * x[:, 0]])


A0, A1 = 0.25, 1.0          # r0^2, r1^2 of the annulus


def _u_ann(x):
    s = x[:, 0] ** 2 + x[:, 1] ** 2
    return (s - A0) * (A1 - s) * (1 + 0.5 * x[:, 0])


def _f_ann(x):
    s, h = x[:, 0] ** 2 + x[:, 1] ** 2, 1 + 0.5 * x[:, 0]
    return -(h * (-16 * s + 4 * (A0 + A1)) + (A0 + A1 - 2 * s) * 2 * x[:, 0])


def _g_ann(x):
    s, h = x[:, 0] ** 2 + x[:, 1] ** 2, 1 + 0.5 * x[:, 0]
    g = (s - A0) * (A1 - s)
    return np.column_stack([h * (A0 + A1 - 2 * s) * 2 * x[:, 0] + 0.5 * g, h * (A0 + A1 - 2 * s) * 2 * x[:, 1]])


def poisson_mms(domain="square", k=2, geometry=1, ns=(4, 8, 16, 32)):
    """-Δu = f.  'square' (jittered): exact Dirichlet data at the boundary nodes.  'annulus' (curved boundary):
    the *physical* condition u = 0 on both circles, exact solution vanishing there; with straight chords this
    solves a problem on a slightly different domain (geometry error), as no-slip on the cylinder does."""
    rows = []
    for n in ns:
        if domain == "square":
            m = rectangle(n, n, jitter=0.15)
            S = Space(m, k, geometry)
            u = _poisson_solve(S, _f_sin, _u_sin)
            ue, ge = _u_sin, _g_sin
        else:
            m = annulus(max(n // 4, 1), 4 * n, np.sqrt(A0), np.sqrt(A1))
            S = Space(m, k, geometry)
            u = _poisson_solve(S, _f_ann, lambda x: np.zeros(len(x)))
            ue, ge = _u_ann, _g_ann
        rows.append(dict(n=n, h=_h(m), ndof=S.ndof, L2=S.l2_error(u, ue), H1=S.h1_error(u, ge)))
    return rows


# ----------------------------------------------------------------------------------------------- Stokes / NS
def _th(m: Mesh, geometry=1):
    geo = GeometryMap(m, geometry)
    return TaylorHoodOperators(Space(m, 2, geo), Space(m, 1, geo))


def _p_error(Q: Space, p, p_exact, degree=8):
    o = Q.ops(degree)
    area = o.wq.sum()
    ph = p - (o.wq @ (o.val @ p)) / area
    pe_mean = (o.wq @ p_exact(o.xq)) / area
    return Q.l2_error(ph, lambda x: p_exact(x) - pe_mean, degree)


def _stokes_exact():
    def u(x):
        return np.column_stack([PI * np.sin(PI * x[:, 0]) * np.cos(PI * x[:, 1]),
                                -PI * np.cos(PI * x[:, 0]) * np.sin(PI * x[:, 1])])

    def gu(x):  # (n, 2 comps, 2 derivs)
        a, b = PI * x[:, 0], PI * x[:, 1]
        return np.stack([np.stack([PI ** 2 * np.cos(a) * np.cos(b), -PI ** 2 * np.sin(a) * np.sin(b)], -1),
                         np.stack([PI ** 2 * np.sin(a) * np.sin(b), -PI ** 2 * np.cos(a) * np.cos(b)], -1)], 1)

    def p(x):
        return np.cos(PI * x[:, 0]) * np.sin(PI * x[:, 1])

    def f(x, nu=1.0):
        gp = np.column_stack([-PI * np.sin(PI * x[:, 0]) * np.sin(PI * x[:, 1]),
                              PI * np.cos(PI * x[:, 0]) * np.cos(PI * x[:, 1])])
        return 2 * nu * PI ** 2 * u(x) + gp

    return u, gu, p, f


def stokes_mms(ns=(4, 8, 16, 32)):
    """Stokes (nu = 1) on the jittered unit square, Taylor-Hood: velocity L2 ~ h^3, H1 ~ h^2, pressure L2 ~ h^2."""
    u, gu, p, f = _stokes_exact()
    rows = []
    for n in ns:
        m = rectangle(n, n, jitter=0.15)
        ops = _th(m)
        s = SteadyNS(ops, 1.0, {t: (lambda x, t_, u=u: u(x)) for t in m.tags}, pin_pressure=True)
        r = s.solve(f=f, nonlinear=False)
        rows.append(dict(n=n, h=_h(m), ndof=2 * ops.nd + ops.nv, uL2=ops.V.l2_error(r.U, u),
                         uH1=ops.V.h1_error(r.U, gu), pL2=_p_error(ops.Q, r.p, p)))
    return rows


def infsup(ns=(4, 8, 12, 16), kv=2):
    """Discrete inf-sup constant ``beta_h`` (smallest non-zero generalised eigenvalue of ``B A^-1 Bᵀ`` vs the
    pressure mass) with homogeneous Dirichlet velocity; Taylor-Hood (``kv=2``) stays bounded, P1/P1 does not."""
    rows = []
    for n in ns:
        m = rectangle(n, n)
        geo = GeometryMap(m, 1)
        V, Q = Space(m, kv, geo), Space(m, 1, geo)
        ov, oq = V.ops(5), Q.ops(5)
        A = form(ov.dx, ov.dx, ov.wq) + form(ov.dy, ov.dy, ov.wq)
        free = np.setdiff1d(np.arange(V.ndof), V.dofs_on(m.tags))
        lu = spla.splu(A[free][:, free].tocsc())
        Bx, By = form(oq.val, ov.dx, oq.wq)[:, free], form(oq.val, ov.dy, oq.wq)[:, free]
        S = Bx @ lu.solve(Bx.T.toarray()) + By @ lu.solve(By.T.toarray())
        Mp = form(oq.val, oq.val, oq.wq).toarray()
        lam = sla.eigh(0.5 * (S + S.T), Mp, eigvals_only=True)
        rows.append(dict(n=n, h=_h(m), beta=float(np.sqrt(max(lam[1], 0.0))), lam0=float(lam[0])))
    return rows


def _kovasznay(nu=1 / 40):
    lam = 1 / (2 * nu) - np.sqrt(1 / (4 * nu ** 2) + 4 * PI ** 2)

    def u(x):
        e = np.exp(lam * x[:, 0])
        return np.column_stack([1 - e * np.cos(2 * PI * x[:, 1]), lam / (2 * PI) * e * np.sin(2 * PI * x[:, 1])])

    def gu(x):
        e, c, s = np.exp(lam * x[:, 0]), np.cos(2 * PI * x[:, 1]), np.sin(2 * PI * x[:, 1])
        return np.stack([np.stack([-lam * e * c, 2 * PI * e * s], -1),
                         np.stack([lam ** 2 / (2 * PI) * e * s, lam * e * c], -1)], 1)

    def p(x):
        return 0.5 * (1 - np.exp(2 * lam * x[:, 0]))

    return u, gu, p


def kovasznay(ns=(2, 4, 8, 16), nu=1 / 40, method="picard"):
    """Steady NS, Re = 40, on [-0.5, 1] x [-0.5, 1.5] (Picard-Oseen or Newton): velocity L2 ~ h^3, pressure L2 ~ h^2.
    ``iterations``: Picard linear solves / Newton steps from the Stokes solution."""
    u, gu, p = _kovasznay(nu)
    rows = []
    for n in ns:
        m = rectangle(3 * n, 4 * n, -0.5, 1.0, -0.5, 1.5, jitter=0.1)
        ops = _th(m)
        s = SteadyNS(ops, nu, {t: (lambda x, t_, u=u: u(x)) for t in m.tags}, pin_pressure=True)
        r = s.solve(tol=1e-12, method=method)
        rows.append(dict(n=n, h=_h(m), ndof=2 * ops.nd + ops.nv, iterations=r.iterations,
                         uL2=ops.V.l2_error(r.U, u), uH1=ops.V.h1_error(r.U, gu), pL2=_p_error(ops.Q, r.p, p)))
    return rows


def _tg(nu):
    def F(t):
        return np.exp(-2 * PI ** 2 * nu * t)

    def u(x, t):
        a, b = PI * x[:, 0], PI * x[:, 1]
        return F(t) * np.column_stack([-np.cos(a) * np.sin(b), np.sin(a) * np.cos(b)])

    def p(x, t):
        return -0.25 * (np.cos(2 * PI * x[:, 0]) + np.cos(2 * PI * x[:, 1])) * F(t) ** 2

    return u, p


def taylor_green(n=16, nu=0.01, T=0.5, dts=(0.02, 0.01, 0.005, 0.0025, 0.00125)):
    """IPCS temporal order on the Taylor-Green vortex (exact NS solution, Dirichlet data in time, pinned pressure).
    Rows report the error against the exact solution and the self-convergence difference to the next smaller dt
    (which isolates the temporal error from the fixed spatial error)."""
    u, p = _tg(nu)
    m = rectangle(n, n)
    ops = _th(m)
    V, Q = ops.V, ops.Q
    sols = []
    for dt in dts:
        s = IPCS(ops, nu, dt, {t: u for t in m.tags}, pressure_dirichlet=None)
        s.set_initial(V.interpolate(lambda x: u(x, 0.0)), Q.interpolate(lambda x: p(x, 0.0)))
        for _ in range(int(round(T / dt))):
            s.step()
        sols.append((dt, s.U.copy(), s.p.copy()))
    o = Q.ops(8)
    area = o.wq.sum()

    def pz(ph):
        return ph - (o.wq @ (o.val @ ph)) / area

    rows = []
    for i, (dt, U, P) in enumerate(sols):
        r = dict(dt=dt, uL2_exact=V.l2_error(U, lambda x: u(x, T)), pL2_exact=_p_error(Q, P, lambda x: p(x, T)))
        if i + 1 < len(sols):
            U2, P2 = sols[i + 1][1], sols[i + 1][2]
            r["du"] = V.l2_error(U - U2, lambda x: np.zeros((len(x), 2)))
            r["dp"] = Q.l2_error(pz(P) - pz(P2), lambda x: np.zeros(len(x)))
        rows.append(r)
    return rows


# ----------------------------------------------------------------------------------------------- report
# ------------------------------------------------------------------------------------- linear stability (S3c)
def _extrema(t, y):
    i = np.where((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:]))[0] + 1
    j = np.where((y[1:-1] < y[:-2]) & (y[1:-1] <= y[2:]))[0] + 1
    return i, j


def hopf_growth(level="level0", Re=55.0, Ubar=1.0, dt=5e-4, T=10.0, eps=1e-4, t_fit=3.0):
    """Independent check of the leading eigenvalue: IPCS started from the steady state plus ``eps Ubar Re(mode)``
    (no ramp) on the cylinder channel; the growth rate and angular frequency of the lift oscillation over
    ``t >= t_fit`` (linear stage) are compared with ``lambda_1`` of the steady solver's linearisation."""
    import time

    from ufe.cases import PRESETS
    from ufe.cases.cylinder_channel import setup as cyl_setup
    from ufe.solvers.stability import leading_eigenpairs

    t0 = time.time()
    base = PRESETS["dfg-2d2"].replace(mesh={"level": level}, physics={"Ubar": Ubar, "nu": Ubar * 0.1 / Re, "ramp": 0.0},
                                      numerics={"dt": dt, "T": T})
    St = cyl_setup(base.replace(numerics={"solver": "steady"}))
    r = St.solver.solve(continuation_nu0=Ubar * St.D / 20)
    lam = leading_eigenpairs(St.solver, r, n_eig=1, shifts=(1j * St.omega_guess,))
    lam1, mode = lam.leading, lam.modes[:, 0]
    nd = St.solver.nd
    Si = cyl_setup(base, mesh=St.mesh)
    s = Si.solver
    s.set_initial(r.U + eps * Ubar * np.column_stack([mode[:nd].real, mode[nd:2 * nd].real]), r.p)
    t, cl = np.empty(int(round(T / dt))), np.empty(int(round(T / dt)))
    for n in range(len(t)):
        s.step()
        t[n], cl[n] = s.t, Si.qoi()["cl"]
    imax, imin = _extrema(t, cl)
    k = min(len(imax), len(imin))
    tm = 0.5 * (t[imax[:k]] + t[imin[:k]])
    amp = 0.5 * np.abs(cl[imax[:k]] - cl[imin[:k]])
    w = tm >= t_fit
    sigma = float(np.polyfit(tm[w], np.log(amp[w]), 1)[0])
    tw = t[imax][t[imax] >= t_fit]
    omega = float(2 * np.pi / np.mean(np.diff(tw)))
    return dict(level=level, Re=Re, Ubar=Ubar, dt=dt, lambda_re=lam1.real, lambda_im=lam1.imag, sigma_ipcs=sigma,
                omega_ipcs=omega, amp_first=float(amp[w][0]), amp_last=float(amp[-1]), cl_mean=float(cl.mean()),
                wall=time.time() - t0, t=t, cl=cl)


def _table(rows, keys, okeys=()):
    head = "| " + " | ".join(keys + [f"order {k}" for k in okeys]) + " |"
    sep = "|" + "---|" * (len(keys) + len(okeys))
    od = {k: orders([r for r in rows if k in r], k, "dt" if "dt" in rows[0] else "h") for k in okeys}
    lines = [head, sep]
    for i, r in enumerate(rows):
        cells = [f"{r[k]:.3e}" if isinstance(r.get(k), float) else str(r.get(k, "")) for k in keys]
        cells += [f"{od[k][i - 1]:.2f}" if i > 0 and i - 1 < len(od[k]) else "" for k in okeys]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ufe.verification")
    ap.add_argument("--out", default=os.path.join("docs", "verification"))
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    q = a.quick
    sq = (4, 8, 16) if q else (4, 8, 16, 32, 64)
    res = {
        "Poisson, square, P1": (poisson_mms("square", 1, 1, sq), ["n", "h", "L2", "H1"], ["L2", "H1"]),
        "Poisson, square, P2": (poisson_mms("square", 2, 1, sq), ["n", "h", "L2", "H1"], ["L2", "H1"]),
        "Poisson, annulus, P2, straight boundary": (poisson_mms("annulus", 2, 1, sq), ["n", "h", "L2", "H1"],
                                                    ["L2", "H1"]),
        "Poisson, annulus, P2, isoparametric boundary": (poisson_mms("annulus", 2, 2, sq), ["n", "h", "L2", "H1"],
                                                         ["L2", "H1"]),
        "Stokes, Taylor-Hood": (stokes_mms(sq[:-1] if not q else sq), ["n", "h", "uL2", "uH1", "pL2"],
                                ["uL2", "uH1", "pL2"]),
        "inf-sup constant (Taylor-Hood)": (infsup((4, 8, 12, 16)), ["n", "h", "beta"], []),
        "inf-sup constant (P1/P1, unstable)": (infsup((4, 8, 12, 16), kv=1), ["n", "h", "beta"], []),
        "Kovasznay (Re = 40), Picard": (kovasznay((2, 4, 8) if q else (2, 4, 8, 16)),
                                        ["n", "h", "iterations", "uL2", "uH1", "pL2"], ["uL2", "uH1", "pL2"]),
        "Kovasznay (Re = 40), Newton": (kovasznay((2, 4, 8) if q else (2, 4, 8, 16), method="newton"),
                                        ["n", "h", "iterations", "uL2", "uH1", "pL2"], ["uL2", "uH1", "pL2"]),
        "Taylor-Green, IPCS, dt refinement (16x16 P2)": (
            taylor_green(dts=(0.02, 0.01, 0.005, 0.0025) if q else (0.02, 0.01, 0.005, 0.0025, 0.00125)),
            ["dt", "uL2_exact", "pL2_exact", "du", "dp"], ["du", "dp"]),
    }
    md = ["# Verification ladder, S2 + S3 (generated by `python -m ufe.verification`)", "",
          "Observed order = slope between successive rows (h: largest cell edge; for Taylor-Green the self-convergence "
          "differences `du`, `dp` between successive dt isolate the temporal error).", ""]
    for name, (rows, keys, okeys) in res.items():
        md += [f"## {name}", "", _table(rows, keys, okeys), ""]
    with open(os.path.join(a.out, "S2_VERIFICATION.md"), "w") as f:
        f.write("\n".join(md))
    _figure(res, os.path.join(a.out, "s2_convergence.png"))
    print("\n".join(md))
    return 0


def _figure(res, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 4, figsize=(16, 3.8))
    for name, c in (("Poisson, square, P1", "#9cc4f0"), ("Poisson, square, P2", "#257de0"),
                    ("Poisson, annulus, P2, straight boundary", "#f47230"),
                    ("Poisson, annulus, P2, isoparametric boundary", "#00b894")):
        rows = res[name][0]
        axs[0].loglog([r["h"] for r in rows], [r["L2"] for r in rows], "o-", color=c, label=name[9:])
    axs[0].set_title("Poisson MMS, L2 error", fontsize=10)
    for k, c in (("uL2", "#257de0"), ("uH1", "#00b894"), ("pL2", "#f47230")):
        for name, ls in (("Stokes, Taylor-Hood", "-"), ("Kovasznay (Re = 40), Newton", "--")):
            rows = res[name][0]
            axs[1].loglog([r["h"] for r in rows], [r[k] for r in rows], "o" + ls, color=c,
                          label=f"{k} ({name.split(',')[0].split(' (')[0]})")
    axs[1].set_title("Stokes MMS (solid), Kovasznay (dashed)", fontsize=10)
    for name, c, lab in (("inf-sup constant (Taylor-Hood)", "#257de0", "Taylor-Hood P2/P1"),
                         ("inf-sup constant (P1/P1, unstable)", "#f47230", "P1/P1 (0 shown as 1e-16)")):
        rows = res[name][0]
        axs[2].semilogy([r["n"] for r in rows], [max(r["beta"], 1e-16) for r in rows], "o-", color=c, label=lab)
    axs[2].set_title("discrete inf-sup constant", fontsize=10)
    axs[2].set_xlabel("cells per side")
    rows = res["Taylor-Green, IPCS, dt refinement (16x16 P2)"][0]
    axs[3].loglog([r["dt"] for r in rows[:-1]], [r["du"] for r in rows[:-1]], "o-", color="#257de0", label="velocity")
    axs[3].loglog([r["dt"] for r in rows[:-1]], [r["dp"] for r in rows[:-1]], "o-", color="#f47230", label="pressure")
    axs[3].set_title("Taylor-Green: IPCS temporal self-convergence", fontsize=10)
    axs[3].set_xlabel("dt")
    from matplotlib.ticker import NullFormatter

    for ax in axs:
        ax.legend(fontsize=7, frameon=False)
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(color="#eeeeee")
    for ax in axs[:2]:
        ax.set_xlabel("h")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
