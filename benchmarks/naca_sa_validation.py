"""Quantitative literature validation for feat/naca-sa:

1. SA-neg 2D fully-developed turbulent channel flow (Re_tau = 395, 1000; grid convergence ny = 32 -> 64):
   validates wall-shear balance, viscous sublayer u+ = y+, log-law u+ = (1/kappa) ln(y+) + B (kappa = 0.41, B ~ 5.1-5.3),
   centerline/bulk velocity (vs. Moser, Kim & Mansour 1999; Lee & Moser 2015 DNS), and eddy viscosity profile.

2. Laminar 2D NACA 0012 at Re_c = 1000 on a low-blockage domain (H = 12c, L = 20c):
   validates C_D(0 deg) vs. Kurtulus (2015) (~0.12), mesh convergence (level0 -> level1), C_L(alpha) slope (~pi),
   and linear-stability Hopf onset angle alpha_c vs. Kurtulus (2015) (~8 deg).

Usage:
    unset PYTHONPATH
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run python benchmarks/naca_sa_validation.py
"""

from __future__ import annotations

import json
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ufe.cases import airfoil_channel
from ufe.config import MeshConfig, NumericsConfig, OutputConfig, PhysicsConfig, RunConfig
from ufe.fem import GeometryMap, Space
from ufe.mesh import Mesh
from ufe.physics import SAConstants, SAOperators, TaylorHoodOperators
from ufe.runner import run
from ufe.solvers import SteadyNS, SteadyRANS


def graded_channel_mesh(nx: int, ny: int, L: float = 2.0, beta: float = 3.0) -> Mesh:
    """Graded 2D channel mesh on [0, L] x [-1, 1] clustered toward y = +-1 via tanh stretching."""
    xs = np.linspace(0.0, L, nx + 1)
    eta = np.linspace(-1.0, 1.0, ny + 1)
    ys = np.tanh(beta * eta) / np.tanh(beta)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    P = np.column_stack([X.ravel(), Y.ravel()])

    def idx(i: int, j: int) -> int:
        return i * (ny + 1) + j

    cells = []
    for i in range(nx):
        for j in range(ny):
            v00, v10 = idx(i, j), idx(i + 1, j)
            v01, v11 = idx(i, j + 1), idx(i + 1, j + 1)
            cells.append([v00, v10, v11])
            cells.append([v00, v11, v01])

    def tagger(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        t = np.full(len(a), "", dtype=object)
        on = lambda v, c: (np.abs(a[:, c] - v) < 1e-12) & (np.abs(b[:, c] - v) < 1e-12)  # noqa: E731
        t[on(-1.0, 1)] = "bottom"
        t[on(1.0, 1)] = "top"
        t[on(0.0, 0)] = "left"
        t[on(L, 0)] = "right"
        return t.astype(str)

    return Mesh.from_triangulation(P, np.array(cells, dtype=np.int64), tagger)


def run_sa_channel(re_tau: float, ny: int = 48, nx: int = 2, beta: float = 3.0) -> dict:
    """Solve fully-developed 2D SA-neg turbulent channel flow at friction Reynolds number Re_tau."""
    t0 = time.time()
    nu = 1.0 / float(re_tau)            # u_tau = 1, delta = 1 => Re_tau = 1/nu, f_x = u_tau^2 / delta = 1
    L = 0.5
    mesh = graded_channel_mesh(nx=nx, ny=ny, L=L, beta=beta)
    geo = GeometryMap(mesh, 1)
    V, Q = Space(mesh, 2, geo), Space(mesh, 1, geo)
    ops = TaylorHoodOperators(V, Q, degree=5)

    left_q = Q.dofs_on("left")
    left_q = left_q[np.argsort(Q.dof_coords[left_q, 1])]
    right_q = Q.dofs_on("right")
    right_q = right_q[np.argsort(Q.dof_coords[right_q, 1])]

    # Fully-developed channel: body-force momentum (zero convection) + periodic SA-neg (left = right)
    ns = SteadyNS(
        ops, nu=nu, velocity_bc={"bottom": 0.0, "top": 0.0},
        pin_pressure=False, force_tags=("bottom", "top"), slip_y_tags=("left", "right"),
    )
    sa = SAOperators(V, Q, wall_tags=("bottom", "top"), degree=5, constants=SAConstants(), supg=True)
    rans = SteadyRANS(ns, sa, sa_bc={"bottom": 0.0, "top": 0.0, "left": 0.0})

    def body_force(x: np.ndarray) -> np.ndarray:
        return np.column_stack([np.ones(len(x)), np.zeros(len(x))])

    b = ns._rhs(body_force)
    y_q = Q.dof_coords[:, 1]
    nt = 0.08 * (1.0 - y_q ** 2)        # seed turbulent branch (avoids trivial laminar nt=0 attractor)
    dtau = 1.0
    r_sa = float("nan")
    it = 0
    for it in range(1, 250):
        ns.set_nu_field(nu + sa.eddy_viscosity_at_q(nt, nu))
        x = ns._oseen_step(ns.lift(), b, None)
        U, _ = ns.split(x)
        nt_left = nt[right_q].copy()
        nt_left[0] = 0.0
        nt_left[-1] = 0.0
        vb = np.zeros(len(rans.B_sa))
        vb[np.searchsorted(rans.B_sa, left_q)] = nt_left
        nt_new, r_sa, dtau = rans.solve_sa_fixed_u(U, nu, nt, vb, dtau=dtau, maxit=4, tol=1e-10)
        rel_n = float(np.linalg.norm(nt_new - nt) / max(np.linalg.norm(nt_new), 1e-15))
        nt = nt_new
        if rel_n < 1e-8 and r_sa < 1e-9:
            break

    ns.set_nu_field(nu + sa.eddy_viscosity_at_q(nt, nu))
    r_ns_full = float(np.linalg.norm(ns.residual(x, b, nonlinear=True)[ns.free]))
    forces = ns.forces_at(x, b, nonlinear=True)
    nu_t = sa.eddy_viscosity_p1(nt, nu)

    # Extract outflow profile along y in [-1, 0] (lower half-channel, wall distance d = y + 1 in [0, 1])
    on_out = np.abs(mesh.points[:, 0] - L) < 1e-10
    ym = mesh.points[on_out, 1]
    um = U[: mesh.nv, 0][on_out]
    nutm = nu_t[on_out]
    order = np.argsort(ym)
    ym, um, nutm = ym[order], um[order], nutm[order]

    lower = ym <= 1e-12
    d = ym[lower] + 1.0
    u_plus = um[lower]
    nut_ratio = nutm[lower] / nu
    y_plus = d * re_tau
    y_plus_first = float(y_plus[1])

    # Fit log-law u+ = (1/kappa_fit) ln(y+) + B_fit over 30 <= y+ <= 0.3 * Re_tau
    mask_log = (y_plus >= 30.0) & (y_plus <= 0.3 * re_tau)
    slope, B_fit = np.polyfit(np.log(y_plus[mask_log]), u_plus[mask_log], 1)
    kappa_fit = float(1.0 / slope)

    u_bulk = float(np.trapezoid(u_plus, d))
    u_center = float(u_plus[-1])
    tau_w_num = float(forces["bottom"][0] / L)            # exact = 1.0

    mask_sub = (y_plus > 0.0) & (y_plus <= 5.0)
    sub_max_err = float(np.max(np.abs(u_plus[mask_sub] - y_plus[mask_sub]))) if np.any(mask_sub) else float("nan")

    return dict(
        re_tau=float(re_tau),
        ny=ny,
        beta=beta,
        y_plus_first=y_plus_first,
        tau_w=tau_w_num,
        u_center=u_center,
        u_bulk=u_bulk,
        kappa_fit=kappa_fit,
        B_fit=float(B_fit),
        max_nut_ratio=float(np.max(nut_ratio)),
        sublayer_max_err=sub_max_err,
        r_ns_full=r_ns_full,
        r_sa=float(r_sa),
        iterations=it,
        wall_s=round(time.time() - t0, 2),
        y_plus=y_plus.tolist(),
        u_plus=u_plus.tolist(),
        d=d.tolist(),
        nut_ratio=nut_ratio.tolist(),
    )


def run_naca_re1000() -> dict:
    """Validate laminar 2D NACA 0012 at Re_c = 1000 against Kurtulus (2015) / Di Ilio et al. (2018)."""
    # Low-blockage domain: H = 2.0 (10c), L = 3.2 (16c), quarter-chord at (0.8, 1.0)
    # Coarser farfield h_max keeps cell count ~3.5k (level0) and ~6k (level1) while preserving airfoil resolution
    wide = dict(L=3.2, H=2.0, cx=0.8, cy=1.0, chord=0.2, thickness=0.12, camber=0.0, camber_pos=0.4)
    nu = 2e-4           # Re_c = Ubar * c / nu = 1.0 * 0.2 / 2e-4 = 1000

    # 1) Mesh refinement at AoA = 0 deg (level0 vs level1)
    mesh_conv = []
    for level, h_max in (("level0", 0.15), ("level1", 0.11)):
        t0 = time.time()
        cfg = RunConfig(
            case="airfoil_channel",
            mesh=MeshConfig(level=level, geometry={**wide, "aoa": 0.0}, params={"h_max": h_max}, morph=False),
            physics=PhysicsConfig(nu=nu, Ubar=1.0, ramp=0.0),
            numerics=NumericsConfig(solver="steady", T=0.0),
        )
        r = run(cfg)
        row = dict(
            level=level,
            ok=r.ok,
            cd=float(r.summary.get("cd", float("nan"))),
            cl=float(r.summary.get("cl", float("nan"))),
            wall_s=round(time.time() - t0, 2),
        )
        mesh_conv.append(row)
        print(
            f"  NACA Re=1000 AoA=0 ({level}): ok={r.ok} C_D={row['cd']:.5f} C_L={row['cl']:.5f} ({row['wall_s']}s)",
            flush=True,
        )

    # 2) AoA sweep + linear stability on level0 (morphed from default template scaled to H=2.0, L=3.2)
    polar = []
    for deg in (0.0, 4.0, 6.0, 7.0, 8.0, 9.0):
        t0 = time.time()
        cfg = RunConfig(
            case="airfoil_channel",
            mesh=MeshConfig(
                level="level0",
                geometry={**wide, "aoa": float(np.radians(deg))},
                params={"h_max": 0.15},
                morph=True,
            ),
            physics=PhysicsConfig(nu=nu, Ubar=1.0, ramp=0.0),
            numerics=NumericsConfig(solver="steady", T=0.0),
            outputs=OutputConfig(stability=4),
        )
        r = run(cfg)
        row = dict(
            aoa_deg=deg,
            ok=r.ok,
            cd=float(r.summary.get("cd", float("nan"))),
            cl=float(r.summary.get("cl", float("nan"))),
            cm=float(r.summary.get("cm", float("nan"))),
            lambda1_re=float(r.summary.get("lambda1_re", float("nan"))),
            lambda1_im=float(r.summary.get("lambda1_im", float("nan"))),
            St_lin=float(r.summary.get("St_lin", float("nan"))),
            stable=bool(r.summary.get("stable", False)),
            wall_s=round(time.time() - t0, 2),
        )
        polar.append(row)
        print(
            f"  NACA Re=1000 AoA={deg:4.1f} deg: ok={r.ok} C_D={row['cd']:.4f} C_L={row['cl']:.4f} "
            f"lam1={row['lambda1_re']:+.3f}{row['lambda1_im']:+.3f}i stable={row['stable']} ({row['wall_s']}s)",
            flush=True,
        )

    # Interpolate Hopf onset alpha_c where lambda1_re crosses 0
    alpha_c = float("nan")
    for a, b in zip(polar[:-1], polar[1:]):
        if a["ok"] and b["ok"] and a["lambda1_re"] < 0.0 <= b["lambda1_re"]:
            frac = -a["lambda1_re"] / (b["lambda1_re"] - a["lambda1_re"])
            alpha_c = a["aoa_deg"] + frac * (b["aoa_deg"] - a["aoa_deg"])
            break

    return dict(Re_c=1000, domain=wide, mesh_conv=mesh_conv, polar=polar, alpha_c_deg=alpha_c)


def main() -> None:
    out_dir = "docs/verification"
    os.makedirs(out_dir, exist_ok=True)
    t_start = time.time()

    print("=== Validation 1: SA-neg 2D Turbulent Channel Flow ===")
    ch_395_c = run_sa_channel(re_tau=395.0, ny=32, beta=2.8)
    print(
        f"  Re_tau=395 (ny=32): y1+={ch_395_c['y_plus_first']:.2f} tau_w={ch_395_c['tau_w']:.5f} "
        f"Uc+={ch_395_c['u_center']:.3f} Ub+={ch_395_c['u_bulk']:.3f} "
        f"kappa={ch_395_c['kappa_fit']:.4f} B={ch_395_c['B_fit']:.2f} max(nut/nu)={ch_395_c['max_nut_ratio']:.1f}"
    )
    ch_395_f = run_sa_channel(re_tau=395.0, ny=64, beta=2.8)
    print(
        f"  Re_tau=395 (ny=64): y1+={ch_395_f['y_plus_first']:.2f} tau_w={ch_395_f['tau_w']:.5f} "
        f"Uc+={ch_395_f['u_center']:.3f} Ub+={ch_395_f['u_bulk']:.3f} "
        f"kappa={ch_395_f['kappa_fit']:.4f} B={ch_395_f['B_fit']:.2f} max(nut/nu)={ch_395_f['max_nut_ratio']:.1f}"
    )
    ch_1000 = run_sa_channel(re_tau=1000.0, ny=64, beta=3.2)
    print(
        f"  Re_tau=1000(ny=64): y1+={ch_1000['y_plus_first']:.2f} tau_w={ch_1000['tau_w']:.5f} "
        f"Uc+={ch_1000['u_center']:.3f} Ub+={ch_1000['u_bulk']:.3f} "
        f"kappa={ch_1000['kappa_fit']:.4f} B={ch_1000['B_fit']:.2f} max(nut/nu)={ch_1000['max_nut_ratio']:.1f}"
    )

    # Plot 1: SA-neg channel log-law & eddy viscosity
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11.5, 4.3), constrained_layout=True)
    yp_sub = np.linspace(0.3, 12.0, 50)
    yp_log = np.linspace(15.0, 1000.0, 100)
    ax0.semilogx(yp_sub, yp_sub, "--", color="gray", lw=1.2, label=r"Viscous sublayer $u^+ = y^+$")
    ax0.semilogx(yp_log, np.log(yp_log) / 0.41 + 5.2, ":", color="#111827", lw=1.4,
                 label=r"Log-law $\frac{1}{0.41}\ln y^+ + 5.2$")
    for lbl, r, col in (
        (r"SA-neg $Re_\tau=395$ ($n_y=64$)", ch_395_f, "#2563eb"),
        (r"SA-neg $Re_\tau=1000$ ($n_y=64$)", ch_1000, "#dc2626"),
    ):
        yp = np.array(r["y_plus"])
        up = np.array(r["u_plus"])
        m = yp > 0
        ax0.semilogx(yp[m], up[m], "-", color=col, lw=2.0, label=lbl)
    ax0.set_xlim(0.4, 1200)
    ax0.set_ylim(0, 25)
    ax0.set_xlabel(r"$y^+$")
    ax0.set_ylabel(r"$u^+$")
    ax0.set_title(r"SA-neg 2D Turbulent Channel: Law of the Wall")
    ax0.grid(True, which="both", alpha=0.25)
    ax0.legend(fontsize=8)

    for lbl, r, col in (
        (r"$Re_\tau=395$ ($n_y=64$)", ch_395_f, "#2563eb"),
        (r"$Re_\tau=1000$ ($n_y=64$)", ch_1000, "#dc2626"),
    ):
        ax1.plot(r["d"], np.array(r["nut_ratio"]) / r["re_tau"], "-", color=col, lw=2.0, label=lbl)
    ax1.set_xlabel(r"Wall distance $y / \delta$")
    ax1.set_ylabel(r"$\nu_t / (u_\tau \delta)$")
    ax1.set_title(r"Normalised Eddy Viscosity Profile")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)
    fig.savefig(os.path.join(out_dir, "sa_channel_validation.png"), dpi=150)
    plt.close(fig)

    print("\n=== Validation 2: Laminar 2D NACA 0012 at Re_c = 1000 ===")
    naca = run_naca_re1000()
    print(f"  Hopf onset alpha_c = {naca['alpha_c_deg']:.2f} deg (Kurtulus 2015: ~8.0 deg)")

    # Plot 2: NACA 0012 Re=1000 polar & linear stability
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11.5, 4.3), constrained_layout=True)
    aoas = [r["aoa_deg"] for r in naca["polar"] if r["ok"]]
    cls = [r["cl"] for r in naca["polar"] if r["ok"]]
    cds = [r["cd"] for r in naca["polar"] if r["ok"]]
    lams = [r["lambda1_re"] for r in naca["polar"] if r["ok"]]

    al = np.linspace(0, 9.5, 40)
    ax0.plot(al, np.pi * np.radians(al), "--", color="gray", lw=1.2, label=r"Kurtulus (2015) slope $\approx \pi\alpha$")
    ax0.plot(aoas, cls, "o-", color="#2563eb", lw=2.0, label=r"$C_L$ (`ufe`, $Re_c=1000$)")
    ax0.plot(aoas, cds, "s-", color="#dc2626", lw=2.0, label=r"$C_D$ (`ufe`, $Re_c=1000$)")
    ax0.axhline(0.12, color="#dc2626", ls=":", lw=1.2, label=r"Kurtulus (2015) $C_D(0^\circ) \approx 0.12$")
    ax0.set_xlabel(r"Angle of attack $\alpha$ (deg)")
    ax0.set_ylabel("Force coefficient")
    ax0.set_title(r"Laminar NACA 0012 ($Re_c = 1000$, $H = 12c$)")
    ax0.grid(alpha=0.3)
    ax0.legend(fontsize=8)

    ax1.axhline(0.0, color="black", lw=1.0)
    ax1.axvline(8.0, color="gray", ls="--", lw=1.3, label=r"Kurtulus (2015) onset $\alpha_c \approx 8^\circ$")
    ax1.plot(aoas, lams, "o-", color="#7c3aed", lw=2.0, label=r"$\operatorname{Re}(\lambda_1)$ (`ufe` linear stability)")
    if np.isfinite(naca["alpha_c_deg"]):
        ax1.plot([naca["alpha_c_deg"]], [0.0], "D", color="#d97706", ms=7,
                 label=rf"Computed $\alpha_c = {naca['alpha_c_deg']:.2f}^\circ$")
    ax1.set_xlabel(r"Angle of attack $\alpha$ (deg)")
    ax1.set_ylabel(r"Leading growth rate $\operatorname{Re}(\lambda_1)$")
    ax1.set_title(r"Hopf Onset of Vortex Shedding ($Re_c = 1000$)")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)
    fig.savefig(os.path.join(out_dir, "naca_re1000_validation.png"), dpi=150)
    plt.close(fig)

    summary = dict(
        wall_s=round(time.time() - t_start, 2),
        sa_channel={
            "re_tau_395_ny32": {k: v for k, v in ch_395_c.items() if k not in ("y_plus", "u_plus", "d", "nut_ratio")},
            "re_tau_395_ny64": {k: v for k, v in ch_395_f.items() if k not in ("y_plus", "u_plus", "d", "nut_ratio")},
            "re_tau_1000_ny64": {k: v for k, v in ch_1000.items() if k not in ("y_plus", "u_plus", "d", "nut_ratio")},
        },
        naca_re1000=naca,
    )
    with open(os.path.join(out_dir, "naca_sa_validation.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved validation plots and JSON in {out_dir}/ ({summary['wall_s']}s).")


if __name__ == "__main__":
    main()
