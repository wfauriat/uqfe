"""P3 verification & visualization study: NACA 0012 laminar vs. SA-neg RANS polar & closure sensitivity.

Usage:
    unset PYTHONPATH
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
        uv run python benchmarks/naca_sa_study.py --out runs/naca_sa_study
"""

from __future__ import annotations

import argparse
import json
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np

from ufe.cases import airfoil_channel
from ufe.config import MeshConfig, NumericsConfig, OutputConfig, PhysicsConfig, RunConfig, TurbulenceConfig
from ufe.runner import run


def main() -> None:
    ap = argparse.ArgumentParser(description="NACA 0012 laminar & SA-neg RANS verification study")
    ap.add_argument("--level", default="level0", choices=tuple(airfoil_channel.LEVELS))
    ap.add_argument("--out", default="runs/naca_sa_study")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    aoas_deg = [0.0, 4.0, 8.0, 12.0]
    lam_polar, sa_polar = [], []
    t0 = time.time()

    # 1) Laminar polar at Re_c = 100
    print("=== Laminar NACA 0012 polar (Re_c = 100) ===")
    for deg in aoas_deg:
        cfg = RunConfig(
            case="airfoil_channel",
            mesh=MeshConfig(level=args.level, geometry={"aoa": float(np.radians(deg))}),
            physics=PhysicsConfig(nu=2e-3, Ubar=1.0, ramp=0.0),
            numerics=NumericsConfig(solver="steady", T=0.0),
        )
        r = run(cfg)
        row = dict(aoa_deg=deg, ok=r.ok, cd=r.summary.get("cd"), cl=r.summary.get("cl"), cm=r.summary.get("cm"))
        lam_polar.append(row)
        print(f"  AoA={deg:4.1f} deg: ok={r.ok} C_D={row['cd']:.4f} C_L={row['cl']:.4f} C_M={row['cm']:.4f}")

    # 2) SA-neg RANS polar at Re_c = 10_000 (nu = 2e-5, c = 0.2, Ubar = 1.0)
    print("\n=== SA-neg RANS NACA 0012 polar (Re_c = 10,000) ===")
    r_vis = None
    m_vis = None
    for deg in aoas_deg:
        cfg = RunConfig(
            case="airfoil_channel",
            mesh=MeshConfig(level=args.level, geometry={"aoa": float(np.radians(deg))}),
            physics=PhysicsConfig(nu=2e-5, Ubar=1.0, ramp=0.0),
            numerics=NumericsConfig(solver="steady", T=0.0, rans_tol=1e-7, rans_maxit=80),
            outputs=OutputConfig(save_fields=(deg == 8.0)),
            turbulence=TurbulenceConfig(model="sa_neg", chi_inf=3.0),
        )
        r = run(cfg)
        row = dict(
            aoa_deg=deg,
            ok=r.ok,
            cd=r.summary.get("cd"),
            cl=r.summary.get("cl"),
            cm=r.summary.get("cm"),
            nut_max_ratio=r.summary.get("nut_max_ratio"),
            iterations=r.summary.get("iterations"),
            stages=r.summary.get("stages"),
        )
        sa_polar.append(row)
        print(
            f"  AoA={deg:4.1f} deg: ok={r.ok} C_D={row['cd']:.4f} C_L={row['cl']:.4f} "
            f"max(nu_t/nu)={row['nut_max_ratio']:.2f} its={row['iterations']} ({row['stages']})"
        )
        if deg == 8.0 and r.ok:
            r_vis = r
            m_vis = airfoil_channel.make_mesh(cfg.mesh)

    # 3) Save overview figure if AoA = 8 deg RANS succeeded
    if r_vis is not None and m_vis is not None:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), constrained_layout=True)
        tri = mtri.Triangulation(m_vis.points[:, 0], m_vis.points[:, 1], m_vis.cells)
        vel = r_vis.fields["vel"]
        speed = np.hypot(vel[:, 0], vel[:, 1])
        nut_ratio = r_vis.fields["nu_t"].ravel() / r_vis.config.physics.nu

        c0 = axes[0].tricontourf(tri, speed, levels=32, cmap="viridis")
        axes[0].set_title(r"SA-neg NACA 0012 ($Re_c=10^4, \alpha=8^\circ$): $|\mathbf{u}|$")
        axes[0].set_xlim(0.25, 1.35)
        axes[0].set_ylim(0.25, 0.95)
        axes[0].set_aspect("equal")
        fig.colorbar(c0, ax=axes[0], shrink=0.8)

        c1 = axes[1].tricontourf(tri, nut_ratio, levels=32, cmap="magma")
        axes[1].set_title(r"Eddy viscosity ratio $\nu_t / \nu$")
        axes[1].set_xlim(0.25, 1.35)
        axes[1].set_ylim(0.25, 0.95)
        axes[1].set_aspect("equal")
        fig.colorbar(c1, ax=axes[1], shrink=0.8)

        # Polar comparison + thin-airfoil 2*pi*alpha reference
        al = np.linspace(0.0, 12.0, 50)
        axes[2].plot(al, 2.0 * np.pi * np.radians(al), "--", color="gray", label=r"Thin airfoil $2\pi\alpha$")
        axes[2].plot([x["aoa_deg"] for x in lam_polar if x["ok"]],
                     [x["cl"] for x in lam_polar if x["ok"]], "o-", label=r"Laminar ($Re_c=100$)")
        axes[2].plot([x["aoa_deg"] for x in sa_polar if x["ok"]],
                     [x["cl"] for x in sa_polar if x["ok"]], "s-", label=r"SA-neg ($Re_c=10^4$)")
        axes[2].set_xlabel(r"Angle of attack $\alpha$ (deg)")
        axes[2].set_ylabel(r"$C_L$")
        axes[2].set_title(r"Lift polar $C_L(\alpha)$")
        axes[2].grid(alpha=0.3)
        axes[2].legend(fontsize=8)

        fig_path = os.path.join(args.out, "naca_sa_overview.png")
        fig.savefig(fig_path, dpi=150)
        plt.close(fig)
        print(f"\nSaved figure: {fig_path}")

    summary = dict(level=args.level, wall_s=round(time.time() - t0, 2), laminar=lam_polar, sa_neg=sa_polar)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Done in {summary['wall_s']:.1f}s.")


if __name__ == "__main__":
    main()
