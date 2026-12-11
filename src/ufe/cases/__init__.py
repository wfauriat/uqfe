"""Case families (plugins), declarative specs, tag/parameter registries, and named presets."""

from __future__ import annotations

from typing import Any

from ufe.cases import airfoil_channel, cylinder_channel
from ufe.cases.spec import CaseSpec, ParamSpec, TagKind, TagSpec, get_case_spec, register_family
from ufe.config import MeshConfig, NumericsConfig, PhysicsConfig, RunConfig, TurbulenceConfig

__all__ = [
    "CaseSpec",
    "FAMILIES",
    "PRESETS",
    "ParamSpec",
    "TagKind",
    "TagSpec",
    "airfoil_channel",
    "cylinder_channel",
    "get_case_spec",
    "register_family",
]

FAMILIES: dict[str, Any] = {}
register_family(FAMILIES, cylinder_channel)
register_family(FAMILIES, airfoil_channel)

PRESETS = {
    # DFG 2D-1: steady, Re = Ubar D / nu = 20 -- coupled steady solver (Newton default since S3)
    "dfg-2d1": RunConfig(mesh=MeshConfig(), physics=PhysicsConfig(nu=1e-3, Ubar=0.2, ramp=0.0),
                         numerics=NumericsConfig(solver="steady", T=0.0)),
    # the same case time-marched to steady state with IPCS (the prototype's approach)
    "dfg-2d1-ipcs": RunConfig(mesh=MeshConfig(), physics=PhysicsConfig(nu=1e-3, Ubar=0.2, ramp=0.5),
                              numerics=NumericsConfig(dt=4e-3, T=30.0)),
    # DFG 2D-2: periodic von Karman street, Re = 100
    "dfg-2d2": RunConfig(mesh=MeshConfig(), physics=PhysicsConfig(nu=1e-3, Ubar=1.0, ramp=0.5),
                         numerics=NumericsConfig(dt=5e-4, T=8.0)),
    # NACA 0012 steady attached flow, Re_c = Ubar * c / nu = 100, AoA = 4 deg
    "naca0012-steady": RunConfig(
        case="airfoil_channel",
        mesh=MeshConfig(geometry={"aoa": 0.06981317007977318}),
        physics=PhysicsConfig(nu=2e-3, Ubar=1.0, ramp=0.0),
        numerics=NumericsConfig(solver="steady", T=0.0),
    ),
    # NACA 0012 stalled unsteady shedding, Re_c = 500, AoA = 18 deg
    "naca0012-stall": RunConfig(
        case="airfoil_channel",
        mesh=MeshConfig(geometry={"aoa": 0.3141592653589793}),
        physics=PhysicsConfig(nu=4e-4, Ubar=1.0, ramp=0.5),
        numerics=NumericsConfig(solver="ipcs", dt=5e-4, T=6.0),
    ),
    # NACA 0012 steady SA-neg RANS, Re_c = 10_000, AoA = 4 deg
    "naca0012-sa": RunConfig(
        case="airfoil_channel",
        mesh=MeshConfig(geometry={"aoa": 0.06981317007977318}),
        physics=PhysicsConfig(nu=2e-5, Ubar=1.0, ramp=0.0),
        numerics=NumericsConfig(solver="steady", T=0.0),
        turbulence=TurbulenceConfig(model="sa_neg", chi_inf=3.0),
    ),
}
