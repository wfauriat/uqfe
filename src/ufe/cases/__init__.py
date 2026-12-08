"""Case families (plugins), declarative specs, tag/parameter registries, and named presets."""

from __future__ import annotations

from typing import Any

from ufe.cases import cylinder_channel
from ufe.cases.spec import CaseSpec, ParamSpec, TagKind, TagSpec, get_case_spec, register_family
from ufe.config import MeshConfig, NumericsConfig, PhysicsConfig, RunConfig

__all__ = [
    "CaseSpec",
    "FAMILIES",
    "PRESETS",
    "ParamSpec",
    "TagKind",
    "TagSpec",
    "cylinder_channel",
    "get_case_spec",
    "register_family",
]

FAMILIES: dict[str, Any] = {}
register_family(FAMILIES, cylinder_channel)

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
}
