"""Tests for AirfoilModel uqkit adapter (P4): geometry + SA-neg closure constants + MESH_FAIL contract."""

from __future__ import annotations

import numpy as np
from uqkit.core import Status as UQStatus

from ufe.config import MeshConfig, NumericsConfig, PhysicsConfig, RunConfig, TurbulenceConfig
from ufe.uq import AirfoilModel, default_airfoil_space


def test_airfoil_model_rans_geometry_and_sa_constants():
    space = default_airfoil_space(
        "rans_sa",
        include_geometry=("aoa", "thickness"),
        include_sa=("cb1", "cv1"),
    )
    base = RunConfig(
        case="airfoil_channel",
        mesh=MeshConfig(level="level0"),
        physics=PhysicsConfig(nu=5e-5, Ubar=1.0, ramp=0.0),      # Re_c = 4000
        numerics=NumericsConfig(solver="steady", T=0.0, rans_tol=1e-7, rans_maxit=60),
        turbulence=TurbulenceConfig(model="sa_neg", chi_inf=3.0),
    )
    model = AirfoilModel(mode="rans_sa", level="level0", space=space, base_config=base)
    assert set(model.field_specs) == {"vel", "p", "omega", "nu_t"}

    # Evaluate nominal (aoa=4 deg, t=0.12, cb1=0.1355, cv1=7.1)
    th0 = np.array([np.radians(4.0), 0.12, 0.1355, 7.1])
    r0 = model.evaluate(th0)
    assert r0.status == UQStatus.OK, r0.message
    assert r0.scalars["cl"] > 0.1
    assert r0.scalars["nut_max_ratio"] > 0.05
    assert r0.fields["nu_t"].shape == model.field_specs["nu_t"].sample_shape

    # Perturbing SA closure constant cb1 shifts eddy viscosity smoothly
    th1 = np.array([np.radians(4.0), 0.12, 0.155, 7.1])
    r1 = model.evaluate(th1)
    assert r1.status == UQStatus.OK, r1.message
    assert r1.scalars["nut_max_ratio"] > r0.scalars["nut_max_ratio"]


def test_airfoil_model_mesh_fail_reported_as_data():
    space = default_airfoil_space("steady", include_geometry=("cy",))
    model = AirfoilModel(mode="steady", level="level0", space=space, fields=())
    r = model.evaluate(np.array([0.005]))       # overlaps bottom channel wall
    assert r.status == UQStatus.MESH_FAIL
