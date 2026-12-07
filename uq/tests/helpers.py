"""Test-only helpers (the real Design implementations arrive in stage B)."""

from __future__ import annotations

import numpy as np

from uqkit.core import Param, ParamSpace, Role


class UniformDesign:
    """Trivial i.i.d. uniform plan: placeholder for the stage-B designs."""

    def generate(self, space, n, rng, existing=None):
        return rng.random((n, space.d))


def datasets_equal(a, b) -> bool:
    ok = a.scalar_names == b.scalar_names and a.row_meta == b.row_meta
    for k in ("theta", "U", "scalars", "status", "cost", "fidelity"):
        ok &= np.array_equal(getattr(a, k), getattr(b, k), equal_nan=True)
    for k in a.fields:
        ok &= np.array_equal(a.fields[k], b.fields[k], equal_nan=True)
    return bool(ok)


def mixed_space() -> ParamSpace:
    from uqkit.core import Beta, Discrete, LogNormal, Normal, TruncNormal, Uniform

    return ParamSpace((
        Param("u", Uniform(-2.0, 3.0), Role.UNCERTAIN, unit="m"),
        Param("n", Normal(1.0, 0.5), Role.CALIBRATE),
        Param("t", TruncNormal(0.0, 1.0, -0.5, 2.0), Role.UNCERTAIN),
        Param("l", LogNormal(-1.0, 0.4), Role.NUISANCE),
        Param("b", Beta(2.0, 5.0, 10.0, 20.0), Role.DESIGN),
        Param("k", Discrete((1.0, 2.0, 5.0), (0.2, 0.5, 0.3)), Role.UNCERTAIN),
    ))
