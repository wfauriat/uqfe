"""Test functions and models for ``uqkit.sensitivity`` (unit-cube inputs, known answers)."""

from __future__ import annotations

import numpy as np

from uqkit.core import Normal, Param, ParamSpace, Result, Uniform

__all__ = ["LinearGaussianModel", "ModalFieldFunction", "morris_test_function", "ridge",
           "ridge_gradient", "ridge_direction"]


def morris_test_function(U) -> np.ndarray:
    """``10 u1 + 4 u2 + 12 u3 u4 + 0 u5``: influence order u1 > {u3, u4} > u2 > u5; u3 and u4
    interact (their elementary effects vary), u1 and u2 are linear."""
    U = np.asarray(U, dtype=float)
    return 10 * U[:, 0] + 4 * U[:, 1] + 12 * U[:, 2] * U[:, 3]


def ridge_direction(d: int = 6) -> np.ndarray:
    """Unit direction ``a`` used by :func:`ridge` (fixed, all components non-zero)."""
    a = np.array([3.0, -2.0, 1.0, 0.5, -0.25, 0.1][:d] + [0.05] * max(0, d - 6))
    return a / np.linalg.norm(a)


def ridge(U) -> np.ndarray:
    """``g(a^T x)`` with ``x = 2u - 1``, ``g(s) = sin(2 s) + s`` (ridge function)."""
    s = (2.0 * np.asarray(U, dtype=float) - 1.0) @ ridge_direction(np.shape(U)[1])
    return np.sin(2 * s) + s


def ridge_gradient(U) -> np.ndarray:
    """Analytic gradient of :func:`ridge` with respect to ``u``: ``2 g'(s) a``."""
    U = np.asarray(U, dtype=float)
    a = ridge_direction(U.shape[1])
    s = (2.0 * U - 1.0) @ a
    return 2.0 * (2 * np.cos(2 * s) + 1.0)[:, None] * a[None, :]


class LinearGaussianModel:
    """``y = 1 x1 + 2 x2`` with ``x1 ~ N(0, 1)``, ``x2 ~ N(0, 1)`` and a ``Uniform(0, 1)``
    dummy ``x3`` (no influence): ``S = (1/5, 4/5, 0)``; checks non-uniform inputs."""

    scalar_names = ["y"]
    field_specs: dict = {}
    fidelity = 0
    cost_estimate = 1.0

    def __init__(self) -> None:
        self.space = ParamSpace((Param("x1", Normal(0.0, 1.0)), Param("x2", Normal(0.0, 1.0)),
                                 Param("x3", Uniform(0.0, 1.0))))

    def evaluate(self, theta: np.ndarray) -> Result:
        return Result(scalars={"y": float(theta[0] + 2.0 * theta[1])})


class ModalFieldFunction:
    """Field on a node set with a known per-node Sobol structure (``u in [0,1]^3``)::

        Y(x) = exp(u1) phi1(x) + sin(2 pi u2) phi2(x) + (u1 - 1/2)(u2 - 1/2) psi(x)

    where ``phi1, phi2, psi`` are compactly supported cones with disjoint supports (masks
    ``m1, m2, m3``) and ``u3`` is inert.  Hence: on ``m1`` ``S1_1 = ST_1 = 1``; on ``m2``
    ``S1_2 = ST_2 = 1``; on ``m3`` (pure interaction) ``S1 = 0`` and ``ST_1 = ST_2 = 1``;
    elsewhere the field is identically zero (zero variance).  Returns ``(n, n_nodes, 1)``.
    """

    d = 3

    def __init__(self, coords: np.ndarray, scale: float = 1.0) -> None:
        self.coords = np.asarray(coords, dtype=float)
        specs = [((0.2, 0.5), 0.25), ((0.8, 0.85), 0.2), ((0.75, 0.2), 0.2)]
        cones = []
        for c, r in specs:
            dist = np.linalg.norm(self.coords - np.array(c), axis=1)
            cones.append(np.maximum(0.0, 1.0 - dist / r))
        self.phi1, self.phi2, self.psi = (scale * c for c in cones)
        self.m1, self.m2, self.m3 = (c > 0 for c in cones)

    def __call__(self, U) -> np.ndarray:
        U = np.asarray(U, dtype=float)
        g1 = np.exp(U[:, 0])
        g2 = np.sin(2 * np.pi * U[:, 1])
        g12 = (U[:, 0] - 0.5) * (U[:, 1] - 0.5)
        Y = (g1[:, None] * self.phi1 + g2[:, None] * self.phi2 + g12[:, None] * self.psi)
        return Y[:, :, None]
