"""Analytic test functions on the unit cube ``u in [0,1]^d`` with known answers.

All functions take ``U (n, d)`` and return ``(n,)``.  Exact statistics are given where known.
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtri

__all__ = ["borehole", "branin", "ishigami_unit", "ishigami_unit_exact", "known_polynomial",
           "rosenbrock", "sobol_g", "sobol_g_exact"]


def ishigami_unit(U, a: float = 7.0, b: float = 0.1) -> np.ndarray:
    """Ishigami ``sin x1 + a sin^2 x2 + b x3^4 sin x1`` with ``x = pi (2u - 1)``."""
    x = np.pi * (2.0 * np.asarray(U, dtype=float) - 1.0)
    return np.sin(x[:, 0]) + a * np.sin(x[:, 1]) ** 2 + b * x[:, 2] ** 4 * np.sin(x[:, 0])


def ishigami_unit_exact(a: float = 7.0, b: float = 0.1) -> dict[str, np.ndarray | float]:
    """Exact mean ``a/2``, variance ``a^2/8 + b pi^4/5 + b^2 pi^8/18 + 1/2``, S1 and ST."""
    var = a**2 / 8 + b * np.pi**4 / 5 + b**2 * np.pi**8 / 18 + 0.5
    v1 = 0.5 * (1 + b * np.pi**4 / 5) ** 2
    v2 = a**2 / 8
    v13 = b**2 * np.pi**8 * (8.0 / 225.0)
    return {"mean": a / 2, "variance": var, "S1": np.array([v1, v2, 0.0]) / var,
            "ST": np.array([v1 + v13, v2, v13]) / var}


def sobol_g(U, a=(0.0, 1.0, 4.5, 9.0, 99.0)) -> np.ndarray:
    """Sobol g-function ``prod_i (|4 u_i - 2| + a_i) / (1 + a_i)``."""
    U = np.asarray(U, dtype=float)
    a = np.asarray(a, dtype=float)
    return np.prod((np.abs(4.0 * U - 2.0) + a) / (1.0 + a), axis=1)


def sobol_g_exact(a=(0.0, 1.0, 4.5, 9.0, 99.0)) -> dict[str, np.ndarray | float]:
    """Mean 1, partial variances ``V_i = 1/(3 (1 + a_i)^2)``, S1 and ST."""
    a = np.asarray(a, dtype=float)
    vi = 1.0 / (3.0 * (1.0 + a) ** 2)
    var = np.prod(1.0 + vi) - 1.0
    st = vi * np.array([np.prod(np.delete(1.0 + vi, i)) for i in range(a.size)]) / var
    return {"mean": 1.0, "variance": var, "S1": vi / var, "ST": st}


def borehole(U) -> np.ndarray:
    """Borehole water flow (8 inputs, linear map of the unit cube to the usual ranges)."""
    lo = np.array([0.05, 100.0, 63070.0, 990.0, 63.1, 700.0, 1120.0, 9855.0])
    hi = np.array([0.15, 50000.0, 115600.0, 1110.0, 116.0, 820.0, 1680.0, 12045.0])
    rw, r, Tu, Hu, Tl, Hl, L, Kw = (lo + np.asarray(U, dtype=float) * (hi - lo)).T
    lr = np.log(r / rw)
    return 2 * np.pi * Tu * (Hu - Hl) / (lr * (1 + 2 * L * Tu / (lr * rw**2 * Kw) + Tu / Tl))


def branin(U) -> np.ndarray:
    """Branin on ``[-5, 10] x [0, 15]`` (global minimum 0.397887)."""
    U = np.asarray(U, dtype=float)
    x1, x2 = -5.0 + 15.0 * U[:, 0], 15.0 * U[:, 1]
    b, c, t = 5.1 / (4 * np.pi**2), 5.0 / np.pi, 1.0 / (8 * np.pi)
    return (x2 - b * x1**2 + c * x1 - 6.0) ** 2 + 10.0 * (1 - t) * np.cos(x1) + 10.0


def rosenbrock(U) -> np.ndarray:
    """Rosenbrock ``sum 100 (x_{i+1} - x_i^2)^2 + (1 - x_i)^2`` on ``[-2, 2]^d`` (min 0 at 1)."""
    x = -2.0 + 4.0 * np.asarray(U, dtype=float)
    return np.sum(100.0 * (x[:, 1:] - x[:, :-1] ** 2) ** 2 + (1.0 - x[:, :-1]) ** 2, axis=1)


def known_polynomial(U, basis: str = "legendre") -> np.ndarray:
    """Degree-3 polynomial in the germ ``xi`` (``2u-1`` or ``ndtri(u)``) of 3 inputs::

        1 + 2 xi1 - xi2^2 + 0.5 xi1 xi3 + xi3^3 - 0.3 xi1^2 xi2
    """
    U = np.asarray(U, dtype=float)
    xi = 2.0 * U - 1.0 if basis == "legendre" else ndtri(np.clip(U, 1e-16, 1 - 1e-16))
    x1, x2, x3 = xi[:, 0], xi[:, 1], xi[:, 2]
    return 1 + 2 * x1 - x2**2 + 0.5 * x1 * x3 + x3**3 - 0.3 * x1**2 * x2
