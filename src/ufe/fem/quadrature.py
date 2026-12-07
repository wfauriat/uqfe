"""Quadrature rules on the reference triangle, as barycentric points ``L (nq, 3)`` and weights summing to 1
(fractions of the cell area)."""

from __future__ import annotations

from functools import cache

import numpy as np
from scipy.special import roots_jacobi, roots_legendre

__all__ = ["triangle_rule"]


def _radon7():
    """Radon 7-point rule, degree 5 (the rule of the prototype)."""
    s = np.sqrt(15.0)
    a, b = (6 - s) / 21, (6 + s) / 21
    w1, w2 = (155 - s) / 1200, (155 + s) / 1200
    L = np.array([[1 / 3, 1 / 3, 1 / 3],
                  [a, a, 1 - 2 * a], [a, 1 - 2 * a, a], [1 - 2 * a, a, a],
                  [b, b, 1 - 2 * b], [b, 1 - 2 * b, b], [1 - 2 * b, b, b]])
    w = np.array([9 / 40] + [w1] * 3 + [w2] * 3)
    return L, w


def _collapsed(degree):
    """Collapsed (Duffy) Gauss-Jacobi x Gauss-Legendre rule, exact for polynomials of total degree ``degree``."""
    n = degree // 2 + 1
    x, wx = roots_jacobi(n, 1.0, 0.0)          # weight (1 - x) on [-1, 1]
    y, wy = roots_legendre(n)
    u, wu = 0.5 * (x + 1), wx / 4               # int_0^1 f(u) (1-u) du
    v, wv = 0.5 * (y + 1), wy / 2
    U, V = np.meshgrid(u, v, indexing="ij")
    W = np.outer(wu, wv)
    xi1, xi2 = U.ravel(), (V * (1 - U)).ravel()
    L = np.column_stack([1 - xi1 - xi2, xi1, xi2])
    w = W.ravel() * 2.0                         # reference area 1/2 -> weights sum to 1
    return L, w


@cache
def triangle_rule(degree: int) -> tuple[np.ndarray, np.ndarray]:
    """Rule exact for polynomials of total degree ``degree``: centroid (1), 3-point (2), Radon 7-point (3-5),
    collapsed Gauss-Jacobi above."""
    if degree <= 1:
        L, w = np.array([[1 / 3, 1 / 3, 1 / 3]]), np.array([1.0])
    elif degree == 2:
        L = np.array([[2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3]])
        w = np.full(3, 1 / 3)
    elif degree <= 5:
        L, w = _radon7()
    else:
        L, w = _collapsed(degree)
    L.setflags(write=False)
    w.setflags(write=False)
    return L, w
