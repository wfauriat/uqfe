from math import factorial

import numpy as np
import pytest

from ufe.cases import cylinder_channel as cc
from ufe.fem import GeometryMap, Space, lagrange, triangle_rule
from ufe.mesh import annulus, rectangle
from ufe.qoi import point_matrix


@pytest.mark.parametrize("degree", [1, 2, 3, 5, 6, 8, 12])
def test_quadrature_exactness(degree):
    L, w = triangle_rule(degree)
    for a in range(degree + 1):
        for b in range(degree + 1 - a):
            exact = factorial(a) * factorial(b) / factorial(a + b + 2)
            assert abs(0.5 * np.sum(w * L[:, 1] ** a * L[:, 2] ** b) - exact) < 1e-15


@pytest.mark.parametrize("k", [1, 2])
def test_basis_partition_of_unity_and_nodality(k):
    L, _ = triangle_rule(8)
    phi, d = lagrange(k, L)
    assert np.allclose(phi.sum(1), 1) and np.allclose(d.sum(1), 0)
    nodes = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]])[: 3 * k]
    assert np.allclose(lagrange(k, nodes)[0], np.eye(len(nodes)))


def test_isoparametric_area_converges_at_order_4():
    errs = []
    for n in (8, 16, 32):
        S = Space(annulus(n // 4, n), 2, 2)
        errs.append(abs(S.integrate(np.ones(S.ndof), 8) - np.pi * 0.75))
    rates = np.log2(np.array(errs[:-1]) / errs[1:])
    assert rates.min() > 3.8, rates                      # P2 geometry: area error O(h^4)
    S1 = Space(annulus(2, 8), 2, 1)
    assert abs(S1.integrate(np.ones(S1.ndof), 8) - np.pi * 0.75) > 10 * errs[0]


def test_straight_cells_identical_between_geometry_orders(dfg2d2):
    m = cc.make_mesh(dfg2d2.mesh)
    g1, g2 = GeometryMap(m, 1), GeometryMap(m, 2)
    L, w = triangle_rule(5)
    a, b = g1.at(L, w), g2.at(L, w)
    straight = np.setdiff1d(np.arange(m.nt), g2.curved_cells)
    assert len(g2.curved_cells) > 0 and np.array_equal(a.J[straight], b.J[straight])
    assert not np.allclose(a.J[g2.curved_cells], b.J[g2.curved_cells])


def test_point_evaluation_reproduces_quadratics(dfg2d2, rng):
    m = cc.make_mesh(dfg2d2.mesh)
    V = Space(m, 2, 2)
    f = lambda x: 1 + 2 * x[:, 0] - x[:, 1] + 3 * x[:, 0] * x[:, 1] - x[:, 1] ** 2  # noqa: E731
    th = rng.uniform(0, 2 * np.pi, 20)                    # points on the exact cylinder boundary
    pts = np.column_stack([0.2 + 0.05 * np.cos(th), 0.2 + 0.05 * np.sin(th)])
    pts = np.vstack([pts, rng.uniform([0, 0], [2.2, 0.41], (20, 2))])
    pts = pts[np.hypot(pts[:, 0] - 0.2, pts[:, 1] - 0.2) >= 0.05 - 1e-15]
    E = point_matrix(V, pts)
    # nodal interpolation reproduces quadratics exactly in reference coordinates only: compare with the map itself
    np.testing.assert_allclose(E @ V.dof_coords, pts, atol=1e-12)   # x = sum X_a phi_a (isoparametric identity)
    S = Space(rectangle(6, 3, 0, 2.2, 0, 0.41, jitter=0.2), 2, 1)
    np.testing.assert_allclose(point_matrix(S, pts[20:]) @ S.interpolate(f), f(pts[20:]), atol=1e-12)
